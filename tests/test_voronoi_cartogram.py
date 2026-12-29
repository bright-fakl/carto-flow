"""Tests for voronoi_cartogram module."""

import itertools
import warnings
from typing import ClassVar

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import box

import carto_flow.voronoi_cartogram as vor
from carto_flow import create_grouped_cartogram, data, subdivide
from carto_flow.voronoi_cartogram import (
    VoronoiOptions,
    create_voronoi_cartogram,
)
from carto_flow.voronoi_cartogram.convergence import ConvergenceMonitor

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def make_grid_gdf(rows: int = 3, cols: int = 3, seed: int = 42) -> gpd.GeoDataFrame:
    """Create a grid of adjacent unit squares with a population column."""
    rng = np.random.default_rng(seed)
    geoms = [box(c, r, c + 1, r + 1) for r in range(rows) for c in range(cols)]
    n = rows * cols
    return gpd.GeoDataFrame(
        {"population": rng.integers(100, 10_000, size=n).astype(float)},
        geometry=geoms,
    )


@pytest.fixture
def gdf():
    return make_grid_gdf()


_FAST_OPTIONS = VoronoiOptions(n_iter=5)


# ---------------------------------------------------------------------------
# 1. Smoke tests
# ---------------------------------------------------------------------------


class TestSmoke:
    """Basic smoke tests: does it run without error?"""

    def test_equal_areas(self, gdf):
        result = create_voronoi_cartogram(gdf, options=_FAST_OPTIONS)
        assert result is not None
        assert len(result.cells) == len(gdf)
        assert len(result.positions) == len(gdf)

    def test_plain_cells(self, gdf):
        result = create_voronoi_cartogram(gdf, area_control=False, options=_FAST_OPTIONS)
        assert result is not None
        assert len(result.cells) == len(gdf)
        assert len(result.positions) == len(gdf)

    def test_defaults(self, gdf):
        result = create_voronoi_cartogram(gdf, options=_FAST_OPTIONS)
        assert result is not None

    def test_weighted(self, gdf):
        result = create_voronoi_cartogram(gdf, weights="population", options=_FAST_OPTIONS)
        assert len(result.cells) == len(gdf)

    def test_2x2_grid(self):
        result = create_voronoi_cartogram(make_grid_gdf(2, 2), options=_FAST_OPTIONS)
        assert len(result.cells) == 4

    def test_single_geometry(self):
        gdf_one = gpd.GeoDataFrame({"pop": [1.0]}, geometry=[box(0, 0, 1, 1)])
        result = create_voronoi_cartogram(gdf_one, options=VoronoiOptions(n_iter=2))
        assert len(result.cells) == 1


# ---------------------------------------------------------------------------
# 2. Convergence
# ---------------------------------------------------------------------------


class TestConvergence:
    """The history holds the largest step of each iteration, which is what a run converges on."""

    def test_history_holds_the_largest_step_of_each_iteration(self, gdf):
        options = VoronoiOptions(n_iter=5, record_history=True)
        result = create_voronoi_cartogram(gdf, options=options)
        positions = [snap.positions for snap in result.history]
        steps = [np.linalg.norm(b - a, axis=1).max() for a, b in itertools.pairwise(positions)]
        assert len(result.convergence_history) == 5
        np.testing.assert_allclose(result.convergence_history[1:], steps)
        assert [snap.max_step for snap in result.history] == result.convergence_history

    def test_metrics_keys(self, gdf):
        result = create_voronoi_cartogram(gdf, options=_FAST_OPTIONS)
        assert set(result.metrics) == {
            "n_iterations",
            "converged",
            "stop_reason",
            "mean_area_error_pct",
            "max_area_error_pct",
        }


# ---------------------------------------------------------------------------
# 3. Cell areas: equal, by weights or plain
# ---------------------------------------------------------------------------


class TestAreaControl:
    def test_plain_cells_are_the_nearest_generator_cells(self, gdf):
        result = create_voronoi_cartogram(gdf, area_control=False, options=_FAST_OPTIONS)
        for point in np.random.default_rng(0).uniform(0, 3, (200, 2)):
            nearest = int(np.argmin(np.linalg.norm(result.positions - point, axis=1)))
            assert result.cells[nearest].buffer(1e-9).contains(shapely.Point(point))

    def test_plain_cells_miss_equal_areas_without_being_unconverged(self):
        states = data.load_us_census()
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            result = create_voronoi_cartogram(states, area_control=False)
        assert result.metrics["mean_area_error_pct"] > 5.0
        assert result.metrics["converged"] is True

    @pytest.mark.parametrize(
        "settings", [{"premorph": True}, {"options": VoronoiOptions(n_iter=5, prescale_components=True)}]
    )
    def test_plain_cells_take_weights_that_size_the_regions(self, gdf, settings):
        result = create_voronoi_cartogram(gdf, weights="population", area_control=False, **settings)
        w = gdf["population"].to_numpy(float)
        # the reported errors are against the weights, and do not make the run unconverged
        assert result.area_errors == pytest.approx(100 * (_areas(result) / _areas(result).sum() * w.sum() / w - 1))

    @pytest.mark.parametrize("premorph", [None, False])
    def test_weights_without_an_effect_are_rejected(self, gdf, premorph):
        with pytest.raises(ValueError, match="weights have no effect with area_control=False"):
            create_voronoi_cartogram(gdf, weights="population", area_control=False, premorph=premorph)

    @pytest.mark.parametrize(
        ("settings", "name"),
        [
            ({"area_control": False}, "area_control=False"),
            ({"elasticity": 0.5}, "elasticity=0.5"),
            ({"options": VoronoiOptions(adjacency_spring=0.1)}, "adjacency_spring"),
            ({"options": VoronoiOptions(intra_group_spring=0.1)}, "intra_group_spring"),
        ],
    )
    def test_the_sphere_rejects_what_it_does_not_support(self, settings, name):
        world = data.load_world().iloc[:5]
        with pytest.raises(ValueError, match=name):
            create_voronoi_cartogram(world, projection="sphere", **settings)

    @pytest.mark.parametrize(
        ("settings", "error"),
        [({"elasticity": -0.1}, ValueError), ({"elasticity": 1.5}, ValueError), ({"area_control": 0}, TypeError)],
    )
    def test_invalid_values(self, gdf, settings, error):
        with pytest.raises(error, match=next(iter(settings))):
            create_voronoi_cartogram(gdf, **settings)

    def test_elastic_plain_cells(self):
        states = data.load_us_census()
        options = VoronoiOptions(n_iter=20)
        result = create_voronoi_cartogram(states, area_control=False, elasticity=0.5, options=options)
        assert result.boundary_debug is not None


class TestRemovedSettings:
    """Old code that names a backend or another removed setting gets an error that says what to use."""

    def test_backend_argument(self, gdf):
        with pytest.raises(TypeError, match=r"backends were removed in carto-flow 3\.0\.0.*area_control=False"):
            create_voronoi_cartogram(gdf, backend=None)

    def test_an_unknown_argument(self, gdf):
        with pytest.raises(TypeError, match="unexpected keyword argument 'wieghts'"):
            create_voronoi_cartogram(gdf, wieghts="population")

    @pytest.mark.parametrize(
        "name",
        [
            "RasterBackend",
            "ExactBackend",
            "SphereBackend",
            "ElasticBoundary",
            "AdhesiveBoundary",
            "RelaxationSchedule",
            "RasterField",
            "ExactField",
            "BaseField",
            "geodesic",
        ],
    )
    def test_a_removed_name(self, name):
        with pytest.raises(ImportError, match=rf"{name} was removed in carto-flow 3\.0\.0"):
            getattr(vor, name)

    def test_an_unknown_name_is_an_attribute_error(self):
        with pytest.raises(AttributeError):
            _ = vor.no_such_name

    def test_removed_option(self):
        with pytest.raises(TypeError, match="adj_min_shared_length"):
            VoronoiOptions(adj_min_shared_length=0.1)

    def test_backend_through_grouped_cartogram_and_subdivide(self):
        states = data.load_us_census()
        with pytest.raises(TypeError, match="backends were removed"):
            create_grouped_cartogram("voronoi", states, by="Region", backend=None)
        groups = create_grouped_cartogram("voronoi", states, by="Region")
        with pytest.raises(TypeError, match="backends were removed"):
            subdivide(groups.groups, states, by="Region", method="voronoi", backend=None)


# ---------------------------------------------------------------------------
# 4. Topology analysis
# ---------------------------------------------------------------------------


class TestTopologyAnalysis:
    """analyze_topology() should return a well-formed TopologyAnalysis."""

    def test_analyze_runs(self, gdf):
        result = create_voronoi_cartogram(gdf, options=_FAST_OPTIONS)
        analysis = result.analyze_topology()
        assert analysis is not None

    def test_adjacency_checked(self, gdf):
        result = create_voronoi_cartogram(gdf, options=_FAST_OPTIONS)
        analysis = result.analyze_topology(adjacency=True)
        assert analysis.n_adjacency_pairs > 0

    def test_adjacency_fraction_in_range(self, gdf):
        result = create_voronoi_cartogram(gdf, options=_FAST_OPTIONS)
        analysis = result.analyze_topology(adjacency=True)
        frac = analysis.adjacency_fraction
        assert frac is not None
        assert 0.0 <= frac <= 1.0

    def test_analyze_topology_returns_repr(self, gdf):
        result = create_voronoi_cartogram(gdf, options=_FAST_OPTIONS)
        analysis = result.analyze_topology()
        assert "TopologyAnalysis" in repr(analysis)


# ---------------------------------------------------------------------------
# 5. Topology repair
# ---------------------------------------------------------------------------


class TestTopologyRepair:
    """repair_topology() should produce a valid report with a repaired cartogram."""

    def test_repair_runs(self, gdf):
        result = create_voronoi_cartogram(gdf, options=_FAST_OPTIONS)
        report = result.repair_topology(adjacency=True)
        assert report is not None

    def test_repaired_cartogram_length(self, gdf):
        result = create_voronoi_cartogram(gdf, options=_FAST_OPTIONS)
        report = result.repair_topology(adjacency=True)
        assert len(report.cartogram.cells) == len(gdf)

    def test_adjacency_not_worse(self, gdf):
        result = create_voronoi_cartogram(gdf, options=_FAST_OPTIONS)
        report = result.repair_topology(adjacency=True)
        assert report.after.n_violated_adjacency <= report.before.n_violated_adjacency

    def test_stages_run_recorded(self, gdf):
        result = create_voronoi_cartogram(gdf, options=_FAST_OPTIONS)
        report = result.repair_topology(adjacency=True, orientation=False)
        assert "adjacency" in report.stages_run


# ---------------------------------------------------------------------------
# 6. Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Boundary conditions and unusual inputs."""

    def test_uniform_weights(self, gdf):
        """Uniform weights should behave identically to no weights."""
        uniform = np.ones(len(gdf))
        result = create_voronoi_cartogram(gdf, weights=uniform, options=_FAST_OPTIONS)
        assert len(result.cells) == len(gdf)

    def test_extreme_weight_ratio(self):
        """Very unequal weights should still converge without error."""
        gdf = make_grid_gdf(2, 2)
        weights = np.array([1.0, 1.0, 1.0, 1000.0])
        result = create_voronoi_cartogram(gdf, weights=weights, options=_FAST_OPTIONS)
        assert len(result.cells) == 4

    def test_negative_weight_rejected(self):
        gdf = make_grid_gdf(2, 2)
        weights = np.array([1.0, 1.0, 1.0, -1.0])
        with pytest.raises(ValueError, match="negative"):
            create_voronoi_cartogram(gdf, weights=weights, options=_FAST_OPTIONS)

    def test_weight_column_str(self, gdf):
        result = create_voronoi_cartogram(gdf, weights="population", options=_FAST_OPTIONS)
        assert len(result.cells) == len(gdf)

    def test_positions_inside_boundary(self, gdf):
        """Final generator positions should lie inside (or on) the boundary."""
        import shapely

        result = create_voronoi_cartogram(gdf, options=_FAST_OPTIONS)
        boundary = gdf.union_all()
        pts = shapely.points(result.positions)
        inside = shapely.within(pts, boundary.buffer(1e-6))
        assert inside.all(), "Some generator positions fell outside the boundary"


# ---------------------------------------------------------------------------
# 7. Result API
# ---------------------------------------------------------------------------


class TestResultAPI:
    """VoronoiCartogram result object methods."""

    def test_to_geodataframe(self, gdf):
        result = create_voronoi_cartogram(gdf, options=_FAST_OPTIONS)
        gdf_out = result.to_geodataframe()
        assert isinstance(gdf_out, gpd.GeoDataFrame)
        assert len(gdf_out) == len(gdf)
        # area_error_pct is always appended by to_geodataframe()
        expected_cols = [*list(gdf.columns), "area_error_pct"]
        assert list(gdf_out.columns) == expected_cols

    def test_to_geodataframe_preserves_index(self, gdf):
        gdf_idx = gdf.copy()
        gdf_idx.index = list("abcdefghi")
        result = create_voronoi_cartogram(gdf_idx, options=_FAST_OPTIONS)
        gdf_out = result.to_geodataframe()
        assert list(gdf_out.index) == list(gdf_idx.index)

    def test_plot_smoke(self, gdf):
        import matplotlib

        matplotlib.use("Agg")
        result = create_voronoi_cartogram(gdf, options=_FAST_OPTIONS)
        pr = result.plot()
        assert pr.ax is not None
        import matplotlib.pyplot as plt

        plt.close("all")

    def test_plot_with_column(self, gdf):
        import matplotlib

        matplotlib.use("Agg")
        result = create_voronoi_cartogram(gdf, options=_FAST_OPTIONS)
        pr = result.plot(facecolor="population")
        assert pr.ax is not None
        import matplotlib.pyplot as plt

        plt.close("all")

    def test_repr(self, gdf):
        result = create_voronoi_cartogram(gdf, options=_FAST_OPTIONS)
        r = repr(result)
        assert "VoronoiCartogram" in r


# ---------------------------------------------------------------------------
# 8. Visualization module
# ---------------------------------------------------------------------------


class TestVisualization:
    """Standalone visualization functions."""

    def setup_method(self):
        import matplotlib

        matplotlib.use("Agg")

    def teardown_method(self):
        import matplotlib.pyplot as plt

        plt.close("all")

    def test_plot_cartogram(self, gdf):
        from carto_flow.voronoi_cartogram.visualization import plot_cartogram

        result = create_voronoi_cartogram(gdf, options=_FAST_OPTIONS)
        pr = plot_cartogram(result)
        assert pr.ax is not None

    def test_plot_comparison(self, gdf):
        from carto_flow.voronoi_cartogram.visualization import plot_comparison

        result = create_voronoi_cartogram(gdf, options=_FAST_OPTIONS)
        pr = plot_comparison(gdf, result)
        assert pr.ax is not None

    def test_plot_convergence(self, gdf):
        from carto_flow.voronoi_cartogram.visualization import plot_convergence

        result = create_voronoi_cartogram(gdf, options=_FAST_OPTIONS)
        pr = plot_convergence(result)
        assert pr.ax is not None

    def test_plot_displacement(self, gdf):
        from carto_flow.voronoi_cartogram.visualization import plot_displacement

        result = create_voronoi_cartogram(gdf, options=_FAST_OPTIONS)
        pr = plot_displacement(result)
        assert pr.ax is not None

    def test_plot_topology(self, gdf):
        from carto_flow.voronoi_cartogram.visualization import plot_topology

        result = create_voronoi_cartogram(gdf, options=_FAST_OPTIONS)
        analysis = result.analyze_topology()
        pr = plot_topology(analysis, result)
        assert pr.ax is not None

    def test_plot_topology_repair(self, gdf):
        from carto_flow.voronoi_cartogram.visualization import plot_topology_repair

        result = create_voronoi_cartogram(gdf, options=_FAST_OPTIONS)
        report = result.repair_topology(adjacency=True)
        pr = plot_topology_repair(report)
        assert pr.ax is not None


# ---------------------------------------------------------------------------
# 9. History recording
# ---------------------------------------------------------------------------


class TestHistory:
    """VoronoiOptions(record_history=True) should populate result.history."""

    def test_history_recorded(self, gdf):
        options = VoronoiOptions(n_iter=5, record_history=True)
        result = create_voronoi_cartogram(gdf, options=options)
        assert result.history is not None
        assert len(list(result.history)) == 5

    def test_history_snapshot_fields(self, gdf):
        from carto_flow.voronoi_cartogram import VoronoiSnapshot

        options = VoronoiOptions(n_iter=3, record_history=True)
        result = create_voronoi_cartogram(gdf, options=options)
        for snap in result.history:
            assert isinstance(snap, VoronoiSnapshot)
            assert snap.positions.shape == (len(gdf), 2)
            assert snap.max_step >= 0.0

    def test_history_interval(self, gdf):
        options = VoronoiOptions(n_iter=10, record_history=2)
        result = create_voronoi_cartogram(gdf, options=options)
        assert result.history is not None
        assert len(list(result.history)) == 5  # every 2 of 10

    def test_record_cells(self, gdf):
        options = VoronoiOptions(n_iter=3, record_history=True, record_cells=True)
        result = create_voronoi_cartogram(gdf, options=options)
        for snap in result.history:
            assert snap.cells is not None
            assert len(snap.cells) == len(gdf)

    def test_no_history_by_default(self, gdf):
        result = create_voronoi_cartogram(gdf, options=_FAST_OPTIONS)
        assert result.history is None


# ---------------------------------------------------------------------------
# 10. Animation
# ---------------------------------------------------------------------------


class TestAnimation:
    """animate_voronoi_history() smoke tests."""

    def test_animate_requires_history(self, gdf):
        from carto_flow.voronoi_cartogram.animation import animate_voronoi_history

        result = create_voronoi_cartogram(gdf, options=_FAST_OPTIONS)
        with pytest.raises(RuntimeError, match="record_history"):
            animate_voronoi_history(result)

    def test_animate_positions_only(self, gdf):
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib.animation import FuncAnimation

        from carto_flow.voronoi_cartogram.animation import animate_voronoi_history

        options = VoronoiOptions(n_iter=4, record_history=True)
        result = create_voronoi_cartogram(gdf, options=options)
        anim = animate_voronoi_history(result, show_cells=False)
        assert isinstance(anim, FuncAnimation)
        import matplotlib.pyplot as plt

        plt.close("all")

    def test_animate_with_cells(self, gdf):
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib.animation import FuncAnimation

        from carto_flow.voronoi_cartogram.animation import animate_voronoi_history

        options = VoronoiOptions(n_iter=3, record_history=True, record_cells=True)
        result = create_voronoi_cartogram(gdf, options=options)
        anim = animate_voronoi_history(result, show_cells=True)
        assert isinstance(anim, FuncAnimation)
        import matplotlib.pyplot as plt

        plt.close("all")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


# ---------------------------------------------------------------------------
# 12. Degenerate cells
# ---------------------------------------------------------------------------


class TestDegenerateCells:
    """Cells that collapse to a Point or a line must not leak downstream."""

    def test_a_cell_emptied_by_its_offset_gets_its_area_in_the_next_step(self):
        from carto_flow.voronoi_cartogram.fields._field import CellField

        points = np.array([[1.0, 2.0], [3.0, 2.0]])
        field = CellField(points, box(0, 0, 4, 4))
        # Seed 0 sits 2 units from seed 1, so an offset gap larger than d^2 = 4
        # makes seed 0's power cell empty.
        field._offsets[:] = [-10.0, 0.0]
        areas = _record_areas(field)
        field.relax()
        assert areas[-1] == pytest.approx([8.0, 8.0], rel=1e-2)

    def test_degenerate_cells_are_reported(self):
        """The API surfaces degenerate cells instead of silently dropping them."""

        from shapely.geometry import Point

        from carto_flow.voronoi_cartogram.result import VoronoiCartogram

        gdf = make_grid_gdf(2, 2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = create_voronoi_cartogram(gdf, area_control=False, options=_FAST_OPTIONS)
        assert result.degenerate_cells == []

        cells = result.cells.copy()
        cells[1] = Point(result.positions[1])
        degenerate = VoronoiCartogram(
            positions=result.positions,
            cells=cells,
            metrics=result.metrics,
            options=result.options,
            _source_gdf=gdf,
        )
        assert degenerate.degenerate_cells == [gdf.index[1]]
        analysis = degenerate.analyze_topology()
        assert analysis.degenerate_cells == [gdf.index[1]]
        assert "degenerate cells" in repr(analysis)

    def test_create_warns_about_degenerate_cells(self, monkeypatch):
        """`create_voronoi_cartogram` warns when a cell has collapsed."""

        from shapely.geometry import Point

        import carto_flow.voronoi_cartogram.api as api

        gdf = make_grid_gdf(2, 2)
        real = api.CellField

        def patched(*a, **kw):
            fld = real(*a, **kw)
            get_cells = fld.get_cells

            def degenerate_cells():
                cells = get_cells()
                cells[0] = Point(fld.get_points()[0])
                return cells

            fld.get_cells = degenerate_cells
            return fld

        monkeypatch.setattr(api, "CellField", patched)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = create_voronoi_cartogram(gdf, options=_FAST_OPTIONS)
        assert result.degenerate_cells == [gdf.index[0]]
        assert any("collapsed to a point" in str(w.message) for w in caught)

    def test_no_small_district_loses_its_cell(self):
        """US congressional districts simplified at 5000 m, grouped by state: several cells used to collapse to a
        Point, when their areas were counted on a coarse grid."""

        import carto_flow.data as examples
        from carto_flow.geo_utils.simplification import simplify_coverage

        districts = examples.load_us_census(population=True, level="congressional_district")
        districts = simplify_coverage(districts, tolerance=5000, min_island_size=50000)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = create_voronoi_cartogram(
                districts,
                options=VoronoiOptions(n_iter=30),
                group_by="State Name",
            )

        assert result.degenerate_cells == []
        assert all(c.geom_type in ("Polygon", "MultiPolygon") for c in result.cells)


class TestSliverHoleBoundary:
    """A boundary carrying degenerate rings must not eat whole cells.

    Unioning a polygonal coverage leaves near-collinear "spike" rings with an
    area at the noise floor (1e-11 .. 1e-6 m^2 for metre coordinates).  GEOS
    overlay collapses an ordinary cell that contains such a ring to a zero-area
    LineString, which used to surface as a Point cell (US congressional
    districts, resolution 64: Michigan CD-12, Florida CD-19) or as a zero-area
    Polygon (Missouri CD-7).
    """

    # A real spike ring taken from the union of the simplified US districts.
    SPIKE: ClassVar[list[tuple[float, float]]] = [
        (717583.32787564, 142029.80746155),
        (716681.98648644, 151562.87415980),
        (717132.65718104, 146796.34081068),
    ]

    def test_field_strips_sliver_rings_from_the_boundary(self):
        from shapely.geometry import Polygon

        from carto_flow.voronoi_cartogram.fields._field import CellField
        from carto_flow.voronoi_cartogram.fields._geometry import drop_sliver_holes

        outer = box(700000.0, 120000.0, 768000.0, 188000.0)
        real_hole = box(740000.0, 140000.0, 745000.0, 145000.0)
        boundary = Polygon(outer.exterior, [Polygon(self.SPIKE).exterior, real_hole.exterior])

        cleaned = drop_sliver_holes(boundary)
        assert len(cleaned.interiors) == 1
        assert cleaned.area == pytest.approx(boundary.area, rel=1e-12)

        field = CellField(np.array([[710000.0, 130000.0]]), boundary)
        assert len(field.boundary.interiors) == 1

    def test_near_zero_area_polygon_counts_as_degenerate(self):
        """A polygon with a sliver area is as degenerate as a Point."""
        from shapely.geometry import Polygon

        from carto_flow.voronoi_cartogram.result import VoronoiCartogram

        gdf = make_grid_gdf(2, 2)
        cells = np.array(
            [box(0, 0, 1, 1), box(1, 0, 2, 1), box(0, 1, 1, 2), Polygon([(0, 0), (1, 0), (1e-12, 1e-12)])],
            dtype=object,
        )
        result = VoronoiCartogram(
            positions=np.zeros((4, 2)),
            cells=cells,
            metrics={},
            options=VoronoiOptions(),
            _source_gdf=gdf,
        )
        assert result.degenerate_cells == [gdf.index[3]]


# ---------------------------------------------------------------------------
# Weighted cells: power diagrams fitted to weight-proportional areas
# ---------------------------------------------------------------------------

_GATE_WARNING = r"Voronoi cell areas deviate"


@pytest.fixture(scope="module")
def us_states():
    import carto_flow.data as examples

    return examples.load_us_census(population=True)


def _areas(result):
    return np.array([cell.area for cell in result.cells])


def _record_areas(field):
    """The areas that each offset solve of *field* reaches, appended as the run goes on."""
    areas = []
    solve = field._solve_offsets

    def record(*args, **kwargs):
        fit = solve(*args, **kwargs)
        areas.append(fit.areas)
        return fit

    field._solve_offsets = record
    return areas


def _relative_errors(result, weights):
    """|area / target - 1| per cell, with targets as weight shares of the total cell area."""
    import shapely

    areas = shapely.area(result.cells)
    return np.abs(areas / (weights / weights.sum() * areas.sum()) - 1.0)


def _assert_power_cells(result):
    """Every cell lies in its power cell, interior cells are convex, the cells tile the boundary."""
    import shapely

    field = result._field
    points, offsets = field.points, field.power_fit.offsets
    boundary = field.boundary
    scale = boundary.area / len(points)
    assert not shapely.is_empty(result.cells).any()
    assert (shapely.area(result.cells) > 0).all()
    for i, cell in enumerate(result.cells):
        xy = shapely.get_coordinates(cell)
        power = ((xy[:, None, :] - points[None, :, :]) ** 2).sum(axis=-1) - offsets[None, :]
        # Each vertex is at least as close (in power distance) to its own generator.
        assert (power[:, i] - power.min(axis=1)).max() <= 1e-9 * scale
        if cell.geom_type == "Polygon" and shapely.contains_properly(boundary, cell):
            assert cell.area == pytest.approx(cell.convex_hull.area, rel=1e-9)
    assert shapely.coverage_is_valid(result.cells)
    assert sum(c.area for c in result.cells) == pytest.approx(boundary.area, rel=1e-9)


class TestWeightedPowerCells:
    """With weights, cells are straight-edged power cells whose areas follow the weights."""

    @pytest.mark.parametrize("boundary", ["union", "circle"])
    def test_us_states_population_within_default_tolerance(self, us_states, boundary):
        w = us_states["Population (Millions)"].to_numpy(float)
        result = create_voronoi_cartogram(
            us_states,
            weights="Population (Millions)",
            boundary=boundary,
            options=VoronoiOptions(n_iter=300),
        )
        err = _relative_errors(result, w)
        assert err.mean() <= VoronoiOptions().area_error_tol
        assert result.metrics["mean_area_error_pct"] == pytest.approx(100 * err.mean(), abs=1e-6)
        assert result.metrics["max_area_error_pct"] == pytest.approx(100 * err.max(), abs=1e-6)
        assert result.metrics["converged"] is True
        _assert_power_cells(result)

    def test_elastic_boundary(self, us_states):
        w = us_states["Population (Millions)"].to_numpy(float)
        result = create_voronoi_cartogram(
            us_states,
            weights=w,
            elasticity=1.0,
            options=VoronoiOptions(n_iter=60, grid_resolution=96),
        )
        field = result._field
        assert not field.boundary.equals(field.outline._initial_boundary)
        # Targets are shares of the deformed boundary.
        assert _relative_errors(result, w).mean() <= 0.01
        assert result.metrics["mean_area_error_pct"] <= 1.0
        _assert_power_cells(result)

    def test_elastic_boundary_expands_near_dense_regions(self, us_states):
        """The elastic boundary moves outward near high-density states and inward near low-density ones."""
        import shapely
        from scipy.stats import spearmanr

        w = us_states["Population (Millions)"].to_numpy(float)
        abbr = list(us_states["State Abbreviation"])
        result = create_voronoi_cartogram(
            us_states,
            weights=w,
            elasticity=1.0,
            options=VoronoiOptions(n_iter=60, grid_resolution=128),
        )
        field = result._field
        gained = field.boundary.difference(field.outline._initial_boundary)
        lost = field.outline._initial_boundary.difference(field.boundary)
        geoms = np.asarray(list(us_states.geometry), dtype=object)
        near = shapely.buffer(geoms, 150_000)
        outward = shapely.area(shapely.intersection(near, gained)) - shapely.area(shapely.intersection(near, lost))
        density = (w / w.sum()) / (shapely.area(geoms) / shapely.area(geoms).sum())
        for state in ("NY", "NJ", "MA", "CT", "RI"):
            assert outward[abbr.index(state)] > 0, state
        for state in ("MT", "ND"):
            assert outward[abbr.index(state)] < 0, state
        coastal = shapely.intersects(shapely.boundary(field.outline._initial_boundary), shapely.buffer(geoms, 1000))
        assert spearmanr(np.log(density[coastal]), outward[coastal]).correlation > 0.5
        assert result.metrics["mean_area_error_pct"] <= 1.0
        # The boundary changes shape, not overall size.
        assert field.boundary.area == pytest.approx(field.outline._initial_boundary.area, rel=0.02)

    def test_weights_spanning_three_orders_of_magnitude(self, us_states):
        w = np.exp(np.random.default_rng(1).normal(0.0, 1.5, len(us_states)))
        assert w.max() / w.min() > 1000
        result = create_voronoi_cartogram(
            us_states,
            weights=w,
            options=VoronoiOptions(n_iter=300),
        )
        assert _relative_errors(result, w).mean() <= 0.01
        _assert_power_cells(result)

    def test_custom_tolerance(self, us_states):
        w = us_states["Population (Millions)"].to_numpy(float)
        result = create_voronoi_cartogram(
            us_states,
            weights=w,
            options=VoronoiOptions(n_iter=40, area_error_tol=0.05),
        )
        assert result._field.power_fit.converged
        assert _relative_errors(result, w).max() <= 0.05

    def test_failed_solve_is_reported(self, us_states, monkeypatch):
        from carto_flow.voronoi_cartogram.fields._power import ClippedPowerDiagram

        fit = ClippedPowerDiagram.fit
        monkeypatch.setattr(ClippedPowerDiagram, "fit", lambda self, *a, **k: fit(self, *a, **{**k, "max_iter": 0}))
        w = us_states["Population (Millions)"].to_numpy(float)
        with pytest.warns(RuntimeWarning, match=_GATE_WARNING) as caught:
            result = create_voronoi_cartogram(
                us_states,
                weights=w,
                options=VoronoiOptions(n_iter=3),
            )
        assert result.metrics["converged"] is False
        assert result.metrics["mean_area_error_pct"] > 1.0
        message = next(str(x.message) for x in caught if _GATE_WARNING in str(x.message))
        assert "mean error" in message and "max error" in message and "did not reach" in message

    def test_fit_from_offsets_that_leave_many_cells_empty(self):
        """Starting offsets under which 27 of 60 cells are empty and areas span four orders of magnitude."""
        from shapely.geometry import box as _box

        from carto_flow.voronoi_cartogram.fields._power import ClippedPowerDiagram

        rng = np.random.default_rng(190)
        points = rng.random((60, 2))
        weights = 10 ** rng.uniform(0.0, 4.0, 60)
        targets = weights / weights.sum()
        fit = ClippedPowerDiagram(_box(0, 0, 1, 1)).fit(points, targets, rng.normal(0.0, 0.02, 60))
        assert fit.converged
        assert np.abs(fit.areas / targets - 1.0).max() <= 0.01

    def test_fit_gives_an_island_generator_more_area_than_its_island(self):
        """The island's cell reaches across the water; its area is flat until it does."""
        from shapely.geometry import box as _box
        from shapely.ops import unary_union

        from carto_flow.voronoi_cartogram.fields._power import ClippedPowerDiagram

        boundary = unary_union([_box(0, 0, 1, 1), _box(1.3, 0, 1.5, 0.2)])
        points = np.array([[0.2, 0.2], [0.8, 0.2], [0.2, 0.8], [0.8, 0.8], [0.5, 0.5], [1.4, 0.1]])
        targets = np.array([0.16, 0.16, 0.16, 0.16, 0.16, 0.2]) * boundary.area
        fit = ClippedPowerDiagram(boundary).fit(points, targets, np.zeros(6))
        assert fit.converged
        assert np.abs(fit.areas / targets - 1.0).max() <= 0.01

    @pytest.mark.parametrize("seed", range(6))
    def test_fit_on_an_outline_of_separate_parts_with_weights_over_four_orders_of_magnitude(self, seed):
        """Generators drawn uniformly on one large and several small landmasses."""
        from shapely import Point, contains_xy, union_all

        from carto_flow.voronoi_cartogram.fields._power import ClippedPowerDiagram

        rng = np.random.default_rng(seed)
        boundary = union_all(
            [Point(0.0, 0.0).buffer(1.0, 16)]
            + [Point(*rng.uniform(-3.0, 3.0, 2)).buffer(rng.uniform(0.05, 0.5), 8) for _ in range(8)]
        )
        assert len(boundary.geoms) > 2
        minx, miny, maxx, maxy = boundary.bounds
        points = rng.uniform([minx, miny], [maxx, maxy], (4000, 2))
        points = points[contains_xy(boundary, points[:, 0], points[:, 1])][:40]
        weights = 10 ** rng.uniform(0.0, 4.0, len(points))
        targets = weights / weights.sum() * boundary.area
        fit = ClippedPowerDiagram(boundary).fit(points, targets, want_cells=False)
        assert fit.converged
        assert (fit.areas > 0).all()
        assert np.abs(fit.areas / targets - 1.0).max() <= 0.01

    @pytest.mark.parametrize("layout", ["scattered", "lattice"])
    def test_areas_centroids_and_shared_edges_match_shapely(self, layout):
        """On a boundary with a notch, a hole and an island; a lattice has four cells meeting at every corner."""
        import shapely as sh

        from carto_flow.voronoi_cartogram.fields._power import ClippedPowerDiagram

        boundary = sh.union_all([box(0, 0, 10, 3), box(0, 3, 2, 10), box(8, 3, 10, 10), box(12, 0, 13, 1)])
        boundary = boundary.difference(box(1, 1, 5, 2))
        grid = np.array([(x, y) for x in np.arange(0.5, 10) for y in np.arange(0.5, 10)])
        rng = np.random.default_rng(1)
        points = grid[::3] if layout == "lattice" else rng.uniform(0, 10, (40, 2))
        offsets = np.zeros(len(points)) if layout == "lattice" else rng.normal(0, 0.5, len(points))
        diagram = ClippedPowerDiagram(boundary)

        d = diagram._diagram(points, offsets)
        polygons = d.cells.polygons()
        on_land = sh.intersection(polygons, boundary)
        np.testing.assert_allclose(d.areas, sh.area(on_land), atol=1e-9)
        areas, centroids = diagram.centroids(points, offsets)
        held = areas > 1e-6
        np.testing.assert_allclose(centroids[held], sh.get_coordinates(sh.centroid(on_land[held])), atol=1e-9)
        for i, j, length in zip(d.edge_i, d.edge_j, d.edge_len, strict=True):
            near = polygons[j].buffer(1e-9)
            shared = polygons[i].exterior.intersection(near).intersection(boundary)
            assert length == pytest.approx(shared.length, abs=1e-6)

    def test_cells_have_their_target_areas_after_every_step(self):
        from carto_flow.voronoi_cartogram.fields._field import CellField

        rng = np.random.default_rng(2)
        weights = 10 ** rng.uniform(0, 2, 30)
        field = CellField(rng.uniform(0, 10, (30, 2)), box(0, 0, 10, 10), weights=weights)
        areas = _record_areas(field)
        for _ in range(4):
            field.relax()
            np.testing.assert_allclose(areas[-1], weights / weights.sum() * 100.0, rtol=1e-3)

    def test_points_pushed_off_the_land_return_to_the_part_they_left(self):
        import shapely as sh

        from carto_flow.voronoi_cartogram.fields._field import CellField

        boundary = sh.union_all([box(0, 0, 4, 4).difference(box(1, 1, 3, 3)), box(10, 0, 11, 1)])
        field = CellField(np.array([[-1.0, 2.0], [1.5, 2.0], [11.5, 0.5], [0.5, 0.5]]), boundary)
        field._constrain_points()
        np.testing.assert_allclose(field.points, [[0, 2], [1, 2], [11, 0.5], [0.5, 0.5]], atol=1e-5)
        assert sh.contains_xy(boundary, field.points[:, 0], field.points[:, 1]).all()

    def test_countries_of_europe_reach_their_weights_on_the_union_outline(self):
        import shapely

        from carto_flow.data import load_world

        world = load_world()
        europe = world[(world.continent == "Europe") & (world.pop_est > 0)].to_crs(3035).reset_index(drop=True)
        europe["geometry"] = shapely.make_valid(europe.geometry.values)
        result = create_voronoi_cartogram(europe, weights="pop_est", projection=None)
        assert result.metrics["max_area_error_pct"] < 100.0 * VoronoiOptions().area_error_tol
        assert not result.degenerate_cells

    def test_texas_counties_by_population_with_default_iterations(self):
        from carto_flow.data import load_us_census

        counties = load_us_census(level="county", population=True)
        texas = counties[counties["State Name"] == "Texas"].reset_index(drop=True)
        result = create_voronoi_cartogram(texas, weights="Population", options=VoronoiOptions())
        assert result.metrics["mean_area_error_pct"] < 1.0
        assert result.metrics["max_area_error_pct"] < 5.0

    def test_unweighted_runs_solve_equal_areas(self, recwarn):
        gdf = make_grid_gdf(3, 3)
        result = create_voronoi_cartogram(gdf)
        assert result.metrics["converged"] is True
        assert result._field.power_fit.converged
        assert not [w for w in recwarn if _GATE_WARNING in str(w.message)]

    def test_area_error_tol_validation(self):
        with pytest.raises(ValueError, match="area_error_tol"):
            VoronoiOptions(area_error_tol=0.0)


class TestPremorphAndGeneratorAnchor:
    """Flow-cartogram pre-morph and the generator anchor."""

    def test_anchor_on_morphed_input_does_not_warn(self, us_states):
        """The anchor is a plain option; the input may be a geometry the user morphed beforehand."""

        w = us_states["Population (Millions)"].to_numpy(float)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            warnings.filterwarnings("ignore", message="The Voronoi relaxation")  # three iterations do not settle
            create_voronoi_cartogram(
                us_states,
                weights=w,
                options=VoronoiOptions(n_iter=3, generator_anchor=0.5),
            )

    def test_premorph_keeps_texas_on_the_gulf_coast(self, us_states):
        """With the pre-morph, Texas keeps its morphed region and Louisiana does not move into it."""
        import shapely

        w = us_states["Population (Millions)"].to_numpy(float)
        abbr = list(us_states["State Abbreviation"])
        result = create_voronoi_cartogram(
            us_states,
            weights=w,
            premorph=True,
            options=VoronoiOptions(n_iter=300),
        )
        assert result.premorph is not None
        morphed = np.asarray(result.premorph.to_geodataframe().geometry, dtype=object)
        cells = np.asarray(result.cells, dtype=object)
        # The rigid boundary is the union of the morphed regions.
        outline = shapely.union_all(shapely.make_valid(morphed))
        assert result._field.boundary.symmetric_difference(outline).area <= 1e-6 * outline.area
        assert _relative_errors(result, w).mean() <= VoronoiOptions().area_error_tol
        assert result.metrics["converged"] is True
        _assert_power_cells(result)
        # Share of each morphed region covered by its own cell.
        own = shapely.area(shapely.intersection(cells, shapely.make_valid(morphed))) / shapely.area(morphed)
        tx, la = abbr.index("TX"), abbr.index("LA")
        assert own[tx] >= 0.8  # 0.73 without the anchor
        assert own[la] >= 0.5  # 0.0 without the anchor
        # Cell centroids stay near the morphed centroids (median 0.44 cell radii without the anchor).
        shift = shapely.distance(shapely.centroid(cells), shapely.centroid(morphed))
        assert np.median(shift) <= 0.25 * np.sqrt(result._field.boundary.area / len(cells))

    def test_premorph_without_weights_equalizes_areas(self):
        gdf = make_grid_gdf(3, 3)
        gdf["area_weight"] = np.arange(1.0, 10.0)
        result = create_voronoi_cartogram(gdf, premorph=True, options=VoronoiOptions(n_iter=5))
        assert result.premorph is not None
        assert result._field._generator_anchor == 0.25
        # Equal values: the morphed regions keep the unit squares' areas.
        morphed = result.premorph.to_geodataframe().geometry.area.to_numpy()
        assert morphed == pytest.approx(np.ones(9), rel=0.05)

    def test_premorph_warns_when_the_morph_does_not_converge(self):
        from carto_flow.flow_cartogram import MorphOptions

        gdf = make_grid_gdf(3, 3)
        opts = MorphOptions(grid=64, n_iter=2, show_progress=False)
        with pytest.warns(RuntimeWarning, match="premorph flow cartogram did not converge.*n_iter"):
            result = create_voronoi_cartogram(gdf, weights="population", premorph=opts, options=_FAST_OPTIONS)
        assert result.premorph.status != "converged"

    def test_premorph_accepts_morph_options(self):
        from carto_flow.flow_cartogram import MorphOptions

        gdf = make_grid_gdf(3, 3)
        opts = MorphOptions.preset_fast().copy_with(show_progress=False)
        result = create_voronoi_cartogram(gdf, weights="population", premorph=opts, options=_FAST_OPTIONS)
        assert result.premorph.options.grid == opts.grid == 128
        with pytest.raises(TypeError, match="premorph"):
            create_voronoi_cartogram(gdf, premorph="yes", options=_FAST_OPTIONS)

    @pytest.mark.parametrize(("setting", "anchor"), [(None, 0.0), (0.5, 0.5)])
    def test_plain_cells_are_anchored_only_when_asked(self, setting, anchor):
        options = VoronoiOptions(n_iter=5, generator_anchor=setting)
        result = create_voronoi_cartogram(make_grid_gdf(3, 3), premorph=True, area_control=False, options=options)
        assert result._field._generator_anchor == anchor

    def test_anchor_is_off_by_default(self, gdf):
        result = create_voronoi_cartogram(gdf, weights="population", options=_FAST_OPTIONS)
        assert result._field._anchors is None

    def test_full_anchor_holds_generators_at_their_start(self):
        gdf = make_grid_gdf(3, 3)
        start = np.column_stack([gdf.geometry.centroid.x, gdf.geometry.centroid.y])
        result = create_voronoi_cartogram(
            gdf,
            weights="population",
            options=VoronoiOptions(n_iter=20, generator_anchor=1.0),
        )
        np.testing.assert_allclose(result.positions, start, atol=1e-12)
        # The areas still follow the weights.
        w = gdf["population"].to_numpy(float)
        assert _relative_errors(result, w).mean() <= VoronoiOptions().area_error_tol

    def test_anchors_follow_the_elastic_boundary(self):
        gdf = make_grid_gdf(3, 3)
        start = np.column_stack([gdf.geometry.centroid.x, gdf.geometry.centroid.y])
        result = create_voronoi_cartogram(
            gdf,
            weights="population",
            elasticity=0.1,
            options=VoronoiOptions(n_iter=5, generator_anchor=0.5, grid_resolution=64),
        )
        assert np.abs(result._field._anchors - start).max() > 0.0

    @pytest.mark.parametrize("value", [-0.1, 1.5])
    def test_anchor_validation(self, value):
        with pytest.raises(ValueError, match="generator_anchor"):
            VoronoiOptions(generator_anchor=value)


class TestElasticBoundaryStaysRegular:
    """The elastic boundary is moved by a one-to-one flow until a set share of the area mismatch is removed."""

    @staticmethod
    def _run(gdf, n_iter, strength=1.0, resolution=96, **kwargs):
        return create_voronoi_cartogram(
            gdf,
            elasticity=strength,
            options=VoronoiOptions(n_iter=n_iter, grid_resolution=resolution),
            **kwargs,
        )

    @staticmethod
    def _removed(field):
        outline = field.outline
        return 1.0 - outline._area_mismatch(outline._outline_xy) / outline._initial_mismatch

    @pytest.mark.parametrize("weights", [None, "Population (Millions)"])
    @pytest.mark.parametrize("strength", [0.3, 1.0])
    def test_strength_is_the_removed_share_of_the_area_mismatch(self, us_states, weights, strength):
        # A coarse grid stops short of the largest share, so this takes the default resolution.
        field = self._run(us_states, 30, strength, resolution=300, weights=weights)._field
        assert self._removed(field) == pytest.approx(0.85 * strength, abs=0.005)

    def test_too_few_iterations_remove_less(self, us_states):
        removed = [self._removed(self._run(us_states, n)._field) for n in (3, 8)]
        assert 0.0 < removed[0] < removed[1] < 0.8

    def test_regions_of_equal_area_do_not_move_the_boundary(self):
        field = self._run(make_grid_gdf(3, 3), 10)._field
        assert field.boundary.equals(field.outline._initial_boundary)

    def test_substeps_keep_the_flow_one_to_one(self):
        from carto_flow.flow_cartogram.displacement import displace_coords_numba

        outline = self._run(make_grid_gdf(3, 3), 1)._field.outline
        xs, ys = outline._grid_x_coords, outline._grid_y_coords
        rng = np.random.default_rng(0)
        ux, uy = (outline._grid_dx * rng.uniform(-1, 1, (len(ys), len(xs))) for _ in range(2))
        # A lattice much finer than the grid, over a few grid cells.
        x, y = np.meshgrid(np.linspace(xs[40], xs[44], 801), np.linspace(ys[40], ys[44], 801))
        points = np.column_stack([x.ravel(), y.ravel()])

        def smallest_area(moved):
            moved = moved.reshape(*x.shape, 2)
            right, up = np.diff(moved, axis=1)[:-1], np.diff(moved, axis=0)[:, :-1]
            return (right[..., 0] * up[..., 1] - right[..., 1] * up[..., 0]).min()

        # Applied in one step, the field folds the plane.
        one_step = displace_coords_numba(points, xs, ys, ux, uy, 1.0, outline._grid_dx, outline._grid_dy)
        assert smallest_area(one_step) < 0.0
        assert smallest_area(outline._flow(points, ux, uy)) > 0.0

    def test_the_outline_stops(self, us_states):
        short, long = (self._run(us_states, n)._field.outline for n in (100, 150))
        assert short.boundary.equals_exact(long.boundary, 0.0)
        assert long.boundary.length < 1.2 * long._initial_boundary.length
        spacing = max(long._grid_dx, long._grid_dy)
        for ring in long._current_rings:
            edges = np.diff(np.vstack([ring, ring[:1]]), axis=0)
            # One step stretches an edge of at most one grid cell only slightly.
            assert np.linalg.norm(edges, axis=1).max() < 1.5 * spacing


class TestPrescaleComponents:
    """prescale_components on input with disconnected parts of very different size."""

    @pytest.fixture(scope="class")
    def states_with_alaska_hawaii(self):
        import carto_flow.data as examples

        return examples.load_us_census(population=True, contiguous_only=False)

    def _run(self, gdf, prescale):
        w = gdf["Population (Millions)"].to_numpy(float)
        result = create_voronoi_cartogram(
            gdf,
            weights=w,
            options=VoronoiOptions(n_iter=60, prescale_components=prescale),
        )
        return result, _relative_errors(result, w)

    def test_alaska_and_hawaii_reach_their_weights_with_prescale(self, states_with_alaska_hawaii):
        gdf = states_with_alaska_hawaii
        abbr = list(gdf["State Abbreviation"])
        _, err = self._run(gdf, prescale=True)
        assert err.mean() <= VoronoiOptions().area_error_tol
        assert err[abbr.index("AK")] <= 0.02
        assert err[abbr.index("HI")] <= 0.02

    def test_areas_reach_their_weights_without_prescale(self, states_with_alaska_hawaii):
        _, err = self._run(states_with_alaska_hawaii, prescale=False)
        assert err.max() <= VoronoiOptions().area_error_tol


@pytest.mark.parametrize("area_control", [False, True], ids=["plain", "equal"])
def test_neighboring_cells_share_the_points_of_their_borders(area_control):
    """Countries on an equal-area plane: a clip cell by cell leaves borders that do not match."""
    import shapely

    from carto_flow.data import load_world

    world = load_world().to_crs("ESRI:54034")
    result = create_voronoi_cartogram(world, area_control=area_control)
    cells = np.asarray(result.to_geodataframe().geometry.values, dtype=object)
    assert shapely.is_empty(shapely.coverage_invalid_edges(cells)).all()


class TestSmallInputDifferences:
    """Areas and centroids are measured exactly, so nearly equal inputs give nearly equal cells."""

    @pytest.mark.parametrize("weights", [None, "Population"])
    def test_start_points_moved_by_a_meter(self, weights, monkeypatch):
        import carto_flow.data as examples
        import carto_flow.voronoi_cartogram.api as api

        states = examples.load_us_census(population=True, contiguous_only=True)
        central_points = api.central_points
        first = create_voronoi_cartogram(states, weights=weights)
        monkeypatch.setattr(api, "central_points", lambda geoms: np.add(central_points(geoms), [1.0, -1.0]))
        second = create_voronoi_cartogram(states, weights=weights)

        moved = sum(a.symmetric_difference(b).area for a, b in zip(first.cells, second.cells, strict=True)) / 2.0
        assert moved < 1e-3 * sum(c.area for c in first.cells)


class TestRunEnd:
    """What ends the iterations, and the areas of the cells."""

    def test_cells_without_weights_have_equal_areas(self, gdf):
        result = create_voronoi_cartogram(gdf)
        areas = np.array([cell.area for cell in result.cells])
        assert np.abs(areas / areas.mean() - 1.0).max() <= 0.01

    def test_default_run_stops_when_the_points_settle(self, gdf):
        result = create_voronoi_cartogram(gdf)
        assert result.metrics["stop_reason"] == "settled"
        assert result.metrics["converged"] is True
        assert result.metrics["n_iterations"] < 2000

    def test_step_limit_warns_and_is_not_converged(self, gdf):
        with pytest.warns(UserWarning, match="limit of 2 iterations"):
            result = create_voronoi_cartogram(gdf, options=VoronoiOptions(n_iter=2))
        assert result.metrics["stop_reason"] == "step_limit"
        assert result.metrics["converged"] is False

    def test_tol_replaces_the_automatic_rules(self, gdf):
        with pytest.warns(UserWarning, match="limit of 40 iterations"):
            result = create_voronoi_cartogram(gdf, options=VoronoiOptions(n_iter=40, tol=0))
        assert result.metrics["n_iterations"] == 40

    def test_monitor_reports_steps_that_stop_getting_smaller(self):
        monitor = ConvergenceMonitor(cell_radius=1.0)
        reasons = [monitor.update(0.1) for _ in range(400)]
        assert reasons[-1] == "stalled"
        assert set(reasons[:-1]) == {None}

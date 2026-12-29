"""Option behavior of the Voronoi cartogram: each option has its documented effect."""

from __future__ import annotations

import warnings

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import box

from carto_flow import data
from carto_flow.voronoi_cartogram import (
    VoronoiOptions,
    create_voronoi_cartogram,
)


@pytest.fixture(scope="module")
def states():
    return data.load_us_census(population=True).reset_index(drop=True)


def _grid():
    geoms = [box(c, r, c + 1, r + 1) for r in range(3) for c in range(3)]
    return gpd.GeoDataFrame({"population": np.arange(1.0, 10.0)}, geometry=geoms)


class TestNewOptions:
    @pytest.mark.parametrize(
        ("name", "value"),
        [("generator_anchor", 1.5), ("adjacency_spring", -0.1), ("intra_group_spring", -0.1), ("grid_resolution", 5)],
    )
    def test_invalid_values(self, name, value):
        with pytest.raises(ValueError, match=name):
            VoronoiOptions(**{name: value})

    def test_intra_group_spring_without_groups_warns(self):
        with pytest.warns(UserWarning, match="intra_group_spring will be ignored"):
            create_voronoi_cartogram(_grid(), options=VoronoiOptions(n_iter=3, intra_group_spring=0.1))


class TestFixTopologyWithWeights:
    def test_warns_with_weights(self):
        with pytest.warns(UserWarning, match="suits unweighted runs"):
            create_voronoi_cartogram(
                _grid(),
                weights="population",
                options=VoronoiOptions(n_iter=3, fix_topology=2),
            )

    def test_does_not_warn_without_weights(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            warnings.filterwarnings("ignore", message="The Voronoi relaxation")  # three iterations do not settle
            create_voronoi_cartogram(_grid(), options=VoronoiOptions(n_iter=3, fix_topology=2))


def _adjacency_fraction(result):
    analysis = result.analyze_topology()
    return 1.0 - analysis.n_violated_adjacency / analysis.n_adjacency_pairs


class TestRegularOptions:
    def test_adjacency_spring_keeps_adjacent_regions_adjacent(self, states):
        options = VoronoiOptions(n_iter=60)
        plain = create_voronoi_cartogram(states, options=options)
        spring = create_voronoi_cartogram(states, options=options.copy_with(adjacency_spring=0.6))
        assert _adjacency_fraction(spring) > _adjacency_fraction(plain) + 0.05

    def test_intra_group_spring_keeps_groups_whole(self, states):
        options = VoronoiOptions(n_iter=60)
        counts = []
        for spring in (None, 0.5):
            springs = options.copy_with(adjacency_spring=0.1, intra_group_spring=spring)
            result = create_voronoi_cartogram(states, group_by="Division", options=springs)
            counts.append(result.analyze_topology(group_by="Division").n_discontiguous_groups)
        assert counts[1] < counts[0]

    def test_elasticity_changes_the_outline(self, states):
        options = VoronoiOptions(n_iter=40, grid_resolution=120)
        rigid = create_voronoi_cartogram(states, options=options)
        elastic = create_voronoi_cartogram(states, elasticity=1.0, options=options)
        area = states.geometry.union_all().area
        assert rigid.to_geodataframe().geometry.union_all().area == pytest.approx(area, rel=5e-3)
        changed = elastic.to_geodataframe().geometry.union_all()
        assert changed.symmetric_difference(states.geometry.union_all()).area > 0.05 * area

    @pytest.mark.parametrize(("spec", "roundness"), [("bbox", 0.7), ("convex_hull", 0.8), ("circle", 0.95)])
    def test_boundary_spec_sets_the_outline(self, states, spec, roundness):
        result = create_voronoi_cartogram(states, boundary=spec, options=VoronoiOptions(n_iter=20))
        union = states.geometry.union_all()
        cells = result.to_geodataframe().geometry.union_all()
        # the outline is a bbox, hull or circle around the input: it covers the input and is much rounder than it
        assert cells.intersection(union).area > 0.97 * union.area
        assert 4 * np.pi * cells.area / cells.length**2 > roundness
        assert cells.area > 1.1 * union.area

    def test_simplify_tol_reduces_the_outline_vertices(self, states):
        def vertices(tol):
            result = create_voronoi_cartogram(states, options=VoronoiOptions(n_iter=10, simplify_tol=tol))
            union = result.to_geodataframe().geometry.union_all()
            return sum(len(p.exterior.coords) for p in (union.geoms if hasattr(union, "geoms") else [union]))

        assert vertices(100_000.0) < 0.5 * vertices(None)


class TestPremorphPrescale:
    """VoronoiOptions.prescale_components reaches the premorph unless the MorphOptions sets it."""

    @staticmethod
    def _premorph_options(premorph, prescale):
        import geopandas as gpd
        from shapely.geometry import box

        gdf = gpd.GeoDataFrame(
            {"w": [1.0, 2.0, 5.0, 3.0]}, geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1), box(5, 0, 6, 1), box(6, 0, 7, 1)]
        )
        result = create_voronoi_cartogram(
            gdf, weights="w", premorph=premorph, options=VoronoiOptions(n_iter=5, prescale_components=prescale)
        )
        return result.premorph.options.component_scaling

    def test_default_options_follow_the_voronoi_option(self):
        assert self._premorph_options(True, True) == "prescale"
        assert self._premorph_options(True, False) is None

    def test_morph_options_without_the_setting_follow_the_voronoi_option(self):
        from carto_flow.flow_cartogram import MorphOptions

        options = MorphOptions(show_progress=False, grid=64, n_iter=20)
        assert options.component_scaling is None
        assert self._premorph_options(options, True) == "prescale"
        assert self._premorph_options(options, False) is None

    def test_explicit_setting_of_the_morph_options_is_kept(self):
        from carto_flow.flow_cartogram import MorphOptions

        options = MorphOptions(show_progress=False, grid=64, n_iter=20, component_scaling="none")
        assert self._premorph_options(options, True) == "none"
        options = options.copy_with(component_scaling="prescale")
        assert self._premorph_options(options, False) == "prescale"

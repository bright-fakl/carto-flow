"""Automatic grid resolution and the resolution warnings of the multiresolution morph."""

import warnings

import numpy as np
import pytest

from carto_flow import data
from carto_flow.flow_cartogram import LadderSpec, MorphOptions, create_flow_cartogram
from carto_flow.flow_cartogram.resolution import (
    MAX_RESOLUTION,
    MAX_START,
    SEGMENT_CELLS,
    auto_levels,
    auto_start,
    check_resolution,
    check_segments,
    smallest_resolution,
)

BOUNDS = (0.0, 0.0, 1.0, 1.0)  # with margin 0.5 the grid spans 2 x 2 units
CELL64 = (2 / 64) ** 2


def _targets(smallest_cells, n=100, resolution=64):
    """n regions of 10 cells each except the first, which covers smallest_cells cells at the resolution."""
    t = np.full(n, 10.0 * (2 / resolution) ** 2)
    t[0] = smallest_cells * (2 / resolution) ** 2
    return t


@pytest.fixture(scope="module")
def states():
    return data.load_us_census(population=True)


@pytest.fixture(scope="module")
def districts():
    return data.load_us_census(population=True, level="congressional_district")


def _targets_of(gdf):
    values = gdf["Population"].to_numpy(float)
    return gdf.area.sum() * values / values.sum()


def test_smallest_resolution_is_first_power_of_two_with_enough_cells():
    assert smallest_resolution(BOUNDS, _targets(3.0)) == 64
    assert smallest_resolution(BOUNDS, _targets(2.0)) == 128  # 2 cells at 64 is 8 at 128
    assert smallest_resolution(BOUNDS, _targets(0.1)) == 512  # 0.1 cells at 64 is 6.4 at 512


def test_zero_targets_are_ignored():
    t = np.concatenate([_targets(3.0), [0.0]])
    assert smallest_resolution(BOUNDS, t) == 64


def test_empty_targets_have_no_resolution():
    assert smallest_resolution(BOUNDS, np.zeros(3)) is None


def test_auto_start_is_limited_to_the_maximum():
    assert auto_start(BOUNDS, _targets(0.001)) == MAX_START
    assert auto_start(BOUNDS, np.zeros(3)) == MAX_START


def test_auto_levels_double_up_to_the_finest_grid():
    assert auto_levels(128) == 5
    assert auto_levels(512) == 3
    assert auto_levels(MAX_RESOLUTION) == 1
    assert auto_levels(4096) == 1


def test_bundled_data_start_grids(states, districts):
    assert auto_start(states.total_bounds, _targets_of(states)) == 128
    assert auto_start(districts.total_bounds, _targets_of(districts)) == 128


def test_warning_when_coarsest_grid_is_too_coarse():
    with pytest.warns(
        UserWarning, match=r"smallest target region covers 1 cells at the coarsest grid \(64\).*min_resolution=128"
    ):
        check_resolution(BOUNDS, _targets(1.0), 64, 1)


def test_warning_names_the_regions_below_one_cell_at_the_finest_grid():
    t = _targets(0.5)
    t[:5] = 0.5 * CELL64
    with pytest.warns(
        UserWarning, match=r"5 of 100 target regions \(5 %\) are smaller than one cell at the finest grid \(64\)"
    ):
        check_resolution(BOUNDS, t, 64, 1)


def test_no_warning_when_resolved():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_resolution(BOUNDS, _targets(3.0), 64, 3)


def test_few_sub_cell_regions_at_the_finest_grid_do_not_warn_about_it():
    # one region of 0.5 cells at 64 is 8 cells at 128, so only the coarsest-grid message appears
    with pytest.warns(UserWarning) as record:
        check_resolution(BOUNDS, _targets(0.5), 64, 2)
    assert len(record) == 1
    assert "coarsest grid" in str(record[0].message)
    assert "finest grid" not in str(record[0].message)


def test_morph_with_automatic_resolution_converges_without_a_resolution_warning(states):
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Grid resolution")
        cartogram = create_flow_cartogram(states, "Population", options=MorphOptions(grid="auto", show_progress=False))
    assert cartogram.status.value == "converged"
    assert cartogram.options.grid.sx == 128


def test_morph_warns_for_a_too_coarse_explicit_resolution(districts):
    with pytest.warns(UserWarning, match="Grid resolution"):
        create_flow_cartogram(
            districts,
            "Population",
            options=MorphOptions(grid=LadderSpec(min_resolution=64, levels=6), show_progress=False),
        )


def test_levels_auto_with_explicit_resolution(states):
    cartogram = create_flow_cartogram(
        states,
        "Population",
        options=MorphOptions(grid=LadderSpec(min_resolution=256), show_progress=False),
    )
    assert cartogram.options.grid.sx == 256


def test_warning_when_no_grid_up_to_the_maximum_resolves_the_smallest_region():
    with pytest.warns(UserWarning, match=r"no grid up to 2048 does"):
        check_resolution(BOUNDS, _targets(0.001), 512, 3)


def test_single_resolution_morph_warns_for_a_too_coarse_grid(districts):
    with pytest.warns(UserWarning, match=r"covers 0\.68 cells at the grid \(64\).*grid=128") as record:
        create_flow_cartogram(districts, "Population", options=MorphOptions(show_progress=False, grid=64, n_iter=10))
    assert sum("Grid resolution" in str(r.message) for r in record) == 1
    assert record[0].filename == __file__


def test_single_resolution_morph_without_small_regions_does_not_warn(states):
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Grid resolution")
        create_flow_cartogram(states, "Population", options=MorphOptions(show_progress=False))


def test_ladder_warns_once(districts):
    with pytest.warns(UserWarning, match="Grid resolution") as record:
        create_flow_cartogram(
            districts,
            "Population",
            options=MorphOptions(grid=LadderSpec(min_resolution=64, levels=3), show_progress=False),
        )
    assert sum("Grid resolution" in str(r.message) for r in record) == 1


def _squares_on_the_globe(side, corners):
    """Squares of ``side`` degrees as input for the sphere."""
    import geopandas as gpd
    from shapely.geometry import box

    geoms = [box(x, y, x + side, y + side) for x, y in corners]
    return gpd.GeoDataFrame({"v": np.arange(1.0, len(geoms) + 1)}, geometry=geoms, crs=4326)


def _sphere_message(gdf, grid=None):
    options = MorphOptions(grid=grid, n_iter=1, show_progress=False)
    with pytest.warns(UserWarning, match="Grid resolution") as record:
        create_flow_cartogram(gdf, "v", options=options, projection="sphere")
    (message,) = [str(w.message) for w in record if str(w.message).startswith("Grid resolution")]
    return message


@pytest.mark.filterwarnings("ignore")
def test_sphere_suggests_a_grid_of_the_globe_and_a_flat_projection_for_a_local_input():
    gdf = _squares_on_the_globe(1.0, [(0, 0), (1, 0)])
    message = _sphere_message(gdf)
    assert "(grid=1024; for this local input a flat projection" in message
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Grid resolution")
        create_flow_cartogram(gdf, "v", options=MorphOptions(grid=1024, show_progress=False), projection="sphere")


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(("side", "suggestion"), [(1.0, "(grid=1024)"), (0.01, "(no grid up to 2048 does)")])
def test_sphere_names_no_flat_projection_for_a_wide_input(side, suggestion):
    message = _sphere_message(_squares_on_the_globe(side, [(-120, 0), (0, 0), (120, 0)]))
    assert suggestion in message
    assert "flat projection" not in message
    assert "may not reach their target areas" in message or side == 1.0


class TestSegmentCheck:
    """Segments that will outgrow the finest grid when their region is enlarged are reported with a densification."""

    @staticmethod
    def _squares(n_vertices_per_side, n=40):
        """n unit squares in a row whose sides have the given number of segments."""
        import shapely

        geoms = []
        for k in range(n):
            t = np.linspace(0.0, 1.0, n_vertices_per_side + 1)
            ring = (
                [(k + x, 0.0) for x in t]
                + [(k + 1.0, y) for y in t[1:]]
                + [(k + x, 1.0) for x in t[::-1][1:]]
                + [(k, y) for y in t[::-1][1:-1]]
            )
            geoms.append(shapely.Polygon(ring))
        return geoms

    def test_sparse_vertices_in_a_region_that_grows_warn_with_a_suggestion(self):
        geoms = self._squares(1)
        targets = np.full(len(geoms), 1.0)
        targets[0] = 100.0  # one region grows tenfold in length
        with pytest.warns(UserWarning, match=r"Vertex density.*max_segment_length=(\d|\.)+"):
            check_segments(geoms, targets, cell=0.05)

    def test_suggested_length_keeps_the_longest_expected_segment_within_the_limit(self):
        geoms = self._squares(1)
        targets = np.full(len(geoms), 1.0)
        targets[0] = 100.0
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            check_segments(geoms, targets, cell=0.05)
        suggestion = float(str(caught[0].message).split("max_segment_length=")[1].rstrip(")."))
        assert suggestion * 10.0 == pytest.approx(SEGMENT_CELLS * 0.05, rel=0.02)

    def test_dense_vertices_do_not_warn(self):
        geoms = self._squares(100)
        targets = np.full(len(geoms), 1.0)
        targets[0] = 100.0
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            check_segments(geoms, targets, cell=0.05)

    def test_regions_that_keep_their_size_do_not_warn(self):
        geoms = self._squares(1)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            check_segments(geoms, np.ones(len(geoms)), cell=0.5)

    def test_shrinking_regions_are_not_stretched(self):
        geoms = self._squares(1)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            check_segments(geoms, np.full(len(geoms), 0.01), cell=0.5)

    def test_a_few_long_segments_among_many_do_not_warn(self):
        geoms = self._squares(1)
        dense = self._squares(200, n=1)[0]
        targets = np.ones(len(geoms) + 1)
        targets[0] = 100.0
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            check_segments([dense, *geoms[:1]], targets[:2], cell=0.05)

    def test_bundled_states_do_not_warn_and_districts_do(self, states, districts):
        for gdf, expect in ((states, False), (districts, True)):
            values = gdf["Population"].to_numpy(float)
            targets = gdf.area.sum() * values / values.sum()
            minx, miny, maxx, maxy = gdf.total_bounds
            cell = 2 * max(maxx - minx, maxy - miny) / 2048
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                check_segments(gdf.geometry, targets, cell)
            assert any("Vertex density" in str(w.message) for w in caught) is expect

    def test_ladder_reports_the_input_once_before_the_levels(self, districts):
        with pytest.warns(UserWarning, match="Vertex density") as caught:
            create_flow_cartogram(
                districts,
                "Population",
                options=MorphOptions(
                    grid=LadderSpec(min_resolution=64, levels=6), area_scale=1e-6, n_iter=2, show_progress=False
                ),
            )
        assert sum("Vertex density" in str(w.message) for w in caught) == 1

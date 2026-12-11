"""Tiles on the sphere: the icosahedral hexagon grid and the tile layout with ``projection="sphere"``."""

import matplotlib

matplotlib.use("Agg")

import geopandas as gpd
import numpy as np
import pytest
import shapely

from carto_flow import create_symbol_cartogram, plot_globe
from carto_flow.data import load_world
from carto_flow.symbol_cartogram import TileLayout, TileLayoutOptions
from carto_flow.symbol_cartogram.layouts.tiles import _sphere_grid as sg

GRIDS = [(1, 0), (2, 0), (1, 1), (2, 1), (3, 0), (3, 2)]


@pytest.fixture(scope="module")
def europe():
    world = load_world()
    return world[world.continent == "Europe"]


@pytest.fixture(scope="module")
def europe_result(europe):
    return create_symbol_cartogram(europe, "pop_est", layout="tiles", projection="sphere", show_progress=False)


@pytest.mark.parametrize(("m", "n"), GRIDS)
def test_tile_count_and_valence(m, n):
    grid = sg.build_grid(m, n)
    count = 10 * (m * m + m * n + n * n) + 2
    assert len(grid.centers) == count == sg.tile_count(m, n)
    valence = np.array([len(x) for x in grid.neighbors])
    assert (valence == 5).sum() == 12
    assert (valence == 6).sum() == count - 12
    for t, around in enumerate(grid.neighbors):
        assert len(grid.polygons[t]) == len(around)
        assert all(t in grid.neighbors[u] for u in around)


@pytest.mark.parametrize(("m", "n"), GRIDS)
def test_tiles_cover_the_sphere_once(m, n):
    grid = sg.build_grid(m, n)
    assert grid.areas.sum() == pytest.approx(4.0 * np.pi, rel=1e-9)
    # Euler: a polyhedron with 2 * (tiles - 2) corners and 3 * (tiles - 2) edges
    corners = np.unique(np.round(np.vstack(grid.polygons), 7), axis=0)
    assert len(corners) == 2 * (len(grid.centers) - 2)
    assert sum(len(x) for x in grid.neighbors) == 6 * (len(grid.centers) - 2)


def test_grid_indices_is_the_smallest_grid():
    assert sg.grid_indices(12) == (1, 0)
    assert sg.grid_indices(13) == (1, 1)
    assert sg.grid_indices(177) == (3, 2)
    for minimum in (50, 177, 612, 1000):
        m, n = sg.grid_indices(minimum)
        assert sg.tile_count(m, n) >= minimum
        smaller = [
            sg.tile_count(a, b) for a in range(1, 12) for b in range(a + 1) if sg.tile_count(a, b) < sg.tile_count(m, n)
        ]
        assert all(count < minimum for count in smaller)


def test_equalizing_reduces_the_area_spread():
    before = sg.area_spread(sg.build_grid(6, 3, equalize=False))
    after = sg.area_spread(sg.build_grid(6, 3))
    assert after["std"] < before["std"] / 2
    assert after["min"] > 0.78 and after["max"] < 1.1 and after["std"] < 0.05


def test_lonlat_tiles_split_at_180_and_cover_the_map():
    grid = sg.build_grid(3, 2)  # a pentagon on each pole
    tiles = sg.tile_polygons_lonlat(grid)
    assert all(t.is_valid and not t.is_empty for t in tiles)
    xmin, ymin, xmax, ymax = shapely.total_bounds(np.array(tiles, dtype=object))
    assert (xmin, ymin, xmax, ymax) == pytest.approx((-180, -90, 180, 90), abs=1e-6)
    # the map is a rectangle of 360 by 180 degrees, so the tiles leave no gap and overlap only by the edge points
    assert sum(t.area for t in tiles) == pytest.approx(360 * 180, rel=0.01)
    assert shapely.union_all(tiles).area == pytest.approx(360 * 180, rel=0.01)
    poles = [k for k, c in enumerate(grid.centers) if abs(c[2]) > 0.999]
    assert len(poles) == 2
    assert all(len(grid.neighbors[k]) == 5 for k in poles)


def test_layout_is_a_valid_matching(europe, europe_result):
    layout = europe_result.layout_result
    n = len(europe)
    assert layout.projection == "sphere"
    assert len(set(layout.assignments.tolist())) == n  # one tile each, no tile twice
    assert layout.metrics.algorithm.regions_correct == n
    assert len(europe_result.symbols) == n
    used = layout.tiles_gdf[layout.tiles_gdf.geometry_id >= 0]
    assert sorted(used.geometry_id) == list(range(n))
    assert layout.metrics.algorithm.n_tiles >= n
    assert europe_result.symbols.geometry.is_valid.all()


def test_layout_keeps_most_neighbors(europe_result):
    kept, pairs = europe_result.layout_result.metrics.neighbors_kept
    assert pairs > 0
    assert kept / pairs > 0.6


def test_resolution_and_scale_choose_the_grid(europe):
    run = lambda **kwargs: create_symbol_cartogram(
        europe, "pop_est", layout=TileLayout(**kwargs), projection="sphere", show_progress=False
    )
    assert run(resolution=(7, 0)).layout_result.metrics.algorithm.n_tiles == 492
    with pytest.raises(ValueError, match="tiles for 39 regions"):
        run(resolution=(1, 0))


def test_unsupported_options_raise(europe):
    for kwargs in ({"compactness": 0.5}, {"components": "connected"}, {"tiling": "square"}):
        with pytest.raises(ValueError, match="does not support"):
            create_symbol_cartogram(europe, "pop_est", layout=TileLayout(**kwargs), projection="sphere")
    with pytest.raises(ValueError, match="does not support"):
        create_symbol_cartogram(europe, "pop_est", layout="tiles", projection="sphere", group_by="continent")


def test_symbols_draw_on_the_globe(europe_result):
    ax = plot_globe(europe_result).ax
    assert ax is not None
    options = TileLayoutOptions(resolution=(2, 1))
    assert options.resolution == (2, 1)
    with pytest.raises(ValueError, match="resolution"):
        TileLayoutOptions(resolution=(0, 1)).validate()
    assert isinstance(gpd.GeoDataFrame(europe_result.symbols), gpd.GeoDataFrame)


def test_auto_falls_back_to_the_plane_with_a_warning_that_names_the_cause():
    world = load_world()
    with pytest.warns(UserWarning, match="does not support compactness"):
        result = create_symbol_cartogram(world, "pop_est", layout=TileLayout(compactness=0.5), show_progress=False)
    assert result.layout_result.projection != "sphere"


def test_auto_uses_the_sphere_grid_for_the_world():
    world = load_world()
    result = create_symbol_cartogram(world, "pop_est", layout="tiles", show_progress=False)
    assert result.layout_result.projection == "sphere"
    assert result.layout_result.metrics.algorithm.tiling.startswith("sphere_hexagon")

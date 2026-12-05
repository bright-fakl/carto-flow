"""One tile per region in TileLayout: the integer program around the shape-aware assignment."""

from __future__ import annotations

import warnings

import geopandas as gpd
import numpy as np
import pytest
from scipy.optimize import OptimizeResult
from shapely.geometry import box

from carto_flow.symbol_cartogram import TileLayout, create_symbol_cartogram
from carto_flow.symbol_cartogram.layouts.tiles import _single


def _grid(nx: int, ny: int, x0: float = 0.0, y0: float = 0.0) -> list:
    return [box(x0 + i, y0 + j, x0 + i + 1, y0 + j + 1) for j in range(ny) for i in range(nx)]


def _tiles(geoms, **options) -> np.ndarray:
    """Tile index of each geometry, and the tiling result."""
    gdf = gpd.GeoDataFrame(geometry=geoms)
    lr = create_symbol_cartogram(gdf, layout=TileLayout(**options), show_progress=False).layout_result
    centers = np.asarray(lr.tiling_result.centers)
    pos = np.array([t.position for t in lr.transforms])
    tile = np.argmin(((pos[:, None] - centers[None]) ** 2).sum(-1), axis=1)
    out = np.empty(len(geoms), dtype=int)
    out[lr.source_indices] = tile
    return out, lr.tiling_result


def _touch(tiling, a: int, b: int) -> bool:
    adjacency = tiling.adjacency.tocsr()
    return b in adjacency.indices[adjacency.indptr[a] : adjacency.indptr[a + 1]]


@pytest.mark.parametrize("tiling", ["hexagon", "square", "triangle"])
def test_every_region_gets_its_own_tile(tiling):
    tile_of, _ = _tiles(_grid(5, 4), tiling=tiling)
    assert len(set(tile_of.tolist())) == 20


def test_a_chain_of_regions_stays_connected_and_in_order():
    tile_of, tiling = _tiles(_grid(6, 1))
    assert all(_touch(tiling, tile_of[i], tile_of[i + 1]) for i in range(5))
    x = np.asarray(tiling.centers)[tile_of, 0]
    assert np.all(np.diff(x) > 0)


def test_separate_land_masses_do_not_touch_the_largest():
    mainland = _grid(4, 4)
    island = _grid(2, 1, x0=5.5, y0=1.0)
    tile_of, tiling = _tiles(mainland + island)
    assert not any(_touch(tiling, tile_of[a], tile_of[b]) for a in range(16) for b in (16, 17))
    assert _touch(tiling, tile_of[16], tile_of[17])


def test_bridges_are_the_pairs_whose_removal_splits_the_graph():
    # a triangle 0-1-2 with a tail 2-3-4
    assert _single._bridges(5, [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4)]) == {(2, 3), (3, 4)}


def test_coast_share_and_direction():
    share, direction = _single._coasts(_grid(3, 3), 1.0)
    assert share[4] < 0.1  # the center is surrounded
    assert share[5] > 0.2  # middle of the right edge
    assert direction[5][0] > 0.9


def test_only_nearby_small_land_masses_form_an_island_group():
    # a land mass of two regions, two islands 0.3 apart and one far away
    geoms = [box(0, 0, 10, 10), box(0, 10, 10, 11), box(20, 0, 21, 1), box(21.3, 0, 22.3, 1), box(40, 0, 41, 1)]
    part = np.array([0, 0, 1, 2, 3])
    groups = _single._island_groups(geoms, part, 1.0)
    assert groups[0] == groups[1] == -1
    assert groups[2] == groups[3] != groups[4]


@pytest.mark.parametrize("options", [{"compactness": 0.2}, {"components": "connected"}])
def test_options_of_tile_counts_and_groups_warn_when_ignored(options):
    with pytest.warns(UserWarning, match="apply only with tile_count or group_by"):
        _tiles(_grid(3, 3), **options)


def test_default_options_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        _tiles(_grid(3, 3))


def test_without_a_solution_the_linear_assignment_is_kept(monkeypatch):
    monkeypatch.setattr(_single, "milp", lambda *a, **k: OptimizeResult(x=None, status=1))
    with pytest.warns(UserWarning, match="no solution"):
        tile_of, _ = _tiles(_grid(4, 3))
    assert len(set(tile_of.tolist())) == 12


def test_a_solve_at_the_time_limit_warns(monkeypatch):
    monkeypatch.setattr(_single, "_TIME_LIMIT", 0.0)
    monkeypatch.setattr(_single, "milp", lambda *a, **k: OptimizeResult(x=None, status=1))
    with pytest.warns(UserWarning, match="time limit"):
        _tiles(_grid(3, 3))

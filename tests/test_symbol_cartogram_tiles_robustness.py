"""Row-order invariance, size guard and metrics of TileLayout."""

from __future__ import annotations

import re
import warnings

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import MultiPolygon, box

from carto_flow.data import load_us_census, load_world
from carto_flow.symbol_cartogram import SquareTiling, TileLayout, create_symbol_cartogram
from carto_flow.symbol_cartogram.layouts import tiles


def _grid(nx: int, ny: int) -> list:
    return [box(i, j, i + 1, j + 1) for j in range(ny) for i in range(nx)]


def _by_row(result, frame_rows: np.ndarray) -> dict[int, tuple]:
    """Tile centers of each input row, with row ``i`` of the run labeled ``frame_rows[i]``."""
    lr = result.layout_result
    pos = np.round(np.array([t.position for t in lr.transforms]), 3)
    return {
        int(frame_rows[g]): tuple(sorted(map(tuple, pos[lr.source_indices == g].tolist())))
        for g in sorted(set(lr.source_indices.tolist()))
    }


@pytest.fixture(scope="module")
def europe_subset():
    w = load_world()
    g = w[w.continent == "Europe"].to_crs("EPSG:3035")
    keep = ["France", "Germany", "Spain", "Italy", "Poland", "Norway", "Sweden", "Finland", "United Kingdom"]
    keep += ["Ireland", "Iceland", "Austria", "Switzerland", "Belgium", "Netherlands", "Denmark", "Portugal"]
    return g[g["name"].isin(keep)].reset_index(drop=True)


@pytest.mark.parametrize(
    "options",
    [{}, {"tiling": "square"}],
)
def test_result_does_not_depend_on_row_order(europe_subset, options):
    perm = np.random.RandomState(3).permutation(len(europe_subset))
    shuffled = europe_subset.iloc[perm].reset_index(drop=True)
    a = create_symbol_cartogram(europe_subset, layout=TileLayout(**options), show_progress=False)
    b = create_symbol_cartogram(shuffled, layout=TileLayout(**options), show_progress=False)
    assert _by_row(a, np.arange(len(europe_subset))) == _by_row(b, perm)


def test_states_do_not_depend_on_row_order():
    states = load_us_census(population=True, contiguous_only=True).reset_index(drop=True)
    perm = np.random.RandomState(5).permutation(len(states))
    shuffled = states.iloc[perm].reset_index(drop=True)
    a = create_symbol_cartogram(states, layout=TileLayout(), show_progress=False)
    b = create_symbol_cartogram(shuffled, layout=TileLayout(), show_progress=False)
    assert _by_row(a, np.arange(len(states))) == _by_row(b, perm)


def test_group_by_does_not_depend_on_row_order():
    groups = [f"g{(i // 2) % 3 + 3 * (j // 3)}" for j in range(6) for i in range(6)]
    gdf = gpd.GeoDataFrame({"g": groups}, geometry=_grid(6, 6))
    perm = np.random.RandomState(1).permutation(36)
    shuffled = gdf.iloc[perm].reset_index(drop=True)
    kwargs = {"group_by": "g", "layout": TileLayout(compactness=0.6), "show_progress": False}
    a = create_symbol_cartogram(gdf, **kwargs)
    b = create_symbol_cartogram(shuffled, **kwargs)
    assert _by_row(a, np.arange(36)) == _by_row(b, perm)


def test_memory_guard_warns(monkeypatch):
    import carto_flow.symbol_cartogram.layouts.tiles as tiles

    monkeypatch.setattr(tiles, "_MEMORY_WARNING_BYTES", 1.0)
    gdf = gpd.GeoDataFrame({"n": [2] * 9}, geometry=_grid(3, 3))
    with pytest.warns(UserWarning, match="dense matrices"):
        create_symbol_cartogram(gdf, tile_count="n", layout=TileLayout(compactness=0.5), show_progress=False)


def test_metrics_report_the_tiling_name():
    gdf = gpd.GeoDataFrame({"v": range(9)}, geometry=_grid(3, 3))
    for tiling, name in ((SquareTiling(), "SquareTiling"), ("square", "square")):
        r = create_symbol_cartogram(gdf, layout=TileLayout(tiling=tiling), show_progress=False)
        assert r.layout_result.metrics.algorithm.tiling == name


@pytest.mark.parametrize("components", ["connected", "spaced"])
def test_attached_parts_stay_near_with_many_spare_tiles(components):
    # Two blocks of squares with water between them, in a window widened by a far third block.
    left = [box(i, j, i + 1, j + 1) for j in range(3) for i in range(3)]
    right = [box(i, j, i + 1, j + 1) for j in range(2) for i in (5, 6)]
    far = [box(30, 20, 31, 21)]
    gdf = gpd.GeoDataFrame({"n": [2] + [1] * 13}, geometry=left + right + far)
    spread = {}
    for c in (0.0, 1.0):
        lr = create_symbol_cartogram(
            gdf, tile_count="n", layout=TileLayout(compactness=c, components=components), show_progress=False
        ).layout_result
        pos = np.array([t.position for t in lr.transforms])
        left_tiles = lr.source_indices < 9
        right_tiles = (lr.source_indices >= 9) & (lr.source_indices < 13)
        spread[c] = float(np.hypot(*(pos[right_tiles].mean(0) - pos[left_tiles].mean(0))))
    assert spread[0.0] <= spread[1.0] + 2.0


def test_warns_about_a_part_far_from_the_rest():
    squares = _grid(3, 3)
    squares[0] = MultiPolygon([squares[0], box(-30, 0, -29, 1)])
    with pytest.warns(UserWarning, match="part far from the largest"):
        create_symbol_cartogram(gpd.GeoDataFrame(geometry=squares), layout=TileLayout(), show_progress=False)


def _spread_specks() -> gpd.GeoDataFrame:
    """Regions of 0.3 degrees spread over the earth: tiles of their size need a lattice of 400,000."""
    points = [(x, y) for x in (-150, -90, -30, 30, 90, 150) for y in (-50, 0, 50)]
    boxes = [box(x, y, x + 0.3, y + 0.3) for x, y in points]
    return gpd.GeoDataFrame({"n": [1] * len(boxes)}, geometry=boxes, crs="EPSG:4326")


@pytest.mark.parametrize("crs", ["EPSG:4326", "EPSG:8857"])
@pytest.mark.parametrize("kwargs", [{}, {"tile_count": "n"}], ids=["one", "count"])
def test_a_lattice_too_large_for_the_extent_is_rejected(crs, kwargs):
    gdf = _spread_specks().to_crs(crs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with pytest.raises(ValueError, match="Use a tile_scale of at least"):
            create_symbol_cartogram(gdf, layout=TileLayout(), show_progress=False, **kwargs)


@pytest.mark.parametrize("limit", [300, 700, 3000])
def test_the_suggested_tile_scale_fits_the_lattice_limit(monkeypatch, limit):
    monkeypatch.setattr(tiles, "_MAX_LATTICE", limit)
    gdf = _spread_specks().to_crs("EPSG:8857")
    with pytest.raises(ValueError, match="at least") as error:
        create_symbol_cartogram(gdf, layout=TileLayout(), show_progress=False)
    scale = float(re.search(r"tile_scale of at least ([\d.e+]+)", str(error.value)).group(1))
    result = create_symbol_cartogram(gdf, layout=TileLayout(tile_scale=scale), show_progress=False)
    assert result.layout_result.metrics.algorithm.regions_correct == len(gdf)


def test_large_single_tile_matrices_warn(monkeypatch):
    monkeypatch.setattr(tiles, "_MEMORY_WARNING_BYTES", 1.0)
    gdf = gpd.GeoDataFrame(geometry=_grid(3, 3))
    with pytest.warns(UserWarning, match="dense matrices"):
        create_symbol_cartogram(gdf, layout=TileLayout(), show_progress=False)

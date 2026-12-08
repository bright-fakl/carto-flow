"""Saved grid and mosaic cartograms load as tile results; tile results save and load.

``tests/data/saved_cartogram.json`` is a grid cartogram saved by carto-flow 2.0. ``tests/data/saved_cartogram_mosaic.json``
is a mosaic cartogram of nine unit squares (tile counts 4, 5, 3, 6, 4, 5, 3, 4, 6, no pre-morph) saved by the code
before the tile layout was decoupled from the mosaic layout.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pytest
from shapely.geometry import box

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from carto_flow.symbol_cartogram import SymbolCartogram, TileLayout, create_symbol_cartogram, plot_tiling
from carto_flow.symbol_cartogram.layouts import LayoutResult, TileLayoutResult

DATA = Path(__file__).parent / "data"

FIXTURES = [("saved_cartogram.json", "grid", 9), ("saved_cartogram_mosaic.json", "mosaic", 40)]


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.mark.parametrize(("file", "layout_type", "n_symbols"), FIXTURES)
def test_saved_result_loads_as_a_tile_result(file, layout_type, n_symbols):
    loaded = SymbolCartogram.load(DATA / file)
    lr = loaded.layout_result
    assert type(lr) is TileLayoutResult
    assert lr.layout_type == layout_type
    assert len(loaded.symbols) == len(lr.transforms) == n_symbols
    assert lr.tiling_result is not None
    assert lr.assignments is not None
    # not stored in the file, not recomputed
    assert lr.metrics is None
    assert lr.tiles_gdf is None
    assert lr.allowed_tile_indices is None


@pytest.mark.parametrize(("file", "layout_type", "n_symbols"), FIXTURES)
def test_loaded_result_plots_and_restyles(file, layout_type, n_symbols):
    loaded = SymbolCartogram.load(DATA / file)
    assert loaded.plot() is not None
    assert plot_tiling(loaded).assigned_tiles is not None
    # nothing is known about the allowed tiles: show_allowed draws the tiles as without it
    assert loaded.plot_tiling(show_allowed=True, show_symbols=False).allowed_tiles is None
    again = loaded.restyle(symbol="circle")
    assert len(again.symbols) == n_symbols
    assert again.layout_result.layout_type == layout_type


@pytest.mark.parametrize(("file", "layout_type", "n_symbols"), FIXTURES)
def test_loaded_result_round_trips(file, layout_type, n_symbols, tmp_path):
    loaded = SymbolCartogram.load(DATA / file)
    loaded.save(tmp_path / "again.json")
    again = SymbolCartogram.load(tmp_path / "again.json")
    assert type(again.layout_result) is TileLayoutResult
    assert again.layout_result.layout_type == layout_type
    np.testing.assert_array_equal(again.layout_result.assignments, loaded.layout_result.assignments)
    np.testing.assert_allclose(again.layout_result.positions, loaded.layout_result.positions)


@pytest.mark.parametrize("layout_type", ["grid", "mosaic"])
def test_from_serialized_maps_grid_and_mosaic_to_tile_results(layout_type):
    loaded = SymbolCartogram.load(DATA / "saved_cartogram.json")
    data = loaded.layout_result.serialize()
    data["layout_type"] = layout_type
    restored = LayoutResult.from_serialized(data)
    assert type(restored) is TileLayoutResult
    assert restored.layout_type == layout_type


def _tile_cartogram():
    geoms = [box(c, r, c + 1, r + 1) for r in range(3) for c in range(3)]
    gdf = gpd.GeoDataFrame({"n": [4, 5, 3, 6, 4, 5, 3, 4, 6]}, geometry=geoms)
    return create_symbol_cartogram(gdf, tile_count="n", layout=TileLayout(compactness=0.5), show_progress=False)


def test_tile_result_round_trips(tmp_path):
    result = _tile_cartogram()
    result.save(tmp_path / "tiles.json")
    loaded = SymbolCartogram.load(tmp_path / "tiles.json")
    lr = loaded.layout_result
    assert type(lr) is TileLayoutResult
    assert lr.layout_type == "tiles"
    np.testing.assert_array_equal(lr.assignments, result.layout_result.assignments)
    assert loaded.plot_tiling(show_symbols=False).assigned_tiles is not None


def test_plot_tiling_show_allowed_marks_the_allowed_tiles():
    result = _tile_cartogram()
    lr = result.layout_result
    plain = result.plot_tiling(show_symbols=False)
    marked = result.plot_tiling(show_allowed=True, allowed_edgecolor="red", show_symbols=False)
    assert plain.allowed_tiles is None
    assert plain.assigned_tiles is not None
    # all allowed tiles are drawn with the edge color; the assigned ones are in the same collections
    assert marked.assigned_tiles is None
    n_allowed = len(lr.allowed_tile_indices)
    n_assigned = len(lr.assignments)
    n_marked = sum(
        len(c.get_paths()) for c in marked.ax.collections if tuple(c.get_edgecolor()[0][:3]) == (1.0, 0.0, 0.0)
    )
    assert n_marked == n_allowed
    assert set(lr.assignments.tolist()) <= set(lr.allowed_tile_indices.tolist())
    assert n_assigned <= n_allowed


def test_tile_result_has_no_pool_fields():
    lr = _tile_cartogram().layout_result
    assert not hasattr(lr, "core_tile_indices")
    assert not hasattr(lr, "pool_tile_indices")
    assert lr.allowed_tile_indices is not None

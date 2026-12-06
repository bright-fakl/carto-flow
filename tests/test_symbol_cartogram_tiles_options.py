"""Options of TileLayout that apply to every input: sizes, symbol order, group labels, compactness, components."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import box

from carto_flow.symbol_cartogram import TileLayout, create_symbol_cartogram


def _grid(nx: int, ny: int, x0: float = 0.0, y0: float = 0.0) -> list:
    return [box(x0 + i, y0 + j, x0 + i + 1, y0 + j + 1) for j in range(ny) for i in range(nx)]


def _run(gdf, layout=None, **kwargs):
    return create_symbol_cartogram(gdf, layout=layout or TileLayout(), show_progress=False, **kwargs)


def _scales(result) -> np.ndarray:
    return np.array([t.scale for t in result.layout_result.transforms])


def _by_region(result, n: int) -> list[np.ndarray]:
    """Symbol scales of each region."""
    src = result.layout_result.source_indices
    scales = _scales(result)
    return [scales[src == g] for g in range(n)]


# ---------------------------------------------------------------- tile-level sizes


def _single_input():
    geoms = _grid(5, 4)
    return gpd.GeoDataFrame({"v": np.linspace(1.0, 16.0, 20)}, geometry=geoms)


def _grouped_input():
    return gpd.GeoDataFrame({"v": np.linspace(1.0, 16.0, 20), "g": [i // 5 for i in range(20)]}, geometry=_grid(5, 4))


def _counted_input():
    geoms = _grid(4, 3)
    return gpd.GeoDataFrame({"v": np.arange(1.0, 13.0), "n": [1, 2, 3] * 4}, geometry=geoms)


@pytest.mark.parametrize(
    ("make", "kwargs"),
    [(_single_input, {}), (_grouped_input, {"group_by": "g"}), (_counted_input, {"tile_count": "n"})],
)
def test_total_normalization_enlarges_the_tiles_when_sizes_differ(make, kwargs):
    gdf = make()
    by_max = _run(gdf, size="v", size_normalization="max", **kwargs).layout_result
    by_total = _run(gdf, size="v", size_normalization="total", **kwargs).layout_result
    default = _run(gdf, size="v", **kwargs).layout_result
    assert by_total.metrics.algorithm.tile_size > 1.2 * by_max.metrics.algorithm.tile_size
    assert default.metrics.algorithm.tile_size == pytest.approx(by_max.metrics.algorithm.tile_size)
    # the largest symbol fills its tile in both
    assert _scales(_run(gdf, size="v", size_normalization="total", **kwargs)).max() == pytest.approx(1 / 1.05)


def test_the_default_tile_has_the_mean_area_of_a_needed_tile():
    gdf = _single_input()
    tile = _run(gdf, size="v").layout_result.metrics.algorithm.tile_size
    reference = _run(gdf).layout_result.metrics.algorithm.tile_size
    assert tile == pytest.approx(reference)


def test_equal_sizes_give_the_same_tile_for_both_normalizations():
    gdf = _single_input()
    a = _run(gdf, size_normalization="max").layout_result.metrics.algorithm.tile_size
    b = _run(gdf, size_normalization="total").layout_result.metrics.algorithm.tile_size
    assert a == pytest.approx(b)


def test_total_normalization_with_a_given_tile_size_keeps_that_size():
    gdf = _single_input()
    result = _run(gdf, TileLayout(tile_size=0.9), size="v", size_normalization="total")
    assert result.layout_result.metrics.algorithm.tile_size == pytest.approx(0.9)


def test_symbols_follow_their_sizes_relative_to_the_largest():
    gdf = _single_input()
    result = _run(gdf, size="v")
    scales = np.array([s[0] for s in _by_region(result, 20)])
    expected = np.sqrt(gdf["v"].to_numpy() / gdf["v"].max()) / 1.05
    assert np.allclose(scales, expected)


def test_tile_count_copied_expansion_draws_equal_symbols():
    result = _run(_counted_input(), tile_count="n")
    assert np.allclose(_scales(result), 1 / 1.05)


def test_tile_count_shared_expansion_shrinks_the_symbols_of_regions_with_several_tiles():
    gdf = _counted_input()
    result = _run(gdf, tile_count="n", tile_size_expansion="shared")
    per_region = _by_region(result, 12)
    for g, k in enumerate(gdf["n"]):
        assert np.allclose(per_region[g], 1 / np.sqrt(k) / 1.05)


def test_tile_count_shared_expansion_with_a_size_column_scales_each_region_by_its_size_and_count():
    gdf = _counted_input()
    result = _run(gdf, size="v", tile_count="n", tile_size_expansion="shared")
    s = np.sqrt(gdf["v"].to_numpy() / gdf["n"].to_numpy())
    expected = s / s.max() / 1.05
    got = np.array([x[0] for x in _by_region(result, 12)])
    assert np.allclose(got, expected)


# ---------------------------------------------------------------- symbol order and group labels


@pytest.mark.parametrize(
    ("make", "kwargs"),
    [(_single_input, {}), (_grouped_input, {"group_by": "g"}), (_counted_input, {"tile_count": "n"})],
)
def test_symbols_follow_the_input_rows(make, kwargs):
    gdf = make()
    result = _run(gdf, **kwargs)
    original = result.symbols["original_index"].to_numpy()
    assert (np.diff(original) >= 0).all()
    if not kwargs.get("tile_count"):
        assert original.tolist() == list(range(len(gdf)))
    else:
        assert np.bincount(original, minlength=len(gdf)).tolist() == gdf["n"].tolist()
    # tiles_gdf follows the same order as the symbols
    assert result.layout_result.tiles_gdf["geometry_id"].tolist() == original.tolist()


@pytest.mark.parametrize(
    ("make", "kwargs"),
    [(_single_input, {}), (_grouped_input, {"group_by": "g"}), (_counted_input, {"tile_count": "n"})],
)
def test_displacement_vectors_belong_to_the_symbols(make, kwargs):
    gdf = make()
    result = _run(gdf, **kwargs)
    vectors = result.get_displacement_vectors()
    assert vectors.shape == (len(result.symbols), 2)
    assert np.allclose(np.hypot(*vectors.T), result.symbols["_displacement"].to_numpy())
    origin = np.array([gdf.geometry[i].centroid.coords[0] for i in result.symbols["original_index"]])
    symbol = result.symbols[["_symbol_x", "_symbol_y"]].to_numpy()
    assert np.allclose(vectors, symbol - origin)


def test_group_index_with_tile_count_is_the_region():
    result = _run(_counted_input(), tile_count="n")
    assert result.symbols["group_index"].tolist() == result.symbols["original_index"].tolist()


def test_group_index_with_group_by_is_the_group():
    gdf = _grouped_input()
    result = _run(gdf, group_by="g")
    assert result.symbols["group_index"].tolist() == gdf["g"].tolist()


def test_no_group_index_without_grouping():
    assert "group_index" not in _run(_single_input()).symbols.columns

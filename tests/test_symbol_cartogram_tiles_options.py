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


_INPUTS = [(_single_input, {}), (_grouped_input, {"group_by": "g"}), (_counted_input, {"tile_count": "n"})]


@pytest.mark.parametrize(("make", "kwargs"), _INPUTS)
def test_the_default_tile_covers_the_input_whatever_the_normalization(make, kwargs):
    gdf = make()
    sizes = {
        norm: _run(gdf, size="v", size_normalization=norm, **kwargs).layout_result.metrics.algorithm.tile_size
        for norm in ("max", "total")
    }
    assert sizes["max"] == pytest.approx(sizes["total"])
    assert sizes["max"] == pytest.approx(_run(gdf, **kwargs).layout_result.metrics.algorithm.tile_size)


@pytest.mark.parametrize(("make", "kwargs"), _INPUTS)
def test_max_normalization_lets_the_largest_symbol_fill_its_tile(make, kwargs):
    result = _run(make(), size="v", size_normalization="max", **kwargs)
    assert _scales(result).max() == pytest.approx(1 / 1.05, rel=1e-6)


@pytest.mark.parametrize(("make", "kwargs"), _INPUTS)
def test_total_normalization_gives_symbols_with_the_area_of_the_input(make, kwargs):
    gdf = make()
    result = _run(gdf, size="v", size_normalization="total", **kwargs)
    # radius of a symbol in input units: scale * (1 + spacing) * radius of the default tile
    tile_area = gdf.geometry.area.sum() / len(result.symbols)
    radius = _scales(result) * 1.05 * np.sqrt(tile_area / np.pi)
    assert np.pi * (radius**2).sum() == pytest.approx(gdf.geometry.area.sum())
    assert _scales(result).max() > 1 / 1.05  # the largest symbols exceed their tiles


@pytest.mark.parametrize(("make", "kwargs"), _INPUTS)
@pytest.mark.parametrize("norm", ["max", "total"])
def test_tile_scale_scales_the_tile_area_and_the_symbols_with_it(make, kwargs, norm):
    gdf = make()
    default = _run(gdf, size="v", size_normalization=norm, **kwargs)
    big = _run(gdf, TileLayout(tile_scale=2.25), size="v", size_normalization=norm, **kwargs)
    area = big.layout_result.tiles_gdf.geometry.area.mean() / default.layout_result.tiles_gdf.geometry.area.mean()
    assert area == pytest.approx(2.25)
    # the fraction of the tile that a symbol takes is the same, so the drawn symbol area grows with the tile area
    for g in range(len(gdf)):
        a = default.symbols.loc[default.symbols["original_index"] == g, "_symbol_size"].to_numpy()
        b = big.symbols.loc[big.symbols["original_index"] == g, "_symbol_size"].to_numpy()
        assert np.allclose(b, 1.5 * a[0])  # sizes are lengths: sqrt(2.25)
    assert np.allclose(sorted(_scales(big)), sorted(_scales(default)))


def test_tile_scale_keeps_working_with_spacing():
    gdf = _single_input()
    result = _run(gdf, TileLayout(tile_scale=1.44, spacing=0.0), size="v")
    assert _scales(result).max() == pytest.approx(1.0, rel=1e-6)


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


# ---------------------------------------------------------------- compactness and components, one tile per region


def _two_masses():
    # a 5 x 4 block and a 2 x 2 island at a distance, one tile per region
    return gpd.GeoDataFrame(geometry=_grid(5, 4) + _grid(2, 2, x0=9.0, y0=1.0))


def _tile_centers(result) -> np.ndarray:
    return np.array([t.position for t in result.layout_result.transforms])


def test_compactness_none_is_the_default_of_each_input():
    from carto_flow.symbol_cartogram.layouts.tiles._allocation import allocation_size

    assert TileLayout().__dict__["_options"].compactness is None
    single = _run(_two_masses())
    metrics = single.layout_result.metrics.algorithm
    assert metrics.n_allowed == metrics.n_tiles  # no restriction
    grouped = _run(_grouped_input(), group_by="g").layout_result.metrics.algorithm
    assert grouped.n_allowed == allocation_size(20, grouped.n_tiles, 0.75)


def test_compactness_zero_on_one_tile_per_region_is_the_default():
    gdf = _two_masses()
    a = _tile_centers(_run(gdf))
    b = _tile_centers(_run(gdf, TileLayout(compactness=0.0)))
    assert np.array_equal(a, b)


def test_compactness_and_components_do_not_warn_with_one_tile_per_region():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _run(_two_masses(), TileLayout(compactness=0.5, components="connected"))


@pytest.mark.parametrize("compactness", [0.5, 1.0])
def test_compactness_limits_the_tiles_of_one_tile_per_region(compactness):
    from carto_flow.symbol_cartogram.layouts.tiles._allocation import allocation_size

    gdf = _two_masses()
    result = _run(gdf, TileLayout(compactness=compactness))
    lr = result.layout_result
    metrics = lr.metrics.algorithm
    assert metrics.n_allowed == allocation_size(len(gdf), metrics.n_tiles, compactness)
    assert metrics.regions_correct == len(gdf)
    centers = np.asarray(lr.tiling_result.centers)
    used = np.argmin(((_tile_centers(result)[:, None] - centers[None]) ** 2).sum(-1), axis=1)
    assert set(used.tolist()) <= set(lr.allowed_tile_indices.tolist())
    # the island regions stay on the island's side
    island = np.isin(lr.source_indices, [20, 21, 22, 23])
    assert _tile_centers(result)[island, 0].min() > _tile_centers(result)[~island, 0].max()


def test_components_connected_brings_the_island_closer():
    gdf = _two_masses()

    def gap(components):
        result = _run(gdf, TileLayout(compactness=0.3, components=components))
        pos = _tile_centers(result)
        island = np.isin(result.layout_result.source_indices, [20, 21, 22, 23])
        return pos[island, 0].min() - pos[~island, 0].max()

    assert gap("connected") < gap("separate")
    assert gap("spaced") >= gap("connected")


def test_compactness_is_validated_and_may_be_none():
    TileLayout(compactness=None)
    with pytest.raises(ValueError, match="compactness"):
        TileLayout(compactness=-0.1)


def test_all_zero_sizes_fall_back_to_the_mean_area_of_a_needed_tile():
    gdf = _single_input()
    gdf["v"] = 0.0
    zero = _run(gdf, size="v").layout_result.metrics.algorithm.tile_size
    assert zero == pytest.approx(_run(gdf).layout_result.metrics.algorithm.tile_size)


@pytest.mark.parametrize("expansion", ["copied", "shared"])
@pytest.mark.parametrize("norm", ["max", "total"])
def test_tile_count_expansions_with_both_normalizations(expansion, norm):
    gdf = _counted_input()
    result = _run(gdf, size="v", tile_count="n", tile_size_expansion=expansion, size_normalization=norm)
    tile_area = gdf.geometry.area.sum() / len(result.symbols)
    radius = _scales(result) * 1.05 * np.sqrt(tile_area / np.pi)
    if norm == "total":
        assert np.pi * (radius**2).sum() == pytest.approx(gdf.geometry.area.sum())
    else:
        assert radius.max() == pytest.approx(np.sqrt(tile_area / np.pi), rel=1e-6)
    assert result.layout_result.metrics.algorithm.tile_size == pytest.approx(
        _run(gdf, tile_count="n").layout_result.metrics.algorithm.tile_size
    )

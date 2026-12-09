"""Behavior of the tiles layout that the removed mosaic layout tests covered: zero tile counts, pre-scaling of
components, a collapsed component, and symbols that fill their tiles without overlapping."""

from __future__ import annotations

import warnings

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import box

from carto_flow.symbol_cartogram import (
    HexagonTiling,
    IsohedralTiling,
    QuadrilateralTiling,
    SquareTiling,
    TileLayout,
    TriangleTiling,
    create_symbol_cartogram,
)
from carto_flow.symbol_cartogram.layouts import get_layout, prepare_layout_data

COUNTS_3X3 = [4, 5, 3, 6, 4, 5, 3, 4, 6]


def grid_gdf(cols: int, rows: int, counts: list[int]) -> gpd.GeoDataFrame:
    geoms = [box(c, r, c + 1, r + 1) for r in range(rows) for c in range(cols)]
    return gpd.GeoDataFrame({"tiles": counts}, geometry=geoms)


def with_island(counts: list[int] = COUNTS_3X3) -> gpd.GeoDataFrame:
    gdf = grid_gdf(3, 3, counts)
    island = gpd.GeoDataFrame({"tiles": [5]}, geometry=[box(6, 1, 7, 2)])
    return gpd.GeoDataFrame(gpd.pd.concat([gdf, island], ignore_index=True), geometry="geometry")


def tile_counts(result, n: int) -> np.ndarray:
    return np.bincount(np.asarray(result.source_indices), minlength=n)


def compute(gdf, *, pre_scale=False, **options):
    data = prepare_layout_data(gdf, tile_count="tiles", pre_scale=pre_scale)
    return TileLayout(**options).compute(data, show_progress=False)


class TestZeroTileCount:
    @pytest.mark.parametrize("pre_scale", [False, True])
    @pytest.mark.parametrize("pre_morph", [False, True])
    def test_zero_count_region_gets_no_tiles(self, pre_scale, pre_morph):
        counts = [*COUNTS_3X3[:4], 0, *COUNTS_3X3[5:]]
        result = compute(grid_gdf(3, 3, counts), pre_scale=pre_scale, pre_morph=pre_morph)
        np.testing.assert_array_equal(tile_counts(result, 9), counts)

    @pytest.mark.parametrize("pre_scale", [False, True])
    def test_isolated_zero_count_component_does_not_crash(self, pre_scale):
        geoms = [box(0, 0, 1, 1), box(1, 0, 2, 1), box(0, 1, 1, 2), box(1, 1, 2, 2), box(10, 10, 11, 11)]
        counts = [4, 5, 3, 6, 0]
        gdf = gpd.GeoDataFrame({"tiles": counts}, geometry=geoms)
        result = compute(gdf, pre_scale=pre_scale)
        np.testing.assert_array_equal(tile_counts(result, 5), counts)


class TestPreScale:
    def test_pre_scale_preserves_counts(self):
        result = compute(with_island(), pre_scale=True)
        np.testing.assert_array_equal(tile_counts(result, 10), [*COUNTS_3X3, 5])

    def test_pre_scale_grows_the_under_sized_component(self):
        gdf = with_island()
        plain = prepare_layout_data(gdf, tile_count="tiles")
        scaled = prepare_layout_data(gdf, tile_count="tiles", pre_scale=True)
        assert scaled.source_gdf.geometry.iloc[9].area > plain.source_gdf.geometry.iloc[9].area


class TestCollapsedComponent:
    """A zero-data component collapses to a zero-area polygon that every layout must handle."""

    def _data(self):
        geoms = [box(0, 0, 1, 1), box(1, 0, 2, 1), box(0, 1, 1, 2), box(10, 10, 11, 11)]
        gdf = gpd.GeoDataFrame({"pop": [4.0, 5.0, 3.0, 0.0]}, geometry=geoms)
        return prepare_layout_data(gdf, size="pop", pre_scale=True)

    @pytest.mark.parametrize("name", ["centroid", "flow_density", "packing"])
    def test_layout_handles_collapsed_component(self, name):
        result = get_layout(name).compute(self._data(), show_progress=False)
        assert len(result.positions) == 4
        assert np.all(np.isfinite(result.positions))

    @pytest.mark.parametrize("pre_morph", [False, True])
    def test_tiles_handles_collapsed_component(self, pre_morph):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            warnings.simplefilter("error", RuntimeWarning)
            result = TileLayout(pre_morph=pre_morph).compute(self._data(), show_progress=False)
        assert len(result.positions) == 4
        assert np.all(np.isfinite(result.positions))
        # the layout reports a failed pre-morph as a UserWarning
        assert not [w for w in caught if "pre_morph" in str(w.message)]

    def test_pre_morph_keeps_the_other_regions_morphed(self):
        # a collapsed region must not switch the pre-morph off for the rest of the map
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            result = TileLayout(pre_morph=True).compute(self._data(), show_progress=False)
        assert result.metrics.algorithm.pre_morphed


_TILINGS = {
    "hexagon": HexagonTiling,
    "square": SquareTiling,
    "triangle": TriangleTiling.equilateral,
    "rhombus": QuadrilateralTiling.rhombus,
    "iso_hexagon": lambda: IsohedralTiling.from_preset("regular_hexagon"),
    "iso_wavy_square": lambda: IsohedralTiling.from_preset("wavy_square"),
}


def _max_pair_overlap(symbols: gpd.GeoDataFrame) -> float:
    """Largest pairwise intersection area, relative to the mean symbol area."""
    geoms = np.asarray(symbols.geometry)
    left, right = shapely.STRtree(geoms).query(geoms, predicate="intersects")
    keep = left < right
    if not keep.any():
        return 0.0
    areas = shapely.area(shapely.intersection(geoms[left[keep]], geoms[right[keep]]))
    return float(areas.max() / shapely.area(geoms).mean())


class TestSymbolsFillTilesWithoutOverlap:
    @pytest.mark.parametrize("name", list(_TILINGS))
    @pytest.mark.parametrize("mode", ["one_tile", "tile_count", "group_by"])
    def test_no_overlap(self, name, mode):
        gdf = grid_gdf(3, 3, COUNTS_3X3)
        gdf["grp"] = ["A", "A", "B", "B", "B", "C", "C", "A", "C"]
        kwargs = {"one_tile": {}, "tile_count": {"tile_count": "tiles"}, "group_by": {"group_by": "grp"}}[mode]
        cart = create_symbol_cartogram(
            gdf, layout=TileLayout(tiling=_TILINGS[name](), spacing=0.0), show_progress=False, **kwargs
        )
        assert _max_pair_overlap(cart.to_geodataframe()) < 1e-3

    @pytest.mark.parametrize("name", list(_TILINGS))
    def test_symbols_match_tile_area(self, name):
        gdf = grid_gdf(3, 3, COUNTS_3X3)
        cart = create_symbol_cartogram(
            gdf, tile_count="tiles", layout=TileLayout(tiling=_TILINGS[name](), spacing=0.0), show_progress=False
        )
        symbol_area = np.median(shapely.area(np.asarray(cart.to_geodataframe().geometry)))
        tile_area = np.median(shapely.area(np.asarray(cart.layout_result.tiles_gdf.geometry)))
        assert symbol_area == pytest.approx(tile_area, rel=1e-2)

"""The result of a symbol cartogram keeps the index of the input."""

import geopandas as gpd
import numpy as np
import pytest
import shapely

from carto_flow.symbol_cartogram import SymbolCartogram, create_symbol_cartogram


def _regions(values=(3.0, 2.0, 4.0, 1.0)):
    index = gpd.pd.Index(["d", "b", "c", "a"], name="code")
    boxes = [shapely.box(x * 1e5, y * 1e5, (x + 1) * 1e5, (y + 1) * 1e5) for y in (0, 1) for x in (0, 1)]
    return gpd.GeoDataFrame({"v": values, "half": ["s", "s", "n", "n"]}, geometry=boxes, index=index, crs=6933)


@pytest.mark.parametrize("layout", ["packing", "tiles", "centroid"])
def test_one_symbol_per_region(layout):
    gdf = _regions()
    result = create_symbol_cartogram(gdf, "v", layout=layout, show_progress=False).to_geodataframe()
    assert result.index.equals(gdf.index)
    assert result.index.name == "code"
    np.testing.assert_array_equal(result["v"], gdf["v"])


def test_rows_left_out_keep_the_labels_of_the_others():
    result = create_symbol_cartogram(_regions((3.0, np.nan, 4.0, 1.0)), "v", show_progress=False).to_geodataframe()
    assert result.index.tolist() == ["d", "c", "a"]


def test_several_tiles_and_groups():
    gdf = _regions()
    cartogram = create_symbol_cartogram(gdf, tile_count="v", layout="tiles", show_progress=False)
    tiles = cartogram.to_geodataframe()
    assert tiles.index.tolist() == ["d"] * 3 + ["b"] * 2 + ["c"] * 4 + ["a"]
    groups = cartogram.to_geodataframe(level="group")
    assert groups.index.equals(gdf.index)


def test_index_after_save_and_load(tmp_path):
    cartogram = create_symbol_cartogram(_regions(), "v", show_progress=False)
    cartogram.save(tmp_path / "cartogram.json")
    loaded = SymbolCartogram.load(tmp_path / "cartogram.json")
    assert loaded.to_geodataframe().index.tolist() == ["d", "b", "c", "a"]

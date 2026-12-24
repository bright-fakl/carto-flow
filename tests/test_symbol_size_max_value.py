"""``size_max_value`` sets a size scale that does not depend on the data."""

import geopandas as gpd
import numpy as np
import pytest
import shapely

from carto_flow.symbol_cartogram import create_layout

CELL = 1e5  # side of a square region, meters
RADIUS = CELL / np.sqrt(np.pi)  # radius of the circle with the area of a region


@pytest.fixture
def squares():
    boxes = np.array([shapely.box(i, j, i + 1, j + 1) for i in range(3) for j in range(3)])
    return gpd.GeoDataFrame(geometry=shapely.transform(boxes, lambda c: c * CELL), crs="EPSG:3035")


def _sizes(gdf, values, **kwargs):
    return create_layout(gdf.assign(v=values), "v", show_progress=False, **kwargs).sizes


@pytest.mark.parametrize("norm", [None, "total", "max"])
@pytest.mark.parametrize("layout", ["packing", "centroid", "tiles"])
def test_equal_values_get_equal_symbols(squares, layout, norm):
    values = np.arange(1.0, 10.0)
    kwargs = {"layout": layout, "size_normalization": norm, "size_max_value": 36.0}
    small = _sizes(squares, values, **kwargs)
    large = _sizes(squares, values * 4, **kwargs)
    assert small == pytest.approx(RADIUS * np.sqrt(values / 36.0))
    assert large == pytest.approx(2 * small)


@pytest.mark.parametrize(("clip", "largest"), [(True, 1.0), (False, 2.0)])
def test_values_above_size_max_value(squares, clip, largest):
    sizes = _sizes(squares, np.arange(1.0, 10.0) * 4, size_max_value=9.0, size_clip=clip)
    assert sizes.max() == pytest.approx(RADIUS * largest)


@pytest.mark.parametrize("expansion", ["copied", "shared"])
def test_tile_count_anchors_on_the_tile_area(squares, expansion):
    gdf = squares.assign(n=2)
    sizes = _sizes(gdf, np.full(9, 5.0), size_max_value=5.0, tile_count="n", tile_size_expansion=expansion)
    share = 1.0 if expansion == "copied" else 1.0 / np.sqrt(2)
    assert sizes == pytest.approx(RADIUS / np.sqrt(2) * share)


def test_without_size_the_parameter_is_ignored(squares):
    result = create_layout(squares, size_max_value=36.0, show_progress=False)
    assert result.sizes == pytest.approx(RADIUS)


def test_missing_value_does_not_change_the_scale(squares):
    squares = squares.set_geometry(squares.geometry.where(squares.index != 0, squares.geometry.iloc[0].buffer(CELL)))
    values = np.arange(1.0, 10.0)
    full = _sizes(squares, values, size_max_value=9.0)
    values[0] = np.nan
    with pytest.warns(UserWarning, match="null"):
        missing = _sizes(squares, values, size_max_value=9.0)
    assert missing == pytest.approx(full[1:])

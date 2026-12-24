"""Symbol and tile cartograms of the result of another cartogram."""

import warnings

import geopandas as gpd
import numpy as np
import pytest
import shapely

from carto_flow.flow_cartogram import MorphOptions, create_flow_cartogram
from carto_flow.symbol_cartogram import create_layout, create_symbol_cartogram
from carto_flow.voronoi_cartogram import create_voronoi_cartogram


def _grid(crs, origin=(0.0, 0.0), side=1.0):
    x0, y0 = origin
    boxes = [
        shapely.box(x0 + i * side, y0 + j * side, x0 + (i + 1) * side, y0 + (j + 1) * side)
        for j in range(3)
        for i in range(3)
    ]
    return gpd.GeoDataFrame({"v": [1, 2, 3, 4, 8, 4, 3, 2, 1]}, geometry=boxes, crs=crs, index=list("abcdefghi"))


# data, projection of the flow, projection of the symbols
_CASES = {
    "no-crs": (_grid(None), "auto", "auto"),
    "plane": (_grid("EPSG:6933", side=1e5), "auto", "auto"),
    "longitude-latitude": (_grid("EPSG:4326", (10.0, 40.0), 3.0), "auto", "auto"),
    "plane-into-sphere": (_grid("EPSG:6933", side=1e5), None, "sphere"),
    "sphere-into-plane": (_grid("EPSG:4326", (10.0, 40.0), 3.0), "sphere", "auto"),
}


def _flow(gdf, projection):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return create_flow_cartogram(gdf, "v", projection=projection, options=MorphOptions(n_iter=30, grid=64))


def _assert_same(a, b):
    assert shapely.equals_exact(a.symbols.geometry.values, b.symbols.geometry.values, tolerance=0.0).all()
    assert a.symbols.crs == b.symbols.crs
    assert list(a.to_geodataframe().index) == list(b.to_geodataframe().index)


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("name", list(_CASES))
def test_flow_result_equals_its_polygons(name):
    gdf, flow_projection, projection = _CASES[name]
    result = _flow(gdf, flow_projection)
    kwargs = {"projection": projection, "show_progress": False}
    _assert_same(
        create_symbol_cartogram(result, "v", **kwargs),
        create_symbol_cartogram(result.to_geodataframe(), "v", **kwargs),
    )


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("layout", ["packing", "centroid"])
def test_sphere_flow_result_across_longitude_180(layout):
    gdf = _grid("EPSG:4326", (171.0, 30.0), 3.0)
    gdf = gdf.set_geometry([
        shapely.affinity.translate(g, xoff=-360) if g.bounds[0] >= 180 else g for g in gdf.geometry
    ])
    result = _flow(gdf, "sphere")
    kwargs = {"layout": layout, "projection": "sphere", "show_progress": False}
    _assert_same(
        create_symbol_cartogram(result, "v", **kwargs),
        create_symbol_cartogram(result.to_geodataframe(), "v", **kwargs),
    )


def test_layout_and_tiles_take_a_result():
    result = _flow(_grid("EPSG:6933", side=1e5), "auto")
    a = create_layout(result, "v", layout="tiles", show_progress=False).style()
    b = create_layout(result.to_geodataframe(), "v", layout="tiles", show_progress=False).style()
    _assert_same(a, b)


def test_voronoi_result():
    result = create_voronoi_cartogram(_grid("EPSG:6933", side=1e5), weights="v")
    _assert_same(
        create_symbol_cartogram(result, "v", show_progress=False),
        create_symbol_cartogram(result.to_geodataframe(), "v", show_progress=False),
    )


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_result_without_a_coordinate_system_cannot_go_to_the_sphere():
    result = _flow(_grid(None), "auto")
    with pytest.raises(ValueError, match="coordinate system"):
        create_symbol_cartogram(result, "v", projection="sphere", show_progress=False)


def test_a_table_is_used_as_it_is():
    gdf = _grid("EPSG:6933", side=1e5)
    cartogram = create_symbol_cartogram(gdf, "v", show_progress=False)
    np.testing.assert_array_equal(cartogram.to_geodataframe()["v"], gdf["v"])

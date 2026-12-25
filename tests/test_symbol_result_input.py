"""Symbol and tile cartograms of the result of another cartogram."""

import warnings

import geopandas as gpd
import numpy as np
import pytest
import shapely

from carto_flow.flow_cartogram import CartogramWorkflow, MorphOptions, create_flow_cartogram
from carto_flow.symbol_cartogram import TileLayout, create_layout, create_symbol_cartogram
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


def _symbols(data, **kwargs):
    return create_symbol_cartogram(data, "v", show_progress=False, **kwargs)


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("name", ["no-crs", "plane", "longitude-latitude", "plane-into-sphere", "sphere-into-plane"])
def test_an_explicit_projection_applies_to_the_polygons_of_the_result(name):
    gdf, flow_projection, projection = _CASES[name]
    result = _flow(gdf, flow_projection)
    if name in ("no-crs", "plane", "longitude-latitude"):
        projection = None
    elif name == "sphere-into-plane":
        projection = "EPSG:6933"
    _assert_same(_symbols(result, projection=projection), _symbols(result.to_geodataframe(), projection=projection))


@pytest.mark.parametrize("name", ["no-crs", "plane"])
def test_auto_with_a_result_computed_as_given(name):
    result = _flow(_CASES[name][0], "auto")
    _assert_same(_symbols(result), _symbols(result.to_geodataframe()))


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("projection", [None, "EPSG:6933"])
def test_auto_continues_in_the_coordinates_of_the_result(projection):
    gdf = _grid("EPSG:4326", (10.0, 40.0), 3.0)
    flow = _flow(gdf, "auto" if projection is None else projection)
    result = _symbols(flow)
    assert result.projection == flow.projection
    assert result.symbols.geometry.crs == flow.projection
    assert result.to_geodataframe().crs.to_epsg() == 4326
    expected = _symbols(flow.to_geodataframe(), projection=flow.projection)
    xy = ["_symbol_x", "_symbol_y"]
    np.testing.assert_allclose(result.symbols[xy], expected.symbols[xy], atol=10.0)  # meters


def _across_180():
    gdf = _grid("EPSG:4326", (171.0, 30.0), 3.0)
    return gdf.set_geometry([
        shapely.affinity.translate(g, xoff=-360) if g.bounds[0] >= 180 else g for g in gdf.geometry
    ])


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("layout", ["packing", "centroid"])
def test_a_sphere_result_is_continued_on_the_sphere(layout):
    flow = _flow(_across_180(), "sphere")
    result = _symbols(flow, layout=layout)
    assert result.projection == "sphere"
    expected = _symbols(flow.to_geodataframe(line_tolerance=100.0), layout=layout, projection="sphere")
    difference = shapely.area(shapely.symmetric_difference(result.symbols.geometry, expected.symbols.geometry))
    assert (difference <= 1e-2 * expected.symbols.area).all()


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_sphere_result_with_what_the_sphere_does_not_support():
    flow = _flow(_grid("EPSG:4326", (10.0, 40.0), 3.0), "sphere")
    assert _symbols(flow, pre_scale=True).projection != "sphere"
    assert _symbols(flow, layout=TileLayout(offset=(0.5, 0.0))).projection != "sphere"


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_landmarks_of_the_result():
    gdf = _grid("EPSG:4326", (10.0, 40.0), 3.0)
    cities = gpd.GeoDataFrame({"name": ["a"]}, geometry=[shapely.Point(11.0, 41.0)], crs="EPSG:4326")
    other = gpd.GeoDataFrame(geometry=[shapely.Point(17.0, 47.0)], crs="EPSG:4326")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        flow = create_flow_cartogram(gdf, "v", landmarks={"cities": cities}, options=MorphOptions(n_iter=30, grid=64))

    result = _symbols(flow)
    assert list(result.landmarks) == ["cities"]
    assert list(result.landmarks["cities"]["name"]) == ["a"]
    assert result.landmarks["cities"].crs == gdf.crs
    assert list(_symbols(flow, landmarks={"other": other}).landmarks) == ["other"]
    assert _symbols(flow, landmarks={}).landmarks in (None, {})
    # a table has no landmarks
    assert _symbols(flow.to_geodataframe()).landmarks is None


def test_layout_and_tiles_take_a_result():
    result = _flow(_grid("EPSG:6933", side=1e5), "auto")
    a = create_layout(result, "v", layout="tiles", show_progress=False).style()
    b = create_layout(result.to_geodataframe(), "v", layout="tiles", show_progress=False).style()
    _assert_same(a, b)


def test_workflow():
    workflow = CartogramWorkflow(_grid("EPSG:6933", side=1e5), "v")
    workflow.morph(options=MorphOptions(n_iter=30, grid=64))
    _assert_same(_symbols(workflow), _symbols(workflow.to_geodataframe()))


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


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("layout", ["packing", "centroid"])
def test_a_sphere_result_gives_its_map_to_the_layout(layout, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("the polygons of the result were read")

    result = _flow(_CASES["longitude-latitude"][0], "sphere")
    monkeypatch.setattr("carto_flow.symbol_cartogram.layouts._shapes.read", fail)
    cartogram = _symbols(result, layout=layout)
    assert len(cartogram.to_geodataframe()) == 9

"""Results that reach beyond the outline of the map cannot be returned in the coordinate system of the input."""

import warnings

import geopandas as gpd
import numpy as np
import pyproj
import pytest
import shapely
from shapely.geometry import box

from carto_flow import data
from carto_flow.flow_cartogram import CartogramWorkflow, MorphOptions
from carto_flow.geo_utils.projection import resolve_projection, warn_off_the_map
from carto_flow.geo_utils.sphere import _Inverse
from carto_flow.symbol_cartogram import create_layout, create_symbol_cartogram
from carto_flow.voronoi_cartogram import create_voronoi_cartogram

_ADVICE = r"Methods with a sphere mode avoid this with projection='sphere'"
_WARNING = "reach beyond the outline of the map"


def _at_the_edge() -> gpd.GeoDataFrame:
    """Two regions of the same size that touch longitude 180."""
    boxes = [box(178.0, -1.0, 180.0, 1.0), box(178.0, 1.0, 180.0, 3.0)]
    return gpd.GeoDataFrame({"v": [1.0, 1.0]}, geometry=boxes, crs="EPSG:4326")


def test_the_unmoved_world_converts_back():
    world = data.load_world()
    resolution = resolve_projection(world, "EPSG:8857")
    assert len(resolution.backward(resolution.forward(world))) == len(world)


@pytest.mark.parametrize("layout", ["centroid", "packing"])
def test_symbols_beyond_the_outline_warn_and_raise_on_conversion(layout):
    with pytest.warns(UserWarning, match=_WARNING):
        result = create_symbol_cartogram(
            _at_the_edge(), "v", layout=layout, projection="EPSG:8857", show_progress=False
        )
    assert result.symbols.crs.to_epsg() == 8857  # kept in the coordinates of the computation
    with pytest.raises(ValueError, match=_ADVICE):
        result.to_geodataframe()


@pytest.mark.parametrize("layout", ["centroid", "packing"])
def test_symbols_beyond_the_outline_warn_for_input_in_the_projection(layout):
    gdf = _at_the_edge().to_crs("EPSG:8857")
    with pytest.warns(UserWarning, match=_WARNING):
        result = create_symbol_cartogram(gdf, "v", layout=layout, show_progress=False)
    assert result.to_geodataframe().crs == gdf.crs


def test_voronoi_cells_beyond_the_outline_warn_and_raise_on_conversion():
    # the corners of the bounding box lie outside the outline, which narrows away from the equator
    with pytest.warns(UserWarning, match=_WARNING):
        result = create_voronoi_cartogram(_at_the_edge(), projection="EPSG:8857", boundary="bbox")
    with pytest.raises(ValueError, match=_ADVICE):
        result.to_geodataframe()


def test_a_morph_beyond_the_outline_warns_and_raises_on_conversion():
    gdf = _at_the_edge().assign(v=[20.0, 1.0])
    workflow = CartogramWorkflow(gdf, "v", projection="EPSG:8857")
    with pytest.warns(UserWarning, match=_WARNING):
        result = workflow.morph(MorphOptions(show_progress=False, grid=64, n_iter=40))
    with pytest.raises(ValueError, match=_ADVICE):
        result.to_geodataframe()


@pytest.mark.parametrize("crs", ["EPSG:8857", "ESRI:54009", "ESRI:54034"])
def test_shapes_inside_the_outline_do_not_warn(crs):
    world = data.load_world().to_crs(crs)  # touches the outline at longitude 180
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_off_the_map(world.geometry, world.crs)


@pytest.mark.parametrize("crs", ["EPSG:8857", "ESRI:54009", "ESRI:54034"])  # Equal Earth, Mollweide, cylindrical
def test_tiles_of_the_world_stay_inside_the_outline(crs):
    world = data.load_world()
    world = world[world["pop_est"] > 0].reset_index(drop=True)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*reach beyond the outline")
        result = create_symbol_cartogram(world, "pop_est", layout="tiles", projection=crs, show_progress=False)
    assert result.to_geodataframe().crs == world.crs


def test_tiles_of_projected_input_stay_inside_the_outline():
    world = data.load_world()
    world = world[world["pop_est"] > 0].to_crs("EPSG:8857").reset_index(drop=True)
    layout = create_layout(world, layout="tiles", show_progress=False)
    lattice = shapely.get_coordinates(np.asarray(layout.tiling_result.polygons, dtype=object))
    assert _Inverse(pyproj.CRS("EPSG:8857")).covers(lattice).all()

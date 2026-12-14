"""Results that reach beyond the outline of the map cannot be returned in the coordinate system of the input."""

import warnings

import geopandas as gpd
import pytest
from shapely.geometry import box

from carto_flow import data
from carto_flow.flow_cartogram import CartogramWorkflow, MorphOptions
from carto_flow.geo_utils.projection import resolve_projection
from carto_flow.symbol_cartogram import create_symbol_cartogram
from carto_flow.voronoi_cartogram import create_voronoi_cartogram

_ADVICE = r"Convert the input first, for example with gdf\.to_crs\('EPSG:8857'\)"


def _at_the_edge() -> gpd.GeoDataFrame:
    """Two regions of the same size that touch longitude 180."""
    boxes = [box(178.0, -1.0, 180.0, 1.0), box(178.0, 1.0, 180.0, 3.0)]
    return gpd.GeoDataFrame({"v": [1.0, 1.0]}, geometry=boxes, crs="EPSG:4326")


def test_the_unmoved_world_converts_back():
    world = data.load_world()
    resolution = resolve_projection(world, "EPSG:8857")
    assert len(resolution.backward(resolution.forward(world))) == len(world)


@pytest.mark.parametrize("layout", ["centroid", "packing", "tiles"])
def test_symbols_beyond_the_outline_raise_with_advice_on_conversion(layout):
    result = create_symbol_cartogram(_at_the_edge(), "v", layout=layout, projection="EPSG:8857", show_progress=False)
    assert result.symbols.crs.to_epsg() == 8857  # kept in the coordinates of the computation
    with pytest.raises(ValueError, match=_ADVICE):
        result.to_geodataframe()


@pytest.mark.parametrize("layout", ["centroid", "packing", "tiles"])
def test_symbols_beyond_the_outline_are_returned_for_input_in_the_projection(layout):
    gdf = _at_the_edge().to_crs("EPSG:8857")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = create_symbol_cartogram(gdf, "v", layout=layout, show_progress=False)
    assert result.to_geodataframe().crs == gdf.crs


def test_voronoi_cells_beyond_the_outline_raise_with_advice_on_conversion():
    # the corners of the bounding box lie outside the outline, which narrows away from the equator
    result = create_voronoi_cartogram(_at_the_edge(), projection="EPSG:8857", boundary="bbox")
    with pytest.raises(ValueError, match=_ADVICE):
        result.to_geodataframe()


def test_a_morph_beyond_the_outline_raises_with_advice_on_conversion():
    gdf = _at_the_edge().assign(v=[20.0, 1.0])
    workflow = CartogramWorkflow(gdf, "v", projection="EPSG:8857")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = workflow.morph(MorphOptions(show_progress=False, grid=64, n_iter=40))
    with pytest.raises(ValueError, match=_ADVICE):
        result.to_geodataframe()

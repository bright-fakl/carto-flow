"""Projected input of the sphere methods: polygons that touch a pole or the edge of the map of their projection."""

import geopandas as gpd
import numpy as np
import pyproj
import pytest
import shapely
from shapely.geometry import Polygon

from carto_flow import data
from carto_flow.flow_cartogram import MorphOptions, create_flow_cartogram
from carto_flow.geo_utils.plane import to_plane
from carto_flow.geo_utils.sphere import _convert, geodesic_area, to_lonlat

PROJECTIONS = [
    "EPSG:8857",  # Equal Earth
    "ESRI:54034",  # cylindrical equal-area
    "+proj=eck4",
    "+proj=sinu",
    "ESRI:54009",  # Mollweide
    "ESRI:54030",  # Robinson
    "+proj=eqc",
    "+proj=aea +lat_1=20 +lat_2=60",
    "+proj=eqdc +lat_1=-20 +lat_2=-60",
    "+proj=laea",
]


def cap(west: float, east: float, south: float, north: float) -> Polygon:
    """A box of longitude and latitude with a vertex every 5 degrees."""
    lon = np.arange(west, east + 1.0, 5.0)
    lat = np.arange(south, north + 1.0, 5.0)
    return Polygon(
        [(x, south) for x in lon[:-1]]
        + [(east, y) for y in lat[:-1]]
        + [(x, north) for x in lon[::-1][:-1]]
        + [(west, y) for y in lat[::-1][:-1]]
    )


def caps() -> gpd.GeoDataFrame:
    """Two regions around each pole, which meet on a meridian and on longitude 180."""
    boxes = [cap(w, w + 180.0, s, s + 30.0) for s in (-90.0, 60.0) for w in (-180.0, 0.0)]
    return gpd.GeoDataFrame({"value": [1.0, 2.0, 2.0, 1.0]}, geometry=boxes, crs="EPSG:4326")


@pytest.mark.parametrize("crs", PROJECTIONS)
def test_regions_at_the_poles_are_read_as_from_longitude_and_latitude(crs):
    gdf = caps()
    expected = to_plane(gdf, check=True)
    read = to_plane(gdf.to_crs(crs), check=True)
    assert read.geometry.is_valid.all()
    # edges are straight in the projection of the input, shortest paths without one
    np.testing.assert_allclose(read.area, expected.area, rtol=2e-2)


@pytest.mark.parametrize("crs", ["+proj=laea +lat_0=90", "+proj=stere +lat_0=-90"])
def test_regions_at_the_pole_of_a_polar_projection(crs):
    north = "+lat_0=90" in crs
    gdf = caps().iloc[2:] if north else caps().iloc[:2]
    read = to_plane(gdf.to_crs(crs), check=True)
    assert read.geometry.is_valid.all()
    np.testing.assert_allclose(read.area, to_plane(gdf).area, rtol=2e-3)


@pytest.mark.parametrize("crs", ["EPSG:8857", "ESRI:54034", "ESRI:54009"])
def test_a_vertex_on_the_pole_converts_to_the_pole(crs):
    out = to_lonlat(caps().to_crs(crs))
    assert out.total_bounds[1] == -90.0
    assert out.total_bounds[3] == 90.0
    np.testing.assert_allclose(geodesic_area(out), geodesic_area(caps()), rtol=2e-2)


@pytest.mark.parametrize("lat_0", [-70, -45, 30, 70])
def test_a_pole_in_an_oblique_projection_converts_to_the_pole(lat_0):
    gdf = gpd.GeoSeries([cap(0.0, 60.0, -90.0, -60.0)], crs="EPSG:4326")
    projected = gdf.to_crs(f"+proj=laea +lat_0={lat_0} +lon_0=10 +ellps=WGS84")
    out = to_lonlat(projected)
    assert out.total_bounds[1] == -90.0
    np.testing.assert_allclose(geodesic_area(out), projected.area, rtol=1e-4)


@pytest.mark.parametrize("lat_0", [-45, 10])
def test_a_pole_that_the_inverse_of_a_local_projection_misses(lat_0):
    """The inverse that the projections of single regions and tiles use gives the south pole as -89.999998."""
    local = pyproj.Proj(proj="laea", lat_0=lat_0, lon_0=100, ellps="WGS84")

    def inverse(xy):
        x, y = np.resize(xy, (max(len(xy), 2), 2)).T
        return np.column_stack(local(x, y, inverse=True))[: len(xy)]

    xy = np.column_stack(local([10, 10, 40, 70], [-90, -80, -80, -80]))
    polygon = shapely.segmentize(Polygon(xy), 25_000.0)
    out = _convert(polygon, inverse, True)
    # the edges end at the pole with their own longitudes, joined along it
    assert out.bounds[1] == -90.0
    assert np.ptp([x for x, y in shapely.get_coordinates(out) if y == -90.0]) > 30.0
    np.testing.assert_allclose(geodesic_area([out], "EPSG:4326"), [polygon.area], rtol=1e-4)


@pytest.mark.parametrize("crs", ["EPSG:8857", "ESRI:54034", "ESRI:54009", "ESRI:54030"])
def test_flow_cartogram_of_the_projected_world(crs):
    world = data.load_world()
    options = MorphOptions(n_iter=2)
    result = create_flow_cartogram(world.to_crs(crs), "pop_est", projection="sphere", options=options)
    frame = result.to_geodataframe()
    assert frame.crs == world.to_crs(crs).crs
    assert frame.geometry.is_valid.all()

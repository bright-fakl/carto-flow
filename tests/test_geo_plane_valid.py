"""A polygon that is valid in longitude and latitude is valid once read into the plane of the sphere."""

import geopandas as gpd
import shapely

from carto_flow.geo_utils.plane import lonlat_to_plane, to_plane
from carto_flow.voronoi_cartogram import create_voronoi_cartogram


def _thin():
    # about 2 m wide at its narrowest, between sides whose points are at different places; near the south pole
    return shapely.Polygon([(0.0, -78.6), (0.45, -78.2), (0.9, -77.8), (0.6751, -78.0), (0.2251, -78.4), (0.0, -78.6)])


def test_a_thin_polygon_near_a_pole_stays_valid():
    thin = _thin()
    assert thin.is_valid
    assert not shapely.transform(thin, lonlat_to_plane).is_valid  # the case that needs a repair
    plane = to_plane(gpd.GeoDataFrame(geometry=[thin], crs=4326))
    assert plane.geometry.is_valid.all()


def test_voronoi_on_the_sphere_takes_it_as_input():
    regions = gpd.GeoDataFrame(geometry=[_thin(), shapely.box(1.0, -79.0, 3.0, -77.0)], crs=4326)
    result = create_voronoi_cartogram(regions, projection="sphere")
    assert len(result.to_geodataframe()) == 2

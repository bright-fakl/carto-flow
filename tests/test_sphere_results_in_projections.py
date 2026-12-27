"""Results on the sphere returned in the projection of the input keep their shape where the projection stretches it."""

import geopandas as gpd
import numpy as np
import pyproj
import pytest
import shapely

from carto_flow.geo_utils.projection import Resolution

_AEA = "+proj=aea +lat_1=20 +lat_2=60"
_LAEA_NORTH = "+proj=laea +lat_0=90"


def _around(lon, lat, radius):
    azimuth = np.linspace(0.0, 360.0, 200, endpoint=False)
    x, y, _ = pyproj.Geod(ellps="WGS84").fwd(np.full(200, lon), np.full(200, lat), -azimuth, np.full(200, radius))
    return shapely.Polygon(np.column_stack([x, y]))


_CAP = shapely.Polygon([(-180, -75), *[(x, -75) for x in range(-179, 180)], (180, -75), (180, -90), (-180, -90)])
_SECTOR = shapely.Polygon([(-60, -90), (60, -90), (60, -70), (-60, -70)]).segmentize(0.2)


def _converted(polygon, crs):
    series = gpd.GeoSeries([polygon], crs=4326)
    return series, Resolution(True, None, pyproj.CRS(crs)).backward(series)


def _area_on_earth(series):
    """The area with edges as shortest paths."""
    return abs(pyproj.Geod(ellps="WGS84").geometry_area_perimeter(series.iloc[0])[0])


@pytest.mark.parametrize(
    ("polygon", "crs"),
    [
        (_around(40, -89.0, 80_000), _AEA),
        (_around(40, -89.0, 80_000), _LAEA_NORTH),
        (_around(40, 89.0, 80_000), "+proj=aea +lat_1=-20 +lat_2=-60"),
        (_CAP, _AEA),
        (_CAP, _LAEA_NORTH),
        (_SECTOR, _LAEA_NORTH),
    ],
)
def test_area_and_validity_near_the_far_pole(polygon, crs):
    series, out = _converted(polygon, crs)
    assert out.is_valid.all()
    # the edges along the pole have no length on the earth; the cap is drawn along the parallel, as straight lines
    # in longitude and latitude do
    assert out.area.iloc[0] == pytest.approx(_area_on_earth(series), rel=5e-3)


@pytest.mark.parametrize("crs", [_AEA, "EPSG:8857", "+proj=cea"])
def test_shared_borders_stay_shared(crs):
    west = shapely.Polygon([(20, -89.5), (40, -89.5), (40, -88), (20, -88)])
    east = shapely.Polygon([(40, -89.5), (60, -89.5), (60, -88), (40, -88), (40, -89.5)])
    out = Resolution(True, None, pyproj.CRS(crs)).backward(gpd.GeoSeries([west, east], crs=4326))
    assert out.is_valid.all()
    assert out.iloc[0].intersection(out.iloc[1]).area <= 1e-6 * out.area.sum()


def test_result_away_from_stretched_places_gets_no_points():
    series = gpd.GeoSeries([shapely.box(-100, 30, -90, 40).segmentize(0.2)], crs=4326)
    out = Resolution(True, None, pyproj.CRS("EPSG:5070")).backward(series)
    assert shapely.get_num_coordinates(out.iloc[0]) == shapely.get_num_coordinates(series.iloc[0])
    assert shapely.equals_exact(out.iloc[0], series.to_crs("EPSG:5070").iloc[0], tolerance=0)


@pytest.mark.parametrize("crs", ["EPSG:8857", "+proj=cea"])
def test_edges_drawn_as_straight_lines_in_longitude_and_latitude_get_no_points(crs):
    """A segment that draws the edge as exported polygons have it stays, although the shortest path leaves it."""
    _, out = _converted(shapely.box(-60, -88, 60, -80), crs)
    assert shapely.get_num_coordinates(out.iloc[0]) == 5


def test_region_around_the_antipode_warns():
    series = gpd.GeoSeries([_around(120, -42, 400_000)], crs=4326)
    with pytest.warns(UserWarning, match="opposite the center"):
        Resolution(True, None, pyproj.CRS("+proj=laea +lat_0=40 +lon_0=-60")).backward(series)


def test_result_without_coordinates_is_rejected():
    series = gpd.GeoSeries([_CAP], crs=4326)
    with pytest.raises(ValueError, match="no coordinates"):
        Resolution(True, None, pyproj.CRS("+proj=lcc +lat_1=20 +lat_2=60")).backward(series)

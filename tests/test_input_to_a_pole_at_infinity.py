"""Projected input that reaches a pole that its projection puts very far out."""

import geopandas as gpd
import numpy as np
import pytest
import shapely

from carto_flow._map.read import read
from carto_flow.geo_utils import geodesic_area, to_lonlat

_SECTOR = shapely.box(-60, -90, 60, -70).segmentize(1.0)
# closed along longitude 180 and, in steps, along the pole, as Natural Earth draws Antarctica
_CAP = shapely.Polygon([*[(x, -75) for x in range(-180, 181)], *[(x, -90) for x in range(180, -181, -1)]])


@pytest.mark.parametrize("crs", ["+proj=stere +lat_0=90", "+proj=merc"])
@pytest.mark.parametrize("polygon", [_SECTOR, _CAP])
def test_to_lonlat_keeps_the_area(crs, polygon):
    given = gpd.GeoSeries([polygon], crs=4326)
    out = to_lonlat(given.to_crs(crs))
    assert out.is_valid.all()
    assert geodesic_area(out)[0] == pytest.approx(geodesic_area(given)[0], rel=1e-3)
    assert shapely.get_num_coordinates(out.iloc[0]) < 100_000


def test_map_on_the_sphere_has_points_along_the_edges_to_the_pole():
    given = gpd.GeoDataFrame(geometry=[_SECTOR], crs=4326)
    map_ = read(given.to_crs("+proj=stere +lat_0=90"), "sphere")
    latitude = np.degrees(np.arcsin(map_.points[:, 2]))
    south = np.sort(latitude[latitude < -70.5])
    assert len(map_.points) < 100_000
    assert np.diff(south).max() < 0.5


def test_lambert_conformal_input_with_a_pole_at_infinity_is_rejected():
    given = gpd.GeoSeries([_SECTOR], crs=4326).to_crs("+proj=lcc +lat_1=20 +lat_2=60")
    with pytest.raises(ValueError, match="outside the area"):
        to_lonlat(given)

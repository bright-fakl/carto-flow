"""Projected input that reaches a pole that its projection puts at infinity."""

import geopandas as gpd
import pytest
import shapely

from carto_flow._map.read import read
from carto_flow.data import load_world
from carto_flow.geo_utils import to_lonlat

_SECTOR = shapely.box(-60, -90, 60, -70).segmentize(1.0)
_INFINITE = ["+proj=stere +lat_0=90", "+proj=merc", "+proj=lcc +lat_1=20 +lat_2=60"]


def _sector(crs):
    return gpd.GeoDataFrame(geometry=[_SECTOR], index=["south"], crs=4326).to_crs(crs)


@pytest.mark.parametrize("crs", _INFINITE)
def test_to_lonlat_rejects_it(crs):
    with pytest.raises(ValueError, match=r"\['south'\] reach a pole .* at infinity"):
        to_lonlat(_sector(crs))


@pytest.mark.parametrize("crs", _INFINITE)
def test_map_on_the_sphere_rejects_it(crs):
    with pytest.raises(ValueError, match=r"\['south'\] reach a pole .* at infinity"):
        read(_sector(crs), "sphere")


@pytest.mark.parametrize("crs", ["+proj=stere +lat_0=90", "+proj=merc"])
def test_map_reads_a_pole_that_only_a_cut_uses(crs):
    world = load_world()
    antarctica = world[world.name == "Antarctica"]
    assert len(read(antarctica.to_crs(crs), "sphere").points)


@pytest.mark.parametrize("crs", ["+proj=aea +lat_1=20 +lat_2=60", "+proj=laea +lat_0=90", "+proj=stere +lat_0=-90"])
def test_a_pole_at_a_finite_place_is_read(crs):
    # in the north polar Lambert azimuthal projection the south pole itself has no coordinates
    sector = shapely.box(-60, -89.999, 60, -70).segmentize(1.0)
    given = gpd.GeoSeries([sector if "laea" in crs else _SECTOR], crs=4326)
    assert to_lonlat(given.to_crs(crs)).is_valid.all()

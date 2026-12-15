"""Conversions to longitude and latitude, and projections, for data that reaches around the earth."""

import geopandas as gpd
import numpy as np
import pyproj
import pytest
import shapely

from carto_flow.compaction import compact_coverage
from carto_flow.data import load_world
from carto_flow.geo_utils import equal_area_crs, geodesic_area, to_lonlat


@pytest.fixture(scope="module")
def africa():
    world = load_world()
    return world[world["continent"] == "Africa"]


def _invalid_rows(frame):
    edges = shapely.coverage_invalid_edges(np.asarray(frame.geometry.values, dtype=object))
    return set(np.flatnonzero(~shapely.is_empty(edges)))


def test_conversion_keeps_neighbors_together(africa):
    """Vertices added along a shared border are the same from both sides."""
    flat = africa.to_crs(equal_area_crs("laea", data=africa))
    assert _invalid_rows(to_lonlat(flat)) == _invalid_rows(flat)


def test_hole_around_a_pole_is_kept_without_splitting():
    ring = shapely.Point(0, 0).buffer(2e6).difference(shapely.Point(0, 0).buffer(5e5))
    flat = gpd.GeoSeries([ring], crs="+proj=laea +lat_0=90 +R=6371007")
    for split in (True, False):
        assert geodesic_area(to_lonlat(flat, split=split))[0] == pytest.approx(ring.area, rel=2e-3)


def test_compaction_of_data_on_a_spherical_earth(africa):
    frame = africa.set_crs("+proj=longlat +R=6371000", allow_override=True)
    result = compact_coverage(frame, projection="sphere")
    assert len(result.geometries) == len(frame)


def test_projections_have_names():
    assert "cylindrical" in equal_area_crs().name
    assert "longitude 10, latitude 20" in equal_area_crs("laea", lon_0=10, lat_0=20).name
    expected = pyproj.CRS.from_proj4("+proj=laea +lat_0=20 +lon_0=10 +ellps=WGS84 +units=m +no_defs")
    assert equal_area_crs("laea", lon_0=10, lat_0=20) == expected


def test_no_azimuthal_projection_for_the_whole_earth():
    with pytest.raises(ValueError, match="cylindrical"):
        equal_area_crs("laea", data=load_world())

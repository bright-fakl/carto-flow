"""Compaction of data that covers the earth (``compact_coverage(..., local_equal_area=True)``)."""

import matplotlib

matplotlib.use("Agg")

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pytest
from shapely.geometry import MultiPolygon, Point, Polygon, box

from carto_flow import compact_coverage, plot_globe
from carto_flow.geo_utils import equal_area_crs, geodesic_area, to_lonlat


def _regions():
    """Two rectangles that touch across longitude 180, a pair at high latitude and one region on two landmasses."""
    geometries = [
        box(170, -10, 180, 10),
        box(-180, -10, -170, 10),
        box(0, 60, 20, 75),
        MultiPolygon([box(20, 60, 40, 75), box(-80, -10, -60, 5)]),
    ]
    regions = gpd.GeoDataFrame({"v": [1.0, 1.0, 1.0, 1.0]}, geometry=geometries, crs="EPSG:4326")
    return regions.set_geometry(regions.segmentize(1.0))


def test_areas_borders_and_longitude_180():
    regions = _regions()
    result = compact_coverage(regions, 0.8, local_equal_area=True)
    assert np.nanmax(np.abs(result.area_error_pct)) < 0.5
    result = result.to_geodataframe()
    assert result.crs.is_geographic
    assert result.geometry.is_valid.all()
    np.testing.assert_allclose(geodesic_area(result), geodesic_area(regions), rtol=5e-3)
    west, east = result.geometry.iloc[0], result.geometry.iloc[1]
    # the two sides of longitude 180 stay neighbors and get rounder as one pair
    assert west.bounds[2] == pytest.approx(180) or east.bounds[0] == pytest.approx(-180)
    assert result.geometry.iloc[3].geom_type == "MultiPolygon"
    assert not result.geometry.iloc[2].equals(regions.geometry.iloc[2])
    assert plot_globe(result).collections
    plt.close("all")


def test_target_areas_and_projected_input():
    regions = _regions().assign(v=[1.0, 1.2, 1.0, 1.0])
    projected = regions.to_crs(equal_area_crs())
    result = compact_coverage(projected, 0.3, target_areas="v", local_equal_area=True)
    assert np.nanmax(np.abs(result.area_error_pct)) < 1
    result = result.to_geodataframe()
    area = np.asarray(geodesic_area(result))
    total = geodesic_area(to_lonlat(projected)).sum()
    np.testing.assert_allclose(area, total * regions["v"] / regions["v"].sum(), rtol=1e-2)


def test_needs_a_coordinate_system():
    with pytest.raises(ValueError, match="coordinate system"):
        compact_coverage(_regions().set_crs(None, allow_override=True), local_equal_area=True)


def test_unsupported_inputs():
    regions = _regions()
    marks = gpd.GeoDataFrame(geometry=[Point(175, 0)], crs=regions.crs)
    with pytest.raises(ValueError, match="landmarks"):
        compact_coverage(regions, local_equal_area=True, landmarks=marks)
    collapsed = regions.copy()
    collapsed.loc[2, "geometry"] = Polygon([(10, 65)] * 4)
    with pytest.raises(ValueError, match="collapsed to a point"):
        compact_coverage(collapsed, local_equal_area=True)

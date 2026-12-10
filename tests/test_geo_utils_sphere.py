"""Tests of the equal-area helpers: conversion to longitude and latitude, geodesic areas, projection check."""

import warnings

import geopandas as gpd
import numpy as np
import pyproj
import pytest
import shapely
from shapely.geometry import MultiPolygon, Point, Polygon, box

from carto_flow.data import load_world
from carto_flow.geo_utils import (
    area_distortion,
    check_geodesic_areas,
    equal_area_crs,
    geodesic_area,
    to_lonlat,
    validate_geometries,
)

RADIUS = 6371007.181
SPHERE = pyproj.CRS.from_proj4(f"+proj=longlat +R={RADIUS} +no_defs")


def sphere_crs(projection):
    return pyproj.CRS.from_proj4(f"+proj={projection} +R={RADIUS} +units=m +no_defs")


def cap_area(radius_deg):
    return 2 * np.pi * RADIUS**2 * (1 - np.cos(np.radians(radius_deg)))


def disk(crs, radius_deg, n=720):
    """Planar disk that is a spherical cap about the center of an azimuthal equal-area projection."""
    r = 2 * RADIUS * np.sin(np.radians(radius_deg) / 2)
    angle = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return gpd.GeoDataFrame(geometry=[Polygon(np.column_stack([r * np.cos(angle), r * np.sin(angle)]))], crs=crs)


@pytest.mark.parametrize(
    ("center", "parts", "split"),
    [
        ((0, 0), 1, True),
        ((180, 0), 2, True),
        ((180, 0), 1, False),
        ((0, 90), 1, True),
        ((30, -90), 1, True),
        ((180, 60), 2, True),
        ((175, 85), 1, True),
    ],
)
def test_spherical_cap_area_matches_closed_form(center, parts, split):
    crs = sphere_crs(f"laea +lon_0={center[0]} +lat_0={center[1]}")
    result = to_lonlat(disk(crs, 20), split=split)
    geometry = result.geometry.iloc[0]
    assert geometry.is_valid
    assert len(getattr(geometry, "geoms", [geometry])) == parts
    if split:
        assert geometry.bounds[0] >= -180 and geometry.bounds[2] <= 180
    assert geodesic_area(result)[0] == pytest.approx(cap_area(20), rel=1e-4)
    assert geodesic_area(disk(crs, 20))[0] == pytest.approx(cap_area(20), rel=1e-4)


def test_hole_across_the_antimeridian():
    crs = sphere_crs("laea +lon_0=180")
    ring = disk(crs, 20).geometry.iloc[0].difference(disk(crs, 10).geometry.iloc[0])
    result = to_lonlat(ring, crs)
    assert result.is_valid
    assert geodesic_area(result, SPHERE)[0] == pytest.approx(cap_area(20) - cap_area(10), rel=1e-4)


@pytest.mark.parametrize("kind", ["cylindrical", "laea"])
def test_round_trip(kind):
    crs = equal_area_crs(kind, lon_0=10, lat_0=45 if kind == "laea" else 0)
    source = gpd.GeoDataFrame({"name": ["a", "b"]}, geometry=[box(0, 40, 10, 50), box(10, 40, 30, 60)], crs=4326)
    projected = source.set_geometry(source.geometry.segmentize(0.1)).to_crs(crs)
    result = to_lonlat(projected)
    assert result.crs.is_geographic
    assert list(result["name"]) == ["a", "b"]
    assert all(g.geom_type == "Polygon" for g in result.geometry)
    np.testing.assert_allclose(geodesic_area(result), projected.area, rtol=1e-5)
    again = result.to_crs(crs)
    assert shapely.hausdorff_distance(again.geometry.iloc[0], projected.geometry.iloc[0]) < 100


def test_input_types():
    crs = equal_area_crs()
    polygon = box(0, 0, 1e6, 1e6)
    assert isinstance(to_lonlat(polygon, crs), Polygon)
    assert isinstance(to_lonlat(gpd.GeoSeries([polygon], crs=crs)), gpd.GeoSeries)
    assert len(to_lonlat([polygon, None], crs)) == 2
    assert isinstance(to_lonlat(MultiPolygon([polygon]), crs), MultiPolygon)
    assert isinstance(to_lonlat(Point(0, 0), crs), Point)
    # a region without area stays a point polygon
    collapsed = to_lonlat(Polygon([(1000, 1000)] * 4), crs)
    assert collapsed.geom_type == "Polygon" and collapsed.area == 0
    assert geodesic_area([Point(0, 0), None]).tolist() == [0.0, 0.0]


def test_to_lonlat_errors():
    with pytest.raises(ValueError, match="pass crs"):
        to_lonlat(box(0, 0, 1, 1))
    with pytest.raises(ValueError, match="projected"):
        to_lonlat(box(0, 0, 1, 1), 4326)
    beyond_pole = gpd.GeoDataFrame(geometry=[box(0, 0, 1e6, 8e6)], index=["north"], crs=equal_area_crs())
    with pytest.raises(ValueError, match=r"1 row.*'north'"):
        to_lonlat(beyond_pole)
    with pytest.raises(ValueError, match="kind"):
        equal_area_crs("mollweide")
    with pytest.raises(ValueError, match="lat_0"):
        equal_area_crs(lat_0=10)


def test_check_geodesic_areas():
    source = gpd.GeoDataFrame(geometry=[box(0, 0, 1000, 1000), box(2000, 0, 3000, 1000)], crs=equal_area_crs())
    check = check_geodesic_areas(source, [1e6, 2e6])
    np.testing.assert_allclose(check.log2_error, [0, -1], atol=1e-4)
    assert check.max_error_pct == pytest.approx(100, abs=0.1)
    assert check.mean_error_pct == pytest.approx(50, abs=0.1)
    with pytest.raises(ValueError, match="shape"):
        check_geodesic_areas(source, [1.0])


@pytest.mark.parametrize("projection", ["cea", "eqearth", "sinu", "moll"])
def test_equal_area_projections_have_no_distortion(projection):
    world = load_world()
    assert area_distortion(world.set_crs(SPHERE, allow_override=True).to_crs(sphere_crs(projection))) < 1e-3


def test_distortion_of_other_projections():
    world = load_world()
    robinson = world.to_crs("+proj=robin")
    assert area_distortion(robinson) > 0.5
    assert np.isnan(area_distortion(world))


def codes(gdf):
    return [(issue.kind, issue.severity) for issue in validate_geometries(gdf).issues]


def test_projection_warning():
    regions = gpd.GeoDataFrame(geometry=[box(0, 30, 10, 40), box(0, 60, 10, 70)], crs=4326)
    assert ("crs", "warning") in codes(regions.to_crs(3857))
    assert ("crs", "warning") not in codes(regions.to_crs(equal_area_crs("laea", lat_0=50)))
    # a conformal projection over a small area has a nearly constant area scale
    city = gpd.GeoDataFrame(geometry=[box(5, 52, 5.1, 52.1)], crs=4326)
    assert ("crs", "warning") not in codes(city.to_crs(3857))
    assert ("crs", "warning") not in codes(city.to_crs(32631))
    assert ("crs", "warning") not in codes(city.set_crs(None, allow_override=True))


@pytest.mark.parametrize("projection", ["cea", "moll", "eck4"])
def test_world_round_trip(projection):
    world = load_world()
    world = world.set_geometry(world.geometry.segmentize(0.25)).set_crs(SPHERE, allow_override=True)
    projected = world.to_crs(sphere_crs(projection))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = to_lonlat(projected)
    assert result.is_valid.all()
    error = np.abs(geodesic_area(result) / projected.area - 1)
    assert error.max() < 0.0022
    assert error.mean() < 0.00009

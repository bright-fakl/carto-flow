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


def _southern_sector() -> Polygon:
    """Longitudes -60 to 60 south of latitude -70, with a vertex every degree along the parallel and the pole."""
    lon = np.arange(-60.0, 61.0)
    return Polygon([*((x, -70.0) for x in lon), *((x, -90.0) for x in lon[::-1])])


@pytest.mark.parametrize("projection", ["aea +lat_1=20 +lat_2=60", "eqdc +lat_1=20 +lat_2=60"])
def test_to_lonlat_keeps_an_edge_along_a_curved_pole_on_the_pole(projection):
    """A conic projection draws the pole as an arc; the straight line between two of its points is not taken."""
    frame = gpd.GeoDataFrame(geometry=[_southern_sector()], crs=SPHERE).to_crs(sphere_crs(projection))

    out = to_lonlat(frame)

    lon, lat = shapely.get_coordinates(out.geometry.values).T
    inside = (np.abs(lon) < 59.5) & (lat < -75.0)
    np.testing.assert_allclose(lat[inside], -90.0, rtol=0, atol=1e-5)
    assert out.geometry.is_valid.all()


def test_to_lonlat_adds_points_on_a_straight_pole_line():
    sector = Polygon([(-60, -70), (60, -70), (60, -90), (-60, -90)])
    frame = gpd.GeoDataFrame(geometry=[sector], crs=SPHERE).to_crs(sphere_crs("cea"))

    lon, lat = shapely.get_coordinates(to_lonlat(frame).geometry.values).T

    assert ((lat == -90.0) & (np.abs(lon) < 59.0)).sum() > 100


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


def _back(result, crs):
    """The converted polygons in the plane again, with vertices added in longitude and latitude."""
    result = result.set_geometry(result.geometry.segmentize(0.05))
    return shapely.union_all(result.to_crs(crs).geometry.values)


def _polar(pole, geometry, holes=()):
    crs = sphere_crs(f"laea +lat_0={pole}")
    if holes:
        geometry = Polygon(geometry, holes)
    return crs, gpd.GeoDataFrame(geometry=[geometry], crs=crs)


POLE_SHAPES = {
    "corner": box(0, 0, 1e6, 1e6),
    "corner_other_quadrant": box(-1e6, -1e6, 0, 0),
    "edge": Polygon([(-1e6, 0), (1e6, 0), (1e6, 1e6), (-1e6, 1e6)]),
    "edge_off_vertex": Polygon([(-1e6 - 7, 0), (1e6 + 13, 0), (1e6, 1e6), (-1e6, 1e6)]),
    "wedge": Polygon([(0, 0), (1e6, 0), (1e6, 1e5)]),
    "reflex": Polygon([(0, 0), (1e6, 0), (1e6, 1e6), (-1e6, 1e6), (-1e6, -1e6), (0, -1e6)]),
    "repeated_vertex": Polygon([(0, 0), (0, 0), (1e6, 0), (1e6, 1e6), (0, 1e6), (0, 0)]),
    "later_vertex": Polygon([(1e6, 0), (1e6, 1e6), (0, 1e6), (0, 0)]),
    "multi": MultiPolygon([box(0, 0, 1e6, 1e6), box(-1e6, -1e6, -5e5, -5e5)]),
    "hole": Polygon([(-2e6, -2e6), (2e6, -2e6), (2e6, 2e6), (-2e6, 2e6)], [[(0, 0), (0, 5e5), (5e5, 5e5)]]),
    "around_the_pole": box(-1e6, -1e6, 1e6, 1e6),
}


ENCLOSING = ["hole", "around_the_pole"]


@pytest.mark.parametrize("split", [True, False])
@pytest.mark.parametrize("pole", [90, -90])
@pytest.mark.parametrize("shape", list(POLE_SHAPES))
def test_polygon_touching_a_pole(shape, pole, split):
    crs, source = _polar(pole, POLE_SHAPES[shape])
    original = source.geometry.iloc[0]
    result = to_lonlat(source, split=split)
    assert result.geometry.iloc[0].is_valid
    # the same polygon on the earth: converted back, it covers the same area of the plane
    back = _back(result, crs)
    assert shapely.symmetric_difference(back, original).area < 1e-3 * original.area
    assert geodesic_area(result, SPHERE)[0] == pytest.approx(original.area, rel=2e-3)
    if not split and shape not in ENCLOSING:
        # A ring around the pole is closed along it, which is a spike in the plane, and the cut at longitude 180 adds
        # vertices; a polygon that stays in one piece without a pole inside has neither.
        assert shapely.hausdorff_distance(back, original) < 3e4


def test_vertex_on_a_pole_has_the_longitudes_of_its_edges():
    # The corner of the square is on the pole; the square lies between the meridians 90 and 180.
    _, source = _polar(90, box(0, 0, 1e6, 1e6))
    lon_min, _, lon_max, lat_max = to_lonlat(source).total_bounds
    assert (lon_min, lon_max, lat_max) == pytest.approx((90, 180, 90))
    # at the south pole the same square lies between the meridians -90 and 0
    _, source = _polar(-90, box(0, 0, 1e6, 1e6))
    lon_min, lat_min, lon_max, _ = to_lonlat(source).total_bounds
    assert lon_max - lon_min == pytest.approx(90)
    assert lat_min == pytest.approx(-90)


@pytest.mark.parametrize(
    ("epsg", "lon_min", "lon_max"),
    [(3995, 90, 180), (3031, 0, 90)],
    ids=["arctic_polar_stereographic", "antarctic_polar_stereographic"],
)
def test_corner_on_the_pole_in_a_polar_stereographic_projection(epsg, lon_min, lon_max):
    # A projection whose inverse returns longitude 0 at the pole: the square lies between the two meridians of its
    # edges. (The Lambert equal-area projections of the tests above return the right longitudes there already.)
    source = gpd.GeoDataFrame(geometry=[box(0, 0, 1e6, 1e6)], crs=f"EPSG:{epsg}")
    bounds = to_lonlat(source).total_bounds
    assert (bounds[0], bounds[2]) == pytest.approx((lon_min, lon_max))


def test_pole_on_a_line_keeps_the_longitudes_of_its_vertices():
    # In a cylindrical projection the pole is a line, and each point on it has a longitude.
    crs = equal_area_crs()
    y = pyproj.Transformer.from_crs(SPHERE, crs, always_xy=True).transform(0, 90)[1]
    x = pyproj.Transformer.from_crs(SPHERE, crs, always_xy=True).transform(30, 0)[0]
    polygon = Polygon([(x, y), (2 * x, y), (2 * x, y - 1e6), (x, y - 1e6)])
    result = to_lonlat(polygon, crs)
    assert result.is_valid
    assert result.bounds[0] == pytest.approx(30)
    assert result.bounds[2] == pytest.approx(60)
    assert len(result.exterior.coords) == len(to_lonlat(polygon, crs, split=False).exterior.coords)

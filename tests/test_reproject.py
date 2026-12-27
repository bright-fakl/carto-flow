"""Reprojection that does not tear polygons at the edge of the new map."""

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box

from carto_flow._map import SPHERE, read
from carto_flow.geo_utils import reproject, to_lonlat
from carto_flow.noncontiguous_cartogram import create_noncontiguous_cartogram
from carto_flow.symbol_cartogram import create_symbol_cartogram

#: A world map with its edge at 30 degrees west
PACIFIC = "+proj=eqearth +lon_0=150"


def frame(*geometries, crs="EPSG:4326"):
    return gpd.GeoDataFrame({"value": np.arange(len(geometries)) + 1.0}, geometry=list(geometries), crs=crs)


def torn(data):
    """Whether an edge runs across a third of a world map."""
    lines = shapely.get_parts(shapely.boundary(np.asarray(data.geometry.values, dtype=object)))
    return any((np.abs(np.diff(shapely.get_coordinates(line)[:, 0])) > 1.1e7).any() for line in lines)


def test_a_polygon_across_the_edge_is_cut():
    out = reproject(frame(box(-40, 0, -20, 10)), PACIFIC)
    assert out.geometry.iloc[0].geom_type == "MultiPolygon"
    assert len(out.geometry.iloc[0].geoms) == 2
    assert out.is_valid.all()
    assert not torn(out)


def test_other_geometries_are_those_of_to_crs():
    data = frame(box(0, 0, 10, 10), box(-40, 0, -20, 10))
    out = reproject(data, PACIFIC)
    assert shapely.equals_exact(out.geometry.iloc[0], data.to_crs(PACIFIC).geometry.iloc[0])
    assert list(out.value) == [1.0, 2.0]


def test_neighbors_get_the_same_points_on_the_edge():
    north = Polygon([(-40, 0), (-20, 3), (-20, 10), (-40, 10)])
    south = Polygon([(-20, 3), (-40, 0), (-40, -10), (-20, -10)])
    out = reproject(frame(north, south), "+proj=cea +lon_0=150")
    a, b = (set(map(tuple, shapely.get_coordinates(g))) for g in out.geometry)
    edge = max(abs(x) for x, _ in a)
    # the shared edge is cut at one place, which both regions have on both sides of the map
    assert len({(x, y) for x, y in a & b if abs(x) > edge - 1}) == 2


def test_parts_split_at_180_are_joined():
    data = frame(MultiPolygon([box(170, 0, 180, 10), box(-180, 0, -170, 10)]))
    out = reproject(data, PACIFIC)
    assert len(shapely.get_parts(out.geometry.iloc[0])) == 1
    assert out.is_valid.all()


def test_a_hole_across_the_edge():
    ring = Polygon(box(-50, -20, -10, 20).exterior, [box(-35, -5, -25, 5).exterior.coords])
    out = reproject(frame(ring), PACIFIC)
    assert out.is_valid.all()
    assert len(shapely.get_parts(out.geometry.iloc[0])) == 2
    assert not torn(out)


@pytest.mark.parametrize("crs", ["EPSG:3413", "EPSG:3031"])
def test_a_polygon_around_a_pole(crs):
    cap = frame(Point(0, 0).buffer(2e6, 8), crs=crs)
    for target in (PACIFIC, "EPSG:4326"):
        out = reproject(cap, target)
        assert out.is_valid.all()
        assert out.geometry.iloc[0].geom_type == "Polygon"


def test_from_a_map_with_another_edge():
    data = frame(box(-40, 0, -20, 10))
    there = reproject(data, PACIFIC)
    back = reproject(there, "+proj=eqearth +lon_0=0")
    assert len(shapely.get_parts(back.geometry.iloc[0])) == 1
    direct = data.to_crs("+proj=eqearth").geometry.iloc[0]
    assert back.geometry.iloc[0].symmetric_difference(direct).area < 0.01 * direct.area


def test_longitudes_from_0_to_360():
    out = reproject(frame(box(170, 0, 200, 10)), "+proj=cea +lon_0=0")
    assert len(shapely.get_parts(out.geometry.iloc[0])) == 2
    assert not torn(out)


def test_lines_series_and_empty_geometries():
    data = gpd.GeoSeries([LineString([(-50, 0), (-10, 20)]), None, Polygon()], crs=4326, name="shape")
    out = reproject(data, PACIFIC)
    assert isinstance(out, gpd.GeoSeries)
    assert out.name == "shape"
    assert out.iloc[0].geom_type == "MultiLineString"
    assert out.iloc[1] is None
    assert out.iloc[2].is_empty


def test_another_datum():
    out = reproject(frame(box(-40, 0, -20, 10)), "+proj=robin +lon_0=150 +ellps=intl +towgs84=-87,-98,-121")
    assert out.is_valid.all()
    assert not torn(out)


@pytest.mark.parametrize("crs", ["EPSG:32631", "EPSG:3413", "+proj=laea +lon_0=10"])
def test_maps_with_another_edge_raise(crs):
    with pytest.raises(ValueError, match="line of longitude"):
        reproject(frame(box(2, 45, 4, 47)), crs)


def test_data_without_a_coordinate_system_raises():
    with pytest.raises(ValueError, match="no coordinate system"):
        reproject(gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)]), PACIFIC)


@pytest.fixture(scope="module")
def pacific_regions():
    """Regions around 30 degrees west, correctly cut for a map with its edge there."""
    boxes = [box(x, y, x + 30, y + 20) for x in (-75, -45, -15) for y in (-10, 10)]
    return reproject(frame(*boxes), PACIFIC)


@pytest.mark.parametrize("projection", ["sphere", "EPSG:8857"])
def test_symbol_results_in_the_input_system_are_not_torn(pacific_regions, projection):
    out = create_symbol_cartogram(pacific_regions, "value", projection=projection).to_geodataframe()
    assert out.crs == pacific_regions.crs
    assert not torn(out)
    assert out.is_valid.all()


@pytest.mark.parametrize("projection", ["sphere", "auto", "+proj=cea +lon_0=0"])
def test_results_in_the_input_system_are_not_torn(pacific_regions, projection):
    out = create_noncontiguous_cartogram(pacific_regions, "value", projection=projection).to_geodataframe()
    assert not torn(out)
    assert out.is_valid.all()


@pytest.mark.parametrize("gap", [1e-9, 4e-6])
@pytest.mark.parametrize(
    "crs", [PACIFIC, "+proj=robin +lon_0=150", "+proj=cea +lon_0=150", "+proj=eqdc +lat_1=20 +lat_2=60 +lon_0=150"]
)
def test_the_sphere_reads_both_sides_of_the_edge_as_one(crs, gap):
    # cut by hand, with sides of different length
    sides = MultiPolygon([box(-50, -10, -30 - gap, 40), box(-30 + gap, 5, -10, 60)])
    data = frame(sides).to_crs(crs)
    joined = to_lonlat(data).geometry.iloc[0]
    assert len(shapely.get_parts(joined)) == 1
    assert joined.is_valid
    assert len(read(data, SPHERE).polygon_region) == 1


def test_a_wider_gap_at_the_edge_is_not_joined():
    data = frame(MultiPolygon([box(-50, -10, -30.001, 40), box(-29.999, 5, -10, 60)])).to_crs(PACIFIC)
    assert len(shapely.get_parts(to_lonlat(data).geometry.iloc[0])) == 2
    assert len(read(data, SPHERE).polygon_region) == 2


def test_the_sphere_reads_the_neighbors_across_the_edge():
    data = reproject(frame(box(-50, 0, -30, 20), box(-30, 5, -10, 30)), PACIFIC)
    map_ = read(data, SPHERE)
    assert len(map_.polygon_region) == 2
    shared = [set(map_.ring_vertices[a:b]) for a, b in zip(map_.ring_offsets[:-1], map_.ring_offsets[1:], strict=True)]
    assert len(shared[0] & shared[1]) > 2

"""join_borders: neighbors whose borders differ by less than a tolerance share them."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import MultiPolygon, Point, Polygon, box

from carto_flow.data import load_us_states
from carto_flow.geo_utils import join_borders, validate_geometries

# two neighbors along x = 10 whose copies of the border partly overlap and partly leave a gap
LEFT = box(0, 0, 10, 10)
RIGHT = Polygon([(10.2, 0), (20, 0), (20, 10), (9.8, 10), (10.3, 5)])


def _frame(*geometries, crs=None):
    return gpd.GeoDataFrame(geometry=list(geometries), crs=crs)


def _mismatched(frame):
    return int((~shapely.is_empty(shapely.coverage_invalid_edges(np.asarray(frame.geometry.values)))).sum())


def _coordinates(geometry):
    return shapely.get_coordinates(geometry).tolist()


@pytest.mark.parametrize("crs", [None, "EPSG:3857"])
def test_plane_closes_partial_overlaps_and_gaps(crs):
    out = join_borders(_frame(LEFT, RIGHT, crs=crs), 0.5)
    assert out.geometry.is_valid.all()
    assert _mismatched(out) == 0
    a, b = out.geometry
    assert a.intersection(b).area == 0
    assert a.intersection(b).length == pytest.approx(10.0, abs=0.2)
    assert a.union(b).geom_type == "Polygon"
    assert not a.union(b).interiors


def test_differences_above_the_tolerance_stay():
    frame = _frame(LEFT, RIGHT)
    out = join_borders(frame, 0.05)
    assert all(a is b for a, b in zip(out.geometry, frame.geometry, strict=True))


def test_point_of_a_neighbor_is_inserted():
    lower, upper = box(10.1, 0, 20, 5), box(10.1, 5, 20, 10)
    out = join_borders(_frame(LEFT, lower, upper), 0.5)
    assert _mismatched(out) == 0
    assert [10.1, 5.0] in _coordinates(out.geometry[0])  # the point of both neighbors


def test_rows_and_rings_that_do_not_change_are_exactly_the_same():
    # clockwise outline with an unusual first point and a repeated vertex, a hole, and parts in this order
    far = Polygon([(40, 0), (40, 10), (50, 10), (50, 10), (50, 0)])
    lake = [(2, 2), (3, 2), (3, 3), (2, 3)]
    island = box(30, 0, 31, 1)
    left = MultiPolygon([island, Polygon([(10, 10), (10, 0), (0, 0), (0, 10)], [lake])])
    frame = gpd.GeoDataFrame(
        {"name": ["far", "left", "right"], "value": [1, 2, 3]},
        geometry=[far, left, RIGHT],
        index=[7, 3, 5],
        crs="EPSG:3857",
    )
    before = frame.copy()
    out = join_borders(frame, 0.5)

    assert out.geometry.iloc[0] is frame.geometry.iloc[0]
    changed = out.geometry.iloc[1]
    assert changed.geom_type == "MultiPolygon"
    assert _coordinates(changed.geoms[0]) == _coordinates(island)
    assert _coordinates(changed.geoms[1].interiors[0]) == _coordinates(left.geoms[1].interiors[0])
    outline = _coordinates(changed.geoms[1].exterior)
    assert outline[3:5] == [[0, 0], [0, 10]]  # same direction and order as the input
    assert not changed.geoms[1].exterior.is_ccw
    assert list(out.index) == [7, 3, 5]
    assert list(out.columns) == ["name", "value", "geometry"]
    assert out.crs == frame.crs
    assert out[["name", "value"]].equals(frame[["name", "value"]])
    assert shapely.equals_exact(frame.geometry.values, before.geometry.values).all()


@pytest.mark.parametrize("crs", [None, "EPSG:4326"])
def test_coasts_and_shared_borders_are_not_simplified(crs):
    # vertices much closer than the tolerance, on the coast and on a border that both neighbors store alike
    t = np.linspace(0, 1, 201)[:-1]
    border = [(1.0, y) for y in np.linspace(0, 1, 201)]
    left = Polygon([(x, 0.0) for x in t] + border + [(x, 1.0) for x in t[::-1]])
    right = Polygon([(2.0, 1.0), *border[::-1], (2.0, 0.0)])
    frame = _frame(left, right, crs=crs)
    out = join_borders(frame, 0.02 if crs is None else 2000.0)
    assert all(a is b for a, b in zip(out.geometry, frame.geometry, strict=True))


def test_matching_borders_are_unchanged():
    states = load_us_states().to_crs("EPSG:5070")
    out = join_borders(states, 100.0)
    # one point where the border of Virginia and North Carolina reaches the coast is missing in one of the two
    changed = [i for i, (a, b) in enumerate(zip(out.geometry, states.geometry, strict=True)) if a is not b]
    assert len(changed) == 1
    before, after = states.geometry.iloc[changed[0]], out.geometry.iloc[changed[0]]
    assert shapely.get_num_coordinates(after) == shapely.get_num_coordinates(before) + 1


def test_globe_takes_meters():
    # 0.0001 degrees of longitude are 11 m on the equator
    frame = _frame(box(0, -1, 1, 1), box(1.0001, -1, 2, 1), crs="EPSG:4326")
    assert join_borders(frame, 5.0).geometry[0] is frame.geometry[0]
    out = join_borders(frame, 20.0)
    assert _mismatched(out) == 0
    assert out.geometry[0].bounds[2] == pytest.approx(1.00005, abs=1e-9)
    assert out.crs == frame.crs


def test_globe_joins_across_longitude_180():
    west = Polygon([(179, 0), (180, 0), (180, 1), (180, 2), (179, 2)])
    east = Polygon([(-179.9999, 0), (-179, 0), (-179, 2), (-179.9999, 2)])
    frame = _frame(west, east, crs="EPSG:4326")
    out = join_borders(frame, 20.0)
    a, b = out.geometry
    assert a.is_valid
    assert b.is_valid
    # the two copies of the border are on longitude 180, each written on the side of its region
    assert a.bounds[0] == 179
    assert a.bounds[2] == 180
    assert b.bounds[0] == -180
    assert b.bounds[2] == -179
    assert {y for x, y in _coordinates(a) if x == 180} == {y for x, y in _coordinates(b) if x == -180} == {0, 1, 2}


def test_globe_takes_longitudes_above_180():
    frame = _frame(box(189, 0, 190, 1), box(190.0001, 0, 191, 1), crs="EPSG:4326")
    out = join_borders(frame, 20.0)
    assert _mismatched(out) == 0
    assert out.geometry[1].bounds[0] == pytest.approx(190.00005, abs=1e-9)


def test_series_and_rows_without_an_area():
    point = Polygon([(5, 5)] * 4)
    series = gpd.GeoSeries([LEFT, None, Polygon(), point, RIGHT], index=list("abcde"), crs="EPSG:3857", name="shape")
    out = join_borders(series, 0.5)
    assert isinstance(out, gpd.GeoSeries)
    assert list(out.index) == list("abcde")
    assert out.name == "shape"
    assert out.crs == series.crs
    assert out["b"] is None
    assert out["c"].is_empty
    assert out["d"] is series["d"]
    assert _mismatched(out.iloc[[0, 4]].to_frame("geometry").set_geometry("geometry")) == 0


def test_a_region_narrower_than_the_tolerance_is_empty_with_a_warning():
    frame = _frame(box(0, 0, 10, 10), box(10, 0, 10.1, 10), box(10.1, 0, 20, 10))
    with pytest.warns(UserWarning, match=r"rows \[1\] are narrower"):
        out = join_borders(frame, 0.5)
    assert len(out) == 3
    assert out.geometry[1].is_empty
    assert _mismatched(out.iloc[[0, 2]]) == 0


def test_output_passes_the_coverage_check():
    frame = _frame(LEFT, RIGHT, crs="EPSG:5070")
    assert validate_geometries(frame, coverage=True).warnings
    assert not validate_geometries(join_borders(frame, 0.5), coverage=True).warnings


@pytest.mark.parametrize("tolerance", [0.0, -1.0, np.nan, np.inf])
def test_tolerance_must_be_positive(tolerance):
    with pytest.raises(ValueError, match="tolerance"):
        join_borders(_frame(LEFT), tolerance)


def test_input_must_be_polygons_in_a_table():
    with pytest.raises(TypeError, match="GeoDataFrame"):
        join_borders([LEFT, RIGHT], 0.5)
    with pytest.raises(ValueError, match=r"rows \[1\]"):
        join_borders(_frame(LEFT, Point(0, 0)), 0.5)

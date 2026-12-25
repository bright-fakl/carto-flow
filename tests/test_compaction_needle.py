"""Tests for compact_coverage: needles thinner than the snap distance, and regions that could be returned empty."""

import warnings

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import GeometryCollection, LineString, MultiPolygon, Polygon, box

import carto_flow.data as data
from carto_flow import compact_coverage
from carto_flow.compaction.mesh import _merge_points, polygon_parts


def regions_around_a_needle(width=0.06):
    """A square with a needle of the given width (meters) that reaches between the two regions to its right. The map
    is 2000 km wide, so points closer than 0.2 m are one vertex."""
    s = 1e6
    mouth, upper_mouth = (s, s / 2), (s, s / 2 + width)
    lower = [(1.25 * s, s / 2), (1.5 * s, s / 2 + 1000.09)]
    upper = [(x, y + width) for x, y in lower]
    tip = (1.75 * s, s / 2)
    return gpd.GeoDataFrame(
        geometry=[
            Polygon([(0, 0), (s, 0), mouth, *lower, tip, *upper[::-1], upper_mouth, (s, s), (0, s)]),
            Polygon([(s, 0), (2 * s, 0), (2 * s, s / 2), tip, *lower[::-1], mouth]),
            Polygon([upper_mouth, *upper, tip, (2 * s, s / 2), (2 * s, s), (s, s)]),
        ],
        crs="EPSG:6933",
    )


def test_a_needle_thinner_than_the_snap_distance_keeps_its_region():
    # some wall points of the needle are one vertex and some straddle two cells of the snapping grid
    source = regions_around_a_needle()
    assert shapely.coverage_is_valid(source.geometry.values)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = compact_coverage(source, 0.3).to_geodataframe()
    np.testing.assert_allclose(result.area, source.area, rtol=1e-3)
    assert shapely.is_valid(result.geometry.values).all()


def test_points_closer_than_the_snap_distance_are_one_vertex():
    # two points 0.02 apart on the two sides of a cell of the grid of size 1, one far away
    points = np.array([[0.49, 0.0], [0.51, 0.0], [5.0, 0.0]])
    merged = _merge_points(points, 1.0)
    np.testing.assert_array_equal(merged, [0, 0, 1])


def test_polygons_of_a_collection_are_all_kept():
    # what make_valid returns for a ring of two lobes that runs twice along a line
    ring = Polygon([(0, 0), (1, 0), (1, 1), (2, 1), (1, 1), (1, 0), (2, 0), (2, -1), (1, -1), (1, 0), (1, -1), (0, -1)])
    valid = shapely.make_valid(ring)
    assert sum(p.area for p in polygon_parts(valid)) == pytest.approx(valid.area)
    nested = GeometryCollection([MultiPolygon([box(0, 0, 1, 1), box(2, 0, 3, 1)]), LineString([(0, 0), (0, 2)])])
    assert [p.area for p in polygon_parts(nested)] == [1.0, 1.0]


def test_warns_when_a_region_is_returned_empty():
    # a region of 1 cm on a map 3000 km wide is smaller than the snap distance
    regions = gpd.GeoDataFrame(
        geometry=[box(0, 0, 1e6, 1e6), box(1e6, 0, 2e6, 1e6), box(3e6, 0, 3e6 + 0.01, 0.01)], crs="EPSG:6933"
    )
    with pytest.warns(UserWarning, match=r"1 of 3 regions are returned with an empty geometry \(at rows \[2\]\)"):
        result = compact_coverage(regions, 0.3).to_geodataframe()
    assert result.geometry.iloc[2].is_empty


def test_the_us_states_keep_every_region():
    states = data.load_us_states()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = compact_coverage(states, 0.3).to_geodataframe()
    assert not result.geometry.is_empty.any()
    before, after = states.to_crs("ESRI:54034").area, result.to_crs("ESRI:54034").area
    np.testing.assert_allclose(after, before, rtol=0.01)

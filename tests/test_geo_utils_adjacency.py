"""Tests for carto_flow.geo_utils.adjacency."""

import pytest
from shapely.geometry import GeometryCollection, LineString, Point, box

from carto_flow.geo_utils.adjacency import contact_tolerance, find_bordering_pairs, mean_region_diameter


def _ij(pairs):
    return [(i, j) for i, j, _ in pairs]


def _pairs(geoms, buffer=0.01, min_length=0.05):
    return _ij(find_bordering_pairs(geoms, buffer=buffer, min_length=min_length))


def test_shared_edge_is_a_border_with_its_length():
    pairs = find_bordering_pairs([box(0, 0, 1, 1), box(1, 0, 2, 1), box(5, 5, 6, 6)], buffer=0.01, min_length=0.05)
    assert _ij(pairs) == [(0, 1)]
    assert pairs[0][2] == pytest.approx(1.0, rel=0.05)


def test_corner_touch_counts_only_below_the_minimum_length():
    squares = [box(0, 0, 1, 1), box(1, 1, 2, 2)]
    assert _pairs(squares, buffer=0.001, min_length=0.001) == [(0, 1)]
    assert _pairs(squares) == []


def test_gap_smaller_than_the_buffer_is_bridged():
    boxes = [box(0, 0, 1, 1), box(1.05, 0, 2, 1)]
    assert _pairs(boxes, buffer=0.1, min_length=0.1) == [(0, 1)]
    assert _pairs(boxes, buffer=0.04, min_length=0.04) == []


def test_pair_across_a_strait_is_not_a_border():
    assert _pairs([box(0, 0, 1, 1), box(1.3, 0, 2.3, 1)]) == []


def test_tiny_shared_edge_is_below_or_above_the_minimum():
    boxes = [box(0, 0, 1, 1), box(1, 0, 2, 0.02)]
    assert _pairs(boxes, min_length=0.01) == [(0, 1)]
    assert _pairs(boxes, min_length=0.05) == []


def test_min_length_is_in_coordinate_units():
    boxes = [box(0, 0, 1, 1), box(1, 0, 2, 0.4)]
    assert _pairs(boxes, min_length=0.3) == [(0, 1)]
    assert _pairs(boxes, min_length=0.5) == []


def test_output_is_sorted():
    geoms = [box(0, 0, 1, 1), box(1, 0, 2, 1), box(2, 0, 3, 1)]
    assert _pairs(geoms) == [(0, 1), (1, 2)]


def test_degenerate_input():
    assert _pairs([]) == []
    assert _pairs([box(0, 0, 1, 1)]) == []
    assert _pairs([Point(0, 0), Point(1, 1)]) == []
    assert _pairs([box(0, 0, 1, 1), box(1, 0, 2, 1)], buffer=0.0) == []


def test_geometry_collection_does_not_crash():
    # Clipping Voronoi cells to a boundary can leave a GeometryCollection with a
    # zero-area LineString part; shapely.boundary of a collection is None.
    gc = GeometryCollection([box(0, 0, 1, 1), LineString([(0, 1), (0, 2)])])
    assert _pairs([gc, box(1, 0, 2, 1)]) == [(0, 1)]


def test_point_cell_borders_its_neighbours():
    # A cell that degraded to a Point has no boundary length; it is measured by the other direction.
    squares = [box(0, 0, 1, 1), box(1, 0, 2, 1)]
    pairs = find_bordering_pairs([*squares, Point(1.0, 0.5)], buffer=0.1, min_length=0.1)
    assert (0, 2) in _ij(pairs)
    assert (1, 2) in _ij(pairs)
    assert all(length > 0 for _, _, length in pairs)


def test_mean_region_diameter_is_the_diameter_of_the_circle_with_the_mean_area():
    assert mean_region_diameter([box(0, 0, 1, 1), box(2, 0, 3, 1)]) == pytest.approx(2 / 3.141592653589793**0.5)
    assert mean_region_diameter([]) == 0.0


def test_contact_tolerance_is_a_thousandth_of_the_mean_side():
    assert contact_tolerance([box(0, 0, 2, 2), box(5, 5, 7, 7)]) == pytest.approx(0.002)
    assert contact_tolerance([]) == 0.0


def test_find_neighbor_pairs_defaults_and_distance_tolerance():
    from carto_flow.symbol_cartogram.adjacency import find_neighbor_pairs

    squares = [box(0, 0, 1, 1), box(1, 0, 2, 1), box(2, 1, 3, 2), box(5, 5, 6, 6)]
    # shared edge: neighbors; corner touch (1, 2) and a far square: not
    assert _ij(find_neighbor_pairs(squares)) == [(0, 1)]
    # a gap of 0.05 is bridged by distance_tolerance 0.1 but not by the default buffer (0.01 * diameter)
    gapped = [box(0, 0, 1, 1), box(1.05, 0, 2, 1)]
    assert find_neighbor_pairs(gapped) == []
    assert _ij(find_neighbor_pairs(gapped, distance_tolerance=0.1)) == [(0, 1)]

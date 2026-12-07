"""Tests for carto_flow.geo_utils.adjacency."""

import pytest
from shapely.geometry import GeometryCollection, LineString, Point, box

from carto_flow.geo_utils.adjacency import find_adjacent_pairs, find_bordering_pairs


def test_adjacent_squares_are_found():
    pairs = find_adjacent_pairs([box(0, 0, 1, 1), box(1, 0, 2, 1), box(5, 5, 6, 6)])
    assert [(i, j) for i, j, _ in pairs] == [(0, 1)]


def test_geometry_collection_does_not_crash():
    # Clipping Voronoi cells to a boundary can leave a GeometryCollection with a
    # zero-area LineString part; shapely.boundary of a collection is None.
    gc = GeometryCollection([box(0, 0, 1, 1), LineString([(0, 1), (0, 2)])])
    pairs = find_adjacent_pairs([gc, box(1, 0, 2, 1)])
    assert [(i, j) for i, j, _ in pairs] == [(0, 1)]


def test_point_cell_is_adjacent_to_its_neighbours():
    # A cell that degraded to a Point has an EMPTY boundary (not None), so the
    # shared-length computation must fall back to the buffered intersection.
    squares = [box(0, 0, 1, 1), box(1, 0, 2, 1)]
    point = Point(1.0, 0.5)
    pairs = find_adjacent_pairs([*squares, point], distance_tolerance=0.1)
    assert (0, 2) in [(i, j) for i, j, _ in pairs]
    assert (1, 2) in [(i, j) for i, j, _ in pairs]
    assert all(length > 0 for _, _, length in pairs)


def _ij(pairs):
    return [(i, j) for i, j, _ in pairs]


def test_shared_edge_length_is_the_edge_length():
    pairs = find_adjacent_pairs([box(0, 0, 1, 1), box(1, 0, 2, 1)])
    assert _ij(pairs) == [(0, 1)]
    assert pairs[0][2] == pytest.approx(1.0, rel=0.01)


def test_corner_touch_counts_for_the_tolerance_test_but_not_for_the_minimum_border():
    squares = [box(0, 0, 1, 1), box(1, 1, 2, 2)]
    assert _ij(find_adjacent_pairs(squares)) == [(0, 1)]
    assert find_bordering_pairs(squares) == []
    assert find_adjacent_pairs(squares, min_shared_length=0.05) == []


def test_gap_smaller_than_the_tolerance_is_bridged():
    boxes = [box(0, 0, 1, 1), box(1.05, 0, 2, 1)]
    assert _ij(find_adjacent_pairs(boxes, distance_tolerance=0.1)) == [(0, 1)]
    assert find_adjacent_pairs(boxes, distance_tolerance=0.04) == []


def test_pair_across_a_strait_is_not_adjacent():
    assert find_adjacent_pairs([box(0, 0, 1, 1), box(1.3, 0, 2.3, 1)]) == []
    assert find_bordering_pairs([box(0, 0, 1, 1), box(1.3, 0, 2.3, 1)]) == []


def test_tiny_shared_edge_is_below_or_above_the_minimum():
    boxes = [box(0, 0, 1, 1), box(1, 0, 2, 0.02)]
    assert _ij(find_adjacent_pairs(boxes, min_shared_length=0.01)) == [(0, 1)]
    assert find_adjacent_pairs(boxes, min_shared_length=0.05) == []


def test_min_length_is_an_absolute_minimum_border():
    boxes = [box(0, 0, 1, 1), box(1, 0, 2, 0.4)]
    assert _ij(find_bordering_pairs(boxes, tile_size=1.0, min_length=0.3)) == [(0, 1)]
    assert find_bordering_pairs(boxes, tile_size=1.0, min_length=0.5) == []


def test_min_length_equals_the_same_fraction_of_the_tile_size():
    boxes = [box(0, 0, 1, 1), box(1, 0, 2, 0.4), box(0, 1, 1, 2)]
    by_length = find_bordering_pairs(boxes, tile_size=2.0, min_length=0.2)
    by_fraction = find_bordering_pairs(boxes, tile_size=2.0, min_length_fraction=0.1)
    assert by_length == by_fraction


def test_min_length_and_fraction_are_exclusive():
    with pytest.raises(ValueError, match="not both"):
        find_bordering_pairs([box(0, 0, 1, 1), box(1, 0, 2, 1)], min_length=0.1, min_length_fraction=0.1)


def test_adjacent_pairs_is_bordering_pairs_with_absolute_buffer_and_minimum():
    boxes = [box(0, 0, 1, 1), box(1, 0, 2, 1), box(1.03, 1, 2, 2), box(5, 5, 6, 6)]
    tol = 0.05
    expected = find_bordering_pairs(boxes, tile_size=tol, buffer_fraction=1.0, min_length=tol)
    assert find_adjacent_pairs(boxes, distance_tolerance=tol) == expected
    assert (0, 1) in _ij(expected)
    assert all(3 not in (i, j) for i, j in _ij(expected))

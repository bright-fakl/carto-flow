"""Tests for the geometry of pairs of symbols shared by the centroid and packing layouts."""

import numpy as np
import pytest

from carto_flow.symbol_cartogram.layouts._pairs import (
    directions,
    measure,
    pair_axis,
    pair_reach,
    random_directions,
    symbol_extents,
)

RADII = np.array([1.0, 2.0, 0.5])
FIRST, SECOND = np.array([0, 0, 1]), np.array([1, 2, 2])


def test_circle_extents_are_the_radii_and_square_extents_repeat_them_per_axis():
    assert symbol_extents(RADII, "circle") is RADII
    assert np.array_equal(symbol_extents(RADII, "square"), np.repeat(RADII[:, None], 2, axis=1))


def test_reach_is_the_sum_of_the_extents():
    assert np.array_equal(pair_reach(symbol_extents(RADII, "circle"), FIRST, SECOND), [3.0, 1.5, 2.5])
    assert np.array_equal(
        pair_reach(symbol_extents(RADII, "square"), FIRST, SECOND), np.repeat([[3.0], [1.5], [2.5]], 2, axis=1)
    )


def test_squares_are_boxes_with_equal_extents():
    boxes = pair_reach(np.array([[1.0, 1.0], [2.0, 2.0]]), np.array([0]), np.array([1]))
    assert np.array_equal(boxes, [[3.0, 3.0]])


def test_circle_distance_is_euclidean_and_reach_is_returned_unchanged():
    reach = np.array([3.0, 1.5])
    dist, touch = measure(np.array([[3.0, 4.0], [0.0, -1.0]]), reach, spacing=0.1)
    assert np.array_equal(dist, [5.0, 1.0])
    assert touch is reach


def test_a_given_euclidean_distance_is_used():
    dist, _ = measure(np.array([[3.0, 4.0]]), np.array([1.0]), 0.0, euclidean=np.array([42.0]))
    assert dist[0] == 42.0


def test_sphere_distance_is_the_arc_of_the_chord():
    a, b = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    dist, _ = measure((b - a)[None], np.array([0.1]), 0.0, sphere=True)
    assert dist[0] == pytest.approx(np.pi / 2)


def test_boxes_are_not_supported_on_the_sphere():
    with pytest.raises(ValueError, match="sphere"):
        measure(np.ones((1, 3)), np.ones((1, 2)), 0.0, sphere=True)


def test_box_distance_and_reach_are_taken_along_the_axis_of_the_pair():
    reach = np.array([[3.0, 3.0], [1.5, 1.5]])
    dist, touch = measure(np.array([[3.0, 1.0], [-0.5, -1.0]]), reach, spacing=0.0)
    assert np.array_equal(dist, [3.0, 1.0])
    assert np.array_equal(touch, [3.0, 1.5])


def test_square_distance_is_the_larger_axis_offset():
    rng = np.random.default_rng(0)
    diff = rng.normal(size=(50, 2))
    reach = np.full((50, 2), 0.7)
    dist, _ = measure(diff, reach, spacing=0.05)
    assert np.array_equal(dist, np.abs(diff).max(axis=1))
    assert np.array_equal(pair_axis(diff, reach, 0.05), np.abs(diff).argmax(axis=1))


def test_box_axis_is_the_offset_relative_to_the_reach():
    reach = np.array([[1.0, 4.0]])
    assert pair_axis(np.array([[2.0, 3.0]]), reach, 0.0)[0] == 0
    assert pair_axis(np.array([[2.0, 3.9]]), reach, 0.0)[0] == 0
    assert pair_axis(np.array([[0.5, 3.9]]), reach, 0.0)[0] == 1


def test_circle_directions_are_unit_vectors_between_the_centers():
    diff = np.array([[3.0, 4.0]])
    dist, _ = measure(diff, np.array([1.0]), 0.0)
    assert np.allclose(directions(diff, dist, np.array([1.0]), 0.0), [[0.6, 0.8]])


def test_sphere_directions_follow_the_chord():
    diff = np.array([[0.0, 3.0, 4.0]])
    dist, _ = measure(diff, np.array([0.1]), 0.0, sphere=True)
    assert np.allclose(directions(diff, dist, np.array([0.1]), 0.0, sphere=True), [[0.0, 0.6, 0.8]])


def test_box_directions_follow_the_axis_of_the_pair():
    diff = np.array([[3.0, 1.0], [-1.0, -4.0]])
    reach = np.ones((2, 2))
    dist, _ = measure(diff, reach, 0.0)
    assert np.array_equal(directions(diff, dist, reach, 0.0), [[1.0, 0.0], [0.0, -1.0]])


def test_both_layouts_use_the_same_direction_for_the_same_coincident_pair():
    from carto_flow.symbol_cartogram.layouts.centroid._placement import resolve_overlaps
    from carto_flow.symbol_cartogram.layouts.packing._simulator import TopologyPreservingSimulator

    positions = np.zeros((2, 2))
    half = np.array([0.5, 0.5])
    # the centroid layout draws its directions from the default generator with seed 42; the packing simulator does too
    expected = random_directions(np.full((1, 2), 1.0), 2, 0.0, np.random.default_rng(42))[0]
    assert np.count_nonzero(expected) == 1
    centroid, _ = resolve_overlaps(
        positions, half, shape="square", spacing=0.0, max_iterations=1, global_step_fraction=0.0
    )
    sim = TopologyPreservingSimulator(positions=positions, radii=half, spacing=0.0, shape="square")
    packing = sim._random_directions(sim.all_reach)[0]
    assert np.array_equal(packing, expected)
    offset = centroid[1] - centroid[0]
    assert np.array_equal(np.sign(offset), expected)

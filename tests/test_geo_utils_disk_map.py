"""Maps of points from one polygon into another through the disk."""

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon, box

from carto_flow.geo_utils.disk_map import _transfer, inside_region, through_disk

SQUARE = box(0, 0, 10, 10)
HOLED = Polygon(
    SQUARE.exterior,
    [[(2, 2), (4, 2), (4, 4), (2, 4)], [(6, 6), (8, 6), (8, 8), (6, 8)], [(6, 2), (8, 2), (7, 4)]],
)
CONCAVE = Polygon([(0, 0), (10, 0), (10, 3), (3, 3), (3, 7), (10, 7), (10, 10), (0, 10)])
SHAPES = pytest.mark.parametrize("part", [SQUARE, HOLED, CONCAVE], ids=["square", "holes", "concave"])


def warp(xy):
    return xy + 0.4 * np.sin(xy[:, ::-1] / 2)


def rings_of(part, move):
    """The rings of the output polygon as ``through_disk`` takes them: ``(positions, original positions)``."""
    part = shapely.geometry.polygon.orient(shapely.segmentize(part, 0.2))
    out = []
    for ring in [part.exterior, *part.interiors]:
        xy = shapely.get_coordinates(ring)[:-1]
        out.append((move(xy), xy))
    return out


def points_in(part, n=2000):
    x0, y0, x1, y1 = part.bounds
    xy = np.random.default_rng(0).uniform((x0, y0), (x1, y1), (n, 2))
    return xy[shapely.contains_xy(part, xy[:, 0], xy[:, 1])]


@SHAPES
def test_same_outline_leaves_points_nearly_in_place(part):
    # The two outlines are triangulated separately, so points shift by the error of the mesh. A cut to a hole follows
    # mesh edges and can pass on either side of the straight line, which shifts the points next to it by about one
    # triangle.
    points = points_in(part)
    for h in (0.2, 0.025):
        out = through_disk(points, part, rings_of(part, np.copy), h)
        shift = np.linalg.norm(out - points, axis=1)
        assert shift.max() < 2 * h
        assert np.median(shift) < h / 100


@SHAPES
def test_points_end_inside_the_output_polygon(part):
    rings = rings_of(part, warp)
    output = Polygon(rings[0][0], [X for X, _ in rings[1:]])
    out = through_disk(points_in(part), part, rings, 0.5)
    assert shapely.contains_xy(output, out[:, 0], out[:, 1]).all()


def test_hole_order_of_the_output_does_not_matter():
    points = points_in(HOLED)
    outer, *holes = rings_of(HOLED, np.copy)
    expected = through_disk(points, HOLED, [outer, *holes], 0.2)
    out = through_disk(points, HOLED, [outer, *holes[::-1]], 0.2)
    assert out == pytest.approx(expected, abs=0.05)


def test_none_if_the_ring_counts_differ():
    assert through_disk(points_in(HOLED), HOLED, rings_of(SQUARE, np.copy), 0.5) is None


def test_transfer_keeps_barycentric_coordinates_and_takes_outside_points_to_the_nearest_triangle():
    P = np.array([[0.0, 0], [1, 0], [1, 1], [0, 1]])
    tri = np.array([[0, 1, 2], [0, 2, 3]])
    points = np.array([[0.75, 0.25], [0.5, 0.5], [0, 0], [2, 0.5]])
    out = _transfer(points, P, 2 * P + 1, tri)
    assert out[:3] == pytest.approx(2 * points[:3] + 1)
    assert shapely.intersects_xy(box(1, 1, 3, 3), *out[3])
    assert _transfer(points[:0], P, P, tri).shape == (0, 2)


def test_inside_region():
    assert inside_region(np.array([1.0, 1.0]), HOLED).tolist() == [1, 1]
    for point in ([3, 3], [11, 5]):  # in a hole, outside the outer ring
        moved = inside_region(np.array(point, float), HOLED)
        assert shapely.contains_xy(HOLED, *moved)
        assert np.linalg.norm(moved - point) == pytest.approx(1, abs=0.01)

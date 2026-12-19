"""Shapes with a circle that touches every side shrink to scaled copies."""

import numpy as np
import pytest
import shapely
from shapely import affinity

from carto_flow.proportional_cartogram import shrink, split
from carto_flow.proportional_cartogram._inset import _incircle_center, _Inset


def _regular(sides, turn=0.3, center=(5e5, 4e6), radius=1e4):
    angles = turn + np.linspace(0, 2 * np.pi, sides, endpoint=False)
    return shapely.Polygon(np.column_stack([np.cos(angles), np.sin(angles)]) * radius + center)


QUALIFY = {
    "triangle": _regular(3),
    "square": shapely.box(0, 0, 2, 2),
    "hexagon": _regular(6),
    "circle": shapely.Point(3, 4).buffer(2),
    "clockwise": shapely.box(0, 0, 2, 2).reverse(),
    "extra vertex on a side": shapely.Polygon([(0, 0), (1, 0), (2, 0), (2, 2), (0, 2)]),
}
OTHERS = {
    "rectangle": shapely.box(0, 0, 3, 2),
    "L": shapely.Polygon([(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]),
    "ring": shapely.Point(0, 0).buffer(2).difference(shapely.Point(0, 0).buffer(1)),
    "two squares": shapely.MultiPolygon([shapely.box(0, 0, 1, 1), shapely.box(2, 0, 3, 1)]),
    "star": shapely.Polygon([
        (r * np.cos(a), r * np.sin(a))
        for a, r in zip(np.linspace(0, 2 * np.pi, 10, endpoint=False), [2, 1] * 5, strict=False)
    ]),
}


def _quadrilateral():
    """A quadrilateral around the unit circle, which is not regular."""
    angles = np.radians([-90, 20, 100, 200])
    ends = []
    for a, b in zip(angles, np.roll(angles, -1), strict=False):
        ends.append(np.linalg.solve([[np.cos(a), np.sin(a)], [np.cos(b), np.sin(b)]], [1, 1]))
    return shapely.Polygon(ends)


QUALIFY["quadrilateral"] = _quadrilateral()


@pytest.mark.parametrize("geom", QUALIFY.values(), ids=QUALIFY.keys())
def test_scaled_copy_is_the_inward_buffer(geom):
    center = _incircle_center(geom)
    assert center is not None
    radius = geom.exterior.distance(shapely.Point(center))
    for share in (0.04, 0.5, 0.9):
        target = share * geom.area
        core, error = _Inset(geom).core(target, 1e-6 * target)
        assert abs(error) <= 1e-9 * target
        buffered = geom.buffer(-radius * (1 - np.sqrt(share)))
        assert core.symmetric_difference(buffered).area <= 1e-6 * geom.area


@pytest.mark.parametrize("geom", OTHERS.values(), ids=OTHERS.keys())
def test_other_shapes_have_no_incircle(geom):
    assert _incircle_center(geom) is None


def test_no_grid_for_a_scaled_copy():
    inset = _Inset(shapely.box(0, 0, 2, 2))
    inset.core(1.0, 0.01)
    assert "_grid" not in vars(inset)


def test_shrink_and_ring_cut_of_a_circle():
    circle = shapely.Point(0, 0).buffer(1)
    core = affinity.scale(circle, np.sqrt(0.2), np.sqrt(0.2), origin=(0, 0))
    assert shrink(circle, [0.2, 0.3, 0.5])[0].symmetric_difference(core).area < 1e-12
    parts = split(circle, [0.2, 0.4, 0.4], strategy="radial_treemap", first_cut="ring")
    np.testing.assert_allclose([p.area / circle.area for p in parts], [0.2, 0.4, 0.4], rtol=1e-4)

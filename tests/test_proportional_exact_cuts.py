"""Straight cuts give each part its area."""

import numpy as np
import pytest
import shapely
from shapely import affinity

from carto_flow.proportional_cartogram import split
from carto_flow.proportional_cartogram._cut import _cut_position

L = shapely.Polygon([(0, 0), (4, 0), (4, 1), (1, 1), (1, 3), (0, 3)])
SHAPES = {
    "square": shapely.box(0, 0, 1, 1),
    "circle": shapely.Point(0, 0).buffer(1),
    "L": L,
    "clockwise": L.reverse(),
    "hole": shapely.box(0, 0, 4, 4).difference(shapely.box(1, 1, 3, 2)),
    "two parts": shapely.MultiPolygon([shapely.box(0, 0, 1, 2), shapely.box(3, 1, 5, 4)]),
    "far from the origin": affinity.translate(L, 5e6, 4e6),
}


@pytest.mark.parametrize("geom", SHAPES.values(), ids=SHAPES.keys())
@pytest.mark.parametrize("axis", [0, 1])
def test_area_below_the_position_is_the_share(geom, axis):
    x0, y0, x1, y1 = geom.bounds
    for share in (1e-6, 0.1, 0.5, 0.77, 1 - 1e-6):
        c = _cut_position(geom, share, axis)
        below = shapely.box(x0, y0, c, y1) if axis == 0 else shapely.box(x0, y0, x1, c)
        assert geom.intersection(below).area == pytest.approx(share * geom.area, abs=1e-8 * geom.area)


@pytest.mark.parametrize("geom", SHAPES.values(), ids=SHAPES.keys())
@pytest.mark.parametrize(
    "kwargs", [{"alternate": False}, {}, {"strategy": "treemap"}], ids=["strips", "steps", "treemap"]
)
def test_parts_have_their_areas(geom, kwargs):
    shares = [0.4, 0.25, 0.2, 0.1, 0.05]
    parts = split(geom, shares, **kwargs)
    np.testing.assert_allclose([p.area / geom.area for p in parts], shares, atol=1e-8)
    assert all(p.geom_type in ("Polygon", "MultiPolygon") for p in parts)


def test_a_gap_between_parts_is_not_cut():
    geom = SHAPES["two parts"]
    first, second = split(geom, [0.25, 0.75])
    assert first.equals(geom.geoms[0])
    assert second.equals(geom.geoms[1])


@pytest.mark.parametrize("direction", ["vertical", "horizontal"])
def test_equal_halves_come_left_or_lower_first(direction):
    axis = 0 if direction == "vertical" else 1
    for angle in range(0, 90, 7):
        geom = affinity.rotate(SHAPES["circle"], angle)
        first, second = split(geom, [0.5, 0.5], direction=direction)
        assert first.bounds[axis] < second.bounds[axis]


@pytest.mark.parametrize(
    "kwargs", [{"alternate": False}, {}, {"strategy": "treemap"}], ids=["strips", "steps", "treemap"]
)
@pytest.mark.parametrize(
    "shares",
    [
        [1e-6, 1 - 1e-6],
        [0.5, 1e-5, 0.5 - 1e-5],
        [1 - 2e-6, 1e-6, 1e-6],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.6, 0.4, 0.0],
    ],
    ids=str,
)
def test_small_and_zero_shares_keep_their_areas(kwargs, shares):
    geom = SHAPES["circle"]
    parts = split(geom, shares, **kwargs)
    np.testing.assert_allclose([p.area / geom.area for p in parts], shares, atol=1e-9)


def test_small_shares_with_a_reference_layout():
    geom = SHAPES["square"]
    shares = [0.0, 1e-6, 0.5, 0.5 - 1e-6]
    parts = split(geom, shares, strategy="treemap", treemap_reference=[0.25] * 4)
    np.testing.assert_allclose([p.area for p in parts], shares, atol=1e-9)

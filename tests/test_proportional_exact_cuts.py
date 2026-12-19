"""Straight cuts give each part its area."""

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely import affinity

from carto_flow.proportional_cartogram import partition_geometries, split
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
        c = _cut_position(geom, share, 90 * axis)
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


ANGLES = [17.0, 45, 135.5, 180, 270, -30]


def _along(geom, angle):
    """The position of the centroid along the direction *angle*."""
    return geom.centroid.x * np.cos(np.radians(angle)) + geom.centroid.y * np.sin(np.radians(angle))


@pytest.mark.parametrize("geom", SHAPES.values(), ids=SHAPES.keys())
@pytest.mark.parametrize("angle", ANGLES)
@pytest.mark.parametrize(
    "kwargs", [{"alternate": False}, {}, {"strategy": "treemap"}], ids=["strips", "steps", "treemap"]
)
def test_parts_at_an_angle_have_their_areas_and_cover_the_shape(geom, angle, kwargs):
    shares = [0.4, 0.25, 0.2, 0.1, 0.05]
    parts = split(geom, shares, direction=angle, **kwargs)
    np.testing.assert_allclose([p.area / geom.area for p in parts], shares, atol=1e-7)
    assert shapely.union_all(parts).symmetric_difference(geom).area <= 1e-6 * geom.area


@pytest.mark.parametrize("angle", ANGLES)
def test_strips_follow_each_other_along_the_angle(angle):
    parts = split(SHAPES["circle"], [0.25] * 4, direction=angle, alternate=False)
    assert np.all(np.diff([_along(p, angle) for p in parts]) > 0)


@pytest.mark.parametrize(("name", "angle"), [("vertical", 0), ("horizontal", 90), ("vertical", 360)])
@pytest.mark.parametrize("strategy", ["sequential", "treemap"])
def test_names_are_angles(name, angle, strategy):
    shares = [0.4, 0.3, 0.2, 0.1]
    named = split(L, shares, direction=name, strategy=strategy, alternate=False)
    turned = split(L, shares, direction=angle, strategy=strategy, alternate=False)
    assert all(a.equals(b) for a, b in zip(named, turned, strict=False))


@pytest.mark.parametrize("angle", [0, 30, 120])
def test_positions_keep_their_side_at_an_angle(angle):
    square = SHAPES["square"]
    positions = [(0, 0), (1, 0), (0, 1), (1, 1)]
    parts = split(square, [0.25] * 4, strategy="treemap", positions=positions, direction=angle)
    np.testing.assert_allclose([p.area for p in parts], 0.25, atol=1e-7)
    centers = shapely.get_coordinates(shapely.centroid(parts))
    np.testing.assert_array_equal(
        np.argmin(((centers[:, None] - np.array(positions)) ** 2).sum(axis=2), axis=1), range(4)
    )


def test_reference_layout_and_partition_take_an_angle():
    square = SHAPES["square"]
    parts = split(square, [0.4, 0.3, 0.2, 0.1], direction=45, strategy="treemap", treemap_reference=[0.25] * 4)
    np.testing.assert_allclose([p.area for p in parts], [0.4, 0.3, 0.2, 0.1], atol=1e-7)
    data = gpd.GeoDataFrame({"a": [1.0], "b": [3.0]}, geometry=[square])
    result = partition_geometries(data, ["a", "b"], method="split", direction=45, normalization="row")
    assert result["geometry_a"].iloc[0].area == pytest.approx(0.25)


@pytest.mark.parametrize("direction", ["diagonal", np.nan, True, None])
def test_direction_is_a_name_or_an_angle(direction):
    with pytest.raises(ValueError, match="direction"):
        split(L, [0.5, 0.5], direction=direction)


@pytest.mark.parametrize("strategy", ["sequential", "treemap"])
def test_a_half_turn_reverses_every_cut(strategy):
    circle = SHAPES["circle"]
    shares = [0.4, 0.3, 0.2, 0.1]
    parts = split(circle, shares, direction=30, strategy=strategy)
    turned = split(circle, shares, direction=210, strategy=strategy)
    mirrored = [affinity.scale(p, -1, -1, origin=(0, 0)) for p in parts]
    assert all(a.symmetric_difference(b).area < 1e-9 for a, b in zip(mirrored, turned, strict=False))

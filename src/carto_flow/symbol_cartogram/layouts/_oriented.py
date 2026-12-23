"""Separating-axis test for boxes on the sphere.

Every box on the sphere is north-up in the equal-area projection centered on it, so the two boxes of a pair have
different axes. The pair is compared in a flat frame: the x axis runs along the great circle from the first center to
the second, the centers are the arc apart, and each box is turned by the angle between its east direction and that
great circle. This is an approximation: the sides of a box on the sphere are not exactly straight in such a frame, and
the difference grows with the size of the boxes.

Examples
--------
>>> import numpy as np
>>> first, second = np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]])  # a quarter of the equator apart
>>> reach = np.array([[0.5, 0.2, 0.4, 0.1]])  # half-width and half-height of the first and of the second
>>> dist, touch, normal = separating_axis(first, second - first, reach, spacing=0.0, rule="axis")
>>> round(float(dist[0]), 4), round(float(touch[0]), 4)
(1.5708, 0.9)
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

_COINCIDENT = 1e-10
#: Margin of the distance beyond which a pair is not tested, for the tolerance of contacts.
_FAR = 1.1


def separating_axis(
    base: NDArray[np.floating],
    diff: NDArray[np.floating],
    reach: NDArray[np.floating],
    spacing: float,
    rule: str,
    *,
    skip_far: bool = False,
) -> tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.floating]]:
    """Distance, touching distance and direction of pairs of boxes on the unit sphere.

    Parameters
    ----------
    base : (m, 3) array
        Unit vectors of the first box of each pair.
    diff : (m, 3) array
        Chords from the first to the second box.
    reach : (m, 4) array
        Half-width and half-height of the first box, then of the second, as angles.
    spacing : float
        Minimum gap, as an angle.
    rule : {"axis", "axis_min", "line"}
        Push rule of boxes, see ``_pairs``. The axes are the four face normals of the two boxes.
    skip_far : bool
        Do not test pairs that are too far apart to overlap or touch: their distance is the arc and their touching
        distance the sum of the half-diagonals. Whether a pair overlaps is the same either way.

    Returns
    -------
    dist, touch : (m,) arrays
        The distance of the centers and the distance at which the boxes touch, both along the deciding normal (along
        the great circle for ``"line"``).
    normal : (m, 3) array
        That direction, from the first box to the second, as a unit vector tangent to the sphere between them.
    """
    length = np.linalg.norm(diff, axis=1)
    arc = 2.0 * np.arcsin(np.clip(length / 2.0, 0.0, 1.0))
    if skip_far:
        # boxes overlap, with the spacing, only if the centers are closer than this
        bound = np.hypot(reach[:, 0], reach[:, 1]) + np.hypot(reach[:, 2], reach[:, 3])
        near = arc <= _FAR * (bound + 2.0 * spacing)
        if not near.all():
            dist, touch, normal = arc.copy(), bound, diff / np.maximum(length, _COINCIDENT)[:, None]
            if near.any():
                dist[near], touch[near], normal[near] = separating_axis(
                    base[near], diff[near], reach[near], spacing, rule
                )
            return dist, touch, normal
    # coincident centers have no great circle between them: the frame of the first box stands in
    coincident = length <= _COINCIDENT
    chord = np.where(coincident[:, None], _east(base), diff) if coincident.any() else diff
    second = base + diff
    cos_i, sin_i = _tilt(base, chord)
    cos_j, sin_j = _tilt(second, chord)

    # the four face normals (x, y) in the frame of the pair, and the sum of the half-widths of the boxes along each
    x = np.stack([cos_i, -sin_i, cos_j, -sin_j], axis=1)  # (m, 4)
    y = np.stack([sin_i, cos_i, sin_j, cos_j], axis=1)
    support = np.zeros_like(x)
    for cos, sin, k in ((cos_i, sin_i, 0), (cos_j, sin_j, 2)):
        support += reach[:, k, None] * np.abs(x * cos[:, None] + y * sin[:, None])
        support += reach[:, k + 1, None] * np.abs(y * cos[:, None] - x * sin[:, None])

    along = _unit(chord)
    if rule == "line":
        with np.errstate(divide="ignore", invalid="ignore"):  # a normal across the line never separates along it
            touching = np.where(np.abs(x) > 1e-12, (support + spacing) / np.abs(x), np.inf)
        touch = np.where(coincident, support.min(axis=1), touching.min(axis=1) - spacing)
        return arc, touch, along

    offset = arc[:, None] * np.abs(x)
    if rule == "axis_min":
        k = (offset - support).argmax(axis=1)
    else:
        k = (offset / np.maximum(support + spacing, 1e-300)).argmax(axis=1)
    rows = np.arange(len(diff))
    side = _cross(_unit(base + 0.5 * diff), along)
    normal = x[rows, k][:, None] * along + y[rows, k][:, None] * side
    normal[x[rows, k] < 0] *= -1.0
    return offset[rows, k], support[rows, k], normal


def _unit(vectors: NDArray[np.floating]) -> NDArray[np.floating]:
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-300)


def _cross(a: NDArray[np.floating], b: NDArray[np.floating]) -> NDArray[np.floating]:
    """``np.cross`` of rows of 3-vectors, without its overhead for the single pairs of a sequential pass."""
    return a[:, [1, 2, 0]] * b[:, [2, 0, 1]] - a[:, [2, 0, 1]] * b[:, [1, 2, 0]]


def _east(points: NDArray[np.floating]) -> NDArray[np.floating]:
    """East at unit vectors, as the x axis of the projection centered on each: at a pole, that of longitude 0."""
    longitude = np.arctan2(points[:, 1], points[:, 0])
    return np.column_stack([-np.sin(longitude), np.cos(longitude), np.zeros(len(points))])


def _tilt(points: NDArray[np.floating], chord: NDArray[np.floating]) -> tuple[NDArray, NDArray]:
    """Cosine and sine of the angle of east at *points* against the great circle that leaves them along *chord*."""
    along = _unit(chord - np.sum(chord * points, axis=1)[:, None] * points)
    east = _east(points)
    return np.sum(east * along, axis=1), np.sum(east * _cross(points, along), axis=1)

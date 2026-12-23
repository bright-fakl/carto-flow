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
from numba import njit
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
    return _kernel(
        np.ascontiguousarray(base, dtype=float),
        np.ascontiguousarray(diff, dtype=float),
        np.ascontiguousarray(reach, dtype=float),
        float(spacing),
        _RULES[rule],
        skip_far,
    )


_RULES = {"axis": 0, "axis_min": 1, "line": 2}


@njit(cache=True)
def _tilt(px, py, pz, cx, cy, cz):
    """Cosine and sine of the angle of east at p against the great circle that leaves it along the chord c.

    East is the x axis of the projection centered on p, at a pole that of longitude 0.
    """
    d = cx * px + cy * py + cz * pz
    ax, ay, az = cx - d * px, cy - d * py, cz - d * pz
    length = max(np.sqrt(ax * ax + ay * ay + az * az), 1e-300)
    ax, ay, az = ax / length, ay / length, az / length
    lon = np.arctan2(py, px)
    ex, ey = -np.sin(lon), np.cos(lon)
    return ex * ax + ey * ay, ex * (py * az - pz * ay) + ey * (pz * ax - px * az)


@njit(cache=True)
def _kernel(base, diff, reach, spacing, rule, skip_far):
    """`separating_axis` pair by pair, with the rule as its number in ``_RULES``. Serial, so that runs are identical."""
    n = len(diff)
    dist, touch, normal = np.empty(n), np.empty(n), np.empty((n, 3))
    x, y = np.empty(4), np.empty(4)
    for m in range(n):
        dx, dy, dz = diff[m, 0], diff[m, 1], diff[m, 2]
        length = np.sqrt(dx * dx + dy * dy + dz * dz)
        arc = 2.0 * np.arcsin(min(length / 2.0, 1.0))
        wi, hi, wj, hj = reach[m, 0], reach[m, 1], reach[m, 2], reach[m, 3]
        if skip_far:
            bound = np.sqrt(wi * wi + hi * hi) + np.sqrt(wj * wj + hj * hj)
            if arc > _FAR * (bound + 2.0 * spacing):
                scale = max(length, _COINCIDENT)
                dist[m], touch[m] = arc, bound
                normal[m, 0], normal[m, 1], normal[m, 2] = dx / scale, dy / scale, dz / scale
                continue
        px, py, pz = base[m, 0], base[m, 1], base[m, 2]
        coincident = length <= _COINCIDENT
        cx, cy, cz = dx, dy, dz
        if coincident:
            lon = np.arctan2(py, px)
            cx, cy, cz = -np.sin(lon), np.cos(lon), 0.0
        cos_i, sin_i = _tilt(px, py, pz, cx, cy, cz)
        cos_j, sin_j = _tilt(px + dx, py + dy, pz + dz, cx, cy, cz)
        x[0], x[1], x[2], x[3] = cos_i, -sin_i, cos_j, -sin_j
        y[0], y[1], y[2], y[3] = sin_i, cos_i, sin_j, cos_j
        best, k, k_support, lowest, smallest = -np.inf, 0, 0.0, np.inf, np.inf
        for a in range(4):
            support = (
                wi * abs(x[a] * cos_i + y[a] * sin_i)
                + hi * abs(y[a] * cos_i - x[a] * sin_i)
                + wj * abs(x[a] * cos_j + y[a] * sin_j)
                + hj * abs(y[a] * cos_j - x[a] * sin_j)
            )
            smallest = min(smallest, support)
            if rule == 2:
                if abs(x[a]) > 1e-12:
                    lowest = min(lowest, (support + spacing) / abs(x[a]))
                continue
            offset = arc * abs(x[a])
            score = offset - support if rule == 1 else offset / max(support + spacing, 1e-300)
            if score > best:
                best, k, k_support = score, a, support
        scale = max(np.sqrt(cx * cx + cy * cy + cz * cz), 1e-300)
        ax, ay, az = cx / scale, cy / scale, cz / scale
        if rule == 2:
            dist[m] = arc
            touch[m] = smallest if coincident else lowest - spacing
            normal[m, 0], normal[m, 1], normal[m, 2] = ax, ay, az
            continue
        mx, my, mz = px + 0.5 * dx, py + 0.5 * dy, pz + 0.5 * dz
        scale = max(np.sqrt(mx * mx + my * my + mz * mz), 1e-300)
        mx, my, mz = mx / scale, my / scale, mz / scale
        sx, sy, sz = my * az - mz * ay, mz * ax - mx * az, mx * ay - my * ax
        sign = -1.0 if x[k] < 0 else 1.0
        dist[m], touch[m] = arc * abs(x[k]), k_support
        normal[m, 0] = sign * (x[k] * ax + y[k] * sx)
        normal[m, 1] = sign * (x[k] * ay + y[k] * sy)
        normal[m, 2] = sign * (x[k] * az + y[k] * sz)
    return dist, touch, normal

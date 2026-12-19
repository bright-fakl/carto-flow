"""Where a straight line in a given direction leaves a given area on one side."""

from __future__ import annotations

import numpy as np
from shapely.geometry.base import BaseGeometry

from ._wedge import _edges


def _axes(angle: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Internal: The unit vectors along *angle*, in degrees counterclockwise from the x axis, and across it.

    Exact at multiples of 90 degrees.
    """
    quarter, rest = divmod(angle % 360, 90)
    cos, sin = (1.0, 0.0) if rest == 0 else (np.cos(np.radians(rest)), np.sin(np.radians(rest)))
    for _ in range(int(quarter)):
        cos, sin = -sin, cos
    return np.array([cos, sin]), np.array([-sin, cos])


def _cut_position(geom: BaseGeometry, fraction: float, angle: float) -> float:
    """
    Internal: The position along *angle* before which *geom* has the share *fraction* of its area.

    The position of a point is its coordinate along the direction *angle*, so the cut is the line across that
    direction. The area before a position is a sum over the sides of the outline, and between two neighboring
    vertices it is a quadratic in the position. The position follows without a search on any polygonal geometry.
    """
    start, stop = _edges(geom)
    # coordinates along and across the direction; a rotation keeps the sense in which the sides run
    frame = np.column_stack(_axes(angle))
    start, stop = start @ frame, stop @ frame
    origin = start[:, 0].min()
    x0, x1 = start[:, 0] - origin, stop[:, 0] - origin
    dy = stop[:, 1] - start[:, 1]
    low, high = np.minimum(x0, x1), np.maximum(x0, x1)
    width = np.where(high > low, high - low, 1.0)

    def area_below(c: float) -> float:
        """The sum over the sides of the integral of ``min(x, c) dy``."""
        k = np.clip(c, low, high)
        mean = np.where(high > low, ((k * k - low * low) / 2 + c * (high - k)) / width, np.minimum(x0, c))
        return float(np.sum(mean * dy))

    # The two neighboring vertex coordinates around the position
    x = np.unique(x0)
    i, j = 0, len(x) - 1
    target = fraction * area_below(x[j])
    while j - i > 1:
        middle = (i + j) // 2
        if area_below(x[middle]) < target:
            i = middle
        else:
            j = middle
    # The quadratic a + slope * u + curve * u**2 between them, for u from 0 to 1
    a, m, b = (area_below(v) for v in (x[i], (x[i] + x[j]) / 2, x[j]))
    slope, curve = 4 * m - b - 3 * a, 2 * (b - 2 * m + a)
    denominator = slope + np.sqrt(max(slope * slope + 4 * curve * (target - a), 0.0))
    u = np.clip(2 * (target - a) / denominator, 0.0, 1.0) if denominator > 0 else 0.0
    return float(origin + x[i] + u * (x[j] - x[i]))

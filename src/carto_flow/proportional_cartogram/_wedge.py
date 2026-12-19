"""The area of a geometry inside a wedge around a point."""

from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry.base import BaseGeometry
from shapely.geometry.polygon import orient

_TURN = 2 * np.pi


class _Wedge:
    """
    Internal: The area of a polygonal geometry between two angles around a point.

    Every edge of the outline spans a signed triangle with the point, and a ray from the point cuts off the same
    share of that triangle as of the edge. The area inside a wedge is therefore a sum over the edges, which is much
    faster than intersecting the geometry with the wedge.
    """

    def __init__(self, geom: BaseGeometry, center: np.ndarray) -> None:
        # Counterclockwise shells and clockwise holes, so that the triangles add up to the area
        polygons = [orient(part, 1.0) for part in shapely.get_parts(geom) if part.geom_type == "Polygon"]
        rings = [ring for polygon in polygons for ring in (polygon.exterior, *polygon.interiors)]
        points = [np.asarray(ring.coords)[:, :2] - center for ring in rings]
        self.start = np.concatenate([p[:-1] for p in points] or [np.empty((0, 2))])
        self.stop = np.concatenate([p[1:] for p in points] or [np.empty((0, 2))])
        first = np.arctan2(self.start[:, 1], self.start[:, 0])
        turn = np.mod(np.arctan2(self.stop[:, 1], self.stop[:, 0]) - first + np.pi, _TURN) - np.pi
        self.low = first + np.minimum(turn, 0.0)  # the edge covers the angles from low to low + width
        self.width = np.abs(turn)
        self.triangles = (self.start[:, 0] * self.stop[:, 1] - self.start[:, 1] * self.stop[:, 0]) / 2

    def _share(self, edges: np.ndarray, angles: np.ndarray) -> np.ndarray:
        """The share of each of the *edges* that lies before the ray at its angle."""
        x, y = np.cos(angles), np.sin(angles)
        before = x * self.start[edges, 1] - y * self.start[edges, 0]
        after = x * self.stop[edges, 1] - y * self.stop[edges, 0]
        return np.clip(before / np.where(before == after, 1.0, before - after), 0.0, 1.0)

    def area(self, start: float, stop: float) -> float:
        """The area between the angles *start* and *stop*, counterclockwise, at most a full turn apart."""
        span = stop - start
        ahead = np.mod(self.low - start, _TURN)
        total = 0.0
        # An edge that starts before the end of a turn can reach into the next one
        for offset in (ahead, ahead - _TURN):
            low, high = np.maximum(offset, 0.0), np.minimum(offset + self.width, span)
            edges = np.flatnonzero(high > low)
            covered = self._share(edges, start + high[edges]) - self._share(edges, start + low[edges])
            total += float(np.sum(self.triangles[edges] * np.abs(covered)))
        return total

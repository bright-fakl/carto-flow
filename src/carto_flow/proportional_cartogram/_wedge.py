"""The area of a geometry inside a wedge around a point, and slices of shapes that face their center."""

from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry
from shapely.geometry.polygon import orient

_TURN = 2 * np.pi


def _edges(geom: BaseGeometry) -> tuple[np.ndarray, np.ndarray]:
    """
    Internal: Both ends of every side of the polygons of *geom*.

    Shells run counterclockwise and holes clockwise, so that sums over the sides count holes as negative.
    """
    polygons = [orient(part, 1.0) for part in shapely.get_parts(geom) if part.geom_type == "Polygon"]
    rings = [ring for polygon in polygons for ring in (polygon.exterior, *polygon.interiors)]
    points = [np.asarray(ring.coords)[:, :2] for ring in rings]
    start = np.concatenate([p[:-1] for p in points] or [np.empty((0, 2))])
    stop = np.concatenate([p[1:] for p in points] or [np.empty((0, 2))])
    return start, stop


class _Wedge:
    """
    Internal: The area of a polygonal geometry between two angles around a point.

    Every edge of the outline spans a signed triangle with the point, and a ray from the point cuts off the same
    share of that triangle as of the edge. The area inside a wedge is therefore a sum over the edges, which is much
    faster than intersecting the geometry with the wedge.
    """

    def __init__(self, geom: BaseGeometry, center: np.ndarray) -> None:
        self.start, self.stop = (ends - center for ends in _edges(geom))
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


class _Star:
    """
    Internal: Slices of a polygon of one ring whose outline nowhere faces away from a point.

    A ray from the point then crosses the outline once, and the area from a ray grows edge by edge, linearly along
    each edge. The angle that gives a slice its area follows without a search, and the slice is the point with a
    stretch of the outline, without an intersection. Make with :meth:`of`, which tests the geometry.
    """

    def __init__(self, center: np.ndarray, vertices: np.ndarray, triangles: np.ndarray) -> None:
        self.center = center
        self.vertices = vertices  # around the center, counterclockwise, the first not repeated
        self.ends = np.roll(vertices, -1, axis=0)
        self.triangles = triangles
        self.cumulated = np.concatenate([[0.0], np.cumsum(triangles)])
        angles = np.arctan2(vertices[:, 1], vertices[:, 0])
        self.angles = angles
        turns = np.maximum(np.mod(np.diff(angles) + np.pi, _TURN) - np.pi, 0.0)
        self.unwrapped = angles[0] + np.concatenate([[0.0], np.cumsum(turns)])

    @classmethod
    def of(cls, geom: BaseGeometry, center: np.ndarray) -> _Star | None:
        """The slices of *geom* around *center*, or None where the outline does not allow them."""
        if geom.geom_type != "Polygon" or geom.interiors or geom.has_z:
            return None
        points = np.asarray(orient(geom, 1.0).exterior.coords) - center
        vertices = points[:-1][np.any(np.diff(points, axis=0) != 0, axis=1)]
        ends = np.roll(vertices, -1, axis=0)
        triangles = (vertices[:, 0] * ends[:, 1] - vertices[:, 1] * ends[:, 0]) / 2
        if np.any(triangles < -1e-12 * geom.area):
            return None
        return cls(center, vertices, np.maximum(triangles, 0.0))

    def _crossing(self, angle: float) -> tuple[int, float]:
        """The edge that the ray at *angle* crosses, and how far along it."""
        turned = self.unwrapped[0] + np.mod(angle - self.unwrapped[0], _TURN)
        edge = int(np.searchsorted(self.unwrapped, turned, side="right")) - 1
        x, y = np.cos(angle), np.sin(angle)
        before = x * self.vertices[edge, 1] - y * self.vertices[edge, 0]
        after = x * self.ends[edge, 1] - y * self.ends[edge, 0]
        share = before / (before - after) if before != after else 0.0
        return edge, float(np.clip(share, 0.0, 1.0))

    def _point(self, edge: int, share: float) -> np.ndarray:
        return self.vertices[edge] + share * (self.ends[edge] - self.vertices[edge])

    def angle_for_area(self, start: float, target: float) -> float:
        """The angle up to which, counterclockwise from *start*, the area is *target*."""
        edge, share = self._crossing(start)
        total = self.cumulated[-1]
        area = np.mod(self.cumulated[edge] + share * self.triangles[edge] + target, total)
        edge = min(int(np.searchsorted(self.cumulated, area, side="right")) - 1, len(self.triangles) - 1)
        along = (area - self.cumulated[edge]) / self.triangles[edge] if self.triangles[edge] > 0 else 0.0
        x, y = self._point(edge, along)
        turn = float(np.mod(np.arctan2(y, x) - start, _TURN))
        # rounding can put a very small slice just short of a full turn
        return start if turn > _TURN - 1e-9 and target < total / 2 else start + turn

    def slice(self, start: float, stop: float) -> Polygon:
        """The part of the polygon from the angle *start* counterclockwise to *stop*, less than a full turn."""
        first, last = self._crossing(start), self._crossing(stop)
        ahead = np.mod(self.angles - start, _TURN)
        inside = np.flatnonzero((ahead > 0) & (ahead < stop - start))
        # vertices on the same ray keep the order of the outline
        inside = inside[np.lexsort((np.mod(inside - first[0] - 1, len(ahead)), ahead[inside]))]
        outline = [self._point(*first), *self.vertices[inside], self._point(*last)]
        return Polygon(np.array([(0.0, 0.0), *outline]) + self.center)

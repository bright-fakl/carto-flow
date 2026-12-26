"""The map: points, rings of point indices with the region on their left, and what follows from them."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import ModuleType

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from . import plane
from .layout import Layout

__all__ = ["Map"]

_SPHERE = 4.0 * np.pi
# An area below this share of the terms that add up to it is rounding.
_NO_AREA = 1e-9


@dataclass(frozen=True, eq=False)
class Map:
    """Regions on a plane or a sphere as shared points and rings.

    A *state* is an array of positions of the points; the rest is the same for all states. Methods that take *points*
    use :attr:`points` without it.

    Attributes
    ----------
    surface : module
        :mod:`~carto_flow._map.plane` or :mod:`~carto_flow._map.sphere`.
    points : numpy.ndarray
        Positions, ``(n, 2)`` in the plane and unit vectors ``(n, 3)`` on the sphere.
    ring_vertices, ring_offsets : numpy.ndarray
        Ring ``r`` runs through the points ``ring_vertices[ring_offsets[r]:ring_offsets[r + 1]]`` and back to the
        first, with its region on its left. A region collapsed to a point has a ring of one point.
    ring_polygon : numpy.ndarray
        Polygon of every ring.
    polygon_region : numpy.ndarray
        Region of every polygon.
    n_regions : int
    added_from, added_to, added_at : numpy.ndarray
        For every point that was added on an edge of the input, the two points of that edge and the fraction of the
        edge at which it lies; -1, -1 and 0 for the points of the input.
    everywhere : numpy.ndarray
        Regions that cover the whole sphere and have no border.
    layout : Layout or None
        The order of the vertices of the input, for a map read from polygons in the plane.
    tangled : numpy.ndarray
        Regions with two edges that cross in the map although they do not meet as given (see
        :func:`~carto_flow._map.read.read`).
    overlapping : numpy.ndarray
        Regions with an edge that crosses an edge of another region in the same way.
    """

    surface: ModuleType
    points: NDArray[np.float64]
    ring_vertices: NDArray[np.int64]
    ring_offsets: NDArray[np.int64]
    ring_polygon: NDArray[np.int64]
    polygon_region: NDArray[np.int64]
    n_regions: int
    added_from: NDArray[np.int64]
    added_to: NDArray[np.int64]
    added_at: NDArray[np.float64]
    everywhere: NDArray[np.bool_]
    layout: Layout | None = None
    tangled: NDArray[np.int64] = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    overlapping: NDArray[np.int64] = field(default_factory=lambda: np.zeros(0, dtype=np.int64))

    @property
    def added(self) -> NDArray[np.bool_]:
        """Which points were added on an edge of the input."""
        return self.added_from >= 0

    @property
    def ring_region(self) -> NDArray[np.int64]:
        """Region of every ring."""
        return self.polygon_region[self.ring_polygon]

    def edges(self) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
        """The edges of the rings: start point, end point and ring. The region of the ring is on their left."""
        count = np.diff(self.ring_offsets)
        ring = np.repeat(np.arange(len(count)), count)
        a = self.ring_vertices
        b = a[plane.following(self.ring_offsets)]
        keep = a != b
        return a[keep], b[keep], ring[keep]

    def borders(self) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
        """Every edge once, as ``(first, second, left, right)`` with ``first < second``, sorted.

        *left* and *right* are the regions on the two sides, seen from the first point to the second; -1 where there is
        none. Where regions overlap, one of them is given.
        """
        a, b, ring = self.edges()
        region = self.ring_region[ring]
        ends = np.column_stack([np.minimum(a, b), np.maximum(a, b)])
        unique, edge = np.unique(ends, axis=0, return_inverse=True)
        edge = edge.ravel()
        left, right = np.full(len(unique), -1), np.full(len(unique), -1)
        left[edge[a < b]] = region[a < b]
        right[edge[a > b]] = region[a > b]
        return unique[:, 0], unique[:, 1], left, right

    def coast(self) -> NDArray[np.bool_]:
        """Which of the :meth:`borders` have a region on one side only."""
        _, _, left, right = self.borders()
        return (left < 0) | (right < 0)

    def areas(self, points: NDArray | None = None, previous: NDArray | None = None) -> NDArray[np.float64]:
        """Area of every region, in square units of the plane or in steradians.

        On the sphere, the points fix an area up to whole spheres. Without *previous* it is the area between none and
        one sphere; with *previous*, the areas of an earlier state nearby, it is the value closest to them.
        """
        points = self.points if points is None else points
        ring_area, ring_terms = self.surface.ring_areas(points, self.ring_vertices, self.ring_offsets)
        area = np.asarray(np.bincount(self.ring_region, ring_area, self.n_regions), dtype=np.float64)
        if self.surface is plane:
            return area
        if previous is not None:
            out = area + _SPHERE * np.round((previous - area) / _SPHERE)
        else:
            terms = np.bincount(self.ring_region, ring_terms, self.n_regions)
            out = np.where(np.abs(area) <= _NO_AREA * terms, 0.0, np.mod(area, _SPHERE))
        out[self.everywhere] = _SPHERE
        return out

    def landmasses(self) -> NDArray[np.int64]:
        """Landmass of every polygon: polygons that share an edge are one landmass, whichever their regions."""
        n = len(self.polygon_region)
        a, b, ring = self.edges()
        polygon = self.ring_polygon[ring]
        _, edge = np.unique(np.column_stack([np.minimum(a, b), np.maximum(a, b)]), axis=0, return_inverse=True)
        order = np.argsort(edge.ravel(), kind="stable")
        same = np.diff(edge.ravel()[order]) == 0
        i, j = polygon[order][:-1][same], polygon[order][1:][same]
        graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
        return np.asarray(connected_components(graph, directed=False)[1], dtype=np.int64)

    def crossings(self, points: NDArray | None = None) -> NDArray[np.int64]:
        """Pairs of :meth:`borders` that cross each other, as indices ``(k, 2)``."""
        first, second, _, _ = self.borders()
        return self.surface.crossing_edges(self.points if points is None else points, first, second)

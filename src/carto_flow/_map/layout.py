"""The arrangement of the vertices of a set of polygons, as the input gives it, in the points of a map.

A map lists every point once and its rings have the region on their left. The layout keeps what that does not say: the
order of the vertices of every ring, with repeated and closing vertices, and which regions are a single polygon. The
polygons of any state of the map therefore have the vertices of the input, one for one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely
from numpy.typing import NDArray

__all__ = ["Layout"]


@dataclass(frozen=True, eq=False)
class Layout:
    """Rings of closed vertex sequences, grouped into polygons and regions.

    Attributes
    ----------
    vertex : numpy.ndarray
        Point of every vertex, ring after ring, with the closing vertex of every ring.
    ring_offsets : numpy.ndarray
        Ring ``r`` is ``vertex[ring_offsets[r]:ring_offsets[r + 1]]``.
    polygon_offsets : numpy.ndarray
        Polygon ``p`` has the rings ``polygon_offsets[p]:polygon_offsets[p + 1]``, the outline first.
    region_offsets : numpy.ndarray
        Region ``g`` has the polygons ``region_offsets[g]:region_offsets[g + 1]``.
    single : numpy.ndarray
        Which regions are a Polygon rather than a MultiPolygon.
    reversed_rings : numpy.ndarray
        Which rings run with the region on their right.
    """

    vertex: NDArray[np.int64]
    ring_offsets: NDArray[np.int64]
    polygon_offsets: NDArray[np.int64]
    region_offsets: NDArray[np.int64]
    single: NDArray[np.bool_]
    reversed_rings: NDArray[np.bool_]

    def polygons(self, xy: NDArray) -> NDArray[np.object_]:
        """The regions with the vertex coordinates *xy*, one per vertex of the layout."""
        offsets = (self.ring_offsets, self.polygon_offsets, self.region_offsets)
        out = np.asarray(shapely.from_ragged_array(shapely.GeometryType.MULTIPOLYGON, xy, offsets), dtype=object)
        out[self.single] = shapely.get_geometry(out[self.single], 0)
        return out

    def rings(self) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """``(ring_vertices, ring_offsets)`` of the map: the rings without closing and repeated vertices, each with its
        region on the left. A ring keeps at least one point.
        """
        offsets = self.ring_offsets
        count = np.diff(offsets)
        closing = np.zeros(len(self.vertex), dtype=bool)
        closing[offsets[1:][count > 0] - 1] = True
        ring = np.repeat(np.arange(len(count)), count)[~closing]
        vertex = self.vertex[~closing]
        size = np.bincount(ring, minlength=len(count))
        start = np.concatenate([[0], np.cumsum(size)]).astype(np.int64)
        # reverse the rings that have their region on the right, keeping their first vertex
        position = np.arange(len(vertex)) - start[ring]
        back = self.reversed_rings[ring]
        vertex = vertex[start[ring] + np.where(back, (size[ring] - position) % size[ring], position)]
        following = np.arange(1, len(vertex) + 1)
        following[start[1:][size > 0] - 1] = start[:-1][size > 0]
        keep = vertex[following] != vertex
        keep[start[:-1][(size > 0) & (np.bincount(ring[keep], minlength=len(count)) == 0)]] = True
        kept = np.bincount(ring[keep], minlength=len(count))
        return vertex[keep], np.concatenate([[0], np.cumsum(kept)]).astype(np.int64)

    @property
    def ring_polygon(self) -> NDArray[np.int64]:
        """Polygon of every ring."""
        return np.repeat(np.arange(len(self.polygon_offsets) - 1), np.diff(self.polygon_offsets))

    @property
    def polygon_region(self) -> NDArray[np.int64]:
        """Region of every polygon."""
        return np.repeat(np.arange(len(self.region_offsets) - 1), np.diff(self.region_offsets))

"""Clip cells to a boundary as one coverage: neighbors share the points of their borders."""

from __future__ import annotations

from typing import Any

import numpy as np
import shapely
from numpy.typing import NDArray


def clip_together(pieces: NDArray, owner: NDArray, n: int, boundary: Any) -> NDArray:
    """The parts of *n* cells inside *boundary*.

    Cell ``k`` is the union of the polygons of *pieces* whose *owner* is ``k``; the pieces do not overlap. The edges of
    the pieces and of the boundary are cut into faces in one operation, so a point where a border between two cells
    meets the boundary is computed once. Clipping the cells one by one gives each neighbor its own rounding of it.

    Returns one geometry per cell, empty for a cell without land.
    """
    out = np.full(n, shapely.Polygon(), dtype=object)
    if not len(pieces):
        return out
    pieces = np.asarray(pieces, dtype=object)
    shapely.prepare(boundary)
    near = shapely.intersects(boundary, pieces)
    pieces, owner = pieces[near], np.asarray(owner)[near]
    if not len(pieces):
        return out
    edges = shapely.get_parts(shapely.boundary(boundary))
    lines = np.concatenate([shapely.get_parts(shapely.boundary(pieces)), edges])
    noded = shapely.get_parts(shapely.union_all(lines))
    faces = shapely.get_parts(shapely.polygonize(noded))
    points = shapely.point_on_surface(faces)
    inside = shapely.contains(boundary, points)
    faces, points = faces[inside], points[inside]
    face, piece = shapely.STRtree(pieces).query(points, predicate="intersects")
    face, first = np.unique(face, return_index=True)
    cell = owner[piece[first]]
    for k in np.unique(cell):
        out[k] = shapely.coverage_union_all(faces[face[cell == k]])
    return out

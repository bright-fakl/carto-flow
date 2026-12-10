"""Positions that are not part of the mesh follow its deformation: regions collapsed to a point."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import shapely


def _mean_value_weights(point: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """Weights of the ring vertices whose weighted sum is ``point`` (mean value coordinates, Floater 2003).

    They vary smoothly inside the ring, also if it is not convex. A point on a vertex or an edge takes its weights
    from that vertex or the two ends of the edge.
    """
    d = ring - point
    r = np.linalg.norm(d, axis=1)
    weights = np.zeros(len(ring))
    nearest = int(r.argmin())
    if r[nearest] <= 1e-9 * r.max():
        weights[nearest] = 1.0
        return weights
    e, s = np.roll(d, -1, axis=0), np.roll(r, -1)
    cross = d[:, 0] * e[:, 1] - d[:, 1] * e[:, 0]
    dot = np.sum(d * e, axis=1)
    on_edge = np.flatnonzero((np.abs(cross) <= 1e-9 * r * s) & (dot < 0))
    if len(on_edge):
        i = int(on_edge[0])
        j = (i + 1) % len(ring)
        weights[i], weights[j] = r[j], r[i]
    else:
        half = cross / (r * s + dot)  # tangent of half the angle at the point, per edge
        weights = (np.roll(half, 1) + half) / r
    return weights / weights.sum()


def follow(
    points: Sequence[Any], geometries: Sequence[Any], anchor: np.ndarray, vertices: np.ndarray, spacing: float
) -> np.ndarray:
    """New positions of ``points`` after the mesh vertices moved from ``anchor`` to ``vertices``.

    A point inside a region of ``geometries`` (or on its boundary) moves by the mean of the movement of that region's
    outline, weighted by its mean value coordinates; the outline is sampled every ``spacing`` and every sample moves
    like the mesh vertex nearest to it. A point outside all regions moves like the mesh vertex nearest to it.
    """
    xy = np.array([p.coords[0] for p in points], dtype=float)
    shift = vertices - anchor
    tree = shapely.STRtree(shapely.points(anchor))
    polygons = shapely.get_parts(np.asarray(list(geometries), dtype=object))
    containing = shapely.STRtree(polygons)
    out = xy.copy()
    for k, p in enumerate(xy):
        hits = containing.query(shapely.Point(p), predicate="intersects")
        if not len(hits):
            out[k] += shift[tree.nearest(shapely.Point(p))]
            continue
        outline = shapely.segmentize(polygons[hits.min()].exterior, spacing)
        ring = shapely.get_coordinates(outline)[:-1]
        moves = shift[tree.nearest(shapely.points(ring))]
        out[k] += _mean_value_weights(p, ring) @ moves
    return out

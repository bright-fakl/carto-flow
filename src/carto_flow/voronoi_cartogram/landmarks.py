"""Positions of landmarks in Voronoi cells.

A cell has no vertex that corresponds to a place on the outline of its region, so the correspondence of the two outlines
is chosen here: both are walked counterclockwise at the same share of their length, starting where the outlines, centered
and scaled to the same area, lie closest to each other. Starts that turn the outline by more than ``MAX_TURN`` are left
out, so that the orientation of the region is kept. The points then go through disk maps of the two outlines
(:mod:`carto_flow.geo_utils.disk_map`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import shapely

from ..geo_utils.disk_map import inside_region, through_disk

MAX_TURN = np.radians(10)  # largest rotation of the outline that a match may imply
_STARTS = 360


def _main_outline(geometry: Any) -> Any:
    """The outline of the largest part, counterclockwise, as a polygon without holes."""
    ring = max(shapely.get_parts(geometry), key=shapely.area).exterior
    return shapely.Polygon(ring if ring.is_ccw else ring.reverse())


def _match(region: Any, cell: np.ndarray, center: np.ndarray, scale: float) -> np.ndarray:
    """For every vertex of the cell outline ``cell``, the place on the outline of ``region`` that corresponds to it.

    ``center`` and ``scale`` are the centroid and the square root of the area of the cell.
    """
    ring = region.exterior
    middle = np.array(region.centroid.coords[0])
    # points evenly spaced along the region outline, and their shares of the length
    share = np.arange(_STARTS) / _STARTS
    on_region = shapely.get_coordinates(shapely.line_interpolate_point(ring, share, normalized=True)) - middle
    step = np.linalg.norm(np.roll(cell, -1, axis=0) - cell, axis=1)
    along = np.concatenate([[0], np.cumsum(step)]) / step.sum()
    closed = np.concatenate([cell, cell[:1]])
    dense = np.column_stack([np.interp(share, along, closed[:, i]) for i in (0, 1)]) - center
    a = (on_region[:, 0] + 1j * on_region[:, 1]) / np.sqrt(region.area)
    b = (dense[:, 0] + 1j * dense[:, 1]) / scale
    # row k: the cell walked from its k-th sample on, so that it matches the region outline from its start
    shifted = b[(np.arange(_STARTS)[:, None] + np.arange(_STARTS)) % _STARTS]
    cost = np.sum(np.abs(shifted - a) ** 2, axis=1)
    turn = np.abs(np.angle(shifted @ np.conj(a)))  # least-squares rotation from the region to the cell
    allowed = turn <= MAX_TURN
    k = int(np.where(allowed, cost, np.inf).argmin()) if allowed.any() else int(turn.argmin())
    places = np.mod(along[:-1] - share[k], 1.0)
    return shapely.get_coordinates(shapely.line_interpolate_point(ring, places, normalized=True))


def place_landmarks(points: np.ndarray, regions: Sequence[Any], cells: Sequence[Any]) -> np.ndarray:
    """New positions of ``points`` (n x 2): a point of region ``i`` ends in ``cells[i]``.

    A point outside all regions stays where it is. A point on a part other than the largest one of its region is placed
    like the nearest point of the largest part. A point of a region whose cell is a point goes to that point.
    """
    out = np.array(points, dtype=float)
    tree = shapely.STRtree(np.asarray(list(regions), dtype=object))
    members: dict = {}
    for n, p in enumerate(points):
        hits = tree.query(shapely.Point(p), predicate="intersects")
        if len(hits):
            members.setdefault(int(hits.min()), []).append(n)
    for k, index in members.items():
        cell = cells[k]
        if not cell.area > 0:
            out[index] = shapely.get_coordinates(cell)[0]
            continue
        region = _main_outline(regions[k])
        target = _main_outline(cell)
        inside = np.array([inside_region(p, region) for p in out[index]])
        scale = float(np.sqrt(target.area))
        ring = shapely.segmentize(target.exterior, scale / 30)
        vertices = shapely.get_coordinates(ring)[:-1]
        anchor = _match(region, vertices, np.array(target.centroid.coords[0]), scale)
        moved = through_disk(inside, region, [(vertices, anchor)], 0.03 * np.sqrt(region.area))
        if moved is None:  # no maps: keep the position relative to the bounding box
            x0, y0, x1, y1 = region.bounds
            u0, v0, u1, v1 = target.bounds
            moved = (inside - (x0, y0)) / (x1 - x0, y1 - y0) * (u1 - u0, v1 - v0) + (u0, v0)
        out[index] = [inside_region(p, cell) for p in moved]
    return out

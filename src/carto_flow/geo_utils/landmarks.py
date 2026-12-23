"""Positions of landmarks in the shapes that represent regions, such as Voronoi cells or symbols.

A cell or symbol has no vertex that corresponds to a place on the outline of its region, so the correspondence of the
two outlines is chosen here: both are walked counterclockwise at the same share of their length, starting where the outlines, centered
and scaled to the same area, lie closest to each other. Starts that turn the outline by more than ``MAX_TURN`` are left
out, so that the orientation of the region is kept. The points then go through disk maps of the two outlines
(:mod:`carto_flow.geo_utils.disk_map`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import shapely

from .disk_map import inside_region, through_disk

MAX_TURN = np.radians(10)  # largest rotation of the outline that a match may imply
_STARTS = 360
_MAIN_SHARE = 0.02  # smallest share of the area that makes a part of a region, or of a cell, a main part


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


def _move(points: np.ndarray, owners: np.ndarray, regions: Sequence[Any], cells: Sequence[Any]) -> np.ndarray:
    """New positions of ``points`` (n x 2), where ``owners[j]`` is the region of point ``j``, or -1 for none."""
    out = np.array(points, dtype=float)
    for k in np.unique(owners[owners >= 0]):
        index = np.flatnonzero(owners == k)
        cell = cells[k]
        if not cell.area > 0:
            out[index] = shapely.get_coordinates(cell)[0]
            continue
        if not regions[k].area > 0:  # a region collapsed to a point has no outline to follow
            out[index] = shapely.get_coordinates(cell.representative_point())[0]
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


def _paired_parts(regions: Sequence[Any], cells: Sequence[Any]) -> tuple[list[Any], list[Any]]:
    """``regions`` and ``cells`` with the main parts of a region matched to the main parts of its cell.

    A region of several main parts, such as a mainland and a large island, that has a cell of at least as many main
    parts is replaced by one region per main part, each with the cell part of the same rank by area. The first one also
    holds the small parts. Any other region keeps its cell, and then all of it is mapped to the main part of the cell.
    """
    out_regions: list[Any] = []
    out_cells: list[Any] = []
    for region, cell in zip(regions, cells, strict=True):
        parts = sorted(shapely.get_parts(region), key=shapely.area, reverse=True)
        cell_parts = sorted(shapely.get_parts(cell), key=shapely.area, reverse=True)
        n = 0
        if cell.area > 0 and region.area > 0:
            while (
                n < min(len(parts), len(cell_parts))
                and parts[n].area >= _MAIN_SHARE * region.area
                and cell_parts[n].area >= _MAIN_SHARE * cell.area
            ):
                n += 1
        if n < 2:
            out_regions.append(region)
            out_cells.append(cell)
            continue
        out_regions.append(shapely.union_all([parts[0], *parts[n:]]))
        out_cells.append(shapely.union_all([cell_parts[0], *cell_parts[n:]]))
        out_regions.extend(parts[1:n])
        out_cells.extend(cell_parts[1:n])
    return out_regions, out_cells


def _moved_inside(part: Any, cell: Any) -> Any:
    """``part`` moved toward the middle of ``cell``, as little as needed for the cell to contain it, if it can."""
    start = np.array(part.representative_point().coords[0])
    way = np.array(cell.representative_point().coords[0]) - start

    def at(t: float) -> Any:
        return shapely.transform(part, lambda c: c + t * way)

    if cell.contains(part) or not cell.contains(at(1.0)):
        return part
    low, high = 0.0, 1.0
    for _ in range(20):
        middle = (low + high) / 2
        low, high = (low, middle) if cell.contains(at(middle)) else (middle, high)
    return at(high)


def place_landmarks(
    landmarks: Sequence[Any], regions: Sequence[Any], cells: Sequence[Any], nearest: bool = False
) -> np.ndarray:
    """The ``landmarks`` moved from ``regions`` into ``cells``: a landmark of region ``i`` ends in ``cells[i]``.

    ``landmarks`` are points, polygons or multipolygons; the result is an array of geometries in the same order.

    A point belongs to the region that contains it, and a part of a polygon to the region that contains the part's
    representative point. What lies outside all regions stays where it is, or with ``nearest``, for landmarks that are
    already known to belong to these regions, goes with the region closest to it. A point on a part other than the largest one
    of its region is placed like the nearest point of the largest part. A polygon on the largest part is moved vertex
    by vertex; a polygon on another part keeps its shape, is scaled like its region, moves with its representative
    point, far enough inward to lie in the cell where it fits. A landmark of a region whose cell is a point goes to that point.
    A region collapsed to a point with a cell of positive area sends its point landmarks to the representative point of the
    cell; a polygon keeps its size, moves there with its representative point and is clipped to the cell.

    A region with several main parts (at least 2 % of its area each), such as a mainland and a large island, is
    mapped part by part when its cell has as many main parts: the k-th largest part of the region goes to the k-th
    largest part of the cell.
    """
    geometries = np.asarray(list(landmarks), dtype=object)
    regions, cells = _paired_parts(list(regions), list(cells))
    tree = shapely.STRtree(np.asarray(regions, dtype=object))

    def owner_of(point: Any) -> int:
        hits = tree.query(point, predicate="intersects")
        if len(hits):
            return int(hits.min())
        return int(tree.query_nearest(point).min()) if nearest else -1

    is_point = shapely.get_type_id(geometries) == shapely.GeometryType.POINT
    out = geometries.copy()
    if is_point.any():
        xy = shapely.get_coordinates(geometries[is_point])
        owners = np.array([owner_of(p) for p in geometries[is_point]], dtype=int)
        out[is_point] = shapely.points(_move(xy, owners, regions, cells))

    # Polygon parts: the points to move are all vertices of a part on the main part of its region, and the
    # representative point of any other part
    jobs: list[tuple[int, Any, int, bool]] = []  # landmark, part, region, whether the part moves vertex by vertex
    queries: list[np.ndarray] = []
    query_owner: list[np.ndarray] = []
    for n in np.flatnonzero(~is_point):
        for part in shapely.get_parts(geometries[n]):
            anchor = part.representative_point()
            k = owner_of(anchor)
            by_vertex = k >= 0 and regions[k].area > 0 and _main_outline(regions[k]).intersects(anchor)
            if by_vertex:
                part = shapely.segmentize(part, np.sqrt(regions[k].area) / 40)
                xy = shapely.get_coordinates(part)
            else:
                xy = shapely.get_coordinates(anchor)
            jobs.append((n, part, k, by_vertex))
            queries.append(xy)
            query_owner.append(np.full(len(xy), k))
    if not jobs:
        return out

    moved = _move(np.concatenate(queries), np.concatenate(query_owner), regions, cells)
    ends = np.cumsum([len(q) for q in queries])
    placed: dict[int, list] = {}
    for (n, part, k, by_vertex), before, after in zip(jobs, queries, np.split(moved, ends[:-1]), strict=True):
        if k < 0:
            result = part
        elif not cells[k].area > 0:
            result = cells[k]
        elif by_vertex:
            result = shapely.make_valid(shapely.set_coordinates(shapely.transform(part, lambda c: c.copy()), after))
        else:
            sized = regions[k].area > 0  # a region collapsed to a point gives no scale
            factor = np.sqrt(_main_outline(cells[k]).area / _main_outline(regions[k]).area) if sized else 1.0
            result = shapely.transform(part, lambda c, b=before[0], a=after[0], f=factor: (c - b) * f + a)
            result = _moved_inside(shapely.make_valid(result), cells[k])
            clipped = shapely.intersection(result, cells[k])
            if clipped.area > 0:
                result = clipped
        placed.setdefault(int(n), []).append(result)
    for n, parts in placed.items():
        polygons = [p for g in parts for p in shapely.get_parts(shapely.get_parts(g)) if p.geom_type == "Polygon"]
        out[n] = shapely.union_all(polygons) if polygons else parts[0]
    return out

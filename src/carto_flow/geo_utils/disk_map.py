"""Carry points from one polygon into another through the unit disk.

A polygon is mapped onto the disk from its input outline and from its output outline, with matching positions of the two
outlines on the circle. A point goes through the first map and back through the second. Both maps are piecewise linear
on a triangulation, with mean value weights and a convex boundary, so they do not fold (Floater 2003): a point inside the
input polygon ends inside the output polygon. A polygon with holes is first cut from each hole to its outer border.
"""

from __future__ import annotations

from itertools import pairwise
from typing import Any

import numpy as np
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import spsolve
from scipy.spatial import Delaunay

from .interior import interior_point


def _signed_area(P: np.ndarray) -> float:
    """Area of a ring (shoelace formula): positive if counterclockwise."""
    x, y = P[:, 0] - P[0, 0], P[:, 1] - P[0, 1]
    return float(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


TURN = 2 * np.pi
# Triangles of an output polygon larger than the input are at least this fraction of the square root of its area, so
# that it has a mesh of a few thousand points instead of one with the triangle size of the small input.
_FINEST_OUTPUT_MESH = 1 / 60
_MAX_MESH_GROWTH = 20  # a mesh that needs more times its boundary points than this to keep every edge is given up


def _boundary_points(rings: list, phases: list, h: float) -> tuple:
    """Points on the rings, with edges longer than ``h`` divided, their phases and their ring numbers."""
    boundary: list = []
    phases_on: list = []
    ring_of: list = []
    for k, (xy, t) in enumerate(zip(rings, phases, strict=True)):
        ahead_xy = np.roll(xy, -1, axis=0)
        ahead_t = np.append(t[1:], t[0] + TURN)
        pieces = np.maximum(np.ceil(np.linalg.norm(ahead_xy - xy, axis=1) / h), 1).astype(int)
        index = np.repeat(np.arange(len(xy)), pieces)
        f = np.concatenate([np.arange(n) / n for n in pieces])
        boundary.append(xy[index] + f[:, None] * (ahead_xy - xy)[index])
        phases_on.append(t[index] + f * (ahead_t - t)[index])
        ring_of.append(np.full(len(index), k))
    return np.concatenate(boundary), np.concatenate(phases_on), np.concatenate(ring_of)


class _MeshTooLarge(Exception):
    """The boundary of a polygon cannot be meshed without a runaway growth of the number of points."""


def _interior_points(polygon: Any, h: float) -> np.ndarray:
    """Points of a triangular grid of spacing ``h`` that are inside ``polygon`` and not close to its boundary."""
    x0, y0, x1, y1 = polygon.bounds
    gx, gy = np.meshgrid(np.arange(x0, x1, h), np.arange(y0, y1, 0.866 * h))
    gx = gx + (np.arange(len(gx))[:, None] % 2) * h / 2
    inner = np.column_stack([gx.ravel(), gy.ravel()])
    inner = inner[shapely.contains_xy(polygon, inner[:, 0], inner[:, 1])]
    boundary = polygon.boundary
    shapely.prepare(boundary)  # an index of the edges for the many distance tests
    return inner[~shapely.dwithin(boundary, shapely.points(inner), 0.5 * h)]


def _isin(values: np.ndarray, others: np.ndarray) -> np.ndarray:
    """``np.isin`` for large integer arrays, by sorting (faster than the hashing of ``np.unique``)."""
    ordered = np.sort(others, axis=None)
    if not len(ordered):
        return np.zeros(values.shape, dtype=bool)
    return ordered[np.minimum(np.searchsorted(ordered, values), len(ordered) - 1)] == values


def _triangulate(
    polygon: Any, B: np.ndarray, phase: np.ndarray, ring: np.ndarray, inner: np.ndarray, h: float
) -> tuple:
    """Triangulation of ``polygon`` that has every boundary edge, with counterclockwise triangles.

    Boundary edges are halved until all are edges of the Delaunay triangulation. Returns the vertices (the boundary
    points first), the triangles, and the phases and ring numbers of the boundary points.
    """
    start = len(B)
    for attempt in range(30):
        n = len(B)
        if n > max(_MAX_MESH_GROWTH * start, start + 1000):
            raise _MeshTooLarge
        P = np.concatenate([B, inner])
        delaunay = Delaunay(P)
        tri = delaunay.simplices.copy()
        edges = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
        successor = np.arange(1, n + 1)
        for k in range(ring[-1] + 1):
            members = np.flatnonzero(ring == k)
            successor[members[-1]] = members[0]
        wanted = np.sort(np.column_stack([np.arange(n), successor]), axis=1)
        present = _isin(wanted @ [len(P), 1], edges @ [len(P), 1])
        if present.all() or attempt == 29:
            break
        gone = np.flatnonzero(~present)
        B = np.insert(B, gone + 1, 0.5 * (B[gone] + B[successor[gone]]), axis=0)
        step = np.mod(phase[successor[gone]] - phase[gone], TURN)
        phase = np.insert(phase, gone + 1, phase[gone] + 0.5 * step)
        ring = np.insert(ring, gone + 1, ring[gone])
    # Triangles that are connected without crossing a boundary edge lie on the same side of the boundary; the
    # largest of each such group tells which. (The centre of a flat triangle on a straight edge does not.)
    neighbors = delaunay.neighbors  # neighbors[t, i] shares the edge of triangle t opposite its vertex i
    edge = np.sort(np.stack([tri[:, [1, 2]], tri[:, [2, 0]], tri[:, [0, 1]]], axis=1), axis=2)
    crossable = (neighbors >= 0) & ~_isin(edge @ [len(P), 1], wanted @ [len(P), 1])
    t, i = np.nonzero(crossable)
    graph = coo_matrix((np.ones(len(t)), (t, neighbors[t, i])), shape=(len(tri),) * 2)
    _, group = connected_components(graph, directed=False)
    u, v = P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]]
    size = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    order = np.lexsort((-size, group))
    largest = order[np.concatenate([[True], np.diff(group[order]) > 0])]
    centre = P[tri[largest]].mean(axis=1)
    # a group of flat triangles only (collinear boundary points) is not part of the polygon
    within = shapely.contains_xy(polygon, centre[:, 0], centre[:, 1]) & (size[largest] > 1e-6 * h * h)
    tri = tri[within[group]]
    a, b, c = P[tri[:, 0]], P[tri[:, 1]], P[tri[:, 2]]
    clockwise = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0] < 0
    tri[clockwise] = tri[clockwise][:, [0, 2, 1]]
    return P, tri, phase, ring


class _Domain:
    """Triangulation of a polygon with holes.

    ``P`` are the vertices, ``tri`` the counterclockwise triangles; the first vertices are on the rings, with ``ring``
    the ring number and ``phase`` the position along it as an angle.
    """

    def __init__(self, rings: list, phases: list, h: float):
        """``rings``: the outer ring (counterclockwise) and the holes (clockwise) as open coordinate arrays;
        ``phases``: increasing angles of their vertices, the last less than a turn after the first; ``h``: the size of
        the triangles."""
        polygon = shapely.Polygon(rings[0], rings[1:])
        shapely.prepare(polygon)
        B, phase, ring = _boundary_points(rings, phases, h)
        inner = _interior_points(polygon, h)
        self.P, self.tri, self.phase, self.ring = _triangulate(polygon, B, phase, ring, inner, h)
        self.seam: dict = {}  # directed boundary edge of a slit -> (slit, side)

    def nearest(self, k: int, phase: float) -> int:
        """The vertex of ring ``k`` nearest in phase."""
        members = np.flatnonzero(self.ring == k)
        away = np.abs(np.mod(self.phase[members] - phase + np.pi, TURN) - np.pi)
        return int(members[np.argmin(away)])

    def cut(self, slits: list) -> bool:
        """Cut a slit for every ``(hole, hole phase, outer phase)``. False if a hole cannot be reached."""
        n_ring, n = len(self.ring), len(self.P)
        tri = self.tri
        edges = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1), axis=0)
        used: set = set()
        paths = []
        for hole, hole_phase, outer_phase in slits:
            start, end = self.nearest(hole, hole_phase), self.nearest(0, outer_phase)
            # a path inside: no other boundary vertex and no vertex of an earlier slit
            blocked = np.zeros(n, bool)
            blocked[:n_ring] = True
            blocked[list(used)] = True
            blocked[[start, end]] = False
            inside = edges[~blocked[edges].any(axis=1)]
            length = np.linalg.norm(self.P[inside[:, 0]] - self.P[inside[:, 1]], axis=1)
            graph = coo_matrix((length, (inside[:, 0], inside[:, 1])), shape=(n, n)).tocsr()
            _, before = dijkstra(graph, directed=False, indices=start, return_predecessors=True)
            if before[end] < 0 or start in used or end in used:
                return False
            path = [end]
            while path[-1] != start:
                path.append(int(before[path[-1]]))
            paths.append(path[::-1])
            used.update(path)

        P, copies = list(self.P), {}
        new = tri.copy()
        for path in paths:
            cut_edges = {frozenset(e) for e in pairwise(path)}
            for i, v in enumerate(path):
                around = np.flatnonzero((tri == v).any(axis=1))
                # the triangle on the left of the path at v, and all that are reached from it without crossing the path
                u, w = (path[i], path[i + 1]) if i + 1 < len(path) else (path[i - 1], path[i])
                left = [t for t in around if any(tri[t][j] == u and tri[t][(j + 1) % 3] == w for j in range(3))]
                side, queue = set(left), list(left)
                while queue:
                    t = queue.pop()
                    for other in around:
                        shared = set(tri[t]) & set(tri[other])
                        if other not in side and len(shared) == 2 and frozenset(shared) not in cut_edges:
                            side.add(other)
                            queue.append(other)
                copies[v] = len(P)
                P.append(self.P[v])
                for t in side:
                    new[t][tri[t] == v] = copies[v]
        for k, path in enumerate(paths):
            for u, w in pairwise(path):
                self.seam[(copies[u], copies[w])] = (k, 0)  # left side, walked from the hole to the outer ring
                self.seam[(w, u)] = (k, 1)
        origin = np.arange(len(P))
        for v, c in copies.items():
            origin[c] = v
        self.P, self.tri, self.origin = np.array(P), new, origin
        return True

    def segments(self) -> list | None:
        """The boundary as one loop of segments ``(label, vertices, fraction)``, or None if it is not one loop.

        A segment is a stretch of one ring between two slits, or one side of a slit; ``fraction`` runs from 0 to 1
        along it (by phase on a ring, by length on a slit).
        """
        tri = self.tri
        directed = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
        n = len(self.P)
        keys = directed @ [n, 1]
        outer = directed[~_isin(directed[:, ::-1] @ [n, 1], keys)]
        after = {int(a): int(b) for a, b in outer}
        if not after or len(after) != len(outer):
            return None
        origin = getattr(self, "origin", np.arange(n))
        n_ring = len(self.ring)

        def label(u: int, w: int) -> tuple:
            if (u, w) in self.seam:
                return ("slit", *self.seam[(u, w)])
            return ("ring", int(self.ring[origin[u]]))

        start = next(iter(after))
        loop = [start]
        while after.get(loop[-1], start) != start and len(loop) <= len(after):
            loop.append(after[loop[-1]])
        if len(loop) != len(after):
            return None
        labels = [label(u, after[u]) for u in loop]
        changes = [i for i in range(len(loop)) if labels[i] != labels[i - 1]]
        if not changes:  # one ring without slits: start at the smallest phase
            first = int(np.argmin(self.phase[loop]))
            loop = loop[first:] + loop[:first]
            vertices = np.array(loop)
            return [(("ring", 0, 0), vertices, self.phase[vertices] / TURN)]
        # start the loop at the first side of the first slit
        first = next(i for i in changes if labels[i] == ("slit", 0, 0))
        loop, labels = loop[first:] + loop[:first], labels[first:] + labels[:first]
        out, i = [], 0
        count: dict = {}
        while i < len(loop):
            j = i
            while j < len(loop) and labels[j] == labels[i]:
                j += 1
            vertices = np.array([*loop[i:j], loop[j % len(loop)]])
            if labels[i][0] == "slit":
                s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(self.P[vertices], axis=0), axis=1))])
            else:
                phase = self.phase[np.where(vertices < n_ring, vertices, origin[vertices])]
                s = np.concatenate([[0], np.cumsum(np.mod(np.diff(phase), TURN))])
            count[labels[i]] = count.get(labels[i], 0) + 1
            out.append(((*labels[i], count[labels[i]]), vertices, s / max(s[-1], 1e-300)))
            i = j
        return out

    def disk(self, segments: list, angles: dict) -> np.ndarray:
        """Position of every vertex in the disk, with each boundary segment on the arc ``angles[label]``."""
        tri, n = self.tri, len(self.P)
        U = np.zeros((n, 2))
        fixed = np.zeros(n, bool)
        for label, vertices, fraction in segments:
            a, b = angles[label]
            theta = a + (b - a) * fraction
            U[vertices] = np.column_stack([np.cos(theta), np.sin(theta)])
            fixed[vertices] = True
        rows, cols, values = [], [], []
        for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            o, u, v = self.P[tri[:, i]], self.P[tri[:, j]], self.P[tri[:, k]]
            u, v = u - o, v - o
            lu, lv = np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1)
            cross = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
            half = cross / np.maximum(lu * lv + (u * v).sum(1), 1e-300)  # tangent of half the angle at o
            for other, length in ((j, lu), (k, lv)):
                rows.append(tri[:, i])
                cols.append(tri[:, other])
                values.append(half / np.maximum(length, 1e-300))
        W = coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
        total = np.asarray(W.sum(1)).ravel()
        free = np.flatnonzero(~fixed & (total > 0))
        if len(free):
            diagonal = coo_matrix((total[free], (np.arange(len(free)),) * 2)).tocsr()
            held = np.flatnonzero(fixed)
            system = (diagonal - W[free][:, free]).tocsc()
            # the weights differ in the two directions of an edge, but the pattern is symmetric
            solution = spsolve(system, W[free][:, held] @ U[held], permc_spec="MMD_AT_PLUS_A")
            U[free] = solution.reshape(len(free), 2)
        return U


def _transfer(points: np.ndarray, P: np.ndarray, Q: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Points of the triangulation ``(P, tri)`` at the same barycentric coordinates in ``(Q, tri)``; a point outside
    all triangles is taken at the nearest triangle."""
    tree = shapely.STRtree(shapely.polygons(P[tri]))
    queries = shapely.points(points)
    found, hits = tree.query(queries, predicate="intersects")
    t = np.full(len(points), -1)
    first = np.unique(found, return_index=True)[1]  # a point on an edge or vertex is in several triangles
    t[found[first]] = hits[first]
    outside = t < 0
    t[outside] = tree.nearest(queries[outside])
    a, b, c = np.moveaxis(P[tri[t]], 1, 0)
    u, v, d = b - a, c - a, points - a
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    flat = det == 0
    det[flat] = 1
    s_b = np.where(flat, 0.0, (d[:, 0] * v[:, 1] - d[:, 1] * v[:, 0]) / det)
    s_c = np.where(flat, 0.0, (u[:, 0] * d[:, 1] - u[:, 1] * d[:, 0]) / det)
    weights = np.clip(np.column_stack([1 - s_b - s_c, s_b, s_c]), 0, None)
    return np.einsum("ni,nij->nj", weights, Q[tri[t]]) / weights.sum(axis=1)[:, None]


def through_disk(points: np.ndarray, part: Any, rings: list, h: float) -> np.ndarray | None:
    """Positions in the output polygon of points of the input polygon ``part``; None if the maps are not available.

    ``rings`` are the mesh rings of the output polygon as ``(positions, original positions)``, the outer ring first.
    """
    holes = list(part.interiors)
    if len(rings) != 1 + len(holes):
        return None
    exterior = part.exterior if part.exterior.is_ccw else part.exterior.reverse()
    holes = [hole if not hole.is_ccw else hole.reverse() for hole in holes]
    # match each output ring with an input ring by the original positions of its vertices
    order = [exterior]
    for _, anchor in rings[1:]:
        away = [np.median(shapely.distance(shapely.points(anchor), hole)) for hole in holes]
        order.append(holes.pop(int(np.argmin(away))))
    input_rings, input_phases, output_rings, output_phases = [], [], [], []
    for (X, anchor), ring in zip(rings, order, strict=True):
        step = np.linalg.norm(np.roll(X, -1, axis=0) - X, axis=1)
        theta = TURN * np.concatenate([[0], np.cumsum(step)[:-1]]) / step.sum()
        # the angle of an input vertex follows from the original positions along the input ring, kept in order
        length = ring.length
        s = np.unwrap(shapely.line_locate_point(ring, shapely.points(anchor)), period=length)
        s = np.minimum(np.maximum.accumulate(s), s[0] + length * (1 - 1e-9)) + np.arange(len(s)) * 1e-9 * length
        closed = shapely.get_coordinates(ring)
        C = closed[:-1]
        along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])
        at = np.mod(along - s[0], length) + s[0]
        C, at = C[np.argsort(at)], np.sort(at)
        phase = np.interp(at, np.append(s, s[0] + length), np.append(theta, TURN))
        input_rings.append(C)
        input_phases.append(np.minimum(phase, TURN * (1 - 1e-9)))
        output_rings.append(X)
        output_phases.append(theta)
    # small parts get small triangles
    h_before = min(h, np.sqrt(part.area) / 20)
    size_after = np.sqrt(abs(_signed_area(output_rings[0])))
    # the second bound keeps the triangle size asked for where the output is not larger than the input
    size_before = np.sqrt(shapely.Polygon(exterior).area)
    finest = min(size_after * _FINEST_OUTPUT_MESH, h * size_after / size_before) if size_before > 0 else 0.0
    h_after = max(min(h, size_after / 20), finest)
    if not (h_before > 0 and h_after > 0):
        return None
    try:
        before = _Domain(input_rings, input_phases, h_before)
        after = _Domain(output_rings, output_phases, h_after)
    except _MeshTooLarge:
        return None
    # slits join the pairs of mesh vertices of a hole and the outer ring that are closest in the input
    slits = []
    taken: set = set()
    for k in range(1, len(rings)):
        gaps = np.linalg.norm(rings[k][1][:, None] - rings[0][1][None], axis=2)
        gaps[:, list(taken)] = np.inf
        i, j = np.unravel_index(int(np.argmin(gaps)), gaps.shape)
        taken.add(int(j))
        slits.append((k, output_phases[k][i], output_phases[0][j]))
    if slits and not (before.cut(slits) and after.cut(slits)):
        return None
    segments_before, segments_after = before.segments(), after.segments()
    if segments_before is None or segments_after is None:
        return None
    if [s[0] for s in segments_before] != [s[0] for s in segments_after]:
        return None
    # every segment gets an arc in proportion to its length in the output
    lengths = [np.linalg.norm(np.diff(after.P[v], axis=0), axis=1).sum() for _, v, _ in segments_after]
    ends = np.concatenate([[0], np.cumsum(lengths)]) * TURN / np.sum(lengths)
    if len(segments_after) == 1:
        ends = np.array([0, TURN])
    angles = {s[0]: (ends[i], ends[i + 1]) for i, s in enumerate(segments_after)}
    disk = _transfer(points, before.P, before.disk(segments_before, angles), before.tri)
    return _transfer(disk, after.disk(segments_after, angles), after.P, after.tri)


def inside_region(point: np.ndarray, region: Any) -> np.ndarray:
    """``point`` if it lies in ``region``, else a point just inside the region next to its nearest boundary point."""
    shapely.prepare(region)
    if shapely.contains_xy(region, *point):
        return point
    line = region.boundary
    nearest = np.array(line.interpolate(line.project(shapely.Point(point))).coords[0])
    angles = TURN * np.arange(16) / 16
    around = np.column_stack([np.cos(angles), np.sin(angles)])
    for step in (1e-7, 1e-5, 1e-3):
        candidates = nearest + step * np.sqrt(region.area) * around
        inside = np.flatnonzero(shapely.contains_xy(region, candidates[:, 0], candidates[:, 1]))
        if len(inside):
            return candidates[inside[0]]
    return np.array(interior_point(region).coords[0])

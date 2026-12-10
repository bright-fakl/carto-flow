"""Positions inside regions, carried from the input to the compacted coverage.

The compaction moves borders only, so the position of a point inside a region has to be derived from them. Each part of a
region is mapped onto the unit disk twice, from its input outline and from its output outline, with matching positions
on the two circles (the original position of each mesh vertex gives the correspondence). A point goes through the first
map and back through the second. Both maps are piecewise linear on a triangulation, with mean value weights and a convex
boundary, so they do not fold (Floater 2003): a point inside the input part ends inside the output part.

A part with holes is not a disk. A slit from each hole to the outer border, along edges of the triangulation, turns it
into one; the slits of the two triangulations start and end at matching boundary positions.

Islands are moved as rigid bodies, and their points with them. Where the maps are not available (the part gained or
lost a hole, or its outline could not be triangulated), and for points outside all regions, a point moves like the mesh
vertex nearest to it. Every point of a region that ends outside it is then moved just inside.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from typing import Any

import numpy as np
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import spsolve
from scipy.spatial import Delaunay

from .mesh import signed_area

TURN = 2 * np.pi


class _Domain:
    """Triangulation of a polygon with holes.

    ``P`` are the vertices, ``tri`` the counterclockwise triangles; the first vertices are on the rings, with ``ring``
    the ring number and ``phase`` the position along it as an angle.
    """

    def __init__(self, rings: list, phases: list, h: float):
        """``rings``: the outer ring (counterclockwise) and the holes (clockwise) as open coordinate arrays;
        ``phases``: increasing angles of their vertices, the last less than a turn after the first; ``h``: the size of
        the triangles."""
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
        B, phase, ring = np.concatenate(boundary), np.concatenate(phases_on), np.concatenate(ring_of)

        polygon = shapely.Polygon(rings[0], rings[1:])
        x0, y0, x1, y1 = polygon.bounds
        gx, gy = np.meshgrid(np.arange(x0, x1, h), np.arange(y0, y1, 0.866 * h))
        gx = gx + (np.arange(len(gx))[:, None] % 2) * h / 2
        inner = np.column_stack([gx.ravel(), gy.ravel()])
        shapely.prepare(polygon)
        keep = shapely.contains_xy(polygon, inner[:, 0], inner[:, 1])
        keep &= ~shapely.dwithin(shapely.points(inner), polygon.boundary, 0.5 * h)
        inner = inner[keep]
        # halve boundary edges until all are edges of the Delaunay triangulation
        for attempt in range(30):
            n = len(B)
            P = np.concatenate([B, inner])
            delaunay = Delaunay(P)
            tri = delaunay.simplices.copy()
            edges = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
            successor = np.arange(1, n + 1)
            for k in range(len(rings)):
                members = np.flatnonzero(ring == k)
                successor[members[-1]] = members[0]
            wanted = np.sort(np.column_stack([np.arange(n), successor]), axis=1)
            present = np.isin(wanted @ [len(P), 1], edges @ [len(P), 1])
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
        crossable = (neighbors >= 0) & ~np.isin(edge @ [len(P), 1], wanted @ [len(P), 1])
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
        self.P, self.tri, self.phase, self.ring = P, tri, phase, ring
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
        outer = directed[~np.isin(directed[:, ::-1] @ [n, 1], keys)]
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
            U[free] = spsolve(system, W[free][:, held] @ U[held]).reshape(len(free), 2)
        return U


def _transfer(points: np.ndarray, P: np.ndarray, Q: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Points of the triangulation ``(P, tri)`` at the same barycentric coordinates in ``(Q, tri)``; a point outside
    all triangles is taken at the nearest triangle."""
    tree = shapely.STRtree(shapely.polygons(P[tri]))
    out = np.empty_like(points)
    for n, p in enumerate(points):
        hits = tree.query(shapely.Point(p), predicate="intersects")
        t = hits[0] if len(hits) else tree.nearest(shapely.Point(p))
        a, b, c = P[tri[t]]
        det = (b - a)[0] * (c - a)[1] - (b - a)[1] * (c - a)[0]
        d = p - a
        v = (d[0] * (c - a)[1] - d[1] * (c - a)[0]) / det if det else 0.0
        w = ((b - a)[0] * d[1] - (b - a)[1] * d[0]) / det if det else 0.0
        weights = np.clip([1 - v - w, v, w], 0, None)
        out[n] = weights @ Q[tri[t]] / weights.sum()
    return out


def _through_disk(points: np.ndarray, part: Any, rings: list, h: float) -> np.ndarray | None:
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
        C = shapely.get_coordinates(ring)[:-1]
        at = np.mod(shapely.line_locate_point(ring, shapely.points(C)) - s[0], length) + s[0]
        C, at = C[np.argsort(at)], np.sort(at)
        phase = np.interp(at, np.append(s, s[0] + length), np.append(theta, TURN))
        input_rings.append(C)
        input_phases.append(np.minimum(phase, TURN * (1 - 1e-9)))
        output_rings.append(X)
        output_phases.append(theta)
    # small parts get small triangles
    h_before = min(h, np.sqrt(part.area) / 20)
    h_after = min(h, np.sqrt(abs(signed_area(output_rings[0]))) / 20)
    if not (h_before > 0 and h_after > 0):
        return None
    before = _Domain(input_rings, input_phases, h_before)
    after = _Domain(output_rings, output_phases, h_after)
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


def _inside(point: np.ndarray, region: Any) -> np.ndarray:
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
    return np.array(region.representative_point().coords[0])


def carry(
    points: np.ndarray,
    originals: Sequence[Any],
    outputs: Sequence[Any],
    parts: list,
    islands: list,
    anchor: np.ndarray,
    vertices: np.ndarray,
    h: float,
) -> np.ndarray:
    """New positions of ``points`` (n x 2) of a compacted coverage.

    ``originals`` and ``outputs`` are the geometries of the regions before and after, ``parts`` and ``islands`` as
    returned by the engine, ``anchor`` and ``vertices`` the mesh vertices before and after and ``h`` the size of the
    triangles of the maps. A point of a region ends inside the output geometry of that region.
    """
    tree = shapely.STRtree(shapely.points(anchor))
    # default: like the nearest mesh vertex
    out = points + (vertices - anchor)[[tree.nearest(shapely.Point(p)) for p in points]]
    polygons, region_of = shapely.get_parts(np.asarray(list(originals), dtype=object), return_index=True)
    containing = shapely.STRtree(polygons)
    members: dict = {}
    for n, p in enumerate(points):
        hits = containing.query(shapely.Point(p), predicate="intersects")
        if len(hits):
            members.setdefault(int(hits.min()), []).append(n)
    for k, index in members.items():
        part, region = polygons[k], int(region_of[k])
        inside = points[index]
        # the mesh may have snapped the vertices of an island a little: compare by overlap
        rigid = [(a, b) for r, a, b in islands if r == region and a.intersection(part).area > 0.5 * part.area]
        if rigid:
            before, after = rigid[0]
            out[index] = inside + (np.array(after.exterior.coords[0]) - np.array(before.exterior.coords[0]))
        else:
            # the output polygon of this part: the one whose outer ring started on its outline
            pieces = [rings for r, rings in parts if r == region]
            if pieces:
                rings = min(
                    pieces, key=lambda rings: np.median(shapely.distance(shapely.points(rings[0][1]), part.exterior))
                )
                moved = _through_disk(inside, part, rings, h)
                if moved is not None:
                    out[index] = moved
        for n in index:
            out[n] = _inside(out[n], outputs[region])
    return out


def mesh_parts(rings: list, X: np.ndarray, anchor: np.ndarray) -> list:
    """The polygons of a mesh as ``(region, [(positions, original positions) per ring, the outer ring first])``."""
    grouped: dict = {}
    for region, part, ids in rings:
        grouped.setdefault((region, part), []).append((X[ids], anchor[ids]))
    out = []
    for (region, _), loops in grouped.items():
        loops.sort(key=lambda loop: -signed_area(loop[0]))
        if signed_area(loops[0][0]) > 0:
            out.append((region, loops))
    return out

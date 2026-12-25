"""Shared-border mesh of a polygon coverage.

Problem: a coverage is a list of polygons. Two neighbors each store their own copy of the coordinates of their common
border. If the solver moved the two copies separately, a gap or an overlap would open between the regions.

Idea: store every coordinate once. The mesh has one list of vertex positions ``X``. Each ring (the outline of a
polygon, or of a hole in it) is a list of vertex numbers into ``X``. Two neighbors that share a border use the same
vertex numbers for it, so moving a vertex moves the border for both.

Terms:

- *Ring*: a closed loop of vertex numbers, ``(region, part, vertex ids)``. Exterior rings run counterclockwise,
  holes clockwise.
- *Part*: one polygon of a region. A region with islands has several parts. Part numbers run over all regions.
- *Junction*: a vertex where the number of distinct neighbors along the boundary is not two: where three or more
  rings meet, or where a border meets the coast.
- *Arc*: a border from junction to junction, a list of vertex numbers. Every arc is either a shared border
  (two parts on its two sides) or a coast (a part on one side, water on the other). A ring that has no junction is a
  closed loop and is one arc whose first vertex is repeated at the end.
- *Phase*: what lies around a vertex: the parts that use it, and ``WATER`` (-1) if it is on the coast.
- *Island*: a small detached part that is not meshed (see :func:`build_mesh`).

The input is the internal map (:mod:`carto_flow._map`): rings of point numbers, where neighbors with identical
coordinates already share their points.

Steps of :func:`build_mesh`:

1. Join the neighbors of the map that touch without sharing points (:func:`join_borders`): points closer than
   ``snap_rel`` of the map extent become one, and a point of one region on an edge of another (a T-junction) is
   inserted into that edge.
2. Separate islands.
3. Find the arcs and resample each at an even spacing, finer where the chords of an arc would cross another arc.

Example: two squares of area 100 side by side (a 20 x 10 map) give three arcs (the shared border and two coast
loops around the two squares: a coast arc runs from one end of the shared border around a square to its other end).
The spacing is 0.05 * sqrt(100) = 0.5, so the shared border of length 10 has 21 vertices.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import shapely

from .._map import Map, view
from .obstacles import Obstacles
from .sweep import Outlines, components

WATER = -1
"""Phase of the space outside all regions."""


@dataclass
class Mesh:
    """Mesh of a polygon coverage.

    Attributes
    ----------
    X : ndarray, shape (n, 2)
        Vertex positions.
    rings : list
        ``(region, part, vertex ids)`` for every ring.
    part_region : ndarray
        Region of each part.
    arcs : list
        Vertex ids of each arc, from junction to junction.
    outline : ndarray of bool
        Vertices on a ring edge that no other ring uses: they lie on the coast (including the edge of an enclosed
        gap).
    spacing : float
        Target distance between neighboring vertices on an arc.
    islands : list
        ``(region, polygon)`` of the detached parts that are kept out of the mesh.
    """

    X: np.ndarray  # (n, 2) vertex positions
    rings: list  # (region, part, vertex ids); exterior rings counterclockwise, holes clockwise
    n_regions: int
    n_parts: int
    part_region: np.ndarray  # region of each polygon part
    arcs: list  # vertex ids from junction to junction; closed loops repeat their first vertex
    outline: np.ndarray  # bool (n,): vertex on an edge that belongs to one ring only
    spacing: float  # target distance between vertices
    islands: list = field(default_factory=list)  # (region, polygon): small detached parts, not meshed


def signed_area(P: np.ndarray) -> float:
    """Area of the polygon with the vertices P (shoelace formula): positive if they run counterclockwise, so an
    exterior ring is positive and a hole negative."""
    x, y = P[:, 0], P[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def polygon_parts(geometry: Any) -> list:
    """The non-empty polygons of a geometry: the single polygon, or the members of a multipolygon or a collection,
    also those of a multipolygon inside a collection (which ``shapely.make_valid`` returns for a ring with a line
    that it runs along twice)."""
    # two levels: a collection holds multipolygons, and these hold polygons
    parts = shapely.get_parts(shapely.get_parts(geometry))
    return [p for p in parts if p.geom_type == "Polygon" and not p.is_empty]


def _edge_counts(rings: list) -> dict:
    """For every edge ``(a, b)`` with ``a < b``, how many rings use it: 2 for a shared border, 1 for a coast."""
    use: dict = defaultdict(int)
    for _, _, ids in rings:
        for a, b in zip(ids, np.roll(ids, -1), strict=False):
            use[(min(a, b), max(a, b))] += 1
    return use


def _neighbors(rings: list) -> dict:
    """For every vertex, the set of vertices connected to it by a ring edge. A vertex with other than two
    connected vertices is a junction."""
    adj: dict = defaultdict(set)
    for _, _, ids in rings:
        for a, b in zip(ids, np.roll(ids, -1), strict=False):
            adj[a].add(b)
            adj[b].add(a)
    return adj


def _find_arcs(rings: list) -> tuple[list, set, set]:
    """Arcs of the rings. Returns (arcs, junctions, start vertices of closed loops)."""
    adj = _neighbors(rings)
    junctions = {v for v, s in adj.items() if len(s) != 2}
    seen: set = set()  # edges already assigned to an arc
    arcs: list = []
    loop_starts: set = set()

    def walk(a, b, stop):
        """Follow the chain of vertices with two connections from a through b until a vertex in stop."""
        path = [a, b]
        seen.add((min(a, b), max(a, b)))
        while path[-1] not in stop:
            u, v = path[-2], path[-1]
            w = next(x for x in adj[v] if x != u)
            seen.add((min(v, w), max(v, w)))
            path.append(w)
        return path

    # open arcs: start at every junction and follow each unused edge to the next junction
    for j in sorted(junctions):
        for b in sorted(adj[j]):
            if (min(j, b), max(j, b)) not in seen:
                arcs.append(np.array(walk(j, b, junctions | {j})))
    # closed loops: rings without a junction. Both rings of a loop start at the same vertex.
    for _, _, ids in rings:
        for a, b in zip(ids, np.roll(ids, -1), strict=False):
            if (min(a, b), max(a, b)) not in seen:
                s = min(ids)  # the same start for both rings of a loop
                loop_starts.add(s)
                arcs.append(np.array(walk(s, sorted(adj[s])[0], {s})))
                break
    return arcs, junctions, loop_starts


def _outline(n: int, rings: list) -> np.ndarray:
    """Mask of the vertices on an edge that only one ring uses (the coast)."""
    outline = np.zeros(n, bool)
    for (a, b), c in _edge_counts(rings).items():
        if c == 1:
            outline[a] = outline[b] = True
    return outline


def _assemble(
    X: np.ndarray, rings: list, n_regions: int, n_parts: int, arcs: list, spacing: float, islands: list
) -> Mesh:
    """Collect the pieces into a :class:`Mesh` and derive ``part_region`` and ``outline``."""
    part_region = np.zeros(n_parts, int)
    for r, p, _ in rings:
        part_region[p] = r
    return Mesh(X, rings, n_regions, n_parts, part_region, arcs, _outline(len(X), rings), spacing, islands)


def mesh_from_rings(
    X: np.ndarray, rings: list, n_regions: int, spacing: float, islands: list
) -> tuple[Mesh, np.ndarray]:
    """Mesh of rings that refer to the vertices X, without resampling. Unused vertices are dropped.

    The engine calls it after a topology change, when the rings have been edited but the vertices are still the ones of
    the last solution.

    Returns the mesh and, for each of its vertices, the index of the vertex in X.
    """
    used = np.unique(np.concatenate([ids for *_, ids in rings]))
    new = -np.ones(len(X), int)
    new[used] = np.arange(len(used))
    parts = sorted({p for _, p, _ in rings})
    pmap = {p: i for i, p in enumerate(parts)}
    rings = [(r, pmap[p], new[ids]) for r, p, ids in rings]
    arcs, _, _ = _find_arcs(rings)
    return _assemble(X[used], rings, n_regions, len(parts), arcs, spacing, islands), used


def resample_arcs(
    mesh: Mesh, anchor: np.ndarray, coast: np.ndarray, obstacles: Obstacles | None = None
) -> tuple[Mesh, np.ndarray, np.ndarray]:
    """The mesh with every arc divided into equal pieces of about the mesh spacing; junctions stay.

    The engine calls it after a topology change, which leaves short and long edges near the changed arcs. Each arc of
    length L gets ``ceil(L / spacing)`` pieces (at least 2, at least 3 for a closed loop); the new vertices are placed
    at equal distances along the old polyline. Their anchors are interpolated along the anchors of the old vertices
    at the same parameters, and a new vertex is on the coast if an inner vertex of the old arc was (for an arc
    without inner vertices, if both ends were).

    An arc whose new pieces would cross an obstacle gets twice as many; if they still do, it keeps its vertices. A
    piece that would pass over an outline not connected to the arc is divided further (:mod:`.sweep`).

    Returns the new mesh with its anchors and coast marks.
    """
    X, h, arcs = mesh.X, mesh.spacing, mesh.arcs
    # the arc that starts with a given pair of consecutive vertices, and in which direction
    key = {}
    for i, ids in enumerate(arcs):
        key[(int(ids[0]), int(ids[1]))] = (i, 1)
        key[(int(ids[-1]), int(ids[-2]))] = (i, -1)
    positions, anchors, marks = list(X), list(anchor), list(coast)
    divided = []  # vertex ids of every arc after resampling
    label = components(arcs, len(X))
    outlines = _outlines(X, np.unique(np.concatenate(arcs)), label, obstacles)
    for ids in arcs:
        P = X[ids]
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        pieces = max(int(np.ceil(s[-1] / h)), 3 if ids[0] == ids[-1] else 2)
        keep = False
        if obstacles is not None:
            for _ in range(2):
                u = np.linspace(0, s[-1], pieces + 1)
                Q = np.column_stack([np.interp(u, s, P[:, 0]), np.interp(u, s, P[:, 1])])
                keep = len(obstacles.hits(Q[:-1], Q[1:])) > 0
                if not keep:
                    break
                pieces *= 2
            # the old vertices, unless there are too few of them for a ring and they cross as well
            if keep:
                keep = not len(obstacles.hits(P[:-1], P[1:])) or len(P) >= (4 if ids[0] == ids[-1] else 3)
        t = s[1:-1] if keep else np.linspace(0, s[-1], pieces + 1)[1:-1]
        if outlines.several and not keep:
            t = outlines.refine(P, s, t, label[ids[0]])
        A = anchor[ids]
        on_coast = bool(coast[ids[1:-1]].any()) if len(ids) > 2 else bool(coast[ids[0]] and coast[ids[-1]])
        new = list(range(len(positions), len(positions) + len(t)))
        positions.extend(np.column_stack([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])]))
        anchors.extend(np.column_stack([np.interp(t, s, A[:, 0]), np.interp(t, s, A[:, 1])]))
        marks.extend([on_coast] * len(t))
        divided.append([int(ids[0]), *new, int(ids[-1])])
    loop_of = {int(v): i for i, ids in enumerate(arcs) if ids[0] == ids[-1] for v in ids}
    junctions = {int(v) for ids in arcs if ids[0] != ids[-1] for v in (ids[0], ids[-1])}
    rings = []
    for region, part, ring in mesh.rings:
        ids = [int(v) for v in ring]
        starts = [k for k, v in enumerate(ids) if v in junctions]
        if not starts:  # a ring without junctions is one closed arc
            arc = loop_of.get(ids[0])
            if arc is None:
                rings.append((region, part, np.array(ids)))
                continue
            loop = [int(v) for v in arcs[arc][:-1]]
            j = loop.index(ids[0])
            same_direction = loop[(j + 1) % len(loop)] == ids[1]
            rings.append((region, part, np.array(divided[arc][:-1] if same_direction else divided[arc][::-1][:-1])))
            continue
        ids = ids[starts[0] :] + ids[: starts[0]]
        out: list = []
        k = 0
        while k < len(ids):
            i, direction = key[(ids[k], ids[(k + 1) % len(ids)])]
            out.extend((divided[i] if direction == 1 else divided[i][::-1])[:-1])
            k += len(arcs[i]) - 1
        rings.append((region, part, np.array(out)))
    new_mesh, used = mesh_from_rings(np.asarray(positions), rings, mesh.n_regions, h, mesh.islands)
    return new_mesh, np.asarray(anchors)[used], np.asarray(marks)[used]


def _clean_ring(ids: np.ndarray) -> np.ndarray:
    """Drop repeated vertices and back-and-forth spikes (a, b, a) left by snapping."""
    # Snapping can merge two vertices of one ring. Delete a vertex equal to its successor, and the middle vertex of
    # (a, b, a), until none is left; stop at three vertices.
    seq = list(ids)
    changed = True
    while changed and len(seq) > 3:
        changed = False
        n = len(seq)
        for k in range(n):
            if seq[k] == seq[(k + 1) % n]:
                del seq[(k + 1) % n]
                changed = True
                break
            if seq[k] == seq[(k + 2) % n]:
                for j in sorted({(k + 1) % n, (k + 2) % n}, reverse=True):
                    del seq[j]
                changed = True
                break
    return np.array(seq)


def _split_t_junctions(rings: list, pos: np.ndarray, tol: float) -> list:
    """Insert a vertex into every segment on which a vertex of another region lies.

    Input coverages often have a vertex of region B in the middle of a segment of region A (a T-junction), so that A
    stores one long segment where B stores two. Giving A the same vertex makes the shared border identical in both
    rings. ``tol`` is the distance within which a vertex counts as lying on the segment.
    """
    ra = np.concatenate([ids for _, _, ids in rings])
    rb = np.concatenate([np.roll(ids, -1) for _, _, ids in rings])
    where = np.concatenate([
        np.column_stack([np.full(len(ids), i), np.arange(len(ids))]) for i, (*_, ids) in enumerate(rings)
    ])
    segs = shapely.linestrings(np.stack([pos[ra], pos[rb]], axis=1))
    # pairs (vertex, ring segment) closer than tol
    pi, si = shapely.STRtree(segs).query(shapely.points(pos), predicate="dwithin", distance=tol)
    regions_of: dict = defaultdict(set)
    for r, _, ids in rings:
        for v in ids:
            regions_of[v].add(r)
    inserts: dict = defaultdict(list)
    for p, s in zip(pi, si, strict=False):
        a, b = ra[s], rb[s]
        if p in (a, b) or not regions_of[p] - {rings[where[s, 0]][0]}:
            continue  # the vertex is an end of the segment, or belongs to the region of the segment only
        d = pos[b] - pos[a]
        t = np.dot(pos[p] - pos[a], d) / np.dot(d, d)  # position of p along the segment, 0 at a and 1 at b
        if 0 < t < 1:
            inserts[tuple(where[s])].append((t, p))
    if not inserts:
        return rings
    out = []
    for i, (r, p, ids) in enumerate(rings):
        new: list = []
        have = set(ids)
        for k, v in enumerate(ids):
            new.append(v)
            for _, q in sorted(inserts.get((i, k), [])):
                if q not in have:
                    new.append(q)
                    have.add(q)
        out.append((r, p, np.array(new)))
    return out


def _divide(P: np.ndarray, spacing: float) -> np.ndarray:
    """The polyline P with every segment longer than spacing divided into equal pieces.

    A segment of length 1.3 with spacing 0.5 becomes ceil(1.3 / 0.5) = 3 pieces of length 0.433. The original vertices
    are kept.
    """
    pieces = np.maximum(np.ceil(np.linalg.norm(np.diff(P, axis=0), axis=1) / spacing), 1).astype(int)
    out = [P[:1]]
    for a, b, k in zip(P[:-1], P[1:], pieces, strict=False):
        out.append(a + (b - a) * (np.arange(1, k + 1) / k)[:, None])
    return np.concatenate(out)


def _crossing_arcs(X: np.ndarray, arcs: list) -> set:
    """The pairs of arcs, or an arc with itself, that have segments which cross."""
    A = np.concatenate([ids[:-1] for ids in arcs])
    B = np.concatenate([ids[1:] for ids in arcs])
    arc = np.repeat(np.arange(len(arcs)), [len(ids) - 1 for ids in arcs])
    segments = shapely.linestrings(np.stack([X[A], X[B]], axis=1))
    i, j = shapely.STRtree(segments).query(segments, predicate="crosses")
    return set(zip(arc[i].tolist(), arc[j].tolist(), strict=True))


def _outlines(X: np.ndarray, used: np.ndarray, label: np.ndarray, obstacles: Obstacles | None) -> Outlines:
    """The points of a mesh (the vertices ``used`` of ``X``, with the label of their outline) and of the obstacles."""
    fixed = obstacles.ends[::2] if obstacles is not None else np.empty((0, 2))
    return Outlines(np.vstack([X[used], fixed]), np.concatenate([label[used], np.full(len(fixed), -1)]), used)


def join_borders(map_: Map, snap_rel: float = 1e-7) -> tuple[np.ndarray, list]:
    """The rings of a map in the plane, with neighbors that touch without sharing points joined.

    Points closer than ``snap_rel`` of the map extent become one point at their mean, and a point of one region on an
    edge of another is inserted into that edge. Rings that collapse are dropped. Returns the points and the rings
    ``(region, polygon, point ids)``, exterior rings counterclockwise, holes clockwise.
    """
    assert map_.layout is not None  # noqa: S101
    layout, region = map_.layout, map_.ring_region
    # the vertices of every ring in the order of the input, with repeats and without the closing one, turned so that
    # the region is on the left
    vertices = []
    for r in range(len(layout.ring_offsets) - 1):
        ring = layout.vertex[layout.ring_offsets[r] : layout.ring_offsets[r + 1] - 1]
        vertices.append(np.concatenate([ring[:1], ring[:0:-1]]) if layout.reversed_rings[r] else ring)
    offsets = np.concatenate([[0], np.cumsum([len(ring) for ring in vertices])])
    used = map_.points[np.concatenate(vertices)]
    snap = snap_rel * max(np.ptp(used[:, 0]), np.ptp(used[:, 1]))
    # coordinates that fall in the same cell of size ``snap`` become one vertex, at the mean position
    keys = np.round(used / snap).astype(np.int64)
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    pos = np.zeros((len(unique), 2))
    np.add.at(pos, inverse, used)
    pos /= np.bincount(inverse, minlength=len(unique))[:, None]
    rings = []
    for r in range(len(offsets) - 1):
        ids = _clean_ring(inverse[offsets[r] : offsets[r + 1]])
        if len(ids) >= 3 and abs(signed_area(pos[ids])) > 0:
            rings.append((int(region[r]), int(map_.ring_polygon[r]), ids))
    return pos, _split_t_junctions(rings, pos, 2 * snap)


def build_mesh(
    map_: Map,
    spacing_rel: float = 1 / 20,
    min_ring_vertices: int = 24,
    snap_rel: float = 1e-7,
    island_rel: float = 0.01,
    obstacles: Obstacles | None = None,
) -> Mesh:
    """Mesh of the borders of a map in the plane with the arcs resampled to a uniform spacing.

    Parameters
    ----------
    map_ : carto_flow._map.Map
        A map in the plane with a layout, read from polygons with :func:`carto_flow._map.read_polygons`.
    spacing_rel : float
        Vertex spacing as a fraction of the square root of the mean region area.
    min_ring_vertices : int
        Small rings are resampled finely enough to keep about this many vertices.
    snap_rel : float
        Vertices closer than this fraction of the map extent are merged.
    island_rel : float
        A part that shares no border and is smaller than this fraction of its region's area is an island: it is
        not meshed. The largest part of a region is always meshed.
    obstacles : Obstacles, optional
        Fixed land; arcs whose resampled chords would cross it are resampled more finely.

    A chord that would pass over an outline not connected to its arc, or over an obstacle, is divided further, so that
    the mesh keeps them on the side that they are on in the input (:mod:`.sweep`).
    """
    geometries = shapely.orient_polygons(view(map_))  # exterior counterclockwise, holes clockwise
    polygons = [(r, poly) for r, g in enumerate(geometries) for poly in shapely.get_parts(g)]  # per polygon of the map
    # 1. The rings of the map, with neighbors that touch without sharing points joined.
    pos, rings = join_borders(map_, snap_rel)

    # 2. Islands: a part is an island if none of its edges is shared with another ring, it is not the largest part of
    # its region and its area is below island_rel of the region's area.
    use = _edge_counts(rings)
    shares: dict = defaultdict(bool)
    for _, p, ids in rings:
        shares[p] |= any(use[(min(a, b), max(a, b))] > 1 for a, b in zip(ids, np.roll(ids, -1), strict=False))
    region_area = shapely.area(geometries)
    largest: dict = {}
    for p, (r, poly) in enumerate(polygons):
        if poly.is_empty:
            continue
        if r not in largest or poly.area > polygons[largest[r]][1].area:
            largest[r] = p
    islands, drop = [], set()
    for p, (r, poly) in enumerate(polygons):
        if not shares[p] and p != largest[r] and poly.area < island_rel * region_area[r]:
            islands.append((r, poly))
            drop.add(p)
    keep = sorted({p for _, p, _ in rings} - drop)
    pmap = {p: i for i, p in enumerate(keep)}
    rings = [(r, pmap[p], ids) for r, p, ids in rings if p in pmap]

    # 3. Arcs. ``nodes`` are the vertices that stay fixed in the resampling: junctions and the starts of closed loops.
    arcs, junctions, loop_starts = _find_arcs(rings)
    nodes = junctions | loop_starts
    lookup = {}  # (first, second vertex of an arc, or last and second to last) -> (arc, whether read forward)
    for i, a in enumerate(arcs):
        lookup[(a[0], a[1])] = (i, True)
        lookup[(a[-1], a[-2])] = (i, False)

    # Spacing per arc: the global one, finer on the arcs of small rings so that a ring keeps about
    # min_ring_vertices vertices.
    spacing = spacing_rel * np.sqrt(region_area.sum() / len(geometries))
    arc_spacing = np.full(len(arcs), spacing)
    ring_arcs = []
    for r, p, ids in rings:
        seq = list(ids)
        start = next(i for i, v in enumerate(seq) if v in nodes)
        seq = seq[start:] + seq[:start]
        seq.append(seq[0])
        steps: list = []
        i = 0
        while i < len(seq) - 1:
            ai, forward = lookup[(seq[i], seq[i + 1])]
            steps.append((ai, forward))
            i += len(arcs[ai]) - 1
        perimeter = np.sum(np.linalg.norm(np.diff(pos[seq], axis=0), axis=1))
        for ai, _ in steps:
            arc_spacing[ai] = min(arc_spacing[ai], perimeter / min_ring_vertices)
        ring_arcs.append((r, p, steps))

    # Resample each arc to its spacing: n equal pieces along the arc (at least 2, and 8 for a closed loop). If the
    # source has fewer vertices than that, its vertices are kept and its long segments divided. Straight chords
    # between the new vertices can cut a corner and cross another arc; the arcs involved get half the spacing and all
    # arcs are resampled again, at most 12 times.
    node_ids = sorted(nodes)
    node_new = {v: k for k, v in enumerate(node_ids)}
    # arcs that already cross an obstacle: a finer resampling cannot help them
    stuck: set = set()
    if obstacles is not None:
        stuck = {ai for ai, a in enumerate(arcs) if len(obstacles.hits(pos[a][:-1], pos[a][1:]))}
    # pairs of arcs that already cross in the input, as where regions overlap: finer chords follow the input, so they
    # would cross as well
    crossed = _crossing_arcs(pos, arcs)
    # the outlines that a resampled arc must not pass over: those not connected to it, and the obstacles
    label = components(arcs, len(pos))
    outlines = _outlines(pos, np.unique(np.concatenate(arcs)), label, obstacles)
    for _ in range(12):
        points = [pos[v] for v in node_ids]
        resampled, segment_arc = [], []
        for ai, a in enumerate(arcs):
            P = pos[a]
            s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
            length = s[-1]
            n = max(int(np.ceil(length / max(arc_spacing[ai], 1e-12 * spacing))), 8 if a[0] == a[-1] else 2)
            if n >= len(a) - 1:  # coarse source: keep its vertices and divide the long segments
                mid = _divide(P, max(arc_spacing[ai], 1e-12 * spacing))[1:-1]
            else:
                t = np.linspace(0, length, n + 1)[1:-1]
                if outlines.several:
                    t = outlines.refine(P, s, t, label[a[0]])
                mid = np.column_stack([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])])
            chain = [node_new[a[0]], *range(len(points), len(points) + len(mid)), node_new[a[-1]]]
            points.extend(mid)
            resampled.append(np.array(chain))
            segment_arc.extend([ai] * (len(chain) - 1))
        X = np.array(points)
        new = _crossing_arcs(X, resampled) - crossed
        bad = {ai for pair in new for ai in pair}
        if obstacles is not None:
            A = np.concatenate([ids[:-1] for ids in resampled])
            B = np.concatenate([ids[1:] for ids in resampled])
            bad |= {segment_arc[k] for k in obstacles.hits(X[A], X[B])} - stuck
        if not bad:
            break
        arc_spacing[list(bad)] *= 0.5
    # Rebuild each ring from the resampled arcs, reading an arc backward where the ring runs against it.
    new_rings = []
    for r, p, steps in ring_arcs:
        loop: list = []
        for ai, forward in steps:
            a = resampled[ai] if forward else resampled[ai][::-1]
            loop.extend(a[:-1])
        new_rings.append((r, p, np.array(loop)))
    return _assemble(X, new_rings, len(geometries), len(keep), resampled, float(spacing), islands)


def topology(mesh: Mesh) -> tuple[dict, list, dict, np.ndarray]:
    """Which part is on which side of each arc, and which vertices touch the open sea.

    Returns (owner part of each directed ring edge, the two sides of each arc, the phases at each vertex, mask of
    the outline vertices on the open sea). Outline loops with positive area bound the open sea; the others bound
    enclosed water.
    """
    owner = {}  # directed ring edge (a, b) -> the part to the left of it (rings are counterclockwise)
    for _, p, ids in mesh.rings:
        for a, b in zip(ids, np.roll(ids, -1), strict=False):
            owner[(a, b)] = p
    sides = [(owner.get((a[0], a[1]), WATER), owner.get((a[1], a[0]), WATER)) for a in mesh.arcs]
    phases: dict = defaultdict(set)
    for _, p, ids in mesh.rings:
        for v in ids:
            phases[v].add(p)
    # Outline edges (those with no partner in the opposite direction), followed into closed loops. A loop with positive
    # area runs counterclockwise around land, so it is the outer coast: the open sea lies outside it. A loop with
    # negative area bounds an enclosed gap (a lake or a hole in the coverage).
    follow = {a: b for (a, b) in owner if (b, a) not in owner}  # outline edges, in ring direction
    open_sea = np.zeros(len(mesh.X), bool)
    done: set = set()
    for s in list(follow):
        if s in done:
            continue
        loop = [s]
        done.add(s)
        v = follow[s]
        while v != s and v not in done and v in follow:
            loop.append(v)
            done.add(v)
            v = follow[v]
        if signed_area(mesh.X[loop]) > 0:
            open_sea[loop] = True
    for v in np.where(mesh.outline)[0]:
        phases[v].add(WATER)
    return owner, sides, phases, open_sea

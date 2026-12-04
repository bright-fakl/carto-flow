"""Shared-border mesh of a polygon coverage.

Every vertex of the mesh is shared by all regions that meet there, so moving vertices cannot open gaps or create
overlaps along borders. A border (*arc*) runs from junction to junction.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import shapely

WATER = -1
"""Phase of the space outside all regions."""


@dataclass
class Mesh:
    """Mesh of a polygon coverage."""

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
    x, y = P[:, 0], P[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def polygon_parts(geometry: Any) -> list:
    return [p for p in shapely.get_parts(geometry) if p.geom_type == "Polygon" and not p.is_empty]


def _edge_counts(rings: list) -> dict:
    use: dict = defaultdict(int)
    for _, _, ids in rings:
        for a, b in zip(ids, np.roll(ids, -1), strict=False):
            use[(min(a, b), max(a, b))] += 1
    return use


def _neighbors(rings: list) -> dict:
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
    seen: set = set()
    arcs: list = []
    loop_starts: set = set()

    def walk(a, b, stop):
        path = [a, b]
        seen.add((min(a, b), max(a, b)))
        while path[-1] not in stop:
            u, v = path[-2], path[-1]
            w = next(x for x in adj[v] if x != u)
            seen.add((min(v, w), max(v, w)))
            path.append(w)
        return path

    for j in sorted(junctions):
        for b in sorted(adj[j]):
            if (min(j, b), max(j, b)) not in seen:
                arcs.append(np.array(walk(j, b, junctions | {j})))
    for _, _, ids in rings:
        for a, b in zip(ids, np.roll(ids, -1), strict=False):
            if (min(a, b), max(a, b)) not in seen:
                s = min(ids)  # the same start for both rings of a loop
                loop_starts.add(s)
                arcs.append(np.array(walk(s, sorted(adj[s])[0], {s})))
                break
    return arcs, junctions, loop_starts


def _outline(n: int, rings: list) -> np.ndarray:
    outline = np.zeros(n, bool)
    for (a, b), c in _edge_counts(rings).items():
        if c == 1:
            outline[a] = outline[b] = True
    return outline


def _assemble(
    X: np.ndarray, rings: list, n_regions: int, n_parts: int, arcs: list, spacing: float, islands: list
) -> Mesh:
    part_region = np.zeros(n_parts, int)
    for r, p, _ in rings:
        part_region[p] = r
    return Mesh(X, rings, n_regions, n_parts, part_region, arcs, _outline(len(X), rings), spacing, islands)


def mesh_from_rings(
    X: np.ndarray, rings: list, n_regions: int, spacing: float, islands: list
) -> tuple[Mesh, np.ndarray]:
    """Mesh of rings that refer to the vertices X, without resampling. Unused vertices are dropped.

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


def _clean_ring(ids: np.ndarray) -> np.ndarray:
    """Drop repeated vertices and back-and-forth spikes (a, b, a) left by snapping."""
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
    """Insert a vertex into every segment on which a vertex of another region lies."""
    ra = np.concatenate([ids for _, _, ids in rings])
    rb = np.concatenate([np.roll(ids, -1) for _, _, ids in rings])
    where = np.concatenate([
        np.column_stack([np.full(len(ids), i), np.arange(len(ids))]) for i, (*_, ids) in enumerate(rings)
    ])
    segs = shapely.linestrings(np.stack([pos[ra], pos[rb]], axis=1))
    pi, si = shapely.STRtree(segs).query(shapely.points(pos), predicate="dwithin", distance=tol)
    regions_of: dict = defaultdict(set)
    for r, _, ids in rings:
        for v in ids:
            regions_of[v].add(r)
    inserts: dict = defaultdict(list)
    for p, s in zip(pi, si, strict=False):
        a, b = ra[s], rb[s]
        if p in (a, b) or not regions_of[p] - {rings[where[s, 0]][0]}:
            continue
        d = pos[b] - pos[a]
        t = np.dot(pos[p] - pos[a], d) / np.dot(d, d)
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
    """The polyline P with every segment longer than spacing divided into equal pieces."""
    pieces = np.maximum(np.ceil(np.linalg.norm(np.diff(P, axis=0), axis=1) / spacing), 1).astype(int)
    out = [P[:1]]
    for a, b, k in zip(P[:-1], P[1:], pieces, strict=False):
        out.append(a + (b - a) * (np.arange(1, k + 1) / k)[:, None])
    return np.concatenate(out)


def build_mesh(
    geometries: Sequence[Any],
    spacing_rel: float = 1 / 20,
    min_ring_vertices: int = 24,
    snap_rel: float = 1e-7,
    island_rel: float = 0.01,
) -> Mesh:
    """Mesh of a polygon coverage with the arcs resampled to a uniform spacing.

    Parameters
    ----------
    geometries : sequence of Polygon or MultiPolygon
        One geometry per region.
    spacing_rel : float
        Vertex spacing as a fraction of the square root of the mean region area.
    min_ring_vertices : int
        Small rings are resampled finely enough to keep about this many vertices.
    snap_rel : float
        Vertices closer than this fraction of the map extent are merged.
    island_rel : float
        A part that shares no border and is smaller than this fraction of its region's area is an island: it is
        not meshed. The largest part of a region is always meshed.
    """
    geometries = [shapely.orient_polygons(g) for g in geometries]
    xmin, ymin, xmax, ymax = shapely.total_bounds(geometries)
    snap = snap_rel * max(xmax - xmin, ymax - ymin)
    raw = []  # (region, part, coordinates)
    polygons: list = []  # (region, polygon) per part
    for r, g in enumerate(geometries):
        for poly in polygon_parts(g):
            part = len(polygons)
            polygons.append((r, poly))
            raw.append((r, part, np.asarray(poly.exterior.coords)[:-1]))
            raw.extend((r, part, np.asarray(h.coords)[:-1]) for h in poly.interiors)
    coords = np.concatenate([c for *_, c in raw])
    keys = np.round(coords / snap).astype(np.int64)
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    pos = np.zeros((len(unique), 2))
    np.add.at(pos, inverse, coords)
    pos /= np.bincount(inverse, minlength=len(unique))[:, None]
    rings, k = [], 0
    for r, p, c in raw:
        ids = _clean_ring(inverse[k : k + len(c)])
        k += len(c)
        if len(ids) >= 3 and abs(signed_area(pos[ids])) > 0:  # rings that collapse under snapping are dropped
            rings.append((r, p, ids))
    rings = _split_t_junctions(rings, pos, 2 * snap)

    # small detached parts are islands
    use = _edge_counts(rings)
    shares: dict = defaultdict(bool)
    for _, p, ids in rings:
        shares[p] |= any(use[(min(a, b), max(a, b))] > 1 for a, b in zip(ids, np.roll(ids, -1), strict=False))
    region_area = shapely.area(np.asarray(geometries, dtype=object))
    largest: dict = {}
    for p, (r, poly) in enumerate(polygons):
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

    arcs, junctions, loop_starts = _find_arcs(rings)
    nodes = junctions | loop_starts
    lookup = {}
    for i, a in enumerate(arcs):
        lookup[(a[0], a[1])] = (i, True)
        lookup[(a[-1], a[-2])] = (i, False)

    # spacing per arc: the global one, finer on the arcs of small rings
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

    # resample; arcs whose chords cross another chord are refined until none do
    node_ids = sorted(nodes)
    node_new = {v: k for k, v in enumerate(node_ids)}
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
                mid = np.column_stack([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])])
            chain = [node_new[a[0]], *range(len(points), len(points) + len(mid)), node_new[a[-1]]]
            points.extend(mid)
            resampled.append(np.array(chain))
            segment_arc.extend([ai] * (len(chain) - 1))
        X = np.array(points)
        A = np.concatenate([ids[:-1] for ids in resampled])
        B = np.concatenate([ids[1:] for ids in resampled])
        segs = shapely.linestrings(np.stack([X[A], X[B]], axis=1))
        crossing = shapely.STRtree(segs).query(segs, predicate="crosses")
        if crossing.shape[1] == 0:
            break
        arc_spacing[np.unique(np.asarray(segment_arc)[crossing.ravel()])] *= 0.5
    new_rings = []
    for r, p, steps in ring_arcs:
        loop: list = []
        for ai, forward in steps:
            a = resampled[ai] if forward else resampled[ai][::-1]
            loop.extend(a[:-1])
        new_rings.append((r, p, np.array(loop)))
    return _assemble(X, new_rings, len(geometries), len(keep), resampled, float(spacing), islands)


def topology(mesh: Mesh) -> tuple[dict, list, dict, np.ndarray]:
    """Owners and neighborhoods of the mesh.

    Returns (owner part of each directed ring edge, the two sides of each arc, the phases at each vertex, mask of
    the outline vertices on the open sea). Outline loops with positive area bound the open sea; the others bound
    enclosed water.
    """
    owner = {}
    for _, p, ids in mesh.rings:
        for a, b in zip(ids, np.roll(ids, -1), strict=False):
            owner[(a, b)] = p
    sides = [(owner.get((a[0], a[1]), WATER), owner.get((a[1], a[0]), WATER)) for a in mesh.arcs]
    phases: dict = defaultdict(set)
    for _, p, ids in mesh.rings:
        for v in ids:
            phases[v].add(p)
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

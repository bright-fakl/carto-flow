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

1. Join the neighbors of the map that touch without sharing points (:func:`joined_rings`,
   :mod:`carto_flow._map.join`).
2. Separate islands: detached parts below a given area.
3. Find the arcs and resample each at an even spacing. A chord that would cross another one is split.

Example: two squares of area 100 side by side (a 20 x 10 map) give three arcs (the shared border and two coast
loops around the two squares: a coast arc runs from one end of the shared border around a square to its other end).
The spacing is 0.05 * sqrt(100) = 0.5, so the shared border of length 10 has 21 vertices.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

import numpy as np
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .._map import Map, view
from .._map.join import join
from .obstacles import Obstacles
from .sweep import Outlines, components

WATER = -1
"""Phase of the space outside all regions."""

# how often a chord that crosses is halved before it takes over the vertices of its stretch
_HALVINGS = 12
# a ring keeps about this many vertices: the arcs of a small ring are divided more finely than the spacing
_MIN_RING_VERTICES = 24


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
    part_land : ndarray
        Landmass of each part: parts that are connected through shared vertices in the input have the same number. A
        topology change keeps it, so two pieces that a release cuts apart remain one landmass.
    split : ndarray of bool, or None
        Vertices inside the arcs that have pieces that were split because they would cross (:func:`_uncross`), so that
        these arcs are not evenly divided. None if there is none.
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
    split: np.ndarray | None = None  # (n,) vertices inside arcs with pieces split where they would cross
    part_land: np.ndarray = field(default_factory=lambda: np.empty(0, int))  # landmass of each part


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


def _landmasses(n_vertices: int, rings: list, n_parts: int) -> np.ndarray:
    """A number per part: parts that are connected through shared vertices have the same one."""
    part = np.concatenate([np.full(len(ids), p) for _, p, ids in rings])
    vertex = np.concatenate([ids for *_, ids in rings])
    size = n_parts + n_vertices
    graph = coo_matrix((np.ones(len(part)), (part, n_parts + vertex)), shape=(size, size))
    return np.unique(connected_components(graph, directed=False)[1][:n_parts], return_inverse=True)[1].ravel()


def _assemble(
    X: np.ndarray,
    rings: list,
    n_regions: int,
    n_parts: int,
    arcs: list,
    spacing: float,
    islands: list,
    part_land: np.ndarray | None = None,
) -> Mesh:
    """Collect the pieces into a :class:`Mesh` and derive ``part_region`` and ``outline``, and ``part_land`` if it is
    not given."""
    part_region = np.zeros(n_parts, int)
    for r, p, _ in rings:
        part_region[p] = r
    if part_land is None:
        part_land = _landmasses(len(X), rings, n_parts)
    outline = _outline(len(X), rings)
    return Mesh(X, rings, n_regions, n_parts, part_region, arcs, outline, spacing, islands, part_land=part_land)


def mesh_from_rings(
    X: np.ndarray, rings: list, n_regions: int, spacing: float, islands: list, part_land: np.ndarray | None = None
) -> tuple[Mesh, np.ndarray]:
    """Mesh of rings that refer to the vertices X, without resampling. Unused vertices are dropped.

    The engine calls it after a topology change, when the rings have been edited but the vertices are still the ones of
    the last solution. ``part_land`` is the landmass of each part in the numbering of ``rings``; without it, the
    landmasses are the connected rings.

    Returns the mesh and, for each of its vertices, the index of the vertex in X.
    """
    used = np.unique(np.concatenate([ids for *_, ids in rings]))
    new = -np.ones(len(X), int)
    new[used] = np.arange(len(used))
    parts = sorted({p for _, p, _ in rings})
    pmap = {p: i for i, p in enumerate(parts)}
    rings = [(r, pmap[p], new[ids]) for r, p, ids in rings]
    arcs, _, _ = _find_arcs(rings)
    return _assemble(
        X[used], rings, n_regions, len(parts), arcs, spacing, islands, None if part_land is None else part_land[parts]
    ), used


def _arc_spacing(
    X: np.ndarray,
    rings: list,
    arcs: list,
    spacing: float,
    min_ring_vertices: int,
    vanishing: np.ndarray | None = None,
) -> np.ndarray:
    """The spacing at which every arc is divided: ``spacing``, finer on the arcs of small rings so that a ring keeps
    about ``min_ring_vertices`` vertices. ``rings`` are ``(region, part, vertex ids)`` and ``arcs`` chains of the
    vertices ``X``. The rings of the regions marked in ``vanishing`` do not refine an arc."""
    edge = {(min(a, b), max(a, b)): i for i, ids in enumerate(arcs) for a, b in pairwise(map(int, ids))}
    out = np.full(len(arcs), float(spacing))
    for region, _, ids in rings:
        if vanishing is not None and vanishing[region]:
            continue
        ring, following = np.asarray(ids), np.roll(ids, -1)
        perimeter = np.linalg.norm(X[following] - X[ring], axis=1).sum()
        for a, b in zip(ring.tolist(), following.tolist(), strict=True):
            i = edge[(min(a, b), max(a, b))]
            out[i] = min(out[i], perimeter / min_ring_vertices)
    return out


def resample_arcs(
    mesh: Mesh,
    anchor: np.ndarray,
    coast: np.ndarray,
    obstacles: Obstacles | None = None,
    only: np.ndarray | None = None,
) -> tuple[Mesh, np.ndarray, np.ndarray]:
    """The mesh with every arc divided into equal pieces of about the mesh spacing, finer on the arcs of small rings as
    in :func:`build_mesh`, so that a ring keeps its shape; junctions stay.

    The engine calls it after a topology change, which leaves short and long edges near the changed arcs. It also calls
    it between two continuation steps with ``only=mesh.split``: then only the arcs with such an inner vertex are divided
    again, the others keep their vertices. Each arc of
    length L gets ``ceil(L / spacing)`` pieces (at least 2, at least 3 for a closed loop); the new vertices are placed
    at equal distances along the old polyline. Their anchors are interpolated along the anchors of the old vertices
    at the same parameters, and a new vertex is on the coast if an inner vertex of the old arc was (for an arc
    without inner vertices, if both ends were).

    A piece that would pass over an outline not connected to the arc is divided further (:mod:`.sweep`), and so is a
    piece that would cross another one or an obstacle, or turn a ring inside out (:func:`_uncross`).

    Returns the new mesh with its anchors and coast marks.
    """
    X, h, arcs = mesh.X, mesh.spacing, mesh.arcs
    # the arc that starts with a given pair of consecutive vertices, and in which direction
    key = {}
    for i, ids in enumerate(arcs):
        key[(int(ids[0]), int(ids[1]))] = (i, 1)
        key[(int(ids[-1]), int(ids[-2]))] = (i, -1)
    label = components(arcs, len(X))
    outlines = _outlines(X, np.unique(np.concatenate(arcs)), label, obstacles)
    lengths = [np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(X[ids], axis=0), axis=1))]) for ids in arcs]
    places: list = []  # positions of the inner vertices along every arc
    inner: list = []  # and the points there
    spacing = _arc_spacing(X, mesh.rings, arcs, h, _MIN_RING_VERTICES)
    for i, ids in enumerate(arcs):
        s = lengths[i]
        if only is not None and not only[ids[1:-1]].any():
            places.append(s[1:-1])
            inner.append(X[ids[1:-1]])
            continue
        pieces = max(int(np.ceil(s[-1] / max(spacing[i], 1e-12 * h))), 3 if ids[0] == ids[-1] else 2)
        t = np.linspace(0, s[-1], pieces + 1)[1:-1]
        if outlines.several:
            t = outlines.refine(X[ids], s, t, label[ids[0]])
        places.append(t)
        inner.append(_at(X[ids], s, t))
    # the pieces must cross neither each other nor an obstacle; pairs of arcs that cross as they are stay, as finer
    # pieces follow them
    # the arcs of every ring, in its direction, starting at an arc end
    nodes = {int(v) for ids in arcs for v in (ids[0], ids[-1])}
    ring_arcs = []
    for _, _, ring in mesh.rings:
        ids = [int(v) for v in ring]
        first = next(k for k, v in enumerate(ids) if v in nodes)
        ids = ids[first:] + ids[:first]
        steps: list = []
        k = 0
        while k < len(ids):
            i, direction = key[(ids[k], ids[(k + 1) % len(ids)])]
            steps.append((i, direction == 1))
            k += len(arcs[i]) - 1
        ring_arcs.append(steps)
    split = _uncross(X, arcs, ring_arcs, lengths, places, inner, _crossing_arcs(X, arcs), outlines, label, obstacles)

    # the new vertices are numbered after the old ones, arc by arc
    points, chains = list(X), []
    anchors, marks = list(anchor), list(coast)
    for i, ids in enumerate(arcs):
        s, t, A = lengths[i], places[i], anchor[ids]
        chains.append(np.array([ids[0], *range(len(points), len(points) + len(t)), ids[-1]]))
        points.extend(inner[i])
        on_coast = bool(coast[ids[1:-1]].any()) if len(ids) > 2 else bool(coast[ids[0]] and coast[ids[-1]])
        anchors.extend(_at(A, s, t))
        marks.extend([on_coast] * len(t))
    Y = np.asarray(points)
    rings = [
        (region, part, np.concatenate([chains[i][:-1] if forward else chains[i][::-1][:-1] for i, forward in steps]))
        for (region, part, _), steps in zip(mesh.rings, ring_arcs, strict=True)
    ]
    new_mesh, used = mesh_from_rings(Y, rings, mesh.n_regions, h, mesh.islands, mesh.part_land)
    new_mesh.split = _split_vertices(len(Y), chains, split, used)
    return new_mesh, np.asarray(anchors)[used], np.asarray(marks)[used]


def _divide(P: np.ndarray, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """The polyline P with every segment longer than spacing divided into equal pieces.

    A segment of length 1.3 with spacing 0.5 becomes ceil(1.3 / 0.5) = 3 pieces of length 0.433. The original vertices
    are kept. Returns the points and their positions along P.
    """
    segment = np.linalg.norm(np.diff(P, axis=0), axis=1)
    pieces = np.maximum(np.ceil(segment / spacing), 1).astype(int)
    out, along, start = [P[:1]], [np.zeros(1)], 0.0
    for a, b, k, length in zip(P[:-1], P[1:], pieces, segment, strict=False):
        share = np.arange(1, k + 1) / k
        out.append(a + (b - a) * share[:, None])
        along.append(start + length * share)
        start += length
    return np.concatenate(out), np.concatenate(along)


def _at(P: np.ndarray, s: np.ndarray, t: np.ndarray) -> np.ndarray:
    """The points at the positions t along the polyline P, whose vertices are at the positions s."""
    return np.column_stack([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])])


def _split_vertices(n: int, chains: list, split: set, used: np.ndarray | None = None) -> np.ndarray | None:
    """Mask of the vertices inside the chains ``split``, of the vertices ``used`` of n; None if there is none."""
    if not split:
        return None
    mask = np.zeros(n, bool)
    for i in split:
        mask[chains[i][1:-1]] = True
    return mask if used is None else mask[used]


def _crossing_segments(A: np.ndarray, B: np.ndarray) -> tuple:
    """The pairs (i, j) of segments, from A[i] to B[i], that cross; each pair in both orders."""
    segments = shapely.linestrings(np.stack([A, B], axis=1))
    # Segments that share an end cannot cross, and most segments with overlapping boxes are neighbors along an arc:
    # leaving these out before the test is much faster than a query with the predicate.
    i, j = shapely.STRtree(segments).query(segments)
    i, j = i[i < j], j[i < j]
    apart = ~np.logical_or.reduce([(P[i] == Q[j]).all(axis=1) for P in (A, B) for Q in (A, B)])
    i, j = i[apart], j[apart]
    cross = shapely.crosses(segments[i], segments[j])
    i, j = i[cross], j[cross]
    return np.concatenate([i, j]), np.concatenate([j, i])


def _crossing_arcs(X: np.ndarray, arcs: list) -> set:
    """The pairs of arcs, or an arc with itself, that have segments which cross."""
    A = np.concatenate([ids[:-1] for ids in arcs])
    B = np.concatenate([ids[1:] for ids in arcs])
    arc = np.repeat(np.arange(len(arcs)), [len(ids) - 1 for ids in arcs])
    i, j = _crossing_segments(X[A], X[B])
    return set(zip(arc[i].tolist(), arc[j].tolist(), strict=True))


def _turned_over(X: np.ndarray, arcs: list, chains: list, rings: list) -> set:
    """The arcs of the rings that run the other way around with the polylines ``chains`` than with the vertices of
    ``arcs``, or that enclose nothing with them: an area within the rounding of the coordinates. ``rings`` are lists of
    ``(arc, whether read forward)``."""
    rounding = np.finfo(float).eps * float(np.abs(X).max())

    def area(steps: list, points: list) -> tuple:
        P = np.concatenate([points[a][:-1] if forward else points[a][::-1][:-1] for a, forward in steps])
        P = P - P[0]
        length = np.linalg.norm(np.diff(P, axis=0, append=P[:1]), axis=1).sum()
        return 0.5 * float(np.sum(P[:-1, 0] * P[1:, 1] - P[1:, 0] * P[:-1, 1])), rounding * length

    before = [X[ids] for ids in arcs]
    out: set = set()
    for steps in rings:
        was, noise = area(steps, before)
        if abs(was) <= noise:
            continue
        now, noise = area(steps, chains)
        if not now * np.sign(was) > noise:
            out.update(a for a, _ in steps)
    return out


def _uncross(
    X: np.ndarray,
    arcs: list,
    rings: list,
    lengths: list,
    places: list,
    inner: list,
    crossed: set,
    outlines: Outlines,
    label: np.ndarray,
    obstacles: Obstacles | None,
) -> set:
    """Split the chords of the resampled arcs that cross each other or an obstacle, and those of a ring that the chords
    turn inside out; other chords stay.

    Arc ``i`` is the polyline ``X[arcs[i]]`` with its vertices at the positions ``lengths[i]``; ``places[i]`` holds the
    positions of its inner division points and ``inner[i]`` the points there. Both lists are changed in place.

    Chords can turn a ring over without crossing, as the three sides of a triangle on a sliver do. All chords of the
    arcs of such a ring are split (``rings``: per ring its arcs as ``(arc, whether read forward)``).

    A chord that is to be split is split at the middle of its stretch of the polyline, and both halves are tested again. After
    ``_HALVINGS`` rounds it takes over all vertices of its stretch instead, which makes it follow the polyline. A chord
    without a vertex of the polyline between its ends already does and is left as it is. Pairs of arcs in ``crossed``
    cross as polylines and are not split for each other. Returns the arcs that had a chord split.
    """
    # arcs that cross an obstacle as polylines: a finer resampling cannot help them
    stuck: set = set()
    if obstacles is not None:
        stuck = {i for i, ids in enumerate(arcs) if len(obstacles.hits(X[ids][:-1], X[ids][1:]))}
    halvings = 0
    done: set = set()
    while True:
        chains = [np.vstack([X[ids[:1]], mid, X[ids[-1:]]]) for ids, mid in zip(arcs, inner, strict=True)]
        A = np.concatenate([chain[:-1] for chain in chains])
        B = np.concatenate([chain[1:] for chain in chains])
        first = np.concatenate([[0], np.cumsum([len(chain) - 1 for chain in chains])])  # first segment of every arc
        arc = np.repeat(np.arange(len(arcs)), np.diff(first))
        i, j = _crossing_segments(A, B)
        new = [k for k, pair in enumerate(zip(arc[i].tolist(), arc[j].tolist(), strict=True)) if pair not in crossed]
        bad = set(i[new].tolist()) | set(j[new].tolist())
        if obstacles is not None:
            bad |= {int(k) for k in obstacles.hits(A, B) if int(arc[k]) not in stuck}
        for a in _turned_over(X, arcs, chains, rings):
            bad |= set(range(int(first[a]), int(first[a + 1])))
        split: dict = defaultdict(list)
        for k in sorted(bad):
            split[int(arc[k])].append(k - first[arc[k]])
        changed = False
        for a, chords in split.items():
            s, P = lengths[a], X[arcs[a]]
            stops = np.concatenate([[0.0], places[a], [s[-1]]])
            added: list = []
            for k in chords:
                low, high = stops[k], stops[k + 1]
                between = s[np.searchsorted(s, low, side="right") : np.searchsorted(s, high, side="left")]
                if len(between):
                    added.extend([0.5 * (low + high)] if halvings < _HALVINGS else between)
            if not added:
                continue
            t = np.union1d(places[a], added)
            if outlines.several:  # the two halves of a chord may pass over an outline that the chord did not
                t = outlines.refine(P, s, t, label[arcs[a][0]])
            points = _at(P, s, t)
            points[np.searchsorted(t, places[a])] = inner[a]  # the old points stay as they are
            places[a], inner[a], changed = t, points, True
            done.add(a)
        if not changed:
            return done
        halvings += 1


def _outlines(X: np.ndarray, used: np.ndarray, label: np.ndarray, obstacles: Obstacles | None) -> Outlines:
    """The points of a mesh (the vertices ``used`` of ``X``, with the label of their outline) and of the obstacles."""
    fixed = obstacles.ends[::2] if obstacles is not None else np.empty((0, 2))
    return Outlines(np.vstack([X[used], fixed]), np.concatenate([label[used], np.full(len(fixed), -1)]), used)


def joined_rings(map_: Map, snap_rel: float = 1e-7) -> tuple[np.ndarray, list]:
    """The rings of a map in the plane, with neighbors that touch without sharing points joined.

    :func:`carto_flow._map.join.join` with a tolerance of ``2 * snap_rel`` of the map extent; rings without area are
    dropped. Returns the points and the rings ``(region, polygon, point ids)``, exterior rings counterclockwise, holes
    clockwise.
    """
    used = map_.points[map_.ring_vertices]
    joined = join(map_, 2 * snap_rel * float(np.ptp(used, axis=0).max()))
    unique, inverse = np.unique(joined.ring_vertices, return_inverse=True)
    pos = joined.points[unique]
    region = joined.ring_region
    rings = []
    for r, ids in enumerate(np.split(inverse.ravel(), joined.ring_offsets[1:-1])):
        if len(ids) >= 3 and abs(signed_area(pos[ids])) > 0:
            rings.append((int(region[r]), int(joined.ring_polygon[r]), ids))
    return pos, rings


def coast_share(map_: Map) -> np.ndarray:
    """Share of the perimeter of each region of a map in the plane that is coast.

    Measured on the joined borders (:func:`joined_rings`): an edge is coast if no other ring uses it. The map is as in
    :func:`build_mesh`.
    """
    pos, rings = joined_rings(map_)
    use = _edge_counts(rings)
    coast, total = np.zeros(map_.n_regions), np.zeros(map_.n_regions)
    for region, _, ids in rings:
        ends = np.roll(ids, -1)
        length = np.linalg.norm(pos[ends] - pos[ids], axis=1)
        alone = np.array([use[(min(a, b), max(a, b))] == 1 for a, b in zip(ids, ends, strict=True)])
        total[region] += length.sum()
        coast[region] += length[alone].sum()
    return coast / np.where(total > 0, total, 1.0)


def build_mesh(
    map_: Map,
    spacing_rel: float = 1 / 20,
    min_ring_vertices: int = _MIN_RING_VERTICES,
    snap_rel: float = 1e-7,
    island_area: float = 0.0,
    obstacles: Obstacles | None = None,
    vanishing: np.ndarray | None = None,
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
    island_area : float
        A part that shares no border and is smaller than this area is an island: it is not meshed. The largest part
        of a region is always meshed. With 0, every part is meshed.
    obstacles : Obstacles, optional
        Fixed land; resampled chords that would cross it are split.
    vanishing : ndarray of bool, optional
        Regions that are to shrink away. Their input outline is no shape to keep: their rings do not refine an arc here.
        :func:`resample_arcs` refines them like any other ring, so that a ring that has become small keeps enough
        vertices to have an area.

    A chord that would pass over an outline not connected to its arc is divided further (:mod:`.sweep`), and so is one
    that would cross another chord or an obstacle (:func:`_uncross`), so that the mesh keeps them on the side that they
    are on in the input.
    """
    geometries = shapely.orient_polygons(view(map_))  # exterior counterclockwise, holes clockwise
    polygons = [(r, poly) for r, g in enumerate(geometries) for poly in shapely.get_parts(g)]  # per polygon of the map
    # 1. The rings of the map, with neighbors that touch without sharing points joined.
    pos, rings = joined_rings(map_, snap_rel)

    # 2. Islands: a part is an island if none of its edges is shared with another ring, it is not the largest part of
    # its region and its area is below island_area.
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
        if not shares[p] and p != largest[r] and poly.area < island_area:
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

    spacing = spacing_rel * np.sqrt(region_area.sum() / len(geometries))
    arc_spacing = _arc_spacing(pos, rings, arcs, spacing, min_ring_vertices, vanishing)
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
        ring_arcs.append((r, p, steps))

    # Resample each arc to its spacing: n equal pieces along the arc (at least 2, and 8 for a closed loop). If the
    # source has fewer vertices than that, its vertices are kept and its long segments divided. Straight chords
    # between the new vertices can cut a corner and cross another chord; those are split.
    node_ids = sorted(nodes)
    node_new = {v: k for k, v in enumerate(node_ids)}
    # pairs of arcs that already cross in the input, as where regions overlap: finer chords follow the input, so they
    # would cross as well
    crossed = _crossing_arcs(pos, arcs)
    # the outlines that a resampled arc must not pass over: those not connected to it, and the obstacles
    label = components(arcs, len(pos))
    outlines = _outlines(pos, np.unique(np.concatenate(arcs)), label, obstacles)
    lengths, places, inner = [], [], []
    for ai, a in enumerate(arcs):
        P = pos[a]
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        length = s[-1]
        n = max(int(np.ceil(length / max(arc_spacing[ai], 1e-12 * spacing))), 8 if a[0] == a[-1] else 2)
        if n >= len(a) - 1:  # coarse source: keep its vertices and divide the long segments
            mid, t = _divide(P, max(arc_spacing[ai], 1e-12 * spacing))
            mid, t = mid[1:-1], t[1:-1]
        else:
            t = np.linspace(0, length, n + 1)[1:-1]
            if outlines.several:
                t = outlines.refine(P, s, t, label[a[0]])
            mid = _at(P, s, t)
        lengths.append(s)
        places.append(t)
        inner.append(mid)
    split = _uncross(
        pos, arcs, [steps for *_, steps in ring_arcs], lengths, places, inner, crossed, outlines, label, obstacles
    )
    points = [pos[v] for v in node_ids]
    resampled = []
    for a, mid in zip(arcs, inner, strict=True):
        resampled.append(np.array([node_new[a[0]], *range(len(points), len(points) + len(mid)), node_new[a[-1]]]))
        points.extend(mid)
    X = np.array(points)
    # Rebuild each ring from the resampled arcs, reading an arc backward where the ring runs against it.
    new_rings = []
    for r, p, steps in ring_arcs:
        loop: list = []
        for ai, forward in steps:
            a = resampled[ai] if forward else resampled[ai][::-1]
            loop.extend(a[:-1])
        new_rings.append((r, p, np.array(loop)))
    mesh = _assemble(X, new_rings, len(geometries), len(keep), resampled, float(spacing), islands)
    mesh.split = _split_vertices(len(X), resampled, split)
    return mesh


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

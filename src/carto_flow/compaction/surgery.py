"""Changes of the mesh topology: neighbor exchanges and the retraction of thin arms.

Problem: tension shortens borders. A border between regions A and B that has two other regions (or water) C and D at
its ends can shrink to a point; if the solver kept shrinking it, the mesh would degenerate. A thin arm of a region
has two nearly parallel boundaries that tension pulls together, and it also degenerates. Both need a change in
which regions touch, which the solver cannot make by moving vertices.

Neighbor exchange (``exchange``). A short border between A and B has C at one end and D at the other. Before, the
border runs between C and D, with A on its left and B on its right. After, A and B no longer touch: C and D meet
across a new border that crosses the old one at its middle at a right angle, with A to its left and B to its right,

          C                      C
        A | B        becomes   A --- B     (the line between the two new vertices separates C from D)
          D                      D

The new border has length ``release_length`` (0.5 for a release length of 0.5). At the coast, C or D is water: a
stretch of open water then reaches in between A and B.

Thin-arm retraction (``retract``). The boundary of a region folds back at a tip. The part of the boundary near the tip
is replaced by a straight chord between two vertices at either side, and the sliver of land between the old boundary and
the chord goes to the neighbor on that side, or to water if there is none. If the two sides have different
neighbors, a new vertex at the middle of the chord is the junction of three phases.

Detection (``find_tips``) looks at the shape of every boundary, ``rings_valid`` checks that a change left valid,
non-overlapping polygons.

The operations edit a list of rings ``(region, part, vertex ids)`` and append new vertices to the lists of positions
and anchors. Each returns the vertices it touched, or None if it does not apply.
"""

from __future__ import annotations

from collections.abc import Collection

import numpy as np
import shapely

from .mesh import WATER, signed_area
from .problem import Problem


def _find_run(ring: list, run: list) -> int | None:
    """Start index in ring of the vertex sequence run, or None if ring does not contain run as consecutive vertices
    (the ring is closed, so the run may wrap around its end)."""
    if run[0] not in ring:
        return None
    start = ring.index(run[0])
    rotated = ring[start:] + ring[:start]
    return start if rotated[: len(run)] == list(run) else None


def _after_run(ring: list, run: list) -> list | None:
    """The vertices of ring that follow the sequence run, in ring order, or None if ring does not contain it.

    Example: ring [1, 2, 3, 4, 5, 6] and run [3, 4] give [5, 6, 1, 2].
    """
    start = _find_run(ring, run)
    if start is None:
        return None
    return (ring[start:] + ring[:start])[len(run) :]


def exchange(
    rings: list, positions: list, anchors: list, problem: Problem, X: np.ndarray, arc: int, offset: float
) -> set | None:
    """Neighbor exchange on a border: the two regions part, and the two phases at its ends (regions, or water and
    a region) become neighbors across a new border.

    ``arc`` is the border, ``offset`` half the length of the new border. Both new vertices lie on the perpendicular to
    the chord of the arc through the middle of the arc, one on each side of it, at distance ``offset``. The two parts of
    the arc start their rings with the new vertices (the old arc vertices are dropped), and the end parts get the new
    border inserted at their junction vertex. The new vertices are anchored where they are created, so they do not
    pull back toward the old border.
    """
    kind = problem.kind[arc]
    assert kind is not None  # noqa: S101
    left, right, k, m = kind
    ids = [int(v) for v in problem.mesh.arcs[arc]]
    first, last = ids[0], ids[-1]
    P = X[ids]
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    # new vertices: the point at half of the arc length, shifted by +-offset along the normal of the chord
    middle = np.array([np.interp(s[-1] / 2, s, P[:, 0]), np.interp(s[-1] / 2, s, P[:, 1])])
    t = X[last] - X[first]
    t = t / max(np.linalg.norm(t), 1e-300)
    normal = np.array([-t[1], t[0]])  # into the left part
    m1, m2 = len(positions), len(positions) + 1
    new = []
    for region, part, ring in rings:
        ring = list(ring)
        if part in (left, right):
            # a part that loses the border: its ring starts at the new vertex on its side, then continues after the arc
            rest = _after_run(ring, ids if part == left else ids[::-1])
            if rest is None:
                return None
            ring = [m1 if part == left else m2, *rest]
        # the parts at the two ends meet across the new border m1-m2 (ring directions differ at the two ends)
        if part == k and first in ring:
            i = ring.index(first)
            ring[i : i + 1] = [m2, m1]
        if part == m and last in ring:
            i = ring.index(last)
            ring[i : i + 1] = [m1, m2]
        new.append((region, part, ring))
    rings[:] = new
    for p in (middle + offset * normal, middle - offset * normal):  # new vertices are anchored where they appear
        positions.append(p)
        anchors.append(p)
    return set(ids)


def retract(
    rings: list,
    positions: list,
    anchors: list,
    problem: Problem,
    X: np.ndarray,
    ring_index: int,
    tip: int,
    forward: list,
    backward: list,
) -> set | None:
    """Retract an arm of a part at its tip. Ring ``ring_index`` runs ... backward[-1] .. tip .. forward[-1] ...; the
    stretch between the two ends goes to the neighbors. With one neighbor on both sides the tip is cut off by a
    chord. At a junction of two neighbors a new vertex at the middle of the chord ends a new border between them.

    ``tip`` is the vertex of the tip, ``forward`` and ``backward`` the vertices from the tip along the ring in the two
    directions (each starting with the tip); the last vertex of each is where the chord is attached. Example: if the
    tip is vertex 10 and ``forward`` is [10, 11, 12] and ``backward`` is [10, 9, 8], the vertices 9, 10 and 11 are
    removed from the ring of the region (the ring then runs ... 8, 12 ...). If one neighbor lies on both sides of the
    arm, its ring also runs 12, 8 in place of 12, 11, 10, 9, 8: it gains the area of the arm. If two different
    neighbors lie on the two sides, the tip vertex stays as the end of their common border, which runs from a new
    vertex at the middle of the chord to the tip, and each takes the arm area on its side.

    Returns None if water lies on both sides of the arm (a peninsula: there is nobody to give the area to) or if the
    rings do not contain the expected runs of vertices.
    """
    ring = rings[ring_index][2]
    owner = problem.owner
    ahead = owner.get((forward[1], forward[0]), WATER)
    behind = owner.get((backward[0], backward[1]), WATER)
    start, end = backward[-1], forward[-1]
    stretch = list(backward[::-1]) + list(forward[1:])
    # ahead and behind: what lies on the other side of the boundary just after and just before the tip (a part or WATER)
    rest = _after_run(list(ring), stretch)
    if rest is None or (ahead == behind == WATER):
        return None
    new_junction = None if ahead == behind else len(positions)
    own = [start, end, *rest] if new_junction is None else [start, new_junction, end, *rest]
    out = []
    for k, (region, p, other) in enumerate(rings):
        other = list(other)
        if k == ring_index:
            other = own
        elif ahead == behind and p == ahead:
            tail = _after_run(other, stretch[::-1])
            if tail is None:
                return None
            other = [end, start, *tail]
        elif ahead != behind and p == ahead:
            tail = _after_run(other, list(forward[::-1]))
            if tail is None:
                return None
            other = [end, new_junction, tip, *tail]
        elif ahead != behind and p == behind:
            tail = _after_run(other, list(backward))
            if tail is None:
                return None
            other = [tip, new_junction, start, *tail]
        out.append((region, p, other))
    rings[:] = out
    if new_junction is not None:
        middle = 0.5 * (X[start] + X[end])
        positions.append(middle)
        anchors.append(middle)
        anchors[tip] = np.asarray(X[tip]).copy()  # the old tip no longer pulls back toward the arm
    return set(stretch)


def retraction_parts(problem: Problem, part: int, forward: list, backward: list) -> set:
    """The parts changed by :func:`retract`: the part of the arm and the parts (not water) on the two sides of it. The
    engine tests that these remain valid polygons."""
    owner = problem.owner
    sides = (owner.get((forward[1], forward[0]), WATER), owner.get((backward[0], backward[1]), WATER))
    return {part} | {p for p in sides if p != WATER}


def find_tips(problem: Problem, X: np.ndarray, threshold: float = 0.7, reach: float = 0.5) -> list:
    """Tips of thin arms: vertices where the boundary of a part folds back.

    With p(s) the point at boundary length s and l = reach * sqrt(target area), the ratio |p(s + l) - p(s - l)| / l
    is small at the tip of an arm narrower than the ratio times l, and about 1.7 at a corner of 120 degrees. Three
    lengths l are tried. Returns (ring index, tip vertex, forward vertices, backward vertices, junctions at which the
    walks stopped).

    The ratio compares the straight distance between two boundary points a length l ahead and behind with l. On a
    straight boundary it is 1. At a corner of 120 degrees it is 2 sin(60 degrees) = 1.73. At the tip of an arm of width
    w it is about w / l, because the points l ahead and behind lie on the two sides of the arm. Example: for a region of
    area 10,000 (sqrt = 100) and l = 50, a tip where the ratio is below 0.7 has an arm narrower than 35 units. A vertex
    is a tip if its ratio is below ``threshold`` and the smallest within a distance of l / 2 along the boundary. Only
    counterclockwise (exterior) rings of parts that share a border with a neighbor are examined. A tip near a junction
    (within l / 4) moves to the junction, and a tip on a vertex where more than three phases meet is skipped.
    From the tip the boundary is followed in both directions for half of l, stopping at a junction: ``forward`` and
    ``backward`` are the vertices walked, and the stop is the junction reached (None if there is none).
    """
    mesh = problem.mesh
    degree = {v: len(phases) for v, phases in problem.phases.items()}  # number of phases around a vertex
    with_neighbor = set(problem.ep[problem.shared])
    out = []
    for ri, (region, part, ids) in enumerate(mesh.rings):
        if part not in with_neighbor:
            continue
        P = X[ids]
        if signed_area(P) <= 0:
            continue
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1))])
        perimeter = s[-1]
        closed = np.vstack([P, P[:1]])
        n = len(ids)
        found: set = set()
        for length in reach * np.sqrt(problem.Tr[region]) * np.array([1.0, 0.7, 0.5]):
            if perimeter < 4 * length:
                continue
            ahead, behind = (np.mod(s[:-1] + d, perimeter) for d in (length, -length))
            chord = np.hypot(*(np.interp(ahead, s, closed[:, c]) - np.interp(behind, s, closed[:, c]) for c in (0, 1)))
            ratio = chord / length
            for i in np.where(ratio < threshold)[0]:
                away = np.abs(((s[:-1] - s[i] + perimeter / 2) % perimeter) - perimeter / 2)
                if ratio[i] > ratio[away < length / 2].min():
                    continue  # not a local minimum
                junctions = [k for k in np.where(away < length / 4)[0] if degree[ids[k]] >= 3]
                if junctions:
                    i = min(junctions, key=lambda k: away[k])
                tip = int(ids[i])
                if degree[tip] > 3:
                    continue
                walks, stops = ([tip], [tip]), []
                for walk, direction in zip(
                    walks, (1, -1), strict=False
                ):  # half a length each way, stopping before a junction
                    k, stop = i, None
                    travelled = np.float64(0.0)
                    while True:
                        k2 = (k + direction) % n
                        travelled += np.linalg.norm(X[ids[k2]] - X[ids[k]])
                        if degree[ids[k2]] >= 3:
                            stop = int(ids[k2])
                            break
                        if travelled > length / 2 or len(walk) > n // 3:
                            break
                        walk.append(int(ids[k2]))
                        k = k2
                    stops.append(stop)
                if tip not in found:
                    found.add(tip)
                    out.append((ri, tip, walks[0], walks[1], stops))
    return out


def rings_valid(rings: list, X: np.ndarray, parts: Collection) -> bool:
    """Whether the polygons of ``parts`` are valid and do not overlap each other.

    Each part must have exactly one exterior ring; overlaps below 1e-9 of the mean part area are ignored. The engine
    uses it to reject a topology change that would produce an invalid mesh.
    """
    polygons: dict = {}
    for _, part, ids in rings:
        if part not in parts:
            continue
        if len(ids) < 3:
            return False
        polygons.setdefault(part, []).append(X[ids])
    geoms = []
    for loops in polygons.values():
        exterior = [c for c in loops if signed_area(c) > 0]
        if len(exterior) != 1:
            return False
        g = shapely.Polygon(exterior[0], [c for c in loops if signed_area(c) <= 0])
        if not g.is_valid:
            return False
        geoms.append(g)
    g = np.asarray(geoms, dtype=object)
    i, j = shapely.STRtree(g).query(g, predicate="intersects")
    i, j = i[i < j], j[i < j]
    if len(i) == 0:
        return True
    return bool(np.all(shapely.area(shapely.intersection(g[i], g[j])) <= 1e-9 * np.mean(shapely.area(g))))

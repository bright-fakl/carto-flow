"""Changes of the mesh topology: neighbor exchanges and the retraction of thin arms.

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
    """Start index in ring of the vertex sequence run."""
    if run[0] not in ring:
        return None
    start = ring.index(run[0])
    rotated = ring[start:] + ring[:start]
    return start if rotated[: len(run)] == list(run) else None


def _after_run(ring: list, run: list) -> list | None:
    """The vertices of ring that follow the sequence run, or None if ring does not contain it."""
    start = _find_run(ring, run)
    if start is None:
        return None
    return (ring[start:] + ring[:start])[len(run) :]


def exchange(
    rings: list, positions: list, anchors: list, problem: Problem, X: np.ndarray, arc: int, offset: float
) -> set | None:
    """Neighbor exchange on a border: the two regions part, and the two phases at its ends (regions, or water and
    a region) become neighbors across a new border."""
    kind = problem.kind[arc]
    assert kind is not None  # noqa: S101
    left, right, k, m = kind
    ids = [int(v) for v in problem.mesh.arcs[arc]]
    first, last = ids[0], ids[-1]
    P = X[ids]
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    middle = np.array([np.interp(s[-1] / 2, s, P[:, 0]), np.interp(s[-1] / 2, s, P[:, 1])])
    t = X[last] - X[first]
    t = t / max(np.linalg.norm(t), 1e-300)
    normal = np.array([-t[1], t[0]])  # into the left part
    m1, m2 = len(positions), len(positions) + 1
    new = []
    for region, part, ring in rings:
        ring = list(ring)
        if part in (left, right):
            rest = _after_run(ring, ids if part == left else ids[::-1])
            if rest is None:
                return None
            ring = [m1 if part == left else m2, *rest]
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
    chord. At a junction of two neighbors a new vertex at the middle of the chord ends a new border between them."""
    ring = rings[ring_index][2]
    owner = problem.owner
    ahead = owner.get((forward[1], forward[0]), WATER)
    behind = owner.get((backward[0], backward[1]), WATER)
    start, end = backward[-1], forward[-1]
    stretch = list(backward[::-1]) + list(forward[1:])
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
    """The parts changed by :func:`retract`."""
    owner = problem.owner
    sides = (owner.get((forward[1], forward[0]), WATER), owner.get((backward[0], backward[1]), WATER))
    return {part} | {p for p in sides if p != WATER}


def find_tips(problem: Problem, X: np.ndarray, threshold: float = 0.7, reach: float = 0.5) -> list:
    """Tips of thin arms: vertices where the boundary of a part folds back.

    With p(s) the point at boundary length s and l = reach * sqrt(target area), the ratio |p(s + l) - p(s - l)| / l
    is small at the tip of an arm narrower than the ratio times l, and about 1.7 at a corner of 120 degrees. Three
    lengths l are tried. Returns (ring index, tip vertex, forward vertices, backward vertices, junctions at which the
    walks stopped).
    """
    mesh = problem.mesh
    degree = {v: len(phases) for v, phases in problem.phases.items()}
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
    """Whether the polygons of ``parts`` are valid and do not overlap each other."""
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

"""Merging the parts of one region that touch (``compact_coverage(..., merge_parts=True)``).

Problem: a region of several polygons keeps them apart while each one is rounded. Like two soap bubbles of the same
gas, two parts of one region that touch can become one: the water between them has no border to hold.

Two parts *touch* where their coasts are closer than the contact distance (:class:`Contact`): a fraction of the square
root of the target area of the region, or a fixed distance. The default fraction is the width at which the arm of a
region counts as collapsed at the default release, so that a merge is the reverse of a zip, which removes land that
narrow. How much coast a merge removes follows ``release``, whatever the contact distance.

Detached parts below the floor (:func:`~.engine.part_floor`) are not meshed. Before the compaction, those close to the other land of their region stop being
parts, and the remaining ones that are close to each other are joined (:func:`start_islands`); during it, one that comes
close to the land of its region stops being a part (:func:`touching_islands`). Both need water between the two.

A merge removes a stretch of coast from each of the two rings and joins the four ends by two edges, so that the two rings
become one. The stretches are followed from the closest points to both sides together, so that their ends face each
other: over the run where the ends stay closer than a collapsed arm is wide, and over ``NEW_BORDER`` release
lengths, the length of the border that a neighbor exchange creates, where both coasts go on that far. No vertex moves and none is added, so the positions
and anchors of the vertices that remain are those they had. The merged part belongs to the landmasses of both parts,
which become one.

A detached part that is not meshed (an island) has no ring to join. It touches when the land of its region comes
that close to where the island would be placed; it is then removed from the islands, and the area that it held goes to
the meshed parts of the region.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from numbers import Real
from typing import Any

import numpy as np
import shapely
import shapely.affinity

from .mesh import Mesh, signed_area
from .obstacles import Obstacles

# the contact distance of ``merge_parts=True``, as a fraction of the square root of a target area
DEFAULT_CONTACT = 0.025
_DISTANCE = re.compile(r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(km|m)\s*")


@dataclass(frozen=True)
class Contact:
    """The distance below which two parts of a region touch: a ``fraction`` of the square root of the target area of the
    region, or the same ``distance`` for all regions."""

    fraction: float | None = None
    distance: float | None = None  # in meters as parsed; the engine takes it in the units of its plane

    def widths(self, targets: np.ndarray) -> np.ndarray:
        """The contact distance of every region."""
        if self.distance is not None:
            return np.full(len(targets), self.distance)
        assert self.fraction is not None  # noqa: S101
        return self.fraction * np.sqrt(targets)


def parse_contact(value: Any) -> Contact | None:
    """The contact distance that the argument ``merge_parts`` of ``compact_coverage`` asks for; None for no merging."""
    if isinstance(value, bool | np.bool_):
        return Contact(fraction=DEFAULT_CONTACT) if value else None
    if isinstance(value, str):
        match = _DISTANCE.fullmatch(value)
        distance = float(match[1]) * (1000 if match[2] == "km" else 1) if match else 0.0
        if not 0 < distance < np.inf:
            raise ValueError(
                f'merge_parts={value!r} is not a distance: give a positive number with the unit "km" or "m", '
                'such as "10 km"'
            )
        return Contact(distance=distance)
    if not isinstance(value, Real):
        raise TypeError(f'merge_parts must be True, False, a number or a text such as "10 km", got {value!r}')
    value = float(value)
    if not 0 < value < 1:
        raise ValueError(
            f"merge_parts={value!r}: a number is a fraction of the square root of a region's target area and must be "
            'greater than 0 and less than 1; for a distance give it with its unit, such as "10 km"'
        )
    return Contact(fraction=float(value))


def _over_water(islands: np.ndarray, land: np.ndarray, others: tuple, width: float) -> np.ndarray:
    """Whether each island is within ``width`` of one of the polygons ``land`` with only water between them: the shortest
    line between the two runs over none of the other land ``others``, its polygons and a spatial index of them."""
    out = np.zeros(len(islands), bool)
    if not len(islands) or not len(land):
        return out
    i, j = shapely.STRtree(land).query(islands, predicate="dwithin", distance=width)
    lines = shapely.shortest_line(islands[i], land[j])
    polygons, tree = others
    line, other = tree.query(lines, predicate="intersects")
    over = shapely.length(shapely.intersection(lines[line], polygons[other])) > 0  # not where it only touches
    clear = np.ones(len(i), bool)
    clear[line[over]] = False
    out[i[clear]] = True
    return out


def _bridge(first: Any, second: Any, width: float, length: float) -> list:
    """The bridges to try between two islands, the widest first.

    Each holds a band of the width ``width`` along the shortest line between the two. The first also fills what a merge
    of large parts would add: a stretch of at least ``length`` is taken from each coast, along the run where the two face
    each other, and the four ends are joined (:func:`join_rings`).
    """
    band = shapely.buffer(shapely.shortest_line(first, second), width / 2)
    outlines = shapely.segmentize(shapely.get_exterior_ring(shapely.orient_polygons([first, second])), width)
    points = [shapely.get_coordinates(ring)[:-1] for ring in outlines]
    n = len(points[0])
    X = np.vstack(points)
    rings = [(0, 0, list(range(n))), (0, 1, list(range(n, len(X))))]
    # the contact: the nearest vertex of one outline to an edge of the other
    nearest = []
    for own, other in ((0, 1), (1, 0)):
        ids = rings[other][2]
        edges = list(zip(ids, ids[1:] + ids[:1], strict=True))
        lines = shapely.linestrings(X[np.array(edges)])
        i, j = shapely.STRtree(lines).query_nearest(shapely.points(points[own]), all_matches=False)
        distance = shapely.distance(shapely.points(points[own][i]), lines[j])
        k = int(np.argmin(distance))
        nearest.append((float(distance[k]), rings[own][2][int(i[k])], edges[int(j[k])]))
    _, vertex, edge = min(nearest)
    joined = join_rings(rings, index_rings(rings), X, vertex, edge, width, length, True)
    if joined is None:
        return [band]
    stretches = shapely.make_valid(shapely.Polygon(X[joined[3][0] + joined[3][1]]))
    filled = shapely.union_all([band, *[p for p in shapely.get_parts(stretches) if p.geom_type == "Polygon"]])
    return [filled, band]


def start_islands(
    geometries: list,
    widths: np.ndarray,
    collapsed: np.ndarray,
    lengths: np.ndarray,
    skip: np.ndarray,
    obstacles: Obstacles | None,
    floor_area: float,
) -> tuple[list | None, list]:
    """What happens to the islands of the input before the compaction, for merging parts.

    The islands are those of :func:`~.mesh.build_mesh`: detached parts below ``floor_area``, never a region's largest.
    First, those within the contact distance ``widths`` of the other parts of their region, with only water between,
    are absorbed. Then the remaining ones of one region within that distance of each other are bridged (:func:`_bridge`,
    at least ``collapsed`` wide), from the nearest pair on and only where the two are not yet connected, so that a chain
    of islands stays a chain. A bridge is made only if it meets no other land: no other region, no other part of its own
    region that is not being joined (an absorbed island included), no bridge of another region and no obstacle. The
    regions marked ``skip`` are left as they are.

    Returns (geometries with the bridged islands as one polygon each, or None if there is no bridge, and the absorbed
    islands as ``(region, polygon)``).
    """
    polygons, region = shapely.get_parts(np.asarray(geometries, dtype=object), return_index=True)
    area = shapely.area(polygons)
    largest = np.zeros(len(geometries))
    np.maximum.at(largest, region, area)
    island = (area < floor_area) & (area < largest[region]) & (area > 0)
    tree = shapely.STRtree(polygons)
    i, j = tree.query(polygons, predicate="intersects")
    attached = i[(i != j) & ~(island[j] & (region[i] == region[j]))]  # touches land that is not an island of its own
    island[attached] = False
    island &= ~skip[region]
    fixed = [] if obstacles is None else list(obstacles.polygons)
    everything = np.array([*polygons, *fixed], dtype=object)
    owner = np.concatenate([region, np.full(len(fixed), -1)])
    absorbed: list = []
    bridges: list = []  # (region, polygon)
    out = list(geometries)
    for r in np.unique(region[island]):
        own = np.flatnonzero(island & (region == r))
        others = everything[owner != r]
        near = _over_water(
            polygons[own], polygons[(region == r) & ~island], (others, shapely.STRtree(others)), widths[r]
        )
        absorbed += [(int(r), p) for p in polygons[own[near]]]
        parts = polygons[own[~near]]
        if len(parts) < 2:
            continue
        a, b = shapely.STRtree(parts).query(parts, predicate="dwithin", distance=widths[r])
        a, b = a[a < b], b[a < b]
        rest = [*polygons[(region == r) & ~island], *polygons[own[near]], *others, *(p for _, p in bridges)]
        blocking = shapely.STRtree(rest)
        group = np.arange(len(parts))
        made = []
        for k in np.lexsort((b, a, shapely.distance(parts[a], parts[b]))):
            if group[a[k]] == group[b[k]]:
                continue
            for bridge in _bridge(parts[a[k]], parts[b[k]], collapsed[r], lengths[r]):
                if not len(blocking.query(bridge, predicate="intersects")):
                    group[group == group[b[k]]] = group[a[k]]
                    made.append(bridge)
                    break
        if not made:
            continue
        bridges += [(r, p) for p in made]
        # an island that a bridge passes over is part of what it connects
        under = np.unique(shapely.STRtree(parts).query(np.array(made, dtype=object), predicate="intersects")[1])
        joined = shapely.union_all([*parts[under], *made])
        kept = [*polygons[(region == r) & ~island], *polygons[own[near]], *np.delete(parts, under)]
        kept += list(shapely.get_parts(joined))
        out[r] = shapely.MultiPolygon(kept) if len(kept) > 1 else kept[0]
    return (out if bridges else None), absorbed


def wide_enough(X: np.ndarray, removed: tuple, width: float) -> bool:
    """Whether the two new edges of a merge stay at least ``width`` apart: a narrower neck would be a collapsed arm."""
    a, b = removed
    first, second = shapely.linestrings(np.array([[X[a[0]], X[b[-1]]], [X[b[0]], X[a[-1]]]]))
    return bool(shapely.distance(first, second) >= width * (1 - 1e-9))


def find_contacts(mesh: Mesh, owner: dict, X: np.ndarray, widths: np.ndarray) -> list:
    """The places where two parts of one region touch, the closest first.

    ``owner`` maps every directed ring edge to its part, ``widths`` holds the contact width of every region. Two
    points touch only if the straight line between them crosses no outline. Returns ``(distance / width, vertex of one
    part, directed coast edge of the other)`` for every coast vertex and other part that it touches, with the closest
    edge of that part.
    """
    count = np.bincount(mesh.part_region, minlength=mesh.n_regions)
    coast: dict = {}  # region -> directed coast edges (a, b, part)
    for (a, b), part in owner.items():
        region = int(mesh.part_region[part])
        if count[region] > 1 and (b, a) not in owner:
            coast.setdefault(region, []).append((int(a), int(b), int(part)))
    if not coast:
        return []
    ring_edges = np.array(list(owner))
    outlines = (ring_edges, shapely.STRtree(shapely.linestrings(X[ring_edges])))
    found = []
    for region, edges in sorted(coast.items()):
        a, b, part = np.array(sorted(edges)).T
        lines = shapely.linestrings(np.stack([X[a], X[b]], axis=1))
        points = shapely.points(X[a])  # every coast vertex starts one coast edge of its part
        i, j = shapely.STRtree(lines).query(points, predicate="dwithin", distance=widths[region])
        other = part[i] != part[j]
        i, j = i[other], j[other]
        distance = shapely.distance(points[i], lines[j]) / widths[region]
        seen: set = set()
        shortest = shapely.shortest_line(points[i], lines[j])
        clear = ~_blocked(outlines, shortest, np.column_stack([a[i], a[j], b[j]]))
        for k in np.lexsort((j, i, distance)):
            pair = (int(a[i[k]]), int(part[j[k]]))
            if clear[k] and pair not in seen:
                seen.add(pair)
                found.append((float(distance[k]), int(a[i[k]]), (int(a[j[k]]), int(b[j[k]]))))
    return sorted(found)


def _walk(ring: list, other: list, i: int, j: int, step: int, X: np.ndarray, rules: tuple) -> tuple:
    """Follow the two coasts of a contact from the vertex pair ``ring[i]``, ``other[j]`` to one of its ends.

    On ``ring`` the walk goes in the direction ``step`` and on ``other`` against it, as the two rings run opposite ways
    where they face each other. Each move advances the walk on one ring or both, whichever gives the shortest edge
    between the two ends; a move on one ring alone is made only if that edge stays shorter than ``width``. It goes on until it has covered ``length`` on one of the coasts and then, if ``run``, while
    that edge is shorter than ``width``. ``rules`` are ``(can, width, length, run)``, where ``can(ring, index, step)``
    tells whether the walk may leave a vertex. Returns the number of edges taken on each ring.
    """
    can, width, length, run = rules
    n, m = len(ring), len(other)
    taken = [0, 0]
    along = [0.0, 0.0]
    while True:
        here, there = (i + step * taken[0]) % n, (j - step * taken[1]) % m
        moves = []
        can_ring = taken[0] < n // 2 - 1 and can(ring, here, step)
        can_other = taken[1] < m // 2 - 1 and can(other, there, -step)
        for on_ring, on_other in ((1, 0), (0, 1), (1, 1)):
            if (on_ring and not can_ring) or (on_other and not can_other):
                continue
            a, b = ring[(here + step * on_ring) % n], other[(there - step * on_other) % m]
            chord = float(np.linalg.norm(X[a] - X[b]))
            # a walk along one coast alone stays within the contact: it must not run away from the other coast
            if a != b and ((on_ring and on_other) or chord < width):
                moves.append((chord, on_ring, on_other, a, b))
        if not moves:
            return tuple(taken)
        chord, on_ring, on_other, a, b = min(moves)
        if max(along) >= length and not (run and chord < width):
            return tuple(taken)
        along[0] += float(np.linalg.norm(X[a] - X[ring[here]]))
        along[1] += float(np.linalg.norm(X[b] - X[other[there]]))
        taken[0] += on_ring
        taken[1] += on_other


def _split(ring: list, start: int, m: int) -> tuple[list, list]:
    """The stretch of ``m`` edges from position ``start`` of a ring, and the rest of the ring from its end round to its
    start."""
    ids = ring[start % len(ring) :] + ring[: start % len(ring)]
    return ids[: m + 1], ids[m:] + ids[:1]


def index_rings(rings: list) -> tuple[dict, set]:
    """The rings that use each vertex, and the directed edges of all rings."""
    users: dict = {}
    directed: set = set()
    for k, (_, _, ids) in enumerate(rings):
        for a, b in zip(ids, ids[1:] + ids[:1], strict=True):
            users.setdefault(a, set()).add(k)
            directed.add((a, b))
    return users, directed


def join_rings(
    rings: list, index: tuple, X: np.ndarray, vertex: int, edge: tuple, width: float, length: float, run: bool
) -> tuple | None:
    """The rings with the two parts that touch at ``vertex`` and ``edge`` joined.

    ``rings`` are ``(region, part, vertex ids)`` lists and ``index`` their :func:`index_rings`, ``length`` the least length of the coast removed from each ring,
    and ``run`` whether the whole run that touches is removed. Returns (rings, the part that remains, the part that is
    gone, vertices of the two removed stretches in order), or None if the contact is no longer there or no stretches can
    be removed.
    """
    users, directed = index
    with_edge = [k for k in users.get(edge[0], ()) if _has_edge(rings[k][2], edge)]
    if len(with_edge) != 1 or edge[::-1] in directed:
        return None
    j = with_edge[0]
    for i in sorted(users.get(vertex, ())):
        if rings[i][1] == rings[j][1] or rings[i][0] != rings[j][0]:
            continue
        first, second = rings[i][2], rings[j][2]
        # the end of the edge that is nearer to the vertex, or the vertex itself if the two rings share it
        near = vertex if vertex in second else min(edge, key=lambda v: float(np.linalg.norm(X[v] - X[vertex])))
        at, to = first.index(vertex), second.index(near)

        def can(ids: list, k: int, step: int, pair: tuple = (i, j), start: tuple = (vertex, near)) -> bool:
            here, there = ids[k], ids[(k + step) % len(ids)]
            coast = ((here, there) if step > 0 else (there, here))[::-1] not in directed
            # a start vertex may stay an end of a stretch; all others are removed when the walk leaves them
            return coast and (here in start or users[here] <= set(pair))

        rules = (can, width, 0.5 * length, run)
        ahead = _walk(first, second, at, to, 1, X, rules)
        behind = _walk(first, second, at, to, -1, X, rules)
        a, kept_a = _split(first, at - behind[0], behind[0] + ahead[0])
        b, kept_b = _split(second, to - ahead[1], ahead[1] + behind[1])
        ring = kept_a + kept_b
        if len(a) < 2 or len(b) < 2 or len(ring) < 3 or len(set(ring)) != len(ring):
            continue
        if not all(users[v] <= {i, j} for v in a[1:-1] + b[1:-1]):
            continue
        # a part with a hole keeps its number; of two outer rings, the larger one
        area_a, area_b = signed_area(X[first]), signed_area(X[second])
        if area_a < 0 and area_b < 0:
            return None
        i_stays = area_a < 0 or (area_b >= 0 and area_a >= area_b)
        stays, gone = (i, j) if i_stays else (j, i)
        part, lost = rings[stays][1], rings[gone][1]
        out = []
        for k, (region, p, ids) in enumerate(rings):
            if k == stays:
                out.append((region, part, ring))
            elif k != gone:
                out.append((region, part if p == lost else p, ids))
        return out, part, lost, (a, b)
    return None


def _has_edge(ids: list, edge: tuple) -> bool:
    """Whether the ring runs from the first vertex of the edge to the second."""
    return edge[0] in ids and ids[(ids.index(edge[0]) + 1) % len(ids)] == edge[1]


def outline_edges(rings: list, X: np.ndarray) -> tuple[np.ndarray, shapely.STRtree]:
    """The ends of all ring edges and a spatial index of the edges."""
    ends = np.concatenate([np.column_stack([ids, ids[1:] + ids[:1]]) for *_, ids in rings])
    return ends, shapely.STRtree(shapely.linestrings(X[ends]))


def _blocked(outlines: tuple, lines: np.ndarray, own: np.ndarray) -> np.ndarray:
    """Whether each line meets an outline, apart from the edges at its own vertices ``own`` (one row per line)."""
    ends, tree = outlines
    line, edge = tree.query(lines, predicate="intersects")
    other = ~(ends[edge][:, :, None] == own[line][:, None, :]).any(axis=(1, 2))
    out = np.zeros(len(lines), bool)
    out[line[other]] = True
    return out


def water_between(outlines: tuple, X: np.ndarray, removed: tuple, obstacles: Obstacles | None) -> bool:
    """Whether the two new edges and the area that they add to the land cross or cover no other outline.

    ``outlines`` are the :func:`outline_edges` of the rings, ``removed`` the two stretches that the merge removes.
    """
    a, b = removed
    chords = shapely.linestrings(np.array([[X[a[0]], X[b[-1]]], [X[b[0]], X[a[-1]]]]))
    # the edges of the removed stretches are gone, so a new edge may run along them
    removed_vertices = np.array([v for ids in (a, b) for v in ids[1:-1]], int)
    ends, tree = outlines
    line, edge = tree.query(chords, predicate="intersects")
    own = np.array([[a[0], b[-1]], [b[0], a[-1]]])
    at_end = (ends[edge][:, :, None] == own[line][:, None, :]).any(axis=(1, 2))
    if not np.all(at_end | np.isin(ends[edge], removed_vertices).any(axis=1)):
        return False
    if obstacles is not None and len(obstacles.hits(X[[a[0], b[0]]], X[[b[-1], a[-1]]])):
        return False
    filled = shapely.make_valid(shapely.Polygon(X[a + b]))
    outside = np.setdiff1d(ends[:, 0], a + b)
    points = X[outside] if obstacles is None else np.vstack([X[outside], obstacles.ends])
    return not shapely.contains_xy(filled, points[:, 0], points[:, 1]).any()


def touching_islands(
    mesh: Mesh, X: np.ndarray, anchor: np.ndarray, widths: np.ndarray, obstacles: Obstacles | None
) -> tuple[list, list]:
    """Split the islands of the mesh into those that touch the land of their region, with only water between, and the
    others.

    An island is taken where it would be placed: moved like the mesh vertex whose original position is nearest to it.
    Returns (touching, others), both lists of ``(region, polygon)``.
    """
    if not mesh.islands:
        return [], []
    loops: dict = {}
    for region, part, ids in mesh.rings:
        loops.setdefault((region, part), []).append(X[ids])
    land = [
        (region, shapely.Polygon(outer, [c for c in rings if signed_area(c) <= 0]))
        for (region, _), rings in loops.items()
        for outer in rings
        if signed_area(outer) > 0
    ]
    placed = []
    for _, polygon in mesh.islands:
        c = np.asarray(polygon.representative_point().coords)[0]
        v = int(np.argmin(np.sum((anchor - c) ** 2, axis=1)))
        placed.append(shapely.affinity.translate(polygon, *(X[v] - anchor[v])))
    fixed = [] if obstacles is None else list(obstacles.polygons)
    # a small ring of a part can have turned inside out, which leaves a polygon that GEOS cannot intersect
    everything = shapely.make_valid(np.array([*(p for _, p in land), *placed, *fixed], dtype=object))
    owner = np.array([*(r for r, _ in land), *(r for r, _ in mesh.islands), *([-1] * len(fixed))])
    islands = np.array(placed, dtype=object)
    of_island = owner[len(land) : len(land) + len(placed)]
    near = np.zeros(len(islands), bool)
    for r in np.unique(of_island):
        index = np.flatnonzero(of_island == r)
        others = everything[owner != r]
        own = everything[: len(land)][owner[: len(land)] == r]
        near[index] = _over_water(islands[index], own, (others, shapely.STRtree(others)), widths[r])
    touching = [island for island, n in zip(mesh.islands, near, strict=True) if n]
    return touching, [island for island, n in zip(mesh.islands, near, strict=True) if not n]

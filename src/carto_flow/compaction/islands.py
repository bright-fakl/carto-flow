"""Polygons of a mesh, with the islands placed back.

Problem: the mesh holds the main parts of the regions. Small detached parts (islands) are not in it: they would need
their own fine rings and tension would shrink them. They are added back after the minimization, with their shape
unchanged, near where the mesh moved the land they belong to.

Steps of :func:`assemble`:

1. Build one polygon per ring group from the final vertex positions (the exterior ring and its holes).
2. Place each island (``_place_islands``): shift it by the displacement of the mesh vertex whose original position is
   nearest to the island, then, if it is too close to other land, move it to the nearest position that keeps a gap.
3. Join the polygons of a region into one geometry; repair it if it is invalid.

The gap: ``gap_rel * sqrt(mean region area)`` (default 0.02, so 2 km for a mean area of 10,000 km2). An island keeps
this gap from other regions and from other islands, or the smaller gap it had in the input. To its own region it keeps
only a twentieth of the gap, so that it may stay near its own mainland without touching it.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import shapely
import shapely.affinity

from .mesh import Mesh, polygon_parts, signed_area
from .obstacles import Obstacles


def assemble(
    mesh: Mesh,
    X: np.ndarray,
    anchor: np.ndarray,
    original: Sequence[Any],
    gap_rel: float = 0.02,
    moved: list | None = None,
    obstacles: Obstacles | None = None,
) -> list:
    """One geometry per region, built from the mesh at positions ``X`` with the islands placed back.

    ``anchor`` holds the original positions of the mesh vertices and ``original`` the input geometries. If ``moved`` is a
    list, ``(region, island before, island after)`` is appended for every island.

    Islands keep their shape. Each moves with the mesh vertex whose original position is nearest, and from there to
    the nearest position at which it keeps a water gap of ``gap_rel * sqrt(mean region area)`` from other regions and
    their islands, or the gap it had in the input if that was smaller. A twentieth of the full gap is kept in any
    case, also toward the land of its own region: an island that touches land can pinch off specks of water. An island
    with no such position within reach stays where the vertex took it.

    A region whose polygons do not form a valid geometry is repaired with ``shapely.make_valid``.
    """
    loops: dict = {}  # (region, part) -> its rings (exterior and holes)
    for region, part, ids in mesh.rings:
        loops.setdefault((region, part), []).append(X[ids])
    regions: list = [[] for _ in range(mesh.n_regions)]
    for (region, _), rings in loops.items():
        exterior = [c for c in rings if signed_area(c) > 0]
        if exterior:
            regions[region].append(shapely.Polygon(exterior[0], [c for c in rings if signed_area(c) <= 0]))
    if mesh.islands:
        _place_islands(mesh, X, anchor, original, gap_rel, regions, moved, obstacles)
    out = []
    for polygons in regions:
        g = polygons[0] if len(polygons) == 1 else shapely.MultiPolygon(polygons)
        if not g.is_valid:
            parts = polygon_parts(shapely.make_valid(g))
            g = parts[0] if len(parts) == 1 else shapely.MultiPolygon(parts)
        out.append(g)
    return out


def _search_offsets(step: float, rings: int = 60, directions: int = 16) -> np.ndarray:
    """Offsets of increasing length: the origin, then circles of radius step, 2 step, ... with 16 directions each.

    Trying them in this order finds the free position nearest to the start, to within the resolution of the circles.
    The farthest offset is ``rings`` steps away.
    """
    angles = 2 * np.pi * np.arange(directions) / directions
    circle = np.column_stack([np.cos(angles), np.sin(angles)])
    return np.concatenate([np.zeros((1, 2)), *(circle * (step * k) for k in range(1, rings + 1))])


def _translated(geometry: Any, offsets: np.ndarray) -> np.ndarray:
    """Copies of a geometry, one shifted by each offset; the coordinates are those ``shapely.affinity.translate``
    gives."""
    shift = np.repeat(offsets, shapely.get_num_coordinates(geometry), axis=0)
    return shapely.transform(np.full(len(offsets), geometry, dtype=object), lambda coords: coords + shift)


# Offsets are tested in batches of these sizes (the first batch is the start position alone).
_BATCH_ENDS = (1, 17, 49, 113, 241, 497)


def _place_islands(
    mesh: Mesh,
    X: np.ndarray,
    anchor: np.ndarray,
    original: Sequence[Any],
    gap_rel: float,
    regions: list,
    moved: list | None = None,
    obstacles: Obstacles | None = None,
) -> None:
    """Add the islands to ``regions``, each at a position that keeps a gap from other land.

    ``regions[r]`` is the list of polygons of region r built from the mesh; the placed islands are appended to it.
    Islands are handled from the largest to the smallest, and an island placed earlier counts as land for the next.

    For each island:

    1. It is moved by the displacement of the mesh vertex whose original position (``anchor``) is nearest to it.
    2. The gap it must keep from the land of other regions is ``gap_rel`` times the square root of the mean region
       area, or its distance to them in the input if that was smaller. From land of its own region it keeps 1/20 of
       that gap.
    3. If the moved island is closer than that to any land, it is shifted to the nearest of a set of offsets (see
       :func:`_search_offsets`) at which the gap holds. If no offset works, it stays where step 1 put it.
    """
    # ``others[r]``: all land of the input except region r, to measure the gap an island had in the input
    originals = np.asarray(list(original), dtype=object)
    everything = shapely.union_all(originals)
    others = {r: everything.difference(originals[r].buffer(0)) for r in {r for r, _ in mesh.islands}}
    gap = gap_rel * np.sqrt(sum(p.area for g in regions for p in g) / mesh.n_regions)
    floor = 0.05 * gap
    offsets = _search_offsets(0.5 * gap)  # candidate shifts: steps of half a gap, up to 30 gaps away
    reach = float(np.abs(offsets).max())
    # obstacles are land of no region
    fixed = obstacles.polygons if obstacles is not None else []
    land = np.asarray([p for g in regions for p in g] + fixed, dtype=object)
    land_region = np.asarray([r for r, g in enumerate(regions) for _ in g] + [-1] * len(fixed))
    shapely.prepare(land)
    tree = shapely.STRtree(land)
    placed: list = []
    bounds: list = []
    placed_region: list = []
    for region, polygon in sorted(mesh.islands, key=lambda t: -t[1].area):  # larger islands first
        # start: the island moved like the vertex whose original position is nearest to it
        c = np.asarray(polygon.representative_point().coords)[0]
        v = int(np.argmin(np.sum((anchor - c) ** 2, axis=1)))
        start = shapely.affinity.translate(polygon, *(X[v] - anchor[v]))
        distance = shapely.distance(polygon, others[region])
        # distance to keep from other regions: the full gap, or less if the island was closer to them in the input
        wanted = max(floor, min(gap, float(distance)) if np.isfinite(distance) else gap)

        # everything the island could meet within the search distance, with the gap it has to keep from it
        x0, y0, x1, y1 = start.bounds
        pad = reach + gap
        near = tree.query(shapely.box(x0 - pad, y0 - pad, x1 + pad, y1 + pad))
        blockers = [land[i] for i in near]
        required = [floor if land_region[i] == region else wanted for i in near]
        if bounds:
            B = np.asarray(bounds)
            near = np.where((B[:, 0] < x1 + pad) & (B[:, 2] > x0 - pad) & (B[:, 1] < y1 + pad) & (B[:, 3] > y0 - pad))[
                0
            ]
            blockers += [placed[i] for i in near]
            required += [floor if placed_region[i] == region else wanted for i in near]
        q = start  # the position used if no free position is found
        if blockers:
            o = np.asarray(blockers, dtype=object)[:, None]
            need = (np.asarray(required) * (1 - 1e-9))[:, None]
            # the first offset at which no obstacle is too close, tested a batch of offsets at a time
            for lo, hi in zip((0, *_BATCH_ENDS), (*_BATCH_ENDS, len(offsets)), strict=True):
                candidates = _translated(start, offsets[lo:hi])
                free = np.flatnonzero(~shapely.dwithin(o, candidates[None, :], need).any(axis=0))
                if len(free):
                    q = candidates[free[0]]
                    break
        placed.append(q)
        bounds.append(q.bounds)
        placed_region.append(region)
        regions[region].append(q)
        if moved is not None:
            moved.append((region, polygon, q))

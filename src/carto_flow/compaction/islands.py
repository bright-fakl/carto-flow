"""Polygons of a mesh, with the islands placed back."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import shapely
import shapely.affinity

from .mesh import Mesh, polygon_parts, signed_area


def assemble(mesh: Mesh, X: np.ndarray, anchor: np.ndarray, original: Sequence[Any], gap_rel: float = 0.02) -> list:
    """One geometry per region.

    Islands keep their shape. Each moves with the mesh vertex whose original position is nearest, and from there to
    the nearest position at which it keeps a water gap of ``gap_rel * sqrt(mean region area)`` from other regions and
    their islands, or the gap it had in the input if that was smaller. A twentieth of the full gap is kept in any
    case, also toward the land of its own region: an island that touches land can pinch off specks of water. An island
    with no such position within reach stays where the vertex took it.
    """
    loops: dict = {}
    for region, part, ids in mesh.rings:
        loops.setdefault((region, part), []).append(X[ids])
    regions: list = [[] for _ in range(mesh.n_regions)]
    for (region, _), rings in loops.items():
        exterior = [c for c in rings if signed_area(c) > 0]
        if exterior:
            regions[region].append(shapely.Polygon(exterior[0], [c for c in rings if signed_area(c) <= 0]))
    if mesh.islands:
        _place_islands(mesh, X, anchor, original, gap_rel, regions)
    out = []
    for polygons in regions:
        g = polygons[0] if len(polygons) == 1 else shapely.MultiPolygon(polygons)
        if not g.is_valid:
            parts = polygon_parts(shapely.make_valid(g))
            g = parts[0] if len(parts) == 1 else shapely.MultiPolygon(parts)
        out.append(g)
    return out


def _search_offsets(step: float, rings: int = 60, directions: int = 16) -> np.ndarray:
    """Offsets of increasing length: the origin, then circles of radius step, 2 step, ... ."""
    angles = 2 * np.pi * np.arange(directions) / directions
    circle = np.column_stack([np.cos(angles), np.sin(angles)])
    return np.concatenate([np.zeros((1, 2)), *(circle * (step * k) for k in range(1, rings + 1))])


def _place_islands(
    mesh: Mesh, X: np.ndarray, anchor: np.ndarray, original: Sequence[Any], gap_rel: float, regions: list
) -> None:
    originals = np.asarray(list(original), dtype=object)
    everything = shapely.union_all(originals)
    others = {r: everything.difference(originals[r].buffer(0)) for r in {r for r, _ in mesh.islands}}
    gap = gap_rel * np.sqrt(sum(p.area for g in regions for p in g) / mesh.n_regions)
    floor = 0.05 * gap
    offsets = _search_offsets(0.5 * gap)
    reach = float(np.abs(offsets).max())
    land = np.asarray([p for g in regions for p in g], dtype=object)
    land_region = np.asarray([r for r, g in enumerate(regions) for _ in g])
    shapely.prepare(land)
    tree = shapely.STRtree(land)
    placed: list = []
    bounds: list = []
    placed_region: list = []
    for region, polygon in sorted(mesh.islands, key=lambda t: -t[1].area):
        c = np.asarray(polygon.representative_point().coords)[0]
        v = int(np.argmin(np.sum((anchor - c) ** 2, axis=1)))
        start = shapely.affinity.translate(polygon, *(X[v] - anchor[v]))
        distance = shapely.distance(polygon, others[region])
        wanted = max(floor, min(gap, float(distance)) if np.isfinite(distance) else gap)

        # everything the island could meet within the search distance, with the gap it has to keep from it
        x0, y0, x1, y1 = start.bounds
        pad = reach + gap
        near = tree.query(shapely.box(x0 - pad, y0 - pad, x1 + pad, y1 + pad))
        obstacles = [land[i] for i in near]
        required = [floor if land_region[i] == region else wanted for i in near]
        if bounds:
            B = np.asarray(bounds)
            near = np.where((B[:, 0] < x1 + pad) & (B[:, 2] > x0 - pad) & (B[:, 1] < y1 + pad) & (B[:, 3] > y0 - pad))[
                0
            ]
            obstacles += [placed[i] for i in near]
            required += [floor if placed_region[i] == region else wanted for i in near]
        q = start
        if obstacles:
            o = np.asarray(obstacles, dtype=object)
            need = np.asarray(required)
            for offset in offsets:  # the nearest free position
                candidate = shapely.affinity.translate(start, *offset)
                if not shapely.dwithin(o, candidate, need * (1 - 1e-9)).any():
                    q = candidate
                    break
        placed.append(q)
        bounds.append(q.bounds)
        placed_region.append(region)
        regions[region].append(q)

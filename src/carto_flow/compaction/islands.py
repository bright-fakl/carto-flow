"""Polygons of a mesh, with the islands placed back."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import shapely
import shapely.affinity
import shapely.ops

from .mesh import Mesh, polygon_parts, signed_area


def assemble(mesh: Mesh, X: np.ndarray, anchor: np.ndarray, original: Sequence[Any], gap_rel: float = 0.02) -> list:
    """One geometry per region.

    Islands keep their shape. Each moves with the mesh vertex whose original position is nearest, and is then pushed
    away from other regions and islands until a water gap of ``gap_rel * sqrt(mean region area)`` remains, or the
    gap it had in the input if that was smaller.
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


def _place_islands(
    mesh: Mesh, X: np.ndarray, anchor: np.ndarray, original: Sequence[Any], gap_rel: float, regions: list
) -> None:
    originals = np.asarray(list(original), dtype=object)
    everything = shapely.union_all(originals)
    others = {r: everything.difference(originals[r].buffer(0)) for r in {r for r, _ in mesh.islands}}
    gap = gap_rel * np.sqrt(sum(p.area for g in regions for p in g) / mesh.n_regions)
    land = np.asarray([p for g in regions for p in g], dtype=object)
    land_region = np.asarray([r for r, g in enumerate(regions) for _ in g])
    tree = shapely.STRtree(land)
    placed: list = []
    bounds: list = []
    placed_region: list = []
    for region, polygon in sorted(mesh.islands, key=lambda t: -t[1].area):
        c = np.asarray(polygon.representative_point().coords)[0]
        v = int(np.argmin(np.sum((anchor - c) ** 2, axis=1)))
        q = shapely.affinity.translate(polygon, *(X[v] - anchor[v]))
        distance = shapely.distance(polygon, others[region])
        wanted = min(gap, float(distance)) if np.isfinite(distance) else gap
        for _ in range(60):
            x0, y0, x1, y1 = q.bounds
            near = tree.query(shapely.box(x0 - 2 * gap, y0 - 2 * gap, x1 + 2 * gap, y1 + 2 * gap))
            foreign = [land[i] for i in near if land_region[i] != region]
            own = [land[i] for i in near if land_region[i] == region]
            if bounds:
                B = np.asarray(bounds)
                near = np.where(
                    (B[:, 0] < x1 + 2 * gap)
                    & (B[:, 2] > x0 - 2 * gap)
                    & (B[:, 1] < y1 + 2 * gap)
                    & (B[:, 3] > y0 - 2 * gap)
                )[0]
                foreign += [placed[i] for i in near if placed_region[i] != region]
                own += [placed[i] for i in near if placed_region[i] == region]
            obstacle = None
            if foreign:
                o = np.asarray(foreign, dtype=object)
                d = shapely.distance(q, o)
                if d.min() < wanted or (
                    wanted == 0 and d.min() == 0 and shapely.area(shapely.intersection(q, o)).max() > 0
                ):
                    obstacle, dist, need = shapely.union_all(o[d < wanted + gap]), d.min(), wanted
            if obstacle is None and own:
                o = np.asarray(own, dtype=object)
                if shapely.area(shapely.intersection(q, o)).max() > 0:
                    obstacle, dist, need = shapely.union_all(o[shapely.intersects(q, o)]), 0.0, 0.0
            if obstacle is None:
                break
            if dist > 0:  # straight away from the nearest obstacle point
                a, b = shapely.ops.nearest_points(q, obstacle)
                direction = np.array([a.x - b.x, a.y - b.y])
                step = need - dist + 0.05 * gap
            else:  # overlapping: away from the nearest boundary point of the obstacle, seen from the centroid
                a, b = shapely.ops.nearest_points(q.centroid, obstacle.boundary)
                direction = np.array([a.x - b.x, a.y - b.y]) * (-1 if obstacle.contains(q.centroid) else 1)
                step = np.linalg.norm(direction) + need + 0.1 * np.sqrt(polygon.area)
            length = np.linalg.norm(direction)
            direction = direction / length if length > 0 else np.array([1.0, 0.0])
            q = shapely.affinity.translate(q, *(direction * step))
        placed.append(q)
        bounds.append(q.bounds)
        placed_region.append(region)
        regions[region].append(q)

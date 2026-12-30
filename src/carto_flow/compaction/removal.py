"""Removing small detached parts (``compact_coverage(..., min_part_area=...)``).

A region of many small islands has as much boundary in its islands as in its land, and none of it can be made shorter.
The detached parts below a limit are removed once, after parts have merged and islands have joined and before the
first descent. The region keeps its area: the parts that remain take it. The largest part of a region is never removed.

The limit is independent of the floor below which a part is not meshed (:func:`~.engine.part_floor`).
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from numbers import Real
from typing import Any

import numpy as np
import shapely

from .mesh import Mesh, signed_area

_AREA = re.compile(r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(km2|m2)\s*")


@dataclass(frozen=True)
class PartLimit:
    """The area below which a detached part is removed: a ``fraction`` of the target area of its region, or the same
    ``area`` for all regions."""

    fraction: float | None = None
    area: float | None = None  # in square meters as parsed; the engine takes it in the units of its plane

    def areas(self, targets: np.ndarray) -> np.ndarray:
        """The limit of every region."""
        if self.area is not None:
            return np.full(len(targets), self.area)
        assert self.fraction is not None  # noqa: S101
        return self.fraction * np.asarray(targets, float)


def parse_part_limit(value: Any) -> PartLimit | None:
    """The limit that the argument ``min_part_area`` of ``compact_coverage`` asks for; None for removing nothing."""
    if value is None:
        return None
    if isinstance(value, str):
        match = _AREA.fullmatch(value)
        area = float(match[1]) * (1e6 if match[2] == "km2" else 1) if match else 0.0
        if not 0 < area < np.inf:
            raise ValueError(
                f'min_part_area={value!r} is not an area: give a positive number with the unit "km2" or "m2", '
                'such as "100 km2"'
            )
        return PartLimit(area=area)
    if isinstance(value, bool | np.bool_) or not isinstance(value, Real):
        raise TypeError(f'min_part_area must be None, a number or a text such as "100 km2", got {value!r}')
    value = float(value)
    if not 0 < value < 1:
        raise ValueError(
            f"min_part_area={value!r}: a number is a fraction of a region's target area and must be greater than 0 "
            'and less than 1; for an area give it with its unit, such as "100 km2"'
        )
    return PartLimit(fraction=value)


def small_parts(mesh: Mesh, anchor: np.ndarray, geometries: list, limits: np.ndarray) -> list:
    """The polygons of ``geometries`` to remove, as ``(region, polygon)``.

    ``mesh`` is the mesh of ``geometries`` after the merges, ``anchor`` the original positions of its vertices and
    ``limits`` the limit of every region. A part is what has a ring or is an island of the mesh: a polygon, or the
    polygons that have merged, with the sum of their areas. It is removed if it shares no border, is below the limit of
    its region and is not the largest part of its region.
    """
    polygons, region = shapely.get_parts(np.asarray(geometries, dtype=object), return_index=True)
    use: dict = defaultdict(int)
    for *_, ids in mesh.rings:
        for a, b in zip(ids, np.roll(ids, -1), strict=True):
            use[(min(a, b), max(a, b))] += 1
    detached: dict = {}  # (region, mesh part) -> whether it shares no border
    outer: dict = {}  # (region, mesh part) -> original positions of its outer ring
    for r, p, ids in mesh.rings:
        alone = all(use[(min(a, b), max(a, b))] == 1 for a, b in zip(ids, np.roll(ids, -1), strict=True))
        detached[r, p] = detached.get((r, p), True) and alone
        if signed_area(mesh.X[ids]) > 0:
            outer[r, p] = anchor[ids]
    units: dict = defaultdict(list)  # region -> (area, detached, polygons) per part
    exteriors = shapely.get_exterior_ring(polygons)
    trees: dict = {}
    for (r, p), points in outer.items():
        if r not in trees:
            own = np.flatnonzero(region == r)
            trees[r] = own, shapely.STRtree(exteriors[own])
        own, tree = trees[r]
        # the input polygons that the vertices of the part lie on
        members = polygons[own[np.unique(tree.query_nearest(shapely.points(points), all_matches=False)[1])]]
        units[r].append((float(shapely.area(members).sum()), detached[r, p], list(members)))
    for r, polygon in mesh.islands:
        units[r].append((polygon.area, True, [polygon]))
    out = []
    for r, parts in sorted(units.items()):
        largest = int(np.argmax([area for area, *_ in parts]))
        for k, (area, alone, members) in enumerate(parts):
            if alone and k != largest and area < limits[r]:
                out += [(int(r), polygon) for polygon in members]
    return out


def without(geometries: list, parts: list) -> list:
    """The geometries without the polygons that hold one of ``parts``, a list of ``(region, polygon)``."""
    drop: dict = defaultdict(list)
    for r, polygon in parts:
        drop[r].append(polygon.representative_point())
    out = list(geometries)
    for r, points in drop.items():
        polygons = shapely.get_parts(out[r])
        hit = shapely.STRtree(polygons).query(np.array(points, dtype=object), predicate="intersects")[1]
        kept = np.delete(polygons, np.unique(hit))
        out[r] = kept[0] if len(kept) == 1 else shapely.MultiPolygon(list(kept))
    return out

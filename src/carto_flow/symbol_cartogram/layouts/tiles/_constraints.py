"""User constraints of the tile layout: holes and anchors."""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree


def border_tiles(nbrs: list[list[int]]) -> NDArray[np.bool_]:
    """Tiles of the lattice window's edge: those with fewer neighbors than the interior has."""
    degree = np.array([len(x) for x in nbrs])
    return degree < degree.max()


def find_holes(occupied: NDArray[np.bool_], nbrs: list[list[int]], border: NDArray[np.bool_]) -> list[list[int]]:
    """Holes: connected sets of unoccupied tiles that do not reach the edge of the lattice window.

    Parameters
    ----------
    occupied : NDArray[np.bool_]
        Whether each lattice tile is held by a region.
    nbrs : list of list of int
        Tile neighbors.
    border : NDArray[np.bool_]
        Tiles at the edge of the window, see :func:`border_tiles`.

    Returns
    -------
    list of list of int
        The tiles of each hole.
    """
    seen = occupied.copy()
    holes: list[list[int]] = []
    for start in np.flatnonzero(~occupied).tolist():
        if seen[start]:
            continue
        seen[start] = True
        stack, comp, outside = [start], [start], bool(border[start])
        while stack:
            x = stack.pop()
            for u in nbrs[x]:
                if not seen[u]:
                    seen[u] = True
                    stack.append(u)
                    comp.append(u)
                    outside = outside or bool(border[u])
        if not outside:
            holes.append(comp)
    return holes


def count_large_holes(
    tiles: Sequence[int],
    occupant: NDArray[np.intp],
    nbrs: list[list[int]],
    border: NDArray[np.bool_],
    max_hole: int,
) -> int:
    """Number of holes larger than *max_hole* among those that contain a free tile of *tiles* or next to it.

    ``occupant[t] >= 0`` marks an occupied tile.
    """
    seen_roots: set[int] = set()
    count = 0
    candidates = {y for t in tiles for y in (t, *nbrs[t])}
    for start in sorted(candidates):
        if occupant[start] >= 0 or start in seen_roots:
            continue
        stack, comp, outside = [start], {start}, bool(border[start])
        while stack:
            x = stack.pop()
            for u in nbrs[x]:
                if occupant[u] < 0 and u not in comp:
                    comp.add(u)
                    stack.append(u)
                    outside = outside or bool(border[u])
        seen_roots.update(comp)
        if not outside and len(comp) > max_hole:
            count += 1
    return count


def validate_anchors(anchors: object) -> None:
    """Check the form of the anchors option; raise ``ValueError`` on a malformed entry or a cycle."""
    if anchors is None:
        return
    if not isinstance(anchors, Mapping):
        raise ValueError(f"anchors must be a dict keyed by region index label, got {type(anchors).__name__}")  # noqa: TRY004
    for key, spec in anchors.items():
        if isinstance(spec, Mapping):
            if set(spec) != {"relative_to", "offset"}:
                raise ValueError(f"anchor of {key!r}: a relative anchor needs exactly 'relative_to' and 'offset'")
            _point(spec["offset"], f"anchor of {key!r}: offset")
            if spec["relative_to"] == key:
                raise ValueError(f"anchor of {key!r} is relative to itself")
        else:
            _point(spec, f"anchor of {key!r}")
    for start in anchors:
        seen = [start]
        node = start
        while isinstance(anchors.get(node), Mapping):
            node = anchors[node]["relative_to"]
            if node in seen:
                cycle = " -> ".join(repr(x) for x in [*seen[seen.index(node) :], node])
                raise ValueError(f"relative anchors form a cycle: {cycle}")
            seen.append(node)


def _point(value: Any, what: str) -> tuple[float, float]:
    try:
        x, y = (float(v) for v in value)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be a pair of numbers, got {value!r}") from None
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(f"{what} must be finite, got {value!r}")
    return x, y


def anchor_points(
    anchors: Mapping[Hashable, Any],
    index: Sequence[Hashable],
    unit_of_geom: NDArray[np.intp],
    unit_cap: NDArray[np.intp],
    unit_centroid: NDArray[np.floating],
    step: float,
) -> tuple[dict[Hashable, NDArray[np.floating]], dict[int, Hashable]]:
    """Position of each anchor in data coordinates, and the anchor key of each anchored unit.

    Parameters
    ----------
    anchors : mapping
        Index label of a region to a point ``(x, y)`` or ``{"relative_to": label, "offset": (dx, dy)}``.
    index : sequence
        Index labels of the regions the layout places, in row order.
    unit_of_geom : NDArray[np.intp]
        Unit (region, or group with ``group_by``) of each region.
    unit_cap : NDArray[np.intp]
        Tiles of each unit.
    unit_centroid : NDArray[np.floating]
        Centroid of each unit, shape ``(n_units, 2)``.
    step : float
        Distance between neighboring tile centers, the unit of relative offsets.

    Returns
    -------
    points : dict
        Position of each anchor key.
    unit_key : dict
        Anchor key of each anchored unit.

    Raises
    ------
    ValueError
        For unknown labels, units with no tiles and two anchors in one unit.
    """
    where: dict[Hashable, int] = {}
    for row, label in enumerate(index):
        if label in where:
            raise ValueError(f"anchors need unique index labels; {label!r} occurs more than once")
        where[label] = row

    def unit_of(label: Hashable, what: str) -> int:
        if label not in where:
            raise ValueError(f"{what} {label!r} is not an index label of the input")
        return int(unit_of_geom[where[label]])

    unit_key: dict[int, Hashable] = {}
    for key in anchors:
        u = unit_of(key, "anchor key")
        if u in unit_key:
            raise ValueError(f"anchors {unit_key[u]!r} and {key!r} are for the same region or group")
        if unit_cap[u] == 0:
            raise ValueError(f"anchor {key!r}: the region has no tiles")
        unit_key[u] = key

    points: dict[Hashable, NDArray[np.floating]] = {}

    def resolve(key: Hashable) -> NDArray[np.floating]:
        if key not in points:
            spec = anchors[key]
            if isinstance(spec, Mapping):
                other = spec["relative_to"]
                u_other = unit_of(other, f"relative_to of {key!r}:")
                base = resolve(other) if other in anchors else unit_centroid[u_other]
                dx, dy = _point(spec["offset"], f"anchor of {key!r}: offset")
                points[key] = np.asarray(base, dtype=float) + np.array([dx, dy]) * step
            else:
                points[key] = np.array(_point(spec, f"anchor of {key!r}"), dtype=float)
        return points[key]

    for key in anchors:
        resolve(key)
    return points, unit_key


def resolve_anchors(
    anchors: Mapping[Hashable, Any],
    index: Sequence[Hashable],
    unit_of_geom: NDArray[np.intp],
    unit_cap: NDArray[np.intp],
    unit_centroid: NDArray[np.floating],
    centers: NDArray[np.floating],
    step: float,
) -> dict[int, tuple[NDArray[np.floating], int | None]]:
    """Resolve the anchors to a shift of each anchored unit and, for a unit of one tile, its lattice tile.

    Parameters are those of :func:`anchor_points`, with the tile *centers* of the lattice.

    Returns
    -------
    dict
        For each anchored unit the shift that moves its centroid to the anchor (to the center of
        its tile for a unit of one tile), and that tile (None for a unit of more tiles).

    Raises
    ------
    ValueError
        For the errors of :func:`anchor_points`, anchors outside the lattice window and two
        units of one tile on the same tile.
    """
    points, unit_key = anchor_points(anchors, index, unit_of_geom, unit_cap, unit_centroid, step)
    tree = cKDTree(centers)
    tiles: dict[Hashable, int | None] = {}
    owner: dict[int, Hashable] = {}
    for u, key in unit_key.items():
        dist, tile = tree.query(points[key])
        if dist > 1.5 * step:
            raise ValueError(f"anchor {key!r} at {tuple(points[key])} lies outside the lattice window")
        tiles[key] = None
        if unit_cap[u] == 1:
            tiles[key] = int(tile)
            points[key] = centers[tile].copy()
            if tile in owner:
                raise ValueError(f"anchors {owner[tile]!r} and {key!r} fall on the same lattice tile")
            owner[int(tile)] = key
    return {u: (points[key] - unit_centroid[u], tiles[key]) for u, key in unit_key.items()}

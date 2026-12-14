"""Connected-component detection among geometries.

Functions
---------
compute_connected_components
    Detect connected components among geometries (Union-Find over adjacency).
components_from_adjacency
    Connected components from a dense adjacency matrix.
periodic_components
    Connected components of geometries in a plane whose x axis wraps around.
compute_polygon_components
    Landmasses of the single polygons of a set of regions, with nearby islands linked.
"""

from __future__ import annotations

import functools
from collections import defaultdict

import numpy as np
import shapely
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from .adjacency import contact_tolerance, find_bordering_pairs

__all__ = [
    "components_from_adjacency",
    "compute_connected_components",
    "compute_polygon_components",
    "periodic_components",
]

#: Polygons of one region are linked when the gap between them is below this times ``sqrt(total land area)``.
_LINK_GAP = 0.04
#: A set of polygons with less area than the square of this times ``sqrt(total land area)`` is not a component.
_SMALL_WIDTH = 0.773 * 0.02


# ---------------------------------------------------------------------------
# Internal Union-Find
# ---------------------------------------------------------------------------


def _find(parent: list[int], x: int) -> int:
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def _union_find(n: int, pairs: list[tuple[int, int, float]]) -> list[list[int]]:
    parent = list(range(n))
    for i, j, _ in pairs:
        pi, pj = _find(parent, i), _find(parent, j)
        if pi != pj:
            parent[pi] = pj

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[_find(parent, i)].append(i)
    return list(groups.values())


# ---------------------------------------------------------------------------
# Internal: component detection from adjacency matrix
# ---------------------------------------------------------------------------


def components_from_adjacency(adj: np.ndarray) -> tuple[np.ndarray, list[list[int]]]:
    """Derive connected components from a dense adjacency matrix.

    Uses the existing Union-Find; no geometry operations required.

    Parameters
    ----------
    adj : np.ndarray, shape (n, n)
        Dense adjacency matrix; a nonzero entry above the diagonal marks an
        edge between the corresponding pair of nodes.

    Returns
    -------
    component_labels : np.ndarray, shape (n,)
        Zero-based component index for each node.
    components : list of list of int
        Each inner list contains the node indices of one component.
    """
    rows, cols = np.where(np.triu(adj, k=1) > 0)
    pairs = [(int(r), int(c), 1.0) for r, c in zip(rows, cols, strict=False)]
    groups = _union_find(adj.shape[0], pairs)
    labels = np.empty(adj.shape[0], dtype=np.int32)
    for comp_idx, indices in enumerate(groups):
        for g_idx in indices:
            labels[g_idx] = comp_idx
    return labels, groups


# ---------------------------------------------------------------------------
# Public: component detection
# ---------------------------------------------------------------------------


def compute_connected_components(
    geometries: list,
    distance_tolerance: float | None = None,
) -> tuple[np.ndarray, list[list[int]]]:
    """Detect connected components among geometries.

    Two geometries belong to the same component when their boundaries run
    alongside each other within *distance_tolerance* for more than
    *distance_tolerance*.

    Parameters
    ----------
    geometries : list of shapely.Geometry
        Input polygon geometries.
    distance_tolerance : float or None
        Buffer and minimum border length, in coordinate units, passed to
        :func:`~carto_flow.geo_utils.adjacency.find_bordering_pairs`.
        ``None`` = :func:`~carto_flow.geo_utils.adjacency.contact_tolerance`.

    Returns
    -------
    component_labels : np.ndarray, shape (n,)
        Zero-based component index for each geometry.
    components : list of list of int
        Each inner list contains the geometry indices of one component.
    """
    n = len(geometries)
    tolerance = contact_tolerance(geometries) if distance_tolerance is None else distance_tolerance
    pairs = find_bordering_pairs(geometries, buffer=tolerance, min_length=tolerance)
    groups = _union_find(n, pairs)

    component_labels = np.empty(n, dtype=np.int32)
    for comp_idx, indices in enumerate(groups):
        for g_idx in indices:
            component_labels[g_idx] = comp_idx

    return component_labels, groups


def periodic_components(geometries: list, period: float) -> list[list[int]]:
    """Groups of geometries that share a border, also across the edge of a plane that wraps around.

    Parameters
    ----------
    geometries : list of shapely.Geometry
        Polygons in a plane whose ``x`` axis repeats after *period*, between ``-period / 2`` and ``period / 2``.
    period : float
        Width of one turn, in coordinate units.

    Returns
    -------
    list of list of int
        The geometry indices of each component.
    """
    pairs = _periodic_pairs(geometries, contact_tolerance(geometries), period)
    return _union_find(len(geometries), [(i, j, 0.0) for i, j in pairs])


def _periodic_pairs(geometries: list, tolerance: float, period: float) -> list[tuple[int, int]]:
    """Index pairs of geometries that share a border, also across the edge of a plane that wraps around."""
    n = len(geometries)
    bounds = shapely.bounds(np.asarray(geometries, dtype=object))
    # a copy of the regions next to an edge of the plane, moved by one turn to the other edge
    east = np.flatnonzero(bounds[:, 2] > period / 2.0 - 2.0 * tolerance)
    west = np.flatnonzero(bounds[:, 0] < -period / 2.0 + 2.0 * tolerance)
    copies = [
        shapely.transform(geometries[i], lambda c, s=s: c + np.array([s * period, 0.0]))
        for s, side in ((-1, east), (1, west))
        for i in side
    ]
    owner = np.concatenate([np.arange(n), east, west])
    pairs = find_bordering_pairs(list(geometries) + copies, buffer=tolerance, min_length=tolerance)
    links = {(min(owner[i], owner[j]), max(owner[i], owner[j])) for i, j, _ in pairs if owner[i] != owner[j]}
    return [(int(i), int(j)) for i, j in sorted(links)]


# ---------------------------------------------------------------------------
# Polygon components
# ---------------------------------------------------------------------------


def compute_polygon_components(
    geometries: list,
    *,
    sphere_radius: float | None = None,
) -> tuple[np.ndarray, list[list[int]]]:
    """Components of the single polygons of a set of regions: landmasses, with nearby islands linked.

    The polygons are those of ``shapely.get_parts(geometries)``, in that order. With ``A`` the total area of the
    geometries:

    1. Polygons that share a border are one landmass, whichever regions they belong to.
    2. Polygons of one region are linked when the gap between them is below ``0.04 sqrt(A)``, the shortest gaps
       first and in chains. Linking never merges two landmasses, where a landmass is here a set of polygons with
       more than one region or with the largest polygon of a region.
    3. A set of polygons of one region that is left without the region's largest polygon, and has less area than
       ``(0.773 * 0.02)**2 A``, belongs to the component of that largest polygon.

    Parameters
    ----------
    geometries : list of shapely.Geometry
        The regions, Polygons or MultiPolygons.
    sphere_radius : float, optional
        Give it for regions on a sphere of this radius, in the cylindrical equal-area plane ``x = R longitude``,
        ``y = R sin(latitude)``, with rings around a pole closed along it. Borders are then found across the
        antimeridian too, and gaps are great-circle distances. ``None``: the regions are in the plane.

    Returns
    -------
    component_labels : np.ndarray, shape (n_polygons,)
        Zero-based component index for each polygon.
    components : list of list of int
        Each inner list contains the polygon indices of one component.
    """
    geometries = list(geometries)
    parts, region = shapely.get_parts(np.asarray(geometries, dtype=object), return_index=True)
    n = len(parts)
    area = shapely.area(parts)
    scale = float(np.sqrt(shapely.area(np.asarray(geometries, dtype=object)).sum()))
    cutoff = _LINK_GAP * scale

    tolerance = contact_tolerance(geometries)
    if sphere_radius is None:
        borders = [(i, j) for i, j, _ in find_bordering_pairs(list(parts), buffer=tolerance, min_length=tolerance)]
        gaps = _plane_gaps(parts, region, cutoff)
    else:
        borders = _periodic_pairs(list(parts), tolerance, 2.0 * np.pi * sphere_radius)
        gaps = _sphere_gaps(parts, region, cutoff, sphere_radius)

    parent = list(range(n))
    find = functools.partial(_find, parent)

    for i, j in borders:  # rule 1
        parent[find(i)] = find(j)

    largest: dict[int, int] = {}
    for i in range(n):
        if region[i] not in largest or area[i] > area[largest[region[i]]]:
            largest[region[i]] = i
    # landmasses that linking does not merge: those with more than one region or with a largest polygon
    regions_of: dict[int, set[int]] = defaultdict(set)
    for i in range(n):
        regions_of[find(i)].add(int(region[i]))
    fixed = {root for root, members in regions_of.items() if len(members) > 1}
    fixed |= {find(i) for i in largest.values()}

    for _, i, j in sorted(gaps):  # rule 2
        a, b = find(i), find(j)
        if a != b and not (a in fixed and b in fixed):
            parent[a] = b
            if a in fixed:
                fixed.add(b)

    loose = [
        members for members in _union_find(n, [(i, find(i), 0.0) for i in range(n)]) if find(members[0]) not in fixed
    ]
    for members in loose:  # rule 3
        if area[members].sum() < (_SMALL_WIDTH * scale) ** 2:
            parent[find(members[0])] = find(largest[region[members[0]]])

    components = _union_find(n, [(i, find(i), 0.0) for i in range(n)])
    labels = np.empty(n, dtype=np.int32)
    for k, members in enumerate(components):
        labels[members] = k
    return labels, components


def _plane_gaps(parts: NDArray, region: NDArray, cutoff: float) -> list[tuple[float, int, int]]:
    """``(gap, i, j)`` for the polygons of one region with a gap below *cutoff*, in the plane."""
    if len(parts) == 0:
        return []
    i, j = shapely.STRtree(parts).query(parts, predicate="dwithin", distance=cutoff)
    keep = (i < j) & (region[i] == region[j])
    i, j = i[keep], j[keep]
    gap = shapely.distance(parts[i], parts[j])
    return [(float(g), int(a), int(b)) for g, a, b in zip(gap, i, j, strict=True) if g < cutoff]


def _sphere_gaps(parts: NDArray, region: NDArray, cutoff: float, radius: float) -> list[tuple[float, int, int]]:
    """``(gap, i, j)`` for the polygons of one region with a great-circle gap below *cutoff*.

    The gap is measured between points on the outlines that are at most ``cutoff / 50`` apart.
    """
    reach = 2.0 * np.sin(min(cutoff / radius, np.pi) / 2.0)  # the chord of the cutoff on the unit sphere
    gaps = []
    for r in np.unique(region):
        members = np.flatnonzero(region == r)
        if len(members) < 2:
            continue
        points = [_outline_on_sphere(parts[i], radius, cutoff / 50.0 / radius) for i in members]
        trees = [cKDTree(p) for p in points]
        center = np.array([p.mean(axis=0) for p in points])
        extent = np.array([np.linalg.norm(p - c, axis=1).max() for p, c in zip(points, center, strict=True)])
        apart = np.linalg.norm(center[:, None] - center[None], axis=2) - extent[:, None] - extent[None]
        for a, b in zip(*np.nonzero(np.triu(apart < reach, k=1)), strict=True):
            chord = trees[b].query(points[a], distance_upper_bound=reach)[0].min()
            if not np.isfinite(chord):
                continue
            gap = 2.0 * radius * float(np.arcsin(min(chord / 2.0, 1.0)))
            if gap < cutoff:
                gaps.append((gap, int(members[a]), int(members[b])))
    return gaps


def _outline_on_sphere(polygon: shapely.Geometry, radius: float, spacing: float) -> NDArray:
    """Unit vectors along the outline of a polygon of the cylindrical equal-area plane, at most *spacing* radians apart."""
    xy, ring = shapely.get_coordinates(shapely.get_rings(polygon), return_index=True)
    lonlat = np.column_stack([xy[:, 0] / radius, np.arcsin(np.clip(xy[:, 1] / radius, -1.0, 1.0))])
    start = np.flatnonzero(ring[1:] == ring[:-1])  # the first vertex of every edge
    step = lonlat[start + 1] - lonlat[start]
    widest = np.cos(np.minimum(np.abs(lonlat[start, 1]), np.abs(lonlat[start + 1, 1])))
    count = np.maximum(np.ceil(np.hypot(step[:, 0] * widest, step[:, 1]) / spacing), 1).astype(int)
    edge = np.repeat(np.arange(len(start)), count)
    fraction = (np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)) / count[edge]
    points = np.vstack([lonlat[start[edge]] + fraction[:, None] * step[edge], lonlat])
    lon, lat = points[:, 0], points[:, 1]
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])

"""Connected-component detection among geometries.

Functions
---------
compute_connected_components
    Detect connected components among geometries (Union-Find over adjacency).
components_from_adjacency
    Connected components from a dense adjacency matrix.
periodic_components
    Connected components of geometries in a plane whose x axis wraps around.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import shapely

from .adjacency import contact_tolerance, find_bordering_pairs

__all__ = ["components_from_adjacency", "compute_connected_components", "periodic_components"]


# ---------------------------------------------------------------------------
# Internal Union-Find
# ---------------------------------------------------------------------------


def _union_find(n: int, pairs: list[tuple[int, int, float]]) -> list[list[int]]:
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j, _ in pairs:
        pi, pj = find(i), find(j)
        if pi != pj:
            parent[pi] = pj

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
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
    n = len(geometries)
    tolerance = contact_tolerance(geometries)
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
    return _union_find(n, [(int(i), int(j), 0.0) for i, j in sorted(links)])

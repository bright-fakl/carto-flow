"""Connected-component detection and uniform pre-scaling of geometry groups.

Functions
---------
compute_connected_components
    Detect connected components among geometries (Union-Find over adjacency).
prescale_connected_components
    Uniformly scale each component to its target total area.
prescale_scalings, scale_points
    The scale factors of the components and the same scaling of points (landmarks, coordinates).
"""

from __future__ import annotations

import math
import warnings
from collections import defaultdict

import numpy as np

from .adjacency import contact_tolerance, find_bordering_pairs

__all__ = [
    "components_from_adjacency",
    "compute_connected_components",
    "prescale_connected_components",
    "prescale_scalings",
    "scale_points",
]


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


# Backwards-compatible alias for the pre-public name.
_components_from_adjacency = components_from_adjacency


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


# ---------------------------------------------------------------------------
# Public: pre-scaling
# ---------------------------------------------------------------------------


def prescale_scalings(
    geometries: list,
    values: np.ndarray,
    target_density: float,
    *,
    components: list[list[int]] | None = None,
    distance_tolerance: float | None = None,
) -> list[tuple[list[int], float, tuple[float, float]]]:
    """The uniform scaling of every connected component that :func:`prescale_connected_components` applies.

    Returns
    -------
    list of (indices, scale factor, center)
        For every component that is scaled, the indices of its geometries, the scale factor and the
        area-weighted centroid it is scaled around. Components that are left unchanged are not listed.
    """
    values_array = np.asarray(values, dtype=float)
    if target_density == 0:
        return []
    if components is None:
        _, components = compute_connected_components(geometries, distance_tolerance)

    scalings = []
    for component_indices in components:
        component_geoms = [geometries[i] for i in component_indices]
        component_values = values_array[component_indices]

        current_area = sum(g.area for g in component_geoms)
        target_area = float(np.sum(component_values)) / target_density

        if current_area <= 0:
            if target_area > 0:
                # A degenerate (zero-area) input geometry carrying real data:
                # no scale factor can grow it, so it is left unchanged. Warn
                # rather than silently drop the mismatch.
                warnings.warn(
                    f"Component with geometries {component_indices} has zero "
                    "current area but nonzero target area; it cannot be "
                    "pre-scaled and is left unchanged.",
                    UserWarning,
                    stacklevel=3,
                )
            continue

        if target_area <= 0:
            # All values in this component are zero: collapse it to exactly
            # zero area so the total-area invariant holds automatically.
            scale_factor = 0.0
        else:
            scale_factor = math.sqrt(target_area / current_area)
            if abs(scale_factor - 1.0) < 1e-8:
                continue

        cx = sum(g.centroid.x * g.area for g in component_geoms) / current_area
        cy = sum(g.centroid.y * g.area for g in component_geoms) / current_area
        scalings.append((list(component_indices), scale_factor, (cx, cy)))
    return scalings


def scale_points(
    points: np.ndarray, geometries: list, scalings: list[tuple[list[int], float, tuple[float, float]]]
) -> tuple[np.ndarray, np.ndarray]:
    """Scale points with the component that contains them, as :func:`prescale_connected_components` scales the geometries.

    Parameters
    ----------
    points : np.ndarray, shape (n, 2)
        Points (landmark vertices, displacement coordinates, probes).
    geometries : list of shapely.Geometry
        The geometries before the pre-scaling.
    scalings : list
        The result of :func:`prescale_scalings`.

    Returns
    -------
    scaled : np.ndarray, shape (n, 2)
        The scaled points. A point outside every geometry, or in a component that is collapsed (scale factor 0),
        is not moved.
    log_area_scaling : np.ndarray, shape (n,)
        The logarithm of the area scaling of the move, ``2 log(scale factor)``, 0 for a point that is not moved.
    """
    import shapely

    scaled = np.array(points, dtype=float)
    log_scaling = np.zeros(len(scaled))
    if not scalings or len(scaled) == 0:
        return scaled, log_scaling
    region_to_scaling = {}
    for scaling_index, (indices, factor, _) in enumerate(scalings):
        if factor > 0:
            for i in indices:
                region_to_scaling[i] = scaling_index
    tree = shapely.STRtree(np.asarray(geometries, dtype=object))
    point_idx, region_idx = tree.query(shapely.points(scaled), predicate="intersects")
    done = np.zeros(len(scaled), dtype=bool)
    for pi, ri in zip(point_idx, region_idx, strict=False):
        found = region_to_scaling.get(int(ri))
        if found is None or done[pi]:
            continue
        _, factor, (cx, cy) = scalings[found]
        scaled[pi, 0] = cx + factor * (scaled[pi, 0] - cx)
        scaled[pi, 1] = cy + factor * (scaled[pi, 1] - cy)
        log_scaling[pi] = 2.0 * math.log(factor)
        done[pi] = True
    return scaled, log_scaling


def prescale_connected_components(
    geometries: list,
    values: np.ndarray,
    target_density: float,
    *,
    components: list[list[int]] | None = None,
    distance_tolerance: float | None = None,
) -> list:
    """Pre-scale each connected component to its target total area.

    Uniformly scales each group of geometrically adjacent polygons so that
    the component's total area equals the area implied by the global target
    density.  This reduces over-deformation of outer polygons in subsequent
    morphing steps.

    Parameters
    ----------
    geometries : list of shapely.Geometry
        Input polygon geometries.
    values : array-like
        Data values (e.g. population or tile counts) for each geometry.
    target_density : float
        Target equilibrium density (values per area unit). Each component's
        target area is computed as ``sum(component_values) / target_density``.
    components : list of list of int, optional
        Pre-computed connected components (second return value of
        :func:`compute_connected_components`).  When provided, adjacency
        detection is skipped.  When ``None``, components are detected
        internally.
    distance_tolerance : float or None
        Passed to adjacency detection when *components* is ``None``.

    Returns
    -------
    list of shapely.Geometry
        Scaled geometries in the same order as the input.

    Notes
    -----
    Each component is scaled uniformly around its area-weighted centroid so
    shape is preserved and the centroid stays in place. A component whose
    target area is zero (all its values are zero) is collapsed to a
    zero-area geometry rather than left at its original size, so the total
    area invariant holds even when a component carries no data. A component
    with zero current area but positive target area cannot be fixed by a
    scale factor and is left unchanged. When *target_density* is zero (the
    whole dataset sums to zero), there is nothing to redistribute space by,
    and all geometries are returned unchanged.
    """
    from shapely import affinity

    result = list(geometries)
    for indices, scale_factor, center in prescale_scalings(
        geometries, values, target_density, components=components, distance_tolerance=distance_tolerance
    ):
        for idx in indices:
            result[idx] = affinity.scale(geometries[idx], scale_factor, scale_factor, origin=center)

    return result

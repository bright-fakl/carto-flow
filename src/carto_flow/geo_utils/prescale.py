"""Uniform pre-scaling of geometry groups.

Functions
---------
prescale_connected_components
    Uniformly scale each component to its target total area.
prescale_scalings, scale_points
    The scale factors of the components and the same scaling of points (landmarks, coordinates).

A component is a group of geometries, or, given as ``polygon_components``, a group of single polygons of the
geometries, so that the polygons of one geometry can be scaled separately.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import shapely

from .components import components_from_adjacency, compute_connected_components

__all__ = [
    "components_from_adjacency",
    "compute_connected_components",
    "prescale_connected_components",
    "prescale_scalings",
    "scale_points",
]

# Backwards-compatible alias for the pre-public name.
_components_from_adjacency = components_from_adjacency


def _share_by_area(values: np.ndarray, areas: np.ndarray, geometry: np.ndarray) -> np.ndarray:
    """The value of every polygon: its share by area of the value of its geometry (equal shares without area)."""
    n = len(values)
    total = np.bincount(geometry, areas, minlength=n)[geometry]
    count = np.bincount(geometry, minlength=n)[geometry]
    fraction = np.divide(areas, total, out=1.0 / np.maximum(count, 1), where=total > 0)
    return np.asarray(values, dtype=float)[geometry] * fraction


def _split_polygons(geometries: list, values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The single polygons of the geometries, the geometry of each and its value."""
    polygons, geometry = shapely.get_parts(np.asarray(geometries, dtype=object), return_index=True)
    return polygons, geometry, _share_by_area(values, shapely.area(polygons), geometry)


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
    polygon_components: list[list[int]] | None = None,
) -> list[tuple[list[int], float, tuple[float, float]]]:
    """The uniform scaling of every connected component that :func:`prescale_connected_components` applies.

    The parameters are those of :func:`prescale_connected_components`.

    Returns
    -------
    list of (indices, scale factor, center)
        For every component that is scaled, the indices of its geometries, the scale factor and the
        area-weighted centroid it is scaled around. Components that are left unchanged are not listed. With
        *polygon_components*, the indices are polygon indices.
    """
    if polygon_components is not None:
        polygons, _, values = _split_polygons(geometries, values)
        geometries, components = list(polygons), polygon_components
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
        The geometries before the pre-scaling that the scalings index: for scalings of ``polygon_components``,
        the polygons ``shapely.get_parts(geometries)``.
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
    polygon_components: list[list[int]] | None = None,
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
    polygon_components : list of list of int, optional
        Components of single polygons, as indices into ``shapely.get_parts(geometries)``, which must be Polygons
        or MultiPolygons. They replace *components*. The value of a geometry is shared among its polygons by area.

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

    if polygon_components is not None:
        polygons, geometry, polygon_values = _split_polygons(geometries, values)
        scaled = prescale_connected_components(
            list(polygons), polygon_values, target_density, components=polygon_components
        )
        result = list(geometries)
        for i in np.unique(geometry):
            members = np.flatnonzero(geometry == i)
            if any(scaled[k] is not polygons[k] for k in members):
                parts = [scaled[k] for k in members]
                single = geometries[i].geom_type == "Polygon"
                result[i] = parts[0] if single else shapely.MultiPolygon(parts)
        return result

    result = list(geometries)
    for indices, scale_factor, center in prescale_scalings(
        geometries, values, target_density, components=components, distance_tolerance=distance_tolerance
    ):
        for idx in indices:
            result[idx] = affinity.scale(geometries[idx], scale_factor, scale_factor, origin=center)

    return result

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
from collections.abc import Callable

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
# Overlap of scaled components
# ---------------------------------------------------------------------------

#: An overlap of two components is reported above this share of the area of the smaller of the two geometries.
_OVERLAP = 0.01


def _overlap_areas(geometries: list, label: np.ndarray, period: float | None) -> dict[tuple[int, int], float]:
    """The area shared by every pair of geometries with different labels that intersect.

    With *period*, the ``x`` axis of the plane wraps around: geometries that reach beyond ``period / 2`` on one side
    are also compared a period further on the other side.
    """
    shapes = shapely.make_valid(np.asarray(geometries, dtype=object))
    owner = np.arange(len(shapes))
    if period is not None:
        bounds = shapely.bounds(shapes)
        for sign, beyond in ((-1.0, bounds[:, 2] > period / 2.0), (1.0, bounds[:, 0] < -period / 2.0)):
            index = np.flatnonzero(beyond)
            copies = [shapely.transform(shapes[i], lambda c, s=sign: c + np.array([s * period, 0.0])) for i in index]
            shapes = np.concatenate([shapes, np.array(copies, dtype=object)])
            owner = np.concatenate([owner, index])
    i, j = shapely.STRtree(shapes).query(shapes, predicate="intersects")
    keep = (owner[i] < owner[j]) & (label[owner[i]] != label[owner[j]])
    i, j = i[keep], j[keep]
    shared = shapely.area(shapely.intersection(shapes[i], shapes[j]))
    areas: dict[tuple[int, int], float] = {}
    for a, b, area in zip(owner[i].tolist(), owner[j].tolist(), shared.tolist(), strict=True):
        if area > 0:
            areas[a, b] = max(area, areas.get((a, b), 0.0))
    return areas


def _labels(n: int, components: list[list[int]]) -> np.ndarray:
    """The component of every geometry; a geometry outside every component has a label of its own."""
    label = -1 - np.arange(n)
    for k, members in enumerate(components):
        label[members] = k
    return label


def _check_component_overlap(
    before: list,
    after: list,
    components: list[list[int]],
    row: np.ndarray,
    period: float | None = None,
    *,
    error: bool = False,
) -> None:
    """Warn if geometries of different components overlap after the scaling by more than they did before it.

    *row* is the input row of every geometry, for the message. With *error*, raise instead of warning.
    """
    label = _labels(len(after), components)
    overlap = _overlap_areas(after, label, period)
    if not overlap:
        return
    old = _overlap_areas(before, label, period)
    area = shapely.area(np.asarray(after, dtype=object))
    share = {
        (a, b): (shared - old.get((a, b), 0.0)) / min(area[a], area[b])
        for (a, b), shared in overlap.items()
        if min(area[a], area[b]) > 0
    }
    share = {pair: value for pair, value in share.items() if value > _OVERLAP}
    if not share:
        return
    (a, b), largest = max(share.items(), key=lambda item: item[1])
    where = f"rows {row[a]} and {row[b]}" if row[a] != row[b] else f"two parts of row {row[a]}"
    message = (
        f"Pre-scaling makes components overlap: {len(share)} pair(s) of geometries from different components, the "
        f"largest by {min(largest, 1.0):.0%} of the smaller one ({where})."
    )
    if error:
        raise ValueError(
            f"{message} Use component_scaling='prescale', which stops before components overlap, or 'flow'."
        )
    warnings.warn(f"{message} A morph of overlapping regions may not converge.", UserWarning, stacklevel=4)


# ---------------------------------------------------------------------------
# Largest scaling without overlap
# ---------------------------------------------------------------------------

#: A collision of two components is an overlap above this share of the area of the smaller of the two geometries.
_CONTACT = 1e-6
#: The first collision of two components is looked for in this many steps of the change of area and then bisected.
_STEPS = 32
_BISECTIONS = 10


def _partial_factor(factor: float, fraction: float) -> float:
    """The factor of length that carries out *fraction* of the change of area of the scaling by *factor*."""
    return factor if fraction >= 1.0 else math.sqrt(1.0 + fraction * (factor**2 - 1.0))


def _scaled_about(geometries: np.ndarray, factor: float, center: tuple[float, float]) -> np.ndarray:
    origin = np.asarray(center)
    return shapely.transform(geometries, lambda c: origin + factor * (c - origin))


def _limit_growth(geometries: list, scalings: list, components: list[list[int]]) -> list:
    """The scalings in the plane with the growth of every component limited to the largest one without overlap.

    Without a collision under the full scaling, the scalings are returned unchanged.
    """
    units = np.asarray(geometries, dtype=object)
    scaling_of = {tuple(members): (factor, center) for members, factor, center in scalings}
    groups = [list(members) for members in components]
    listed = {i for members in groups for i in members}
    groups += [[i] for i in range(len(units)) if i not in listed]
    full = [scaling_of.get(tuple(members), (1.0, (0.0, 0.0))) for members in groups]
    growing = {k for k, (factor, _) in enumerate(full) if factor > 1.0}

    def place(k: int, fraction: float) -> np.ndarray:
        factor, center = full[k]
        moved = units[groups[k]]
        if factor != 1.0:
            moved = _scaled_about(moved, _partial_factor(factor, fraction), center)
        return shapely.make_valid(moved)

    limits = _growth_limits(len(groups), growing, place)
    result = []
    for members, factor, center in scalings:
        k = groups.index(list(members))
        if k in limits:
            factor = _partial_factor(factor, limits[k])
            if factor - 1.0 < 1e-8:
                continue
        result.append((members, factor, center))
    return result


def _growth_limits(
    n: int,
    growing: set[int],
    place: Callable[[int, float], np.ndarray | None],
    *,
    period: float | None = None,
    samples: tuple[float, ...] = (0.0, 1.0),
) -> dict[int, float]:
    """The fraction of its change of area at which every group that would collide stops growing.

    The growing groups grow together, by the same fraction of their change of area; a group stops where it first
    collides with another, and the others go on.

    Parameters
    ----------
    n : int
        Number of groups.
    growing : set of int
        The groups that grow.
    place : callable
        ``place(k, fraction)`` gives the valid geometries of group *k* with *fraction* of its growth, the other groups
        with all of their scaling, or None where the group cannot be scaled that far.
    period : float, optional
        Width of one turn of an ``x`` axis that wraps around.
    samples : tuple of float
        Fractions whose bounding boxes together cover a growing group at every fraction.

    Returns
    -------
    dict
        The fraction of each group that stops; empty without a collision under the full scaling.
    """
    if not growing:
        return {}
    shapes: dict[tuple[int, float], np.ndarray | None] = {}

    def at(k: int, fraction: float) -> np.ndarray | None:
        key = (k, fraction if k in growing else 1.0)
        if key not in shapes:
            shapes[key] = place(*key)
        return shapes[key]

    # pairs of groups that can meet: the boxes swept from no growth to full growth intersect
    swept = []
    for k in range(n):
        states = [state for t in (samples if k in growing else (1.0,)) if (state := at(k, t)) is not None]
        swept.append(shapely.box(*shapely.total_bounds(np.concatenate(states))))
    shifts = (0.0,) if period is None else (0.0, -period, period)
    tree = shapely.STRtree(swept)
    found: set[tuple[int, int]] = set()
    for shift in shifts:
        moved = swept if not shift else shapely.transform(swept, lambda c, s=shift: c + np.array([s, 0.0]))
        j_all, k_all = tree.query(moved, predicate="intersects")
        found |= {(min(j, k), max(j, k)) for j, k in zip(j_all.tolist(), k_all.tolist(), strict=True) if j != k}
    pairs = sorted(pair for pair in found if set(pair) & growing)

    def shared(j: int, k: int, fraction_j: float, fraction_k: float) -> tuple[np.ndarray, np.ndarray] | None:
        """Area shared by every geometry of group j with every one of group k, and the area of the smaller of the two."""
        a, b = at(j, fraction_j), at(k, fraction_k)
        if a is None or b is None:
            return None
        area = np.zeros((len(a), len(b)))
        tree_b = shapely.STRtree(b)
        for shift in shifts:
            moved = a if not shift else shapely.transform(a, lambda c, s=shift: c + np.array([s, 0.0]))
            m, q = tree_b.query(moved, predicate="intersects")
            np.maximum.at(area, (m, q), shapely.area(shapely.intersection(moved[m], b[q])))
        return area, np.minimum.outer(shapely.area(a), shapely.area(b))

    before: dict[tuple[int, int], np.ndarray] = {}  # overlap that no limit of the growth removes
    for j, k in pairs:
        start = shared(j, k, 0.0, 0.0)
        assert start is not None  # noqa: S101 - without growth every group can be placed
        before[j, k] = start[0]

    def collide(j: int, k: int, fraction_j: float, fraction_k: float) -> bool:
        both = shared(j, k, fraction_j, fraction_k)
        if both is None:
            return True
        area, smaller = both
        return bool(np.any(area - before[j, k] > _CONTACT * smaller))

    if not any(collide(j, k, 1.0, 1.0) for j, k in pairs) and all(at(k, 1.0) is not None for k in growing):
        return {}

    limit = [1.0] * n
    stopped: set[int] = set()

    def first_collision(j: int, k: int) -> float | None:
        """The last fraction of growth before groups j and k collide, or None if they do not."""
        if not (({j, k} & growing) - stopped):
            return None
        clear = 0.0
        for step in range(1, _STEPS + 1):
            t = step / _STEPS
            if not collide(j, k, min(t, limit[j]), min(t, limit[k])):
                clear = t
                continue
            for _ in range(_BISECTIONS):
                middle = 0.5 * (clear + t)
                if collide(j, k, min(middle, limit[j]), min(middle, limit[k])):
                    t = middle
                else:
                    clear = middle
            return clear
        return None

    events = {pair: first_collision(*pair) for pair in pairs}
    while True:
        due = [(t, pair) for pair, t in events.items() if t is not None]
        if not due:
            break
        t, pair = min(due)
        stop = (set(pair) & growing) - stopped
        for k in stop:
            limit[k] = t
        stopped |= stop
        events[pair] = None
        for other in pairs:
            if other != pair and set(other) & stop:
                events[other] = first_collision(*other)
    return {k: limit[k] for k in stopped}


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
    overlap: str = "warn",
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
    overlap : {"warn", "limit", "raise"}
        What to do about components that would overlap:

        - ``"warn"`` (default): scale every component fully and warn.
        - ``"limit"``: scale a shrinking component fully and limit the growth of a growing one to the largest scaling
          without overlap, separately for every component.
        - ``"raise"``: scale every component fully and raise a ``ValueError``.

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

    Components overlap when geometries of different components share more area afterwards than before, by over
    1 % of the area of the smaller one; with ``overlap="warn"`` and ``"raise"`` this is reported. With
    ``overlap="limit"`` the growing components grow together, each by the same fraction of its change of area, until a
    component collides with another (an added overlap of over 0.0001 % of the smaller geometry); it keeps the size it
    has then, and the others go on. A component therefore does not reach its target area where there is no room for
    it. Shrinking can still make a component cover another one inside it, which is reported as with ``"warn"``.
    """
    return _prescale(
        geometries,
        values,
        target_density,
        components=components,
        distance_tolerance=distance_tolerance,
        polygon_components=polygon_components,
        overlap=overlap,
    )[0]


def _prescale(
    geometries: list,
    values: np.ndarray,
    target_density: float,
    *,
    components: list[list[int]] | None = None,
    distance_tolerance: float | None = None,
    polygon_components: list[list[int]] | None = None,
    overlap: str = "warn",
) -> tuple[list, list[tuple[list[int], float, tuple[float, float]]]]:
    """:func:`prescale_connected_components`, which also returns the scalings it applied."""
    from shapely import affinity

    if overlap not in ("warn", "limit", "raise"):
        raise ValueError(f"overlap must be 'warn', 'limit' or 'raise', got {overlap!r}")

    # the units that are grouped and scaled: the geometries, or their polygons
    units, row = list(geometries), np.arange(len(geometries))
    if polygon_components is not None:
        polygons, row, values = _split_polygons(geometries, values)
        units, components = list(polygons), polygon_components
    elif components is None:
        _, components = compute_connected_components(units, distance_tolerance)

    scaled = list(units)
    scalings = prescale_scalings(units, values, target_density, components=components)
    if overlap == "limit":
        scalings = _limit_growth(units, scalings, components)
    for indices, scale_factor, center in scalings:
        for idx in indices:
            scaled[idx] = affinity.scale(units[idx], scale_factor, scale_factor, origin=center)
    if scalings:
        _check_component_overlap(units, scaled, components, row, error=overlap == "raise")
    if polygon_components is None:
        return scaled, scalings

    result = list(geometries)
    for i in np.unique(row):
        members = np.flatnonzero(row == i)
        if any(scaled[k] is not units[k] for k in members):
            parts = [scaled[k] for k in members]
            single = geometries[i].geom_type == "Polygon"
            result[i] = parts[0] if single else shapely.MultiPolygon(parts)
    return result, scalings

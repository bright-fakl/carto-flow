"""
Pre-scaling of connected components on the sphere (``projection="sphere"`` with ``MorphOptions(component_scaling="prescale")``).

Every group of touching regions, or every given group of single polygons, is scaled about its center to its target
area (a group that grows: toward it, without overlapping another group), in the Lambert azimuthal equal-area
projection centered on the group. A point at angle ``t`` from the center moves to the angle ``t'`` with
``sin(t'/2) = f sin(t/2)`` along the same great circle, which multiplies every area by ``f**2``, so the group has its
target area exactly. The scaling is applied to the points of the regions.
"""

from __future__ import annotations

import math

import numpy as np
import shapely
from numpy.typing import NDArray

from .._map import cylinder
from ..geo_utils.components import periodic_components
from ..geo_utils.plane import RADIUS
from ..geo_utils.prescale import _check_component_overlap, _growth_limits, _partial_factor, _share_by_area
from ._regions import SphereRegions

__all__ = ["prescale_points", "prescale_sphere", "scale_unit_vectors"]

_TURN = 2.0 * math.pi * RADIUS
#: A growing group stays this far, as sin(t / 2) of the angle from its center, short of the antipode.
_FARTHEST = 0.999


def scale_unit_vectors(points: NDArray, center: NDArray, factor: float) -> NDArray:
    """Unit vectors scaled about *center* by *factor* in length (``factor**2`` in area), as in the azimuthal projection."""
    along = points @ center
    across = points - along[:, None] * center
    sine = np.linalg.norm(across, axis=1)
    half = np.sin(0.5 * np.arctan2(sine, along))  # sin(t / 2)
    new = 2.0 * np.arcsin(np.clip(factor * half, 0.0, 1.0))
    direction = np.divide(across, sine[:, None], out=np.zeros_like(across), where=sine[:, None] > 0)
    out = np.cos(new)[:, None] * center + np.sin(new)[:, None] * direction
    out[sine == 0] = np.where((along[sine == 0] > 0)[:, None], center, -center)  # the center, or its antipode
    return out


def _contains_antipode(geometries: list, center: NDArray) -> bool:
    x, y = RADIUS * math.atan2(-center[1], -center[0]), -RADIUS * center[2]
    points = shapely.points([(x + turn * _TURN, y) for turn in (-1, 0, 1)])
    return any(shapely.intersects(g, points).any() for g in geometries)


def prescale_sphere(
    rings: SphereRegions,
    geometries: list,
    values: NDArray,
    target_density: float,
    *,
    polygon_components: list[list[int]] | None = None,
    exact: bool = False,
) -> list[tuple[list[int], float, NDArray]]:
    """Scale every group of touching regions to its target area on the sphere, in place.

    Parameters
    ----------
    rings : SphereRegions
        The regions; the points that are scaled are moved.
    geometries : list
        The same regions as polygons in the plane, for the borders between regions.
    values : array
        Value of every region.
    target_density : float
        Value per unit of area on the sphere.
    polygon_components : list of list of int, optional
        Groups of single polygons to scale instead of the groups of touching regions, as indices into
        ``shapely.get_parts(geometries)``. The value of a region is shared among its polygons by area.
    exact : bool, optional
        Scale every group fully, and raise instead of warning when groups overlap. Without it, a group that grows stops
        where it would overlap another one, or before it reaches the antipode of its center.

    Returns
    -------
    list of (indices, scale factor, center)
        For every group that is scaled, the indices of its regions, the factor of length it is scaled by and the unit
        vector of its center. With *polygon_components*, the indices are polygon indices. Groups whose values are all
        zero are left as they are, and so are, without *exact*, groups that would grow and have no center or contain
        its antipode.

    A ``UserWarning`` is issued when regions or polygons of different groups overlap after the scaling by more than
    before it, by over 1 % of the area of the smaller one.

    Raises
    ------
    ValueError
        If a group that has to shrink, or with *exact* any group, has no center or contains the antipode of its center
        (it surrounds more than a hemisphere). With *exact*, also if groups overlap, or if a group would have to grow
        beyond the antipode of its center.
    """
    values = np.asarray(values, dtype=float)
    # the units that are grouped and scaled: the regions, or their polygons
    if polygon_components is None:
        units, ring_unit, unit_region = geometries, rings.ring_region, np.arange(len(geometries))
        areas = rings.compute_areas()
        groups = periodic_components(geometries, _TURN)
    else:
        units, unit_region = shapely.get_parts(np.asarray(geometries, dtype=object), return_index=True)
        ring_unit = rings.ring_polygon
        areas = rings.unit_areas(ring_unit, len(units))
        values = _share_by_area(values, areas, unit_region)
        groups = polygon_components
    centers = rings.unit_vectors(ring_unit, len(units))
    p = rings.coords
    scalings = []
    for group in groups:
        target = float(values[group].sum()) / target_density
        current = float(areas[group].sum())
        if current <= 0 or target <= 0:
            continue
        factor = math.sqrt(target / current)
        if abs(factor - 1.0) < 1e-8:
            continue
        optional = factor > 1.0 and not exact  # a group that may also stay as it is
        vector = centers[group].sum(axis=0)
        named = list(dict.fromkeys(int(unit_region[i]) for i in group))[:5]  # regions, for the messages
        if np.linalg.norm(vector) < 1e-9 * current / RADIUS**2:
            if optional:
                continue
            raise ValueError(
                f"projection='sphere': component_scaling='prescale' cannot scale the regions {named}: they have no center "
                "(they surround the earth evenly)"
            )
        center = vector / np.linalg.norm(vector)
        if _contains_antipode([units[i] for i in group], center):
            if optional:
                continue
            raise ValueError(
                f"projection='sphere': component_scaling='prescale' cannot scale the regions {named}: the group contains the "
                "antipode of its center, so it surrounds more than a hemisphere"
            )
        if factor > 1.0:
            # sin(t / 2) of the point farthest from the center, times the factor, stays below 1
            vertex_unit = np.repeat(ring_unit, np.diff(rings.ring_offsets))
            along = p[np.isin(vertex_unit, group)] @ center
            reach = math.sqrt(max(0.0, (1.0 - float(along.min())) / 2.0))
            if factor * reach >= _FARTHEST:
                if exact:
                    raise ValueError(
                        f"projection='sphere': component_scaling='prescale-exact' cannot scale the regions {named}: "
                        "they would grow beyond the antipode of their center"
                    )
                factor = _FARTHEST / reach
                if factor <= 1.0:
                    continue
        scalings.append((list(group), factor, center))

    if not exact:
        scalings = _limit_sphere_growth(rings, scalings, groups, ring_unit, len(units), polygon_components is not None)
    if scalings:
        _apply(rings, scalings, ring_unit)
        scaled = rings.geometries() if polygon_components is None else rings.polygons()
        _check_component_overlap(units, scaled, groups, unit_region, _TURN, error=exact)
    return scalings


def _subset(rings: SphereRegions, members: list[int], by_polygon: bool) -> SphereRegions:
    """The rings of some regions, or of some polygons as regions of their own."""
    offsets = rings.layout.region_offsets
    if by_polygon:
        polygons = np.asarray(members)
        counts: NDArray = np.ones(len(members), dtype=np.int64)
        single: NDArray = np.ones(len(members), dtype=bool)
    else:
        polygons = np.concatenate([np.arange(offsets[g], offsets[g + 1]) for g in members])
        counts = np.diff(offsets)[members]
        single = rings.layout.single[members]
    return rings.subset(polygons, counts, single)


def _limit_sphere_growth(
    rings: SphereRegions,
    scalings: list,
    groups: list[list[int]],
    ring_unit: NDArray,
    n_units: int,
    by_polygon: bool,
) -> list:
    """The scalings with the growth of every group limited to the largest one without overlap."""
    scaling_of = {tuple(members): (factor, center) for members, factor, center in scalings}
    all_groups = [list(members) for members in groups]
    listed = {i for members in all_groups for i in members}
    all_groups += [[i] for i in range(n_units) if i not in listed]
    full = [scaling_of.get(tuple(members)) for members in all_groups]
    growing = {k for k, found in enumerate(full) if found is not None and found[0] > 1.0}

    def place(k: int, fraction: float) -> np.ndarray | None:
        part = _subset(rings, all_groups[k], by_polygon)
        found = full[k]
        if found is not None:
            factor, center = found
            scale = _partial_factor(factor, fraction)
            part.place(scale_unit_vectors(part.coords, center, scale), np.full(len(part.ring_areas), scale**2))
        return shapely.make_valid(np.asarray(part.geometries(), dtype=object))

    limits = _growth_limits(len(all_groups), growing, place, period=_TURN, samples=(0.0, 0.25, 0.5, 0.75, 1.0))
    result = []
    for members, factor, center in scalings:
        k = all_groups.index(list(members))
        if k in limits:
            factor = _partial_factor(factor, limits[k])
            if factor - 1.0 < 1e-8:
                continue
        result.append((members, factor, center))
    return result


def _apply(rings: SphereRegions, scalings: list, ring_unit: NDArray) -> None:
    """Move the vertices of every scaled group, and follow the areas of its rings."""
    scaling_of_unit = {i: s for s, (group, _, _) in enumerate(scalings) for i in group}
    ring_scaling = np.array([scaling_of_unit.get(int(u), -1) for u in ring_unit])
    vertex_scaling = np.repeat(ring_scaling, np.diff(rings.ring_offsets))
    coords = rings.coords.copy()
    factors = np.ones(len(ring_unit))
    for s, (_, factor, center) in enumerate(scalings):
        coords[vertex_scaling == s] = scale_unit_vectors(coords[vertex_scaling == s], center, factor)
        factors[ring_scaling == s] = factor**2
    rings.place(coords, factors)


def prescale_points(xy: NDArray, geometries: list, scalings: list) -> NDArray:
    """Points of the plane, each moved with the group of the region that contains it, as :func:`prescale_sphere` moves it.

    Parameters
    ----------
    xy : array of shape (n, 2)
        Points (landmark vertices, displacement coordinates) in the plane; ``x`` may continue beyond the edges.
    geometries : list
        The regions before the pre-scaling, as polygons in the plane, that the scalings index: for scalings of
        ``polygon_components``, the polygons ``shapely.get_parts(geometries)``.
    scalings : list
        The result of :func:`prescale_sphere`.

    Returns
    -------
    array of shape (n, 2)
        The moved points, each on the turn of the earth it was given on. A point outside every region, or in a group
        that is not scaled, stays where it is.
    """
    out = np.array(xy, dtype=float)
    if not scalings or not len(out):
        return out
    scaling_of_region = {i: s for s, (group, _, _) in enumerate(scalings) for i in group}
    tree = shapely.STRtree(np.asarray(geometries, dtype=object))
    wrapped = out[:, 0] - _TURN * np.round(out[:, 0] / _TURN)
    found = np.full(len(out), -1)
    for turn in (0, -1, 1):  # regions next to an edge of the plane continue beyond it
        points, regions = tree.query(shapely.points(wrapped + turn * _TURN, out[:, 1]), predicate="intersects")
        for point, region in zip(points, regions, strict=True):
            if found[point] < 0:
                found[point] = scaling_of_region.get(int(region), -1)
    unit = cylinder.to_unit(out)
    for s, (_, factor, center) in enumerate(scalings):
        members = found == s
        if not members.any():
            continue
        q = scale_unit_vectors(unit[members], center, factor)
        x = RADIUS * np.arctan2(q[:, 1], q[:, 0])
        out[members, 0] = x + _TURN * np.round((out[members, 0] - x) / _TURN)
        out[members, 1] = RADIUS * np.clip(q[:, 2], -1.0, 1.0)
    return out

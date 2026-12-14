"""
Pre-scaling of connected components on the sphere (``projection="sphere"`` with ``MorphOptions(component_scaling="prescale")``).

Every group of touching regions, or every given group of single polygons, is scaled about its center to its target
area, in the Lambert azimuthal equal-area projection centered on the group. A point at angle ``t`` from the center moves to the angle ``t'`` with
``sin(t'/2) = f sin(t/2)`` along the same great circle, which multiplies every area by ``f**2``, so the group has its
target area exactly. The scaling is applied to the rings of a :class:`SphereRings`.
"""

from __future__ import annotations

import math

import numpy as np
import shapely
from numpy.typing import NDArray

from ..geo_utils.components import periodic_components
from ..geo_utils.prescale import _share_by_area, _warn_component_overlap
from .sphere import RADIUS
from .sphere_rings import SphereRings, _ring_areas, _same_turn, _unit

__all__ = ["prescale_points", "prescale_sphere", "scale_unit_vectors"]

_TURN = 2.0 * math.pi * RADIUS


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


def _ring_vectors(rings: SphereRings, ring_unit: NDArray, n_units: int) -> NDArray:
    """For every unit (region or polygon), the integral of the unit vector over it (area in steradians times centroid)."""
    p = _unit(rings.coords)
    _, turns = _ring_areas(rings.coords[:, 0], rings.coords[:, 1], rings.ring_off, rings.exterior)
    total = np.zeros((n_units, 3))
    for r in range(len(rings.ring_off) - 1):
        ring = p[rings.ring_off[r] : rings.ring_off[r + 1]]
        if turns[r] != 0:  # the ring closes along the pole
            pole = np.sign(turns[r]) * (1.0 if rings.exterior[r] else -1.0)
            ring = np.vstack([ring, [0.0, 0.0, pole]])
        a, b = ring, np.roll(ring, -1, axis=0)
        cross = np.cross(a, b)
        norm = np.linalg.norm(cross, axis=1)
        angle = np.arctan2(norm, np.einsum("ij,ij->i", a, b))
        ok = norm > 1e-15
        total[ring_unit[r]] += 0.5 * (angle[ok, None] * cross[ok] / norm[ok, None]).sum(axis=0)
    return total


def _contains_antipode(geometries: list, center: NDArray) -> bool:
    x, y = RADIUS * math.atan2(-center[1], -center[0]), -RADIUS * center[2]
    points = shapely.points([(x + turn * _TURN, y) for turn in (-1, 0, 1)])
    return any(shapely.intersects(g, points).any() for g in geometries)


def prescale_sphere(
    rings: SphereRings,
    geometries: list,
    values: NDArray,
    target_density: float,
    *,
    polygon_components: list[list[int]] | None = None,
) -> list[tuple[list[int], float, NDArray]]:
    """Scale every group of touching regions to its target area on the sphere, in place.

    Parameters
    ----------
    rings : SphereRings
        The regions; the coordinates of the rings that are scaled are replaced.
    geometries : list
        The same regions as polygons in the plane, for the borders between regions.
    values : array
        Value of every region.
    target_density : float
        Value per unit of area on the sphere.
    polygon_components : list of list of int, optional
        Groups of single polygons to scale instead of the groups of touching regions, as indices into
        ``shapely.get_parts(geometries)``. The value of a region is shared among its polygons by area.

    Returns
    -------
    list of (indices, scale factor, center)
        For every group that is scaled, the indices of its regions, the factor of length it is scaled by and the unit
        vector of its center. With *polygon_components*, the indices are polygon indices. Only groups whose target
        area is smaller than their area are scaled; groups that would grow, and groups whose values are all zero, are
        left as they are.

    A ``UserWarning`` is issued when regions or polygons of different groups overlap after the scaling by more than
    before it, by over 1 % of the area of the smaller one.

    Raises
    ------
    ValueError
        If a group contains the antipode of its center (it surrounds more than a hemisphere).
    """
    values = np.asarray(values, dtype=float)
    # the units that are grouped and scaled: the regions, or their polygons
    if polygon_components is None:
        units, ring_unit, unit_region = geometries, rings.ring_geom, np.arange(len(geometries))
        areas = rings.compute_areas()
        groups = periodic_components(geometries, _TURN)
    else:
        units, unit_region = shapely.get_parts(np.asarray(geometries, dtype=object), return_index=True)
        ring_unit = np.repeat(np.arange(len(units)), np.diff(rings.poly_off))
        ring_areas = _ring_areas(rings.coords[:, 0], rings.coords[:, 1], rings.ring_off, rings.exterior)[0]
        areas = np.bincount(ring_unit, ring_areas + rings.whole * 4.0 * math.pi * RADIUS**2, minlength=len(units))
        values = _share_by_area(values, areas, unit_region)
        groups = polygon_components
    centers = _ring_vectors(rings, ring_unit, len(units))
    p = _unit(rings.coords)
    scalings = []
    for group in groups:
        target = float(values[group].sum()) / target_density
        current = float(areas[group].sum())
        if current <= 0 or target <= 0:
            continue
        factor = math.sqrt(target / current)
        if factor > 1.0 - 1e-8:
            continue
        vector = centers[group].sum(axis=0)
        named = list(dict.fromkeys(int(unit_region[i]) for i in group))[:5]  # regions, for the messages
        if np.linalg.norm(vector) < 1e-9 * current / RADIUS**2:
            raise ValueError(
                f"projection='sphere': component_scaling='prescale' cannot scale the regions {named}: they have no center "
                "(they surround the earth evenly)"
            )
        center = vector / np.linalg.norm(vector)
        if _contains_antipode([units[i] for i in group], center):
            raise ValueError(
                f"projection='sphere': component_scaling='prescale' cannot scale the regions {named}: the group contains the "
                "antipode of its center, so it surrounds more than a hemisphere"
            )
        scalings.append((list(group), factor, center))

    if scalings:
        _apply(rings, scalings, p, ring_unit)
        scaled = rings.geometries() if polygon_components is None else rings.polygons()
        _warn_component_overlap(units, scaled, groups, unit_region, _TURN)
    return scalings


def _apply(rings: SphereRings, scalings: list, p: NDArray, ring_unit: NDArray) -> None:
    new_rings = []
    scaling_of_unit = {i: s for s, (group, _, _) in enumerate(scalings) for i in group}
    for r in range(len(rings.ring_off) - 1):
        a, b = rings.ring_off[r], rings.ring_off[r + 1]
        found = scaling_of_unit.get(int(ring_unit[r]))
        if found is None:
            new_rings.append(rings.coords[a:b])
            continue
        _, factor, center = scalings[found]
        q = scale_unit_vectors(p[a:b], center, factor)
        xy = np.column_stack([RADIUS * np.arctan2(q[:, 1], q[:, 0]), RADIUS * np.clip(q[:, 2], -1.0, 1.0)])
        cleaned = SphereRings._clean(xy, bool(rings.exterior[r]))
        if cleaned is None:
            raise ValueError(
                f"projection='sphere': component_scaling='prescale' reduces region {int(rings.ring_geom[r])} to a point"
            )
        new_rings.append(cleaned)
    rings.ring_off = np.concatenate([[0], np.cumsum([len(r) for r in new_rings])]).astype(np.int64)
    rings.coords = np.vstack(new_rings)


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
    unit = _unit(out)
    for s, (_, factor, center) in enumerate(scalings):
        members = found == s
        if not members.any():
            continue
        q = scale_unit_vectors(unit[members], center, factor)
        x = RADIUS * np.arctan2(q[:, 1], q[:, 0])
        out[members, 0] = [_same_turn(a, b) for a, b in zip(x, out[members, 0], strict=True)]
        out[members, 1] = RADIUS * np.clip(q[:, 2], -1.0, 1.0)
    return out

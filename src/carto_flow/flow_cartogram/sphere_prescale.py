"""
Pre-scaling of connected components on the sphere (``projection="sphere"`` with ``MorphOptions(prescale_components=True)``).

Every group of touching regions is scaled about its center to its target area, in the Lambert azimuthal equal-area
projection centered on the group. A point at angle ``t`` from the center moves to the angle ``t'`` with
``sin(t'/2) = f sin(t/2)`` along the same great circle, which multiplies every area by ``f**2``, so the group has its
target area exactly. The scaling is applied to the rings of a :class:`SphereRings`.
"""

from __future__ import annotations

import math

import numpy as np
import shapely
from numpy.typing import NDArray

from ..geo_utils.adjacency import contact_tolerance, find_bordering_pairs
from ..geo_utils.prescale import _union_find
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


def _ring_vectors(rings: SphereRings) -> NDArray:
    """For every region, the integral of the unit vector over the region (area in steradians times the centroid)."""
    p = _unit(rings.coords)
    _, turns = _ring_areas(rings.coords[:, 0], rings.coords[:, 1], rings.ring_off, rings.exterior)
    total = np.zeros((len(rings.geom_off) - 1, 3))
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
        total[rings.ring_geom[r]] += 0.5 * (angle[ok, None] * cross[ok] / norm[ok, None]).sum(axis=0)
    return total


def _components(geometries: list, n: int) -> list[list[int]]:
    """Groups of regions that share a border, also across the antimeridian."""
    tolerance = contact_tolerance(geometries)
    bounds = shapely.bounds(np.asarray(geometries, dtype=object))
    # a copy of the regions next to an edge of the plane, moved by one turn to the other edge
    east = np.flatnonzero(bounds[:, 2] > _TURN / 2.0 - 2.0 * tolerance)
    west = np.flatnonzero(bounds[:, 0] < -_TURN / 2.0 + 2.0 * tolerance)
    copies = [
        shapely.transform(geometries[i], lambda c, s=s: c + np.array([s * _TURN, 0.0]))
        for s, side in ((-1, east), (1, west))
        for i in side
    ]
    owner = np.concatenate([np.arange(n), east, west])
    pairs = find_bordering_pairs(list(geometries) + copies, buffer=tolerance, min_length=tolerance)
    links = {(min(owner[i], owner[j]), max(owner[i], owner[j])) for i, j, _ in pairs if owner[i] != owner[j]}
    return _union_find(n, [(int(i), int(j), 0.0) for i, j in sorted(links)])


def _contains_antipode(geometries: list, center: NDArray) -> bool:
    x, y = RADIUS * math.atan2(-center[1], -center[0]), -RADIUS * center[2]
    points = shapely.points([(x + turn * _TURN, y) for turn in (-1, 0, 1)])
    return any(shapely.intersects(g, points).any() for g in geometries)


def prescale_sphere(
    rings: SphereRings, geometries: list, values: NDArray, target_density: float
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

    Returns
    -------
    list of (indices, scale factor, center)
        For every group that is scaled, the indices of its regions, the factor of length it is scaled by and the unit
        vector of its center. Only groups whose target area is smaller than their area are scaled; groups that would
        grow, and groups whose values are all zero, are left as they are.

    Raises
    ------
    ValueError
        If a group contains the antipode of its center (it surrounds more than a hemisphere).
    """
    n = len(geometries)
    values = np.asarray(values, dtype=float)
    areas = rings.compute_areas()
    centers = _ring_vectors(rings)
    p = _unit(rings.coords)
    scalings = []
    for group in _components(geometries, n):
        target = float(values[group].sum()) / target_density
        current = float(areas[group].sum())
        if current <= 0 or target <= 0:
            continue
        factor = math.sqrt(target / current)
        if factor > 1.0 - 1e-8:
            continue
        vector = centers[group].sum(axis=0)
        if np.linalg.norm(vector) < 1e-9 * current / RADIUS**2:
            raise ValueError(
                f"projection='sphere': prescale_components cannot scale the regions {group[:5]}: they have no center "
                "(they surround the earth evenly)"
            )
        center = vector / np.linalg.norm(vector)
        if _contains_antipode([geometries[i] for i in group], center):
            raise ValueError(
                f"projection='sphere': prescale_components cannot scale the regions {group[:5]}: the group contains the "
                "antipode of its center, so it surrounds more than a hemisphere"
            )
        scalings.append((list(group), factor, center))

    if scalings:
        _apply(rings, scalings, p)
    return scalings


def _apply(rings: SphereRings, scalings: list, p: NDArray) -> None:
    new_rings = []
    scaling_of_region = {i: s for s, (group, _, _) in enumerate(scalings) for i in group}
    for r in range(len(rings.ring_off) - 1):
        a, b = rings.ring_off[r], rings.ring_off[r + 1]
        found = scaling_of_region.get(int(rings.ring_geom[r]))
        if found is None:
            new_rings.append(rings.coords[a:b])
            continue
        _, factor, center = scalings[found]
        q = scale_unit_vectors(p[a:b], center, factor)
        xy = np.column_stack([RADIUS * np.arctan2(q[:, 1], q[:, 0]), RADIUS * np.clip(q[:, 2], -1.0, 1.0)])
        cleaned = SphereRings._clean(xy, bool(rings.exterior[r]))
        if cleaned is None:
            raise ValueError(
                f"projection='sphere': prescale_components reduces region {int(rings.ring_geom[r])} to a point"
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
        The regions before the pre-scaling, as polygons in the plane.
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

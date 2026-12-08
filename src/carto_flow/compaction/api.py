"""Public function of the compaction: ``compact_coverage``.

Problem
-------
Administrative maps have irregular regions: long coasts, thin panhandles, narrow strips. A *compact* region is
close to a disk. ``compact_coverage`` makes the regions of a map rounder while every region keeps its area, and
neighbors keep sharing their borders, so no gaps or overlaps open.

Idea
----
Regions are treated like soap bubbles. A soap film shortens its length and pulls itself round, and the films between
neighboring bubbles move together. The function does the same with the borders of the map: it moves them so that the
total boundary length gets shorter, with two counter-forces that keep the result close to the input (a pull of every
point toward its original position and a pull of the coast toward the original outline) and one hard rule, that every
region keeps its target area.

Steps
-----
1. Validate the input and compute the target area of each region (the input areas, or the areas from ``target_areas``).
   This module does only this and the final area check; the work is in the modules below.
2. ``mesh.build_mesh``: turn the borders into a mesh of vertices that are shared between neighboring regions. Moving
   a vertex then moves every border through it, so neighbors cannot separate or overlap.
3. ``engine.compact``: approach the requested parameters in five steps; in each, repeat rounds of (a)
   ``solver.solve``, which moves the vertices to the target areas and then lowers the energy of ``problem.Problem``
   with the areas held, and (b) ``surgery``, which changes the neighbor relations where a border has become as short
   as its release length or the walls of a thin arm have met.
4. ``islands.assemble``: build the output polygons and place the small detached parts (islands) back in the water.
5. Compare the areas of the result with the targets and warn if a region is more than 1 % off.

Modules
-------
``mesh`` (shared-border mesh), ``problem`` (energy, constraints, which borders may be released), ``solver``
(minimization), ``surgery`` (neighbor exchanges, zips of collapsed arms), ``engine`` (continuation and rounds),
``islands`` (output polygons), ``_kernels`` (compiled inner loops).
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import shapely

from ..geo_utils.validity import check_input
from .engine import compact

if TYPE_CHECKING:
    import geopandas as gpd
    from numpy.typing import ArrayLike

__all__ = ["compact_coverage"]

_AREA_TOLERANCE = 0.01
_MAX_AREA_CHANGE = 1.5  # larger requested changes of a region's area distort the shapes and change neighbors
# A shared border costs 1 - 0.8 * adhesion stretches of coast: from 1.8 at adhesion -1 to 0.2 at +1. At a cost of 2
# a border costs as much as the two coasts it would turn into, and regions would part along the coast without limit;
# at 0 regions would merge into one lump without resistance.
_ADHESION_COST = 0.8


def compact_coverage(
    gdf: gpd.GeoDataFrame,
    strength: float = 0.3,
    coast_weight: float = 30.0,
    adhesion: float = 0.0,
    release: float = 0.05,
    allow_split: bool = False,
    *,
    target_areas: str | ArrayLike | None = None,
) -> gpd.GeoDataFrame:
    """Make the regions of a polygon coverage more compact while holding their areas.

    The shared borders and the coast move as if under surface tension: boundaries shorten and regions become
    rounder, while every region keeps its area. Borders that tension shortens to the release length are released,
    so some neighbors part and others meet, and arms whose walls tension has pulled together are cut.

    The function minimizes one number, the energy

    ``(1 - strength) * E_position + strength * E_tension + coast_weight * E_coast``,

    where ``E_position`` is the mean squared distance of the mesh vertices from their original positions, ``E_tension``
    is the boundary length (a shared border counts ``1 - 0.8 * adhesion`` times, a stretch of coast once), divided by
    the total circumference of disks that have the target areas, and ``E_coast`` is the mean squared distance of the
    coast from the original outline. Every region keeps its target area throughout. A common measure of
    compactness is ``4 * pi * area / perimeter ** 2``, which is 1 for a disk; the function does not compute it.

    The requested ``strength`` and ``adhesion`` are reached in five steps from the input: at step t (0.2, 0.4, ...,
    1) the strength is ``t * strength`` and a shared border costs ``1 - 0.8 * t * adhesion``. Each step minimizes the energy and
    changes the neighbors until no change is pending, and the next step starts from its result.

    Parameters
    ----------
    gdf : GeoDataFrame
        Polygons or multipolygons that form a coverage: no overlaps, and neighbors share their borders exactly. Use a
        projected coordinate system.
    strength : float, default=0.3
        Greater than 0 and at most 1: the weight of boundary tension against the pull of every point toward its
        original position, which has the weight ``1 - strength``. With 0.05 the map changes little; with 1 only
        tension and the coast pull act and the regions approach soap bubbles.
    coast_weight : float, default=30.0
        Additional pull of the coast toward the original outline, 0 or more. Large values keep coastline detail and
        limit compaction; 0 lets the coast move as freely as borders do. A vertex of the coast is pulled to the nearest
        point of the original outline, so it may slide along the outline.
    adhesion : float, default=0.0
        Between -1 and 1: how strongly neighbors hold together. A shared border costs ``1 - 0.8 * adhesion``
        stretches of coast: as much as one with 0, 1.8 times as much with -1, 0.2 times as much with 1. Negative
        values shorten the shared borders and lengthen the coast, so regions part along the coast, touch along
        shorter borders and more borders are released. Positive values lengthen the shared borders and shorten the
        coast, so the map rounds into one lump. Only the tension term weighs the cost, so the effect grows with
        ``strength``. At the default strength the total border length of a map is about 2 to 5 % shorter at -1 and
        4 to 13 % longer at 1 than at 0, and the coast changes by less than 3 %. At ``strength=1`` with
        ``coast_weight=0`` the border length is 7 to 18 % shorter at -1 and 7 to 22 % longer at 1, and the coast 13
        to 25 % longer at -1 and 6 to 14 % shorter at 1.
    release : float, default=0.05
        Between 0.01 and 0.2: when a link between regions is cut, relative to the square root of the target area. A
        border that may be released is released when tension has shortened it to ``release`` times the square root
        of the target area of the smaller of its two regions; until then the energy holds it at that length. A thin
        arm is cut where tension has pulled its two walls closer than ``release / 2`` times the square root of the
        target area of its region. Larger values cut links sooner.
    allow_split : bool, default=False
        Whether the last land connection between two regions may be broken. A land connection is a border that
        has open water (coast) at both of its ends; by default such a border is never released.
    target_areas : str or array-like, optional
        Advanced. Column name, or one positive value per row, to which the areas are made proportional; the total
        area stays that of the input. For adjustments of areas that are already close, such as the remaining errors
        of a flow cartogram. It does not replace a cartogram algorithm: large changes distort the shapes and change
        neighbors. By default every region keeps its area.

    Returns
    -------
    GeoDataFrame
        A copy of ``gdf`` with the compacted geometries.

    Raises
    ------
    ValueError
        For empty, invalid or non-polygon geometries, unusable target values, or parameters out of range.

    Warns
    -----
    UserWarning
        If the input is not a clean coverage or in geographic coordinates, if ``target_areas`` changes the area of a
        region by more than a factor of 1.5, or if a region misses its area by more than 1 %.

    Notes
    -----
    Coastlines and borders are resampled at about 1/20 of the square root of the mean region area (for a mean area of
    10,000 km2 that is 5 km), so finer detail is lost. Small rings get a finer spacing, so that they keep about 24
    vertices. Small detached parts keep their shape: a part that shares no border with another region, is not the
    largest part of its region and is smaller than 1 % of its region is not meshed; it moves with the nearest mesh
    vertex and is placed at the nearest position in open water that keeps a gap from other land. The method is meant
    for maps of the size of countries or states; run time grows faster than linearly with the number of regions.

    With the default ``release`` a border is released when tension has shortened it to 1/20 of the square root of
    the target area of the smaller of its two regions (2.5 km for a region of 2,500 km2), and the new border between
    the regions at its ends is 1.5 times as long. The decision is made on the shape at the end of a descent. Borders
    that may not be released keep at least half of the smaller of their length at the start of the round and a tenth
    of the square root of the target area at their vertices. Thin parts that the input already has stay as long as
    tension leaves their walls apart.

    Examples
    --------
    >>> from carto_flow import compact_coverage
    >>> compacted = compact_coverage(states, strength=0.3)  # doctest: +SKIP
    """
    if not 0 < strength <= 1:
        raise ValueError(f"strength must be greater than 0 and at most 1, got {strength}")
    if not coast_weight >= 0:
        raise ValueError(f"coast_weight must be 0 or more, got {coast_weight}")
    if not -1 <= adhesion <= 1:
        raise ValueError(f"adhesion must be between -1 and 1, got {adhesion}")
    if not 0.01 <= release <= 0.2:
        raise ValueError(f"release must be between 0.01 and 0.2, got {release}")
    if len(gdf) == 0:
        raise ValueError("gdf has no rows")
    values: Any = target_areas
    if target_areas is not None and not isinstance(target_areas, str):
        values = np.asarray(target_areas)
        if values.shape != (len(gdf),):
            raise ValueError(f"target_areas needs one value per row: got {values.shape} for {len(gdf)} rows")
    check_input(gdf, values, coverage=True)
    geometries = shapely.force_2d(np.asarray(gdf.geometry.values, dtype=object))
    if not np.isin(shapely.get_type_id(geometries), (3, 6)).all():
        raise ValueError("compact_coverage needs Polygon or MultiPolygon geometries")
    areas = shapely.area(geometries)
    if target_areas is None:
        targets = areas
    else:
        values = np.asarray(gdf[values] if isinstance(values, str) else values, dtype=float)
        targets = values / values.sum() * areas.sum()
        change = np.maximum(targets / areas, areas / targets)
        if change.max() > _MAX_AREA_CHANGE:
            worst = int(np.argmax(change))
            warnings.warn(
                f"target_areas changes the area of {int((change > _MAX_AREA_CHANGE).sum())} of {len(gdf)} regions by "
                f"more than a factor of {_MAX_AREA_CHANGE} (most: row {gdf.index[worst]!r}, "
                f"{targets[worst] / areas[worst]:.2f} times its area). Expect distorted shapes and changed neighbors; "
                "compact_coverage is meant for areas that are already close, for example after a flow cartogram.",
                UserWarning,
                stacklevel=2,
            )

    result = compact(
        list(geometries),
        targets,
        strength,
        coast_weight,
        1 - _ADHESION_COST * adhesion,
        release,
        allow_split,
    )

    errors = np.abs(shapely.area(np.asarray(result.geometries, dtype=object)) / targets - 1)
    if errors.max() > _AREA_TOLERANCE:
        worst = int(np.argmax(errors))
        warnings.warn(
            f"{int((errors > _AREA_TOLERANCE).sum())} of {len(gdf)} regions miss their area by more than "
            f"{_AREA_TOLERANCE:.0%} (worst: row {gdf.index[worst]!r}, {errors[worst]:.1%}).",
            UserWarning,
            stacklevel=2,
        )
    out = gdf.copy()
    out[out.geometry.name] = type(gdf.geometry)(result.geometries, index=gdf.index, crs=gdf.crs)
    return out

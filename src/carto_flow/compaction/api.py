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
4. ``islands.assemble``: build the output polygons and place the parts that are not meshed (islands) back in the water.
5. Compare the areas of the result with the targets and warn if a region is more than 1 % off.

Modules
-------
``mesh`` (shared-border mesh), ``problem`` (energy, constraints, which borders may be released), ``solver``
(minimization), ``surgery`` (neighbor exchanges, zips of collapsed arms), ``engine`` (continuation and rounds),
``islands`` (output polygons), ``merge`` (parts that touch), ``removal`` (small parts to remove), ``points`` (positions of regions collapsed to a point), ``_kernels`` (compiled inner
loops).
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import shapely

from .._map import SPHERE, Map, read, read_polygons, sphere, view
from .._result_input import CartogramInput, read_input, sphere_map, uncrossed
from ..flow_cartogram.cartogram import Cartogram
from ..flow_cartogram.options import MorphStatus
from ..flow_cartogram.workflow import CartogramWorkflow
from ..geo_utils.landmark_sets import check_sets, join_geometries, split_geometries
from ..geo_utils.plane import to_plane
from ..geo_utils.projection import resolve_projection, warn_off_the_map
from ..geo_utils.sphere import DEFAULT_DENSIFY, ellipsoid_parameters, to_lonlat
from ..geo_utils.validity import (
    check_input,
    check_landmarks,
    collapsed_indices,
    collections_to_polygons,
    reject_points_with_value,
)
from ..voronoi_cartogram.result import VoronoiCartogram
from .engine import compact
from .merge import parse_contact
from .points import carry, mesh_parts
from .removal import parse_part_limit
from .result import CompactedCoverage
from .sphere import compact_landmasses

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


def _coast_weight(pull: float) -> float:
    """The weight of the coast terms in the energy for ``coast_pull``. At the weight ``w`` and ``strength=1``, ``n``
    waves around the outline of a round region keep at least about the share ``1 / (1 + pi * (n**2 - 1) / (2 * w))`` of
    their height. With ``w = 2 * pi**2 * pull / (1 - pull)`` the share is close to ``pull`` at ``n = 4``, where a bulge
    is about 0.4 times as wide as the region.
    """
    return 2 * np.pi**2 * pull / (1 - pull)


def _flow_values(data: Any) -> np.ndarray | None:
    """The values of a flow cartogram result, which are proportional to the areas that it aims at. None for other
    input, for a flow result that was not morphed and for one without a usable value column.
    """
    result = data.last if isinstance(data, CartogramWorkflow) else data
    if not isinstance(result, Cartogram) or result.status == MorphStatus.ORIGINAL:
        return None
    frame, column = result._source_gdf, result._value_column
    if frame is None or column not in frame.columns:
        return None
    values = np.asarray(pd.to_numeric(frame[column], errors="coerce"), dtype=float)
    usable = np.isfinite(values).all() and (values >= 0).all() and values.sum() > 0
    return values if usable else None


def _warn_missed_areas(errors: np.ndarray, index: Any) -> None:
    if errors.max() > _AREA_TOLERANCE:
        worst = int(np.argmax(errors))
        warnings.warn(
            f"{int((errors > _AREA_TOLERANCE).sum())} of {len(errors)} regions miss their area by more than "
            f"{_AREA_TOLERANCE:.0%} (worst: row {index[worst]!r}, {errors[worst]:.1%}).",
            UserWarning,
            stacklevel=3,
        )


def _warn_many_parts(extra: int, regions: int) -> None:
    if extra > regions:
        warnings.warn(
            f"{extra} detached parts besides one per region are shaped, more than there are regions ({regions}); the "
            "run time and memory grow with their number. min_part_area removes small ones, for example "
            'min_part_area="100 km2".',
            UserWarning,
            stacklevel=3,
        )


def _warn_blocked(rows: Any) -> None:
    if len(rows):
        warnings.warn(
            "The compaction stopped early: boundaries that lie very close together, or a very short border, block "
            "further steps, so the regions connected to them may have changed less than asked (at rows "
            f"{list(rows[:10])!r}). Look for very short borders or very small or thin parts there.",
            UserWarning,
            stacklevel=3,
        )


def _input(data: Any) -> tuple[CartogramInput, Map | None, Any]:
    """The regions of the argument of :func:`compact_coverage`; for a result, also the map of the sphere that it has
    and the coordinates that it was computed in.
    """
    if not hasattr(data, "to_geodataframe"):
        return CartogramInput(data), None, None
    result = data.last if isinstance(data, CartogramWorkflow) else data
    with warnings.catch_warnings():
        # the polygons of the table stand for the columns and the checks; the borders come from the map
        warnings.simplefilter("ignore", UserWarning)
        source = read_input(result, "auto")
    return source, sphere_map(result), result.projection


def _check_values(gdf: Any, values: Any) -> None:
    """The check of ``target_areas`` on the sphere for a result, whose regions are not read again for a check."""
    if values is None:
        return
    if isinstance(values, str) and values not in gdf.columns:
        raise ValueError(f"column {values!r} not found in the GeoDataFrame.")
    array = np.asarray(gdf[values] if isinstance(values, str) else values, dtype=float)
    bad = ~np.isfinite(array) | (array <= 0)
    if bad.any():
        raise ValueError(f"missing, infinite, negative or zero values at rows {gdf.index[bad].tolist()[:10]!r}")


def _warn_empty(geometries: np.ndarray, index: Any) -> None:
    empty = np.flatnonzero(shapely.is_empty(geometries))
    if len(empty):
        warnings.warn(
            f"{len(empty)} of {len(geometries)} regions are returned with an empty geometry (at rows "
            f"{list(index[empty][:10])!r}).",
            UserWarning,
            stacklevel=3,
        )


def compact_coverage(
    gdf: gpd.GeoDataFrame | Cartogram | CartogramWorkflow | VoronoiCartogram | CompactedCoverage,
    strength: float = 0.3,
    *,
    coast_pull: float = 0.6,
    adhesion: float = 0.0,
    release: float = 0.05,
    coast_floor: float = 0.0,
    allow_split: bool = False,
    target_areas: str | ArrayLike | None = None,
    merge_parts: bool | float | str = False,
    min_part_area: float | str | None = None,
    landmarks: dict[str, gpd.GeoDataFrame] | None = None,
    projection: Any = "auto",
) -> CompactedCoverage:
    """Make the regions of a polygon coverage rounder while every region keeps its area.

    Borders and coasts are treated like soap films: they pull themselves shorter, and regions become rounder.
    Two counter-forces keep the result recognizable: every point is pulled toward its original position, and the
    coast is pulled toward the original outline, also toward the parts of it that no land covers any more. Neighbors keep sharing their borders, so no
    gaps or overlaps open.

    When tension shortens a border until it is very short, the border is released: its two regions part, and the
    two regions at its ends become neighbors. When tension pulls the two walls of a thin arm together, the arm is
    cut, unless the pull of the coast holds it. Compaction changes shapes only; sizing regions by data is the task
    of a cartogram.

    The function minimizes the energy

    ``(1 - strength) * E_position + strength * E_tension + w * (E_coast + E_lost)``

    with ``w = 2 * pi**2 * coast_pull / (1 - coast_pull)``, while every region keeps its target area. ``E_tension`` is the total boundary length relative to the total
    circumference of disks with the target areas (a stretch of coast counts once, a shared border counts
    ``1 - 0.8 * adhesion`` times; with ``coast_floor``, the coast that a region lacks below its floor is added). ``E_position`` is the mean squared distance of the boundary vertices from their
    original positions. ``E_coast`` is the squared distance of the coast from the original
    outline, integrated along the whole coast (the lines between the vertices count as well as the vertices), in units
    of the target area of its region, and divided by the total length of all boundaries. ``E_lost`` is measured in the
    other direction: it is the squared distance from the original outline to the coast, integrated along the parts of
    the outline that no land covers, in units of the area of the region there (the larger of the input and the target
    area), and divided by the same length. It keeps arms and peninsulas, and costs nothing where a bay is filled. A
    part of the outline counts only with the land and the coast of its own landmass, the regions that are connected to
    it in the input.

    The requested ``strength`` and ``adhesion`` are applied in five steps from the input: at step ``t`` (0.2, 0.4,
    ..., 1) the strength is ``t * strength`` and a shared border costs ``1 - 0.8 * t * adhesion``. Each step
    minimizes the energy and changes neighbors until no change is pending, and the next step starts from its result.

    Parameters
    ----------
    gdf : GeoDataFrame, Cartogram, VoronoiCartogram or CompactedCoverage
        Polygons or multipolygons that form a coverage: no overlaps, and neighbors share their borders exactly. Use a
        projected coordinate system. A result of a flow or Voronoi cartogram or of a compaction, or a
        ``CartogramWorkflow`` (its last result), is compacted as the table that its ``to_geodataframe()`` gives. With
        ``projection="auto"`` it stays in the coordinates that it was computed in; a result on the sphere passes its
        points and borders on. A region of a result whose outline crosses itself is taken as
        the area inside its outline, with a warning.
    strength : float, default=0.3
        Greater than 0 and at most 1. Weight of boundary tension against the pull of every point toward its original
        position, which has the weight ``1 - strength``. Small values change the map little. With 1 only tension and
        the coast pull act, and the regions approach soap bubbles.
    coast_pull : float, default=0.6
        At least 0 and less than 1. Additional pull of the coast toward the original outline and toward land that was
        lost. It is about the share of a broad coastal bulge, about half as wide as the region, that survives at
        ``strength=1``: 0 lets the coast move as freely as borders, and values near 1 keep the outline. Broader
        features survive more and narrower ones less. At a lower ``strength`` more survives. Every point of the coast is pulled to the nearest
        point of the original outline, so it can slide along the outline.
    adhesion : float, default=0.0
        Between -1 and 1. How much a shared border costs compared with a coast: ``1 - 0.8 * adhesion`` stretches of
        coast, which is 1.8 at -1, 1 at 0 and 0.2 at 1. Negative values shorten shared borders and lengthen the
        coast, so regions part along the coast and more borders are released. Positive values lengthen shared
        borders and shorten the coast, so the map rounds into one lump. Only the tension term weighs this cost, so
        the effect grows with ``strength``.
    release : float, default=0.05
        Between 0.01 and 0.2. Sets when links between regions are cut, relative to the square root of a target area
        ``A``. A border that may be released is released when tension has shortened it to ``release * sqrt(A)``,
        with ``A`` the target area of the smaller of its two regions; until then the energy holds it at that
        length. A thin arm can be cut where tension has pulled its two walls closer than ``release / 2 * sqrt(A)``,
        with ``A`` the target area of its region; it is cut only if that does not raise the energy. Larger values cut
        links sooner.
    coast_floor : float, default=0.0
        Between 0 and 1: the coast that every coastal region keeps. A region whose input perimeter is the share ``f``
        coast keeps a coast of at least ``coast_floor * f`` times the circumference of a disk of its target area; at
        1 it keeps, relative to a round shape of its size, the share of coast it had in the input. 0 turns the floor
        off. Regions without coast in the input get no floor, and the floor has no effect while a region has more
        coast than that. It matters at high ``strength`` and low ``coast_pull``, where the other regions can close
        around a coastal one. The floor is a penalty in the energy, not a hard constraint: each unit of coast below
        the floor costs as much as a unit of coast saves in the tension, so a coast below its floor is pulled outward
        with the force with which tension pulls it in. Regions end at their floor or within a few percent of it, and
        at most about 10 % below where their coast meets neighbors that pull hard.
    allow_split : bool, default=False
        Whether the last land connection between two regions may be released. A land connection is a border that
        has open water (coast) at both of its ends; by default such a border is never released.
    target_areas : str or array-like, optional
        Column name, or one value per row, to which the areas are made proportional; the total area stays that of the
        input. Values are zero or positive, with at least one positive. A region with the value zero shrinks as far as
        its borders allow, which leaves a small remainder, and loses its detached parts below the floor (see Notes). For adjusting areas that are already close, such as the remaining errors of a flow
        cartogram. It does not replace a cartogram algorithm: large changes distort the shapes and change
        neighbors. By default every region keeps its input area, except for a flow cartogram result (or a
        ``CartogramWorkflow`` whose last result is one): then the areas are made proportional to the values of its
        value column, which are the areas that the flow cartogram aims at rather than those that it reached. Pass
        ``result.to_geodataframe()`` to keep the areas that it reached. They are also kept for a result that was not
        morphed, for one without a value column of finite, non-negative numbers, and, with a warning, on the sphere
        if a value is zero.

    merge_parts : bool, float or str, default=False
        Whether parts of one region merge when they touch, like two soap bubbles of the same gas, and the contact
        distance at which the parts of a multipolygon touch. False merges nothing. A number, greater than 0 and less
        than 1, is a fraction of ``sqrt(A)`` with ``A`` the target area of the region, like ``release``; True is 0.025.
        A text with a unit, such as ``"10 km"`` or ``"500 m"``, is the same distance for every region; it needs
        coordinates with a unit of length (a projected coordinate system, or the sphere). Parts whose coasts are that
        close in the input merge before the first step, later contacts after a descent.

        At a merge, a stretch of coast is removed on each side and the two parts become one polygon; no vertex moves,
        and compaction then shapes the merged part. How much coast is removed follows ``release``, not the contact
        distance: at least 1.5 release lengths where the coasts go on that far. A merge is made only if the area that
        it adds is water, its neck is at least
        ``release / 2 * sqrt(A)`` wide and the energy does not rise, so parts that are far apart compared with that stretch usually
        stay apart, because the two new edges would be longer than the coast that they replace.

        Small detached parts (see Notes) are not meshed. At the start, after the merges of large parts, one within the
        contact distance of a meshed part of its region, with only water between, is absorbed: it disappears and its
        area goes to the meshed parts. Then the remaining ones of a region that are within that distance of each other
        are joined, from the nearest pair on, along their facing coasts, by bridges at least ``release / 2 * sqrt(A)``
        wide that touch no other land; the shape is meshed if it reaches the floor, and otherwise keeps
        the water of the bridges as its own area. An island that comes close to its land later is absorbed under the
        same condition. Merged parts count as one landmass, and they do not separate again. Parts of
        different regions never merge, and a part does not merge with itself, so a second place where the same two
        parts come close remains a narrow inlet. Every region keeps its area.
    min_part_area : float or str, optional
        Detached parts below this area are removed, once, before the compaction; None removes nothing. A number,
        greater than 0 and less than 1, is a fraction of the target area of the region. A text with a unit, such as
        ``"100 km2"`` or ``"500 m2"``, is the same area for every region; it needs coordinates with a unit of length (a
        projected coordinate system, or the sphere). With ``merge_parts``, parts merge and join first and count with
        their joint area. The region keeps its area, which its other parts take, and its largest part is never
        removed. The limit is independent of the floor below which a part is not meshed (see Notes).
    landmarks : dict of str to GeoDataFrame, optional
        Named sets of points, for example ``{"cities": cities}``, to move along with the map; in the CRS of ``gdf``. The positions in the result
        are approximate: the compaction moves borders only, and a position inside a region is interpolated from them.
        A point of a region ends inside that region. A point outside all regions moves like the nearest border.
    projection : "auto", None, "sphere" or CRS, default "auto"
        The coordinates the compaction runs in. ``"auto"`` keeps data without a coordinate system or in an equal-area
        one as it is. Other data that fits in a cap of radius 80 degrees is compacted in an equal-area projection
        centered on it, and larger data on the sphere. An equal-area CRS compacts in that system, and None on the
        coordinates as given. The result is in the coordinate system of the input.

        On the sphere an edge is the shortest path between its two points, and longitude and latitude edges longer
        than 1 degree get points along them. Each landmass (the polygons that share points, after neighbors within
        1 m of each other are joined) is compacted in its own equal-area projection centered on it, so every region
        keeps its area on the earth. The result has the points of the computation, those of the cuts at longitude
        180 and at the poles, and points where straight edges would cross although the shortest paths do not; for
        input in a projected coordinate system it also has a point at least every 25 km. A region with parts
        on several landmasses has each part compacted with its landmass; with ``target_areas`` all its parts change by
        the same factor. A polygon that touches no other, is not the largest of its region and is below the floor is
        left as it is. With ``min_part_area``, a region keeps its largest part on each group of landmasses that are
        compacted together.
        The landmasses are compacted one after the other, the largest first, and the coasts of the others are fixed
        obstacles, so that two separated by a narrow strait do not move onto each other. The result therefore depends
        on the order, a coast can end up touching another, and a polygon that is left as it is holds back the landmasses
        next to it. The sphere does not support ``landmarks``, a target value of zero or regions collapsed to a point: with ``"auto"`` and with
        ``"sphere"`` such data raises an error. ``"auto"`` chooses the coordinates from the extent and coordinate system
        of the data and warns about its choice where that is not the coordinates as given.

        With ``merge_parts``, the landmasses that hold two parts of one region which touch on the input are compacted
        together, so that these parts can merge. Parts on separate landmasses that come close only during the
        compaction do not merge.

        When the compaction does not run in the coordinates of the input, ``target_areas`` and ``area_error_pct`` of the
        result refer to areas in the projection (square meters).

    Returns
    -------
    CompactedCoverage
        The compacted regions (``to_geodataframe()``), the landmarks (``landmarks``) and the area errors. A row that
        is a polygon collapsed to a point (a region without area, with the value zero if ``target_areas`` is given)
        stays a point and moves like a landmark.

    Raises
    ------
    ValueError
        For empty, invalid or non-polygon geometries, unusable target values, or parameters out of range. For
        ``merge_parts`` and ``min_part_area``, also for a value with a unit and coordinates that have no unit of length.
    TypeError
        If ``merge_parts`` is not a bool, a number or a text, or ``min_part_area`` is not None, a number or a text.

    Warns
    -----
    UserWarning
        If the input is not a clean coverage or is in geographic coordinates, if ``target_areas`` changes the area of
        a region by more than a factor of 1.5, or if a region misses its target area by more than 1 %. Regions with the
        value zero are left out of the last two checks. Also if the compaction stops early because a very short
        border, or boundaries that lie very close together, block further steps, and if the detached parts that are
        meshed besides one per region outnumber the regions.

    Notes
    -----
    The number of vertices changes. Borders and coasts are resampled into equal pieces of 1/20 of the square root of
    the mean region area. Detail finer than a piece is lost, so detailed coastlines get fewer vertices, and
    coarse input gets more. Junctions, where three or more regions meet, keep their vertices. The output vertex count
    depends on the length of the boundaries and not on the input vertex count.

    Small detached parts keep their shape: a part that shares no border with another region, is not the largest
    part of its region and is smaller than the floor, ``(release / 2)**2`` times the mean target area of the regions,
    is not meshed. It moves with the nearest mesh vertex and is placed in open water at the nearest position that
    keeps a gap from other land. Larger detached parts are compacted like any other land.

    Thin parts that the input already has stay as long as tension leaves their walls apart. Points closer than a
    ten-millionth of the map extent are one vertex; a region smaller than that is returned with an empty geometry, with
    a ``UserWarning`` that names the rows with an empty geometry.

    The method is meant for maps of the size of countries or states. A map with many regions is likely slow to
    compute, because the run time grows faster than linearly with the number of regions.

    Examples
    --------
    >>> from carto_flow import compact_coverage
    >>> compacted = compact_coverage(states, strength=0.3).to_geodataframe()  # doctest: +SKIP
    """
    if not 0 < strength <= 1:
        raise ValueError(f"strength must be greater than 0 and at most 1, got {strength}")
    if not 0 <= coast_pull < 1:
        raise ValueError(f"coast_pull must be at least 0 and less than 1, got {coast_pull}")
    coast_weight = _coast_weight(coast_pull)
    if not -1 <= adhesion <= 1:
        raise ValueError(f"adhesion must be between -1 and 1, got {adhesion}")
    if not 0.01 <= release <= 0.2:
        raise ValueError(f"release must be between 0.01 and 0.2, got {release}")
    if not 0 <= coast_floor <= 1:
        raise ValueError(f"coast_floor must be between 0 and 1, got {coast_floor}")
    data = gdf
    merge = parse_contact(merge_parts)
    limit = parse_part_limit(min_part_area)
    given, map_, computed_in = _input(gdf)
    from_result = given.frame is not gdf
    gdf, computed = given.frame, given.computed
    if from_result:
        # with a map, the computation does not take the polygons of the sphere
        gdf, computed = uncrossed("the compaction", gdf, None if map_ is not None else computed)
    assert gdf is not None  # noqa: S101
    if len(gdf) == 0:
        raise ValueError("gdf has no rows")
    values: Any = target_areas
    if target_areas is not None and not isinstance(target_areas, str):
        values = np.asarray(target_areas)
        if values.shape != (len(gdf),):
            raise ValueError(f"target_areas needs one value per row: got {values.shape} for {len(gdf)} rows")
    flow_targets = False
    if target_areas is None:
        target_areas = values = _flow_values(data)
        flow_targets = values is not None
        sphere_asked = isinstance(projection, str) and projection == "sphere"
        sphere_result = isinstance(computed_in, str) and isinstance(projection, str) and projection == "auto"
        if values is not None and (sphere_asked or sphere_result) and (values == 0).any():
            warnings.warn(
                "The sphere does not support a target value of zero: every region keeps the area that the flow "
                "cartogram reached.",
                UserWarning,
                stacklevel=2,
            )
            target_areas = values = None
    landmarks = check_sets(landmarks)
    gdf = collections_to_polygons(gdf)
    source = gdf
    unsupported = []
    if landmarks is not None:
        unsupported.append("landmarks")
    if len(collapsed_indices(gdf.geometry.values)):
        unsupported.append("regions collapsed to a point")
    known = not isinstance(values, str) or values in gdf.columns
    if (
        target_areas is not None
        and known
        and (np.asarray(gdf[values] if isinstance(values, str) else values) == 0).any()
    ):
        unsupported.append("a target value of zero")
    # a result stays in the coordinates that it was computed in
    if computed_in is not None and isinstance(projection, str) and projection == "auto":
        if isinstance(computed_in, str):
            projection = "auto" if unsupported else computed_in
        elif computed_in != gdf.crs:
            projection = computed_in
    resolution = resolve_projection(gdf, projection, unsupported=unsupported, method="compaction")
    if resolution.sphere:
        if map_ is None:
            check_input(to_plane(gdf, check=True), values, coverage=True)
        else:
            _check_values(gdf, values)
        if values is not None:
            values = np.asarray(gdf[values] if isinstance(values, str) else values, dtype=float)
        parameters = (strength, coast_weight, 1 - _ADHESION_COST * adhesion, release, allow_split, coast_floor)
        if map_ is None:
            # projected input is converted first: its two sides of longitude 180 are far apart in the projection
            map_ = read(to_lonlat(gdf) if gdf.crs.is_projected else gdf, SPHERE)
        new_map, wanted, errors, blocked, extra = compact_landmasses(
            map_, gdf.index, ellipsoid_parameters(gdf.crs), values, parameters, merge, limit
        )
        _warn_many_parts(extra, len(gdf))
        _warn_blocked(gdf.index[blocked].tolist())
        # A projected table draws its edges straight in the projection: points along the shortest paths carry their
        # shape over. A table in longitude and latitude has the points of the map and of the cuts.
        pieces = None
        if gdf.crs.is_projected:
            first, second, _, _ = new_map.borders()
            length = sphere.length(new_map.points[first], new_map.points[second])
            pieces = np.maximum(np.ceil(length / DEFAULT_DENSIFY), 1).astype(np.int64)
        polygons = view(new_map, pieces=pieces, merge=False)
        # regions with parts on two landmasses that came to overlap lose the area they share
        for row in np.flatnonzero(~shapely.is_valid(polygons)):
            parts = shapely.get_parts(polygons[row])
            polygons[row] = shapely.union_all(parts)
            errors[row] = max(errors[row], 1.0 - polygons[row].area / shapely.area(parts).sum())
        _warn_empty(polygons, gdf.index)
        _warn_missed_areas(errors, gdf.index)
        series = resolution.backward(type(gdf.geometry)(polygons, index=gdf.index, crs=gdf.crs.geodetic_crs))
        out = gdf.copy()
        out[out.geometry.name] = type(gdf.geometry)(series.values, index=gdf.index, crs=gdf.crs)
        return CompactedCoverage(out, source, wanted, projection=resolution.used, _map=new_map, _resolution=resolution)
    for frame in (landmarks or {}).values():
        check_landmarks(frame, gdf)
    source_landmarks = landmarks
    if computed is not None and resolution.reprojected and given.resolution.crs == resolution.crs:  # type: ignore[union-attr]
        # the regions of the result as it computed them, not converted to the input coordinates and back
        gdf = gdf.set_geometry(computed.geometry.values, crs=resolution.crs)
    else:
        gdf = resolution.forward(gdf)
    if landmarks is not None:
        landmarks = {name: resolution.forward(frame) for name, frame in landmarks.items()}
    if merge is not None and merge.distance is not None:
        if gdf.crs is None or gdf.crs.is_geographic:
            raise ValueError(
                f"merge_parts={merge_parts!r} is a distance, which needs coordinates with a unit of length: the data "
                "has no coordinate system, or is compacted on longitude and latitude. Set its coordinate system or "
                "projection, or give merge_parts as a fraction."
            )
        merge = replace(merge, distance=merge.distance / gdf.crs.axis_info[0].unit_conversion_factor)
    if limit is not None and limit.area is not None:
        if gdf.crs is None or gdf.crs.is_geographic:
            raise ValueError(
                f"min_part_area={min_part_area!r} is an area, which needs coordinates with a unit of length: the data "
                "has no coordinate system, or is compacted on longitude and latitude. Set its coordinate system or "
                "projection, or give min_part_area as a fraction."
            )
        limit = replace(limit, area=limit.area / gdf.crs.axis_info[0].unit_conversion_factor ** 2)
    check_input(gdf, values, coverage=True, zero="ok")
    geometries = shapely.force_2d(np.asarray(gdf.geometry.values, dtype=object))
    if not np.isin(shapely.get_type_id(geometries), (3, 6)).all():
        raise ValueError("compact_coverage needs Polygon or MultiPolygon geometries")
    # Rows collapsed to a point are not part of the mesh; they follow its deformation afterwards.
    point = np.zeros(len(gdf), dtype=bool)
    point[collapsed_indices(geometries)] = True
    if point.all():
        raise ValueError("compact_coverage needs at least one region with an area")
    areas = shapely.area(geometries)
    if target_areas is None:
        targets = areas
    else:
        values = np.asarray(gdf[values] if isinstance(values, str) else values, dtype=float)
        reject_points_with_value(gdf, values)
        if not values.sum() > 0:
            raise ValueError("target_areas needs at least one positive value")
        targets = values / values.sum() * areas.sum()
        sized = np.flatnonzero(targets > 0)
        change = np.maximum(targets[sized] / areas[sized], areas[sized] / targets[sized])
        if change.max() > _MAX_AREA_CHANGE:
            worst = int(sized[np.argmax(change)])
            count = int((change > _MAX_AREA_CHANGE).sum())
            most = (
                f"(most: row {gdf.index[worst]!r}, whose target is {targets[worst] / areas[worst]:.2f} times its area)"
            )
            if flow_targets:
                cause = (
                    f"The flow cartogram left {count} of {len(gdf)} regions further than a factor of "
                    f"{_MAX_AREA_CHANGE} from their target areas {most}. Expect distorted shapes and changed "
                    "neighbors; check the status and the area errors of the flow run."
                )
            else:
                cause = (
                    f"target_areas changes the area of {count} of {len(gdf)} regions by more than a factor of "
                    f"{_MAX_AREA_CHANGE} {most}. Expect distorted shapes and changed neighbors; compact_coverage is "
                    "meant for areas that are already close, for example after a flow cartogram."
                )
            warnings.warn(
                cause,
                UserWarning,
                stacklevel=2,
            )

    result = compact(
        read_polygons(geometries[~point]),
        targets[~point],
        strength,
        coast_weight,
        1 - _ADHESION_COST * adhesion,
        release,
        allow_split,
        coast_floor,
        merge=merge,
        min_areas=None if limit is None else limit.areas(targets[~point]),
    )
    _warn_many_parts(result.extra_parts, int((~point).sum()))
    _warn_blocked(gdf.index[~point][list(result.blocked)].tolist())
    output = geometries.copy()
    output[~point] = np.asarray(result.geometries, dtype=object)

    # Point rows and landmarks are carried from the input to the output through the regions that hold them.
    rows = shapely.get_coordinates(shapely.get_point(shapely.get_exterior_ring(geometries[point]), 0))
    marks = np.empty((0, 2)) if landmarks is None else shapely.get_coordinates(join_geometries(landmarks))
    if len(rows) + len(marks):
        moved = carry(
            np.concatenate([rows, marks]),
            geometries[~point],
            output[~point],
            mesh_parts(result.rings, result.vertices, result.anchor),
            result.islands,
            result.anchor,
            result.vertices,
            0.03 * np.sqrt(areas[~point].mean()),  # size of the triangles, below the vertex spacing of the mesh
            absorbed=result.absorbed + result.removed,
            merged=result.merges > 0 or result.joined,
        )
        output[point] = [shapely.Polygon([xy] * 4) for xy in moved[: len(rows)]]
    carried = None
    if landmarks is not None:
        xy = moved[len(rows) :] if len(marks) else marks
        carried = split_geometries(landmarks, shapely.points(xy))

    # a target of zero has no relative error
    sized = np.flatnonzero(targets > 0)
    errors = np.zeros(len(gdf))
    errors[sized] = np.abs(shapely.area(output[sized]) / targets[sized] - 1)
    _warn_empty(output, gdf.index)
    _warn_missed_areas(errors, gdf.index)
    out = gdf.copy()
    out[out.geometry.name] = type(gdf.geometry)(output, index=gdf.index, crs=gdf.crs)
    if resolution.reprojected:
        out = out.set_geometry(resolution.backward(out.geometry))
        if carried is not None:
            for name, frame in carried.items():
                frame = frame.set_geometry(resolution.backward(frame.geometry))
                if source_landmarks[name].crs is None:  # type: ignore[index]
                    frame = frame.set_crs(None, allow_override=True)
                carried[name] = frame
    warn_off_the_map(output, resolution.crs)
    return CompactedCoverage(
        out, source, targets, carried, projection=resolution.used, _map=read_polygons(output), _resolution=resolution
    )

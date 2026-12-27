"""
Non-contiguous (Olson) area cartogram.

Every region keeps its shape and is scaled about its own center to the area that its value asks for, so the
regions do not touch and the map shows the value of a region by its size, as in Olson (1976).
"""

from __future__ import annotations

import warnings
from collections.abc import Hashable
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import shapely
from shapely import affinity

from ..geo_utils.interior import interior_point
from ..geo_utils.landmark_sets import check_sets, join_geometries, landmark_sets_to_lonlat, split_geometries
from ..geo_utils.local import LocalProjections
from ..geo_utils.projection import resolve_projection, warn_off_the_map
from ..geo_utils.region_landmarks import map_by_region
from ..geo_utils.reprojection import to_input
from ..geo_utils.validity import (
    check_input,
    check_landmarks,
    collections_to_polygons,
    point_polygon,
    reject_points_with_value,
)
from .result import NoncontiguousCartogram

if TYPE_CHECKING:
    import geopandas as gpd
    from shapely.geometry.base import BaseGeometry

__all__ = ["create_noncontiguous_cartogram"]

SCALE_COLUMN = "_ncont_scale"


def create_noncontiguous_cartogram(
    gdf: gpd.GeoDataFrame,
    column: str,
    *,
    reference: Literal["densest", "largest"] | float = "densest",
    reference_region: Hashable | None = None,
    max_scale: float | None = 1.0,
    multipart: Literal["group", "parts"] = "group",
    validate: bool = True,
    projection: Any = "auto",
    landmarks: dict[str, gpd.GeoDataFrame] | None = None,
) -> NoncontiguousCartogram:
    """Scale every region about its own center so that its area is proportional to its value.

    The area of a region becomes ``value / density`` for one reference density (value per unit of area) that is the
    same for all regions. Each region keeps its shape and is scaled by the square root of the ratio of its new area to
    its area, about the centroid of the region (``multipart="group"``) or about the centroid of each of its parts
    (``multipart="parts"``).

    Parameters
    ----------
    gdf : GeoDataFrame
        Regions (polygons or multipolygons) in a projected coordinate system, so that areas are meaningful.
    column : str
        Column with the value of each region, non-negative. A region with the value 0 becomes a polygon
        collapsed to a point (zero area) at its position; such a polygon is also valid input with the value 0.
    reference : {"densest", "largest"} or float, default "densest"
        The reference density.

        * ``"densest"`` — the density of the region with the highest value per area. Its region keeps its size and no
          region grows, so every area is proportional to its value.
        * ``"largest"`` — the density of the region with the largest value, as in the Olson cartogram of the R
          package ``cartogram``. Regions that are denser than that region would have to grow; see *max_scale*.
        * a float — the density to use, in value per unit of area of the coordinates of the computation. A smaller density makes all
          regions larger.
    reference_region : label, optional
        The index label of a region that keeps its size: the reference density is the density of that region.
        Regions that are denser than it would have to grow; see *max_scale*. Use it to leave out an outlier that is
        much denser than the rest (DC among the US states): with New Jersey as the reference only DC is denser. It
        cannot be combined with a *reference* other than the default.
    max_scale : float or None, default 1.0
        The largest linear scale factor of a region. With the default 1.0 no region grows, and a region whose value
        asks for more is kept at its size (a ``UserWarning`` counts them, and ``NoncontiguousCartogram.capped`` shows
        which); with a larger value regions may grow that much (and overlap their neighbors); ``None`` sets no limit.
    multipart : {"group", "parts"}, default "group"
        How a multipolygon is scaled. ``"group"`` scales the region as one shape about its centroid, so that it stays
        a smaller copy of itself and its parts keep their distances in proportion; ``"parts"`` scales each part about
        its own centroid, so that every part stays on its own land and the gaps between the parts grow in proportion
        to the parts.
    validate : bool, default True
        Check the input first (:func:`carto_flow.geo_utils.validate_geometries`): invalid, empty or null
        geometries raise a ValueError that names the rows; geographic coordinates give a warning.
    projection : "auto", None, "sphere" or CRS, default "auto"
        The coordinates the cartogram is computed in. ``"auto"`` keeps data without a coordinate system or in an
        equal-area one as it is. Other data that fits in a cap of radius 80 degrees is computed in an equal-area
        projection centered on it, and larger data on the sphere: each region in its own equal-area
        projection, so that the areas are those on the earth. Each region must be smaller than a hemisphere. An equal-area CRS computes in that system,
        and None on the coordinates as given. The result is in the coordinate system of the input.
    landmarks : dict of str to GeoDataFrame, optional
        Named sets of points, polygons or multipolygons in the coordinate system of ``gdf``; the result has the same
        names in ``result.landmarks``. A landmark is scaled about the same center and by the same factor as the region that
        contains it (the part, with ``multipart="parts"``); a multipolygon is handled part by part, and what lies
        outside all regions stays where it is. On the sphere a landmark is scaled in the equal-area projection of its
        region, about the same center, and split at longitude 180.

    Returns
    -------
    NoncontiguousCartogram
        The scaled regions, the scale factor of each region and the reference density.

    Raises
    ------
    ValueError
        If the values are not numbers or not all non-negative and finite, if no region has a positive value and
        area, or if an argument has an unsupported value.

    Notes
    -----
    A reference that keeps the largest value at full size does not work for most data: with the density of the
    region with the largest value, every denser region would have to grow, in the US states by population New Jersey
    to 4.6 times its area and DC to 41.6 times. ``"densest"`` is the reference under which nothing grows, and it makes
    the regions that are much less dense than the densest one small.

    Examples
    --------
    >>> from carto_flow.noncontiguous_cartogram import create_noncontiguous_cartogram
    >>> cartogram = create_noncontiguous_cartogram(states, "Population")
    >>> _ = cartogram.plot()
    """
    gdf = collections_to_polygons(gdf)
    resolution = resolve_projection(gdf, projection)
    source = gdf
    landmarks = check_sets(landmarks)
    if landmarks is not None:
        for frame in landmarks.values():
            check_landmarks(frame, gdf, polygons=True)
    local = None
    if resolution.sphere:
        local = LocalProjections(gdf)
        gdf = local.frame
    else:
        gdf = resolution.forward(gdf)
    if validate:
        check_input(gdf, zero="ok")
    if multipart not in ("group", "parts"):
        raise ValueError(f"multipart must be 'group' or 'parts', got {multipart!r}")
    if max_scale is not None and not max_scale > 0:
        raise ValueError(f"max_scale must be positive or None, got {max_scale!r}")
    if column not in gdf.columns:
        raise ValueError(f"column {column!r} is not in the GeoDataFrame")

    try:
        values = np.asarray(gdf[column], dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"column {column!r} must hold numbers") from error
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"column {column!r} must hold finite, non-negative values")
    reject_points_with_value(gdf, values)

    crs = gdf.crs
    if not validate and crs is not None and crs.is_geographic:
        warnings.warn(
            "the coordinate system is geographic, so areas are in square degrees; project the GeoDataFrame first",
            UserWarning,
            stacklevel=2,
        )

    areas = np.asarray(gdf.geometry.area, dtype=float)
    usable = (values > 0) & (areas > 0)
    if not usable.any():
        raise ValueError(f"no region has both a positive value in {column!r} and a positive area")
    density = values[usable] / areas[usable]

    if reference_region is not None:
        if not (isinstance(reference, str) and reference == "densest"):
            raise ValueError("pass either reference or reference_region, not both")
        if reference_region not in gdf.index:
            raise ValueError(f"reference_region {reference_region!r} is not in the index of the GeoDataFrame")
        position = gdf.index.get_loc(reference_region)
        if not isinstance(position, (int, np.integer)):
            raise ValueError(f"reference_region {reference_region!r} is not a unique label of the index")
        if not usable[position]:
            raise ValueError(f"the reference region {reference_region!r} has no positive value and area")
        reference_density = float(values[position] / areas[position])
    elif isinstance(reference, str):
        if reference == "densest":
            reference_density = float(density.max())
        elif reference == "largest":
            largest = values[usable].argmax()
            reference_density = float(density[largest])
        else:
            raise ValueError(f"reference must be 'densest', 'largest' or a number, got {reference!r}")
    else:
        reference_density = float(reference)
        if not reference_density > 0:
            raise ValueError(f"a reference density must be positive, got {reference!r}")

    scale: np.ndarray = np.zeros(len(gdf))
    scale[usable] = np.sqrt(density / reference_density)
    capped: np.ndarray = np.zeros(len(gdf), dtype=bool)
    if max_scale is not None:
        capped = usable & (scale > max_scale * (1 + 1e-9))
        if capped.any():
            warnings.warn(
                f"{int(capped.sum())} region(s) would have to grow beyond max_scale={max_scale:g} to be proportional "
                "to their value and are kept at that scale; use reference='densest', a smaller reference density or a "
                "larger max_scale",
                UserWarning,
                stacklevel=2,
            )
        scale = np.minimum(scale, max_scale)

    moved = None
    if landmarks is not None and local is not None:
        moved = _scaled_on_sphere(landmarks, local, scale, multipart)
        if resolution.input_crs is not None and resolution.input_crs.is_projected:
            moved = {name: f.set_geometry(resolution.backward(f.geometry)) for name, f in moved.items()}
    elif landmarks is not None:
        moved = {}
        for name, frame in landmarks.items():
            here = resolution.forward(frame)
            shapes = here.set_geometry(_scaled_landmarks(here.geometry, gdf.geometry, scale, multipart), crs=here.crs)
            if resolution.reprojected:
                shapes = shapes.set_geometry(resolution.backward(shapes.geometry))
            moved[name] = shapes

    geometries = gdf.copy()
    geometries[SCALE_COLUMN] = scale
    geometries[geometries.geometry.name] = [
        _scaled(geometry, factor, multipart) for geometry, factor in zip(gdf.geometry, scale, strict=True)
    ]
    if local is not None:
        restored = local.restore(geometries.geometry.values)
        geometries[geometries.geometry.name] = restored
        geometries = geometries.set_crs(restored.crs, allow_override=True)
        source = local.source
    if not resolution.sphere:
        warn_off_the_map(geometries.geometry, resolution.crs)
    if resolution.sphere or resolution.reprojected:
        restored = resolution.backward(geometries.geometry)
        geometries[geometries.geometry.name] = restored
        geometries = geometries.set_crs(restored.crs, allow_override=True)
        # results are in the coordinate system of the input
        if resolution.sphere and resolution.input_crs is not None and resolution.input_crs.is_projected:
            source = to_input(source, resolution.input_crs)

    return NoncontiguousCartogram(
        geometries=geometries,
        source=source,
        column=column,
        reference_density=reference_density,
        scale=scale,
        capped=capped,
        multipart=multipart,
        projection=resolution.used,
        landmarks=moved,
    )


def _scaled_on_sphere(
    landmarks: dict[str, gpd.GeoDataFrame], local: LocalProjections, scale: np.ndarray, multipart: str
) -> dict[str, gpd.GeoDataFrame]:
    """The sets in longitude and latitude, each landmark scaled in the projection of its region."""
    sets = landmark_sets_to_lonlat(landmarks, local.source.crs)

    def move(k: int, shapes: list) -> list:
        flat = [local.to_region(k, shape) for shape in shapes]
        region = local.frame.geometry.iloc[k : k + 1]
        scaled = _scaled_landmarks(flat, region, scale[k : k + 1], multipart, nearest=True)
        return [local.from_region(k, shape) for shape in scaled]

    moved = map_by_region(join_geometries(sets), local.source.geometry.values, move)
    return split_geometries(sets, moved)


def _scaled_landmarks(landmarks: Any, regions: Any, scale: np.ndarray, multipart: str, nearest: bool = False) -> list:
    """Every landmark part scaled like the region, or region part, that contains a point inside it.

    What lies outside all of them stays, or with ``nearest``, for landmarks already known to belong to these regions,
    is scaled like the closest one.
    """
    bodies: list = []
    factors: list = []
    for region, factor in zip(regions, scale, strict=True):
        parts = shapely.get_parts(region) if multipart == "parts" else [region]
        bodies.extend(parts)
        factors.extend([factor] * len(parts))
    tree = shapely.STRtree(bodies)

    def scaled(part: BaseGeometry) -> BaseGeometry:
        anchor = interior_point(part)
        hits = tree.query(anchor, predicate="intersects")
        if not len(hits):
            if not nearest:
                return part
            hits = tree.query_nearest(anchor)
        k = int(hits.min())
        origin = bodies[k].centroid
        return affinity.scale(part, factors[k], factors[k], origin=(origin.x, origin.y))

    out = []
    for geometry in landmarks:
        parts = [scaled(part) for part in shapely.get_parts(geometry)]
        out.append(shapely.MultiPolygon(parts) if geometry.geom_type == "MultiPolygon" else parts[0])
    return out


def _scaled(geometry: BaseGeometry | None, factor: float, multipart: str) -> BaseGeometry | None:
    """``geometry`` scaled by ``factor`` about its centroid, or about the centroid of each of its parts."""
    if geometry is None or geometry.is_empty:
        return geometry
    if factor == 0:
        return point_polygon(geometry)
    if multipart == "parts" and geometry.geom_type.startswith("Multi"):
        return type(geometry)([affinity.scale(part, factor, factor, origin="centroid") for part in geometry.geoms])
    return affinity.scale(geometry, factor, factor, origin="centroid")

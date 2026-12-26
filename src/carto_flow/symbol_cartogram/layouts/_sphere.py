"""
Symbol layouts on the sphere (``projection="sphere"``).

The regions are read as shapes of the sphere (:mod:`._shapes`), which give their areas, middles and neighbors.
Positions are unit vectors of the middle of every region, and the layout places the symbols with great-circle
distances, so that regions on both sides of longitude 180 and across a pole are neighbors. Each styled symbol is drawn
in the equal-area projection centered on it, which keeps its shape and area at every latitude, and converted to
longitude and latitude.
"""

from __future__ import annotations

import dataclasses
import warnings
from typing import Any

import geopandas as gpd
import numpy as np
import pyproj
import shapely
from numpy.typing import NDArray

from ...geo_utils.plane import RADIUS, plane_crs
from ...geo_utils.sphere import DEFAULT_DENSIFY, _convert, _unit_vectors
from ._aspect import geometry_aspects
from ._oriented import separating_axis
from ._shapes import SphereShape, read_shapes
from .data_prep import LayoutData, _collapse

_WGS84 = pyproj.CRS.from_epsg(4326)
#: Shortest weighted mean of the unit vectors of the symbols that gives a direction for compaction and expansion.
MIN_MEAN_LENGTH = 0.1

#: Distance from its center, in the plane of its own projection, beyond which a symbol covers more than a hemisphere.
_LARGEST = RADIUS * np.sqrt(2.0)


def unsupported_options(layout: Any, pre_scale: bool, save_history: bool) -> list[str]:
    """Names of the arguments and options of a layout that its sphere mode does not support."""
    names = ["pre_scale"] if pre_scale else []
    if save_history and type(layout).__name__ == "CentroidLayout":
        names.append("save_history")
    return names


def to_sphere_input(gdf: Any) -> tuple[list[SphereShape], Any]:
    """The regions of *gdf* as shapes of the sphere, and *gdf* with their polygons in longitude and latitude."""
    if gdf.crs is None:
        raise ValueError("projection='sphere' needs input with a coordinate system")
    shapes, polygons = read_shapes(gdf)
    frame = gdf.set_geometry(gpd.GeoSeries(polygons, index=gdf.index, crs=_WGS84, name=gdf.geometry.name))
    return shapes, frame


def normalize(vectors: NDArray) -> NDArray:
    """*vectors* at length 1; zero vectors stay zero."""
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


def angular_radii(sizes: NDArray) -> NDArray:
    """Angular radius of the spherical cap with the area of a circle of radius *sizes* meters."""
    return 2.0 * np.arcsin(np.clip(np.asarray(sizes, dtype=float) / (2.0 * RADIUS), 0.0, 1.0))


def count_overlaps(positions: NDArray, extents: NDArray) -> int:
    """Number of pairs of symbols that overlap by more than 1 % of the smaller size, with a warning if any do.

    *extents* are the angular radii of circles, shape ``(n,)``, or the angular half-widths and half-heights of boxes,
    shape ``(n, 2)``. The size of a box is its smaller half-side, and its overlap the penetration along the face
    normal that comes closest to separating the pair.
    """
    i, j = np.triu_indices(len(extents), k=1)
    diff = positions[j] - positions[i]
    if extents.ndim == 1:
        overlap = extents[i] + extents[j] - 2.0 * np.arcsin(np.clip(np.linalg.norm(diff, axis=1) / 2.0, 0.0, 1.0))
        size = extents
    else:
        reach = np.hstack([extents[i], extents[j]])
        dist, touch, _ = separating_axis(positions[i], diff, reach, 0.0, "axis_min", skip_far=True)
        overlap = touch - dist
        size = extents.min(axis=1)
    count = int(np.sum(overlap > 0.01 * np.minimum(size[i], size[j])))
    if count:
        warnings.warn(
            f"projection='sphere': {count} pairs of symbols overlap; the symbols may cover too much of the sphere "
            "to be separated (size_reference='max' or a larger number gives smaller symbols)",
            UserWarning,
            stacklevel=2,
        )
    return count


def sphere_data(data: LayoutData, collapse_group: float) -> LayoutData:
    """Layout data with positions on the sphere, as unit vectors.

    The position of a region is its middle; point input has the points as positions, and the polygons of its points, if
    any, play no part.
    """
    if data.point_input or data.shapes is None:
        points = np.asarray(data.geometry_positions)
        vectors = _unit_vectors(points[:, 0], points[:, 1])
    else:
        vectors = np.array([s.center for s in data.shapes])
    source = data.source_indices if data.source_indices is not None else np.arange(len(vectors))
    positions = vectors[source]
    if collapse_group > 0 and data.group_ids is not None:
        areas = data.sizes**2 if data.point_input else np.array([s.area for s in data.shapes or []])[source]
        positions = normalize(_collapse(positions, data.group_ids, areas, collapse_group))
    return dataclasses.replace(data, positions=positions, geometry_positions=vectors, projection="sphere")


def to_result_coordinates(
    positions: NDArray, data: LayoutData, history: list[NDArray] | None
) -> tuple[NDArray, LayoutData, list[NDArray] | None]:
    """The placed symbols in the coordinates of a layout result.

    Returns the positions in the plane, for the transforms; *data* with the region positions and bounds in longitude
    and latitude; and the position history in longitude and latitude.
    """
    regions = np.asarray(data.geometry_positions)
    data = dataclasses.replace(data, geometry_positions=_lonlat(regions), bounds=(-180.0, -90.0, 180.0, 90.0))
    return plane_positions(positions), data, None if history is None else [_lonlat(h) for h in history]


def plane_positions(positions: NDArray) -> NDArray:
    """Unit vectors as points of the plane of the transforms of a layout result."""
    lonlat = _lonlat(positions)
    forward = pyproj.Transformer.from_crs(_WGS84, plane_crs(), always_xy=True)
    # an array of one element is read as a scalar by pyproj, with a deprecation warning
    lat = np.resize(lonlat[:, 1], max(len(lonlat), 2))
    y = np.asarray(forward.transform(np.zeros(len(lat)), lat)[1])[: len(lonlat)]
    return np.column_stack([RADIUS * np.radians(lonlat[:, 0]), y])


def _lonlat(vectors: NDArray) -> NDArray:
    x, y, z = np.asarray(vectors, dtype=float).T
    return np.column_stack([np.degrees(np.arctan2(y, x)), np.degrees(np.arctan2(z, np.hypot(x, y)))])


def _from_plane(xy: NDArray) -> NDArray:
    """Longitude and latitude of points of the plane."""
    inverse = pyproj.Transformer.from_crs(plane_crs(), _WGS84, always_xy=True)
    y = np.resize(np.clip(xy[:, 1], -RADIUS, RADIUS), max(len(xy), 2))
    lat = np.asarray(inverse.transform(np.zeros(len(y)), y)[1])[: len(xy)]
    return np.column_stack([np.degrees(xy[:, 0] / RADIUS), lat])


def local_aspects(shapes: list[SphereShape], source: str) -> NDArray:
    """`geometry_aspects` of regions on the sphere, each read in the equal-area projection centered on it.

    Every symbol is drawn north-up in its own projection. With ``"geometry"``, which reads the largest polygon of a
    region, the projection is centered on that polygon.
    """
    if source == "geometry":
        shapes = [SphereShape([max(s.polygons, key=lambda p: p[1])]) if s.polygons else s for s in shapes]
    return geometry_aspects([s.local() for s in shapes], source)


def expand_about_mean(positions: NDArray, mean: NDArray, factor: float) -> NDArray | None:
    """The counterpart on the sphere of scaling the positions about a point by *factor*.

    The arc of every position from the direction of *mean* is multiplied by *factor*, which is lowered if the
    farthest position would come close to the antipode. Returns None if there is no such center: the symbols
    surround the sphere, or they do not lie within a hemisphere around it.
    """
    length = np.linalg.norm(mean)
    if length < MIN_MEAN_LENGTH:
        return None
    center = mean / length
    cos = np.clip(positions @ center, -1.0, 1.0)
    arcs = np.arccos(cos)
    if arcs.max() > np.pi / 2:
        return None
    if arcs.max() > 0:
        factor = min(factor, 0.9 * np.pi / arcs.max())
    tangent = positions - cos[:, None] * center
    lengths = np.linalg.norm(tangent, axis=1, keepdims=True)
    tangent = np.divide(tangent, lengths, out=np.zeros_like(tangent), where=lengths > 1e-12)
    scaled = arcs * factor
    return np.cos(scaled)[:, None] * center + np.sin(scaled)[:, None] * tangent


def around(local: Any, lon: float, lat: float) -> Any:
    """*local*, in meters from (*lon*, *lat*) in the equal-area projection centered there, in longitude and latitude.

    The result is split at longitude 180.
    """
    if local.area > 0:
        local = shapely.segmentize(local, DEFAULT_DENSIFY)
    projection = pyproj.Proj(f"+proj=laea +lat_0={lat} +lon_0={lon} +ellps=WGS84 +units=m +no_defs")

    def unproject(xy: NDArray) -> NDArray:
        x, y = np.resize(xy, (max(len(xy), 2), 2)).T
        return np.column_stack(projection(x, y, inverse=True))[: len(xy)]

    return _convert(local, unproject, split=True)


def to_globe(symbols: Any, regions: NDArray) -> Any:
    """Symbols styled in the plane, in longitude and latitude.

    Parameters
    ----------
    symbols : GeoDataFrame
        Styled symbols with ``_symbol_x`` and ``_symbol_y``, the centers in the plane.
    regions : array of shape (n, 2)
        Longitude and latitude of the middle of the region of every symbol.

    Returns
    -------
    GeoDataFrame
        Each symbol drawn in the equal-area projection centered on it and converted to longitude and latitude, split
        at longitude 180. ``_symbol_x`` and ``_symbol_y`` are longitude and latitude, ``_displacement`` the distance
        on the sphere in meters from the middle of the region.

    Raises
    ------
    ValueError
        If a symbol covers more than a hemisphere.
    """
    centers = symbols[["_symbol_x", "_symbol_y"]].to_numpy(dtype=float)
    at = _from_plane(centers)
    at[:, 0] = (at[:, 0] + 180.0) % 360.0 - 180.0
    out = []
    for geometry, center, (lon, lat) in zip(symbols.geometry.values, centers, at, strict=True):
        local = shapely.transform(geometry, lambda c: c - center)  # noqa: B023
        if np.hypot(*shapely.get_coordinates(local).T).max(initial=0.0) > _LARGEST:
            raise ValueError(
                "projection='sphere': a symbol covers more than a hemisphere; use smaller symbols or split the region"
            )
        out.append(around(local, lon, lat))

    result = symbols.copy()
    result[result.geometry.name] = type(result.geometry)(out, index=result.index, crs=result.crs)
    result = result.set_crs(_WGS84, allow_override=True)
    result["_symbol_x"], result["_symbol_y"] = at[:, 0], at[:, 1]
    cosine = np.sum(_unit_vectors(at[:, 0], at[:, 1]) * _unit_vectors(regions[:, 0], regions[:, 1]), axis=1)
    result["_displacement"] = RADIUS * np.arccos(np.clip(cosine, -1.0, 1.0))
    return result

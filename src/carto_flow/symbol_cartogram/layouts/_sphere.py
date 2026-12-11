"""
Symbol layouts on the sphere (``projection="sphere"``).

The layout data is prepared in the cylindrical equal-area plane of the earth, where areas are the areas on the earth.
Positions are then unit vectors of the middle of every region, and the layout places the symbols with great-circle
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

from ...flow_cartogram.sphere import RADIUS, plane_crs, to_plane
from ...geo_utils.sphere import DEFAULT_DENSIFY, _central_point, _convert, _unit_vectors
from ..adjacency import compute_adjacency
from ..options import AdjacencyMode
from .data_prep import LayoutData, _collapse

_WGS84 = pyproj.CRS.from_epsg(4326)
#: Distance from its center, in the plane of its own projection, beyond which a symbol covers more than a hemisphere.
_LARGEST = RADIUS * np.sqrt(2.0)


def unsupported_options(layout: Any, pre_scale: bool, save_history: bool) -> list[str]:
    """Names of the arguments and options of a layout that its sphere mode does not support."""
    options = getattr(layout, "_options", None)
    names = ["pre_scale"] if pre_scale else []
    if getattr(options, "shape", None) == "square":
        names.append("shape='square'")
    expansion = getattr(options, "expansion", 0.0)
    if expansion not in (0.0, 1.0):
        names.append(f"expansion={expansion!r}")
    if save_history and type(layout).__name__ == "CentroidLayout":
        names.append("save_history")
    return names


def to_sphere_input(gdf: Any) -> Any:
    """*gdf* in the plane from which the layout data is prepared."""
    return to_plane(gdf, "projection='sphere'")


def normalize(vectors: NDArray) -> NDArray:
    """*vectors* at length 1; zero vectors stay zero."""
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


def angular_radii(sizes: NDArray) -> NDArray:
    """Angular radius of the spherical cap with the area of a circle of radius *sizes* meters."""
    return 2.0 * np.arcsin(np.clip(np.asarray(sizes, dtype=float) / (2.0 * RADIUS), 0.0, 1.0))


def count_overlaps(positions: NDArray, radii: NDArray) -> int:
    """Number of pairs of symbols that overlap by more than 1 % of the smaller radius, with a warning if any do."""
    i, j = np.triu_indices(len(radii), k=1)
    chord = np.linalg.norm(positions[j] - positions[i], axis=1)
    overlap = radii[i] + radii[j] - 2.0 * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))
    count = int(np.sum(overlap > 0.01 * np.minimum(radii[i], radii[j])))
    if count:
        warnings.warn(
            f"projection='sphere': {count} pairs of symbols overlap; the symbols may cover too much of the sphere "
            "to be separated (size_normalization='max' gives smaller symbols)",
            UserWarning,
            stacklevel=2,
        )
    return count


def sphere_data(
    data: LayoutData, collapse_group: float, distance_tolerance: float | None, adjacency_mode: AdjacencyMode
) -> LayoutData:
    """Layout data prepared in the plane, with positions on the sphere and the neighbors across longitude 180."""
    regions = np.asarray(data.source_gdf.geometry.values, dtype=object)
    centers = _region_centers(regions)
    vectors = _unit_vectors(centers[:, 0], centers[:, 1])
    source = data.source_indices if data.source_indices is not None else np.arange(len(regions))
    positions = vectors[source]
    if collapse_group > 0 and data.group_ids is not None:
        areas = shapely.area(regions)[source]
        positions = normalize(_collapse(positions, data.group_ids, areas, collapse_group))
    return dataclasses.replace(
        data,
        positions=positions,
        geometry_positions=vectors,
        adjacency=_with_seam_neighbors(data.adjacency, regions, source, distance_tolerance, adjacency_mode),
        projection="sphere",
    )


def to_result_coordinates(
    positions: NDArray, data: LayoutData, history: list[NDArray] | None
) -> tuple[NDArray, LayoutData, list[NDArray] | None]:
    """The placed symbols in the coordinates of a layout result.

    Returns the positions in the plane, for the transforms; *data* with the region positions and bounds in longitude
    and latitude; and the position history in longitude and latitude.
    """
    lonlat = _lonlat(positions)
    forward = pyproj.Transformer.from_crs(_WGS84, plane_crs(), always_xy=True)
    # an array of one element is read as a scalar by pyproj, with a deprecation warning
    lat = np.resize(lonlat[:, 1], max(len(lonlat), 2))
    y = np.asarray(forward.transform(np.zeros(len(lat)), lat)[1])[: len(lonlat)]
    plane = np.column_stack([RADIUS * np.radians(lonlat[:, 0]), y])
    regions = np.asarray(data.geometry_positions)
    data = dataclasses.replace(data, geometry_positions=_lonlat(regions), bounds=(-180.0, -90.0, 180.0, 90.0))
    return plane, data, None if history is None else [_lonlat(h) for h in history]


def _lonlat(vectors: NDArray) -> NDArray:
    x, y, z = np.asarray(vectors, dtype=float).T
    return np.column_stack([np.degrees(np.arctan2(y, x)), np.degrees(np.arctan2(z, np.hypot(x, y)))])


def _from_plane(xy: NDArray) -> NDArray:
    """Longitude and latitude of points of the plane."""
    inverse = pyproj.Transformer.from_crs(plane_crs(), _WGS84, always_xy=True)
    y = np.resize(np.clip(xy[:, 1], -RADIUS, RADIUS), max(len(xy), 2))
    lat = np.asarray(inverse.transform(np.zeros(len(y)), y)[1])[: len(xy)]
    return np.column_stack([np.degrees(xy[:, 0] / RADIUS), lat])


def _region_centers(regions: NDArray) -> NDArray:
    """Longitude and latitude of the middle of every region given in the plane."""
    return np.array([_central_point(np.array([shapely.transform(region, _from_plane)])) for region in regions])


def _with_seam_neighbors(
    adjacency: NDArray,
    regions: NDArray,
    source: NDArray,
    distance_tolerance: float | None,
    mode: AdjacencyMode,
) -> NDArray:
    """The adjacency matrix with the regions that touch across longitude 180 added."""
    width = 2.0 * np.pi * RADIUS
    parts, region = shapely.get_parts(regions, return_index=True)
    bounds = shapely.bounds(parts)
    # with the western half moved east, longitude 180 is in the middle of the map
    west = bounds[:, 0] + bounds[:, 2] < 0
    moved = parts.copy()
    moved[west] = [shapely.transform(p, lambda c: c + np.array([width, 0.0])) for p in parts[west]]
    moved_regions = gpd.GeoDataFrame(geometry=[shapely.multipolygons(moved[region == i]) for i in range(len(regions))])
    seam = compute_adjacency(moved_regions, mode=mode, distance_tolerance=distance_tolerance)
    # one row per region, then one per symbol; a region is no neighbor of itself
    region_matrix = seam[np.ix_(source, source)]
    region_matrix[source[:, None] == source[None, :]] = 0.0
    out = np.maximum(adjacency, region_matrix)
    if mode == AdjacencyMode.AREA_WEIGHTED and len(source) == len(regions):
        # the weights of a row are shares of the area of all its neighbors
        areas = np.where(out > 0, shapely.area(regions)[None, :], 0.0)
        out = np.divide(areas, areas.sum(axis=1)[:, None], out=np.zeros_like(areas), where=areas > 0)
    return out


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
        if local.area > 0:
            local = shapely.segmentize(local, DEFAULT_DENSIFY)
        projection = pyproj.Proj(f"+proj=laea +lat_0={lat} +lon_0={lon} +ellps=WGS84 +units=m +no_defs")

        def unproject(xy: NDArray, projection: pyproj.Proj = projection) -> NDArray:
            x, y = np.resize(xy, (max(len(xy), 2), 2)).T
            return np.column_stack(projection(x, y, inverse=True))[: len(xy)]

        out.append(_convert(local, unproject, split=True))

    result = symbols.copy()
    result[result.geometry.name] = type(result.geometry)(out, index=result.index, crs=result.crs)
    result = result.set_crs(_WGS84, allow_override=True)
    result["_symbol_x"], result["_symbol_y"] = at[:, 0], at[:, 1]
    cosine = np.sum(_unit_vectors(at[:, 0], at[:, 1]) * _unit_vectors(regions[:, 0], regions[:, 1]), axis=1)
    result["_displacement"] = RADIUS * np.arccos(np.clip(cosine, -1.0, 1.0))
    return result

"""
Symbols of the whole earth (``layout="sphere"``).

Each region is a symbol around a point of the earth. The symbols are placed on the sphere: overlaps are removed with
great-circle distances, so regions on both sides of longitude 180 and across a pole are neighbors, and each symbol is
drawn in the equal-area projection centered on it, so it keeps its shape and area at every latitude. The layout
computes in the cylindrical equal-area plane of :mod:`carto_flow.flow_cartogram.sphere`; :func:`to_globe` turns the
styled symbols into longitude and latitude.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pyproj
import shapely
from numpy.typing import NDArray

from ....flow_cartogram.sphere import RADIUS, plane_crs, to_plane
from ....geo_utils.sphere import DEFAULT_DENSIFY, _central_point, _convert, _unit_vectors
from ..base import Layout, _apply_kwargs_to_options, register_layout
from ..data_prep import LayoutData
from ..layout_result import AlgorithmMetrics, LayoutResult, Transform

__all__ = ["SphereLayout", "SphereLayoutOptions"]

_WGS84 = pyproj.CRS.from_epsg(4326)
#: Overlaps below this share of the smaller radius count as removed.
_TOLERANCE = 1e-3
#: Cap of the iterations that remove the overlaps left after ``max_iterations``.
_CLEANUP_ITERATIONS = 5000
#: Share of the iterations during which the symbols are pulled to their places; after it they only separate.
_ATTRACTION = 0.7


@dataclass
class SphereLayoutOptions:
    """Options of :class:`SphereLayout`.

    Parameters
    ----------
    spacing : float, default 0.05
        Gap between touching symbols, as a share of the sum of their radii.
    max_iterations : int, default 500
        Iterations of attraction and separation. Overlaps that remain are removed afterwards.
    origin_weight : float, default 0.1
        Pull of a symbol toward the middle of its region, per iteration.
    neighbor_weight : float, default 0.3
        Pull of a symbol toward the symbols of neighboring regions that it does not touch, per iteration.
    """

    spacing: float = 0.05
    max_iterations: int = 500
    origin_weight: float = 0.1
    neighbor_weight: float = 0.3

    def __post_init__(self) -> None:
        if not self.spacing >= 0:
            raise ValueError(f"spacing must be 0 or more, got {self.spacing}")
        if not (isinstance(self.max_iterations, int) and self.max_iterations >= 0):
            raise ValueError(f"max_iterations must be a whole number of 0 or more, got {self.max_iterations}")
        if not (self.origin_weight >= 0 and self.neighbor_weight >= 0):
            raise ValueError("origin_weight and neighbor_weight must be 0 or more")


class SphereLayout(Layout):
    """Symbols of the whole earth, placed without overlap on the sphere.

    The input needs a coordinate system (longitude and latitude, or any projection), and the symbols come out in
    longitude and latitude. ``size_normalization="total"`` (the default) gives symbols whose total area on the earth
    is the total area of the regions. ``group_by`` is not supported, and ``pre_scale`` has no effect on the placement.

    Parameters
    ----------
    options : SphereLayoutOptions, optional
        Options of the placement; they can also be given as keyword arguments.
    """

    def __init__(self, options: SphereLayoutOptions | None = None, **kwargs: Any) -> None:
        self._options = _apply_kwargs_to_options(options or SphereLayoutOptions(), kwargs)

    def input_frame(self, gdf: Any) -> Any:
        if gdf.crs is None:
            raise ValueError("layout='sphere' needs input with a coordinate system")
        return to_plane(gdf)

    def _compute(self, data: LayoutData, show_progress: bool = True, save_history: bool = False) -> LayoutResult:
        regions = data.source_gdf.geometry
        if data.valid_mask is not None and len(regions) == len(data.valid_mask):
            regions = regions[data.valid_mask]
        centers = _region_centers(np.asarray(regions.values, dtype=object))
        source = data.source_indices if data.source_indices is not None else np.arange(len(centers))
        origin = _unit_vectors(centers[:, 0], centers[:, 1])[source]
        radii = np.asarray(data.sizes, dtype=float)
        angles = np.arccos(np.clip(1.0 - radii**2 / (2.0 * RADIUS**2), -1.0, 1.0))
        adjacency = _with_seam_neighbors(data, np.asarray(regions.values, dtype=object))
        positions, iterations, overlaps = _place(origin, angles, adjacency, self._options)

        lon = np.arctan2(positions[:, 1], positions[:, 0])
        lat = np.degrees(np.arcsin(np.clip(positions[:, 2], -1.0, 1.0)))
        base_size = float(np.mean(radii))
        transforms = [
            Transform(position=(float(x), float(y)), scale=float(r / base_size) if base_size > 0 else 1.0)
            for x, y, r in zip(RADIUS * lon, _plane_y(lat), radii, strict=True)
        ]
        from ...symbols import CircleSymbol

        return LayoutResult(
            canonical_symbol=CircleSymbol(),
            transforms=transforms,
            base_size=base_size,
            # in longitude and latitude, like the finished symbols; the transforms are in the plane
            positions=centers,
            sizes=radii,
            adjacency=adjacency,
            bounds=(-180.0, -90.0, 180.0, 90.0),
            crs=plane_crs().to_wkt(),
            layout_type="sphere",
            metrics=AlgorithmMetrics(converged=overlaps == 0, iterations=iterations, final_overlaps=overlaps),
            valid_mask=data.valid_mask,
            source_indices=data.source_indices,
            group_ids=data.group_ids,
        )


register_layout("sphere", SphereLayout)


def _plane_y(lat: NDArray) -> NDArray:
    forward = pyproj.Transformer.from_crs(_WGS84, plane_crs(), always_xy=True)
    # an array of one element is read as a scalar, with a deprecation warning
    values = np.repeat(lat, 2) if len(lat) == 1 else lat
    return np.asarray(forward.transform(np.zeros(len(values)), values)[1])[: len(lat)]


def _region_centers(regions: NDArray) -> NDArray:
    """Longitude and latitude of the middle of every region given in the plane."""
    inverse = pyproj.Transformer.from_crs(plane_crs(), _WGS84, always_xy=True)

    def unproject(coordinates: NDArray) -> NDArray:
        lat = inverse.transform(np.zeros(len(coordinates)), np.clip(coordinates[:, 1], -RADIUS, RADIUS))[1]
        return np.column_stack([np.degrees(coordinates[:, 0] / RADIUS), np.asarray(lat)])

    return np.array([_central_point(np.array([shapely.transform(region, unproject)])) for region in regions])


def _with_seam_neighbors(data: LayoutData, regions: NDArray) -> NDArray:
    """The adjacency matrix with the regions that touch across longitude 180 added."""
    from ....geo_utils import find_bordering_pairs, mean_region_diameter

    adjacency = np.asarray(data.adjacency, dtype=float)
    if data.user_adjacency:
        return adjacency
    width = 2.0 * np.pi * RADIUS
    parts, region = shapely.get_parts(regions, return_index=True)
    bounds = shapely.bounds(parts)
    west, east = bounds[:, 0] < -width / 2 + 1.0, bounds[:, 2] > width / 2 - 1.0
    if not (west.any() and east.any()):
        return adjacency
    seam = np.flatnonzero(west | east)
    moved = [shapely.transform(parts[i], lambda c: c + np.array([width, 0.0])) if west[i] else parts[i] for i in seam]
    tolerance = 0.01 * mean_region_diameter(list(regions))
    pairs = find_bordering_pairs(moved, buffer=tolerance, min_length=5 * tolerance)
    source = data.source_indices if data.source_indices is not None else np.arange(len(regions))
    weight = float(adjacency[adjacency > 0].mean()) if (adjacency > 0).any() else 1.0
    out = adjacency.copy()
    for first, second, *_ in pairs:
        i, j = region[seam[first]], region[seam[second]]
        if i != j:
            out[np.ix_(source == i, source == j)] = np.maximum(out[np.ix_(source == i, source == j)], weight)
            out[np.ix_(source == j, source == i)] = np.maximum(out[np.ix_(source == j, source == i)], weight)
    return out


def _normalize(vectors: NDArray) -> NDArray:
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def _toward(positions: NDArray, first: NDArray, second: NDArray) -> tuple[NDArray, NDArray]:
    """Angles between pairs of points and the unit direction along the sphere from the first to the second."""
    a, b = positions[first], positions[second]
    dot = np.clip(np.sum(a * b, axis=1), -1.0, 1.0)
    tangent = b - dot[:, None] * a
    length = np.linalg.norm(tangent, axis=1, keepdims=True)
    return np.arccos(dot), tangent / np.where(length > 0, length, 1.0)


def _place(
    origin: NDArray, angles: NDArray, adjacency: NDArray, options: SphereLayoutOptions
) -> tuple[NDArray, int, int]:
    """Positions on the unit sphere, the iterations used and the pairs that still overlap."""
    n = len(origin)
    # symbols that start at the same point are spread on a small spiral, so that each pair has a direction
    turn = np.arange(n) * np.pi * (3.0 - np.sqrt(5.0))
    helper = np.where(np.abs(origin[:, 2:]) < 0.9, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])
    east = _normalize(np.cross(helper, origin))
    north = np.cross(origin, east)
    spread = (0.05 * angles * np.sqrt(np.arange(n) / max(n, 1)))[:, None]
    positions = _normalize(origin + spread * (np.cos(turn)[:, None] * east + np.sin(turn)[:, None] * north))

    first, second = np.triu_indices(n, k=1)
    reach = (angles[first] + angles[second]) * (1.0 + options.spacing)
    allowed = _TOLERANCE * np.minimum(angles[first], angles[second])
    share = angles[second] ** 2 / np.maximum(angles[first] ** 2 + angles[second] ** 2, 1e-30)
    linked = np.flatnonzero(adjacency[first, second] + adjacency[second, first] > 0)
    degree = np.zeros(n)
    np.add.at(degree, first[linked], 1.0)
    np.add.at(degree, second[linked], 1.0)
    attraction_steps = int(_ATTRACTION * options.max_iterations)

    iteration = 0
    for iteration in range(1, options.max_iterations + _CLEANUP_ITERATIONS + 1):
        if iteration <= attraction_steps:
            strength = 1.0 - (iteration - 1) / attraction_steps
            pull = options.origin_weight * (origin - positions * np.sum(origin * positions, axis=1)[:, None])
            if len(linked):
                i, j = first[linked], second[linked]
                distance, direction = _toward(positions, i, j)
                gap = np.maximum(distance - reach[linked], 0.0)[:, None] * 0.5
                links = np.zeros_like(positions)
                np.add.at(links, i, gap * direction)
                np.add.at(links, j, gap * _toward(positions, j, i)[1])
                pull += options.neighbor_weight * links / np.maximum(degree, 1.0)[:, None]
            positions = _normalize(positions + strength * pull)

        distance = np.arccos(np.clip(np.sum(positions[first] * positions[second], axis=1), -1.0, 1.0))
        overlap = reach - distance
        hit = np.flatnonzero(overlap > allowed)
        if not len(hit):
            if iteration > attraction_steps:
                return positions, iteration, 0
            continue
        i, j = first[hit], second[hit]
        move = np.zeros_like(positions)
        count = np.zeros(n)
        # the smaller symbol of a pair gives way more
        np.add.at(move, i, -(overlap[hit] * share[hit])[:, None] * _toward(positions, i, j)[1])
        np.add.at(move, j, -(overlap[hit] * (1.0 - share[hit]))[:, None] * _toward(positions, j, i)[1])
        np.add.at(count, i, 1.0)
        np.add.at(count, j, 1.0)
        positions = _normalize(positions + move / np.sqrt(np.maximum(count, 1.0))[:, None])

    distance = np.arccos(np.clip(np.sum(positions[first] * positions[second], axis=1), -1.0, 1.0))
    return positions, iteration, int(np.sum(reach - distance > allowed))


def to_globe(symbols: Any, regions: NDArray) -> Any:
    """Symbols styled in the plane, in longitude and latitude.

    Parameters
    ----------
    symbols : GeoDataFrame
        Styled symbols with ``_symbol_x`` and ``_symbol_y``, the centers in the plane of the layout.
    regions : array of shape (n, 2)
        Longitude and latitude of the middle of the region of every symbol.

    Returns
    -------
    GeoDataFrame
        Each symbol drawn in the equal-area projection centered on it and converted to longitude and latitude.
        ``_symbol_x`` and ``_symbol_y`` are longitude and latitude, ``_displacement`` the distance on the sphere in
        meters from the middle of the region.
    """
    inverse = pyproj.Transformer.from_crs(plane_crs(), _WGS84, always_xy=True)

    def lonlat(x: NDArray, y: NDArray) -> NDArray:
        values = np.repeat(y, 2) if len(y) == 1 else y
        lat = np.asarray(inverse.transform(np.zeros(len(values)), np.clip(values, -RADIUS, RADIUS))[1])[: len(y)]
        return np.column_stack([np.degrees(x / RADIUS), lat])

    centers = symbols[["_symbol_x", "_symbol_y"]].to_numpy(dtype=float)
    at = lonlat(centers[:, 0], centers[:, 1])
    out = []
    for geometry, center, (lon, lat) in zip(symbols.geometry.values, centers, at, strict=True):
        if geometry is None or geometry.is_empty or not geometry.area > 0:
            out.append(shapely.Polygon())
            continue
        local = shapely.segmentize(shapely.transform(geometry, lambda c: c - center), DEFAULT_DENSIFY)  # noqa: B023
        projection = pyproj.Proj(f"+proj=laea +lat_0={lat} +lon_0={lon} +ellps=WGS84 +units=m +no_defs")

        def unproject(xy: NDArray, projection: pyproj.Proj = projection) -> NDArray:
            x, y = xy.T
            return np.column_stack(projection(x, y, inverse=True))

        out.append(_convert(local, unproject, split=True))

    result = symbols.copy()
    result[result.geometry.name] = type(result.geometry)(out, index=result.index, crs=result.crs)
    result = result.set_crs(_WGS84, allow_override=True)
    result["_symbol_x"], result["_symbol_y"] = at[:, 0], at[:, 1]
    cosine = np.sum(_unit_vectors(at[:, 0], at[:, 1]) * _unit_vectors(regions[:, 0], regions[:, 1]), axis=1)
    result["_displacement"] = RADIUS * np.arccos(np.clip(cosine, -1.0, 1.0))
    return result

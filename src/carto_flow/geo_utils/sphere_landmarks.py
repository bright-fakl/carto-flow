"""
Positions of landmarks in the cells or symbols that represent regions on the sphere.

The mapping of :func:`.landmarks.place_landmarks` works on planar outlines. Here every region and its landmarks are
projected to a Lambert azimuthal equal-area projection centered on the region, and its cell to one centered on the
cell. Directions are compared along the great circle between the two centers, so that the orientation is also kept at
and near a pole, where the north of one projection is not that of the other.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import pyproj
import shapely
from numpy.typing import NDArray

from .landmarks import place_landmarks
from .local import _forward, _inverse, local_projection
from .region_landmarks import map_by_region
from .sphere import (
    _LARGEST_LAEA,
    DEFAULT_DENSIFY,
    _convert,
    _ellipsoid_area,
    _farthest_angle,
    ellipsoid_parameters,
    geodesic_area,
)

__all__ = ["place_landmarks_on_sphere"]

# Longest edge of a region or cell, in degrees, before it is projected, so that it stays the line in longitude and
# latitude: a region by which its landmarks are found is the one that is mapped.
_STEP = 0.5


def _rotated(geometry: Any, angle: float) -> Any:
    """``geometry`` turned counterclockwise about the origin."""
    cos, sin = np.cos(angle), np.sin(angle)
    return shapely.transform(geometry, lambda c: c @ np.array([[cos, sin], [-sin, cos]]))


def _densified(geometries: Any) -> NDArray[np.object_]:
    """Geometries in longitude and latitude with edges of at most ``_STEP``. A region or cell collapsed to a point has
    no edges and stays as it is (``shapely.segmentize`` rejects it)."""
    out = np.atleast_1d(np.asarray(geometries, dtype=object)).copy()
    edges = (shapely.area(out) > 0) | (shapely.length(out) > 0)
    out[edges] = shapely.segmentize(out[edges], _STEP)
    return out


def _turn_of_north(start: pyproj.Proj, end: pyproj.Proj, geod: pyproj.Geod) -> float:
    """How much the azimuth of a direction grows when it is carried from the center of ``start`` to that of ``end``."""
    lon_a, lat_a = start(0.0, 0.0, inverse=True)
    lon_b, lat_b = end(0.0, 0.0, inverse=True)
    forward, backward, distance = geod.inv(lon_a, lat_a, lon_b, lat_b)
    return float(np.radians(backward + 180.0 - forward)) if distance > 1.0 else 0.0


def place_landmarks_on_sphere(
    landmarks: Sequence[Any], regions: Any, cells: Sequence[Any], crs: pyproj.CRS
) -> NDArray[np.object_]:
    """The ``landmarks`` moved from ``regions`` into ``cells``, all in longitude and latitude.

    ``regions`` is a GeoSeries, ``cells`` one geometry per region, and ``crs`` their geographic coordinate system. A
    landmark of region ``i`` ends in ``cells[i]``, as with :func:`.landmarks.place_landmarks`; results are split at
    longitude 180. What lies outside all regions stays where it is. So do the landmarks of a region that covers more
    than half of the earth, or reaches too far around it for one projection, with a warning.
    """
    shape = ellipsoid_parameters(crs)
    geod = crs.get_geod()
    if geod is None:
        raise ValueError(f"{crs.name!r} has no ellipsoid")
    areas = _densified(regions.values)
    too_large: list[Any] = []

    def move(k: int, shapes: list) -> list:
        region = areas[k]
        from_region, flat_region = local_projection(region, shape)
        center = from_region(0.0, 0.0, inverse=True)
        half = _ellipsoid_area(geod) / 2.0
        if _farthest_angle(np.array([region]), *center) > _LARGEST_LAEA or geodesic_area(region, crs)[0] > half:
            too_large.append(regions.index[k])
            return shapes
        to_cell, flat_cell = local_projection(_densified(cells[k])[0], shape)
        turn = _turn_of_north(from_region, to_cell, geod)
        flat = [_forward(s, from_region) for s in shapes]
        placed = place_landmarks(flat, [flat_region], [_rotated(flat_cell, turn)], nearest=True)
        out = []
        for geometry in placed:
            geometry = _rotated(geometry, -turn)
            if geometry.area > 0:
                geometry = shapely.segmentize(geometry, DEFAULT_DENSIFY)
            out.append(_convert(geometry, _inverse(to_cell), split=True))
        return out

    out = map_by_region(landmarks, regions.values, move)
    if too_large:
        warnings.warn(
            f"the landmarks of rows {too_large[:10]!r} stay where they are: these regions cover too much of the earth "
            "for one projection. Split them into smaller regions.",
            UserWarning,
            stacklevel=2,
        )
    return out

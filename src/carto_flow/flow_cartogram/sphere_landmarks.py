"""
Landmarks of the flow cartogram on the sphere (``projection="sphere"``).

Landmarks are points, lines and polygons that the flow carries along with the regions. In the plane of the sphere
(see :mod:`._sphere`) every vertex of a point or line moves on its own by the velocity at its position, as the vertices
of the regions do (:func:`.sphere_rings._move`), so a vertex that leaves a pole or crosses longitude 180 keeps its
neighbors. Polygons are carried as the regions are, with :class:`.sphere_rings.SphereRings`, so a polygon around a pole
stays closed along it. The edges are straight in the plane.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import shapely
from numpy.typing import NDArray

from ..geo_utils.plane import _WGS84, from_plane, lonlat_to_plane, plane_crs, plane_to_lonlat
from ..geo_utils.sphere import _SEAM_SNAP, DEFAULT_DENSIFY, to_lonlat
from .sphere_rings import DegradedRingError, SphereRings, _move

if TYPE_CHECKING:
    import geopandas as gpd

__all__ = [
    "SphereLandmarks",
    "coords_from_plane",
    "coords_to_plane",
    "landmarks_from_plane",
    "landmarks_to_plane",
    "move_points",
]

_POINTS = (0, 4)  # Point, MultiPoint
_LINES = (1, 5)  # LineString, MultiLineString
_POLYGONS = (3, 6)  # Polygon, MultiPolygon


def landmarks_to_plane(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """The landmarks in the plane of the sphere domain (see :func:`.sphere.to_plane`).

    Points, lines and polygons are accepted; longitudes are not wrapped, so a line may continue beyond ±180. Polygons
    are cleaned and closed along a pole as the regions are.
    """
    if gdf.crs is None:
        raise ValueError("projection='sphere' needs landmarks with a coordinate system")
    lonlat = to_lonlat(gdf) if gdf.crs.is_projected else gdf.to_crs(_WGS84)
    geometries = np.asarray(lonlat.geometry.values, dtype=object)
    present = np.array([g is not None and not g.is_empty for g in geometries])
    kinds = shapely.get_type_id(geometries)
    bad = present & ~np.isin(kinds, _POINTS + _LINES + _POLYGONS)
    if bad.any():
        raise ValueError(
            f"projection='sphere': landmarks must be points, lines or polygons; rows {gdf.index[bad][:10].tolist()!r} are not"
        )
    for row in np.flatnonzero(present & np.isin(kinds, _LINES + _POLYGONS)):
        for part in shapely.get_parts(
            shapely.get_rings(geometries[row]) if kinds[row] in _POLYGONS else geometries[row]
        ):
            lon, lat = shapely.get_coordinates(part).T
            jump = np.abs(np.diff(lon)) > 180.0
            jump &= ~((np.abs(lat[1:]) > 90.0 - 1e-9) & (np.abs(lat[:-1]) > 90.0 - 1e-9))  # along a pole
            if jump.any():
                raise ValueError(
                    f"projection='sphere': landmark row {gdf.index[row]!r} has an edge that spans more than 180 degrees "
                    "of longitude. Split it at longitude 180."
                )
    projected = geometries.copy()
    projected[present] = [shapely.transform(g, lonlat_to_plane) for g in geometries[present]]
    polygons = present & np.isin(kinds, _POLYGONS)
    if polygons.any():
        projected[polygons] = SphereRings(projected[polygons]).geometries()
    out = lonlat.copy()
    out[lonlat.geometry.name] = type(lonlat.geometry)(projected, index=lonlat.index)
    return out.set_crs(plane_crs(), allow_override=True)


def landmarks_from_plane(geometries: Any) -> NDArray[np.object_]:
    """Longitude and latitude of landmarks in the plane, split at the antimeridian.

    A point is at longitude in (-180, 180]; a line is cut where it crosses longitude 180 and each piece is in
    [-180, 180]; a polygon is split as the regions are (:func:`.sphere.from_plane`).
    """
    geometries = np.asarray(geometries, dtype=object)
    out = np.empty(len(geometries), dtype=object)
    for i, geometry in enumerate(geometries):
        if geometry is None or geometry.is_empty:
            out[i] = geometry
        elif geometry.geom_type in ("Polygon", "MultiPolygon"):
            out[i] = from_plane([geometry])[0]
        elif geometry.geom_type in ("Point", "MultiPoint"):
            out[i] = shapely.transform(geometry, lambda c: _unproject(c, wrap=True))
        else:
            if geometry.length > 0:
                geometry = shapely.segmentize(geometry, DEFAULT_DENSIFY)
            out[i] = _split_line(shapely.transform(geometry, _unproject))
    return out


def _unproject(coordinates: NDArray, wrap: bool = False) -> NDArray:
    """Longitude and latitude in degrees of plane coordinates; longitudes snapped to the antimeridian, not wrapped."""
    lon, lat = plane_to_lonlat(coordinates).T
    seam = 180.0 + 360.0 * np.round((lon - 180.0) / 360.0)
    lon = np.where(np.abs(lon - seam) < _SEAM_SNAP, seam, lon)
    if wrap:
        lon = lon - 360.0 * np.ceil((lon - 180.0) / 360.0)
    return np.column_stack([lon, lat])


def _split_line(line: Any) -> Any:
    """The line cut at the antimeridians it crosses, every piece moved to longitudes in [-180, 180]."""
    low, _, high, _ = line.bounds
    if low >= -180.0 and high <= 180.0:
        return line
    pieces: list[Any] = []
    for turn in range(int(np.floor((low + 180.0) / 360.0)), int(np.ceil((high - 180.0) / 360.0)) + 1):
        offset = 360.0 * turn
        piece = shapely.intersection(line, shapely.box(offset - 180.0, -90.0, offset + 180.0, 90.0))
        piece = shapely.transform(piece, lambda c, o=offset: c - [o, 0.0])
        pieces += [p for p in shapely.get_parts(piece) if p.geom_type == "LineString" and p.length > 0]
    return pieces[0] if len(pieces) == 1 else shapely.MultiLineString(pieces)


class SphereLandmarks:
    """The landmarks of a sphere morph, with ``coords`` (all vertices) and ``reconstruct`` like ``GeometryCoordinates``.

    It takes landmarks in the plane (:func:`landmarks_to_plane` or a result). ``displace`` moves them with the
    velocity of the morph.
    """

    def __init__(self, geometries: Any) -> None:
        self._geometries = np.asarray(geometries, dtype=object)
        present = np.array([g is not None and not g.is_empty for g in self._geometries])
        polygons = present & np.isin(shapely.get_type_id(self._geometries), _POLYGONS)
        self._polygons = np.flatnonzero(polygons)
        self._others = np.flatnonzero(~polygons)
        self._xy = shapely.get_coordinates(self._geometries[self._others])
        self._single = np.arange(len(self._xy) + 1, dtype=np.int64)  # every vertex moves on its own
        try:
            self._rings = SphereRings(self._geometries[self._polygons]) if len(self._polygons) else None
        except ValueError as error:
            raise ValueError(str(error).replace("region", "landmark polygon")) from error

    @property
    def coords(self) -> NDArray:
        """The vertices of the points and lines, then those of the polygons."""
        return np.vstack([self._xy, self._rings.coords]) if self._rings is not None else self._xy

    @coords.setter
    def coords(self, value: NDArray) -> None:
        self._xy = np.array(value[: len(self._xy)])
        if self._rings is not None:
            self._rings.coords = np.array(value[len(self._xy) :])

    def state(self) -> tuple[NDArray, tuple | None]:
        """The current positions, to return to them with :meth:`restore`."""
        return self._xy.copy(), self._rings.state() if self._rings is not None else None

    def restore(self, state: tuple[NDArray, tuple | None]) -> None:
        """Return to a state of :meth:`state`."""
        self._xy = state[0].copy()
        if self._rings is not None:
            self._rings.restore(state[1])  # type: ignore[arg-type]

    def prescale(self, move: Callable[[NDArray], NDArray]) -> None:
        """Move every vertex with *move*, the pre-scaling of the regions (:func:`.sphere_prescale.prescale_points`)."""
        if len(self._xy):
            self._xy = move(self._xy)
        rings = self._rings
        if rings is None:
            return
        moved = []
        for r in range(len(rings.ring_off) - 1):
            ring = rings.coords[rings.ring_off[r] : rings.ring_off[r + 1]]
            xy = move(ring)
            if np.array_equal(xy, ring):
                moved.append(ring)
                continue
            cleaned = SphereRings._clean(xy, bool(rings.exterior[r]))
            if cleaned is None:
                raise ValueError(
                    "projection='sphere': component_scaling='prescale' reduces a landmark polygon to a point"
                )
            moved.append(cleaned)
        rings.ring_off = np.concatenate([[0], np.cumsum([len(xy) for xy in moved])]).astype(np.int64)
        rings.coords = np.vstack(moved)

    def displace(self, ve: NDArray, vn: NDArray, trig: NDArray, dt: float) -> None:
        """Move the vertices on the sphere with the velocity ``(ve, vn)`` east and north at the cell centers."""
        if len(self._xy):
            x, y = np.ascontiguousarray(self._xy[:, 0]), np.ascontiguousarray(self._xy[:, 1])
            self._xy = _move(x, y, self._single, ve, vn, trig, dt)
        if self._rings is not None:
            try:
                self._rings.displace(ve, vn, trig, dt)
            except DegradedRingError as error:
                raise DegradedRingError(str(error).replace("region", "landmark polygon")) from error

    def reconstruct(self) -> list[Any]:
        """The landmarks in the plane at the current positions."""
        out = self._geometries.copy()
        out[self._others] = shapely.set_coordinates(self._geometries[self._others].copy(), self._xy)
        if self._rings is not None:
            out[self._polygons] = self._rings.geometries()
        return list(out)


def move_points(xy: NDArray, ve: NDArray, vn: NDArray, trig: NDArray, dt: float) -> NDArray:
    """Plane coordinates of points moved on the sphere, each from its own position, like the landmark vertices."""
    x, y = np.ascontiguousarray(xy[:, 0]), np.ascontiguousarray(xy[:, 1])
    return _move(x, y, np.arange(len(xy) + 1, dtype=np.int64), ve, vn, trig, dt)


def coords_to_plane(coords: Any) -> Any:
    """Displacement coordinates (points, grid or mesh, longitude and latitude) in the plane, in the same format."""
    from .algorithm import _convert_coords_to_input_format, _detect_coordinate_format, _normalize_coordinates

    fmt, size = _detect_coordinate_format(coords)
    xy = np.asarray(_normalize_coordinates(coords, fmt), dtype=float)
    if len(xy) and (np.abs(xy[:, 1]) > 90.0).any():
        raise ValueError("projection='sphere': coords must be longitude and latitude in degrees")
    return _convert_coords_to_input_format(lonlat_to_plane(xy), fmt, size)


def coords_from_plane(coords: Any) -> Any:
    """Displacement coordinates in the plane as longitude and latitude, in the same format.

    Points are wrapped to longitudes in (-180, 180]; the grid and mesh formats are not wrapped.
    """
    from .algorithm import _convert_coords_to_input_format, _detect_coordinate_format, _normalize_coordinates

    fmt, size = _detect_coordinate_format(coords)
    xy = _unproject(np.asarray(_normalize_coordinates(coords, fmt), dtype=float), wrap=fmt == "points")
    return _convert_coords_to_input_format(xy, fmt, size)

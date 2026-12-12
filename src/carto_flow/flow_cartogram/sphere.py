"""
Flow cartogram on the sphere (``MorphOptions(domain="sphere")``).

The regions are held in the Lambert cylindrical equal-area plane of the authalic sphere: ``x = R * longitude`` and
``y = R * sin(authalic latitude)``, a rectangle of width ``2 pi R`` and height ``2 R`` whose areas are the areas on the
earth. A region around a pole is closed along the pole line. The density is rasterized on a longitude-latitude grid, the
velocity is the gradient of the solution of the Poisson equation with the Laplace-Beltrami operator of the sphere, and
the vertices move on the sphere, across the antimeridian and the poles (:mod:`.sphere_rings`).
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

import numpy as np
import pyproj
import scipy.fft
import shapely
from numba import njit
from numpy.typing import NDArray

from ..geo_utils.sphere import DEFAULT_DENSIFY, _convert, to_lonlat
from .displacement import max_velocity_magnitude
from .grid import Grid, GridSpec

if TYPE_CHECKING:
    import geopandas as gpd

__all__ = [
    "RADIUS",
    "SphereVelocityComputer",
    "from_plane",
    "lonlat_to_plane",
    "plane_crs",
    "plane_to_lonlat",
    "sphere_grid",
    "to_plane",
]

_WGS84 = pyproj.CRS.from_epsg(4326)
_GEOD = pyproj.Geod(ellps="WGS84")
_A, _E2 = _GEOD.a, _GEOD.es


def _authalic_radius() -> float:
    e = np.sqrt(_E2)
    q_pole = 1.0 + (1.0 - _E2) / (2.0 * e) * np.log((1.0 + e) / (1.0 - e))
    return float(_A * np.sqrt(q_pole / 2.0))


#: Radius of the sphere with the area of the WGS 84 ellipsoid, in meters.
RADIUS = _authalic_radius()


def plane_crs() -> pyproj.CRS:
    """The coordinate system of the plane: cylindrical equal-area with the proportions of the authalic sphere."""
    # PROJ's cea on the ellipsoid has x = a k0 * longitude; k0 = R / a is set through the latitude of true scale.
    k2 = (RADIUS / _A) ** 2
    standard = float(np.degrees(np.arcsin(np.sqrt((1.0 - k2) / (1.0 - k2 * _E2)))))
    return pyproj.CRS.from_proj4(f"+proj=cea +lat_ts={standard!r} +lon_0=0 +ellps=WGS84 +units=m +no_defs")


def to_plane(gdf: gpd.GeoDataFrame, option: str = "domain='sphere'") -> gpd.GeoDataFrame:
    """The regions in the plane of the sphere domain.

    Longitudes are not wrapped: a polygon whose longitudes continue beyond ±180 stays in one piece. Projected input is
    converted to longitude and latitude first. Repeated points and runs along a pole line or back and forth along the
    antimeridian are removed, and a ring around a pole is closed along it from its vertex nearest to the pole, as the
    morph does. *option* is how the error messages name the request.
    """
    from .sphere_rings import SphereRings

    if gdf.crs is None:
        raise ValueError(f"{option} needs input with a coordinate system")
    lonlat = to_lonlat(gdf) if gdf.crs.is_projected else gdf.to_crs(_WGS84)
    geometries = np.asarray(lonlat.geometry.values, dtype=object)
    _check_rings(geometries, gdf.index, option)

    crs = plane_crs()
    plane = np.array(
        [g if g is None or g.is_empty else shapely.transform(g, lonlat_to_plane) for g in geometries], dtype=object
    )
    # a region collapsed to a point has no rings to clean and stays as it is; a stand-in keeps the row numbers
    collapsed = shapely.area(plane) == 0
    collapsed &= ~shapely.is_empty(plane)
    cleaned = np.array(
        SphereRings(np.where(collapsed, shapely.box(0.0, 0.0, 1e5, 1e5), plane)).geometries(), dtype=object
    )
    out = lonlat.copy()
    name = lonlat.geometry.name
    out[name] = type(lonlat.geometry)(np.where(collapsed, plane, cleaned), index=lonlat.index, crs=lonlat.crs)
    return out.set_crs(crs, allow_override=True)


@functools.lru_cache(maxsize=1)
def _forward() -> pyproj.Transformer:
    return pyproj.Transformer.from_crs(_WGS84, plane_crs(), always_xy=True)


def lonlat_to_plane(coordinates: NDArray) -> NDArray:
    """Plane coordinates of longitudes and latitudes in degrees (columns), longitudes not wrapped."""
    lat = np.resize(coordinates[:, 1], max(len(coordinates), 2))  # pyproj converts a single point through a scalar
    _, y = _forward().transform(np.zeros(len(lat)), lat)
    y = y[: len(coordinates)]
    return np.column_stack([RADIUS * np.radians(coordinates[:, 0]), np.clip(y, -RADIUS, RADIUS)])


@functools.lru_cache(maxsize=1)
def _inverse() -> pyproj.Transformer:
    return pyproj.Transformer.from_crs(plane_crs(), _WGS84, always_xy=True)


def plane_to_lonlat(coordinates: NDArray) -> NDArray:
    """Longitudes and latitudes in degrees (columns) of plane coordinates, longitudes not wrapped."""
    y = np.resize(np.clip(coordinates[:, 1], -RADIUS, RADIUS), max(len(coordinates), 2))
    _, lat = _inverse().transform(np.zeros(len(y)), y)
    lat = lat[: len(coordinates)]
    return np.column_stack([np.degrees(coordinates[:, 0] / RADIUS), lat])


def _check_rings(geometries: NDArray, index: Any, option: str) -> None:
    """Reject rings with an edge that jumps across the antimeridian, which would cross the whole map instead."""
    rings, region = shapely.get_rings(geometries, return_index=True)
    coordinates, ring = shapely.get_coordinates(rings, return_index=True)
    jump = (ring[1:] == ring[:-1]) & (np.abs(np.diff(coordinates[:, 0])) > 180.0)
    # an edge along a pole is a single point on the earth
    jump &= ~((np.abs(coordinates[1:, 1]) > 90.0 - 1e-9) & (np.abs(coordinates[:-1, 1]) > 90.0 - 1e-9))
    if jump.any():
        rows = index[np.unique(region[ring[:-1][jump]])].tolist()
        raise ValueError(
            f"{option}: rows {rows[:10]!r} have edges that span more than 180 degrees of longitude. Split "
            "polygons at longitude 180, and close a polygon around a pole along the antimeridian and the pole."
        )


def from_plane(geometries: Any) -> NDArray[np.object_]:
    """Longitude and latitude of geometries in the plane, split at the antimeridian."""
    out = np.empty(len(geometries), dtype=object)
    for i, geometry in enumerate(geometries):
        if geometry is None or geometry.is_empty:
            out[i] = geometry
            continue
        if geometry.area > 0 or geometry.length > 0:
            geometry = shapely.segmentize(geometry, DEFAULT_DENSIFY)
        converted = _convert(geometry, plane_to_lonlat, split=True)
        if isinstance(converted, shapely.MultiPolygon) and not converted.is_valid:
            # parts that were on both sides of the antimeridian in the plane can share a border after the split
            merged = shapely.union_all(list(converted.geoms))
            converted = merged if merged.is_valid else converted
        out[i] = converted
    return out


def sphere_grid(size: int | tuple[int | None, int | None] | GridSpec | None) -> Grid:
    """The longitude-latitude grid of the sphere; *size* is the number of cells around the equator, or ``(nx, ny)``.

    The grid has ``x = R * longitude`` and ``y = R * latitude``, so its cells are square at the equator. The number of
    cells around the equator must be even; ``ny`` defaults to half of it.
    """
    if isinstance(size, GridSpec):
        size = size.size
    if size is None:
        size = 256
    nx, ny = (size, None) if isinstance(size, int) else size
    if nx is None:
        nx = 2 * max(int(ny), 2)  # type: ignore[arg-type]
    if ny is None:
        ny = max(nx // 2, 2)
    if nx % 2:
        raise ValueError(f"domain='sphere' needs an even number of grid cells around the equator, got {nx}")
    return Grid((-np.pi * RADIUS, -0.5 * np.pi * RADIUS, np.pi * RADIUS, 0.5 * np.pi * RADIUS), (nx, ny))


@njit(cache=True)
def _solve_modes(lower: NDArray, diagonal: NDArray, shift: NDArray, rhs: NDArray) -> NDArray:
    """Solve one symmetric tridiagonal system per column of *rhs*, with ``diagonal - shift[m]`` on the diagonal."""
    ny, nm = rhs.shape
    out = np.empty((ny, nm), dtype=np.complex128)
    ratio = np.empty(ny)
    for m in range(nm):
        pivot = diagonal[0] - shift[0, m]
        out[0, m] = rhs[0, m] / pivot
        for i in range(1, ny):
            ratio[i] = lower[i - 1] / pivot
            pivot = diagonal[i] - shift[i, m] - lower[i - 1] * ratio[i]
            out[i, m] = (rhs[i, m] - lower[i - 1] * out[i - 1, m]) / pivot
        for i in range(ny - 2, -1, -1):
            out[i, m] -= ratio[i + 1] * out[i + 1, m]
    return out


class SphereVelocityComputer:
    """Velocity field on the sphere from a density on the longitude-latitude grid of :func:`sphere_grid`.

    Solves ``laplacian(phi) = rho - mean(rho)`` with the Laplace-Beltrami operator by finite volumes: a Fourier
    transform in longitude and one tridiagonal system per wavenumber. No flux passes through the poles, which are
    points. :meth:`compute` returns the surface gradient of phi as its east and north components at the cell centers;
    the latitude derivative in a row next to a pole uses the same row on the opposite meridian.
    """

    def __init__(self, grid: Grid, threads: int | None = None) -> None:
        self.threads = threads
        self.nx, self.ny = grid.sx, grid.sy
        if self.nx % 2:
            raise ValueError("the sphere grid needs an even number of cells around the equator")
        self.d_lon = 2.0 * np.pi / self.nx
        self.d_lat = np.pi / self.ny
        lat_faces = -0.5 * np.pi + np.arange(self.ny + 1) * self.d_lat
        lat = 0.5 * (lat_faces[1:] + lat_faces[:-1])
        lon = -np.pi + (np.arange(self.nx) + 0.5) * self.d_lon
        self.cos = np.cos(lat)
        cos_faces = np.cos(lat_faces)
        cos_faces[[0, -1]] = 0.0  # the poles have no length
        self.area = self.d_lon * np.diff(np.sin(lat_faces))
        ratio = self.d_lon / self.d_lat
        self.lower = cos_faces[1:-1] * ratio
        self.diagonal = -(cos_faces[1:] + cos_faces[:-1]) * ratio
        modes = 2.0 - 2.0 * np.cos(np.arange(self.nx // 2 + 1) * self.d_lon)
        self.shift = modes[None, :] * (self.d_lat / (self.cos[:, None] * self.d_lon))
        self.shift[:, 0] = 1e-9  # the constant mode has no unique solution
        #: sin and cos of the longitudes and latitudes of the cell centers, for :meth:`SphereRings.displace`
        self.trig = np.zeros((4, max(self.nx, self.ny)))
        self.trig[0, : self.nx], self.trig[1, : self.nx] = np.sin(lon), np.cos(lon)
        self.trig[2, : self.ny], self.trig[3, : self.ny] = np.sin(lat), self.cos

    def compute(self, rho: NDArray) -> tuple[NDArray, NDArray]:
        weights = self.area[:, None]
        mean = float((rho * weights).sum() / (weights.sum() * self.nx))
        spectrum = scipy.fft.rfft((rho - mean) * weights, axis=1, workers=self.threads)
        solution = _solve_modes(self.lower, self.diagonal, self.shift, spectrum)
        phi = scipy.fft.irfft(solution, n=self.nx, axis=1, workers=self.threads)
        across = np.roll(phi, self.nx // 2, axis=1)  # the cells on the other side of a pole
        rows = np.vstack([across[:1], phi, across[-1:]])
        north = RADIUS * (rows[2:] - rows[:-2]) / (2.0 * self.d_lat)
        east = RADIUS * (np.roll(phi, -1, axis=1) - np.roll(phi, 1, axis=1)) / (2.0 * self.d_lon * self.cos[:, None])
        return np.ascontiguousarray(east), np.ascontiguousarray(north)

    def max_speed(self, east: NDArray, north: NDArray) -> float:
        """Largest speed on the sphere."""
        return float(max_velocity_magnitude(east, north))

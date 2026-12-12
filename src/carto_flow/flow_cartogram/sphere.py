"""
Flow cartogram on the sphere (``MorphOptions(domain="sphere")``).

The morph runs in the Lambert cylindrical equal-area plane of the authalic sphere: ``x = R * longitude`` and
``y = R * sin(authalic latitude)``, a rectangle of width ``2 pi R`` and height ``2 R`` whose areas are the areas on the
earth. The west and east edges are the same meridian, so the density is rasterized and the velocity interpolated
periodically in x. The velocity is the gradient of the solution of the Poisson equation with the Laplace-Beltrami
operator of the sphere, so no boundary condition is needed at the poles; the pole lines ``y = ±R`` are not crossed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pyproj
import scipy.fft
import shapely
from numba import njit
from numpy.typing import NDArray

from ..geo_utils.sphere import DEFAULT_DENSIFY, _convert, to_lonlat
from .displacement import displace_coords_numba
from .grid import Grid, GridSpec

if TYPE_CHECKING:
    import geopandas as gpd

__all__ = [
    "RADIUS",
    "SphereVelocityComputer",
    "displace_periodic",
    "from_plane",
    "plane_crs",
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
    converted to longitude and latitude first. *option* is how the error messages name the request.
    """
    if gdf.crs is None:
        raise ValueError(f"{option} needs input with a coordinate system")
    lonlat = to_lonlat(gdf) if gdf.crs.is_projected else gdf.to_crs(_WGS84)
    geometries = np.asarray(lonlat.geometry.values, dtype=object)
    _check_rings(geometries, gdf.index, option)

    crs = plane_crs()
    forward = pyproj.Transformer.from_crs(_WGS84, crs, always_xy=True)

    def project(coordinates: NDArray) -> NDArray:
        _, y = forward.transform(np.zeros(len(coordinates)), coordinates[:, 1])
        return np.column_stack([RADIUS * np.radians(coordinates[:, 0]), np.clip(y, -RADIUS, RADIUS)])

    projected = [g if g is None or g.is_empty else shapely.transform(g, project) for g in geometries]
    out = lonlat.copy()
    name = lonlat.geometry.name
    out[name] = type(lonlat.geometry)(projected, index=lonlat.index, crs=lonlat.crs)
    return out.set_crs(crs, allow_override=True)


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
    inverse = pyproj.Transformer.from_crs(plane_crs(), _WGS84, always_xy=True)

    def unproject(coordinates: NDArray) -> NDArray:
        _, lat = inverse.transform(np.zeros(len(coordinates)), np.clip(coordinates[:, 1], -RADIUS, RADIUS))
        return np.column_stack([np.degrees(coordinates[:, 0] / RADIUS), lat])

    out = np.empty(len(geometries), dtype=object)
    for i, geometry in enumerate(geometries):
        if geometry is None or geometry.is_empty:
            out[i] = geometry
            continue
        if geometry.area > 0 or geometry.length > 0:
            geometry = shapely.segmentize(geometry, DEFAULT_DENSIFY)
        out[i] = _convert(geometry, unproject, split=True)
    return out


def sphere_grid(size: int | tuple[int | None, int | None] | GridSpec | None) -> Grid:
    """The grid that covers the plane; *size* is the number of cells around the equator, or ``(nx, ny)``."""
    if isinstance(size, GridSpec):
        size = size.size
    if size is None:
        size = 256
    nx, ny = (size, None) if isinstance(size, int) else size
    if nx is None:
        nx = max(round(ny * np.pi), 4)  # type: ignore[operator]
    if ny is None:
        ny = max(round(nx / np.pi), 4)
    return Grid((-np.pi * RADIUS, -RADIUS, np.pi * RADIUS, RADIUS), (nx, ny))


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
    """Velocity field in the plane from a density on a grid of the sphere.

    Solves ``laplacian(phi) = rho - mean(rho)`` on the sphere by finite volumes in (longitude, sin latitude): a Fourier
    transform in longitude and one tridiagonal system per wavenumber. :meth:`compute` returns the rates of x and y of
    points that move with the surface gradient of phi.
    """

    def __init__(self, grid: Grid, threads: int | None = None) -> None:
        self.threads = threads
        self.nx, self.ny = grid.sx, grid.sy
        self.cos = np.sqrt(1.0 - (grid.y_coords / RADIUS) ** 2)[:, None]
        self.d_lon = grid.dx / RADIUS
        self.d_s = grid.dy / RADIUS
        s_centers = grid.y_coords / RADIUS
        s_faces = np.linspace(-1.0, 1.0, self.ny + 1)
        faces = (1.0 - s_faces**2) / self.d_s**2  # zero at the poles: no flux through them
        self.cos2 = 1.0 - s_centers**2
        self.lower = faces[1:-1]
        self.diagonal = -(faces[1:] + faces[:-1])
        modes = (2.0 - 2.0 * np.cos(np.arange(self.nx // 2 + 1) * self.d_lon)) / self.d_lon**2
        self.shift = modes[None, :] / self.cos2[:, None]
        self.shift[:, 0] = 1e-9  # the constant mode has no unique solution

    def compute(self, rho: NDArray) -> tuple[NDArray, NDArray]:
        spectrum = scipy.fft.rfft(rho - rho.mean(), axis=1, workers=self.threads)
        solution = _solve_modes(self.lower, self.diagonal, self.shift, spectrum)
        phi = scipy.fft.irfft(solution, n=self.nx, axis=1, workers=self.threads)
        phi_lon = (np.roll(phi, -1, axis=1) - np.roll(phi, 1, axis=1)) / (2.0 * self.d_lon)
        padded = np.pad(phi, ((1, 1), (0, 0)), mode="edge")
        phi_s = (padded[2:] - padded[:-2]) / (2.0 * self.d_s)
        vx = np.ascontiguousarray(RADIUS * phi_lon / self.cos2[:, None])
        vy = np.ascontiguousarray(RADIUS * self.cos2[:, None] * phi_s)
        return vx, vy

    def max_speed(self, vx: NDArray, vy: NDArray) -> float:
        """Largest speed on the sphere of a velocity field in the plane.

        The step size follows this speed: a rate of x near a pole is large for a slow motion on the earth.
        """
        return float(np.hypot(vx * self.cos, vy / self.cos).max())


def displace_periodic(coords: NDArray, grid: Grid, vx: NDArray, vy: NDArray, dt: float) -> NDArray:
    """Move points with a velocity field that is periodic in x and has no flow through the pole lines.

    x is not wrapped, so that the vertices of a ring stay close to each other; the field is looked up at the wrapped x.
    """
    # One ghost cell on each side: the other edge of the map in x, and in y the mirror image, with vy = 0 on the line.
    vx_padded = np.pad(np.pad(vx, ((1, 1), (0, 0)), mode="edge"), ((0, 0), (1, 1)), mode="wrap")
    vy_padded = np.pad(vy, ((1, 1), (0, 0)), mode="edge")
    vy_padded[0] *= -1.0
    vy_padded[-1] *= -1.0
    vy_padded = np.pad(vy_padded, ((0, 0), (1, 1)), mode="wrap")
    x = np.concatenate([[grid.x_coords[0] - grid.dx], grid.x_coords, [grid.x_coords[-1] + grid.dx]])
    y = np.concatenate([[grid.y_coords[0] - grid.dy], grid.y_coords, [grid.y_coords[-1] + grid.dy]])

    wrapped = coords.copy()
    wrapped[:, 0] = np.mod(coords[:, 0] + np.pi * RADIUS, 2.0 * np.pi * RADIUS) - np.pi * RADIUS
    moved = displace_coords_numba(wrapped, x, y, vx_padded, vy_padded, dt, grid.dx, grid.dy, use_parallel=False)
    out = coords + (moved - wrapped)
    out[:, 1] = np.clip(out[:, 1], -RADIUS, RADIUS)
    return out

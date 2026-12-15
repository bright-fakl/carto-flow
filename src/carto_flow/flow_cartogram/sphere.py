"""
Flow cartogram on the sphere (``projection="sphere"``).

The regions are held in the cylindrical equal-area plane of the sphere (:mod:`~carto_flow.geo_utils.plane`). The density
is rasterized on a longitude-latitude grid, the velocity is the gradient of the solution of the Poisson equation with the
Laplace-Beltrami operator of the sphere, and the vertices move on the sphere, across the antimeridian and the poles
(:mod:`.sphere_rings`).
"""

from __future__ import annotations

import numpy as np
import scipy.fft
from numba import njit
from numpy.typing import NDArray

from ..geo_utils.plane import RADIUS, from_plane, lonlat_to_plane, plane_crs, plane_to_lonlat, to_plane
from .displacement import max_velocity_magnitude
from .grid import Grid, GridSpec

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
        raise ValueError(f"projection='sphere' needs an even number of grid cells around the equator, got {nx}")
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

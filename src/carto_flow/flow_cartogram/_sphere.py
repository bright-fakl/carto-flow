"""
Flow cartogram on the sphere (``projection="sphere"``).

The regions are points on the sphere and borders between them (:mod:`._regions`), and an edge is the shortest path between
its points. The density is filled into a longitude-latitude grid from the borders, the velocity is the gradient of the
solution of the Poisson equation with the Laplace-Beltrami operator of the sphere, and the points move on the sphere.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import scipy.fft
from numba import njit
from numpy.typing import NDArray

from ..geo_utils.plane import RADIUS
from .displacement import max_velocity_magnitude
from .grid import Grid, GridSpec

__all__ = ["SphereVelocityComputer", "border_fields", "move_points", "sphere_grid", "sphere_trig"]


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


def sphere_trig(grid: Grid) -> NDArray:
    """sin and cos of the longitudes and latitudes of the cell centers, for :func:`move_points`."""
    return _trig(grid.sx, grid.sy)


@lru_cache(maxsize=4)
def _trig(nx: int, ny: int) -> NDArray:
    lon = -np.pi + (np.arange(nx) + 0.5) * 2.0 * np.pi / nx
    lat = -0.5 * np.pi + (np.arange(ny) + 0.5) * np.pi / ny
    trig = np.zeros((4, max(nx, ny)))
    trig[0, :nx], trig[1, :nx] = np.sin(lon), np.cos(lon)
    trig[2, :ny], trig[3, :ny] = np.sin(lat), np.cos(lat)
    return trig


@njit(cache=True, fastmath=True)
def _interpolate(lon: float, lat: float, ve: NDArray, vn: NDArray, trig: NDArray) -> tuple[float, float, float]:
    """Velocity at a point (longitude in [-pi, pi]) as a 3-D vector: bilinear, with the rows across the pole."""
    ny, nx = ve.shape
    u = (lon + np.pi) * nx / (2.0 * np.pi) - 0.5
    v = (lat + 0.5 * np.pi) * ny / np.pi - 0.5
    i0 = int(np.floor(u))
    j0 = int(np.floor(v))
    tu = u - i0
    tv = v - j0
    if i0 < 0:
        i0 += nx
    elif i0 >= nx:
        i0 -= nx
    i1 = i0 + 1 if i0 + 1 < nx else 0
    out0 = out1 = out2 = 0.0
    for dj in range(2):
        wj = tv if dj else 1.0 - tv
        for di in range(2):
            w = wj * (tu if di else 1.0 - tu)
            i = i1 if di else i0
            j = j0 + dj
            if j < 0 or j >= ny:  # the same row on the opposite meridian
                j = 0 if j < 0 else ny - 1
                i = i + nx // 2 if i < nx // 2 else i - nx // 2
            sin_lon, cos_lon, sin_lat, cos_lat = trig[0, i], trig[1, i], trig[2, j], trig[3, j]
            e, n_ = ve[j, i], vn[j, i]
            out0 += w * (-e * sin_lon - n_ * sin_lat * cos_lon)
            out1 += w * (e * cos_lon - n_ * sin_lat * sin_lon)
            out2 += w * n_ * cos_lat
    return out0, out1, out2


@njit(cache=True)
def move_points(points: NDArray, ve: NDArray, vn: NDArray, trig: NDArray, dt: float) -> NDArray:
    """Unit vectors moved on the sphere by ``dt`` times the velocity ``(ve, vn)`` east and north, in meters, at the cell
    centers.
    """
    out = np.empty_like(points)
    for i in range(len(points)):
        x, y, z = points[i, 0], points[i, 1], points[i, 2]
        z = min(max(z, -1.0), 1.0)
        # every point on a pole has the velocity of the pole
        lon = np.arctan2(y, x) if x != 0.0 or y != 0.0 else 0.0
        v0, v1, v2 = _interpolate(lon, np.arcsin(z), ve, vn, trig)
        x += dt * v0 / RADIUS
        y += dt * v1 / RADIUS
        z += dt * v2 / RADIUS
        norm = np.sqrt(x * x + y * y + z * z)
        out[i, 0], out[i, 1], out[i, 2] = x / norm, y / norm, z / norm
    return out


@njit(cache=True)
def _piece(acc: NDArray, col: int, u0: float, v0: float, u1: float, v1: float) -> None:
    """A straight piece of a border within one column: for every cell of the column, the share of it above the piece,
    times the width of the piece in columns.
    """
    ny = acc.shape[0] - 1
    du = u1 - u0
    if du == 0.0:
        return
    lo, hi = (v0, v1) if v0 <= v1 else (v1, v0)
    r = min(int(lo), ny - 1)
    last = min(int(hi), ny - 1)
    if r == last:
        t = 0.5 * (lo + hi) - r
        acc[r, col] += du * (1.0 - t)
        acc[r + 1, col] += du * t
        return
    slope = du / (hi - lo)
    while r <= last:
        a, b = max(lo, float(r)), min(hi, r + 1.0)
        part, t = slope * (b - a), 0.5 * (a + b) - r
        acc[r, col] += part * (1.0 - t)
        acc[r + 1, col] += part * t
        r += 1


@njit(cache=True)
def _latitude_row(lon: float, m0: float, m1: float, m2: float, east: float, d_lat: float) -> float:
    """The row at which the great circle with normal *m* passes the longitude, going east if *east* is positive."""
    return (np.arctan2(-(m0 * np.cos(lon) + m1 * np.sin(lon)) * east, abs(m2)) + 0.5 * np.pi) / d_lat


@njit(cache=True)
def _pieces(points: NDArray, offsets: NDArray, rings: NDArray, nx: int, ny: int, out: NDArray, col: NDArray) -> int:
    """The borders of the rings as straight pieces ``(u0, v0, u1, v1)`` in cell units, each within the column *col*;
    returns their number, or minus the number needed if *out* is too small.
    """
    d_lon, d_lat = 2.0 * np.pi / nx, np.pi / ny
    k = 0
    size = len(col)
    for r in rings:
        for i in range(offsets[r], offsets[r + 1] - 1):
            px, py, pz = points[i, 0], points[i, 1], points[i, 2]
            qx, qy, qz = points[i + 1, 0], points[i + 1, 1], points[i + 1, 2]
            cp, cq = np.hypot(px, py), np.hypot(qx, qy)
            lon0 = np.arctan2(py, px) if cp > 1e-12 else 0.0  # a pole gets longitude 0
            lon1 = np.arctan2(qy, qx) if cq > 1e-12 else 0.0
            v0 = (np.arctan2(pz, cp) + 0.5 * np.pi) / d_lat
            v1 = (np.arctan2(qz, cq) + 0.5 * np.pi) / d_lat
            d = (lon1 - lon0 + np.pi) % (2.0 * np.pi) - np.pi
            u0 = (lon0 + np.pi) / d_lon
            u1 = u0 + d / d_lon
            curved = False
            m0 = m1 = m2 = 0.0
            if cp <= 1e-12 or cq <= 1e-12:  # along the pole to the meridian of the other point
                v0 = v1 = 0.0 if pz + qz < 0.0 else float(ny)
            else:
                sx, sy, sz = qx - px, qy - py, qz - pz
                tx, ty, tz = 0.5 * (px + qx), 0.5 * (py + qy), 0.5 * (pz + qz)
                m0, m1, m2 = ty * sz - tz * sy, tz * sx - tx * sz, tx * sy - ty * sx
                curved = m2 != 0.0
            step = 1 if u1 > u0 else -1
            c = int(np.floor(u0))
            ua, va = u0, v0
            while True:
                end = float(c + 1 if step > 0 else c)
                done = end >= u1 if step > 0 else end <= u1
                ub, vb = u1, v1
                if not done:
                    ub = end
                    if not curved:
                        vb = v0 + (ub - u0) / (u1 - u0) * (v1 - v0)
                    elif abs(ub - u0) < 1e-9:
                        vb = v0
                    else:
                        vb = _latitude_row(ub * d_lon - np.pi, m0, m1, m2, step, d_lat)
                parts = min(int(abs(vb - va)), 64) if curved and abs(ub - ua) > 1e-9 else 0
                ur, vr = ua, va
                for h in range(1, max(parts, 1) + 1):
                    us, vs = ub, vb
                    if h < parts:
                        us = ua + h * (ub - ua) / parts
                        vs = _latitude_row(us * d_lon - np.pi, m0, m1, m2, step, d_lat)
                    if k < size:
                        out[k, 0], out[k, 1], out[k, 2], out[k, 3] = ur, vr, us, vs
                        col[k] = c % nx
                    k += 1
                    ur, vr = us, vs
                if done:
                    break
                ua, va = ub, vb
                c += step
    return k if k <= size else -k


@njit(cache=True)
def border_fields(
    points: NDArray,
    offsets: NDArray,
    unit_offsets: NDArray,
    unit_rings: NDArray,
    areas: NDArray,
    density: NDArray,
    nx: int,
    ny: int,
) -> tuple[NDArray, NDArray, NDArray]:
    """Fill the longitude-latitude grid from the borders of units, such as regions or polygons.

    Unit ``g`` has the rings ``unit_rings[unit_offsets[g]:unit_offsets[g + 1]]``; ring ``r`` runs through the unit
    vectors ``points[offsets[r]:offsets[r + 1]]``, closed, with the unit on its left. *areas* are the areas of the units
    in steradians, which say whether a unit holds the south pole; *density* their densities.

    Returns the sum of density times covered share of every cell, the sum of the covered shares, and the unit that
    covers most of every cell (-1: none).
    """
    rho = np.zeros((ny, nx))
    cover = np.zeros((ny, nx))
    best = np.zeros((ny, nx))
    owner = np.full((ny, nx), -1, dtype=np.int64)
    d_lat = np.pi / ny
    buffer = np.empty((1024, 4))
    column = np.empty(1024, np.int64)
    acc = np.zeros((ny + 1, nx))
    net = np.zeros(nx)
    for g in range(len(unit_offsets) - 1):
        rings = unit_rings[unit_offsets[g] : unit_offsets[g + 1]]
        n = _pieces(points, offsets, rings, nx, ny, buffer, column)
        if n < 0:
            buffer = np.empty((-2 * n, 4))
            column = np.empty(-2 * n, np.int64)
            n = _pieces(points, offsets, rings, nx, ny, buffer, column)
        # the area that the borders enclose if the south pole is outside; whole spheres are left to the known area
        enclosed = 0.0
        low, high = float(ny), 0.0
        first, last = nx, -1
        net[:] = 0.0
        for k in range(n):
            u0, v0, u1, v1 = buffer[k, 0], buffer[k, 1], buffer[k, 2], buffer[k, 3]
            v0 = min(max(v0, 0.0), float(ny))
            v1 = min(max(v1, 0.0), float(ny))
            buffer[k, 1], buffer[k, 3] = v0, v1
            c = column[k]
            enclosed += (u1 - u0) * (1.0 - np.sin(0.5 * (v0 + v1) * d_lat - 0.5 * np.pi))
            net[c] += u1 - u0
            low, high = min(low, v0, v1), max(high, v0, v1)
            first, last = min(first, c), max(last, c)
        enclosed *= 2.0 * np.pi / nx
        base = np.round((areas[g] - enclosed) / (4.0 * np.pi))
        bottom = min(int(low), ny - 1)
        top = min(int(high) + 1, ny)
        if base != 0.0:
            bottom, top, first, last = 0, ny, 0, nx - 1
        else:
            for c in range(first, last + 1):
                if abs(net[c]) > 0.5:  # the unit reaches the north pole
                    top = ny
        if last < first:
            continue
        for k in range(n):
            _piece(acc, column[k], buffer[k, 0], buffer[k, 1], buffer[k, 2], buffer[k, 3])
        for c in range(first, last + 1):
            run = base
            for r in range(bottom, top):
                run += acc[r, c]
                share = 1.0 if run > 1.0 else run
                if share > 1e-12:
                    rho[r, c] += share * density[g]
                    cover[r, c] += share
                    if share > best[r, c]:
                        best[r, c] = share
                        owner[r, c] = g
            for r in range(bottom, min(top + 2, ny + 1)):
                acc[r, c] = 0.0
    return rho, cover, owner

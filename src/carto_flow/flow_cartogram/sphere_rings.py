"""
Rings of the flow cartogram on the sphere (``MorphOptions(domain="sphere")``).

The regions are stored as rings of vertices in the cylindrical equal-area plane of the sphere, ``x = R * longitude`` and
``y = R * sin(authalic latitude)``, without the edges along a pole line or the antimeridian that close a region around
a pole in the plane. ``x`` is continuous along a ring, so a ring that goes around a pole ends one turn of the earth
from where it started. Vertices move on the sphere and may pass a pole.

Every ring has its region on its left. A ring that goes around a pole is closed along that pole whenever a plane
polygon is needed (density, geometries): an exterior along the pole on its left, a hole along the pole on its right.
A ring that has folded over, as a region much smaller than the grid cells can, may carry its fold over a pole and go
around it the wrong way; it is closed along the other pole, which keeps its area close to zero.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import shapely
from numba import njit
from numpy.typing import NDArray

from ..geo_utils.plane import RADIUS
from ..geo_utils.validity import collapsed_indices
from .density import _exact_fields
from .grid import Grid

__all__ = ["SphereRings"]

_TURN = 2.0 * np.pi * RADIUS
_SPHERE = 4.0 * np.pi * RADIUS**2
#: Input vertices closer to a pole than this (in 1 - |sin latitude|) are put on the pole.
_POLE_SNAP = 1e-12
#: Input vertices closer than this on the unit sphere (6 mm on the earth) are the same point.
_SAME_POINT = 1e-9
#: A ring with less area than this (about 500 m2) is below the rounding of the sum over its edges in the plane.
_TINY = 1e-12 * _SPHERE


@njit(cache=True)
def _wrap(angle: float) -> float:
    """The angle in [-pi, pi)."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


@njit(cache=True)
def _distance2(p: NDArray, i: int, j: int) -> float:
    return (p[i, 0] - p[j, 0]) ** 2 + (p[i, 1] - p[j, 1]) ** 2 + (p[i, 2] - p[j, 2]) ** 2


@njit(cache=True)
def _clean_indices(p: NDArray, eps2: float) -> NDArray:
    """Indices of the vertices of a ring (unit vectors, no repeated end) without repeated points and out-and-back runs."""
    n = p.shape[0]
    start = 0
    for i in range(n):  # a vertex far from the poles is not inside a run along the antimeridian
        if abs(p[i, 2]) < abs(p[start, 2]):
            start = i
    stack = np.empty(n, np.int64)
    m = 0
    for t in range(n):
        i = (start + t) % n
        if m >= 1 and _distance2(p, stack[m - 1], i) < eps2:
            continue
        if m >= 2 and _distance2(p, stack[m - 2], i) < eps2:
            m -= 1
            continue
        stack[m] = i
        m += 1
    lo = 0
    changed = True
    while changed and m - lo > 3:
        changed = False
        if _distance2(p, stack[lo], stack[m - 1]) < eps2:
            m -= 1
            changed = True
        elif _distance2(p, stack[lo + 1], stack[m - 1]) < eps2:  # out and back to the first vertex
            lo += 1
            m -= 1
            changed = True
        elif _distance2(p, stack[m - 2], stack[lo]) < eps2:  # out and back to the last vertex
            m -= 2
            changed = True
    return stack[lo:m].copy()


@njit(cache=True)
def _step(lon_in: float, lon_out: float, pole: int) -> float:
    """Change of longitude from one vertex to the next, across a vertex on a pole if *pole* is not 0.

    Without a pole it is the shorter way. Across a pole the region is on the left: the ring runs west along the north
    pole line and east along the south pole line.
    """
    if pole > 0:
        return -((lon_in - lon_out) % (2.0 * np.pi))
    if pole < 0:
        return (lon_out - lon_in) % (2.0 * np.pi)
    return _wrap(lon_out - lon_in)


@njit(cache=True)
def _chain(lon: NDArray, pole: NDArray, x0: float, a: int, b: int, x: NDArray) -> float:
    """Continuous x of the ring ``a:b`` from its first vertex at ``x0``; returns the x at which it closes.

    *pole* is 1 or -1 for a vertex on the north or south pole, else 0. A vertex on a pole has the x of the vertex
    before it.
    """
    x[a] = x0
    xr = x0
    lr = lon[a]
    side = 0
    if pole[a] != 0:  # the longitude that leads to the first vertex
        side = pole[a]
        j = b - 1
        while j > a and pole[j] != 0:
            j -= 1
        lr = lon[j]
    for i in range(a + 1, b):
        if pole[i] != 0:
            side = pole[i]
        else:
            xr += RADIUS * _step(lr, lon[i], side)
            lr = lon[i]
            side = 0
        x[i] = xr
    return xr if pole[a] != 0 else xr + RADIUS * _step(lr, lon[a], side)


@njit(cache=True)
def _turns(x0: float, x_end: float) -> int:
    return int(np.round((x_end - x0) / (2.0 * np.pi * RADIUS)))


@njit(cache=True)
def _closing_x(x: NDArray, y: NDArray, a: int, b: int) -> float:
    """The x at which the stored ring ``a:b`` closes: one edge past its last vertex."""
    last = b - 1
    while last > a and abs(y[last]) >= RADIUS:
        last -= 1
    if abs(y[a]) >= RADIUS:
        return x[last]
    side = 0 if last == b - 1 else int(np.sign(y[b - 1]))
    return x[last] + RADIUS * _step(x[last] / RADIUS, x[a] / RADIUS, side)


@njit(cache=True)
def _small_ring_area(x: NDArray, y: NDArray, a: int, b: int) -> float:
    """Area on the left of the ring ``a:b``, which goes around no pole, about its first vertex.

    The ring is closed exactly where it started, so that the rounding errors scale with the size of the ring and not with
    its distance from the equator.
    """
    s = 0.0
    for i in range(a, b):
        j = i + 1 if i + 1 < b else a
        s -= 0.5 * ((y[i] - y[a]) + (y[j] - y[a])) * (x[j] - x[i])
    return s


@njit(cache=True)
def _ring_areas(x: NDArray, y: NDArray, ring_off: NDArray, exterior: NDArray) -> tuple[NDArray, NDArray]:
    """Area of the region on the left of each ring (holes: minus the area on their right), and its number of turns."""
    nr = len(ring_off) - 1
    area = np.zeros(nr)
    turns = np.zeros(nr, np.int64)
    for r in range(nr):
        a, b = ring_off[r], ring_off[r + 1]
        x_end = _closing_x(x, y, a, b)
        s = 0.0
        for i in range(a, b):
            xa, ya = x[i], y[i]
            if i + 1 < b:
                xb, yb = x[i + 1], y[i + 1]
            else:
                xb, yb = x_end, y[a]
            if abs(ya) >= RADIUS:  # along the pole, then down the meridian
                s -= ya * (xb - xa)
            elif abs(yb) >= RADIUS:  # up the meridian, then along the pole
                s -= yb * (xb - xa)
            else:
                s -= 0.5 * (ya + yb) * (xb - xa)
        k = _turns(x[a], x_end)
        if k != 0:  # closure along the pole: on the left of an exterior, on the right of a hole
            pole_y = RADIUS * np.sign(k) * (1.0 if exterior[r] else -1.0)
            s += 2.0 * np.pi * RADIUS * k * pole_y
        elif abs(s) < _TINY and np.max(np.abs(y[a:b])) < RADIUS:
            s = _small_ring_area(x, y, a, b)
        area[r] = s
        turns[r] = k
    return area, turns


@njit(cache=True)
def _blocked(x: NDArray, y: NDArray, a: int, b: int, x_end: float, pole_y: float) -> bool:
    """Whether the meridian from the first vertex of the ring ``a:b`` to the pole at ``pole_y`` crosses the ring."""
    x0, y0 = x[a], y[a]
    turn = 2.0 * np.pi * RADIUS
    for i in range(a + 1, b - 1):  # the edges at the first vertex meet the meridian only there
        xa, ya, xb, yb = x[i], y[i], x[i + 1], y[i + 1]
        if xa == xb:
            continue
        lo, hi = min(xa, xb), max(xa, xb)
        for m in range(int(np.ceil((lo - x0) / turn)), int(np.floor((hi - x0) / turn)) + 1):
            xc = x0 + m * turn
            if abs(ya) >= RADIUS:
                yc = ya
            elif abs(yb) >= RADIUS:
                yc = yb
            else:
                yc = ya + (xc - xa) / (xb - xa) * (yb - ya)
            if (yc - y0) * pole_y > 0.0:
                return True
    return False


@njit(cache=True)
def _emit(x: NDArray, y: NDArray, ring_off: NDArray, exterior: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    """Closed plane rings: a ring around a pole is closed along it, and a vertex on a pole runs along the pole line.

    The closure starts at the first vertex of the ring if the meridian from there to the pole does not cross the ring,
    else at the vertex nearest to the pole. Returns x, y and the ring offsets of the closed rings.
    """
    nr = len(ring_off) - 1
    turn = 2.0 * np.pi * RADIUS
    x_end = np.empty(nr)
    turns = np.zeros(nr, np.int64)
    insert = np.zeros(nr, np.int64)
    pole_y = np.zeros(nr)
    out_off = np.zeros(nr + 1, np.int64)
    for r in range(nr):
        a, b = ring_off[r], ring_off[r + 1]
        x_end[r] = _closing_x(x, y, a, b)
        k = _turns(x[a], x_end[r])
        turns[r] = k
        count = b - a + 1
        for i in range(a, b):
            if abs(y[i]) >= RADIUS:
                count += 1
        insert[r] = b - a
        if k != 0:
            count += 3
            pole_y[r] = RADIUS * np.sign(k) * (1.0 if exterior[r] else -1.0)
            if _blocked(x, y, a, b, x_end[r], pole_y[r]):
                best = -np.inf
                for i in range(a + 1, b):
                    if abs(y[i]) < RADIUS and y[i] * pole_y[r] > best:
                        best = y[i] * pole_y[r]
                        insert[r] = i - a
        out_off[r + 1] = out_off[r] + count
    ox = np.empty(out_off[-1])
    oy = np.empty(out_off[-1])
    for r in range(nr):
        a, b = ring_off[r], ring_off[r + 1]
        n = b - a
        k = turns[r]
        ins = insert[r]
        shift = turn * k if (k != 0 and ins < n) else 0.0
        o = out_off[r]
        for t in range(n):
            i = a + t
            xi = x[i] - (shift if t > ins else 0.0)
            ox[o] = xi
            oy[o] = y[i]
            o += 1
            if abs(y[i]) >= RADIUS:  # along the pole line to the meridian of the next vertex
                if t + 1 < n:
                    ox[o] = x[i + 1] - (shift if t + 1 > ins else 0.0)
                else:
                    ox[o] = x_end[r] - shift
                oy[o] = y[i]
                o += 1
            if k != 0 and t == ins:
                ox[o], oy[o] = xi, pole_y[r]
                ox[o + 1], oy[o + 1] = xi - turn * k, pole_y[r]
                ox[o + 2], oy[o + 2] = xi - turn * k, y[i]
                o += 3
        if k != 0 and ins == n:
            ox[o], oy[o] = x_end[r], y[a]
            ox[o + 1], oy[o + 1] = x_end[r], pole_y[r]
            ox[o + 2], oy[o + 2] = x[a], pole_y[r]
            o += 3
        ox[o], oy[o] = x[a], y[a]
    return ox, oy, out_off


@njit(cache=True, fastmath=True)
def _interpolate(lon: float, lat: float, ve: NDArray, vn: NDArray, trig: NDArray) -> tuple[float, float, float]:
    """Velocity at a point (longitude in [-pi, pi)) as a 3-D vector: bilinear, with the rows across the pole."""
    ny, nx = ve.shape
    u = (lon + np.pi) * nx / (2.0 * np.pi) - 0.5
    v = (lat + 0.5 * np.pi) * ny / np.pi - 0.5
    i0 = int(np.floor(u))
    j0 = int(np.floor(v))
    tu = u - i0
    tv = v - j0
    if i0 < 0:
        i0 += nx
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
def _move(x: NDArray, y: NDArray, ring_off: NDArray, ve: NDArray, vn: NDArray, trig: NDArray, dt: float) -> NDArray:
    """Move every vertex on the sphere by ``dt`` times the velocity, and recompute the continuous x of each ring."""
    n = len(x)
    lon = np.empty(n)
    pole = np.zeros(n, np.int8)
    new_y = np.empty(n)
    for i in range(n):
        z = min(max(y[i] / RADIUS, -1.0), 1.0)
        c = np.sqrt(max(1.0 - z * z, 0.0))
        lam = _wrap(x[i] / RADIUS) if c > 0.0 else 0.0  # every vertex on a pole has the velocity of the pole
        p0, p1 = c * np.cos(lam), c * np.sin(lam)
        v0, v1, v2 = _interpolate(lam, np.arcsin(z), ve, vn, trig)
        q0, q1, q2 = p0 + dt * v0 / RADIUS, p1 + dt * v1 / RADIUS, z + dt * v2 / RADIUS
        norm = np.sqrt(q0 * q0 + q1 * q1 + q2 * q2)
        q0, q1, q2 = q0 / norm, q1 / norm, q2 / norm
        if (q0 == 0.0 and q1 == 0.0) or abs(q2) >= 1.0:
            pole[i] = 1 if q2 > 0.0 else -1
        lon[i] = np.arctan2(q1, q0)
        new_y[i] = RADIUS * (pole[i] if pole[i] != 0 else q2)
    out = np.empty((n, 2))
    new_x = np.empty(n)
    for r in range(len(ring_off) - 1):
        a, b = ring_off[r], ring_off[r + 1]
        x0 = x[a] if pole[a] != 0 else x[a] + RADIUS * _wrap(lon[a] - x[a] / RADIUS)
        _chain(lon, pole, x0, a, b, new_x)
    # Each vertex moves from its own x, so that vertices at the same place in different rings stay identical; the
    # chain only chooses the turn of the earth.
    for i in range(n):
        if pole[i] == 0 and abs(y[i]) < RADIUS:
            new_x[i] = _same_turn(x[i] + RADIUS * _wrap(lon[i] - x[i] / RADIUS), new_x[i])
    out[:, 0] = new_x
    out[:, 1] = new_y
    return out


@njit(cache=True)
def _same_turn(x: float, reference: float) -> float:
    """x moved by whole turns of the earth to the turn of *reference*."""
    turn = 2.0 * np.pi * RADIUS
    return x + turn * np.round((reference - x) / turn)


def _unit(xy: NDArray) -> NDArray:
    lon = xy[:, 0] / RADIUS
    z = np.clip(xy[:, 1] / RADIUS, -1.0, 1.0)
    c = np.sqrt(1.0 - z**2)
    return np.column_stack([c * np.cos(lon), c * np.sin(lon), z])


def _free_meridian(rings: list[NDArray]) -> float:
    """The x of a meridian that no ring reaches: longitude 180 if possible, else the middle of the widest free range."""
    low = np.array([x.min() for x in rings])
    high = np.array([x.max() for x in rings])
    start = low[0]
    low = start + (low - start) % _TURN  # every ring within one turn from the first
    high = low + np.minimum(high - np.array([x.min() for x in rings]), _TURN)
    order = np.argsort(low)
    reach = np.maximum.accumulate(high[order])
    # gaps after each ring, the last one up to the first ring one turn later
    ends = np.append(low[order][1:], start + _TURN)
    gaps = ends - reach
    # longitude 180 if it is free, so that the conversion to longitude and latitude does not cut the band again
    offset = (np.pi * RADIUS - reach) % _TURN
    free = (gaps > 0) & (offset > 0) & (offset < gaps)
    if free.any():
        return float(reach[np.argmax(free)] + offset[np.argmax(free)])
    best = int(np.argmax(gaps))
    return float(reach[best] + 0.5 * max(gaps[best], 0.0))


def _polygons(geometry: Any) -> list[shapely.Polygon]:
    if isinstance(geometry, shapely.Polygon):
        return [geometry]
    if isinstance(geometry, shapely.MultiPolygon):
        return list(geometry.geoms)
    raise ValueError(f"domain='sphere' needs polygons, got {getattr(geometry, 'geom_type', type(geometry).__name__)}")


class DegradedRingError(ValueError):
    """A ring of a morph has degraded so far that the rings in the plane cannot represent it."""


class SphereRings:
    """The regions of a sphere morph as rings in the plane, with their areas, density and moves on the sphere.

    It takes geometries in the plane (from :func:`~carto_flow.geo_utils.plane.to_plane` or a result) and holds
    their coordinates in ``coords``, which the morph updates.
    """

    def __init__(self, geometries: Any) -> None:
        rings: list[NDArray] = []
        exterior: list[bool] = []
        whole: list[int] = []
        poly_off = [0]
        geom_off = [0]
        self._single = []
        for index, geometry in enumerate(geometries):
            if geometry is None or geometry.is_empty:
                raise ValueError(f"domain='sphere' needs polygons, region {index} is empty")
            polygons = _polygons(shapely.orient_polygons(geometry))
            self._single.append(isinstance(geometry, shapely.Polygon))
            if collapsed_indices([geometry]).size:  # a region collapsed to a point: it keeps its vertices and moves
                for polygon in polygons:
                    xy = shapely.get_coordinates(polygon.exterior)[:-1].copy()
                    snap = np.abs(xy[:, 1]) > RADIUS * (1.0 - _POLE_SNAP)
                    xy[snap, 1] = np.sign(xy[snap, 1]) * RADIUS
                    rings.append(xy)
                    exterior.append(True)
                    whole.append(0)
                    poly_off.append(len(rings))
                geom_off.append(len(poly_off) - 1)
                continue
            for polygon in polygons:
                cleaned = [self._clean(shapely.get_coordinates(ring)[:-1], False) for ring in polygon.interiors]
                holes = [xy for xy in cleaned if xy is not None]
                xy = self._clean(shapely.get_coordinates(polygon.exterior)[:-1], True)
                if xy is None and holes and self._is_band(polygon):  # the whole earth but the holes
                    first = next((h for h, hole in enumerate(holes) if self._turns(hole) == 0), None)
                    if first is None:
                        raise ValueError(f"domain='sphere': region {index} has only holes that go around a pole")
                    xy = holes.pop(first)
                    whole.append(1)
                elif xy is None:
                    raise ValueError(
                        f"domain='sphere': region {index} has a ring without area on the sphere, or one that "
                        "encloses both poles"
                    )
                else:
                    whole.append(0)
                rings += [xy, *holes]
                exterior += [True] + [False] * len(holes)
                whole += [0] * len(holes)
                poly_off.append(len(rings))
            geom_off.append(len(poly_off) - 1)
        lengths = [len(r) for r in rings]
        self.ring_off = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
        self.poly_off = np.asarray(poly_off, np.int64)
        self.geom_off = np.asarray(geom_off, np.int64)
        self.exterior = np.asarray(exterior, np.bool_)
        self.geom_rings = self.poly_off[self.geom_off]
        self.ring_geom = np.repeat(np.arange(len(self.geom_off) - 1), np.diff(self.geom_rings))
        self.metadata = range(len(self._single))
        # Whole spheres to add to the area of each ring. An exterior ring with 1 encloses both poles: the region is the
        # earth outside the ring. The ring alone cannot tell this from a region between the poles, so it is followed
        # through the morph: the area of the ring jumps by a whole sphere when it comes to enclose both poles.
        self._coords = np.vstack(rings) if rings else np.zeros((0, 2))
        self._ring_area, turns = _ring_areas(self._coords[:, 0], self._coords[:, 1], self.ring_off, self.exterior)
        # In the input, an exterior ring with the region on its left and a negative area encloses both poles: the
        # parts of it along the pole lines and longitude 180 were removed.
        # a negative area within rounding is a ring without area, such as a line
        self.whole = np.where(self.exterior & (turns == 0) & (self._ring_area < -_TINY), 1, whole).astype(np.int64)

    @property
    def coords(self) -> NDArray:
        """The vertices of all rings, ``x`` continuous along each ring."""
        return self._coords

    @coords.setter
    def coords(self, value: NDArray) -> None:
        # The area of a region changes between two sets of coordinates of the morph by far less than half the sphere:
        # a larger jump of the area of a ring is a ring that has come to enclose both poles, or no longer encloses them.
        area, turns = _ring_areas(value[:, 0], value[:, 1], self.ring_off, self.exterior)
        whole = self.whole - np.round((area - self._ring_area) / _SPHERE).astype(np.int64)
        bad = (whole != 0) & ~(self.exterior & (whole == 1)) & ~self._closed_other_way(whole, turns)
        if bad.any():
            ring = int(np.argmax(bad))
            raise DegradedRingError(
                f"domain='sphere': {'the outline' if self.exterior[ring] else 'a hole'} of region "
                f"{int(self.ring_geom[ring])} has come to enclose both poles, which is not supported"
            )
        self._coords, self._ring_area, self.whole = value, area, whole

    def state(self) -> tuple[NDArray, NDArray, NDArray]:
        """The coordinates and the areas followed with them, to return to this state with :meth:`restore`."""
        return self._coords.copy(), self._ring_area.copy(), self.whole.copy()

    def restore(self, state: tuple[NDArray, NDArray, NDArray]) -> None:
        """Return to a state of :meth:`state`.

        Setting ``coords`` compares them with the current ones, which may be far from those of the state.
        """
        self._coords, self._ring_area, self.whole = (part.copy() for part in state)

    def _closed_other_way(self, whole: NDArray, turns: NDArray) -> NDArray:
        """Rings around a pole that have to be closed along the other pole than their direction says.

        The two closures differ by a whole sphere. Such a ring has folded over: an exterior with a small negative area,
        or a hole with a small positive one.
        """
        return (turns != 0) & (whole == np.where(self.exterior, -1, 1) * np.abs(turns))

    def _closures(self) -> tuple[NDArray, NDArray]:
        """For every ring, the flag that selects the pole of its closure, as *exterior* of :func:`_emit`, and the whole
        spheres that are left to add to the closed ring.
        """
        _, turns = _ring_areas(self.coords[:, 0], self.coords[:, 1], self.ring_off, self.exterior)
        other = self._closed_other_way(self.whole, turns)
        return self.exterior ^ other, np.where(other, 0, self.whole)

    @staticmethod
    def _is_band(polygon: shapely.Polygon) -> bool:
        """Whether the exterior of a polygon in the plane covers the whole earth."""
        return bool(abs(shapely.Polygon(polygon.exterior).area - _SPHERE) < 1e-6 * RADIUS**2)

    @staticmethod
    def _turns(xy: NDArray) -> int:
        _, turns = _ring_areas(xy[:, 0], xy[:, 1], np.array([0, len(xy)]), np.array([False]))
        return int(turns[0])

    @staticmethod
    def _clean(xy: NDArray, is_exterior: bool) -> NDArray | None:
        """The ring without repeated points and runs along a pole line or the antimeridian, x continuous."""
        xy = xy.copy()
        snap = np.abs(xy[:, 1]) > RADIUS * (1.0 - _POLE_SNAP)
        xy[snap, 1] = np.sign(xy[snap, 1]) * RADIUS
        # an edge from one pole to the other has no meridian of its own: give it a vertex on the equator
        nxt = np.roll(xy, -1, axis=0)
        across = np.flatnonzero(snap & np.roll(snap, -1) & (xy[:, 1] == -nxt[:, 1]))
        if len(across):
            xy = np.insert(
                xy, across + 1, np.column_stack([0.5 * (xy[across, 0] + nxt[across, 0]), 0 * across]), axis=0
            )
        keep = _clean_indices(_unit(xy), _SAME_POINT**2)
        if len(keep) < 3:
            return None
        xy = xy[keep]
        pole = (np.sign(xy[:, 1]) * (np.abs(xy[:, 1]) >= RADIUS)).astype(np.int8)
        if (pole != 0).all():
            return None
        xy = np.roll(xy, -int(np.argmin(pole != 0)), axis=0)  # the first vertex is not on a pole
        pole = (np.sign(xy[:, 1]) * (np.abs(xy[:, 1]) >= RADIUS)).astype(np.int8)
        lon = xy[:, 0] / RADIUS
        x = np.empty(len(xy))
        k = _turns(xy[0, 0], _chain(lon, pole, xy[0, 0], 0, len(xy), x))
        if k != 0:  # start at the vertex nearest to the pole of the closure
            toward = np.sign(k) * (1.0 if is_exterior else -1.0)
            start = int(np.argmax(np.where(pole != 0, -np.inf, xy[:, 1] * toward)))
            xy = np.roll(xy, -start, axis=0)
            pole = np.roll(pole, -start)
            lon = xy[:, 0] / RADIUS
            _chain(lon, pole, xy[0, 0], 0, len(xy), x)
        # keep the given x where it is in the right turn, so that shared borders keep identical coordinates
        turn = 2.0 * np.pi * RADIUS
        xy[:, 0] = np.where(pole != 0, x, xy[:, 0] + turn * np.round((x - xy[:, 0]) / turn))
        return xy

    def invalidate_cache(self) -> None:
        """Areas are not cached; kept for the interface of the morph loop."""

    def compute_areas(self, use_parallel: bool = False, use_cache: bool = True) -> NDArray:
        """Area of every region on the sphere."""
        return self.unit_areas(self.ring_geom, len(self.geom_off) - 1)

    @property
    def ring_polygon(self) -> NDArray:
        """Polygon of every ring, numbered over all regions as by ``shapely.get_parts``."""
        return np.repeat(np.arange(len(self.poly_off) - 1), np.diff(self.poly_off))

    def unit_areas(self, ring_unit: NDArray, n_units: int) -> NDArray:
        """Area on the sphere of every unit, a set of rings such as a region (``ring_geom``) or a polygon."""
        return np.bincount(ring_unit, self._ring_area + self.whole * _SPHERE, minlength=n_units)

    def unit_vectors(self, ring_unit: NDArray, n_units: int) -> NDArray:
        """For every unit, the integral of the unit vector over it (area in steradians times centroid)."""
        p = _unit(self.coords)
        _, turns = _ring_areas(self.coords[:, 0], self.coords[:, 1], self.ring_off, self.exterior)
        total = np.zeros((n_units, 3))
        closure, _ = self._closures()
        for r in range(len(self.ring_off) - 1):
            ring = p[self.ring_off[r] : self.ring_off[r + 1]]
            if turns[r] != 0:  # the ring closes along the pole
                pole = np.sign(turns[r]) * (1.0 if closure[r] else -1.0)
                ring = np.vstack([ring, [0.0, 0.0, pole]])
            a, b = ring, np.roll(ring, -1, axis=0)
            cross = np.cross(a, b)
            norm = np.linalg.norm(cross, axis=1)
            angle = np.arctan2(norm, np.einsum("ij,ij->i", a, b))
            ok = norm > 1e-15
            total[ring_unit[r]] += 0.5 * (angle[ok, None] * cross[ok] / norm[ok, None]).sum(axis=0)
        return total

    def longest_edge(self) -> float:
        """Length of the longest edge on the sphere, along the chord."""
        p = _unit(self.coords)
        nxt = np.arange(1, len(p) + 1)
        nxt[self.ring_off[1:] - 1] = self.ring_off[:-1]
        return float(RADIUS * np.linalg.norm(p[nxt] - p, axis=1).max()) if len(p) else 0.0

    def displace(self, ve: NDArray, vn: NDArray, trig: NDArray, dt: float) -> None:
        """Move the vertices on the sphere with the velocity ``(ve, vn)`` east and north at the cell centers."""
        self.coords = _move(self.coords[:, 0], self.coords[:, 1], self.ring_off, ve, vn, trig, dt)

    def _closed(self) -> tuple[NDArray, NDArray, NDArray, NDArray, NDArray, NDArray, NDArray]:
        """Closed plane rings of all regions: x, y, ring offsets, exterior flags, polygon and geometry offsets of the
        rings, and for every polygon whether it is its exterior minus its holes in every turn (a band, or a hole that
        goes around a pole).

        A region that encloses both poles is the band of the whole earth with its ring as a hole; the band starts on a
        meridian that the ring does not cross.
        """
        closure, whole = self._closures()
        ox, oy, out_off = _emit(self.coords[:, 0], self.coords[:, 1], self.ring_off, closure)
        _, turns = _ring_areas(self.coords[:, 0], self.coords[:, 1], self.ring_off, self.exterior)
        hole_turns = np.where(self.exterior, 0, turns) != 0
        split = np.add.reduceat(hole_turns | (whole != 0), self.poly_off[:-1]) > 0 if len(turns) else hole_turns
        if not whole.any():
            return ox, oy, out_off, self.exterior, self.poly_off, self.geom_off, split
        xs, ys, exterior, poly_off = [], [], [], [0]
        for p in range(len(self.poly_off) - 1):
            x0 = None
            for r in range(self.poly_off[p], self.poly_off[p + 1]):
                x, y = ox[out_off[r] : out_off[r + 1]], oy[out_off[r] : out_off[r + 1]]
                if whole[r]:
                    x0 = _free_meridian([ox[out_off[q] : out_off[q + 1]] for q in range(r, self.poly_off[p + 1])])
                    xs.append(np.array([x0, x0 + _TURN, x0 + _TURN, x0, x0]))
                    ys.append(np.array([-RADIUS, -RADIUS, RADIUS, RADIUS, -RADIUS]))
                    exterior.append(True)
                if x0 is not None:  # every ring of the polygon in the turn of the band, so that it covers them
                    x = x - _TURN * np.floor((x.min() - x0) / _TURN)
                xs.append(x)
                ys.append(y)
                exterior.append(bool(self.exterior[r]) and not whole[r])
            poly_off.append(len(xs))
        poly = np.asarray(poly_off, np.int64)
        return (
            np.concatenate(xs),
            np.concatenate(ys),
            np.concatenate([[0], np.cumsum([len(x) for x in xs])]).astype(np.int64),
            np.asarray(exterior, np.bool_),
            poly,
            self.geom_off,
            split,
        )

    def density(self, values: NDArray, mean_density: float, grid: Grid) -> tuple[NDArray, NDArray]:
        """Density of every grid cell (longitude and latitude), and the index of the region that covers most of it."""
        areas = self.compute_areas()
        ok = areas > 0
        density = np.where(ok, np.asarray(values, dtype=float) / np.where(ok, areas, 1.0), 0.0)
        ox, oy, out_off, exterior, poly_off, geom_off, _ = self._closed()
        u = (ox / RADIUS + np.pi) * grid.sx / (2.0 * np.pi)
        v = (np.arcsin(np.clip(oy / RADIUS, -1.0, 1.0)) + 0.5 * np.pi) * grid.sy / np.pi
        rho = np.zeros((grid.sy, grid.sx))
        cover = np.zeros_like(rho)
        best = np.zeros_like(rho)
        mask = np.full(rho.shape, -1, dtype=np.int64)
        _exact_fields(
            u, v, out_off, exterior, poly_off[geom_off], density, grid.sx, grid.sy, rho, cover, best, mask, True
        )
        rho += np.clip(1.0 - cover, 0.0, 1.0) * mean_density
        mask[best < 0.5] = -1
        return rho, mask

    def polygon_cells(self, grid: Grid) -> NDArray:
        """For every grid cell that polygons cover by half or more, the one that covers most of it, numbered as by
        :attr:`ring_polygon`; -1 elsewhere.
        """
        ox, oy, out_off, exterior, poly_off, _, _ = self._closed()
        u = (ox / RADIUS + np.pi) * grid.sx / (2.0 * np.pi)
        v = (np.arcsin(np.clip(oy / RADIUS, -1.0, 1.0)) + 0.5 * np.pi) * grid.sy / np.pi
        rho = np.zeros((grid.sy, grid.sx))
        cover, best = np.zeros_like(rho), np.zeros_like(rho)
        mask = np.full(rho.shape, -1, dtype=np.int64)
        density = np.ones(len(poly_off) - 1)
        _exact_fields(u, v, out_off, exterior, poly_off, density, grid.sx, grid.sy, rho, cover, best, mask, True)
        mask[cover < 0.5] = -1  # several polygons can share a cell, none of them with half of it
        return mask

    def geometries(self) -> list[Any]:
        """The regions as polygons in the plane, rings around a pole closed along it."""
        ox, oy, out_off, _, poly_off, geom_off, split = self._closed()
        multi = shapely.from_ragged_array(
            shapely.GeometryType.MULTIPOLYGON, np.column_stack([ox, oy]), (out_off, poly_off, geom_off)
        )
        out: list[Any] = []
        for g, geometry in enumerate(multi):
            polygons = list(geometry.geoms)
            for p in range(geom_off[g], geom_off[g + 1]):
                if split[p]:
                    polygons[p - geom_off[g]] = self._with_holes_around_pole(geometry.geoms[p - geom_off[g]])
            parts = [q for polygon in polygons for q in _polygons(polygon) if not q.is_empty]
            out.append(parts[0] if self._single[g] and len(parts) == 1 else shapely.MultiPolygon(parts))
        return out

    def polygons(self) -> list[Any]:
        """Every polygon of every region as a geometry in the plane, in the order of the input polygons."""
        ox, oy, out_off, _, poly_off, _, split = self._closed()
        polygons = shapely.from_ragged_array(
            shapely.GeometryType.POLYGON, np.column_stack([ox, oy]), (out_off, poly_off)
        )
        return [self._with_holes_around_pole(q) if s else q for q, s in zip(polygons, split, strict=True)]

    @staticmethod
    def _with_holes_around_pole(polygon: shapely.Polygon) -> Any:
        """A polygon whose holes include one closed along a pole: the exterior minus the holes, in every turn."""
        exterior = shapely.Polygon(polygon.exterior)
        low, high = exterior.bounds[0], exterior.bounds[2]
        cut = []
        for hole in polygon.interiors:
            area = shapely.make_valid(shapely.Polygon(hole))
            first = int(np.floor((low - area.bounds[2]) / _TURN))
            last = int(np.ceil((high - area.bounds[0]) / _TURN))
            cut += [
                shapely.transform(area, lambda c, m=m: c + np.array([m * _TURN, 0.0])) for m in range(first, last + 1)
            ]
        parts = shapely.get_parts(shapely.difference(exterior, shapely.union_all(cut)))
        return shapely.MultiPolygon([q for q in parts if isinstance(q, shapely.Polygon) and q.area > 0])

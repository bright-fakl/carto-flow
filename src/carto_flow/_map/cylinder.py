"""Polygons in the cylindrical equal-area plane of the sphere: the computed coordinates of the sphere method.

``x = R * longitude`` and ``y = R * sin(authalic latitude)``. A ring keeps a continuous ``x``, so a ring that goes around
a pole ends one turn of the earth from where it started and is closed along that pole in a polygon. A region around both
poles is the band of the whole earth with the rest as holes.

:func:`read_plane` turns such polygons into shared points and rings, :func:`from_map` does the same for a map of the
sphere, and :func:`polygons` makes the polygons of a state.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np
import shapely
from numba import njit
from numpy.typing import NDArray

from ..geo_utils.plane import RADIUS
from ..geo_utils.validity import collapsed_indices
from .layout import Layout
from .map import Map
from .read import _identical, _join_cuts, _split_antipodal

__all__ = ["TURN", "Rings", "from_map", "from_unit", "polygons", "read_plane", "ring_areas", "to_unit", "unroll"]

#: Width of the plane: one turn of the earth.
TURN = 2.0 * np.pi * RADIUS
_SPHERE = 4.0 * np.pi
# A vertex closer to a pole than this (in 1 - |sin latitude|) is on the pole.
_POLE_SNAP = 1e-12
# A ring with less area than this share of the plane is below the rounding of the sum over its edges.
_TINY = 1e-12


@dataclass(frozen=True, eq=False)
class Rings:
    """Regions of the sphere as shared points and closed rings, each with its region on its left.

    Attributes
    ----------
    points : numpy.ndarray
        Unit vectors ``(n, 3)``.
    layout : Layout
        The closed rings and their polygons and regions. The first ring of a polygon is its outline.
    outline : numpy.ndarray
        Which rings are outlines.
    areas : numpy.ndarray
        Area on the left of every ring in steradians, which fixes the whole spheres that the points leave open. A hole has
        a negative area; the outline of a region around both poles is a hole with a sphere added.
    """

    points: NDArray[np.float64]
    layout: Layout
    outline: NDArray[np.bool_]
    areas: NDArray[np.float64]


def to_unit(xy: NDArray) -> NDArray[np.float64]:
    """Unit vectors of plane coordinates."""
    lon = xy[:, 0] / RADIUS
    z = np.clip(xy[:, 1] / RADIUS, -1.0, 1.0)
    pole = np.abs(z) > 1.0 - _POLE_SNAP
    z = np.where(pole, np.sign(z), z)
    c = np.sqrt((1.0 - z) * (1.0 + z))
    return np.column_stack([c * np.cos(lon), c * np.sin(lon), z])


def from_unit(points: NDArray) -> NDArray[np.float64]:
    """Plane coordinates of unit vectors, ``x`` in ``[-pi R, pi R]``; on a pole it is 0."""
    out = np.empty((len(points), 2))
    out[:, 0] = RADIUS * np.arctan2(points[:, 1], points[:, 0])
    z = points[:, 2]
    pole = np.abs(z) > 1.0 - _POLE_SNAP
    out[:, 0][pole] = 0.0
    out[:, 1] = RADIUS * np.where(pole, np.sign(z), z)
    return out


@njit(cache=True)
def ring_areas(points: NDArray, vertex: NDArray, offsets: NDArray) -> NDArray:
    """:func:`carto_flow._map.sphere.ring_areas` of closed rings, compiled: area in steradians on the left of every
    ring ``points[vertex[offsets[r]:offsets[r + 1]]]``, up to whole spheres.
    """
    out = np.zeros(len(offsets) - 1)
    for r in range(len(out)):
        a, b = offsets[r], offsets[r + 1] - 1  # the closing vertex repeats the first
        n = b - a
        if n < 3:
            continue
        r0 = r1 = r2 = 0.0
        for i in range(a, b):
            p = vertex[i]
            r0 += points[p, 0]
            r1 += points[p, 1]
            r2 += points[p, 2]
        norm = np.sqrt(r0 * r0 + r1 * r1 + r2 * r2)
        if norm < 1e-3 * n:  # vertices spread around the sphere: the fan is about the side that the ring turns to
            r0 = r1 = r2 = 0.0
            for i in range(a, b):
                p, q = vertex[i], vertex[i + 1]
                r0 += points[p, 1] * points[q, 2] - points[p, 2] * points[q, 1]
                r1 += points[p, 2] * points[q, 0] - points[p, 0] * points[q, 2]
                r2 += points[p, 0] * points[q, 1] - points[p, 1] * points[q, 0]
            norm = np.sqrt(r0 * r0 + r1 * r1 + r2 * r2)
            if norm <= 1e-6:
                p = vertex[a]
                r0, r1, r2, norm = points[p, 0], points[p, 1], points[p, 2], 1.0
        r0, r1, r2 = r0 / norm, r1 / norm, r2 / norm
        total = 0.0
        for i in range(a, b):
            p, q = vertex[i], vertex[i + 1]
            a0, a1, a2 = points[p, 0], points[p, 1], points[p, 2]
            b0, b1, b2 = points[q, 0], points[q, 1], points[q, 2]
            u0, u1, u2 = a0 - r0, a1 - r1, a2 - r2
            v0, v1, v2 = b0 - r0, b1 - r1, b2 - r2
            triple = r0 * (u1 * v2 - u2 * v1) + r1 * (u2 * v0 - u0 * v2) + r2 * (u0 * v1 - u1 * v0)
            dots = 1.0 + r0 * a0 + r1 * a1 + r2 * a2 + a0 * b0 + a1 * b1 + a2 * b2 + b0 * r0 + b1 * r1 + b2 * r2
            total += 2.0 * np.arctan2(triple, dots)
        out[r] = total
    return out


# ----------------------------------------------------------------------------
# Continuous rings in the plane, and their closure along the poles
# ----------------------------------------------------------------------------


@njit(cache=True)
def _wrap(angle: float) -> float:
    """The angle in [-pi, pi)."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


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
def unroll(xy: NDArray, offsets: NDArray, x0: NDArray) -> NDArray:
    """The vertices of closed rings with a continuous ``x`` along every ring.

    *xy* holds the plane coordinates of the points of the vertices (any turn of the earth). Ring ``r`` starts at the turn
    nearest to ``x0[r]``, and every vertex keeps its own ``x`` up to whole turns, so that vertices at the same place in
    different rings stay identical. A vertex on a pole has the ``x`` of the vertex before it, and the closing vertex the
    ``x`` of the first.
    """
    out = xy.copy()
    n = len(xy)
    pole = np.zeros(n, np.int8)
    for i in range(n):
        if abs(xy[i, 1]) >= RADIUS:
            pole[i] = 1 if xy[i, 1] > 0 else -1
    for r in range(len(offsets) - 1):
        a, b = offsets[r], offsets[r + 1] - 1
        if b <= a:
            continue
        s = a  # the ring is followed from its first vertex that is not on a pole
        while s < b - 1 and pole[s] != 0:
            s += 1
        start = xy[s, 0] + TURN * np.round((x0[r] - xy[s, 0]) / TURN)
        out[s, 0] = start
        x = start
        last = xy[s, 0] / RADIUS
        side = 0
        n = b - a
        for k in range(1, n + 1):
            i = a + (s - a + k) % n
            if pole[i] != 0:
                side = pole[i]
            else:
                lon = xy[i, 0] / RADIUS
                x += RADIUS * _step(last, lon, side)
                x = xy[i, 0] + TURN * np.round((x - xy[i, 0]) / TURN)
                last = lon
                side = 0
            if k < n:
                out[i, 0] = x
        turned = TURN * np.round((x - start) / TURN)
        for i in range(a, s):  # these follow the last vertex, a ring back from the first
            out[i, 0] -= turned
        out[b, 0] = out[a, 0]
    return out


@njit(cache=True)
def _closing_x(x: NDArray, y: NDArray, a: int, b: int) -> float:
    """The x at which the open ring ``a:b`` closes: one edge past its last vertex."""
    last = b - 1
    while last > a and abs(y[last]) >= RADIUS:
        last -= 1
    if abs(y[a]) >= RADIUS:
        return x[last]
    side = 0 if last == b - 1 else int(np.sign(y[b - 1]))
    return x[last] + RADIUS * _step(x[last] / RADIUS, x[a] / RADIUS, side)


@njit(cache=True)
def _plane_areas(x: NDArray, y: NDArray, ring_off: NDArray, exterior: NDArray) -> tuple[NDArray, NDArray]:
    """Area in the plane on the left of each open ring, closed along the pole on its left (*exterior*) or right, and its
    number of turns.
    """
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
        k = int(np.round((x_end - x[a]) / TURN))
        if k != 0:
            pole_y = RADIUS * np.sign(k) * (1.0 if exterior[r] else -1.0)
            s += TURN * k * pole_y
        elif abs(s) < _TINY * 2.0 * TURN * RADIUS and np.max(np.abs(y[a:b])) < RADIUS:
            # about the first vertex, so that the rounding scales with the size of the ring
            s = 0.0
            for i in range(a, b):
                j = i + 1 if i + 1 < b else a
                s -= 0.5 * ((y[i] - y[a]) + (y[j] - y[a])) * (x[j] - x[i])
        area[r] = s
        turns[r] = k
    return area, turns


@njit(cache=True)
def _free(x: NDArray, y: NDArray, ring_off: NDArray, first: int, last: int, r: int, i: int, pole_y: float) -> bool:
    """Whether the meridian from vertex *i* of ring *r* to the pole crosses no ring of its polygon ``first:last``."""
    for q in range(first, last):
        a, b = ring_off[q], ring_off[q + 1]
        x_end = _closing_x(x, y, a, b)
        for j in range(a, b):
            if q == r and (j == i or (j + 1 if j + 1 < b else a) == i):
                continue
            xa, ya = x[j], y[j]
            xb, yb = (x[j + 1], y[j + 1]) if j + 1 < b else (x_end, y[a])
            if xa == xb:
                continue
            lo, hi = min(xa, xb), max(xa, xb)
            for m in range(int(np.ceil((lo - x[i]) / TURN)), int(np.floor((hi - x[i]) / TURN)) + 1):
                xc = x[i] + m * TURN
                if abs(ya) >= RADIUS:
                    yc = ya
                elif abs(yb) >= RADIUS:
                    yc = yb
                else:
                    yc = ya + (xc - xa) / (xb - xa) * (yb - ya)
                if (yc - y[i]) * pole_y > 0.0:
                    return False
    return True


@njit(cache=True)
def _emit(
    x: NDArray, y: NDArray, ring_off: NDArray, exterior: NDArray, poly_off: NDArray
) -> tuple[NDArray, NDArray, NDArray]:
    """Closed plane rings from open ones: a ring around a pole is closed along it, and a vertex on a pole runs along the
    pole line.

    The closure starts at the first vertex of the ring if the meridian from there to the pole crosses no ring of its
    polygon, else at the vertex nearest to the pole from which it does not, else at the vertex nearest to the pole. Returns x, y and the ring offsets of the closed rings.
    """
    nr = len(ring_off) - 1
    x_end = np.empty(nr)
    turns = np.zeros(nr, np.int64)
    insert = np.zeros(nr, np.int64)
    pole_y = np.zeros(nr)
    out_off = np.zeros(nr + 1, np.int64)
    for r in range(nr):
        a, b = ring_off[r], ring_off[r + 1]
        x_end[r] = _closing_x(x, y, a, b)
        k = int(np.round((x_end[r] - x[a]) / TURN))
        turns[r] = k
        count = b - a + 1
        for i in range(a, b):
            if abs(y[i]) >= RADIUS:
                count += 1
        insert[r] = b - a
        if k != 0:
            count += 3
            pole_y[r] = RADIUS * np.sign(k) * (1.0 if exterior[r] else -1.0)
            p = np.searchsorted(poly_off, r, side="right") - 1
            first, last = poly_off[p], poly_off[p + 1]
            if not _free(x, y, ring_off, first, last, r, a, pole_y[r]):
                order = np.argsort(-y[a:b] * np.sign(pole_y[r]))
                chosen = -1
                for k_ in order:
                    i = a + k_
                    if abs(y[i]) < RADIUS and _free(x, y, ring_off, first, last, r, i, pole_y[r]):
                        chosen = k_
                        break
                if chosen < 0:
                    for k_ in order:
                        if abs(y[a + k_]) < RADIUS and k_ > 0:
                            chosen = k_
                            break
                insert[r] = chosen if chosen > 0 else (b - a if chosen == 0 else insert[r])
        out_off[r + 1] = out_off[r] + count
    ox = np.empty(out_off[-1])
    oy = np.empty(out_off[-1])
    for r in range(nr):
        a, b = ring_off[r], ring_off[r + 1]
        n = b - a
        k = turns[r]
        ins = insert[r]
        shift = TURN * k if (k != 0 and ins < n) else 0.0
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
                ox[o + 1], oy[o + 1] = xi - TURN * k, pole_y[r]
                ox[o + 2], oy[o + 2] = xi - TURN * k, y[i]
                o += 3
        if k != 0 and ins == n:
            ox[o], oy[o] = x_end[r], y[a]
            ox[o + 1], oy[o + 1] = x_end[r], pole_y[r]
            ox[o + 2], oy[o + 2] = x[a], pole_y[r]
            o += 3
        ox[o], oy[o] = x[a], y[a]
    return ox, oy, out_off


@njit(cache=True)
def _free_meridian(x: NDArray, off: NDArray, first: int, last: int) -> float:
    """The x of a meridian that none of the rings ``first:last`` reaches: longitude 180 if possible, else the middle of
    the widest free range.
    """
    n = last - first
    low = np.empty(n)
    high = np.empty(n)
    for i in range(n):
        ring = x[off[first + i] : off[first + i + 1]]
        low[i], high[i] = ring.min(), ring.max()
    start = low[0]
    width = np.minimum(high - low, TURN)
    low = start + (low - start) % TURN  # every ring within one turn from the first
    high = low + width
    order = np.argsort(low)
    reach = high[order]
    for i in range(1, n):
        reach[i] = max(reach[i], reach[i - 1])
    # gaps after each ring, the last one up to the first ring one turn later
    best, widest = 0, -np.inf
    for i in range(n):
        gap = (low[order[i + 1]] if i + 1 < n else start + TURN) - reach[i]
        # longitude 180 if it is free, so that the conversion to longitude and latitude does not cut the band again
        offset = (np.pi * RADIUS - reach[i]) % TURN
        if gap > 0 and 0 < offset < gap:
            return reach[i] + offset
        if gap > widest:
            best, widest = i, gap
    return reach[best] + 0.5 * max(widest, 0.0)


def _open(xy: NDArray, offsets: NDArray) -> tuple[NDArray, NDArray]:
    """Closed rings without their closing vertex."""
    keep = np.ones(len(xy), dtype=bool)
    keep[offsets[1:] - 1] = False
    return xy[keep], offsets - np.arange(len(offsets))


def polygons(rings: Rings, xy: NDArray, x0: NDArray, split_parts: bool = False) -> list[Any]:
    """The polygons in the plane of a state.

    Parameters
    ----------
    rings : Rings
        The rings; *rings.areas* must be those of the state, which choose the pole that closes a ring.
    xy : numpy.ndarray
        Plane coordinates of the vertices of the layout, unrolled from *x0* by :func:`unroll`.
    split_parts : bool
        Return every polygon of the layout as a geometry of its own instead of every region.

    Returns
    -------
    list
        One geometry per region (or per polygon of the layout).
    """
    layout = rings.layout
    offsets, poly_off, geom_off = layout.ring_offsets, layout.polygon_offsets, layout.region_offsets
    open_xy, open_off = _open(xy, offsets)
    x, y = np.ascontiguousarray(open_xy[:, 0]), np.ascontiguousarray(open_xy[:, 1])
    plane_area, turns = _plane_areas(x, y, open_off, rings.outline)
    whole = np.round((rings.areas - plane_area / RADIUS**2) / _SPHERE).astype(np.int64)
    # A ring around a pole that has folded over is closed along the other pole, which its area says. A ring so degraded
    # that the plane cannot hold its area is closed as it runs.
    other = (turns != 0) & (whole == np.where(rings.outline, -1, 1) * np.abs(turns))
    closure = rings.outline ^ other
    whole = np.where(other | ~(rings.outline & (whole == 1)), 0, whole)
    ox, oy, out_off = _emit(x, y, open_off, closure, poly_off)

    hole_turns = ~rings.outline & (turns != 0)
    split = np.zeros(len(poly_off) - 1, dtype=bool)
    for p in range(len(split)):
        split[p] = hole_turns[poly_off[p] : poly_off[p + 1]].any() or whole[poly_off[p] : poly_off[p + 1]].any()

    shift, band_at, band_start = _shifts(ox, out_off, poly_off, whole)
    ox = ox - np.repeat(shift, np.diff(out_off))
    # longitude 180 is one value, so that rounding does not cut off slivers there
    half = np.round(ox / (np.pi * RADIUS))
    ox = np.where((half % 2 != 0) & (np.abs(ox - half * np.pi * RADIUS) < 1e-5), half * np.pi * RADIUS, ox)
    split |= _reaching_out(ox, out_off, poly_off, turns, whole)
    sizes = np.diff(out_off)
    ragged = np.column_stack([ox, oy])
    # the usual case in one call: no band of the whole earth, and no ring with too few vertices
    if not split.any() and not (len(sizes) and sizes.min() < 4) and len(poly_off) > 1:
        if split_parts:
            return list(shapely.from_ragged_array(shapely.GeometryType.POLYGON, ragged, (out_off, poly_off)))
        if np.diff(geom_off).all():
            multi = shapely.from_ragged_array(shapely.GeometryType.MULTIPOLYGON, ragged, (out_off, poly_off, geom_off))
            return [m.geoms[0] if layout.single[g] and len(m.geoms) == 1 else m for g, m in enumerate(multi)]

    geometries = []
    for p in range(len(poly_off) - 1):
        coords = [ragged[out_off[r] : out_off[r + 1]] for r in range(poly_off[p], poly_off[p + 1])]
        if band_at[p] >= 0:  # the earth around a region that holds both poles
            coords.insert(int(band_at[p] - poly_off[p]), np.column_stack(_band(band_start[p])))
        coords = [c if len(c) >= 4 else np.vstack([c, np.tile(c[-1], (4 - len(c), 1))]) for c in coords]
        polygon = shapely.Polygon(coords[0], coords[1:])
        geometries.append(_with_holes_around_pole(polygon) if split[p] else polygon)
    if split_parts:
        return geometries

    result: list[Any] = []
    for g in range(len(geom_off) - 1):
        own_polygons = range(geom_off[g], geom_off[g + 1])
        if not len(own_polygons):  # no border at all: the whole earth
            result.append(shapely.Polygon(np.column_stack(_band(-np.pi * RADIUS))))
            continue
        parts = [
            q
            for p in own_polygons
            for q in shapely.get_parts(geometries[p])
            if isinstance(q, shapely.Polygon) and not q.is_empty
        ]
        result.append(parts[0] if layout.single[g] and len(parts) == 1 else shapely.MultiPolygon(parts))
    return result


@njit(cache=True)
def _reaching_out(ox: NDArray, off: NDArray, poly_off: NDArray, turns: NDArray, whole: NDArray) -> NDArray:
    """The polygons closed along a pole with a hole that reaches beyond the ends of the outline."""
    out = np.zeros(len(poly_off) - 1, np.bool_)
    for p in range(len(poly_off) - 1):
        first = poly_off[p]
        if turns[first] == 0 or whole[first] != 0:
            continue
        low, high = ox[off[first] : off[first + 1]].min(), ox[off[first] : off[first + 1]].max()
        for r in range(first + 1, poly_off[p + 1]):
            if ox[off[r] : off[r + 1]].min() < low - 1e-5 or ox[off[r] : off[r + 1]].max() > high + 1e-5:
                out[p] = True
    return out


@njit(cache=True)
def _shifts(ox: NDArray, off: NDArray, poly_off: NDArray, whole: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    """Whole turns to take from the x of every closed ring, and for every polygon the ring that holds the band of the
    whole earth (-1: none) with the x at which the band starts.

    A hole goes to the turn of its outline; the rings of a polygon with a band to the turn of the band, so that it
    covers them.
    """
    shift = np.zeros(len(off) - 1)
    band_at = np.full(len(poly_off) - 1, -1)
    band_start = np.zeros(len(poly_off) - 1)
    for p in range(len(poly_off) - 1):
        first, last = poly_off[p], poly_off[p + 1]
        band = 0.0
        middle = 0.0
        for r in range(first, last):
            ring = ox[off[r] : off[r + 1]]
            low, high = ring.min(), ring.max()
            if whole[r] != 0 and band_at[p] < 0:
                band_at[p] = r
                band = _free_meridian(ox, off, r, last)
                band_start[p] = band
            if band_at[p] >= 0:
                shift[r] = TURN * np.floor((low - band) / TURN)
            elif r > first:
                shift[r] = TURN * np.round((0.5 * (low + high) - middle) / TURN)
            else:
                middle = 0.5 * (low + high)
    return shift, band_at, band_start


def _band(x0: float) -> tuple[NDArray, NDArray]:
    """The rectangle of the whole earth that starts at *x0*."""
    return (
        np.array([x0, x0 + TURN, x0 + TURN, x0, x0]),
        np.array([-RADIUS, -RADIUS, RADIUS, RADIUS, -RADIUS]),
    )


def _with_holes_around_pole(polygon: shapely.Polygon) -> Any:
    """A polygon whose holes include one closed along a pole: the outline minus the holes, in every turn."""
    exterior = shapely.make_valid(shapely.Polygon(polygon.exterior))
    low, high = exterior.bounds[0], exterior.bounds[2]
    cut = []
    for hole in polygon.interiors:
        area = shapely.make_valid(shapely.Polygon(hole))
        first = int(np.floor((low - area.bounds[2]) / TURN))
        last = int(np.ceil((high - area.bounds[0]) / TURN))
        cut += [shapely.transform(area, lambda c, m=m: c + np.array([m * TURN, 0.0])) for m in range(first, last + 1)]
    parts = shapely.get_parts(shapely.difference(exterior, shapely.union_all(cut)))
    return shapely.MultiPolygon([q for q in parts if isinstance(q, shapely.Polygon) and q.area > 0])


# ----------------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------------


def _polygons_of(geometry: Any, index: int) -> list[shapely.Polygon]:
    if isinstance(geometry, shapely.Polygon) and not geometry.is_empty:
        return [geometry]
    if isinstance(geometry, shapely.MultiPolygon) and not geometry.is_empty:
        return list(geometry.geoms)
    if geometry is None or geometry.is_empty:
        raise ValueError(f"domain='sphere' needs polygons, region {index} is empty")
    raise ValueError(f"domain='sphere' needs polygons, got {geometry.geom_type}")


def read_plane(geometries: Sequence[Any]) -> Rings:
    """Shared points and rings of polygons in the plane of the sphere, one region per geometry.

    Points at the same place on the sphere are one point, and none are added. Edges that a region walks in both
    directions to close a ring along a pole, or across a whole turn of the earth, are removed.
    """
    vertices: list[NDArray] = []
    lengths: list[int] = []
    ring_polygon: list[int] = []
    exterior: list[bool] = []
    polygon_region: list[int] = []
    single = np.zeros(len(geometries), dtype=bool)
    collapsed = np.zeros(len(geometries), dtype=bool)
    collapsed[collapsed_indices(np.asarray(geometries, dtype=object))] = True
    for g, geometry in enumerate(geometries):
        own = _polygons_of(geometry, g)
        single[g] = isinstance(geometry, shapely.Polygon)
        if not collapsed[g]:
            own = _polygons_of(shapely.orient_polygons(geometry), g)
        for polygon in own:
            rings = [polygon.exterior] if collapsed[g] else [polygon.exterior, *polygon.interiors]
            for k, ring in enumerate(rings):
                xy = shapely.get_coordinates(ring)[:-1]
                vertices.append(xy)
                lengths.append(len(xy))
                ring_polygon.append(len(polygon_region))
                exterior.append(k == 0)
            polygon_region.append(g)

    xy = np.vstack(vertices) if vertices else np.zeros((0, 2))
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    snap = np.abs(xy[:, 1]) > RADIUS * (1.0 - _POLE_SNAP)
    xy = np.column_stack([xy[:, 0], np.where(snap, np.sign(xy[:, 1]) * RADIUS, xy[:, 1])])
    # an edge between opposite points of the sphere gets the point in its middle, which the plane says
    lonlat = np.column_stack([np.degrees(xy[:, 0] / RADIUS), np.degrees(np.arcsin(xy[:, 1] / RADIUS))])
    split_lonlat, offsets, halves = _split_antipodal(lonlat, offsets)
    if len(halves):
        given = np.ones(len(split_lonlat), dtype=bool)
        given[halves] = False
        split = np.empty_like(split_lonlat)
        split[given] = xy
        split[halves] = np.column_stack([
            np.radians(split_lonlat[halves, 0]) * RADIUS,
            np.sin(np.radians(split_lonlat[halves, 1])) * RADIUS,
        ])
        xy = split
    unit = to_unit(xy)
    vertex, first = _identical(unit)
    points = unit[first]

    # repeated points are one, except in a region collapsed to a point, which keeps its vertices
    flat = collapsed[np.asarray(polygon_region, dtype=np.int64)[np.asarray(ring_polygon, dtype=np.int64)]]
    ring_of = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    keep = (vertex[_following(offsets)] != vertex) | flat[ring_of]
    emptied = np.bincount(ring_of[keep], minlength=len(offsets) - 1) == 0
    keep[offsets[:-1][emptied]] = True
    x_of_vertex = xy[keep, 0]
    vertex = vertex[keep]
    offsets = np.concatenate([[0], np.cumsum(np.bincount(ring_of[keep], minlength=len(offsets) - 1))]).astype(np.int64)

    return _without_cuts(
        points, vertex, offsets, ring_polygon, polygon_region, exterior, single, x_of_vertex, ~collapsed
    )


def _without_cuts(
    points: NDArray,
    vertex: NDArray,
    offsets: NDArray,
    ring_polygon: list[int],
    polygon_region: list[int],
    exterior: Sequence[bool | None],
    single: NDArray,
    x: NDArray,
    joinable: NDArray,
) -> Rings:
    """Remove the cuts of the plane, edges that a region walks in both directions, and arrange the rings.

    A cut is such a pair of edges whose copies are a whole turn apart in the plane, or that leads to a pole: at a pole
    itself, or connected to one by other such pairs. *x* is the plane x of every vertex.
    """
    following = _following(offsets)
    ring_of = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    polygon = np.asarray(ring_polygon, dtype=np.int64)[ring_of]
    region = np.asarray(polygon_region, dtype=np.int64)[polygon]
    a, b = vertex, vertex[following]
    walked: dict[tuple[int, int, int], list[int]] = {}
    for e in np.flatnonzero((a != b) & joinable[region]).tolist():
        walked.setdefault((int(region[e]), int(a[e]), int(b[e])), []).append(e)
    pairs = [(e, f) for (g, i, j), edges in walked.items() for e in edges for f in walked.get((g, j, i), []) if e < f]
    cut = np.zeros(len(a), dtype=bool)
    to_pole = np.abs(points[:, 2]) >= 1.0
    linked: list[tuple[int, int]] = []
    found = True
    while found and pairs:
        found, rest = False, []
        for e, f in pairs:
            turned = abs((x[e] + x[following[e]]) - (x[f] + x[following[f]]))
            if turned > TURN or to_pole[a[e]] or to_pole[b[e]]:
                cut[e] = cut[f] = True
                to_pole[a[e]] = to_pole[b[e]] = True
                linked.append((int(polygon[e]), int(polygon[f])))
                found = True
            else:
                rest.append((e, f))
        pairs = rest

    # polygons joined by a cut are joined together
    group = list(range(len(polygon_region)))

    def head(p: int) -> int:
        while group[p] != p:
            group[p] = group[group[p]]
            p = group[p]
        return p

    for p, q in linked:
        group[head(q)] = head(p)
    joined = sorted({head(p) for p, _ in linked})
    out: list[NDArray] = []
    role: list[bool | None] = []
    owner: list[int] = []
    for r in range(len(offsets) - 1):
        if head(int(ring_polygon[r])) not in joined:
            out.append(vertex[offsets[r] : offsets[r + 1]])
            role.append(exterior[r])
            owner.append(int(ring_polygon[r]))
    for p in joined:
        mine = [r for r in range(len(offsets) - 1) if head(int(ring_polygon[r])) == p]
        part = np.concatenate([np.arange(offsets[r], offsets[r + 1]) for r in mine])
        size = [offsets[r + 1] - offsets[r] for r in mine]
        local = np.concatenate([[0], np.cumsum(size)]).astype(np.int64)
        walked_vertices, walked_offsets, _, _, _ = _join_cuts(
            vertex[part],
            local,
            np.zeros(len(mine), np.int64),
            np.zeros(1, np.int64),
            np.flatnonzero(cut[part]),
            1,
        )
        for k in range(len(walked_offsets) - 1):
            out.append(walked_vertices[walked_offsets[k] : walked_offsets[k + 1]])
            role.append(None)
            owner.append(p)
    return _arrange(points, out, role, owner, list(polygon_region), single)


def _following(offsets: NDArray) -> NDArray:
    out = np.arange(1, offsets[-1] + 1)
    full = offsets[1:] > offsets[:-1]
    out[offsets[1:][full] - 1] = offsets[:-1][full]
    return out


def from_map(map_: Map) -> Rings:
    """The rings of a map of the sphere."""
    x = from_unit(map_.points)[map_.ring_vertices, 0]
    return _without_cuts(
        map_.points,
        map_.ring_vertices,
        map_.ring_offsets,
        map_.ring_polygon.tolist(),
        map_.polygon_region.tolist(),
        [None] * (len(map_.ring_offsets) - 1),
        np.ones(map_.n_regions, dtype=bool),
        x,
        np.ones(map_.n_regions, dtype=bool),
    )


def _arrange(
    points: NDArray,
    rings: list[NDArray],
    role: list[bool | None],
    owner: list[int],
    polygon_region: list[int],
    single: NDArray,
) -> Rings:
    """Order the rings into polygons with their outline first, and take the areas of the state.

    *role* says which rings are outlines (True) or holes (False) as the input gave them; None lets the ring say.
    """
    closed = [np.append(ring, ring[:1]) for ring in rings]
    offsets = np.concatenate([[0], np.cumsum([len(r) for r in closed])]).astype(np.int64)
    vertex = np.concatenate(closed).astype(np.int64) if closed else np.zeros(0, np.int64)
    xy = from_unit(points)[vertex]
    x0 = xy[offsets[:-1], 0].copy()
    xy = unroll(xy, offsets, x0)
    open_xy, open_off = _open(xy, offsets)
    x, y = np.ascontiguousarray(open_xy[:, 0]), np.ascontiguousarray(open_xy[:, 1])
    plane_area, turns = _plane_areas(x, y, open_off, np.ones(len(rings), dtype=bool))
    plane_area = plane_area / RADIUS**2
    center = np.array([0.5 * (x[a:b].min() + x[a:b].max()) for a, b in pairwise(open_off)])

    by_polygon: dict[int, list[int]] = {}
    for r, p in enumerate(owner):
        by_polygon.setdefault(p, []).append(r)
    order: list[int] = []
    outline: list[bool] = []
    whole: list[int] = []
    polygon_offsets = [0]
    regions: list[int] = []

    def close_polygon(members: list[int], flags: list[bool], region: int, added: int = 0) -> None:
        order.extend(members)
        outline.extend(flags)
        whole.extend([added] + [0] * (len(members) - 1))
        polygon_offsets.append(len(order))
        regions.append(region)

    for p in sorted(by_polygon, key=lambda p: polygon_region[p]):
        members, region = by_polygon[p], polygon_region[p]
        given = [role[r] for r in members]
        if True in given:  # as the input has it
            first = members[given.index(True)]
            close_polygon([first, *(r for r in members if r != first)], [True] + [False] * (len(members) - 1), region)
            continue
        around = [r for r in members if turns[r] != 0]
        flat = [r for r in members if turns[r] == 0]
        shells = [r for r in flat if plane_area[r] > _TINY]
        holes = [r for r in flat if r not in shells]
        if around:
            mine = [*around, *holes]
            close_polygon(mine, [True] + [False] * (len(mine) - 1), region)
            for r in shells:
                close_polygon([r], [True], region)
        elif shells:
            inside = _containing(shells, holes, x, y, open_off, center, plane_area)
            for r in shells:
                mine = [r, *(h for h in holes if inside[h] == r)]
                close_polygon(mine, [True] + [False] * (len(mine) - 1), region)
        elif holes:
            if plane_area[holes].sum() < -_TINY:  # only holes: the earth outside them
                close_polygon(holes, [True] + [False] * (len(holes) - 1), region, 1)
            else:  # rings without area, such as a line
                for r in holes:
                    close_polygon([r], [True], region)

    closed = [closed[r] for r in order]
    offsets = np.concatenate([[0], np.cumsum([len(r) for r in closed])]).astype(np.int64)
    vertex = np.concatenate(closed).astype(np.int64) if closed else np.zeros(0, np.int64)
    n_regions = len(single)
    layout = Layout(
        vertex=vertex,
        ring_offsets=offsets,
        polygon_offsets=np.asarray(polygon_offsets, dtype=np.int64),
        region_offsets=np.searchsorted(np.asarray(regions, dtype=np.int64), np.arange(n_regions + 1)).astype(np.int64),
        single=single,
        reversed_rings=np.zeros(len(closed), dtype=bool),
    )
    used = np.zeros(len(points), dtype=bool)
    used[vertex] = True
    if not used.all():
        number = np.cumsum(used) - 1
        layout = Layout(**{**layout.__dict__, "vertex": number[vertex]})
        points = points[used]

    flags = np.asarray(outline, dtype=bool)
    # a hole around a pole is closed along the pole on its other side than an outline: its area is negative
    plane_area = _plane_areas(x, y, open_off, ~np.isin(np.arange(len(rings)), np.asarray(order)[~flags]))[0]
    hint = plane_area[order] / RADIUS**2 + _SPHERE * np.asarray(whole)
    left = ring_areas(points, layout.vertex, offsets)
    areas = left + _SPHERE * np.round((hint - left) / _SPHERE)
    # a ring without area, such as a collapsed region, has none rather than a sphere
    areas[np.abs(hint) <= _TINY] = 0.0
    return Rings(points, layout, flags, areas)


def _containing(
    shells: list[int],
    holes: list[int],
    x: NDArray,
    y: NDArray,
    offsets: NDArray,
    center: NDArray,
    area: NDArray,
) -> dict[int, int]:
    """For every hole the smallest shell around it, the largest one if none is."""
    if len(shells) == 1:
        return dict.fromkeys(holes, shells[0])
    ring = {r: np.column_stack([x[offsets[r] : offsets[r + 1]], y[offsets[r] : offsets[r + 1]]]) for r in shells}
    out = {}
    largest = max(shells, key=lambda r: area[r])
    for h in holes:
        out[h] = largest
        point = np.array([x[offsets[h]], y[offsets[h]]])
        around = []
        for r in shells:
            moved = point - [TURN * np.round((point[0] - center[r]) / TURN), 0.0]
            if len(ring[r]) > 2 and shapely.intersects(
                shapely.make_valid(shapely.Polygon(ring[r])), shapely.Point(moved)
            ):
                around.append(r)
        if around:
            out[h] = min(around, key=lambda r: area[r])
    return out

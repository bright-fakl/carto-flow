"""Compiled loops of the Voronoi cells on the sphere: the owner of a point, the cells, and their areas on the land.

All points are unit vectors."""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray


def sample_blocks(samples: NDArray, size: float = math.radians(8.0)) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """Groups of nearby samples, for `owners`.

    Returns the sample indices ordered by group, the first position of every group in that order (and the end), the
    unit vector of the middle of every group and an angle around it that holds the group.
    """
    lon, lat = np.arctan2(samples[:, 1], samples[:, 0]), np.arcsin(np.clip(samples[:, 2], -1.0, 1.0))
    key = np.floor(lat / size).astype(np.int64) * 100000 + np.floor(lon / size).astype(np.int64)
    order = np.argsort(key, kind="stable")
    starts = np.flatnonzero(np.diff(key[order], prepend=key[order[0]] - 1))
    centers = np.add.reduceat(samples[order], starts)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    group = np.repeat(np.arange(len(starts)), np.diff(starts, append=len(order)))
    cosines = np.minimum.reduceat(np.einsum("ij,ij->i", samples[order], centers[group]), starts)
    # the added angle covers the rounding of the bounds that use it
    radii = np.arccos(np.clip(cosines, -1.0, 1.0)) + 1e-9
    return order, np.append(starts, len(order)), centers, radii


@njit(cache=True, parallel=True)
def owners(
    samples: NDArray, scaled: NDArray, order: NDArray, starts: NDArray, centers: NDArray, radii: NDArray
) -> NDArray:
    """For every sample the row of *scaled* with the largest dot product (the first of equal ones).

    A row only competes for the samples of a group if its largest dot product there, |row| cos(max(angle - radius, 0))
    with the angle to the middle of the group, reaches the smallest dot product of the best row, |row| cos(angle + radius).
    """
    out = np.empty(len(samples), dtype=np.int64)
    size = np.sqrt(scaled[:, 0] ** 2 + scaled[:, 1] ** 2 + scaled[:, 2] ** 2)
    for g in prange(len(centers)):
        cos_r, sin_r = math.cos(radii[g]), math.sin(radii[g])
        upper = np.empty(len(scaled))
        floor = -np.inf
        for j in range(len(scaled)):
            c = centers[g, 0] * scaled[j, 0] + centers[g, 1] * scaled[j, 1] + centers[g, 2] * scaled[j, 2]
            c = min(max(c / size[j], -1.0), 1.0) if size[j] > 0.0 else 0.0
            s = math.sqrt(1.0 - c * c)
            upper[j] = size[j] * (c * cos_r + s * sin_r if c <= cos_r else 1.0)
            floor = max(floor, size[j] * (c * cos_r - s * sin_r if c >= -cos_r else -1.0))
        near = np.flatnonzero(upper >= floor)
        for k in range(starts[g], starts[g + 1]):
            i = order[k]
            x, y, z = samples[i, 0], samples[i, 1], samples[i, 2]
            best = -np.inf
            which = 0
            for j in near:
                value = x * scaled[j, 0] + y * scaled[j, 1] + z * scaled[j, 2]
                if value > best:
                    best = value
                    which = j
            out[i] = which
    return out


@njit(cache=True)
def clip_cell(normals: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    """The eight triangles of the sphere, each clipped by the half spaces of *normals*.

    Returns the vertices of the pieces, their number per triangle, and for every vertex the plane of the edge that
    follows it: the row of *normals*, or -1, -2 or -3 for the coordinate plane of x, y or z. A triangle outside the cell
    has fewer than 3 vertices.
    """
    room = 3 + 2 * len(normals)
    pieces = np.zeros((8, room, 3))
    planes = np.zeros((8, room), dtype=np.int64)
    counts = np.zeros(8, dtype=np.int64)
    polygon = np.empty((room, 3))
    clipped = np.empty((room, 3))
    edge = np.empty(room, dtype=np.int64)
    kept = np.empty(room, dtype=np.int64)
    side = np.empty(room)
    for octant in range(8):
        east = -0.5 * math.pi * (2 - octant // 2)
        polygon[0, 0], polygon[0, 1], polygon[0, 2] = math.cos(east), math.sin(east), 0.0
        polygon[1, 0], polygon[1, 1], polygon[1, 2] = (
            math.cos(east + 0.5 * math.pi),
            math.sin(east + 0.5 * math.pi),
            0.0,
        )
        polygon[2, 0], polygon[2, 1], polygon[2, 2] = 0.0, 0.0, -1.0 if octant % 2 == 0 else 1.0
        size = 3
        edge[0], edge[1], edge[2] = -3, -1 if octant // 2 in (0, 2) else -2, -2 if octant // 2 in (0, 2) else -1
        for h in range(len(normals)):
            outside = False
            for k in range(size):
                side[k] = polygon[k, 0] * normals[h, 0] + polygon[k, 1] * normals[h, 1] + polygon[k, 2] * normals[h, 2]
                outside = outside or side[k] < 0
            if not outside:
                continue
            new = 0
            for k in range(size):
                following = (k + 1) % size
                da, db = side[k], side[following]
                if da >= 0:
                    clipped[new] = polygon[k]
                    kept[new] = edge[k]
                    new += 1
                if (da >= 0) != (db >= 0):
                    f = da / (da - db)
                    x = polygon[k, 0] + f * (polygon[following, 0] - polygon[k, 0])
                    y = polygon[k, 1] + f * (polygon[following, 1] - polygon[k, 1])
                    z = polygon[k, 2] + f * (polygon[following, 2] - polygon[k, 2])
                    length = math.sqrt(x * x + y * y + z * z)
                    clipped[new, 0], clipped[new, 1], clipped[new, 2] = x / length, y / length, z / length
                    # leaving the half space, the next edge runs along its plane
                    kept[new] = h if da >= 0 else edge[k]
                    new += 1
            polygon, clipped = clipped, polygon
            edge, kept = kept, edge
            size = new
            if size < 3:
                break
        counts[octant] = size
        pieces[octant, :size] = polygon[:size]
        planes[octant, :size] = edge[:size]
    return pieces, counts, planes


@njit(cache=True)
def _angle(a: NDArray, b: NDArray) -> float:
    return math.acos(min(1.0, max(-1.0, a[0] * b[0] + a[1] * b[1] + a[2] * b[2])))


@njit(cache=True)
def ring(vertices: NDArray, middle: float, step: float) -> NDArray:
    """Longitude and latitude along the great-circle edges of a polygon inside one eighth of the sphere."""
    n = len(vertices)
    total = 0
    for k in range(n):
        total += int(_angle(vertices[k], vertices[(k + 1) % n]) / step) + 1
    lon = np.empty(total)
    lat = np.empty(total)
    pole = np.zeros(total, dtype=np.bool_)
    north = np.zeros(total, dtype=np.bool_)
    at = 0
    for k in range(n):
        a, b = vertices[k], vertices[(k + 1) % n]
        count = int(_angle(a, b) / step) + 1
        # every edge is followed from its lower end, so that the two cells of a border get the same points
        swap = (a[0], a[1], a[2]) > (b[0], b[1], b[2])
        low, high = (b, a) if swap else (a, b)
        for i in range(count):
            if i == 0:
                x, y, z = a[0], a[1], a[2]
            else:
                t = (count - i if swap else i) / count
                x = (1 - t) * low[0] + t * high[0]
                y = (1 - t) * low[1] + t * high[1]
                z = (1 - t) * low[2] + t * high[2]
                length = math.sqrt(x * x + y * y + z * z)
                x, y, z = x / length, y / length, z / length
            value = math.degrees(math.atan2(y, x))
            lon[at] = middle + (value - middle + 180.0) % 360.0 - 180.0
            lat[at] = math.degrees(math.asin(min(1.0, max(-1.0, z))))
            pole[at] = abs(z) > 1.0 - 1e-12
            north[at] = z > 0
            at += 1
    out = np.empty((2 * total, 2))
    size = 0
    for k in range(total):
        if pole[k]:  # a pole is a whole edge in longitude and latitude
            out[size, 0] = lon[k - 1]
            out[size + 1, 0] = lon[(k + 1) % total]
            out[size, 1] = out[size + 1, 1] = 90.0 if north[k] else -90.0
            size += 2
        else:
            out[size, 0], out[size, 1] = lon[k], lat[k]
            size += 1
    return out[:size]


#: Longest edge, in radians, that is mapped to the authalic sphere in one piece, and the spacing of the points along a
#: cell edge that stand for the length of the boundary between two cells.
STEP = math.radians(0.5)
_E2 = 0.0066943799901413165  # first eccentricity squared of WGS84
_E = math.sqrt(_E2)
_QP = (1.0 - _E2) * (1.0 / (1.0 - _E2) - 0.5 / _E * math.log((1.0 - _E) / (1.0 + _E)))


@njit(cache=True)
def _authalic(p: NDArray) -> NDArray:
    """The point of the authalic sphere with the longitude and geodetic latitude of the unit vector *p*."""
    z = min(1.0, max(-1.0, p[2]))
    s = abs(z)
    q = (1.0 - _E2) * (s / (1.0 - _E2 * s * s) - 0.5 / _E * math.log((1.0 - _E * s) / (1.0 + _E * s)))
    sine = math.copysign(min(1.0, q / _QP), z)
    cosine = math.sqrt(1.0 - sine * sine)
    horizontal = math.hypot(p[0], p[1])
    out = np.zeros(3)
    if horizontal > 0.0:
        out[0], out[1] = p[0] / horizontal * cosine, p[1] / horizontal * cosine
    out[2] = sine
    return out


@njit(cache=True)
def _triangle(r: NDArray, a: NDArray, b: NDArray) -> float:
    """Signed area of the spherical triangle *r*, *a*, *b*: positive if they run counterclockwise seen from outside."""
    triple = (
        r[0] * (a[1] * b[2] - a[2] * b[1]) + r[1] * (a[2] * b[0] - a[0] * b[2]) + r[2] * (a[0] * b[1] - a[1] * b[0])
    )
    return 2.0 * math.atan2(triple, 1.0 + np.dot(r, a) + np.dot(a, b) + np.dot(b, r))


@njit(cache=True)
def _arc_area(ref: NDArray, p: NDArray, q: NDArray, ellipsoid: bool) -> float:
    """Signed area between the great-circle arc from *p* to *q* and the point *ref*.

    On the ellipsoid *ref* is a point of the authalic sphere, and the arc is mapped to it in pieces of at most
    :data:`STEP`.
    """
    if not ellipsoid:
        return _triangle(ref, p, q)
    pieces = max(math.ceil(_angle(p, q) / STEP - 0.1), 1)
    total = 0.0
    last = _authalic(p)
    for k in range(1, pieces + 1):
        point = _point(p, q, k / pieces)
        here = _authalic(point)
        total += _triangle(ref, last, here)
        last = here
    return total


@njit(cache=True)
def _point(p: NDArray, q: NDArray, t: float) -> NDArray:
    """The point of the great-circle arc from *p* to *q* whose chord is divided at *t*."""
    x = p + t * (q - p)
    return x / math.sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2])


@njit(cache=True)
def ring_areas(xyz: NDArray, start: NDArray, hole: NDArray, ellipsoid: bool) -> NDArray:
    """Area of the region to the left of each ring; holes count negative.

    A ring is a loop of great-circle arcs between the unit vectors ``xyz[start[k]:start[k + 1]]``. The sum of the
    triangles from one of its points is known up to ``4 pi``, which is resolved by the sign of the ring.
    """
    out = np.zeros(len(start) - 1)
    for r in range(len(start) - 1):
        a, b = start[r], start[r + 1]
        center = xyz[a:b].sum(axis=0)
        norm = math.sqrt(center[0] ** 2 + center[1] ** 2 + center[2] ** 2)
        center = center / norm if norm > 1e-9 else np.array([0.0, 0.0, 1.0])
        ref = _authalic(center) if ellipsoid else center
        total = 0.0
        for k in range(a, b):
            total += _arc_area(ref, xyz[k], xyz[k + 1 if k + 1 < b else a], ellipsoid)
        if hole[r] and total > 1e-9:
            total -= 4.0 * math.pi
        elif not hole[r] and total < -1e-9:
            total += 4.0 * math.pi
        out[r] = total
    return out


@njit(cache=True)
def caps(xyz: NDArray, ll: NDArray, ring_start: NDArray, ring: NDArray, first: NDArray, last: NDArray) -> tuple:
    """Bounding cap of the vertices ``first`` to ``last`` (inclusive, wrapping at the end of the ring) of rings.

    Returns the centers, the angular radii (``pi`` if no useful cap exists), and the largest longitude and the
    smallest and largest latitude of the vertices.
    """
    n = len(first)
    center = np.empty((n, 3))
    radius = np.empty(n)
    box = np.empty((n, 3))
    for k in range(n):
        a, b = ring_start[ring[k]], ring_start[ring[k] + 1]
        total = np.zeros(3)
        box[k, 0], box[k, 1], box[k, 2] = -np.inf, np.inf, -np.inf
        for v in range(first[k], last[k] + 1):
            u = v if v < b else a
            total += xyz[u]
            box[k, 0] = max(box[k, 0], ll[u, 0])
            box[k, 1] = min(box[k, 1], ll[u, 1])
            box[k, 2] = max(box[k, 2], ll[u, 1])
        norm = math.sqrt(total[0] ** 2 + total[1] ** 2 + total[2] ** 2)
        if norm < 1e-9:
            center[k, 0], center[k, 1], center[k, 2] = 0.0, 0.0, 1.0
            radius[k] = math.pi
            continue
        center[k] = total / norm
        radius[k] = 1e-9
        for v in range(first[k], last[k] + 1):
            radius[k] = max(radius[k], _angle(xyz[v if v < b else a], center[k]) + 1e-9)
    return center, radius, box


@njit(cache=True)
def _reach(center: NDArray, radius: float, unit: NDArray, cut: NDArray) -> int:
    """-1 if the cap is outside the cell, 1 if it is inside, else 0; ``cut[j]`` tells whether plane *j* cuts it."""
    cut[:] = True
    if radius >= 1.5:  # not a small cap
        return 0 if len(unit) else 1
    limit = math.sin(radius)
    inside = True
    for j in range(len(unit)):
        s = center[0] * unit[j, 0] + center[1] * unit[j, 1] + center[2] * unit[j, 2]
        if s < -limit:
            return -1
        cut[j] = s <= limit
        inside = inside and not cut[j]
    return 1 if inside else 0


@njit(cache=True)
def _land_in_cell(ref: NDArray, unit: NDArray, rings: NDArray, ellipsoid: bool, land: tuple) -> float:
    """Sum of the areas between *ref* and the edges of the land rings *rings* where they are inside the cell."""
    xyz, _, ring_start, _, _, _, chunk_ptr, chunk_start, chunk_end, chunk_center, chunk_radius, _ = land
    cut = np.empty(len(unit), dtype=np.bool_)
    total = 0.0
    for r in rings:
        a, b = ring_start[r], ring_start[r + 1]
        for c in range(chunk_ptr[r], chunk_ptr[r + 1]):
            if _reach(chunk_center[c], chunk_radius[c], unit, cut) < 0:
                continue
            for e in range(chunk_start[c], chunk_end[c]):
                f = e + 1 if e + 1 < b else a
                # the part of the edge inside every half space that cuts the chunk
                t0, t1 = 0.0, 1.0
                for j in range(len(unit)):
                    if not cut[j]:
                        continue
                    su = xyz[e, 0] * unit[j, 0] + xyz[e, 1] * unit[j, 1] + xyz[e, 2] * unit[j, 2]
                    sv = xyz[f, 0] * unit[j, 0] + xyz[f, 1] * unit[j, 1] + xyz[f, 2] * unit[j, 2]
                    if su < 0 and sv < 0:
                        t1 = -1.0
                        break
                    if su < 0:
                        t0 = max(t0, su / (su - sv))
                    elif sv < 0:
                        t1 = min(t1, su / (su - sv))
                if t0 < t1:
                    total += _arc_area(ref, _point(xyz[e], xyz[f], t0), _point(xyz[e], xyz[f], t1), ellipsoid)
    return total


@njit(cache=True)
def _crossings(a: NDArray, tangent: NDArray, normal: NDArray, span: float, rings: NDArray, land: tuple) -> tuple:
    """Where the great-circle arc that starts at *a* and turns *span* around *normal* meets the land rings *rings*.

    Returns the sorted angles from *a* of the places where an edge of a ring crosses the arc, and whether *a* is on
    the land. *tangent* is ``normal x a``. The parity of the point in the middle is found by a ray to the east in
    longitude and latitude, the crossings before it undo that to the start.
    """
    xyz, ll, ring_start, _, _, _, chunk_ptr, chunk_start, chunk_end, chunk_center, chunk_radius, chunk_box = land
    half = 0.5 * span
    mid = math.cos(half) * a + math.sin(half) * tangent
    lon = math.degrees(math.atan2(mid[1], mid[0]))
    lat = math.degrees(math.asin(min(1.0, max(-1.0, mid[2]))))
    angles = np.empty(32)
    count = 0
    inside = False
    for r in rings:
        a0, b0 = ring_start[r], ring_start[r + 1]
        for c in range(chunk_ptr[r], chunk_ptr[r + 1]):
            if lon <= chunk_box[c, 0] and chunk_box[c, 1] <= lat <= chunk_box[c, 2]:
                for e in range(chunk_start[c], chunk_end[c]):
                    f = e + 1 if e + 1 < b0 else a0
                    xe, ye, xf, yf = ll[e, 0], ll[e, 1], ll[f, 0], ll[f, 1]
                    if (ye > lat) != (yf > lat) and lon < (xf - xe) * (lat - ye) / (yf - ye) + xe:
                        inside = not inside
            s = chunk_center[c, 0] * normal[0] + chunk_center[c, 1] * normal[1] + chunk_center[c, 2] * normal[2]
            if chunk_radius[c] < 1.5 and abs(s) > math.sin(chunk_radius[c]):
                continue
            for e in range(chunk_start[c], chunk_end[c]):
                f = e + 1 if e + 1 < b0 else a0
                su = xyz[e, 0] * normal[0] + xyz[e, 1] * normal[1] + xyz[e, 2] * normal[2]
                sv = xyz[f, 0] * normal[0] + xyz[f, 1] * normal[1] + xyz[f, 2] * normal[2]
                if (su >= 0) != (sv >= 0):
                    x = _point(xyz[e], xyz[f], su / (su - sv))
                    angle = math.atan2(np.dot(x, tangent), np.dot(x, a))
                    if 0.0 < angle < span:
                        if count == len(angles):
                            grown = np.empty(2 * count)
                            grown[:count] = angles
                            angles = grown
                        angles[count] = angle
                        count += 1
    ordered = np.sort(angles[:count])
    return ordered, inside != (np.sum(ordered < half) % 2 == 1)


@njit(cache=True)
def _add_boundary(jacobian: NDArray, i: int, j: int, generators: NDArray, m: NDArray, length: float) -> None:
    """Add a piece of the boundary of cells *i* and *j* at the point *m* to the derivative of the area of cell *i*."""
    own, other = generators[i], generators[j]
    ci = max(m[0] * own[0] + m[1] * own[1] + m[2] * own[2], 1e-3)
    cj = max(m[0] * other[0] + m[1] * other[1] + m[2] * other[2], 1e-3)
    square = 0.0
    for d in range(3):
        g = (own[d] - ci * m[d]) / ci - (other[d] - cj * m[d]) / cj
        square += g * g
    weight = length / max(math.sqrt(square), 1e-9)
    jacobian[i, i] += weight
    jacobian[i, j] -= weight


@njit(cache=True)
def _cell_edges(corners: NDArray, counts: NDArray, unit: NDArray) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """The edges of a cell that lie on one of the planes *unit*, as arcs counterclockwise around the normal.

    Returns the start and end points, the row of *unit* and the angle of each arc.
    """
    room = counts.sum()
    first, second = np.empty((room, 3)), np.empty((room, 3))
    plane = np.empty(room, dtype=np.int64)
    span = np.empty(room)
    size = 0
    for k in range(8):
        for e in range(counts[k] if counts[k] >= 3 else 0):
            a, b = corners[k, e], corners[k, (e + 1) % counts[k]]
            for j in range(len(unit)):
                if abs(np.dot(a, unit[j])) < 1e-9 and abs(np.dot(b, unit[j])) < 1e-9:
                    cross = np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])
                    turn = math.atan2(np.dot(cross, unit[j]), np.dot(a, b))
                    if turn != 0.0:
                        first[size], second[size] = (a, b) if turn > 0.0 else (b, a)
                        plane[size], span[size] = j, abs(turn)
                        size += 1
                    break
    return first[:size], second[:size], plane[:size], span[:size]


@njit(cache=True)
def cell_areas(
    points: NDArray,
    generators: NDArray,
    cells: NDArray,
    ptr: NDArray,
    idx: NDArray,
    ellipsoid: bool,
    derivative: bool,
    land: tuple,
) -> tuple[NDArray, NDArray]:
    """The areas of the cells *cells* on the land, and the derivative of the areas with respect to half the offsets.

    The cell of ``cells[c]`` is bounded by the half spaces of the planes between its point and the points
    ``idx[ptr[c]:ptr[c + 1]]``. Its area is that of the exact cell, bounded by great-circle arcs, on the unit sphere
    or the authalic sphere. The boundary of the cell on the land is the part of the land rings inside the cell and
    the part of the cell edges on the land; the area is the sum of the triangles from a point of the cell to these
    arcs. Without a derivative the array is empty.
    """
    n = len(points)
    area = np.zeros(n)
    jacobian = np.zeros((n, n)) if derivative else np.zeros((0, 0))
    ring_center, ring_radius, whole = land[3], land[4], land[5]
    for c in range(len(cells)):
        i = cells[c]
        near = idx[ptr[c] : ptr[c + 1]]
        normals = np.empty((len(near), 3))
        unit = np.empty((len(near), 3))
        for q in range(len(near)):
            normals[q] = points[i] - points[near[q]]
            unit[q] = normals[q] / math.sqrt(normals[q, 0] ** 2 + normals[q, 1] ** 2 + normals[q, 2] ** 2)
        corners, counts, _ = clip_cell(normals)
        ref = np.zeros(3)
        for k in range(8):
            if counts[k] >= 3:
                ref += corners[k, : counts[k]].sum(axis=0)
        norm = math.sqrt(ref[0] ** 2 + ref[1] ** 2 + ref[2] ** 2)
        if norm == 0.0:
            continue
        ref /= norm
        ref = _authalic(ref) if ellipsoid else ref
        first, second, plane, span = _cell_edges(corners, counts, unit)
        # only the planes with an edge bound the cell
        bounds = np.zeros(len(unit), dtype=np.bool_)
        bounds[plane] = True
        bounding = unit[bounds]
        # the rings inside the cell count as a whole, the rings that meet its boundary are cut
        total = 0.0
        meet = np.empty(len(ring_radius), dtype=np.int64)
        meets = 0
        cut = np.empty(len(bounding), dtype=np.bool_)
        for r in range(len(ring_radius)):
            where = _reach(ring_center[r], ring_radius[r], bounding, cut)
            if where > 0:
                total += whole[int(ellipsoid), r]
            elif where == 0:
                meet[meets] = r
                meets += 1
        rings = meet[:meets]
        total += _land_in_cell(ref, bounding, rings, ellipsoid, land)
        for q in range(len(plane)):
            a, b, normal = first[q], second[q], unit[plane[q]]
            tangent = np.array([
                normal[1] * a[2] - normal[2] * a[1],
                normal[2] * a[0] - normal[0] * a[2],
                normal[0] * a[1] - normal[1] * a[0],
            ])
            angles, on_land = _crossings(a, tangent, normal, span[q], rings, land)
            # the arc is on the land between a crossing and the next, alternately
            start_angle, last = 0.0, a
            for k in range(len(angles) + 1):
                end_angle = span[q] if k == len(angles) else angles[k]
                current = b if k == len(angles) else math.cos(end_angle) * a + math.sin(end_angle) * tangent
                if on_land:
                    total += _arc_area(ref, last, current, ellipsoid)
                    if derivative:
                        length = end_angle - start_angle
                        parts = int(length / STEP) + 1
                        for s in range(parts):
                            angle = start_angle + (s + 0.5) / parts * length
                            point = math.cos(angle) * a + math.sin(angle) * tangent
                            _add_boundary(jacobian, i, near[plane[q]], generators, point, length / parts)
                on_land = not on_land
                start_angle, last = end_angle, current
        area[i] = total
    return area, jacobian

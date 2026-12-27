"""A map to polygons. A map of the sphere is cut where a map in longitude and latitude has its edge."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import shapely
from numpy.typing import NDArray

from . import plane, sphere
from .map import Map
from .untangle import untangle

__all__ = ["drawing_pieces", "view"]

_ON_CUT = 1e-9
# The corners of the map in longitude and latitude, at their positions along its edge: counter-clockwise from
# (180, -90) up the east side, west along the top, down the west side and east along the bottom, in degrees.
_CORNERS = ((180.0, (180.0, 90.0)), (540.0, (-180.0, 90.0)), (720.0, (-180.0, -90.0)), (1080.0, (180.0, -90.0)))
_AROUND = 1080.0
_MOST_PIECES = 4096


def drawing_pieces(map_: Map, states: Iterable[NDArray], tolerance: float) -> NDArray[np.int64]:
    """Number of pieces of every border of a map of the sphere, for drawing it in longitude and latitude.

    With its points added, the straight lines in longitude and latitude of a border are within *tolerance*, in meters,
    of its shortest path in every one of *states*. The same numbers serve all states, so that their polygons have the
    same numbers of vertices. The result is aligned with :meth:`Map.borders`.
    """
    first, second, _, _ = map_.borders()
    pieces = np.ones(len(first), dtype=np.int64)
    for points in states:
        lonlat = sphere.to_lonlat(points)
        todo = np.arange(len(first))
        while len(todo):
            off = _distance_off(
                points[first[todo]], points[second[todo]], lonlat[first[todo]], lonlat[second[todo]], pieces[todo]
            )
            todo = todo[(off > tolerance) & (pieces[todo] < _MOST_PIECES)]
            pieces[todo] *= 2
    return pieces


def _distance_off(a: NDArray, b: NDArray, la: NDArray, lb: NDArray, pieces: NDArray) -> NDArray:
    """Largest distance of the straight lines of the pieces of each edge from its shortest path, in meters."""
    edge = np.repeat(np.arange(len(a)), pieces)
    start = np.cumsum(pieces) - pieces
    k = np.arange(pieces.sum()) - start[edge]
    ends = []
    for side in (0, 1):
        t = (k + side) / pieces[edge]
        lonlat = sphere.to_lonlat(sphere.interpolate(a[edge], b[edge], t))
        # the ends as given; a pole has no longitude of its own
        lonlat[t == 0] = la[edge][t == 0]
        lonlat[t == 1] = lb[edge][t == 1]
        ends.append(lonlat)
    p, q = ends
    at_pole = np.abs(p[:, 1]) >= 90.0 - _ON_CUT
    p[at_pole, 0] = q[at_pole, 0]
    at_pole = np.abs(q[:, 1]) >= 90.0 - _ON_CUT
    q[at_pole, 0] = p[at_pole, 0]
    step = (q[:, 0] - p[:, 0] + 180.0) % 360.0 - 180.0
    normal = np.cross(a, b)
    size = np.linalg.norm(normal, axis=1)
    normal /= np.where(size > 0, size, 1.0)[:, None]
    off = np.zeros(len(a))
    for t in (0.25, 0.5, 0.75):
        line = sphere.from_lonlat(np.column_stack([p[:, 0] + t * step, p[:, 1] + t * (q[:, 1] - p[:, 1])]))
        angle = np.abs(np.arcsin(np.clip(np.einsum("ij,ij->i", line, normal[edge]), -1.0, 1.0)))
        np.maximum.at(off, edge, sphere.RADIUS * angle)
    return off


def view(
    map_: Map,
    points: NDArray | None = None,
    *,
    areas: NDArray | None = None,
    pieces: NDArray | None = None,
    merge: bool = True,
) -> NDArray[np.object_]:
    """The regions of a state of a map as polygons, one per region.

    Parameters
    ----------
    map_ : Map
    points : numpy.ndarray or None
        The state; the positions of the map by default.
    areas : numpy.ndarray or None
        On the sphere, the areas of the regions in this state, as followed from state to state with
        :meth:`Map.areas`. They say which side of its outline a region is on. None takes them from the points alone,
        which is right for a state read from polygons.
    pieces : numpy.ndarray or None
        On the sphere, drawing points to add: the number of pieces of every border, as :func:`drawing_pieces` gives.
        None adds none.
    merge : bool
        On the sphere, join the parts of a region that overlap in the map, so that its polygon is valid. False leaves
        them as separate parts of an invalid MultiPolygon.

    Returns
    -------
    numpy.ndarray
        Polygons and MultiPolygons, in the coordinates of the plane or in longitude and latitude, cut at longitude 180
        and closed along the poles. In longitude and latitude, points are added on the shortest paths of borders whose
        straight lines would cross although the paths do not. A region collapsed to a point is a polygon on that point. A map with a layout gives
        polygons with the vertices of its input, one for one.
    """
    points = map_.points if points is None else points
    if map_.layout is not None:
        return map_.layout.polygons(points[map_.layout.vertex])
    region = map_.ring_region
    rings: list[list[NDArray]] = [[] for _ in range(map_.n_regions)]
    for r in range(len(map_.ring_offsets) - 1):
        rings[region[r]].append(map_.ring_vertices[map_.ring_offsets[r] : map_.ring_offsets[r + 1]])
    out = np.empty(map_.n_regions, dtype=object)
    if map_.surface is plane:
        for g, own in enumerate(rings):
            out[g] = _assemble([points[v] for v in own if len(v) > 2], None, shapely.make_valid)
            if out[g] is None:
                out[g] = _collapsed(points[own[0][0]]) if own else shapely.Polygon()
        return out

    lonlat = sphere.to_lonlat(points)
    areas = map_.areas(points) if areas is None else areas
    first, second, _, _ = map_.borders()
    divided = _without_crossings(points, lonlat, first, second, pieces)
    drawing = _drawing_points(points, first, second, divided)
    # the points at the ends of divided borders: a ring without two of them gets no drawing points
    at_divided = np.zeros(len(points), dtype=bool)
    at_divided[first[divided > 1]] = at_divided[second[divided > 1]] = True
    for g, own in enumerate(rings):
        whole: list[NDArray] = []
        fragments: list[NDArray] = []
        for v in own:
            if len(v) > 2:
                p, ll = points[v], lonlat[v]
                if np.count_nonzero(at_divided[v]) > 1:
                    between = [drawing.get((int(i), int(j))) for i, j in zip(v, np.roll(v, -1), strict=True)]
                    p = np.vstack([q for i, extra in enumerate(between) for q in (p[i : i + 1], _or_none(extra, 3))])
                    ll = sphere.to_lonlat(p)
                _cut(p, ll, whole, fragments)
        closed = whole + _close(fragments)
        # without a ring through the edge of the map, the region holds that edge if its rings are holes
        surround = not fragments and areas[g] > 0 and (map_.everywhere[g] or sum(map(_signed, whole)) < 0)
        frame = np.array([corner for _, corner in _CORNERS]) if surround else None
        geometry = _assemble(closed, frame, _inside)
        if geometry is None:
            geometry = _collapsed(lonlat[own[0][0]]) if own else shapely.Polygon()
        # parts that the computation laid over each other cover their union
        if merge and isinstance(geometry, shapely.MultiPolygon) and not geometry.is_valid:
            geometry = shapely.union_all(shapely.get_parts(geometry))
        out[g] = geometry
    return out


def _without_crossings(
    points: NDArray, lonlat: NDArray, first: NDArray, second: NDArray, pieces: NDArray | None
) -> NDArray[np.int64]:
    """Pieces of every border at which straight lines in longitude and latitude cross only where shortest paths do.

    Starting from *pieces*, only borders that cross in this way get more. Borders whose shortest paths cross, as where
    the computation folded an outline over itself, keep theirs.
    """
    start = np.ones(len(first), dtype=np.int64) if pieces is None else pieces

    def inner(edges: NDArray, count: NDArray) -> tuple[NDArray, NDArray]:
        between, offsets = _between(points[first[edges]], points[second[edges]], count)
        return offsets, sphere.to_lonlat(between)

    def paths_cross(pairs: NDArray) -> NDArray:
        i, j = pairs.T
        return sphere.arcs_cross(points[first[i]], points[second[i]], points[first[j]], points[second[j]])

    begin, end = lonlat[first].copy(), lonlat[second].copy()
    # a pole has no longitude of its own: the line to it runs along the meridian of the other end
    for one, other in ((begin, end), (end, begin)):
        pole = np.abs(one[:, 1]) >= 90.0 - _ON_CUT
        one[pole, 0] = other[pole, 0]
    divided, _ = untangle(
        start,
        inner,
        begin,
        end,
        np.stack([begin, end], axis=1),
        geographic=True,
        tolerance=_ON_CUT,
        paths_cross=paths_cross,
        given_meet=False,
        around=360.0,
    )
    return divided


def _between(a: NDArray, b: NDArray, pieces: NDArray) -> tuple[NDArray, NDArray]:
    """The points that cut the shortest paths from *a* to *b* into *pieces*, and where the points of each start."""
    count = pieces - 1
    offsets = np.concatenate([[0], np.cumsum(count)])
    edge = np.repeat(np.arange(len(a)), count)
    k = np.arange(offsets[-1]) - offsets[edge] + 1
    return sphere.interpolate(a[edge], b[edge], k / pieces[edge]), offsets


def _or_none(array: NDArray | None, width: int) -> NDArray:
    return np.zeros((0, width)) if array is None else array


def _drawing_points(
    points: NDArray, first: NDArray, second: NDArray, pieces: NDArray
) -> dict[tuple[int, int], NDArray]:
    """The drawing points between two points of the map, for both directions of every divided border."""
    out: dict[tuple[int, int], NDArray] = {}
    divided = np.flatnonzero(pieces > 1)
    if not len(divided):
        return out
    between, offsets = _between(points[first[divided]], points[second[divided]], pieces[divided])
    for k, e in enumerate(divided.tolist()):
        i, j = int(first[e]), int(second[e])
        own = between[offsets[k] : offsets[k + 1]]
        out[i, j], out[j, i] = own, own[::-1]
    return out


def _collapsed(position: NDArray) -> shapely.Polygon:
    return shapely.Polygon([tuple(position)] * 4)


def _signed(ring: NDArray) -> float:
    x, y = (ring - ring[0]).T
    return float(0.5 * np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))


def _cut(p: NDArray, lonlat: NDArray, whole: list[NDArray], fragments: list[NDArray]) -> None:
    """A ring in longitude and latitude, as a whole ring or as the fragments between its passes of longitude 180."""
    pole = np.abs(lonlat[:, 1]) >= 90.0 - _ON_CUT
    seam = np.abs(lonlat[:, 0]) >= 180.0 - _ON_CUT
    if pole.all():
        return
    n = len(p)
    # Every edge as segments (x0, y0, x1, y1) within [-180, 180]: where one does not start where the last one ended,
    # the ring goes on at the other edge of the map.
    segments: list[tuple[float, float, float, float]] = []
    for i in range(n):
        j = (i + 1) % n
        if pole[i] and pole[j]:
            continue
        y0, y1 = float(lonlat[i, 1]), float(lonlat[j, 1])
        x0, x1 = float(lonlat[i, 0]), float(lonlat[j, 0])
        if pole[i]:
            x0 = x1
        elif pole[j]:
            x1 = x0
        meridian = pole[i] or pole[j]
        if (seam[i] or meridian) and (seam[j] or meridian) and abs(x0) >= 180.0 - _ON_CUT:
            # along longitude 180: the region is on the left, west of it going north
            x0 = x1 = 180.0 if y1 > y0 else -180.0
        elif seam[i] and not meridian:
            x0 = 180.0 if x1 > 0 else -180.0
        elif seam[j] and not meridian:
            x1 = 180.0 if x0 > 0 else -180.0
        if not (seam[i] or seam[j] or meridian) and abs(x1 - x0) > 180.0:
            side = 180.0 if x0 > 0 else -180.0
            crossing = np.cross([0.0, 1.0, 0.0], np.cross(p[i], p[j]))
            if crossing[0] > 0:
                crossing = -crossing
            latitude = float(sphere.to_lonlat((crossing / np.linalg.norm(crossing))[None])[0, 1])
            segments += [(x0, y0, side, latitude), (-side, latitude, x1, y1)]
        else:
            segments.append((x0, y0, x1, y1))

    # along a pole line between two segments: westwards in the north, eastwards in the south
    closed: list[tuple[float, float, float, float]] = []
    for k, segment in enumerate(segments):
        closed.append(segment)
        arrive, y = segment[2], segment[3]
        leave, next_y = segments[(k + 1) % len(segments)][:2]
        if abs(y) >= 90.0 - _ON_CUT and next_y == y and arrive != leave:
            if (leave > arrive) == (y > 0):
                edge = -180.0 if y > 0 else 180.0
                closed += [(arrive, y, edge, y), (-edge, y, leave, y)]
            else:
                closed.append((arrive, y, leave, y))

    paths: list[list[tuple[float, float]]] = []
    for x0, y0, x1, y1 in closed:
        if not paths or paths[-1][-1] != (x0, y0):
            paths.append([(x0, y0)])
        if paths[-1][-1] != (x1, y1):
            paths[-1].append((x1, y1))
    if len(paths) > 1 and paths[-1][-1] == paths[0][0]:
        paths[-1] += paths.pop(0)[1:]
    if len(paths) == 1 and paths[0][0] == paths[0][-1]:
        whole.append(np.array(paths[0][:-1]))
    else:
        fragments.extend(np.array(path) for path in paths)


def _along(position: NDArray) -> float:
    x, y = position
    return float(y + 90.0 if x > 0 else 540.0 + (90.0 - y))


def _close(fragments: list[NDArray]) -> list[NDArray]:
    """Rings from fragments that start and end on the edge of the map, going counter-clockwise along it."""
    if not fragments:
        return []
    starts = np.array([_along(f[0]) for f in fragments])
    ends = np.array([_along(f[-1]) for f in fragments])
    left = set(range(len(fragments)))
    rings = []
    while left:
        first = current = min(left)
        left.discard(first)
        ring = [fragments[first]]
        while True:
            free = np.array(sorted(left | {first}))
            gap = (starts[free] - ends[current]) % _AROUND
            best = int(np.argmin(gap))
            chosen, distance = int(free[best]), float(gap[best])
            corners = sorted(
                ((at - ends[current]) % _AROUND, corner)
                for at, corner in _CORNERS
                if 0 < (at - ends[current]) % _AROUND < distance
            )
            if corners:
                ring.append(np.array([corner for _, corner in corners]))
            if chosen == first:
                break
            left.discard(chosen)
            ring.append(fragments[chosen])
            current = chosen
        rings.append(np.vstack(ring))
    return rings


def _inside(polygons: Any) -> Any:
    """Valid polygons of everything inside the outlines of *polygons*, also where an outline covers a place twice."""
    return shapely.make_valid(polygons, method="structure", keep_collapsed=False)


def _assemble(rings: list[NDArray], frame: NDArray | None, make_valid: Any) -> Any:
    """A geometry of rings, counter-clockwise ones as outlines and clockwise ones as holes of the smallest outline
    around them; None without an area.
    """
    rings = [r for r in rings if len(r) > 2]
    signed = [_signed(r) for r in rings]
    outlines = [r for r, s in zip(rings, signed, strict=True) if s > 0]
    holes = [r for r, s in zip(rings, signed, strict=True) if s < 0]
    if frame is not None:
        outlines.append(frame)
    if not outlines:
        return None
    shells = make_valid(np.array([shapely.Polygon(r) for r in outlines], dtype=object))
    size = shapely.area(shells)
    inside: list[list[NDArray]] = [[] for _ in outlines]
    for hole in holes:
        probe = shapely.point_on_surface(make_valid(shapely.Polygon(hole)))
        around = np.flatnonzero(shapely.intersects(shells, probe))
        if len(around):
            inside[int(around[np.argmin(size[around])])].append(hole)
    parts: list[Any] = []
    for outline, own in zip(outlines, inside, strict=True):
        polygon = shapely.Polygon(outline, own)
        if not polygon.is_valid:
            polygon = make_valid(shapely.Polygon(outline))
            if own:
                cut = shapely.union_all(make_valid(np.array([shapely.Polygon(h) for h in own], dtype=object)))
                polygon = shapely.difference(polygon, cut)
        parts += [q for q in shapely.get_parts(polygon) if isinstance(q, shapely.Polygon) and not q.is_empty]
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else shapely.MultiPolygon(parts)

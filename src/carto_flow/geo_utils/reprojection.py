"""
Reprojection to a map whose edge is a line of longitude, without torn polygons.

``to_crs`` moves vertices and keeps edges straight, so a polygon that crosses the edge of the new map is drawn across
all of it. :func:`reproject` cuts such polygons at the edge and joins the parts that the edge of the old map had cut.
Only the geometries that need it are changed; all others are those of ``to_crs``.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pyproj
import shapely
from numpy.typing import NDArray
from shapely.geometry import MultiLineString, MultiPolygon

from .densify import segmentize_exact_array
from .sphere import to_lonlat
from .view import _central_meridian

__all__ = ["reproject"]

#: Longitudes and latitudes this close (degrees) to a cut are on it.
_ON_CUT = 1e-7
#: With another datum, geometries this close (degrees) to the edge of the map may cross it.
_DATUM_MARGIN = 0.01
#: Vertices on the edge of the new map are placed this far (degrees) inside it, about 0.1 mm, because a projection
#: puts longitude ``lon_0 + 180`` itself on either side of the map.
_INSIDE = 1e-9
#: Step (degrees) of the vertices added along a curved edge of the map.
_EDGE_STEP = 1.0
#: Step (degrees) along a pole that the map draws as a straight line, so that the way around it stays known.
_POLE_STEP = 90.0
#: An edge of the map is curved if it is farther than this (meters) from the straight line between its ends.
_STRAIGHT = 1.0
#: Longest edge (meters) of a projected input before it is read in longitude and latitude; a longer one, such as the
#: whole line of a pole on a world map, does not say which way around the earth it goes.
_LONGEST_EDGE = 2_000_000.0


def reproject(data: Any, crs: Any) -> Any:
    """Reproject to a map of the world or a conic map, cutting polygons at its edge.

    ``to_crs`` draws a polygon that crosses the edge of the new map, half a turn from its central meridian, as a band
    across the whole map. This function cuts polygons and lines there, joins the parts that the edge of the old map (or
    longitude 180) had cut apart, and reprojects. Geometries that need neither are those of ``to_crs``, vertex for
    vertex.

    A geometry that is cut or joined has other vertices than in *data*: points where its edges cross a cut, points
    along the new edge of the map where that is a curve or a pole, and possibly another order of parts, rings and
    vertices. A polygon that is cut becomes a ``MultiPolygon``.

    The input must not be torn: a polygon in longitude and latitude that crosses longitude 180 must be split there,
    and a polygon in a projection must not cross the edge of that map. ``to_crs`` of data to a map with another
    central meridian gives torn polygons, which this function cannot repair; reproject the original data instead.

    Parameters
    ----------
    data : GeoDataFrame or GeoSeries
        Geometries with a coordinate system. Edges are straight lines in its coordinates.
    crs : any
        The coordinate system of the result, anything :meth:`pyproj.CRS.from_user_input` accepts: longitude and
        latitude, or a projection whose edge is a line of longitude, such as cylindrical, pseudocylindrical (Equal
        Earth, Robinson, Mollweide) and conic ones. The central meridian is read from it.

    Returns
    -------
    GeoDataFrame or GeoSeries
        The type of *data*, in *crs*, with its index and columns.

    Raises
    ------
    ValueError
        If *data* has no coordinate system, the edge of the map of *crs* is not a line of longitude (azimuthal, oblique,
        transverse and polar projections), or a geometry reaches beyond the area that a projection covers.

    Examples
    --------
    >>> from carto_flow.data import load_world
    >>> from carto_flow.geo_utils import reproject
    >>> pacific = reproject(load_world(), "+proj=eqearth +lon_0=150")
    """
    if data.crs is None:
        raise ValueError("the data has no coordinate system; set it with set_crs")
    target = pyproj.CRS.from_user_input(crs)
    if not target.is_geographic and _central_meridian(target) is None:
        raise ValueError(
            f"reproject applies to maps whose edge is a line of longitude, and that of {target.name!r} is not; "
            "use to_crs"
        )
    out = to_map(data, target)
    geometries = np.asarray(out.geometry.values, dtype=object)
    present = ~(shapely.is_missing(geometries) | shapely.is_empty(geometries))
    lost = present & ~np.isfinite(shapely.bounds(geometries)).all(axis=1)
    if lost.any():
        raise ValueError(
            f"rows {out.index[lost].tolist()[:10]!r} reach beyond the area that the projection {target.name!r} covers"
        )
    return out


def to_map(data: Any, crs: Any) -> Any:
    """*data* in *crs*, cut and joined where the edge of its map needs it; ``to_crs`` for other coordinate systems.

    Parameters
    ----------
    data : GeoDataFrame or GeoSeries
        Geometries with a coordinate system. In longitude and latitude, longitudes may continue beyond ±180.
    crs : any
        The coordinate system of the result.
    """
    target = pyproj.CRS.from_user_input(crs)
    plain = data.to_crs(target)
    central = 0.0 if target.is_geographic else _central_meridian(target)
    given = np.asarray(data.geometry.values, dtype=object)
    rows = np.flatnonzero(
        ~(shapely.is_missing(given) | shapely.is_empty(given)) & ~np.isin(shapely.get_type_id(given), (0, 4))
    )
    # a polygon collapsed to a point (a region of value zero) has nothing to cut
    rows = rows[(shapely.length(given[rows]) > 0)]
    if central is None or not len(rows):
        return plain

    source = pyproj.CRS.from_user_input(data.crs)
    lonlat, geographic, seams = _read(data.geometry.iloc[rows], source)
    edge = (central + 360.0) % 360.0 - 180.0  # in [-180, 180)
    if target.is_geographic:
        edge = -180.0
    goal = cast("pyproj.CRS", target.geodetic_crs)
    # longitudes of another datum differ by up to some arc seconds
    margin = _ON_CUT if geographic.equals(goal, ignore_axis_order=True) else _DATUM_MARGIN
    wanted = _needed(lonlat, edge, seams, target.is_geographic, margin)
    if not wanted.any():
        return plain

    cutter = _Cutter(edge, geographic, goal, target, seams)
    out = np.asarray(plain.geometry.values, dtype=object).copy()
    for i in np.flatnonzero(wanted):
        out[rows[i]] = cutter(lonlat[i], out[rows[i]])
    return _with_values(plain, out)


def cut_elsewhere(crs: pyproj.CRS) -> bool:
    """Whether *crs* is a map whose edge is a line of longitude other than 180."""
    if crs.is_geographic:
        return False
    central = _central_meridian(crs)
    return central is not None and central % 360.0 != 0.0


def to_input(data: Any, crs: pyproj.CRS) -> Any:
    """A result in longitude and latitude in *crs*, the coordinate system of the input.

    On a map whose edge is longitude 180, this is ``to_crs``.
    """
    return to_map(data, crs) if cut_elsewhere(crs) else data.to_crs(crs)


def _with_values(data: Any, geometries: NDArray) -> Any:
    """A copy of a GeoDataFrame or GeoSeries with other geometries."""
    series = type(data.geometry)(geometries, index=data.index, crs=data.crs, name=data.geometry.name)
    if not hasattr(data, "set_geometry"):
        return series.rename(data.name)
    out = data.copy()
    out[data.geometry.name] = series
    return out


def _degrees(crs: pyproj.CRS) -> float:
    """Degrees in one unit of the longitude and latitude of *crs*."""
    return float(np.degrees(crs.axis_info[0].unit_conversion_factor))


def _scaled(geometries: Any, factor: float) -> Any:
    return geometries if np.isclose(factor, 1.0) else shapely.transform(geometries, lambda xy: xy * factor)


def _read(series: Any, source: pyproj.CRS) -> tuple[NDArray, pyproj.CRS, list[float]]:
    """The geometries in degrees of longitude and latitude, the coordinate system of those, and the meridians where
    the input may be cut apart.
    """
    geometries = np.asarray(series.values, dtype=object)
    seams = [180.0]
    if source.is_geographic:
        lonlat = np.asarray(_scaled(geometries, _degrees(source)), dtype=object)
        if len(lonlat) and np.nanmax(shapely.bounds(lonlat)[:, 2]) > 180.0 + _ON_CUT:
            seams.append(0.0)  # longitudes from 0 to 360
        return lonlat, source, seams
    geographic = cast("pyproj.CRS", source.geodetic_crs)  # a projection has one
    longest = _LONGEST_EDGE / source.axis_info[0].unit_conversion_factor
    dense = geometries.copy()
    dense[:] = segmentize_exact_array(geometries, longest)
    read = to_lonlat(type(series)(dense, index=series.index, crs=series.crs), densify=None, split=False)
    central = _central_meridian(source)
    if central is not None:
        seams.append((central * 1.0 + 360.0) % 360.0 - 180.0)
    return (
        np.asarray(_scaled(np.asarray(read.values, dtype=object), _degrees(geographic)), dtype=object),
        geographic,
        seams,
    )


def _needed(geometries: NDArray, edge: float, seams: list[float], geographic_target: bool, margin: float) -> NDArray:
    """Which geometries ``to_crs`` would tear or leave cut apart."""
    bounds = shapely.bounds(geometries)
    west, east = bounds[:, 0], bounds[:, 2]
    # the first meridian of the edge that is not west of the geometry
    first = edge + 360.0 * np.ceil((west - edge - margin) / 360.0)
    crosses = (first > west + _ON_CUT) & (first < east - _ON_CUT) if margin == _ON_CUT else first <= east + margin
    if geographic_target:
        crosses |= (west < -180.0 - _ON_CUT) | (east > 180.0 + _ON_CUT)
    # touching the edge: a projection puts longitude 180 itself on the side that its sign says, others on either side
    on_edge = (first <= east + margin) & ~((edge == -180.0) & (west >= -180.0 - _ON_CUT) & (east <= 180.0 + _ON_CUT))
    wanted = crosses | on_edge

    parts, of = shapely.get_parts(geometries, return_index=True)
    if len(parts) == len(geometries):
        return wanted
    part_bounds = shapely.bounds(parts)
    for seam in seams:
        if abs((seam - edge + 180.0) % 360.0 - 180.0) <= _ON_CUT:
            continue  # the new map cuts here too
        starts = np.abs((part_bounds[:, 0] - seam + 180.0) % 360.0 - 180.0) <= _ON_CUT
        ends = np.abs((part_bounds[:, 2] - seam + 180.0) % 360.0 - 180.0) <= _ON_CUT
        for row in np.intersect1d(of[starts], of[ends]):
            east_side, west_side = part_bounds[starts & (of == row)], part_bounds[ends & (of == row)]
            overlap = np.minimum(east_side[:, None, 3], west_side[None, :, 3]) - np.maximum(
                east_side[:, None, 1], west_side[None, :, 1]
            )
            wanted[row] |= bool((overlap > _ON_CUT).any())
    return wanted


class _Cutter:
    """Cuts one geometry in longitude and latitude at the edge of the map and projects it."""

    def __init__(
        self, edge: float, source: pyproj.CRS, goal: pyproj.CRS, target: pyproj.CRS, seams: list[float]
    ) -> None:
        self.edge = edge
        self.seams = seams
        self.geographic_target = target.is_geographic
        # longitude and latitude of the input to those of the new map, where their datums differ
        self.shift = None
        if not source.equals(goal, ignore_axis_order=True):
            self.shift = pyproj.Transformer.from_crs(source, goal, always_xy=True)
        self.source_degrees, self.goal_degrees = _degrees(source), _degrees(goal)
        self.project = None
        if not self.geographic_target:
            self.project = pyproj.Transformer.from_crs(goal, target, always_xy=True)
            self.meters = target.axis_info[0].unit_conversion_factor
        # on the edge of longitude and latitude the two sides are 180 and -180, which are already distinct
        self.inside = 0.0 if edge == -180.0 else _INSIDE

    def __call__(self, geometry: Any, plain: Any) -> Any:
        """*geometry* in the coordinates of the new map; *plain* (from ``to_crs``) if it has no polygons or lines."""
        dimension = shapely.get_dimensions(geometry)
        if geometry.geom_type == "GeometryCollection":
            members = [self(member, member) for member in shapely.get_parts(geometry)]
            return shapely.geometrycollections(members)
        if dimension == 2 and not shapely.is_valid(geometry):
            geometry = shapely.make_valid(geometry, method="structure", keep_collapsed=False)
        geometry = self._matched(geometry)
        if self.shift is not None:
            geometry = shapely.transform(geometry, self._shifted)

        pieces: list = []
        around: list = []  # whether a piece is of a part that goes around the earth
        for part in shapely.get_parts(shapely.get_parts(geometry)):
            strips = self._strips(part, dimension)
            west, _, east, _ = part.bounds
            pieces += strips
            around += [east - west >= 360.0 - _ON_CUT] * len(strips)
        if not pieces:
            return plain
        pieces = self._joined(pieces, dimension, around)
        projected = [self._projected(piece, dimension) for piece in pieces]
        if len(projected) == 1 and not plain.geom_type.startswith("Multi"):
            return projected[0]
        return MultiPolygon(projected) if dimension == 2 else MultiLineString(projected)

    def _shifted(self, xy: NDArray) -> NDArray:
        """Longitude and latitude in the datum of the new map, on the same turn of the earth as given."""
        assert self.shift is not None  # noqa: S101
        lon, lat = self.shift.transform(xy[:, 0] / self.source_degrees, xy[:, 1] / self.source_degrees)
        lon, lat = np.asarray(lon) * self.goal_degrees, np.asarray(lat) * self.goal_degrees
        lon = lon + 360.0 * np.round((xy[:, 0] - lon) / 360.0)
        return np.column_stack([lon, lat])

    def _matched(self, geometry: Any) -> Any:
        """*geometry* with vertices near a cut put on it, and edges along a cut of the input given the latitudes of the
        vertices on the other side, so that both sides still meet after a change of datum.
        """
        xy = shapely.get_coordinates(geometry)
        latitudes = []
        for seam in self.seams:
            on = np.abs((xy[:, 0] - seam + 180.0) % 360.0 - 180.0) <= _ON_CUT
            values = np.sort(xy[on, 1])
            latitudes.append(values[np.diff(values, prepend=-np.inf) > _ON_CUT])

        def ring(xy: NDArray) -> NDArray:
            out = xy.copy()
            for meridian in (self.edge, *self.seams):
                turns = meridian + 360.0 * np.round((out[:, 0] - meridian) / 360.0)
                near = np.abs(out[:, 0] - turns) <= _ON_CUT
                out[near, 0] = turns[near]
            for seam, values in zip(self.seams, latitudes, strict=True):
                on = np.abs((out[:, 0] - seam + 180.0) % 360.0 - 180.0) <= _ON_CUT
                positions: list = []
                added: list = []
                for k in np.flatnonzero(on[:-1] & on[1:] & (out[:-1, 0] == out[1:, 0])):
                    low, high = sorted((out[k, 1], out[k + 1, 1]))
                    between = values[(values > low + _ON_CUT) & (values < high - _ON_CUT)]
                    if out[k, 1] > out[k + 1, 1]:
                        between = between[::-1]
                    positions += [k + 1] * len(between)
                    added += [(out[k, 0], latitude) for latitude in between]
                if added:
                    out = np.insert(out, positions, added, axis=0)
            return out

        return _rebuilt(geometry, ring)

    def _strips(self, part: Any, dimension: int) -> list:
        """The pieces of a polygon or line between the meridians of the edge, each moved into the turn of the map."""
        west, south, east, north = part.bounds
        first = int(np.floor((west - self.edge + _ON_CUT) / 360.0))
        last = int(np.ceil((east - self.edge - _ON_CUT) / 360.0)) - 1
        if last <= first:  # within one turn
            return [shapely.transform(part, lambda xy: xy - [360.0 * first, 0.0])]
        meridians = self.edge + 360.0 * np.arange(first + 1, last + 1)

        def ring(xy: NDArray) -> NDArray:
            positions: list = []
            added: list = []
            for k in range(len(xy) - 1):
                (x0, y0), (x1, y1) = xy[k], xy[k + 1]
                crossed = meridians[(meridians > min(x0, x1)) & (meridians < max(x0, x1))]
                if not len(crossed):
                    continue
                # from the same end in both directions, so that neighbors get the same point
                (xa, ya), (xb, yb) = sorted([(x0, y0), (x1, y1)])
                at = ya + (yb - ya) * (crossed - xa) / (xb - xa)
                order = slice(None) if x1 > x0 else slice(None, None, -1)
                positions += [k + 1] * len(crossed)
                added += list(np.column_stack([crossed, at])[order])
            return np.insert(xy, positions, added, axis=0) if added else xy

        part = _rebuilt(part, ring)
        pieces = []
        for turn in range(first, last + 1):
            left = self.edge + 360.0 * turn
            found = shapely.intersection(part, shapely.box(left, south - 1.0, left + 360.0, north + 1.0))
            found = shapely.get_parts(shapely.get_parts(found))
            # intersection leaves points and lines where a polygon only touches the edge
            found = found[(shapely.get_dimensions(found) == dimension) & ~shapely.is_empty(found)]
            pieces += [shapely.transform(p, lambda xy, t=turn: xy - [360.0 * t, 0.0]) for p in found]
        return pieces

    def _joined(self, pieces: list, dimension: int, around: list) -> list:
        """The pieces with those that meet at a cut of the input made one.

        A polygon around the earth, as around a pole, is closed along a meridian that may be any.
        """
        if len(pieces) < 2:
            return pieces
        touching = np.array(around, dtype=bool)
        for seam in self.seams:
            at = self.edge + (seam - self.edge) % 360.0
            if not self.edge + _ON_CUT < at < self.edge + 360.0 - _ON_CUT:
                continue
            for i, piece in enumerate(pieces):
                xy = shapely.get_coordinates(piece)
                near = np.abs(xy[:, 0] - at) <= _ON_CUT
                if self.shift is not None:  # no longer a meridian; the vertices of both sides are the same
                    near = np.abs(xy[:, 0] - at) <= 0.1
                if near.any():
                    touching[i] = True
        if touching.sum() < 2:
            return pieces
        chosen = np.array([p for p, t in zip(pieces, touching, strict=True) if t], dtype=object)
        # both sides of a cut have the same coordinates up to rounding
        decimals = 8 if self.shift is not None else 9
        if self.shift is not None or any(around):
            chosen = shapely.transform(chosen, lambda xy: np.round(xy, decimals))
        if dimension == 2:
            joined = shapely.get_parts(shapely.union_all(chosen))
        else:
            joined = shapely.get_parts(shapely.line_merge(shapely.multilinestrings(chosen)))
        return [p for p, t in zip(pieces, touching, strict=True) if not t] + list(joined)

    def _projected(self, piece: Any, dimension: int) -> Any:
        """A polygon or line within the turn of the map, in the coordinates of the new map."""
        left, right = self.edge + self.inside, self.edge + 360.0 - self.inside
        limits = np.array([left, right])

        def ring(xy: NDArray) -> NDArray:
            out = xy.copy()
            out[:, 0] = np.clip(out[:, 0], left, right)
            if self.project is None:
                return out
            start, end = out[:-1], out[1:]
            along_edge = (start[:, 0] == end[:, 0]) & np.isin(start[:, 0], limits)
            along_pole = (np.abs(start[:, 1]) >= 90.0 - _ON_CUT) & (np.abs(end[:, 1]) >= 90.0 - _ON_CUT)
            positions: list = []
            added: list = []
            for k in np.flatnonzero(along_edge | along_pole):
                points = self._along(out[k], out[k + 1], bool(along_pole[k]))
                positions += [k + 1] * len(points)
                added += list(points)
            return np.insert(out, positions, added, axis=0) if added else out

        piece = _rebuilt(piece, ring)

        def project(xy: NDArray) -> NDArray:
            if self.project is None:
                return xy / self.goal_degrees
            xy = xy / self.goal_degrees
            return np.column_stack(self.project.transform(xy[:, 0], xy[:, 1]))

        out = shapely.transform(piece, project)
        return shapely.orient_polygons(out) if dimension == 2 else out

    def _along(self, start: NDArray, end: NDArray, pole: bool) -> NDArray:
        """The points added on an edge that runs along the edge of the map or along a pole."""
        assert self.project is not None  # noqa: S101

        def between(step: float) -> NDArray:
            count = max(int(np.ceil(np.abs(end - start).max() / step)), 1)
            return start + (end - start) * (np.arange(1, count) / count)[:, None]

        fine = between(_EDGE_STEP)
        if not len(fine):
            return fine
        xy = np.vstack([start, fine, end]) / self.goal_degrees
        x, y = (np.asarray(v) * self.meters for v in self.project.transform(xy[:, 0], xy[:, 1]))
        chord = np.array([x[-1] - x[0], y[-1] - y[0]])
        length = np.hypot(*chord)
        offset = np.column_stack([x - x[0], y - y[0]])
        if length > _STRAIGHT:
            distance = np.abs(offset[:, 0] * chord[1] - offset[:, 1] * chord[0]) / length
        else:
            distance = np.hypot(*offset.T)
        if np.nanmax(distance) > _STRAIGHT:
            return fine
        return between(_POLE_STEP) if pole and length > _STRAIGHT else fine[:0]


def _rebuilt(geometry: Any, function: Any) -> Any:
    """A polygon, line or multi-part geometry with *function* applied to the coordinates of every ring and line."""
    if geometry is None or geometry.is_empty:
        return geometry
    if geometry.geom_type == "Polygon":
        rings = [function(shapely.get_coordinates(ring)) for ring in (geometry.exterior, *geometry.interiors)]
        return shapely.Polygon(rings[0], rings[1:])
    if geometry.geom_type in ("LineString", "LinearRing"):
        return type(geometry)(function(shapely.get_coordinates(geometry)))
    return type(geometry)([_rebuilt(part, function) for part in geometry.geoms])

"""
Compaction of data that covers the earth (``compact_coverage(..., projection="sphere")``).

The input is a map of the sphere (:mod:`carto_flow._map`). Each landmass, the polygons that share points, is compacted
in its own Lambert azimuthal equal-area projection centered on it: a view of the map in which the planar method
computes. The coasts of the other landmasses are fixed obstacles in that view (:mod:`.obstacles`), so that the
landmasses do not move onto each other. The positions are put back on the sphere, in a new map.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pyproj
import shapely
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .._map import Map, read_polygons, sphere
from .._map.join import join
from ..geo_utils.local import _inverse
from .engine import compact, part_floor
from .merge import Contact
from .obstacles import Obstacles
from .removal import PartLimit

# Landmasses closer than this many mesh spacings are obstacles for each other. A compaction moves land inward, so a
# landmass that starts farther away is not reached.
_REACH = 5.0
# Distance in meters within which neighbors that do not share a point are joined.
_JOIN = 1.0


def _landmasses(map_: Map) -> NDArray:
    """A label per polygon; polygons that share a point are one landmass."""
    n = len(map_.polygon_region)
    polygon = np.repeat(map_.ring_polygon, np.diff(map_.ring_offsets))
    graph = coo_matrix((np.ones(len(polygon)), (polygon, n + map_.ring_vertices)), shape=(n + len(map_.points),) * 2)
    label = connected_components(graph, directed=False)[1][:n]
    return np.unique(label, return_inverse=True)[1].ravel()


def _center(map_: Map, rings: NDArray) -> tuple[float, float]:
    """Longitude and latitude of the center of mass of the area inside the rings *rings* (a mask), as a direction."""
    count = np.diff(map_.ring_offsets)
    following = np.arange(1, len(map_.ring_vertices) + 1)
    following[map_.ring_offsets[1:][count > 0] - 1] = map_.ring_offsets[:-1][count > 0]
    mine = np.repeat(rings, count)
    a = map_.points[map_.ring_vertices[mine]]
    b = map_.points[map_.ring_vertices[following[mine]]]
    normal = np.cross(a, b)
    sine = np.linalg.norm(normal, axis=1)
    angle = np.arctan2(sine, np.einsum("ij,ij->i", a, b))
    moment = (normal * (angle / np.maximum(sine, 1e-30))[:, None]).sum(axis=0)
    if not np.linalg.norm(moment) > 0:
        moment = a.sum(axis=0)
    lon, lat = sphere.to_lonlat((moment / np.linalg.norm(moment))[None])[0]
    return float(lon), float(lat)


def _polygonal(geometry: Any) -> list:
    """The polygons with an area of a geometry, made valid."""
    if not geometry.is_valid:
        geometry = shapely.make_valid(geometry)
    parts = shapely.get_parts(shapely.get_parts(geometry))
    return [p for p in parts if p.geom_type == "Polygon" and p.area > 0]


def _plane_polygons(rings: list[NDArray]) -> list:
    """The polygons of the rings of one polygon of the map in a view: counterclockwise outlines, clockwise holes."""
    rings = [r for r in rings if len(r) > 2]
    if not rings:
        return []
    outline = shapely.is_ccw(np.array([shapely.LinearRing(r) for r in rings], dtype=object))
    outlines = [r for r, ccw in zip(rings, outline, strict=True) if ccw]
    holes = [r for r, ccw in zip(rings, outline, strict=True) if not ccw]
    if len(outlines) == 1:
        return _polygonal(shapely.Polygon(outlines[0], holes))
    shells = [shapely.Polygon(r) for r in outlines]
    inside: list[list[NDArray]] = [[] for _ in outlines]
    for hole in holes:
        probe = shapely.point_on_surface(shapely.make_valid(shapely.Polygon(hole)))
        around = [i for i, shell in enumerate(shells) if shell.intersects(probe)]
        if around:
            inside[min(around, key=lambda i: shells[i].area)].append(hole)
    return [p for r, own in zip(outlines, inside, strict=True) for p in _polygonal(shapely.Polygon(r, own))]


def _join_maps(maps: list[tuple[Map, NDArray, NDArray]], n_regions: int) -> Map:
    """One map of the sphere from maps in views, each with its points on the sphere and the region of each polygon."""
    points = np.vstack([unit for _, unit, _ in maps])
    point_start = np.cumsum([0] + [len(unit) for _, unit, _ in maps])
    polygon_start = np.cumsum([0] + [len(rows) for _, _, rows in maps])
    ring_vertices = np.concatenate([m.ring_vertices + point_start[i] for i, (m, _, _) in enumerate(maps)])
    sizes = np.concatenate([np.diff(m.ring_offsets) for m, _, _ in maps])
    ring_polygon = np.concatenate([m.ring_polygon + polygon_start[i] for i, (m, _, _) in enumerate(maps)])
    none = np.full(len(points), -1)
    return Map(
        surface=sphere,
        points=points,
        ring_vertices=ring_vertices,
        ring_offsets=np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64),
        ring_polygon=ring_polygon,
        polygon_region=np.concatenate([rows for _, _, rows in maps]),
        n_regions=n_regions,
        added_from=none,
        added_to=none,
        added_at=np.zeros(len(points)),
        everywhere=np.zeros(n_regions, dtype=bool),
    )


def _join_touching(map_: Map, label: NDArray, small: NDArray, widths: NDArray, ellipsoid: str) -> NDArray:
    """The labels of :func:`_landmasses`, with those made one that hold parts of one region which touch: closer than
    the contact width ``widths`` of the region, measured in an equal-area projection centered on the region. Polygons
    marked ``small``, which are left as they are on their own, are made one only where a chain of such contacts reaches
    other land."""
    region = map_.polygon_region
    ring_points = np.split(map_.ring_vertices, map_.ring_offsets[1:-1])
    ring_region = region[map_.ring_polygon]
    lonlat = sphere.to_lonlat(map_.points)
    links = []
    for row in np.unique(region):
        if len(np.unique(label[region == row])) < 2:
            continue
        rings = np.flatnonzero((ring_region == row) & (np.diff(map_.ring_offsets) > 2))
        if not len(rings):
            continue
        center = _center(map_, ring_region == row)
        projection = pyproj.Proj(f"+proj=laea +lon_0={center[0]!r} +lat_0={center[1]!r} {ellipsoid}")
        of_polygon: dict[int, list] = {}
        for r in rings:
            xy = np.column_stack(projection(*np.resize(lonlat[ring_points[r]], (len(ring_points[r]), 2)).T))
            of_polygon.setdefault(int(map_.ring_polygon[r]), []).append(xy)
        polygons, names, alone = [], [], []
        for polygon, coordinates in of_polygon.items():
            found = _plane_polygons(coordinates)
            polygons += found
            names += [label[polygon]] * len(found)
            alone += [bool(small[polygon])] * len(found)
        parts = np.array(polygons, dtype=object)
        i, j = shapely.STRtree(parts).query(parts, predicate="dwithin", distance=widths[row])
        links += [(names[a], names[b]) for a, b in zip(i, j, strict=True) if names[a] != names[b]]
    if not links:
        return label
    n = int(label.max()) + 1
    i, j = np.array(links).T
    joined = connected_components(coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)), directed=False)[1]
    # small detached parts alone stay as they are: a group of them needs other land to be compacted with
    land = np.zeros(n, bool)
    land[joined[label[~small]]] = True
    return np.unique(np.where(land[joined[label]], joined[label], n + label), return_inverse=True)[1].ravel()


class _Land:
    """The coasts of one landmass on the sphere, as obstacles for the others."""

    def __init__(self, projection: pyproj.Proj, geometries: NDArray):
        inverse = _inverse(projection)
        self.polygons = [
            [sphere.from_lonlat(inverse(shapely.get_coordinates(ring))) for ring in [p.exterior, *p.interiors]]
            for p in shapely.get_parts(geometries)
        ]
        outlines = np.vstack([rings[0] for rings in self.polygons])
        direction = outlines.sum(axis=0)
        self.center = direction / np.linalg.norm(direction)
        # the angle of the smallest cap around the center that holds the landmass
        self.angle = float(np.arccos(np.clip(outlines @ self.center, -1.0, 1.0)).max())

    def near(self, other: _Land, distance: float) -> bool:
        """Whether the caps of the two landmasses come within *distance* meters of each other."""
        between = np.arccos(np.clip(self.center @ other.center, -1.0, 1.0))
        return bool(between <= self.angle + other.angle + distance / sphere.RADIUS)

    def seen_in(self, projection: pyproj.Proj) -> list:
        """The polygons in the plane of *projection*."""
        # all rings in one projection call, which is much faster than one call per ring
        rings = [ring for polygon in self.polygons for ring in polygon]
        lonlat = sphere.to_lonlat(np.vstack(rings))
        xy = np.column_stack(projection(lonlat[:, 0], lonlat[:, 1]))
        flat = iter(np.split(xy, np.cumsum([len(ring) for ring in rings])[:-1]))
        out = []
        for polygon in self.polygons:
            outline, *holes = [next(flat) for _ in polygon]
            out += _polygonal(shapely.Polygon(outline, holes))
        return out


def compact_landmasses(
    map_: Map,
    index: Any,
    ellipsoid: str,
    values: NDArray | None,
    parameters: tuple[float, float, float, float, bool, float],
    merge: Contact | None = None,
    limit: PartLimit | None = None,
) -> tuple[Map, NDArray, NDArray, list[int], int]:
    """Compact a map of the sphere, landmass by landmass.

    Parameters
    ----------
    map_ : carto_flow._map.Map
        A map of the sphere.
    index : pandas.Index
        The row of every region, for error messages.
    ellipsoid : str
        The ellipsoid of the input, as PROJ parameters.
    values : array or None
        What the areas are made proportional to; None keeps every area.
    parameters : tuple
        Strength, coast weight, cost of a shared border, release, whether land connections may be split, coast floor.
    merge : Contact, optional
        The distance in meters at which parts of one region merge; None for no merging. Landmasses with such parts are
        compacted together.
    limit : PartLimit, optional
        The area in square meters below which a detached part is removed; None for removing nothing. On the
        landmasses that are compacted together, each region keeps its largest part there.

    Returns
    -------
    map_ : carto_flow._map.Map
        The compacted map, with new points and borders.
    wanted : array
        Target area of every region in square meters.
    errors : array
        Relative deviation of every region from its target area.
    blocked : list of int
        Regions at the boundaries that lie so close together that they stopped the compaction of their landmass.
    extra_parts : int
        Meshed parts beyond one per region and landmass group.
    """
    map_ = join(map_, _JOIN / sphere.RADIUS)
    n = map_.n_regions
    label = _landmasses(map_)
    region = map_.polygon_region
    ring_label = label[map_.ring_polygon]
    # the area on the left of the rings of a polygon, between none and the whole sphere
    ring_area = sphere.ring_areas(map_.points, map_.ring_vertices, map_.ring_offsets)[0]
    sizes = np.mod(np.bincount(map_.ring_polygon, ring_area, len(region)), 4.0 * np.pi)
    large = np.flatnonzero(np.bincount(label, sizes) > 2.0 * np.pi)
    if len(large) or map_.everywhere.any():
        rows = np.unique(region[label == large[0]]) if len(large) else np.flatnonzero(map_.everywhere)
        raise ValueError(
            f"projection='sphere': the touching regions of rows {index[rows].tolist()[:10]!r} cover more than half of "
            "the earth, which no projection centered on them can hold. Project the data first, for example with "
            "gdf.to_crs(equal_area_crs()), and compact it in that plane."
        )
    lonlat = sphere.to_lonlat(map_.points)
    square_meters = sizes * sphere.RADIUS**2
    total = np.bincount(region, square_meters, minlength=n)
    goal = total if values is None else values / values.sum() * total.sum()
    floor_area = part_floor(parameters[3], goal)
    min_areas = None if limit is None else limit.areas(goal)
    largest = np.zeros(n)  # area of the largest polygon of every region
    np.maximum.at(largest, region, square_meters)
    if merge is not None:
        widths = merge.widths(goal)
        small = (np.bincount(label)[label] == 1) & (square_meters < floor_area) & (square_meters < largest[region])
        label = _join_touching(map_, label, small, widths, ellipsoid)
        ring_label = label[map_.ring_polygon]

    # the view of every landmass; a piece is what one region has on one landmass
    pieces: list[tuple[int, Any]] = []  # region, geometry
    groups: list[tuple[pyproj.Proj, list[int]]] = []
    ring_points = np.split(map_.ring_vertices, map_.ring_offsets[1:-1])
    for landmass in range(label.max() + 1):
        # a ring that joining has collapsed has no area
        rings = np.flatnonzero((ring_label == landmass) & (np.diff(map_.ring_offsets) > 2))
        if not len(rings):
            continue
        center = _center(map_, np.isin(np.arange(len(ring_label)), rings))
        projection = pyproj.Proj(f"+proj=laea +lon_0={center[0]!r} +lat_0={center[1]!r} {ellipsoid}")
        used = np.unique(np.concatenate([ring_points[r] for r in rings]))
        xy = np.zeros((len(map_.points), 2))
        x, y = projection(*np.resize(lonlat[used], (max(len(used), 2), 2)).T)
        xy[used] = np.column_stack([x, y])[: len(used)]
        of_polygon: dict[int, list] = {}
        for r in rings:
            of_polygon.setdefault(int(map_.ring_polygon[r]), []).append(xy[ring_points[r]])
        own: dict[int, list] = {}
        for polygon, coordinates in of_polygon.items():
            own.setdefault(int(region[polygon]), []).extend(_plane_polygons(coordinates))
        group = []
        for row, parts in sorted(own.items()):
            if parts:
                group.append(len(pieces))
                pieces.append((row, shapely.multipolygons(parts) if len(parts) > 1 else parts[0]))
        if group:
            groups.append((projection, group))

    areas = np.array([piece[1].area for piece in pieces])
    rows = np.array([piece[0] for piece in pieces])
    of_region = np.bincount(rows, weights=areas, minlength=n)
    wanted = of_region if values is None else values / values.sum() * of_region.sum()
    # a polygon that is a landmass of its own, and not the largest of its region, is removed if it is below the limit,
    # and left as it is if it is below the floor
    results = np.array([piece[1] for piece in pieces], dtype=object)
    greatest = np.zeros(n)
    for row, geometry in pieces:
        greatest[row] = max(greatest[row], shapely.area(shapely.get_parts(geometry)).max())
    lone = np.zeros(len(pieces), bool)
    for _, group in groups:
        first = pieces[group[0]][1]
        lone[group[0]] = len(group) == 1 and first.geom_type == "Polygon" and first.area < greatest[rows[group[0]]]
    gone = lone & (areas < min_areas[rows]) if min_areas is not None else np.zeros(len(pieces), bool)
    fixed = lone & ~gone & (areas < floor_area) if values is None else np.zeros(len(pieces), bool)
    results[gone] = shapely.Polygon()
    groups = [(projection, group) for projection, group in groups if not gone[group[0]]]
    # the area that a region loses goes to its other pieces that are compacted
    taken = np.bincount(rows[fixed], areas[fixed], minlength=n)
    movable = np.bincount(rows[~gone & ~fixed], areas[~gone & ~fixed], minlength=n)
    targets = areas * ((wanted - taken) / np.where(movable > 0, movable, 1.0))[rows]
    if min_areas is None:
        targets = areas * wanted[rows] / of_region[rows]

    # the landmasses one after the other, the largest first; each sees the coasts of the others where they are then
    land = [_Land(projection, results[group]) for projection, group in groups]
    blocked: set[int] = set()
    extra_parts = 0
    for k in np.argsort([-areas[group].sum() for _, group in groups], kind="stable"):
        projection, group = groups[k]
        if fixed[group[0]]:
            continue
        spacing = np.sqrt(of_region[np.unique(rows[group])].mean()) / 20
        near = [other for j, other in enumerate(land) if j != k and land[k].near(other, _REACH * spacing)]
        polygons = [p for other in near for p in other.seen_in(projection)]
        obstacles = Obstacles(polygons, spacing) if polygons else None
        compacted = compact(
            read_polygons(results[group]),
            targets[group],
            *parameters,
            obstacles=obstacles,
            merge=merge,
            floor_area=floor_area,
            min_areas=None if min_areas is None else min_areas[rows[group]],
            start_areas=None if values is None else areas[group],
        )
        extra_parts += compacted.extra_parts
        results[group] = compacted.geometries
        blocked.update(int(rows[group[r]]) for r in compacted.blocked)
        land[k] = _Land(projection, results[group])

    errors = np.abs(np.bincount(rows, weights=shapely.area(results), minlength=n) / wanted - 1)
    maps = []
    for projection, group in groups:
        view_map = read_polygons(results[group])
        unit = sphere.from_lonlat(_inverse(projection)(view_map.points))
        maps.append((view_map, unit, rows[group][view_map.polygon_region]))
    return _join_maps(maps, n), wanted, errors, sorted(blocked), extra_parts

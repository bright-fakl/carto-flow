"""Point input for the symbol layouts.

Point input is a step of its own, independent of the layouts. :func:`build_point_input` turns the points and the
boundary into a :class:`PointInput`: the positions (the points), the neighbor pairs (a graph of the points limited by
the boundary), the area the symbols cover (the area of the boundary) and a function that makes the polygons a layout
may need. A layout that reads polygons says so with its ``needs_point_polygons`` attribute; the kinds of polygon are
the functions of :data:`SHAPE_STRATEGIES`, which all have the signature ``(positions, radii, boundary) -> polygons``.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import shapely
from numpy.typing import NDArray

if TYPE_CHECKING:
    import geopandas as gpd

    from .base import Layout


@dataclass(frozen=True)
class PointInput:
    """Points and their boundary, prepared for the layouts.

    Attributes
    ----------
    positions : NDArray[np.floating]
        The points, shape (n, 2).
    adjacency : NDArray[np.floating]
        Neighbor pairs of the points, shape (n, n), binary and symmetric.
    total_area : float
        The area the symbols together cover: the area of the boundary.
    bounds : tuple[float, float, float, float]
        Extent of the boundary.
    boundary : shapely.Geometry
        The boundary.
    shapes : str or None
        Name of the kind of polygon in :data:`SHAPE_STRATEGIES` that is made for the points; None makes none.
    """

    positions: NDArray[np.floating]
    adjacency: NDArray[np.floating]
    total_area: float
    bounds: tuple[float, float, float, float]
    boundary: shapely.Geometry
    shapes: str | None = None

    def make_shapes(self, radii: NDArray[np.floating]) -> list | None:
        """Polygons of the points for the region *radii* (radius of the disk that has the area of a region), or None."""
        return None if self.shapes is None else SHAPE_STRATEGIES[self.shapes](self.positions, radii, self.boundary)


def is_point_input(gdf: gpd.GeoDataFrame) -> bool:
    """Whether the geometries of *gdf* are points. Raises for a mix of points and other geometries."""
    kinds = shapely.get_type_id(np.asarray(gdf.geometry.values, dtype=object))
    points = kinds == shapely.GeometryType.POINT
    if not points.any():
        return False
    if not points.all():
        raise ValueError(
            f"The input mixes {int(points.sum())} point(s) with {int((~points).sum())} other geometries; "
            "pass either points with a boundary, or polygons."
        )
    return True


def boundary_frame(boundary: Any, crs: Any) -> gpd.GeoDataFrame:
    """The *boundary* argument as a one-row GeoDataFrame in *crs*."""
    import geopandas as gpd_mod

    if isinstance(boundary, gpd_mod.GeoDataFrame):
        boundary = boundary.geometry
    if isinstance(boundary, gpd_mod.GeoSeries):
        if (boundary.crs is None) != (crs is None):
            raise ValueError("boundary and the points must both have a coordinate system, or neither")
        if crs is not None:
            boundary = boundary.to_crs(crs)
        geometry = shapely.union_all(np.asarray(boundary.values, dtype=object))
    else:
        geometry = boundary
    if not isinstance(geometry, shapely.Geometry) or geometry.geom_type not in ("Polygon", "MultiPolygon"):
        kind = getattr(geometry, "geom_type", type(geometry).__name__)
        raise ValueError(f"boundary must be a polygon or multipolygon, got {kind}")
    geometry = shapely.make_valid(geometry)
    if not geometry.area > 0:
        raise ValueError("boundary has no area")
    return gpd_mod.GeoDataFrame(geometry=[geometry], crs=crs)


def points_inside(points: NDArray[np.floating], boundary: shapely.Geometry) -> NDArray[np.bool_]:
    """Which of *points* lie in *boundary* or on its outline. Warns for the others, which are ignored."""
    inside = np.asarray(shapely.intersects_xy(boundary, points[:, 0], points[:, 1]), dtype=bool)
    if not inside.any():
        raise ValueError(f"None of the {len(points)} points lies inside the boundary")
    if not inside.all():
        warnings.warn(
            f"Ignoring {int((~inside).sum())} of {len(points)} points that lie outside the boundary",
            UserWarning,
            stacklevel=5,
        )
    return inside


def point_cells(points: NDArray[np.floating], boundary: shapely.Geometry) -> list:
    """The part of *boundary* that is closest to each of *points*, in the order of the points.

    The points lie in the boundary (see :func:`points_inside`). Points at the same location get neighboring cells.
    """
    n = len(points)
    minx, miny, maxx, maxy = boundary.bounds
    extent = max(maxx - minx, maxy - miny)
    eps = 1e-6 * extent

    seeds = np.array(points, dtype=float)

    # Coincident seeds have no Voronoi cells of their own: spread each repeat on a small spiral.
    _, inverse = np.unique(np.round(seeds / eps), axis=0, return_inverse=True)
    inverse = np.asarray(inverse).ravel()
    seen: dict[int, int] = {}
    for i, key in enumerate(inverse.tolist()):
        k = seen.get(key, 0)
        seen[key] = k + 1
        if k:
            angle = 2.399963229728653 * k
            seeds[i] += 4 * eps * np.sqrt(k) * np.array([np.cos(angle), np.sin(angle)])

    if n == 1:
        return [boundary]
    cells = shapely.get_parts(shapely.voronoi_polygons(shapely.multipoints(seeds), extend_to=boundary, ordered=True))
    clipped = shapely.make_valid(shapely.intersection(cells, boundary))
    out = []
    for cell in clipped:
        parts = [p for p in shapely.get_parts(cell) if p.geom_type == "Polygon" and p.area > 0]
        out.append(shapely.union_all(parts))
    return out


def neighbor_graph(positions: NDArray[np.floating], boundary: shapely.Geometry) -> NDArray[np.floating]:
    """Neighbor pairs of *positions*: the Gabriel graph, limited to edges that lie in *boundary*.

    Two points are neighbors when the disk that has the segment between them as its diameter contains no other point.
    The graph is a subgraph of the Delaunay triangulation. Points at the same location are neighbors of each other
    and of the neighbors of the first of them. Returns a symmetric 0/1 matrix.
    """
    from ...geo_utils.gabriel import gabriel_pairs

    n = len(positions)
    adjacency: NDArray[np.float64] = np.zeros((n, n))
    if n < 2:
        return adjacency
    # Representative of every location, the others are linked to it afterwards
    _, first, inverse = np.unique(np.round(positions, 12), axis=0, return_index=True, return_inverse=True)
    inverse = np.asarray(inverse).ravel()
    sites = positions[first]
    edges = gabriel_pairs(sites)
    if edges:
        pairs = np.array(sorted(edges))
        lines = shapely.linestrings(np.stack([sites[pairs[:, 0]], sites[pairs[:, 1]]], axis=1))
        inside = np.asarray(shapely.covers(boundary, lines), dtype=bool)
        site_adj = np.zeros((len(sites), len(sites)))
        site_adj[pairs[inside, 0], pairs[inside, 1]] = 1.0
        site_adj += site_adj.T
        adjacency = site_adj[np.ix_(inverse, inverse)]
    # Points at one location: neighbors of each other (the matrix above holds their shared edges already)
    same = inverse[:, None] == inverse[None, :]
    adjacency[same] = 1.0
    np.fill_diagonal(adjacency, 0.0)
    return adjacency


def disk_shapes(positions: NDArray[np.floating], radii: NDArray[np.floating], boundary: shapely.Geometry) -> list:
    """A disk of the given radius around each position; its centroid is the position."""
    minx, miny, maxx, maxy = boundary.bounds
    floor = 1e-6 * max(maxx - minx, maxy - miny)  # a symbol without size still has a region
    return list(
        shapely.buffer(shapely.points(positions), np.maximum(np.asarray(radii, dtype=float), floor), quad_segs=16)
    )


def cell_shapes(positions: NDArray[np.floating], radii: NDArray[np.floating], boundary: shapely.Geometry) -> list:
    """The part of *boundary* that is closer to each position than to any other, whatever the radii."""
    return point_cells(positions, boundary)


# Kinds of polygon for the points. Each takes ``(positions, radii, boundary)`` and returns one polygon per position. A
# new kind is added here and is then a value of ``point_shapes`` for every layout that needs polygons. The first is the
# default.
SHAPE_STRATEGIES: dict[str, Callable[..., list]] = {
    "cell": cell_shapes,
    "disk": disk_shapes,
}


def resolve_point_shapes(layout: Layout, option: str | None) -> str | None:
    """The kind of polygon to make for *layout*: None if it needs none, else *option* or the default kind.

    Raises ``ValueError`` for an *option* that is not a kind, and for an *option* with a layout that needs no polygons.
    """
    if not layout.needs_point_polygons:
        if option is not None:
            raise ValueError(
                f"point_shapes={option!r} has no effect: {type(layout).__name__} uses the positions and neighbors "
                "of the points only"
            )
        return None
    name = next(iter(SHAPE_STRATEGIES)) if option is None else option
    if name not in SHAPE_STRATEGIES:
        raise ValueError(f"Unknown point_shapes {name!r}; use one of: " + ", ".join(map(repr, SHAPE_STRATEGIES)))
    return name


def point_rows(
    gdf: gpd.GeoDataFrame, size: str | None, outline: shapely.Geometry
) -> tuple[NDArray[np.floating], NDArray[np.bool_]]:
    """Coordinates of the points of *gdf* and the rows to use: inside *outline* and, with *size*, with a value.

    Warns about the rows that are left out.
    """
    xy = shapely.get_coordinates(np.asarray(gdf.geometry.values, dtype=object))
    keep = points_inside(xy, outline)
    if size is not None and size in gdf:
        missing = keep & gdf[size].isna().to_numpy()
        if missing.any():
            warnings.warn(f"Skipping {int(missing.sum())} rows with null values", UserWarning, stacklevel=5)
            keep &= ~missing
    return xy, keep


def build_point_input(
    positions: NDArray[np.floating], boundary: shapely.Geometry, shapes: str | None = None
) -> PointInput:
    """The :class:`PointInput` of *positions*, which lie in *boundary*."""
    if shapes is not None and shapes not in SHAPE_STRATEGIES:
        raise ValueError(f"Unknown point_shapes {shapes!r}; use one of: " + ", ".join(map(repr, SHAPE_STRATEGIES)))
    positions = np.asarray(positions, dtype=float)
    return PointInput(
        positions=positions,
        adjacency=neighbor_graph(positions, boundary),
        total_area=float(boundary.area),
        bounds=tuple(float(v) for v in boundary.bounds),  # type: ignore[arg-type]
        boundary=boundary,
        shapes=shapes,
    )

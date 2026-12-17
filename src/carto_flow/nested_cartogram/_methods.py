"""Runners of the cartogram types of a nested cartogram.

A group runner places the groups and carries the members into their new shapes. A member runner computes the members,
inside the shape of each group or, for a cartogram type that has one scale for the whole map, once for all of them.
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from typing import Any

import geopandas as gpd
import numpy as np
import shapely

from ..geo_utils import densify_coverage
from .steps import Level

GROUP_METHODS = ("voronoi", "circles", "tiles", "flow")
MEMBER_METHODS = ("voronoi", "circles", "tiles", "noncontiguous", "flow")

# Cartogram types whose regions get an area in proportion to their share of the parent
AREA_METHODS = frozenset({"voronoi", "flow"})
# Cartogram types whose output is polygons that tile the plane, so that compaction applies
CONTIGUOUS_METHODS = frozenset({"voronoi", "flow"})
# Member types that are computed once for all members, at one scale for the whole map
MAP_WIDE_METHODS = frozenset({"circles", "noncontiguous"})
# Member types whose regions do not stay inside the shape of their group
FREE_OUTLINE_METHODS = frozenset({"flow"})

# Relaxation steps of the repeated runs of a Voronoi level that missed its areas
_FALLBACK_N_ITER = (5, 0)


def _frame(geometries: Any, crs: Any, **columns: Any) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(columns, geometry=gpd.GeoSeries(np.asarray(geometries, dtype=object), crs=crs))


def _points(geometries: np.ndarray) -> np.ndarray:
    """One point inside each of *geometries*; the centroid for a geometry without area."""
    inside = shapely.point_on_surface(geometries)
    return np.where(shapely.is_empty(inside), shapely.centroid(geometries), inside)


def _fill(polygons: np.ndarray, shape: Any) -> np.ndarray:
    """*polygons* made into a partition of *shape*: an overlap goes to the smallest polygon, a gap to the nearest."""
    clipped = shapely.intersection(shapely.make_valid(polygons), shape)
    bounds = shapely.bounds(shape)
    grid = 1e-9 * max(bounds[2] - bounds[0], bounds[3] - bounds[1])
    lines = shapely.union_all(shapely.boundary(shapely.set_precision(np.append(clipped, shape), grid)), grid_size=grid)
    faces = shapely.get_parts(shapely.polygonize(list(shapely.get_parts(lines))))
    inside = shapely.point_on_surface(faces)
    faces, inside = faces[shapely.contains(shape, inside)], inside[shapely.contains(shape, inside)]
    area = shapely.area(clipped)
    tree = shapely.STRtree(clipped)
    owner = tree.nearest(inside)
    face_index, containing = tree.query(inside, predicate="within")
    best = np.full(len(faces), np.inf)
    for f, c in zip(face_index, containing, strict=True):
        if area[c] < best[f]:
            best[f], owner[f] = area[c], c
    out = np.empty(len(polygons), dtype=object)
    for k in range(len(polygons)):
        mine = faces[owner == k]
        out[k] = shapely.coverage_union_all(mine) if len(mine) else clipped[k]
    return out


def voronoi(gdf: gpd.GeoDataFrame, level: Level, weights: np.ndarray | None, **kwargs: Any) -> Any:
    """A Voronoi cartogram of *gdf* for *level*.

    The relaxation of a weighted run can end without the target areas, typically when the weights differ by orders of
    magnitude. Such a run is repeated with fewer relaxation steps and then with none, until one reaches the areas; if
    none does, the run with the smallest area error is returned.
    """
    from ..voronoi_cartogram import VoronoiOptions, create_voronoi_cartogram

    options = VoronoiOptions() if level.options is None else level.options

    def run(options: Any) -> Any:
        with warnings.catch_warnings():
            # area errors are reported for the whole nested cartogram
            warnings.filterwarnings("ignore", message=r".*Voronoi cell", category=RuntimeWarning)
            return create_voronoi_cartogram(
                gdf, weights=weights, backend=level.backend, options=options, projection=None, validate=False, **kwargs
            )

    result = run(options)
    if weights is None:
        return result
    for n_iter in _FALLBACK_N_ITER:
        if result.metrics["mean_area_error_pct"] <= 100 * options.area_error_tol:
            break
        if n_iter < options.n_iter:
            retry = run(replace(options, n_iter=n_iter))
            if retry.metrics["mean_area_error_pct"] < result.metrics["mean_area_error_pct"]:
                result = retry
    return result


def _symbols(gdf: gpd.GeoDataFrame, level: Level, size: str | None, **kwargs: Any) -> Any:
    """A symbol cartogram of *gdf*; ``symbols['original_index']`` holds the row of each symbol."""
    from ..symbol_cartogram import create_symbol_cartogram

    default = "packing" if level.method == "circles" else "tiles"
    result = create_symbol_cartogram(
        gdf,
        size,
        layout=default if level.options is None else level.options,
        projection=None,
        show_progress=False,
        **kwargs,
    )
    return result


def _noncontiguous(gdf: gpd.GeoDataFrame, level: Level) -> Any:
    from ..noncontiguous_cartogram import create_noncontiguous_cartogram

    return create_noncontiguous_cartogram(
        gdf, "_size", projection=None, validate=False, **({} if level.options is None else level.options)
    )


def _flow(gdf: gpd.GeoDataFrame, level: Level, **kwargs: Any) -> Any:
    from ..flow_cartogram import MorphOptions, create_flow_cartogram

    options = MorphOptions(show_progress=False) if level.options is None else level.options
    return create_flow_cartogram(gdf, "_size", options=options, projection=None, validate=False, **kwargs)


def run_group(
    level: Level, regions: np.ndarray, sizes: np.ndarray | None, members: np.ndarray, crs: Any
) -> tuple[np.ndarray, np.ndarray, Any]:
    """Place the group *regions* and carry the *members* into their shapes: (shapes, mapped members, result)."""
    marks = _frame(members, crs)
    frame = _frame(regions, crs, _size=np.ones(len(regions)) if sizes is None else sizes)
    if level.method == "voronoi":
        premorph = True if level.premorph is None else level.premorph
        result = voronoi(frame[["geometry"]], level, sizes, landmarks=marks, premorph=premorph)
        shapes = np.asarray(result.cells, dtype=object).copy()
        mapped = result.landmarks.geometry.values
    elif level.method in ("circles", "tiles"):
        result = _symbols(frame, level, None if sizes is None else "_size", landmarks=marks)
        if len(result.symbols) != len(frame):
            raise ValueError(f"The {level.method} layout dropped {len(frame) - len(result.symbols)} groups")
        shapes = result.symbols.geometry.values
        mapped = result.landmarks.geometry.values
    else:
        result = _flow(frame, level, landmarks=marks)
        shapes = result.to_geodataframe(repair=True).geometry.values
        mapped = np.asarray(result.get_landmarks(), dtype=object)
    return np.asarray(shapes, dtype=object), np.asarray(mapped, dtype=object), result


def run_members(
    level: Level,
    shapes: np.ndarray,
    mapped: np.ndarray,
    member_of: np.ndarray,
    sizes: np.ndarray | None,
    keys: Any,
    crs: Any,
) -> tuple[np.ndarray, Any]:
    """The members, computed inside the *shapes* of their groups from the *mapped* members: (geometries, result)."""
    n = len(mapped)
    size = np.ones(n) if sizes is None else sizes
    members = np.full(n, shapely.Polygon(), dtype=object)

    if level.method == "circles":
        frame = _frame(_points(mapped), crs, _size=size)
        result = _symbols(frame, level, None if sizes is None else "_size", boundary=shapely.union_all(shapes))
        members[result.symbols["original_index"].to_numpy()] = result.symbols.geometry.values
        return members, result
    if level.method == "noncontiguous":
        result = _noncontiguous(_frame(mapped, crs, _size=size), level)
        return np.asarray(result.to_geodataframe().geometry.values, dtype=object), result

    runs = {}
    for k, key in enumerate(keys):
        rows = np.flatnonzero(member_of == k)
        weights = None if sizes is None else sizes[rows]
        if level.method == "voronoi":
            # The seeds of a Voronoi cartogram are the centroids of its input polygons
            radius = 1e-6 * np.sqrt(shapes[k].area)
            starts = shapely.buffer(shapely.points(shapely.get_coordinates(_points(mapped[rows]))), radius, quad_segs=1)
            runs[key] = voronoi(_frame(starts, crs), level, weights, boundary=shapes[k])
            members[rows] = runs[key].cells
        elif level.method == "tiles":
            frame = _frame(_points(mapped[rows]), crs, _size=size[rows])
            runs[key] = _symbols(frame, level, None if sizes is None else "_size", boundary=shapes[k])
            symbols = runs[key].symbols
            members[rows[symbols["original_index"].to_numpy()]] = symbols.geometry.values
        elif len(rows) == 1:
            members[rows] = shapes[k]
        else:
            filled = _frame(_fill(mapped[rows], shapes[k]), crs, _size=size[rows])
            x0, y0, x1, y1 = shapely.bounds(shapes[k])
            runs[key] = _flow(densify_coverage(filled, max_segment_length=max(x1 - x0, y1 - y0) / 150), level)
            members[rows] = runs[key].to_geodataframe(repair=True).geometry.values
    return members, runs


def run_members_alone(level: Level, polygons: np.ndarray, sizes: np.ndarray | None, crs: Any) -> tuple[np.ndarray, Any]:
    """The members as a cartogram of the input polygons, without groups."""
    size = np.ones(len(polygons)) if sizes is None else sizes
    frame = _frame(polygons, crs, _size=size)
    if level.method == "voronoi":
        result = voronoi(frame[["geometry"]], level, sizes, premorph=level.premorph)
        return np.asarray(result.cells, dtype=object).copy(), result
    if level.method == "noncontiguous":
        result = _noncontiguous(frame, level)
        return np.asarray(result.to_geodataframe().geometry.values, dtype=object), result
    if level.method == "flow":
        result = _flow(frame, level)
        return np.asarray(result.to_geodataframe(repair=True).geometry.values, dtype=object), result
    result = _symbols(frame, level, None if sizes is None else "_size")
    return np.asarray(result.symbols.geometry.values, dtype=object), result

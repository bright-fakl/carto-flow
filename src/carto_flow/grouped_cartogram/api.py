"""Grouped cartograms and subdivision (test implementation of the proposal for issue 209)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from ..geo_utils.landmarks import place_landmarks
from ..geo_utils.projection import resolve_projection
from ..geo_utils.validity import check_landmarks

# TODO: move to geo_utils when the nested cartogram is removed
from ..nested_cartogram.api import _as_coverage

Method = Literal["flow", "voronoi", "symbol", "noncontiguous"]


@dataclass
class GroupedCartogram:
    """Result of :func:`create_grouped_cartogram`.

    Attributes
    ----------
    cartogram : object
        What the cartogram function returned. Its landmarks are those of the user.
    groups : GeoDataFrame
        One row per group, indexed by the group: the shape in the cartogram and the size.
    members : GeoDataFrame
        The input rows, moved with their group, with their columns and index.
    levels : dict of str to GeoDataFrame
        With several columns in ``by``, for each lower column its regions (dissolved in the input), moved along.
        The index holds the values of that column; the columns in ``by`` up to it name the parents.
    landmarks : GeoDataFrame or None
        The landmarks of the user, moved.
    """

    cartogram: Any
    groups: gpd.GeoDataFrame
    members: gpd.GeoDataFrame
    levels: dict[str, gpd.GeoDataFrame] = field(default_factory=dict)
    landmarks: gpd.GeoDataFrame | None = None


def _dissolve(gdf: gpd.GeoDataFrame, columns: list[str], size: str | None) -> gpd.GeoDataFrame:
    """One row per value of the last of *columns*, with the columns before it and the summed size."""
    key = columns[-1]
    grouped = gdf.groupby(key, sort=False)
    index = pd.Index(list(grouped.groups), name=key)
    geometries = [shapely.union_all(gdf.geometry.values[rows]) for rows in grouped.indices.values()]
    table = {}
    for column in columns[:-1]:
        if (grouped[column].nunique() > 1).any():
            raise ValueError(f"The columns in by do not nest: a value of {key!r} has several values of {column!r}")
        table[column] = grouped[column].first().reindex(index)
    if size is not None:
        table[size] = grouped[size].sum().reindex(index)
    return gpd.GeoDataFrame(table, index=index, geometry=gpd.GeoSeries(geometries, index=index, crs=gdf.crs))


def _check_values(gdf: gpd.GeoDataFrame, column: str, what: str) -> None:
    if column not in gdf.columns:
        raise ValueError(f"Column {column!r} not found in {what}")
    values = pd.to_numeric(gdf[column], errors="coerce")
    bad = ~(np.isfinite(values) & (values > 0))
    if bad.any():
        raise ValueError(f"{column!r} must hold positive numbers; it does not for {int(bad.sum())} rows of {what}")


def _restore_landmarks(cartogram: Any, method: str, start: int, given: Any, user: Any) -> None:
    """Leave only the landmarks of the user, the rows from *start* on, on the *cartogram*."""
    if method == "flow":
        for snapshot in cartogram.snapshots.snapshots:
            if snapshot.landmarks is not None:
                snapshot.landmarks = None if given is None else snapshot.landmarks[start:]
                if snapshot.landmark_area_scaling is not None and given is None:
                    snapshot.landmark_area_scaling = None
        source = cartogram._source_landmarks_gdf
        cartogram._source_landmarks_gdf = None if given is None else source.iloc[start:]
        return
    cartogram.landmarks = user
    if method != "noncontiguous":
        cartogram._source_landmarks = given


def create_grouped_cartogram(
    method: Method,
    gdf: gpd.GeoDataFrame,
    by: str | Sequence[str],
    size: str | None = None,
    *,
    data: pd.DataFrame | None = None,
    landmarks: gpd.GeoDataFrame | None = None,
    **options: Any,
) -> GroupedCartogram:
    """Make a cartogram of groups of regions and move the regions along.

    Parameters
    ----------
    method : {"flow", "voronoi", "symbol", "noncontiguous"}
        The cartogram function that is called on the groups.
    gdf : GeoDataFrame
        Polygons of the members.
    by : str or sequence of str
        Column that assigns every row to its group. With several columns, from the outer level to the inner one, the
        cartogram is of the first and the regions of the others are moved along.
    size : str, optional
        Column that sizes the groups: summed over the members, or read from ``data``. None gives equal sizes.
    data : DataFrame, optional
        One row per group, indexed by group or with a column named like the first of ``by``, holding ``size``.
    landmarks : GeoDataFrame, optional
        Points, polygons or multipolygons in the coordinate system of ``gdf``, moved like the members.
    **options
        Passed to the cartogram function.
    """
    from ..flow_cartogram import create_flow_cartogram
    from ..noncontiguous_cartogram import create_noncontiguous_cartogram
    from ..symbol_cartogram import create_symbol_cartogram
    from ..voronoi_cartogram import create_voronoi_cartogram

    functions = {
        "flow": create_flow_cartogram,
        "voronoi": create_voronoi_cartogram,
        "symbol": create_symbol_cartogram,
        "noncontiguous": create_noncontiguous_cartogram,
    }
    if method not in functions:
        raise ValueError(f"method must be one of {', '.join(functions)}, got {method!r}")
    columns = [by] if isinstance(by, str) else list(by)
    for column in columns:
        if column not in gdf.columns:
            raise ValueError(f"Column {column!r} (by) not found in the input")
        if gdf[column].isna().any():
            raise ValueError(f"Column {column!r} (by) has no value in {int(gdf[column].isna().sum())} rows")
    if size is not None and data is None:
        _check_values(gdf, size, "the input")
    if landmarks is not None:
        check_landmarks(landmarks, gdf, polygons=True)

    groups = _dissolve(gdf, columns[:1], size if data is None else None)
    if data is not None:
        if size is None:
            raise ValueError("data needs size")
        table = data.set_index(columns[0]) if columns[0] in data.columns else data
        absent = groups.index.difference(table.index)
        if len(absent):
            raise ValueError(f"data has no row for {len(absent)} groups: {', '.join(map(repr, absent[:5]))}")
        groups[size] = table[size].reindex(groups.index)
        _check_values(groups, size, "data")
    levels = {
        column: _dissolve(gdf, columns[: i + 1], size if data is None else None)
        for i, column in enumerate(columns)
        if i
    }

    # Everything that moves along goes into one set of landmarks, split again by position: members, levels, user's
    carried = [gdf.geometry, *(level.geometry for level in levels.values())]
    if landmarks is not None:
        carried.append(landmarks.geometry)
    together = gpd.GeoDataFrame(
        geometry=gpd.GeoSeries(np.concatenate([np.asarray(s.values, dtype=object) for s in carried]), crs=gdf.crs)
    )

    value: str | None = size
    if size is None:
        value = "_size" if method in ("flow", "noncontiguous") else None
        if value:
            groups[value] = 1.0
    frame = groups.reset_index()
    cartogram: Any
    if method == "flow":
        cartogram = create_flow_cartogram(frame, str(value), landmarks=together, **options)
    elif method == "noncontiguous":
        cartogram = create_noncontiguous_cartogram(frame, str(value), landmarks=together, **options)
    elif method == "voronoi":
        cartogram = create_voronoi_cartogram(frame, weights=value, landmarks=together, **options)
    else:
        cartogram = create_symbol_cartogram(frame, value, landmarks=together, **options)

    moved = cartogram.landmarks
    moved_geometry = np.asarray(getattr(moved, "geometry", moved), dtype=object)
    moved = together.set_geometry(gpd.GeoSeries(moved_geometry, crs=gdf.crs), crs=gdf.crs)

    shapes = cartogram.to_geodataframe().geometry
    if len(shapes) != len(groups):
        raise ValueError(f"The {method} cartogram returned {len(shapes)} shapes for {len(groups)} groups")
    result_groups = groups.drop(columns=["_size"], errors="ignore")
    result_groups = result_groups.set_geometry(gpd.GeoSeries(shapes.values, index=groups.index, crs=gdf.crs))

    def take(table: gpd.GeoDataFrame, start: int) -> gpd.GeoDataFrame:
        series = gpd.GeoSeries(moved.geometry.values[start : start + len(table)], index=table.index, crs=gdf.crs)
        return table.set_geometry(series.rename(table.geometry.name))

    start = len(gdf)
    moved_levels = {}
    for name, level in levels.items():
        moved_levels[name] = take(level, start)
        start += len(level)
    user = None if landmarks is None else take(landmarks, start)
    _restore_landmarks(cartogram, method, start, landmarks, user)
    return GroupedCartogram(cartogram, result_groups, take(gdf, 0), moved_levels, user)


def subdivide(
    parents: gpd.GeoDataFrame,
    children: gpd.GeoDataFrame,
    by: str,
    size: str | None = None,
    *,
    method: Literal["voronoi", "proportional"] = "voronoi",
    landmarks: gpd.GeoDataFrame | None = None,
    projection: Any = "auto",
    **options: Any,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame | None]:
    """Fill every parent shape with its children.

    Parameters
    ----------
    parents : GeoDataFrame
        The shapes to fill, indexed by the values of ``by``.
    children : GeoDataFrame
        The regions that fill them, with a column ``by``. Their positions start a Voronoi fill; a proportional fill
        splits the parent in the order of the rows.
    by : str
        Column of ``children`` naming the parent of each.
    size : str, optional
        Column of ``children`` that the areas are proportional to within their parent. None gives equal areas.
    method : {"voronoi", "proportional"}, default "voronoi"
        A weighted Voronoi cartogram with the parent as boundary, or a treemap split of the parent.
    landmarks : GeoDataFrame, optional
        Moved from the outlines of ``children`` into the new shapes.
    projection : "auto", None or an equal-area CRS, default "auto"
        The coordinates the fill is computed in.
    **options
        Passed to ``create_voronoi_cartogram``, or to ``split``.

    Returns
    -------
    (GeoDataFrame, GeoDataFrame or None)
        The children with their new geometry, and the moved landmarks. The first can be the parents of a next call.
    """
    if method not in ("voronoi", "proportional"):
        raise ValueError(f"method must be 'voronoi' or 'proportional', got {method!r}")
    if by not in children.columns:
        raise ValueError(f"Column {by!r} (by) not found in the children")
    absent = pd.Index(pd.unique(children[by])).difference(parents.index)
    if len(absent):
        raise ValueError(f"parents has no shape for {len(absent)} values of {by!r}: {', '.join(map(repr, absent[:5]))}")
    if size is not None:
        _check_values(children, size, "the children")

    resolution = resolve_projection(parents, projection, method="subdivide", has_sphere=False)
    shapes = resolution.forward(parents) if resolution.reprojected else parents
    old = resolution.forward(children) if resolution.reprojected else children
    old_geometry = np.asarray(old.geometry.values, dtype=object)
    new = np.full(len(children), shapely.Polygon(), dtype=object)

    for key, rows in children.groupby(by, sort=False).indices.items():
        shape = shapes.geometry.loc[key]
        weights = None if size is None else children[size].to_numpy(dtype=float)[rows]
        if len(rows) == 1:
            new[rows] = shape
        elif method == "voronoi":
            from ..voronoi_cartogram import create_voronoi_cartogram

            inside = shapely.get_coordinates(shapely.point_on_surface(old_geometry[rows]))
            seeds = shapely.buffer(shapely.points(inside), 1e-6 * np.sqrt(shape.area), quad_segs=1)
            frame = gpd.GeoDataFrame(geometry=gpd.GeoSeries(seeds, crs=shapes.crs))
            fill = create_voronoi_cartogram(
                frame, weights=weights, boundary=shape, projection=None, validate=False, **options
            )
            new[rows] = np.asarray(fill.cells, dtype=object)
        else:
            from ..proportional_cartogram import split

            fractions = np.full(len(rows), 1 / len(rows)) if weights is None else weights / weights.sum()
            new[rows] = split(shape, list(fractions), **{"strategy": "treemap", **options})

    new = _as_coverage(new)

    def output(table: gpd.GeoDataFrame, geometries: np.ndarray) -> gpd.GeoDataFrame:
        series = gpd.GeoSeries(geometries, index=table.index, crs=shapes.crs)
        if resolution.reprojected:
            series = resolution.backward(series)
        return table.set_geometry(series.rename(table.geometry.name))

    moved = None
    if landmarks is not None:
        check_landmarks(landmarks, children, polygons=True)
        here = resolution.forward(landmarks) if resolution.reprojected else landmarks
        moved = output(landmarks, place_landmarks(here.geometry.values, list(old_geometry), list(new)))
    return output(children, new), moved

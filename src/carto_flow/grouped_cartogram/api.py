"""Cartograms of groups of regions, and the subdivision of shapes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from ..geo_utils.coverage import as_coverage
from ..geo_utils.landmark_sets import check_sets, join_geometries, split_geometries
from ..geo_utils.landmarks import place_landmarks
from ..geo_utils.projection import resolve_projection
from ..geo_utils.validity import check_landmarks, collections_to_polygons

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
    landmarks : dict of str to GeoDataFrame or None
        The landmarks of the user, moved, with the same names.
    """

    cartogram: Any
    groups: gpd.GeoDataFrame
    members: gpd.GeoDataFrame
    levels: dict[str, gpd.GeoDataFrame] = field(default_factory=dict)
    landmarks: dict[str, gpd.GeoDataFrame] | None = None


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


def _restore_landmarks(cartogram: Any, method: str, carried: dict, user: dict | None, moved: dict | None) -> None:
    """Leave only the landmarks of the user on the *cartogram*, which also holds the sets *carried* along first."""
    if method == "flow":
        rows = sum(len(frame) for frame in carried.values())
        vertices = sum(int(shapely.get_num_coordinates(frame.geometry.values).sum()) for frame in carried.values())
        for snapshot in cartogram.snapshots.snapshots:
            if snapshot.landmarks is not None:
                snapshot.landmarks = None if user is None else snapshot.landmarks[rows:]
            if snapshot.landmark_area_scaling is not None:
                snapshot.landmark_area_scaling = None if user is None else snapshot.landmark_area_scaling[vertices:]
    elif method == "noncontiguous":
        cartogram.landmarks = moved
        return
    else:
        cartogram.landmarks = moved
    cartogram._source_landmarks = user


def create_grouped_cartogram(
    method: Method,
    gdf: gpd.GeoDataFrame,
    by: str | Sequence[str],
    size: str | None = None,
    *,
    data: pd.DataFrame | None = None,
    landmarks: dict[str, gpd.GeoDataFrame] | None = None,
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
    landmarks : dict of str to GeoDataFrame, optional
        Named sets of points, polygons or multipolygons in the coordinate system of ``gdf``, moved like the members.
    **options
        Passed to the cartogram function, such as ``projection`` or ``options``.

    Returns
    -------
    GroupedCartogram
        The cartogram of the groups, the groups, and the members, lower levels and landmarks moved along.

    Raises
    ------
    ValueError
        For an unknown method, a missing column or group, columns in ``by`` that do not nest, or sizes that are not
        positive numbers.

    Notes
    -----
    The members move along as landmarks of the cartogram of the groups. On the sphere, which ``projection="auto"``
    chooses for data that covers much of the earth, only the flow and non-contiguous cartograms support landmarks: for
    the other methods pass an equal-area coordinate system as ``projection``.

    Examples
    --------
    >>> from carto_flow import create_grouped_cartogram, subdivide
    >>> result = create_grouped_cartogram("voronoi", gdf, by="region", size="population")
    >>> _ = result.groups.plot()
    >>> _ = result.members.plot()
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
    gdf = collections_to_polygons(gdf)
    landmarks = check_sets(landmarks)
    for frame in (landmarks or {}).values():
        check_landmarks(frame, gdf, polygons=True)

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

    # Everything that moves along goes in as landmarks: the members and levels as sets of their own, then the user's.
    # The leading underscore keeps those out of the history of a flow run.
    carried = {"_grouped_members": gdf}
    carried |= {f"_grouped_level_{name}": level for name, level in levels.items()}
    together = {name: frame[[frame.geometry.name]] for name, frame in carried.items()} | (landmarks or {})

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

    shapes = cartogram.to_geodataframe().geometry
    if len(shapes) != len(groups):
        raise ValueError(f"The {method} cartogram returned {len(shapes)} shapes for {len(groups)} groups")
    result_groups = groups.drop(columns=["_size"], errors="ignore")
    result_groups = result_groups.set_geometry(gpd.GeoSeries(shapes.values, index=groups.index, crs=gdf.crs))

    def take(table: gpd.GeoDataFrame, name: str) -> gpd.GeoDataFrame:
        series = gpd.GeoSeries(moved[name].geometry.values, index=table.index, crs=gdf.crs)
        return table.set_geometry(series.rename(table.geometry.name))

    moved_levels = {name: take(level, f"_grouped_level_{name}") for name, level in levels.items()}
    members = take(gdf, "_grouped_members")
    user = None if landmarks is None else {name: moved[name] for name in landmarks}
    _restore_landmarks(cartogram, method, carried, landmarks, user)
    return GroupedCartogram(cartogram, result_groups, members, moved_levels, user)


def subdivide(
    parents: gpd.GeoDataFrame,
    children: gpd.GeoDataFrame,
    by: str,
    size: str | None = None,
    *,
    method: Literal["voronoi", "proportional"] = "voronoi",
    landmarks: dict[str, gpd.GeoDataFrame] | None = None,
    projection: Any = "auto",
    by_position: bool = False,
    **options: Any,
) -> tuple[gpd.GeoDataFrame, dict[str, gpd.GeoDataFrame] | None]:
    """Fill every parent shape with its children.

    Parameters
    ----------
    parents : GeoDataFrame
        The shapes to fill, indexed by the values of ``by``.
    children : GeoDataFrame
        The regions that fill them, with a column ``by``. Their positions start a Voronoi fill; a proportional fill
        splits the parent in the order of the rows, or with ``by_position`` according to where they are.
    by : str
        Column of ``children`` naming the parent of each.
    size : str, optional
        Column of ``children`` that the areas are proportional to within their parent. None gives equal areas.
    method : {"voronoi", "proportional"}, default "voronoi"
        A weighted Voronoi cartogram with the parent as boundary, or a treemap split of the parent.
    landmarks : dict of str to GeoDataFrame, optional
        Named sets, moved from the outlines of ``children`` into the new shapes.
    projection : "auto", None or an equal-area CRS, default "auto"
        The coordinates the fill is computed in.
    by_position : bool, default False
        Arrange the children of a proportional fill like they are arranged in ``children``: a point inside each child
        is passed to ``split`` as its position. Needs the strategy "treemap", "radial" or "radial_treemap". A Voronoi
        fill always starts from the positions of the children.
    **options
        Passed to ``create_voronoi_cartogram``, or to ``split``.

    Returns
    -------
    (GeoDataFrame, dict of str to GeoDataFrame or None)
        The children with their new geometry, and the moved landmarks. The first can be the parents of a next call.

    Raises
    ------
    ValueError
        For an unknown method, a child whose parent is not in ``parents``, sizes that are not positive numbers, or
        data that covers too much of the earth for one local projection.

    Examples
    --------
    >>> from carto_flow import create_grouped_cartogram, subdivide
    >>> result = create_grouped_cartogram("voronoi", gdf, by="region", size="population")
    >>> filled, _ = subdivide(result.groups, result.members, by="region", size="population")
    >>> filled, _ = subdivide(
    ...     result.groups, result.members, by="region", method="proportional", by_position=True
    ... )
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
    if by_position and method == "proportional" and "positions" in options:
        raise ValueError("by_position and positions both say where the children go; give one of them")

    parents, children = collections_to_polygons(parents), collections_to_polygons(children)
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
            arguments = {"strategy": "treemap", **options}
            if by_position:
                arguments["positions"] = shapely.get_coordinates(shapely.point_on_surface(old_geometry[rows]))
            new[rows] = split(shape, list(fractions), **arguments)

    new = as_coverage(new)

    def output(table: gpd.GeoDataFrame, geometries: np.ndarray) -> gpd.GeoDataFrame:
        series = gpd.GeoSeries(geometries, index=table.index, crs=shapes.crs)
        if resolution.reprojected:
            series = resolution.backward(series)
        return table.set_geometry(series.rename(table.geometry.name))

    landmarks = check_sets(landmarks)
    if landmarks is None:
        return output(children, new), None
    for frame in landmarks.values():
        check_landmarks(frame, children, polygons=True)
    here = landmarks
    if resolution.reprojected:
        here = {name: resolution.forward(frame) for name, frame in landmarks.items()}
    placed = split_geometries(here, place_landmarks(join_geometries(here), list(old_geometry), list(new)))
    return output(children, new), {
        name: output(landmarks[name], frame.geometry.values) for name, frame in placed.items()
    }

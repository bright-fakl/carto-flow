"""Creation of nested cartograms."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any, cast

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from ..geo_utils.landmarks import place_landmarks
from ..geo_utils.projection import resolve_projection
from ..geo_utils.validity import check_input
from . import _methods
from .result import NestedCartogram, StepRecord
from .steps import Compact, Explode, Level

# A member whose area differs from its share of the group by more than this is reported, in percent
_AREA_WARNING_PCT = 5.0


def _check_steps(
    gdf: gpd.GeoDataFrame, steps: Sequence[Any], one_step: bool | None
) -> tuple[Level | None, Level | None]:
    """The group level and the member level of *steps*, None for a level that is not given.

    Raises for anything that cannot run, before anything is computed.
    """
    for step in steps:
        if not isinstance(step, Level | Explode | Compact):
            raise TypeError(f"steps must contain Level, Explode and Compact, got {type(step).__name__}")
    levels = [s for s in steps if isinstance(s, Level)]
    outer: Level | None
    inner: Level | None
    if len(levels) == 1:
        outer, inner = (levels[0], None) if levels[0].by is not None else (None, levels[0])
        if one_step:
            raise ValueError("one_step applies to two levels; steps contains 1")
    elif len(levels) == 2:
        outer, inner = levels
        if outer.by is None or inner.by is not None:
            raise ValueError(
                "With two levels, the first Level is the groups and names them with by=<column>; the second Level is "
                "the members and has no by"
            )
        if one_step:
            raise ValueError(f"{outer.method} + {inner.method} is not available in one step; leave out one_step")
        if inner.premorph is not None and inner.premorph is not False:
            raise ValueError(
                "premorph belongs on the outer Level; members start from their positions in the group shape"
            )
    else:
        raise ValueError(f"A nested cartogram has one or two levels; steps contains {len(levels)}")

    for level, allowed in ((outer, _methods.GROUP_METHODS), (inner, _methods.MEMBER_METHODS)):
        if level is None:
            continue
        if level.method not in allowed:
            what = "group" if level is outer else "member"
            raise ValueError(f"{level.method!r} is not a {what} level. Supported: {', '.join(allowed)}")
        if level.method != "voronoi" and (level.backend is not None or level.premorph not in (None, False)):
            raise ValueError(f"backend and premorph are options of the voronoi cartogram, not of {level.method!r}")

    # Compaction needs polygons that tile the plane: the input, or the output of a Voronoi or flow level
    stage_levels = [i for i, s in enumerate(steps) if isinstance(s, Level)]
    for i, step in enumerate(steps):
        if not isinstance(step, Compact) or i < stage_levels[0]:
            continue
        before = [lv for j, lv in zip(stage_levels, levels, strict=True) if j < i]
        method = before[-1].method
        if method not in _methods.CONTIGUOUS_METHODS:
            where = "after the last level" if i > stage_levels[-1] else "between the levels"
            raise ValueError(f"Compact {where} needs regions that tile the plane; {method} regions do not")

    if outer is not None:
        by = outer.by
        if by not in gdf.columns:
            raise ValueError(f"Column {by!r} (by) not found in the input")
        missing = gdf[by].isna()
        if missing.any():
            raise ValueError(f"Column {by!r} (by) has no value in {int(missing.sum())} rows; every row needs a group")
    return outer, inner


def _sizes(values: pd.Series, column: str, what: str) -> pd.Series:
    out = pd.to_numeric(values, errors="coerce").astype(float)
    bad = ~(np.isfinite(out) & (out > 0))
    if bad.any():
        shown = ", ".join(repr(i) for i in out.index[bad][:5])
        more = f" (+{int(bad.sum()) - 5} more)" if bad.sum() > 5 else ""
        raise ValueError(
            f"{what} sizes must be positive numbers; {column!r} is not for {int(bad.sum())}: {shown}{more}"
        )
    return out


def _group_sizes(gdf: gpd.GeoDataFrame, outer: Level, keys: pd.Index) -> pd.Series | None:
    """The value each group is sized by, indexed by group, or None for equal groups."""
    size, by = outer.size, outer.by
    if size is None:
        return None
    if outer.data is None:
        if size not in gdf.columns:
            raise ValueError(f"Column {size!r} (size of the groups) not found in the input")
        rows = _sizes(gdf[size], size, "Member")
        return rows.groupby(gdf[by].to_numpy()).sum().reindex(keys)
    table = outer.data
    if size not in table.columns:
        raise ValueError(f"Column {size!r} (size of the groups) not found in data")
    if by in table.columns:
        table = table.set_index(by)
    if table.index.has_duplicates:
        raise ValueError("data must have one row per group")
    absent = keys.difference(table.index)
    if len(absent):
        raise ValueError(f"data has no row for {len(absent)} groups: {', '.join(map(repr, absent[:5]))}")
    return _sizes(table[size].reindex(keys), size, "Group")


def _as_coverage(geometries: np.ndarray) -> np.ndarray:
    """*geometries* with neighbors sharing their border vertices.

    Cells computed in separate runs meet along the same lines but not at the same vertices. The borders are noded
    together and every face of the result goes to one geometry. Where the two sides of a border differ by rounding, a
    hair-thin face lies inside both geometries or inside neither: it goes to the first of the two, or to the nearest
    geometry. Larger faces inside no geometry are holes and stay empty.
    """
    if shapely.coverage_is_valid(geometries):
        return geometries
    bounds = shapely.total_bounds(geometries)
    grid = 1e-9 * max(bounds[2] - bounds[0], bounds[3] - bounds[1])
    snapped = shapely.set_precision(geometries, grid)
    lines = shapely.union_all(shapely.boundary(snapped), grid_size=grid)
    faces = shapely.get_parts(shapely.polygonize(list(shapely.get_parts(lines))))
    tree = shapely.STRtree(snapped)
    owner = np.full(len(faces), len(geometries))
    face_index, containing = tree.query(shapely.point_on_surface(faces), predicate="within")
    np.minimum.at(owner, face_index, containing)
    thin = (owner == len(geometries)) & (shapely.area(faces) < 10 * grid * shapely.length(faces))
    if thin.any():
        owner[thin] = tree.nearest(shapely.point_on_surface(faces[thin]))
    out = geometries.copy()
    for k in range(len(geometries)):
        mine = faces[owner == k]
        if len(mine):
            out[k] = shapely.coverage_union_all(mine)
    return out


def _compact(frame: gpd.GeoDataFrame, step: Compact, landmarks: gpd.GeoDataFrame | None = None) -> Any:
    geometries = _as_coverage(np.asarray(frame.geometry.values, dtype=object))
    clean = gpd.GeoDataFrame(geometry=gpd.GeoSeries(geometries, index=frame.index, crs=frame.crs))
    return compact_coverage(clean, strength=step.strength, landmarks=landmarks, projection=None)


def compact_coverage(*args: Any, **kwargs: Any) -> Any:
    from ..compaction import compact_coverage as run

    return run(*args, **kwargs)


def _explode_offsets(frame: gpd.GeoDataFrame, step: Explode, group_by: str | None) -> np.ndarray:
    """Translation of every row of *frame* by an explode step, shape (n, 2)."""
    from ..geo_utils.explode import explode_geodataframe

    moved = cast(
        gpd.GeoDataFrame, explode_geodataframe(frame, float(step.gap), group_by=group_by, max_iter=step.max_iter)
    )
    return moved.bounds.to_numpy()[:, :2] - frame.bounds.to_numpy()[:, :2]


def _translate(geometries: Any, offsets: np.ndarray) -> np.ndarray:
    array = np.asarray(geometries, dtype=object)
    _, owner = shapely.get_coordinates(array, return_index=True)
    return shapely.transform(array, lambda xy: xy + offsets[owner])


def _overlapping(geometries: np.ndarray) -> bool:
    solid = geometries[shapely.area(geometries) > 0]
    left, right = shapely.STRtree(solid).query(solid, predicate="intersects")
    pairs = left < right
    if not pairs.any():
        return False
    a, b = solid[left[pairs]], solid[right[pairs]]
    shared = shapely.area(shapely.intersection(a, b))
    return bool((shared > 1e-6 * np.minimum(shapely.area(a), shapely.area(b))).any())


def create_nested_cartogram(
    gdf: gpd.GeoDataFrame,
    steps: Sequence[Level | Explode | Compact],
    *,
    one_step: bool | None = None,
    projection: Any = "auto",
) -> NestedCartogram:
    """Create a cartogram of groups and, inside each group, a cartogram of its members.

    The input rows are the members and a column assigns them to groups: counties in states, countries in continents,
    districts in regions, or any other two-level hierarchy of geometries.
    ``steps`` holds one or two :class:`Level` objects and any number of :class:`Explode` and :class:`Compact` stages
    before, between or after them. The steps run in the given order.

    - **Two levels**, first the groups (with ``by``) and then the members. The group cartogram is computed from the
      union of the members of each group. The members are placed in the new shape of their group by mapping the outline
      of the group to the outline of that shape (for a flow level, by the flow), and the member cartogram runs from
      there, so the areas of the members are set after the mapping.
    - **A group level only** (with ``by``). The members are mapped into the final shapes of their groups and are not
      sized.
    - **A member level only** (without ``by``). The input rows get one cartogram, without groups. ``Explode`` moves
      every row on its own.

    Parameters
    ----------
    gdf : GeoDataFrame
        Polygons of the members.
    steps : sequence of Level, Explode and Compact
        The pipeline. Cartogram types of a group level: ``"voronoi"``, ``"circles"``, ``"tiles"`` and ``"flow"``; of a
        member level also ``"noncontiguous"``. Compaction needs regions that tile the plane, so it follows a Voronoi or
        flow level (or comes first). If groups overlap at the end and
        there is no ``Explode`` step, the overlap is removed; ``Explode(gap=False)`` turns that off.
    one_step : bool, optional
        Whether both levels are computed in one run. None takes the default for the pair of levels, and True raises
        for a pair that has no one-step method. All pairs are computed one level after the other.
    projection : "auto", None or an equal-area CRS, default "auto"
        The coordinates the cartogram is computed in, as for ``create_voronoi_cartogram``, without the sphere. Results
        are in the coordinate system of the input.

    Returns
    -------
    NestedCartogram
        ``members`` and ``groups`` as GeoDataFrames with the final geometry, and ``steps`` with the cartogram objects
        of the levels. The column ``area_error_pct`` is given for Voronoi and flow levels, whose regions have an area
        in proportion to their share of the parent; circles, tiles and non-contiguous regions have sizes instead.

    Notes
    -----
    - **Circles and non-contiguous members** are computed once for all members, at one scale for the whole map, and
      are not kept inside the shape of their group. Without a reference given in ``options``, a non-contiguous level
      scales every member to the density of the densest one, so members of low density become small.
    - **Tiles members** are placed in the shape of their group.
    - **Flow members** are computed for each group from the members placed in its shape, and the outline of a group
      then follows its members.

    Warns
    -----
    UserWarning
        If groups and members are sized by different columns: the area of each group is then split over its members in
        proportion to the member column, and member areas are comparable between groups only as far as that column is
        a good proxy for the group column.

    Examples
    --------
    >>> from carto_flow import Level, create_nested_cartogram
    >>> from carto_flow.data import load_us_census
    >>> counties = load_us_census(level="county")
    >>> result = create_nested_cartogram(
    ...     counties,
    ...     steps=[
    ...         Level("voronoi", by="State Name", size="Population"),
    ...         Level("circles", size="Population"),
    ...     ],
    ... )
    >>> result.plot()
    """
    outer, inner = _check_steps(gdf, steps, one_step)
    by = None if outer is None else outer.by
    # without groups, every member is a body of its own
    keys = pd.RangeIndex(len(gdf)) if by is None else pd.Index(pd.unique(gdf[by]), name=by)
    group_sizes = None if outer is None else _group_sizes(gdf, outer, keys)
    member_sizes = None
    if inner is not None and inner.size is not None:
        if inner.size not in gdf.columns:
            raise ValueError(f"Column {inner.size!r} (size of the members) not found in the input")
        member_sizes = _sizes(gdf[inner.size], inner.size, "Member").to_numpy()
    if (
        outer is not None
        and inner is not None
        and inner.method in _methods.AREA_METHODS
        and outer.size
        and inner.size
        and outer.size != inner.size
    ):
        warnings.warn(
            f"Member areas show each group's {outer.size!r} split in proportion to {inner.size!r}. They are comparable "
            f"between groups only if {inner.size!r} is a good proxy for {outer.size!r}.",
            UserWarning,
            stacklevel=2,
        )

    resolution = resolve_projection(gdf, projection, method="the nested cartogram", has_sphere=False)
    work = resolution.forward(gdf) if resolution.reprojected else gdf
    check_input(work, None, coverage=True)
    crs = work.crs
    member_of = np.arange(len(gdf)) if by is None else keys.get_indexer(gdf[by])

    # What exists so far: the member geometries (input, then final), the group shapes once the group level has run,
    # and the members carried into the group shapes, which a member level starts from.
    members = np.asarray(work.geometry.values, dtype=object).copy()
    shapes: np.ndarray | None = None
    mapped: np.ndarray | None = None
    members_done = False
    records: list[StepRecord] = []

    def frame(geometries: np.ndarray) -> gpd.GeoDataFrame:
        return gpd.GeoDataFrame(geometry=gpd.GeoSeries(geometries, crs=crs))

    def run_explode(step: Explode) -> None:
        nonlocal members, shapes, mapped
        if step.gap is False:
            return
        if shapes is None or members_done:
            offsets = _explode_offsets(frame(members).assign(_group=member_of), step, "_group")
            members = _translate(members, offsets)
            if shapes is not None:
                first = np.array([np.flatnonzero(member_of == k)[0] for k in range(len(keys))])
                shapes = _translate(shapes, offsets[first])
        else:
            offsets = _explode_offsets(frame(shapes), step, None)
            shapes = _translate(shapes, offsets)
            if mapped is not None:
                mapped = _translate(mapped, offsets[member_of])

    for step in steps:
        if isinstance(step, Explode):
            run_explode(step)
            records.append(StepRecord(step))
        elif isinstance(step, Compact):
            if shapes is None or members_done:
                compacted = _compact(frame(members), step)
                members = np.asarray(compacted.to_geodataframe().geometry.values, dtype=object)
            else:
                compacted = _compact(frame(shapes), step)
                new = np.asarray(compacted.to_geodataframe().geometry.values, dtype=object)
                if mapped is not None:
                    mapped = place_landmarks(list(mapped), list(shapes), list(new))
                shapes = new
            records.append(StepRecord(step, compacted))
        elif step is outer:
            assert outer is not None  # noqa: S101
            regions = np.asarray([shapely.union_all(members[member_of == k]) for k in range(len(keys))], dtype=object)
            weights = None if group_sizes is None else group_sizes.to_numpy()
            shapes, mapped, result = _methods.run_group(outer, regions, weights, members, crs)
            records.append(StepRecord(step, result))
        elif outer is None:
            members, result = _methods.run_members_alone(step, members, member_sizes, crs)
            members_done = True
            records.append(StepRecord(step, result))
        else:
            assert shapes is not None and mapped is not None  # noqa: S101
            members, result = _methods.run_members(step, shapes, mapped, member_of, member_sizes, keys, crs)
            members_done = True
            records.append(StepRecord(step, result))

    groups = shapes
    if groups is not None:
        if inner is None:
            assert mapped is not None  # noqa: S101
            members = mapped
        elif members_done and (inner.method in _methods.FREE_OUTLINE_METHODS or isinstance(steps[-1], Compact)):
            groups = np.asarray([shapely.union_all(members[member_of == k]) for k in range(len(keys))], dtype=object)
        if not any(isinstance(s, Explode) for s in steps) and _overlapping(groups):
            shapes = groups
            step = Explode()
            run_explode(step)
            groups = shapes
            records.append(StepRecord(step))

    member_table = pd.DataFrame(gdf.drop(columns=gdf.geometry.name))
    if inner is not None and inner.method in _methods.AREA_METHODS:
        weight = np.ones(len(members)) if member_sizes is None else member_sizes
        if groups is None:
            whole, share = shapely.area(members).sum(), weight / weight.sum()
        else:
            whole = shapely.area(groups)[member_of]
            share = weight / np.bincount(member_of, weights=weight)[member_of]
        member_error = (shapely.area(members) / (whole * share) - 1) * 100
        member_table["area_error_pct"] = member_error
        off = np.abs(member_error) > _AREA_WARNING_PCT
        if off.any():
            where = ""
            if by is not None:
                counts = pd.Series(gdf[by].to_numpy()[off]).value_counts()
                named = ", ".join(f"{key!r} ({n})" for key, n in counts.head(5).items())
                where = f", in {named}" + (f" and {len(counts) - 5} more groups" if len(counts) > 5 else "")
            of = "the total area" if by is None else "their group's area"
            warnings.warn(
                f"{int(off.sum())} of {len(members)} members miss their share of {of} by more than "
                f"{_AREA_WARNING_PCT:g} %{where}. See members['area_error_pct'].",
                UserWarning,
                stacklevel=2,
            )

    def output(table: pd.DataFrame, geometries: np.ndarray) -> gpd.GeoDataFrame:
        series = gpd.GeoSeries(geometries, index=table.index, crs=crs)
        if resolution.reprojected:
            series = resolution.backward(series)
        return gpd.GeoDataFrame(table, geometry=series)

    tables: dict[str, gpd.GeoDataFrame] = {}
    if outer is not None and by is not None and groups is not None:
        group_table = pd.DataFrame(index=keys)
        if group_sizes is not None:
            group_table[outer.size] = group_sizes.to_numpy()
        if outer.method in _methods.AREA_METHODS:
            area = shapely.area(groups)
            share = (
                np.full(len(keys), 1 / len(keys))
                if group_sizes is None
                else (group_sizes / group_sizes.sum()).to_numpy()
            )
            group_table["area_error_pct"] = (area / (area.sum() * share) - 1) * 100
        tables[by] = output(group_table, groups)
    return NestedCartogram(members=output(member_table, members), groups=tables, steps=records)

"""Creation of nested cartograms."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, cast

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from ..geo_utils.projection import resolve_projection
from ..geo_utils.validity import check_input
from .result import NestedCartogram, StepRecord
from .steps import Compact, Explode, Level

# Pairs of (outer, inner) cartogram types that are implemented
_PAIRS = {("voronoi", "voronoi")}

# A member whose area differs from its share of the group by more than this is reported, in percent
_AREA_WARNING_PCT = 5.0

# Relaxation steps of the repeated runs of a Voronoi level that missed its areas
_FALLBACK_N_ITER = (5, 0)


def _check_steps(gdf: gpd.GeoDataFrame, steps: Sequence[Any], one_step: bool | None) -> tuple[Level, Level]:
    """The outer and the inner level of *steps*. Raises for anything that cannot run, before anything is computed."""
    for step in steps:
        if not isinstance(step, Level | Explode | Compact):
            raise TypeError(f"steps must contain Level, Explode and Compact, got {type(step).__name__}")
    levels = [s for s in steps if isinstance(s, Level)]
    if len(levels) != 2:
        raise ValueError(f"A nested cartogram has two levels; steps contains {len(levels)}")
    outer, inner = levels
    if outer.by is None or inner.by is not None:
        raise ValueError(
            "The first Level is the groups and names them with by=<column>; the second Level is the members and has no by"
        )
    if (outer.method, inner.method) not in _PAIRS:
        supported = ", ".join(f"{a} + {b}" for a, b in sorted(_PAIRS))
        raise ValueError(f"{outer.method} + {inner.method} is not supported. Supported: {supported}")
    if one_step:
        raise ValueError(f"{outer.method} + {inner.method} is not available in one step; leave out one_step")

    by = outer.by
    if by not in gdf.columns:
        raise ValueError(f"Column {by!r} (by) not found in the input")
    missing = gdf[by].isna()
    if missing.any():
        raise ValueError(f"Column {by!r} (by) has no value in {int(missing.sum())} rows; every row needs a group")
    if inner.premorph is not None and inner.premorph is not False:
        raise ValueError("premorph belongs on the outer Level; members start from their positions in the group shape")
    if inner.data is not None:
        raise ValueError("data belongs on the outer Level; member sizes are columns of the input")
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
    together and each face of the result goes to the geometry that contains it.
    """
    if shapely.coverage_is_valid(geometries):
        return geometries
    bounds = shapely.total_bounds(geometries)
    grid = 1e-9 * max(bounds[2] - bounds[0], bounds[3] - bounds[1])
    snapped = shapely.set_precision(geometries, grid)
    lines = shapely.union_all(shapely.boundary(snapped), grid_size=grid)
    faces = shapely.get_parts(shapely.polygonize(list(shapely.get_parts(lines))))
    inside = shapely.point_on_surface(faces)
    face_index, owner = shapely.STRtree(snapped).query(inside, predicate="within")
    out = geometries.copy()
    for k in range(len(geometries)):
        mine = faces[face_index[owner == k]]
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


def _voronoi(gdf: gpd.GeoDataFrame, level: Level, weights: np.ndarray | None, **kwargs: Any) -> Any:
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

    The input rows are the members, for example counties, and a column assigns them to groups, for example states.
    ``steps`` holds two :class:`Level` objects, first the groups and then the members, and any number of
    :class:`Explode` and :class:`Compact` stages before, between or after them. The steps run in the given order.

    The group cartogram is computed from the union of the members of each group. The members are then placed in the new
    shape of their group by mapping the outline of the group to the outline of that shape, and the member cartogram
    runs inside it, so the areas of the members are set after the mapping.

    Parameters
    ----------
    gdf : GeoDataFrame
        Polygons of the members.
    steps : sequence of Level, Explode and Compact
        The pipeline. Supported pair of levels: Voronoi groups with Voronoi members. If groups overlap at the end and
        there is no ``Explode`` step, the overlap is removed; ``Explode(gap=False)`` turns that off.
    one_step : bool, optional
        Whether both levels are computed in one run. None takes the default for the pair of levels, and True raises
        for a pair that has no one-step method. Voronoi with Voronoi is computed one level after the other.
    projection : "auto", None or an equal-area CRS, default "auto"
        The coordinates the cartogram is computed in, as for ``create_voronoi_cartogram``, without the sphere. Results
        are in the coordinate system of the input.

    Returns
    -------
    NestedCartogram
        ``members`` and ``groups`` as GeoDataFrames with the final geometry, and ``steps`` with the cartogram objects
        of the levels.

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
    ...         Level("voronoi", size="Population"),
    ...     ],
    ... )
    >>> result.plot()
    """
    outer, inner = _check_steps(gdf, steps, one_step)
    by = outer.by
    assert by is not None  # noqa: S101
    keys = pd.Index(pd.unique(gdf[by]), name=by)
    group_sizes = _group_sizes(gdf, outer, keys)
    member_sizes = None
    if inner.size is not None:
        if inner.size not in gdf.columns:
            raise ValueError(f"Column {inner.size!r} (size of the members) not found in the input")
        member_sizes = _sizes(gdf[inner.size], inner.size, "Member").to_numpy()
    if outer.size is not None and inner.size is not None and outer.size != inner.size:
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
    member_of = keys.get_indexer(gdf[by])

    # What exists so far: the member geometries (input, then final), the group shapes once the outer level has run,
    # and the seeds, the positions of the members inside the group shapes.
    members = np.asarray(work.geometry.values, dtype=object).copy()
    groups: np.ndarray | None = None
    seeds: np.ndarray | None = None
    members_done = False
    groups_are_unions = False
    records: list[StepRecord] = []

    def frame(geometries: np.ndarray) -> gpd.GeoDataFrame:
        return gpd.GeoDataFrame(geometry=gpd.GeoSeries(geometries, crs=crs))

    def run_explode(step: Explode) -> None:
        nonlocal members, groups, seeds
        if step.gap is False:
            return
        if groups is None or members_done:
            grouped = frame(members).assign(_group=member_of)
            offsets = _explode_offsets(grouped, step, "_group")
            members = _translate(members, offsets)
            if groups is not None:
                first = np.array([np.flatnonzero(member_of == k)[0] for k in range(len(keys))])
                groups = _translate(groups, offsets[first])
        else:
            offsets = _explode_offsets(frame(groups), step, None)
            groups = _translate(groups, offsets)
            assert seeds is not None  # noqa: S101
            seeds = seeds + offsets[member_of]

    for step in steps:
        if isinstance(step, Explode):
            run_explode(step)
            records.append(StepRecord(step))
        elif isinstance(step, Compact):
            if groups is None or members_done:
                compacted = _compact(frame(members), step)
                members = np.asarray(compacted.to_geodataframe().geometry.values, dtype=object)
                groups_are_unions = members_done
            else:
                assert seeds is not None  # noqa: S101
                marks = gpd.GeoDataFrame(geometry=gpd.points_from_xy(*seeds.T), crs=crs)
                compacted = _compact(frame(groups), step, landmarks=marks)
                groups = np.asarray(compacted.to_geodataframe().geometry.values, dtype=object)
                seeds = shapely.get_coordinates(np.asarray(compacted.landmarks.geometry.values, dtype=object))
            records.append(StepRecord(step, compacted))
        elif step is outer:
            regions = [shapely.union_all(members[member_of == k]) for k in range(len(keys))]
            marks = gpd.GeoDataFrame(geometry=gpd.GeoSeries(shapely.point_on_surface(members), crs=crs))
            weights = None if group_sizes is None else group_sizes.to_numpy()
            result = _voronoi(
                frame(np.asarray(regions, dtype=object)),
                outer,
                weights,
                landmarks=marks,
                premorph=True if outer.premorph is None else outer.premorph,
            )
            groups = np.asarray(result.cells, dtype=object).copy()
            seeds = shapely.get_coordinates(np.asarray(result.landmarks.geometry.values, dtype=object))
            records.append(StepRecord(step, result))
        else:
            assert groups is not None and seeds is not None  # noqa: S101
            runs = {}
            for k, key in enumerate(keys):
                rows = np.flatnonzero(member_of == k)
                # The seeds of a Voronoi cartogram are the centroids of its input polygons
                radius = 1e-6 * np.sqrt(groups[k].area)
                starts = shapely.buffer(shapely.points(seeds[rows]), radius, quad_segs=1)
                weights = None if member_sizes is None else member_sizes[rows]
                runs[key] = _voronoi(frame(starts), inner, weights, boundary=groups[k])
                members[rows] = runs[key].cells
            members_done = True
            records.append(StepRecord(step, runs))

    assert groups is not None  # noqa: S101
    if groups_are_unions:
        groups = np.asarray([shapely.union_all(members[member_of == k]) for k in range(len(keys))], dtype=object)
    if not any(isinstance(s, Explode) for s in steps) and _overlapping(groups):
        step = Explode()
        run_explode(step)
        records.append(StepRecord(step))

    group_area = shapely.area(groups)
    group_share = (
        np.full(len(keys), 1 / len(keys)) if group_sizes is None else (group_sizes / group_sizes.sum()).to_numpy()
    )
    weight = np.ones(len(members)) if member_sizes is None else member_sizes
    member_share = weight / np.bincount(member_of, weights=weight)[member_of]
    member_error = (shapely.area(members) / (group_area[member_of] * member_share) - 1) * 100
    group_error = (group_area / (group_area.sum() * group_share) - 1) * 100

    off = np.abs(member_error) > _AREA_WARNING_PCT
    if off.any():
        where = pd.Series(gdf[by].to_numpy()[off]).value_counts()
        named = ", ".join(f"{key!r} ({n})" for key, n in where.head(5).items())
        more = f" and {len(where) - 5} more groups" if len(where) > 5 else ""
        warnings.warn(
            f"{int(off.sum())} of {len(members)} members miss their share of their group's area by more than "
            f"{_AREA_WARNING_PCT:g} %, in {named}{more}. See members['area_error_pct'].",
            UserWarning,
            stacklevel=2,
        )

    def output(table: pd.DataFrame, geometries: np.ndarray) -> gpd.GeoDataFrame:
        series = gpd.GeoSeries(geometries, index=table.index, crs=crs)
        if resolution.reprojected:
            series = resolution.backward(series)
        return gpd.GeoDataFrame(table, geometry=series)

    member_table = pd.DataFrame(gdf.drop(columns=gdf.geometry.name)).assign(area_error_pct=member_error)
    group_table = pd.DataFrame(index=keys)
    if group_sizes is not None:
        group_table[outer.size] = group_sizes.to_numpy()
    group_table["area_error_pct"] = group_error
    return NestedCartogram(
        members=output(member_table, members), groups={by: output(group_table, groups)}, steps=records
    )

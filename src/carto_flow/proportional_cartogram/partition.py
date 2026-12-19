"""
Batch geometry partitioning for GeoDataFrames.

This module provides the partition_geometries function for batch processing
of geometries in a GeoDataFrame using either shrinking or splitting methods.
Supports parallelization and progress bars.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

import geopandas as gpd
import numpy as np
import pandas as pd

from ..geo_utils.local import LocalProjections
from ..geo_utils.projection import resolve_projection
from ..geo_utils.validity import (
    collapsed_indices,
    collections_to_polygons,
    invalid_indices,
    reject_empty,
    reject_points_with_value,
    repair_polygons,
)
from .shrinking import shrink
from .splitting import Direction, split

if TYPE_CHECKING:
    from shapely.geometry.base import BaseGeometry

__all__ = ["partition_geometries"]


def _process_single_geometry(
    geom: BaseGeometry,
    full_fractions: list[float],
    method: Literal["shrink", "split"],
    n_columns: int,
    has_remainder: bool,
    # shrink params
    simplify: float | None,
    mode: Literal["area", "shell"],
    tol: float | None,
    isotropic: bool,
    # split params
    direction: Direction,
    alternate: bool,
    strategy: Literal["sequential", "treemap", "radial", "radial_treemap"],
    treemap_reference: list[float] | None = None,
    cuts: Literal["shape", "alternate"] = "shape",
    first_cut: Literal["angle", "ring"] = "angle",
) -> tuple[list[BaseGeometry], BaseGeometry | None]:
    """
    Process a single geometry with shrink or split method.

    Returns tuple of (column_parts, complement_part).
    complement_part is None if has_remainder is False.
    """

    def _make_empty():
        return geom.buffer(1e-10).buffer(-1e10)

    try:
        if method == "shrink":
            parts = shrink(
                geom,
                full_fractions,
                simplify=simplify,
                mode=mode,
                isotropic=isotropic,
                **({} if tol is None else {"tol": tol}),
            )
        else:  # method == "split"
            parts = split(
                geom,
                full_fractions,
                direction=direction,
                alternate=alternate,
                strategy=strategy,
                treemap_reference=treemap_reference,
                cuts=cuts,
                first_cut=first_cut,
            )
    except Exception:
        # Fallback: first column gets original, others get empty
        column_parts = [geom, *[_make_empty() for _ in range(n_columns - 1)]]
        complement_part = _make_empty() if has_remainder else None
        return column_parts, complement_part
    else:
        column_parts = parts[:n_columns]
        complement_part = parts[-1] if has_remainder else None
        return column_parts, complement_part


def partition_geometries(
    gdf: pd.DataFrame | gpd.GeoDataFrame,
    columns: str | Sequence[str],
    method: Literal["shrink", "split"] = "shrink",
    normalization: Literal["sum", "maximum", "row", None] = None,
    simplify: float | None = None,
    mode: Literal["area", "shell"] = "area",
    tol: float | None = None,
    direction: Direction = "vertical",
    alternate: bool = True,
    strategy: Literal["sequential", "treemap", "radial", "radial_treemap"] = "sequential",
    treemap_reference: Literal["mean", "equal"] | Sequence[float] | None = None,
    invert: bool = False,
    copy: bool = True,
    n_jobs: int = 1,
    progress: bool = False,
    isotropic: bool = False,
    projection: Any = "auto",
    cuts: Literal["shape", "alternate"] = "shape",
    first_cut: Literal["angle", "ring"] = "angle",
) -> gpd.GeoDataFrame:
    """
    Process geometries in a GeoDataFrame using either shrinking or splitting methods.

    This function applies geometric operations to all geometries in a GeoDataFrame
    based on values in one or more specified columns. Supports both single-fraction
    operations (one column) and multi-fraction operations (multiple columns for
    N-way splits/shrinks).

    Parameters
    ----------
    gdf : Union[pd.DataFrame, gpd.GeoDataFrame]
        Input DataFrame containing geometries.
    columns : str or Sequence[str]
        Column name(s) containing values to use for area scaling/splitting.

        - **Single string**: One fraction per geometry. Output includes the
          processed geometry and its complement.
        - **List of strings**: Multiple fractions per geometry (N-way split/shrink).
          Each column provides one fraction. Output includes N geometry columns
          (one per input column) plus a complement if fractions sum < 1.0.
    method : {'shrink', 'split'}, default='shrink'
        Processing method to apply:

        - **'shrink'**: Creates concentric shells from inside to outside.
          For N fractions, produces N parts (1 core + N-1 shells).
        - **'split'**: Divides geometries into parts with specified area ratios.
          For N fractions, produces N parts.
    normalization : {'sum', 'maximum', 'row', None}, default=None
        Normalization method for computing fractions:

        - **'sum'**: Normalize by sum of all row sums. Each value becomes
          value / (sum of all values across all columns and rows).
          All geometries will have remainders.
        - **'maximum'**: Normalize by maximum row sum. The geometry with the
          largest total gets no remainder; others are scaled proportionally.
        - **'row'**: Normalize each row independently to sum to 1.0. No remainders.
          Only valid for multiple columns.
        - **None**: Use values directly as fractions. Values should be in [0, 1]
          range and row sums must not exceed 1.0.
    simplify : float, optional
        Simplification tolerance (Douglas-Peucker). Only used with 'shrink' method.
    mode : {'area', 'shell'}, default='area'
        Interpretation mode for fractions (only used with 'shrink' method):

        - **'area'**: Fractions represent direct area ratios
        - **'shell'**: Fractions represent shell thickness ratios (squared for area)
    tol : float, optional
        Tolerance passed to the method. For 'shrink', the relative error of
        each part's area (default 0.01, see :func:`shrink`). Not used by
        'split', whose cuts are computed to give the requested areas.
    direction : {'vertical', 'horizontal'} or float, default='vertical'
        Direction of the first cut, or the direction in degrees in which the parts follow each other (only used
        with 'split' method, see :func:`split`).
    alternate : bool, default=True
        Whether to alternate direction for sequential splits (only used with
        'split' method and strategy='sequential').
    strategy : {'sequential', 'treemap', 'radial', 'radial_treemap'}, default='sequential'
        Splitting strategy for N-way splits (only used with 'split' method):

        - **'sequential'**: Parts are carved off one-by-one from edges.
        - **'treemap'**: Recursive binary partitioning for grid-like patterns.
        - **'radial'**: Slices around the centroid of each geometry, like a pie chart.
        - **'radial_treemap'**: A treemap in polar form, with cuts by angle and by ring (see :func:`split`).
    treemap_reference : {'mean', 'equal'} or Sequence[float], optional
        Only used when ``method='split'`` and ``strategy='treemap'``. Fixes the
        tree grouping structure so all geometries share the same spatial layout:

        - **'equal'**: Reference fractions are ``[1/N, …, 1/N]``. Produces a
          symmetric, count-balanced tree. Good when the typical distribution is
          unknown.
        - **'mean'**: Reference fractions are the column-wise mean across all rows.
          Reflects the dataset's typical distribution.
        - **Sequence[float]**: User-provided reference fractions (same length as
          the number of parts including any remainder column).

        In all cases, split ratios are still computed from each row's actual
        fractions, so part areas exactly match the data.
    invert : bool, default=False
        Whether to invert computed fractions (1 - fraction).
    copy : bool, default=True
        Whether to return a copy of the input DataFrame.
    n_jobs : int, default=1
        Number of parallel jobs for processing geometries.

        - **1**: Sequential processing (no parallelization)
        - **-1**: Use all available CPU cores
        - **n > 1**: Use n parallel workers

        Parallelization is beneficial for large datasets (>100 geometries).
        Requires joblib package for n_jobs != 1.
    progress : bool, default=False
        Whether to display a progress bar during processing.
        Requires tqdm package when enabled.
    isotropic : bool, default=False
        Erode in a frame where each geometry has equal spread in all
        directions (only used with 'shrink' method, see :func:`shrink`).
    projection : "auto", None, "sphere" or CRS, default "auto"
        The coordinates the cartogram is computed in. ``"auto"`` keeps data without a coordinate system or in an
        equal-area one as it is. Other data that fits in a cap of radius 80 degrees is computed in an equal-area
        projection centered on it, and larger data on the sphere: each region in its own equal-area
        projection, so that the areas are those on the earth. Each region must be smaller than a hemisphere. An equal-area CRS computes in that system,
        and None on the coordinates as given. The result is in the coordinate system of the input.
    cuts : {'shape', 'alternate'}, default='shape'
        For ``strategy='radial_treemap'``, how a cut after the first is chosen (see :func:`split`).
    first_cut : {'angle', 'ring'}, default='angle'
        For ``strategy='radial_treemap'``, the first cut.

    Returns
    -------
    gpd.GeoDataFrame
        GeoDataFrame with processed geometries. Output columns depend on input:

        - **Single column 'col'**: ``geometry_col``, ``geometry_complement``
        - **Multiple columns ['a', 'b', 'c']**: ``geometry_a``, ``geometry_b``,
          ``geometry_c``, and ``geometry_complement`` if any row has remainder.

        For shrink method with multiple columns, parts are ordered from innermost
        core to outermost shell (first column = core). For split method, parts
        correspond to each fraction.

    Raises
    ------
    ValueError
        If columns not found, contain invalid values, or row sums exceed 1.0
        when normalization is None.
    TypeError
        If input is not a pandas DataFrame or lacks geometry column.

    Notes
    -----
    **Normalization methods for multiple columns**:

    - **'sum'**: value / (sum of all row sums)
      - Preserves relative proportions both within and across geometries
      - Geometries with larger totals get more filled area
      - All geometries have remainders

    - **'maximum'**: value / (max row sum)
      - Row with largest total fills completely (no remainder)
      - Other rows scaled proportionally with remainders

    - **'row'**: value / (that row's sum)
      - Each geometry's fractions sum to 1.0, no remainders
      - Only considers relative proportions within each geometry

    Examples
    --------
    Single column shrinking:

    >>> import geopandas as gpd
    >>> from carto_flow.proportional_cartogram import partition_geometries
    >>>
    >>> from shapely.geometry import box
    >>> gdf = gpd.GeoDataFrame(
    ...     {'population': [1, 3], 'agriculture': [1, 2], 'industry': [2, 1], 'services': [1, 1],
    ...      'cat_a': [1, 2], 'cat_b': [2, 1]},
    ...     geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
    ... )
    >>> result = partition_geometries(gdf, 'population', normalization='sum')
    >>> # Output columns: geometry_population, geometry_complement

    Multi-column N-way splitting:

    >>> # Split each geometry into 3 parts based on sector values
    >>> result = partition_geometries(
    ...     gdf,
    ...     columns=['agriculture', 'industry', 'services'],
    ...     method='split',
    ...     normalization='row'
    ... )
    >>> # Output columns: geometry_agriculture, geometry_industry, geometry_services

    Multi-column shrinking with remainder:

    >>> # Shrink based on category values, keeping complement
    >>> result = partition_geometries(
    ...     gdf,
    ...     columns=['cat_a', 'cat_b'],
    ...     method='shrink',
    ...     normalization='maximum'
    ... )
    >>> # Output: geometry_cat_a (core), geometry_cat_b (outer shell),
    >>> #         geometry_complement (outermost unfilled area, if any row sum < 1.0)

    Parallel processing with progress bar:

    >>> result = partition_geometries(
    ...     gdf,
    ...     columns='population',
    ...     normalization='sum',
    ...     n_jobs=-1,      # Use all CPU cores
    ...     progress=True   # Show progress bar
    ... )
    """
    # --- Input validation ---
    if cuts not in ("shape", "alternate"):
        raise ValueError(f"cuts must be 'shape' or 'alternate', got {cuts!r}")
    if first_cut not in ("angle", "ring"):
        raise ValueError(f"first_cut must be 'angle' or 'ring', got {first_cut!r}")
    if method not in ["shrink", "split"]:
        raise ValueError(f"Invalid method '{method}'. Must be 'shrink' or 'split'.")

    if not isinstance(gdf, (pd.DataFrame, gpd.GeoDataFrame)):
        raise TypeError(f"Input must be a pandas DataFrame, got {type(gdf)}")

    # Ensure we have a GeoDataFrame
    if not isinstance(gdf, gpd.GeoDataFrame):
        if "geometry" not in gdf.columns:
            raise ValueError("DataFrame must contain a 'geometry' column with Shapely geometries")
        gdf = gpd.GeoDataFrame(gdf, geometry="geometry")

    reject_empty(gdf)
    gdf = collections_to_polygons(gdf)
    resolution = resolve_projection(gdf, projection)
    local = None
    if resolution.sphere:
        local = LocalProjections(gdf)
        gdf = local.frame
    else:
        gdf = resolution.forward(gdf)

    # Repair invalid (self-intersecting) polygons: they would give empty or wrong parts without an error.
    # A polygon collapsed to a point is a region without area, not an invalid one.
    invalid = np.setdiff1d(invalid_indices(gdf.geometry.values), collapsed_indices(gdf.geometry.values))
    if len(invalid):
        warnings.warn(
            f"{len(invalid)} geometries are not valid polygons (first rows {gdf.index[invalid[:5]].tolist()}); "
            "they are repaired with shapely.make_valid before partitioning.",
            UserWarning,
            stacklevel=2,
        )
        gdf = gdf.copy()
        gdf.geometry = repair_polygons(list(gdf.geometry.values), invalid)

    # Normalize columns parameter to list
    column_list = [columns] if isinstance(columns, str) else list(columns)

    if not column_list:
        raise ValueError("columns cannot be empty")

    is_multi_column = len(column_list) > 1

    # Validate columns exist and contain numeric data
    for col in column_list:
        if col not in gdf.columns:
            raise ValueError(f"Column '{col}' not found in DataFrame columns: {list(gdf.columns)}")
        if not pd.api.types.is_numeric_dtype(gdf[col]):
            raise ValueError(f"Column '{col}' must contain numeric values")
        if (gdf[col] < 0).any():
            raise ValueError(f"Column '{col}' contains negative values. All values must be non-negative.")
    reject_points_with_value(gdf, gdf[column_list].to_numpy(dtype=float))

    # Validate normalization parameter
    valid_normalizations = {"sum", "maximum", "row", None}
    if normalization not in valid_normalizations:
        raise ValueError(f"Invalid normalization '{normalization}'. Must be one of: {valid_normalizations}")

    if normalization == "row" and not is_multi_column:
        raise ValueError(
            "normalization='row' is only valid for multiple columns. For single column, use 'sum', 'maximum', or None."
        )

    # Create copy if requested
    result_gdf = gdf.copy() if copy else gdf

    # --- Extract values and compute fractions ---
    # Get values as 2D array: shape (n_geometries, n_columns)
    values = gdf[column_list].values.astype(float)

    # Compute row sums for normalization
    row_sums = values.sum(axis=1)

    # Check for all-zero rows
    zero_rows = row_sums == 0
    if zero_rows.all():
        raise ValueError("All rows have zero values across specified columns. Cannot compute meaningful fractions.")

    # Compute fractions based on normalization mode
    if normalization == "sum":
        # Normalize by sum of all row sums
        total_sum = row_sums.sum()
        if total_sum == 0:
            raise ValueError("Sum of all values is zero. Cannot normalize.")
        fractions = values / total_sum

    elif normalization == "maximum":
        # Normalize by maximum row sum
        max_row_sum = row_sums.max()
        if max_row_sum == 0:
            raise ValueError("Maximum row sum is zero. Cannot normalize.")
        fractions = values / max_row_sum

    elif normalization == "row":
        # Normalize each row to sum to 1.0
        # Handle zero rows by setting fractions to 0 (will produce points)
        fractions = np.zeros_like(values)
        nonzero_mask = row_sums > 0
        fractions[nonzero_mask] = values[nonzero_mask] / row_sums[nonzero_mask, np.newaxis]

    else:  # normalization is None
        # Use values directly as fractions
        fractions = values.copy()

    # Apply inversion if requested
    if invert:
        fractions = 1.0 - fractions
        fractions = np.clip(fractions, 0.0, 1.0)

    # --- Validate fractions ---
    # Check row sums don't exceed 1.0
    frac_row_sums = fractions.sum(axis=1)
    exceeds_one = frac_row_sums > 1.0 + 1e-9  # Small tolerance for floating point

    if exceeds_one.any():
        bad_indices = np.where(exceeds_one)[0]
        bad_sums = frac_row_sums[exceeds_one]
        raise ValueError(
            f"Row fractions exceed 1.0 at indices {bad_indices.tolist()} "
            f"(sums: {[round(s, 4) for s in bad_sums.tolist()]}). "
            f"Use normalization='row' to auto-normalize, "
            f"or ensure input values sum to <= 1.0 per row."
        )

    # Determine if we need a complement column
    # (any row has fractions summing to less than 1.0 - tolerance)
    has_remainder = (frac_row_sums < 1.0 - 1e-9).any()

    # Compute remainder fractions
    remainder_fractions = 1.0 - frac_row_sums
    remainder_fractions = np.clip(remainder_fractions, 0.0, 1.0)

    # --- Process geometries ---
    n_geometries = len(result_gdf)
    n_columns = len(column_list)

    # Prepare inputs for processing
    geometries = list(result_gdf.geometry)
    full_fractions_list = []
    for idx in range(n_geometries):
        row_fractions = fractions[idx]
        row_remainder = remainder_fractions[idx]
        if has_remainder:
            full_fractions_list.append([*row_fractions, row_remainder])
        else:
            full_fractions_list.append(list(row_fractions))

    # Compute fixed treemap reference fractions (once for all geometries)
    ref_fracs_for_split: list[float] | None = None
    if method == "split" and strategy == "treemap" and treemap_reference is not None:
        n_parts = len(full_fractions_list[0])
        if treemap_reference == "equal":
            ref_fracs_for_split = [1.0 / n_parts] * n_parts
        elif treemap_reference == "mean":
            ref_fracs_for_split = [
                sum(row[i] for row in full_fractions_list) / len(full_fractions_list) for i in range(n_parts)
            ]
            s = sum(ref_fracs_for_split)
            ref_fracs_for_split = [f / s for f in ref_fracs_for_split]
        else:
            ref_fracs_for_split = list(treemap_reference)
            if len(ref_fracs_for_split) != n_parts:
                raise ValueError(
                    f"treemap_reference has {len(ref_fracs_for_split)} values but "
                    f"expected {n_parts} (n_columns={n_columns}" + (" + 1 remainder" if has_remainder else "") + ")."
                )
            if any(f < 0 for f in ref_fracs_for_split):
                raise ValueError("treemap_reference values must be non-negative.")

    # Define processing function for a single geometry
    def process_one(geom, full_fracs):
        return _process_single_geometry(
            geom=geom,
            full_fractions=full_fracs,
            method=method,
            n_columns=n_columns,
            has_remainder=has_remainder,
            simplify=simplify,
            mode=mode,
            tol=tol,
            isotropic=isotropic,
            direction=direction,
            alternate=alternate,
            strategy=strategy,
            treemap_reference=ref_fracs_for_split,
            cuts=cuts,
            first_cut=first_cut,
        )

    # Process geometries (parallel or sequential)
    if n_jobs == 1:
        # Sequential processing
        if progress:
            try:
                from tqdm.auto import tqdm

                iterator = tqdm(
                    zip(geometries, full_fractions_list, strict=False),
                    total=n_geometries,
                    desc="Partitioning geometries",
                )
            except ImportError:
                warnings.warn(
                    "tqdm not installed. Install with 'pip install tqdm' for progress bars.",
                    UserWarning,
                    stacklevel=2,
                )
                iterator = zip(geometries, full_fractions_list, strict=False)
        else:
            iterator = zip(geometries, full_fractions_list, strict=False)

        results = [process_one(geom, fracs) for geom, fracs in iterator]
    else:
        # Parallel processing with joblib
        try:
            from joblib import Parallel, delayed
        except ImportError as e:
            raise ImportError("joblib is required for parallel processing. Install with 'pip install joblib'.") from e

        if progress:
            try:
                from tqdm.auto import tqdm

                results = Parallel(n_jobs=n_jobs)(
                    delayed(process_one)(geom, fracs)
                    for geom, fracs in tqdm(
                        zip(geometries, full_fractions_list, strict=False),
                        total=n_geometries,
                        desc="Partitioning geometries",
                    )
                )
            except ImportError:
                warnings.warn(
                    "tqdm not installed. Install with 'pip install tqdm' for progress bars.",
                    UserWarning,
                    stacklevel=2,
                )
                results = Parallel(n_jobs=n_jobs)(
                    delayed(process_one)(geom, fracs)
                    for geom, fracs in zip(geometries, full_fractions_list, strict=False)
                )
        else:
            results = Parallel(n_jobs=n_jobs)(
                delayed(process_one)(geom, fracs) for geom, fracs in zip(geometries, full_fractions_list, strict=False)
            )

    # Unpack results into output structure
    output_geoms: dict[str, list] = {col: [] for col in column_list}
    complement_geoms: list = []

    for column_parts, complement_part in results:
        for i, col in enumerate(column_list):
            output_geoms[col].append(column_parts[i])
        if has_remainder:
            complement_geoms.append(complement_part)

    # results are in the coordinate system of the input
    def restore(geoms: list) -> list:
        series = local.restore(geoms) if local is not None else gpd.GeoSeries(geoms, crs=resolution.crs)
        return list(resolution.backward(series))

    crs = result_gdf.crs
    if resolution.sphere or resolution.reprojected:
        crs = resolution.input_crs
        output_geoms = {col: restore(geoms) for col, geoms in output_geoms.items()}
        if has_remainder:
            complement_geoms = restore(complement_geoms)

    # --- Build output DataFrame ---
    # First geometry column becomes the active geometry
    first_col = column_list[0]
    result_gdf = result_gdf.set_geometry(gpd.GeoSeries(output_geoms[first_col], index=result_gdf.index, crs=crs))
    result_gdf = result_gdf.rename_geometry(f"geometry_{first_col}")

    # Add remaining geometry columns
    for col in column_list[1:]:
        result_gdf[f"geometry_{col}"] = gpd.GeoSeries(output_geoms[col], index=result_gdf.index, crs=crs)

    # Add complement column if needed
    if has_remainder:
        result_gdf["geometry_complement"] = gpd.GeoSeries(complement_geoms, index=result_gdf.index, crs=crs)

    result_gdf.attrs["projection"] = resolution.used
    return result_gdf

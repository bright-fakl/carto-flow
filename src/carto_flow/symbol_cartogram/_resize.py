"""New symbol sizes and gap for the tiles of a tile layout, for ``restyle`` and ``from_tilegram``.

The sizes are computed by the functions that the layout uses, so that they are those of creating the cartogram. The
tiles of the regions do not change.
"""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import NDArray

from .layouts.data_prep import (
    Sizing,
    _check_size_reference,
    _finite_sizes,
    _per_tile_sizes,
    _reference_factor,
    _region_sizes,
)
from .layouts.tiles._output import _tile_shares

if TYPE_CHECKING:
    from .layouts import LayoutResult
    from .layouts.layout_result import TileLayoutResult


def _sizing_of(result: TileLayoutResult) -> Sizing:
    """How *result* is sized; a result built from a document that was not sized has full tiles."""
    if result._sizing is not None:
        return result._sizing
    if result.document is None or result.counts is None:
        raise ValueError("The cartogram does not hold how its symbols were sized. Compute the layout again.")
    radius = float(result.metrics.algorithm.tile_size) / math.sqrt(math.pi)
    n_tiles = int(result.counts.sum())
    return Sizing(
        size=None,
        size_scale="sqrt",
        size_reference="max",
        size_clip=True,
        tile_size_expansion="copied",
        per_tile=bool(np.any(result.counts != 1)),
        unit_radius=radius,
        total_area=math.pi * radius**2 * n_tiles,
        coverage_radius=radius,
    )


def _values(source: Any, valid_mask: NDArray[np.bool_] | None, size: str, n_regions: int) -> NDArray[np.floating]:
    """The sizing column of the regions of the layout."""
    if source is None:
        raise ValueError("The cartogram has no data to take the sizes from.")
    if size not in source.columns:
        raise ValueError(f"Column '{size}' not found in GeoDataFrame")
    rows = source if valid_mask is None else source.loc[valid_mask]
    if len(rows) != n_regions:
        raise ValueError(f"The data has {len(rows)} rows for {n_regions} regions.")
    column = rows[size]
    if column.isna().any():
        missing = ", ".join(repr(label) for label in rows.index[column.isna().to_numpy()][:5])
        raise ValueError(f"Column '{size}' has no value for {int(column.isna().sum())} region(s): {missing}")
    return _finite_sizes(column.to_numpy(), size)


def _fill_scales(result: TileLayoutResult) -> NDArray[np.float64]:
    """The transform scale at which each symbol fills its tile."""
    n = len(result.transforms)
    if result.tile_symbols is None:
        return np.ones(n)
    if result.document is None:  # the sphere: a saved result holds the shapes of its tiles, not their sizes
        from .layouts.tiles._on_sphere import draw_tiles
        from .layouts.tiles._sphere_grid import build_grid

        assert result._grid is not None and result.assignments is not None  # noqa: S101
        grid = build_grid(*result._grid)
        tiles = result.assignments.tolist()
        symbols = draw_tiles(grid.centers[tiles], [grid.corners[t] for t in tiles])[0]
    else:
        symbols = result.tile_symbols
    return np.array([symbol.radius for symbol in symbols], dtype=float) / result.base_size


def _resized(
    result: TileLayoutResult, sizes: NDArray[np.floating], sizing: Sizing, counts: NDArray[np.intp]
) -> TileLayoutResult:
    """*result* with the symbols of *sizes* (per region, or per tile of *counts*) and the gap of *sizing*."""
    assert result.source_indices is not None  # noqa: S101
    n_regions = len(counts)
    by_region = np.zeros(n_regions)
    by_region[np.repeat(np.arange(n_regions), counts) if sizing.per_tile else slice(None)] = sizes
    shares = _tile_shares(by_region, sizing.coverage_radius, sizing.spacing)
    scales = shares[result.source_indices] * _fill_scales(result)
    return dataclasses.replace(
        result,
        sizes=sizes,
        transforms=[dataclasses.replace(t, scale=float(s)) for t, s in zip(result.transforms, scales, strict=True)],
        _sizing=sizing,
        _size_column=sizing.size if sizing.size is not None else result._size_column,
    )


def _resize(
    result: LayoutResult,
    source: Any,
    valid_mask: NDArray[np.bool_] | None,
    *,
    size: str | None = None,
    size_scale: Literal["sqrt", "linear", "log"] | None = None,
    size_reference: Literal["max", "mean"] | float | None = None,
    size_clip: bool | None = None,
    spacing: float | None = None,
) -> TileLayoutResult:
    """The layout result with the given settings in place of the earlier ones; None keeps a setting."""
    from .layouts.layout_result import TileLayoutResult
    from .layouts.tiles import TileLayoutOptions

    given: dict[str, Any] = {
        "size": size,
        "size_scale": size_scale,
        "size_reference": size_reference,
        "size_clip": size_clip,
        "spacing": spacing,
    }
    given = {name: value for name, value in given.items() if value is not None}
    if not isinstance(result, TileLayoutResult) or result.layout_type not in ("tiles", "tilegram"):
        raise ValueError(
            f"Cannot change {', '.join(given)}: only tile cartograms take size and gap settings after creation. "
            "In other layouts the sizes decide where the symbols are, so create the cartogram again. "
            "Styling and scale= work on every cartogram."
        )
    if size_reference is not None:
        _check_size_reference(size_reference)
        if not isinstance(size_reference, str):
            given["size_reference"] = float(size_reference)
    if spacing is not None:
        TileLayoutOptions(spacing=spacing).validate()
    sizing = dataclasses.replace(_sizing_of(result), **given)
    assert result.counts is not None  # noqa: S101 (a result with a sizing has counts)
    counts = result.counts

    # The sizes stay, as they are, when only the gap changes.
    if set(given) == {"spacing"} and result._sizing is not None:
        return _resized(result, result.sizes, sizing, counts)

    n_regions = len(counts)
    values = None if sizing.size is None else _values(source, valid_mask, sizing.size, n_regions)
    sizes, reference = _region_sizes(values, n_regions, sizing.size_scale, sizing.size_reference, sizing.size_clip)
    if sizing.per_tile:
        sizes = _per_tile_sizes(sizes, np.repeat(np.arange(n_regions), counts), counts, sizing.tile_size_expansion)
    if sizes.size:  # a document may assign no tile at all
        sizes = sizes * _reference_factor(sizes, reference, sizing.unit_radius, sizing.total_area)
    return _resized(result, sizes, sizing, counts)

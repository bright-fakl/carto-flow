"""Public function of the compaction."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import shapely

from ..geo_utils.validity import check_input
from .engine import compact

if TYPE_CHECKING:
    import geopandas as gpd
    from numpy.typing import ArrayLike

__all__ = ["compact_coverage"]

_AREA_TOLERANCE = 0.01
_MAX_AREA_CHANGE = 1.5  # larger requested changes of a region's area distort the shapes and change neighbors


def compact_coverage(
    gdf: gpd.GeoDataFrame,
    strength: float = 0.3,
    coast_weight: float = 30.0,
    stickiness: float = 1.0,
    allow_split: bool = False,
    cut_thin_arms: bool = True,
    *,
    target_areas: str | ArrayLike | None = None,
) -> gpd.GeoDataFrame:
    """Make the regions of a polygon coverage more compact while holding their areas.

    The shared borders and the coast move as if under surface tension: boundaries shorten and regions become
    rounder, while every region keeps its area. Borders that become very short are released, so some neighbors part
    and others meet, and thin arms are cut back.

    Parameters
    ----------
    gdf : GeoDataFrame
        Polygons or multipolygons that form a coverage: no overlaps, and neighbors share their borders exactly. Use a
        projected coordinate system.
    strength : float, default=0.3
        Greater than 0 and at most 1: the weight of boundary tension against the pull of every point toward its
        original position, which has the weight ``1 - strength``.
    coast_weight : float, default=30.0
        Additional pull of the coast toward the original outline, 0 or more. Large values keep coastline detail and
        limit compaction.
    stickiness : float, default=1.0
        Between 0 and 1: how strongly neighbors cling to each other. With 1 a shared border costs as much as a
        stretch of coast; lower values raise the cost of shared borders, so that they shorten and are released sooner.
    allow_split : bool, default=False
        Whether the last land connection between two regions may be broken.
    cut_thin_arms : bool, default=True
        Whether thin arms are cut: a releasable border along the arm is released, or the arm is drawn back. With
        False, thin parts stay as far as tension leaves them thin, and only borders that become very short are released.
    target_areas : str or array-like, optional
        Advanced. Column name, or one positive value per row, to which the areas are made proportional; the total
        area stays that of the input. For adjustments of areas that are already close, such as the remaining errors
        of a flow cartogram. It does not replace a cartogram algorithm: large changes distort the shapes and change
        neighbors. By default every region keeps its area.

    Returns
    -------
    GeoDataFrame
        A copy of ``gdf`` with the compacted geometries.

    Raises
    ------
    ValueError
        For empty, invalid or non-polygon geometries, unusable target values, or parameters out of range.

    Warns
    -----
    UserWarning
        If the input is not a clean coverage or in geographic coordinates, if ``target_areas`` changes the area of a
        region by more than a factor of 1.5, or if a region misses its area by more than 1 %.

    Notes
    -----
    Coastlines and borders are resampled at about 1/20 of the square root of the mean region area, so finer detail is
    lost. Small detached parts (below 1 % of their region) keep their shape and follow the nearby land, to the nearest free water. The
    method is meant for maps of the size of countries or states; run time grows faster than linearly with the number
    of regions.

    Thin arms are cut whatever the strength. With weak compaction, thin parts that the input already has are cut
    before tension has widened them, so a gentle setting can change more neighbors than a moderate one;
    ``cut_thin_arms=False`` prevents this.

    Examples
    --------
    >>> from carto_flow import compact_coverage
    >>> compacted = compact_coverage(states, strength=0.3)  # doctest: +SKIP
    """
    if not 0 < strength <= 1:
        raise ValueError(f"strength must be greater than 0 and at most 1, got {strength}")
    if not coast_weight >= 0:
        raise ValueError(f"coast_weight must be 0 or more, got {coast_weight}")
    if not 0 <= stickiness <= 1:
        raise ValueError(f"stickiness must be between 0 and 1, got {stickiness}")
    if len(gdf) == 0:
        raise ValueError("gdf has no rows")
    values: Any = target_areas
    if target_areas is not None and not isinstance(target_areas, str):
        values = np.asarray(target_areas)
        if values.shape != (len(gdf),):
            raise ValueError(f"target_areas needs one value per row: got {values.shape} for {len(gdf)} rows")
    check_input(gdf, values, coverage=True)
    geometries = shapely.force_2d(np.asarray(gdf.geometry.values, dtype=object))
    if not np.isin(shapely.get_type_id(geometries), (3, 6)).all():
        raise ValueError("compact_coverage needs Polygon or MultiPolygon geometries")
    areas = shapely.area(geometries)
    if target_areas is None:
        targets = areas
    else:
        values = np.asarray(gdf[values] if isinstance(values, str) else values, dtype=float)
        targets = values / values.sum() * areas.sum()
        change = np.maximum(targets / areas, areas / targets)
        if change.max() > _MAX_AREA_CHANGE:
            worst = int(np.argmax(change))
            warnings.warn(
                f"target_areas changes the area of {int((change > _MAX_AREA_CHANGE).sum())} of {len(gdf)} regions by "
                f"more than a factor of {_MAX_AREA_CHANGE} (most: row {gdf.index[worst]!r}, "
                f"{targets[worst] / areas[worst]:.2f} times its area). Expect distorted shapes and changed neighbors; "
                "compact_coverage is meant for areas that are already close, for example after a flow cartogram.",
                UserWarning,
                stacklevel=2,
            )

    result = compact(list(geometries), targets, strength, coast_weight, stickiness, allow_split, cut_thin_arms)

    errors = np.abs(shapely.area(np.asarray(result.geometries, dtype=object)) / targets - 1)
    if errors.max() > _AREA_TOLERANCE:
        worst = int(np.argmax(errors))
        warnings.warn(
            f"{int((errors > _AREA_TOLERANCE).sum())} of {len(gdf)} regions miss their area by more than "
            f"{_AREA_TOLERANCE:.0%} (worst: row {gdf.index[worst]!r}, {errors[worst]:.1%}).",
            UserWarning,
            stacklevel=2,
        )
    out = gdf.copy()
    out[out.geometry.name] = type(gdf.geometry)(result.geometries, index=gdf.index, crs=gdf.crs)
    return out

"""The ``aspect`` argument of ``create_layout``: a width / height ratio for every symbol.

The argument is a number (the same ratio for all), the name of a column, an array with one ratio per region, or one of
the names in `GEOMETRY_ASPECTS`, which derive the ratio from the polygon of each region.

Examples
--------
>>> import numpy as np
>>> from shapely.geometry import box
>>> regions = [box(0, 0, 4, 2), box(0, 0, 1, 10)]
>>> geometry_aspects(regions, "geometry").tolist()
[2.0, 0.1]
>>> geometry_aspects(regions, "bbox").round(3).tolist()  # clipped to 1/3 .. 3
[2.0, 0.333]
>>> geometry_aspects(regions, "moments").round(3).tolist()
[2.0, 0.333]
"""

from __future__ import annotations

import numbers
from typing import Any

import numpy as np
from numpy.typing import NDArray

#: Names of the ratios derived from the polygon of each region: the bounding box of the largest polygon of the region
#: (not clipped), the bounding box of the whole region and the second moments of its area (both clipped to
#: `ASPECT_RANGE`).
GEOMETRY_ASPECTS = ("geometry", "bbox", "moments")
#: Range of the ratios of ``"bbox"`` and ``"moments"``: a region that is spread out or has far parts would
#: otherwise get a symbol that is many times wider than tall.
ASPECT_RANGE = (1 / 3, 3.0)


def is_geometry_aspect(aspect: Any) -> bool:
    """Whether *aspect* is one of `GEOMETRY_ASPECTS`."""
    return isinstance(aspect, str) and aspect in GEOMETRY_ASPECTS


def is_unit_aspect(aspect: Any) -> bool:
    """Whether *aspect* is given and certainly 1 for every symbol (a number or an array), or not given at all."""
    if aspect is None:
        return True
    if isinstance(aspect, str):
        return False
    try:
        return bool(np.all(np.asarray(aspect, dtype=float) == 1.0))
    except (TypeError, ValueError):
        return False


def check_aspect_value(aspect: Any) -> None:
    """Raise for a number that is not a finite positive ratio, or a bool; other kinds of *aspect* pass."""
    if isinstance(aspect, bool):
        raise TypeError(f"aspect must be a positive number, a column, an array or one of {GEOMETRY_ASPECTS}")
    if isinstance(aspect, numbers.Real) and not (np.isfinite(float(aspect)) and float(aspect) > 0):
        raise ValueError(f"aspect must be finite and positive, got {aspect!r}")


def check_aspect_for_points(aspect: Any, point_input: bool) -> None:
    """Raise if *aspect* is derived from polygons and the input is points."""
    if point_input and is_geometry_aspect(aspect):
        raise ValueError(
            f"aspect={aspect!r} is derived from the polygon of each region, which point input does not have; "
            "pass a number, a column or an array of ratios"
        )


def split_aspect(aspect: Any, gdf: Any) -> tuple[str | None, NDArray[np.floating] | None]:
    """Read the ``aspect`` argument for the rows of *gdf*.

    Returns
    -------
    name, values
        ``(name, None)`` for a name in `GEOMETRY_ASPECTS`, which `region_aspects` computes once the rows of the layout
        are known; ``(None, values)`` with one value per row of *gdf* for a number, a column or an array;
        ``(None, None)`` if *aspect* is None.
    """
    if aspect is None:
        return None, None
    check_aspect_value(aspect)
    if isinstance(aspect, str):
        if aspect in GEOMETRY_ASPECTS:
            return aspect, None
        if aspect not in gdf.columns:
            raise ValueError(
                f"aspect={aspect!r} is neither a column of the GeoDataFrame nor one of {', '.join(GEOMETRY_ASPECTS)}"
            )
        values = gdf[aspect]
    elif isinstance(aspect, numbers.Real):
        return None, np.full(len(gdf), float(aspect))
    else:
        values = aspect
    try:
        out: NDArray[np.floating] = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        raise TypeError(
            f"aspect must be a number, a column, an array of numbers or one of {GEOMETRY_ASPECTS}, got {aspect!r}"
        ) from None
    if out.shape != (len(gdf),):
        raise ValueError(f"aspect has shape {out.shape}, but one ratio per row is needed: ({len(gdf)},)")
    return None, out


def region_aspects(
    name: str | None, values: NDArray[np.floating] | None, geometries: Any
) -> NDArray[np.floating] | None:
    """The ratio of each region of the layout: *values* checked, or the ratios *name* derives from *geometries*."""
    if name is not None:
        return geometry_aspects(geometries, name)
    if values is None:
        return None
    bad = ~(np.isfinite(values) & (values > 0))
    if bad.any():
        raise ValueError(f"aspect must be finite and positive; {int(bad.sum())} of {len(values)} values are not")
    return values


def geometry_aspects(geometries: Any, source: str) -> NDArray[np.floating]:
    """Width / height of each region, derived from its polygon.

    Parameters
    ----------
    geometries : sequence of Polygon or MultiPolygon
        The regions.
    source : {"geometry", "bbox", "moments"}
        ``"geometry"``: the bounding box of the largest polygon of the region. ``"bbox"``: the bounding box of the
        whole region, clipped to `ASPECT_RANGE`. ``"moments"``: the square root of the ratio of the second moments of
        the area about the horizontal and the vertical axis through the centroid (the ratio of the sides for a
        rectangle), clipped to `ASPECT_RANGE`. A region without extent has the ratio 1.

    Returns
    -------
    (n,) array
    """
    if source not in GEOMETRY_ASPECTS:
        raise ValueError(f"Unknown aspect {source!r}: use one of {', '.join(GEOMETRY_ASPECTS)}")
    out: NDArray[np.floating] = np.ones(len(geometries))
    for k, geometry in enumerate(geometries):
        if source == "geometry":
            parts = list(getattr(geometry, "geoms", [geometry]))
            out[k] = _bounds_ratio(max(parts, key=lambda p: p.area).bounds) if parts else 1.0
        elif source == "bbox":
            out[k] = _bounds_ratio(geometry.bounds) if not geometry.is_empty else 1.0
        else:
            out[k] = _moments_ratio(geometry)
    if source != "geometry":
        out = np.clip(out, *ASPECT_RANGE)
    return out


def _bounds_ratio(bounds: tuple[float, float, float, float]) -> float:
    width, height = bounds[2] - bounds[0], bounds[3] - bounds[1]
    return float(width / height) if width > 0 and height > 0 else 1.0


def _moments_ratio(geometry: Any) -> float:
    """``sqrt(var_x / var_y)`` of the area of *geometry* (Green's theorem over its rings, holes subtracted)."""
    if geometry.is_empty:
        return 1.0
    x0, y0, x1, y1 = geometry.bounds
    center = np.array([(x0 + x1) / 2, (y0 + y1) / 2])  # keeps the sums small for projected coordinates
    totals: NDArray[np.floating] = np.zeros(5)  # area, integrals of x, y, x^2, y^2
    for polygon in getattr(geometry, "geoms", [geometry]):
        for ring, sign in [(polygon.exterior, 1.0), *((r, -1.0) for r in polygon.interiors)]:
            xy = np.asarray(ring.coords)[:, :2] - center
            x, y = xy[:-1, 0], xy[:-1, 1]
            xn, yn = xy[1:, 0], xy[1:, 1]
            cross = x * yn - xn * y
            area = cross.sum() / 2
            if area == 0:
                continue
            moments = np.array([
                area,
                ((x + xn) * cross).sum() / 6,
                ((y + yn) * cross).sum() / 6,
                ((x * x + x * xn + xn * xn) * cross).sum() / 12,
                ((y * y + y * yn + yn * yn) * cross).sum() / 12,
            ])
            totals += sign * np.sign(area) * moments  # the sign of the ring's orientation cancels
    area = totals[0]
    if area <= 0:
        return 1.0
    var_x = totals[3] / area - (totals[1] / area) ** 2
    var_y = totals[4] / area - (totals[2] / area) ** 2
    return float(np.sqrt(var_x / var_y)) if var_x > 0 and var_y > 0 else 1.0

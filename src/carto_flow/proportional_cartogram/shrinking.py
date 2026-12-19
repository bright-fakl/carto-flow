"""
Geometry shrinking utilities.

This module provides functions for shrinking geometries to create concentric
shells with specified area fractions. Uses numerical root finding to achieve
precise area targets.
"""

from __future__ import annotations

import functools
import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

import numpy as np
import shapely
from shapely.geometry.polygon import orient

from ..geo_utils.validity import is_point_polygon, point_polygon
from ._inset import _incircle_center, _Inset

if TYPE_CHECKING:
    from shapely.geometry import Polygon
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

__all__ = ["shrink"]


def _isotropic_frame(geom: BaseGeometry) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Centroid and the linear maps (forward, inverse) that equalize the spread of ``geom``.

    The forward map is the inverse square root of the covariance matrix of the
    area distribution, so the mapped geometry has the same extent in every
    direction. Returns ``None`` when the covariance is degenerate.
    """
    # Accumulate area and first and second moments from the polygon edges
    # (shoelace formulas), relative to the center of the bounding box so that
    # large coordinates do not cost precision in the second moments.
    xmin, ymin, xmax, ymax = geom.bounds
    origin = np.array([(xmin + xmax) / 2, (ymin + ymax) / 2])
    area = sx = sy = sxx = syy = sxy = 0.0
    for part in shapely.get_parts(geom):
        if part.geom_type != "Polygon" or part.is_empty:
            continue
        # Counter-clockwise exterior and clockwise holes: holes get negative
        # contributions and subtract on their own.
        part = orient(part, 1.0)
        for ring in (part.exterior, *part.interiors):
            x0, y0 = (np.asarray(ring.coords)[:-1] - origin).T
            x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
            cross = x0 * y1 - x1 * y0  # twice the signed area of each edge's triangle to the origin
            area += cross.sum() / 2
            sx += ((x0 + x1) * cross).sum() / 6  # integral of x over the area
            sy += ((y0 + y1) * cross).sum() / 6  # integral of y
            sxx += ((x0**2 + x0 * x1 + x1**2) * cross).sum() / 12  # integral of x^2
            syy += ((y0**2 + y0 * y1 + y1**2) * cross).sum() / 12  # integral of y^2
            sxy += ((x0 * y1 + 2 * x0 * y0 + 2 * x1 * y1 + x1 * y0) * cross).sum() / 24  # integral of x*y
    if not area > 0:
        return None

    # Centroid, and covariance of the area distribution: second moments per
    # unit area minus the squared mean.
    mean = np.array([sx / area, sy / area])
    cov = np.array([[sxx / area, sxy / area], [sxy / area, syy / area]]) - np.outer(mean, mean)

    # Whitening: with cov = V diag(w) V^T, the map V diag(w^-1/2) V^T gives the
    # mapped geometry unit covariance (equal spread in every direction) without
    # rotating it. Its inverse maps the eroded part back.
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    if not eigenvalues[0] > 1e-12 * eigenvalues[1]:
        return None  # (nearly) a line: no meaningful isotropic frame
    forward = eigenvectors @ np.diag(eigenvalues**-0.5) @ eigenvectors.T
    inverse = eigenvectors @ np.diag(eigenvalues**0.5) @ eigenvectors.T
    return origin + mean, forward, inverse


def _polygonal(geom: BaseGeometry) -> BaseGeometry:
    """*geom*, or for a ``GeometryCollection`` the union of the polygons in it, however deeply they are nested."""
    if geom.geom_type != "GeometryCollection":
        return geom
    parts = shapely.get_parts(geom)
    while (shapely.get_type_id(parts) >= shapely.GeometryType.MULTIPOINT).any():
        parts = shapely.get_parts(parts)
    return shapely.union_all(parts[shapely.get_type_id(parts) == shapely.GeometryType.POLYGON])


def _points_for_zero_parts(*, one_share_list_is_whole: bool):
    """Return parts of fraction zero as polygons collapsed to a point, for :func:`shrink` and ``split``.

    A geometry that is itself such a point has no area to divide: every part is a point. An empty geometry raises.

    A single fraction is a division in two. With *one_share_list_is_whole*, a list holding only the fraction 1 is
    instead one part, which is the whole.
    """

    def decorate(func):
        @functools.wraps(func)
        def wrapper(geom, fractions, *args, **kwargs):
            if geom is not None:
                geom = _polygonal(geom)
            if geom is None or geom.is_empty:
                raise ValueError("geom is empty; it has no position and no area to divide")
            single = isinstance(fractions, (int, float))
            values = [float(fractions)] if single else [float(f) for f in fractions]
            whole = one_share_list_is_whole and not single and abs(sum(values) - 1.0) < 1e-9
            if len(values) == 1 and not whole:
                values = [values[0], 1.0 - values[0]]
            if is_point_polygon(geom):
                return [geom] * len(values)
            parts = func(geom, fractions, *args, **kwargs)
            total = sum(values)
            return [
                point_polygon(geom) if (total == 0 or value / total < 1e-9) and not part.area > 0 else part
                for part, value in zip(parts, values, strict=True)
            ]

        return wrapper

    return decorate


def _scaled_rings(
    geom: BaseGeometry, center: np.ndarray, fractions: list[float], mode: Literal["area", "shell"]
) -> list[BaseGeometry]:
    """
    Internal: The core and shells of a geometry with an incircle around *center*, all at once.

    Every ring between two parts is the outline scaled about the center. *fractions* are those of the parts from
    the core outwards and sum to 1.
    """
    outline = shapely.get_coordinates(orient(geom, 1.0).exterior)
    shares = np.minimum(np.cumsum(fractions), 1.0)
    factors = shares if mode == "shell" else np.sqrt(shares)
    parts: list[BaseGeometry] = []
    inner: np.ndarray | None = None
    for fraction, factor in zip(fractions, factors, strict=True):
        if fraction < 1e-9:
            parts.append(geom.buffer(1e-10).buffer(-1e10))  # empty
            continue
        whole = factor > 1 - 1e-12
        ring = outline if whole else center + factor * (outline - center)
        if inner is None:
            parts.append(geom if whole else Polygon(ring))
        else:
            parts.append(Polygon(ring, [inner[::-1]]))
        inner = ring
    return parts


def _shrink_single(
    geom: BaseGeometry,
    fraction: float,
    simplify: float | None = None,
    mode: Literal["area", "shell"] = "area",
    tol: float = 0.01,
    isotropic: bool = False,
    scaled: bool = True,
) -> tuple[BaseGeometry, BaseGeometry]:
    """
    Internal: Shrink a geometry to a specified area fraction.

    Uses an inward buffer of the width found by _Inset. Called by shrink() for
    single-fraction operations.

    Parameters
    ----------
    geom : BaseGeometry
        Input geometry to shrink.
    fraction : float
        Target area fraction in [0, 1].
    simplify : float, optional
        Simplification tolerance (Visvalingam-Whyatt via coverage_simplify).
    mode : {'area', 'shell'}
        'area' for direct fraction, 'shell' squares the fraction.
    tol : float
        Relative tolerance on the area of the shrunken geometry.
    isotropic : bool
        Erode in a frame where the geometry has equal spread in all directions.
    scaled : bool, optional
        False where *geom* is known to have no incircle, so that it is not tested for one.

    Returns
    -------
    tuple[BaseGeometry, BaseGeometry]
        (shrunken_geometry, shell_geometry)
    """
    # Input validation for fraction
    if not (0.0 <= fraction <= 1.0):
        raise ValueError(f"fraction must be in range [0, 1], got {fraction}")

    # Handle edge cases
    if fraction == 0.0:
        # Return empty geometry of the same type
        # Strategy: First expand slightly, then shrink massively to guarantee empty result
        # Direct large negative buffer on some geometries may not fully eliminate them
        # due to floating point precision or complex boundary conditions
        shrunken_geom = geom.buffer(1e-10).buffer(-1e10)  # Create empty geometry
        shell_geom = geom  # Shell is the entire original geometry
        return shrunken_geom, shell_geom
    elif fraction == 1.0:
        shrunken_geom = geom  # Return original geometry unchanged
        shell_geom = geom.buffer(1e-10).buffer(-1e10)  # Create empty geometry
        return shrunken_geom, shell_geom

    if mode == "shell":
        fraction = fraction**2

    # Input validation for simplify
    if simplify is not None:
        if not isinstance(simplify, (int, float)) or simplify <= 0:
            raise ValueError(f"simplify must be a positive number, got {simplify}")
        # Check if simplify is reasonable compared to geometry size
        xmin, ymin, xmax, ymax = geom.bounds
        shortest_edge = min(xmax - xmin, ymax - ymin)
        if simplify > shortest_edge * 0.5:  # More than 50% of shortest edge
            warnings.warn(
                f"simplify tolerance ({simplify}) is large compared to geometry size "
                f"({shortest_edge}). Consider using a smaller value.",
                UserWarning,
                stacklevel=2,
            )

    # Apply simplification if requested
    working_geom = shapely.coverage_simplify(geom, simplify) if simplify else geom

    # Optionally erode in a frame where the geometry is isotropic. A linear map
    # scales all areas by the same factor, so the area fraction is unchanged.
    frame = _isotropic_frame(working_geom) if isotropic else None
    solve_geom = working_geom
    if frame is not None:
        center, forward, _ = frame
        solve_geom = shapely.transform(working_geom, lambda points: (points - center) @ forward.T)

    # Compute target area
    target_area = fraction * solve_geom.area

    # The buffer is accepted once its relative area error is below tol
    shrunken, error = _Inset(solve_geom, scaled=scaled).core(target_area, tol * target_area)
    if abs(error) > tol * target_area:
        warnings.warn(
            f"shrink reached area error {error / target_area:+.2e} for fraction {fraction}, above tol={tol}.",
            UserWarning,
            stacklevel=3,
        )

    shrunken_geom = shrunken
    if frame is not None:
        center, _, inverse = frame
        shrunken_geom = shapely.transform(shrunken, lambda points: points @ inverse.T + center)
    shell_geom = working_geom.difference(shrunken_geom)
    return shrunken_geom, shell_geom


@_points_for_zero_parts(one_share_list_is_whole=False)
def shrink(
    geom: BaseGeometry,
    fractions: float | Sequence[float],
    simplify: float | None = None,
    mode: Literal["area", "shell"] = "area",
    tol: float = 0.01,
    isotropic: bool = False,
) -> list[BaseGeometry]:
    """
    Shrink a geometry to create concentric shells with specified area fractions.

    This function reduces a geometry's area by creating one or more concentric
    shells. For N fractions, it creates N parts: 1 innermost core plus N-1
    shells expanding outward.

    Parameters
    ----------
    geom : shapely.geometry.base.BaseGeometry
        Input geometry to shrink. Can be Polygon, MultiPolygon, or any
        geometry that supports buffer operations. Of a GeometryCollection only the polygons are used.
    fractions : float or Sequence[float]
        Target area fractions for each part.

        - **Single float**: Shrink to one target fraction, returning [core, shell]
          where core has area fraction and shell has area (1-fraction).
          Must be in range [0, 1].
        - **Sequence of floats**: Create N parts. Values represent the area
          fraction of each part from inside to outside (core first).
          Values should be non-negative and sum to approximately 1.0.
          Example: [0.25, 0.25, 0.25, 0.25] creates 1 core + 3 shells, each 25%.
    simplify : float, optional
        Simplification tolerance (Visvalingam-Whyatt via ``shapely.coverage_simplify``).
        Applied before shrinking to reduce numerical artifacts from highly detailed boundaries.
    mode : {'area', 'shell'}, default='area'
        Interpretation mode for fractions:

        - **'area'**: Fractions represent direct area ratios
        - **'shell'**: Fractions represent shell thickness ratios (squared for area)
    tol : float, default=0.01
        Relative tolerance on the area of each shrunken part: the buffer
        distance is refined until ``abs(area / target_area - 1) < tol``.
        A warning is issued if the tolerance cannot be reached.
    isotropic : bool, default=False
        Erode in a coordinate frame where the geometry has equal spread in all
        directions (a linear map by the inverse square root of its area
        covariance, undone afterwards). An elongated geometry then shrinks to
        a part with the proportions of the original instead of a thin strip
        along its long axis. Parts are still intersections of the original
        geometry, so its outer boundary is unchanged. Shapes with strongly
        curved or concave boundaries can still produce thin parts.

    Returns
    -------
    list[BaseGeometry]
        List of geometry parts from innermost to outermost. Each part
        corresponds positionally to its input fraction (``fractions[i]``
        maps to ``parts[i]``), consistent with :func:`split`.

        - For single float f: returns [core, shell] where core has area
          f*original and shell has area (1-f)*original.
        - For sequence of N values: returns N geometries [part_0, ..., part_{N-1}]
          where part_0 is the innermost core and part_{N-1} is the outermost shell.
        - A zero fraction gives a polygon collapsed to a point (zero area) in the corresponding position.

    Raises
    ------
    ValueError
        If fractions are negative or don't sum to ~1.
    TypeError
        If geom is not a valid Shapely geometry

    Examples
    --------
    Single shrink (binary):

    >>> from shapely.geometry import Polygon
    >>> from carto_flow.proportional_cartogram import shrink
    >>>
    >>> square = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
    >>> parts = shrink(square, 0.5)
    >>> len(parts)  # [core, shell]
    2
    >>> print(f"Core area: {parts[0].area:.1f}")
    Core area: 50.0
    >>> print(f"Shell area: {parts[1].area:.1f}")
    Shell area: 50.0

    Create concentric shells with equal fractions:

    >>> # 4 equal parts: core + 3 shells (25% each)
    >>> parts = shrink(square, [0.25, 0.25, 0.25, 0.25])
    >>> len(parts)  # 4 parts
    4
    >>> [round(p.area, 1) for p in parts]
    [25.0, 25.0, 25.0, 25.0]

    Unequal shells (core first):

    >>> # Core 20%, middle shell 30%, outer shell 50%
    >>> parts = shrink(square, [0.2, 0.3, 0.5])
    >>> print(f"Core area: {parts[0].area:.1f}")
    Core area: 20.0

    Shell mode for thickness-based shrinking:

    >>> parts = shrink(square, [0.5, 0.5], mode='shell')
    >>> # Areas will be based on squared fractions
    """

    def _make_empty() -> BaseGeometry:
        """Create an empty geometry."""
        return geom.buffer(1e-10).buffer(-1e10)

    # Handle single fraction (binary shrink)
    # A shape with an incircle has all its rings at once; with simplify or isotropic the shape that is shrunk is
    # not the one given
    plain = simplify is None and not isotropic

    if isinstance(fractions, (int, float)):
        fraction = float(fractions)
        center = _incircle_center(geom) if plain else None
        if center is not None and 0.0 <= fraction <= 1.0:
            return _scaled_rings(geom, center, [fraction, 1.0 - fraction], mode)
        # _shrink_single returns (shrunken_core, shell)
        core, shell = _shrink_single(
            geom, fraction, simplify=simplify, mode=mode, tol=tol, isotropic=isotropic, scaled=not plain
        )
        # Return [core, shell] - core has area fraction, shell has area (1-fraction)
        return [core, shell]

    # Convert to list for easier manipulation
    frac_list = list(fractions)

    # Validate fractions
    if not frac_list:
        raise ValueError("fractions sequence cannot be empty")

    if len(frac_list) == 1:
        # Single fraction in sequence - same as scalar
        return shrink(geom, frac_list[0], simplify=simplify, mode=mode, tol=tol, isotropic=isotropic)

    for i, f in enumerate(frac_list):
        if f < 0.0:
            raise ValueError(f"All fractions must be non-negative, got {f} at index {i}")

    # Check sum is close to 1
    total = sum(frac_list)
    if total > 0 and not (0.99 <= total <= 1.01):
        warnings.warn(
            f"Fractions sum to {total:.3f}, not 1.0. Parts will be normalized to sum to total area.",
            stacklevel=2,
        )

    # Handle all-zero case
    if total == 0:
        return [_make_empty() for _ in frac_list]

    # Normalize fractions to sum to 1
    frac_list = [f / total for f in frac_list]

    center = _incircle_center(geom) if plain else None
    if center is not None:
        return _scaled_rings(geom, center, frac_list, mode)

    # Fractions are ordered core-first (innermost to outermost).
    # The internal algorithm peels shells from outside in, so reverse the
    # input for processing and reverse the output to restore core-first order.
    frac_list = list(reversed(frac_list))

    # Create shells progressively from outside to inside
    # Each fraction (except the last) becomes a shell
    # The last fraction becomes the core
    parts: list[BaseGeometry] = []
    current_geom = geom
    remaining_fraction = 1.0

    for target_frac in frac_list[:-1]:  # All but last (which is core)
        # Handle near-zero fractions - produce empty shell
        if target_frac < 1e-9:
            parts.append(_make_empty())
            continue

        # Compute the target fraction to shrink TO (what remains after removing this shell)
        target_remaining = remaining_fraction - target_frac

        # Nothing remains for the core (its fraction is zero): the shell takes the whole remaining geometry
        if target_remaining < 1e-9:
            parts.append(current_geom)
            current_geom = _make_empty()
            remaining_fraction = 0.0
            continue

        # Shrink to that fraction relative to current geometry
        # e.g., if we have 1.0 and want to remove 0.25, we shrink to 0.75/1.0 = 0.75
        shrink_to_frac = target_remaining / remaining_fraction

        # Clamp to valid range
        shrink_to_frac = max(0.001, min(0.999, shrink_to_frac))

        try:
            shrunken, shell = _shrink_single(
                current_geom,
                shrink_to_frac,
                simplify=simplify,
                mode=mode,
                tol=tol,
                isotropic=isotropic,
                scaled=not plain,
            )
            parts.append(shell)
            current_geom = shrunken
            remaining_fraction = target_remaining
        except (ValueError, TypeError) as e:
            warnings.warn(
                f"Shrink operation failed at fraction {target_frac}: {e}",
                stacklevel=2,
            )
            # Add empty geometry for this shell and continue
            parts.append(_make_empty())

    # Add the core (final remaining geometry)
    parts.append(current_geom)

    # Reverse to return [core, inner_shell, ..., outer_shell]
    return list(reversed(parts))

"""
Geometry splitting utilities.

This module provides functions for splitting geometries into parts with
specified area fractions. Supports sequential, treemap, radial and radial treemap
splitting strategies.
"""

from __future__ import annotations

import functools
import warnings
from collections.abc import Callable, Sequence
from itertools import pairwise
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import shapely
from shapely.geometry import box

if TYPE_CHECKING:
    from shapely.geometry.base import BaseGeometry

from ._inset import _Inset
from ._wedge import _Star, _Wedge
from .shrinking import _points_for_zero_parts

__all__ = ["split"]


def _split_binary(
    geom: BaseGeometry,
    fraction: float,
    direction: Literal["vertical", "horizontal"] = "vertical",
    tol: float = 0.01,
) -> tuple[BaseGeometry, BaseGeometry]:
    """
    Internal: Split a geometry into two parts along a line.

    Uses root finding to optimize cut position for target area fraction.
    Called by split() for binary splitting operations.

    Parameters
    ----------
    geom : BaseGeometry
        Input geometry to split.
    fraction : float
        Target area fraction for first part, in (0, 1).
    direction : {'vertical', 'horizontal'}
        Direction of the splitting line.
    tol : float
        Absolute tolerance for area matching.

    Returns
    -------
    tuple[BaseGeometry, BaseGeometry]
        (part1, part2) where part1 has approximately fraction * original_area.
    """
    # Input validation
    if not (0.0 < fraction < 1.0):
        raise ValueError(f"fraction must be in range (0, 1), got {fraction}")

    if direction not in ["vertical", "horizontal"]:
        raise ValueError(f"direction must be 'vertical' or 'horizontal', got {direction}")

    # Get geometry bounds
    try:
        min_x, min_y, max_x, max_y = geom.bounds
    except AttributeError as err:
        raise TypeError("geom must be a Shapely geometry with bounds attribute") from err

    # Define objective function for optimization
    def area_difference(split_pos: float) -> float:
        """Compute difference between target area and actual area of one part."""
        try:
            # Create bounding box and use intersection for both Polygon and MultiPolygon
            if direction == "vertical":
                if split_pos <= min_x:
                    # Left of geometry: left area is 0
                    return 0 - fraction * geom.area
                elif split_pos >= max_x:
                    # Right of geometry: left area equals total area
                    return geom.area - fraction * geom.area

                # Create left and right parts using bounding box intersection
                left_bbox = box(min_x, min_y, split_pos, max_y)
                right_bbox = box(split_pos, min_y, max_x, max_y)

                left_part = geom.intersection(left_bbox)
                right_part = geom.intersection(right_bbox)

                if left_part.is_empty and right_part.is_empty:
                    return geom.area - fraction * geom.area

                # Use the non-empty part or combine if both exist
                if not left_part.is_empty and not right_part.is_empty:
                    # Both parts exist, return signed difference for left part
                    left_area = left_part.area
                    target_area = fraction * geom.area
                    return left_area - target_area
                elif not left_part.is_empty:
                    left_area = left_part.area
                    return left_area - fraction * geom.area
                else:
                    right_area = right_part.area
                    return right_area - (1 - fraction) * geom.area

            else:  # horizontal split
                if split_pos <= min_y:
                    # Below geometry: bottom area is 0
                    return 0 - fraction * geom.area
                elif split_pos >= max_y:
                    # Above geometry: bottom area equals total area
                    return geom.area - fraction * geom.area

                # Create bottom and top parts using bounding box intersection
                bottom_bbox = box(min_x, min_y, max_x, split_pos)
                top_bbox = box(min_x, split_pos, max_x, max_y)

                bottom_part = geom.intersection(bottom_bbox)
                top_part = geom.intersection(top_bbox)

                if bottom_part.is_empty and top_part.is_empty:
                    return geom.area - fraction * geom.area

                # Use the non-empty part or combine if both exist
                if not bottom_part.is_empty and not top_part.is_empty:
                    # Both parts exist, return signed difference for bottom part
                    bottom_area = bottom_part.area
                    target_area = fraction * geom.area
                    return bottom_area - target_area
                elif not bottom_part.is_empty:
                    bottom_area = bottom_part.area
                    return bottom_area - fraction * geom.area
                else:
                    top_area = top_part.area
                    return top_area - (1 - fraction) * geom.area

        except Exception:
            # If splitting fails, return large difference
            return 1e10

    # Use root finding to find optimal split position
    try:
        from scipy.optimize import root_scalar

        # For vertical splits, search in x-direction
        if direction == "vertical":
            # Search the full x-range of the geometry
            bracket_left = min_x
            bracket_right = max_x

            result = root_scalar(area_difference, bracket=(bracket_left, bracket_right), xtol=tol)
        else:  # horizontal
            # Search the full y-range of the geometry
            bracket_left = min_y
            bracket_right = max_y

            result = root_scalar(area_difference, bracket=(bracket_left, bracket_right), xtol=tol)

        if not result.converged:
            raise ValueError(f"Root finding did not converge. Final flag: {result.flag}")

        optimal_pos = result.root

        # Create the final split using bounding box intersection
        if direction == "vertical":
            left_bbox = box(min_x, min_y, optimal_pos, max_y)
            right_bbox = box(optimal_pos, min_y, max_x, max_y)

            left_part = geom.intersection(left_bbox)
            right_part = geom.intersection(right_bbox)

            # Return non-empty parts
            if not left_part.is_empty and not right_part.is_empty:
                # Both parts exist, determine which is "first" based on target fraction
                if abs(left_part.area - fraction * geom.area) < abs(right_part.area - fraction * geom.area):
                    return left_part, right_part
                else:
                    return right_part, left_part
            elif not left_part.is_empty:
                return left_part, right_bbox.difference(left_part).intersection(geom)
            else:
                return right_part, left_bbox.difference(right_part).intersection(geom)

        else:  # horizontal
            bottom_bbox = box(min_x, min_y, max_x, optimal_pos)
            top_bbox = box(min_x, optimal_pos, max_x, max_y)

            bottom_part = geom.intersection(bottom_bbox)
            top_part = geom.intersection(top_bbox)

            # Return non-empty parts
            if not bottom_part.is_empty and not top_part.is_empty:
                # Both parts exist, determine which is "first" based on target fraction
                if abs(bottom_part.area - fraction * geom.area) < abs(top_part.area - fraction * geom.area):
                    return bottom_part, top_part
                else:
                    return top_part, bottom_part
            elif not bottom_part.is_empty:
                return bottom_part, top_bbox.difference(bottom_part).intersection(geom)
            else:
                return top_part, bottom_bbox.difference(top_part).intersection(geom)

    except ImportError as err:
        raise ImportError("scipy is required for shape splitting. Install with: pip install scipy") from err
    except Exception as e:
        raise ValueError(f"Failed to split geometry: {e}") from e


def _split_treemap(
    geom: BaseGeometry,
    fractions: list[float],
    direction: Literal["vertical", "horizontal"],
    tol: float,
) -> list[BaseGeometry]:
    """
    Internal: Split geometry using treemap-style recursive binary partitioning.

    Recursively divides the geometry by finding a balanced split point in the
    fractions list, splitting the geometry proportionally, then recursing on
    each half with alternating directions.

    Parameters
    ----------
    geom : BaseGeometry
        Geometry to split.
    fractions : list[float]
        Normalized fractions (must sum to 1.0). Zero fractions produce empty geometries, which
        :func:`split` turns into points.
    direction : {'vertical', 'horizontal'}
        Current split direction.
    tol : float
        Tolerance for binary splits.

    Returns
    -------
    list[BaseGeometry]
        Parts in the same order as input fractions.
    """

    def _make_empty() -> BaseGeometry:
        """Create an empty geometry."""
        return geom.buffer(1e-10).buffer(-1e10)

    # Base case: single fraction means return the geometry as-is (or empty if ~0)
    if len(fractions) == 1:
        if fractions[0] < 1e-9:
            return [_make_empty()]
        return [geom]

    # Base case: two fractions means single binary split
    if len(fractions) == 2:
        # Handle zero fractions
        if fractions[0] < 1e-9:
            return [_make_empty(), geom]
        if fractions[1] < 1e-9:
            return [geom, _make_empty()]

        total = fractions[0] + fractions[1]
        split_frac = fractions[0] / total
        split_frac = max(0.001, min(0.999, split_frac))
        try:
            part1, part2 = _split_binary(geom, split_frac, direction=direction, tol=tol)
        except (ValueError, TypeError):
            # If split fails, return geometry for first, empty for second
            return [geom, _make_empty()]
        else:
            return [part1, part2]

    # Find split point: partition fractions into two groups with balanced total weight
    # Compute cumulative sums
    cumsum = []
    running = 0.0
    for f in fractions:
        running += f
        cumsum.append(running)

    total = cumsum[-1]
    half = total / 2.0

    # Find index where cumulative sum is closest to half
    # We split AFTER this index (so indices 0..split_idx go left, split_idx+1..end go right)
    best_idx = 0
    best_diff = abs(cumsum[0] - half)
    for i in range(1, len(cumsum) - 1):  # Don't consider last index (would put everything left)
        diff = abs(cumsum[i] - half)
        if diff < best_diff:
            best_diff = diff
            best_idx = i

    # Split fractions into left and right groups
    left_fractions = fractions[: best_idx + 1]
    right_fractions = fractions[best_idx + 1 :]

    left_sum = sum(left_fractions)
    right_sum = sum(right_fractions)

    # A group without any share gets empty parts, and the other group the whole geometry
    if right_sum <= 0:
        left = _split_treemap(geom, [f / left_sum for f in left_fractions], direction, tol)
        return left + [_make_empty() for _ in right_fractions]
    if left_sum <= 0:
        right = _split_treemap(geom, [f / right_sum for f in right_fractions], direction, tol)
        return [_make_empty() for _ in left_fractions] + right

    # Split geometry at left_sum / total
    split_frac = left_sum / total
    split_frac = max(0.001, min(0.999, split_frac))

    try:
        left_geom, right_geom = _split_binary(geom, split_frac, direction=direction, tol=tol)
    except (ValueError, TypeError):
        # If split fails, assign all fractions to original geometry
        return [geom] * len(fractions)

    # Alternate direction for next level
    next_dir: Literal["vertical", "horizontal"] = "horizontal" if direction == "vertical" else "vertical"

    # Recursively split each part
    # Normalize fractions within each group
    left_normalized = [f / left_sum for f in left_fractions]
    right_normalized = [f / right_sum for f in right_fractions]

    left_parts = _split_treemap(left_geom, left_normalized, next_dir, tol)
    right_parts = _split_treemap(right_geom, right_normalized, next_dir, tol)

    return left_parts + right_parts


def _empty_part() -> BaseGeometry:
    return shapely.Polygon()


def _split_treemap_ordered(
    geom: BaseGeometry, fractions: list[float], positions: np.ndarray, tol: float
) -> list[BaseGeometry]:
    """
    Internal: Treemap split that keeps the arrangement of the parts.

    Before every cut the parts are sorted by their position along the longer side of the piece, the sorted
    list is halved by total fraction, and the piece is cut across that side.
    """
    parts: list[BaseGeometry] = [_empty_part()] * len(fractions)
    values = np.asarray(fractions, dtype=float)

    def recurse(piece: BaseGeometry, indices: np.ndarray) -> None:
        if len(indices) == 1:
            if values[indices[0]] >= 1e-9:
                parts[indices[0]] = piece
            return
        min_x, min_y, max_x, max_y = piece.bounds
        axis = 0 if max_x - min_x >= max_y - min_y else 1
        # Parts level with each other along this side are sorted along the other
        indices = indices[np.lexsort((positions[indices, 1 - axis], positions[indices, axis]))]
        cumulated = np.cumsum(values[indices])
        k = int(np.argmin(np.abs(cumulated[:-1] - cumulated[-1] / 2))) + 1
        low, high = indices[:k], indices[k:]
        fraction = cumulated[k - 1] / cumulated[-1] if cumulated[-1] > 0 else 0.0
        if fraction < 1e-9:
            recurse(piece, high)
            return
        if fraction > 1 - 1e-9:
            recurse(piece, low)
            return
        first, second = _split_binary(piece, fraction, direction="vertical" if axis == 0 else "horizontal", tol=tol)
        # Two halves of equal area come back in either order
        if first.bounds[axis] > second.bounds[axis]:
            first, second = second, first
        recurse(first, low)
        recurse(second, high)

    recurse(geom, np.arange(len(fractions)))
    return parts


def _sector(center: np.ndarray, radius: float, start: float, end: float) -> BaseGeometry:
    """The sector between two angles, as a polygon that reaches to *radius*."""
    # Pieces of at most a quarter turn, so that a sector of more than half a turn is a simple polygon
    edges = np.linspace(start, end, int(np.ceil((end - start) / (np.pi / 2))) + 1)
    pieces = []
    for a, b in pairwise(edges):
        angles = np.linspace(a, b, int(np.ceil((b - a) / 0.2)) + 1)
        arc = center + radius * np.column_stack([np.cos(angles), np.sin(angles)])
        pieces.append(shapely.Polygon([center, *arc]))
    return shapely.union_all(pieces)


def _polygons_of(geom: BaseGeometry) -> BaseGeometry:
    """The polygons of *geom*, without the points, lines and slivers of rounding that an intersection can leave."""
    negligible = 1e-9 * geom.area
    polygons = [p for p in shapely.get_parts(geom) if p.geom_type == "Polygon" and p.area > negligible]
    if len(polygons) == 1:
        return polygons[0]
    return shapely.MultiPolygon(polygons) if polygons else _empty_part()


def _center_and_radius(geom: BaseGeometry) -> tuple[np.ndarray, float]:
    """The centroid, and a radius that reaches beyond *geom* from it."""
    min_x, min_y, max_x, max_y = geom.bounds
    return np.array(geom.centroid.coords[0]), 2 * float(np.hypot(max_x - min_x, max_y - min_y))


def _angle_for_area(
    area_of: Callable[[float], float],
    target: float,
    low: float,
    low_area: float,
    high: float,
    high_area: float,
    tolerance: float,
) -> float:
    """
    Internal: The angle between *low* and *high* at which ``area_of``, which grows with the angle, is *target*.

    The areas at both ends are given. The search is a regula falsi (Illinois), and stops once the area is within
    *tolerance* of the target.
    """
    below, above = low_area - target, high_area - target
    angle, side = low, 0
    for _ in range(100):
        angle = (low * above - high * below) / (above - below) if above > below else (low + high) / 2
        if not low < angle < high:
            angle = (low + high) / 2
        error = area_of(angle) - target
        if abs(error) <= tolerance or high - low <= 1e-10:
            break
        if error < 0:
            low, below = angle, error
            above = above / 2 if side < 0 else above
            side = -1
        else:
            high, above = angle, error
            below = below / 2 if side > 0 else below
            side = 1
    return angle


def _slice_angles(
    geom: BaseGeometry, values: np.ndarray, positions: np.ndarray | None, star: _Star | None = None
) -> tuple[np.ndarray, list[float]]:
    """
    Internal: The order and the angles of radial slices.

    Returns the indices of the parts counterclockwise and the angles that bound their slices. The slices follow
    each other clockwise. Without positions they are in the order of the fractions and the first starts at
    twelve o'clock. With positions they are in the order of the compass directions of the positions from their
    mean, and turned as a whole so that each slice points about where its position is. With *star*, the slices
    of *geom* around its centroid, the angles follow without a search.
    """
    center = _center_and_radius(geom)[0]

    # Angles are counterclockwise from the x axis; clockwise order is descending angle
    if positions is None:
        order = np.arange(len(values))[::-1]
        bearing = None
    else:
        offsets = positions - np.average(positions, axis=0, weights=values)
        bearing = np.arctan2(offsets[:, 1], offsets[:, 0])
        order = np.argsort(bearing, kind="stable")
    shares = np.cumsum(values[order])
    wedge = functools.cache(lambda: _Wedge(geom, center))  # not needed with a star

    def cut_angles(start: float) -> list[float]:
        angles = [start]
        previous_target = 0.0
        for i, share in enumerate(shares[:-1]):
            target = share * geom.area
            if target <= 0 or target >= geom.area:
                angles.append(start if target <= 0 else start + 2 * np.pi)
                continue
            if star is not None:
                angles.append(star.angle_for_area(start, target))
                continue
            # within a millionth of the smaller of the two slices that meet here
            neighbors = values[order[i : i + 2]]
            tolerance = 1e-7 * geom.area * min(neighbors[neighbors > 0], default=values.max())
            low = angles[-1] if target > previous_target else start
            angle = _angle_for_area(
                lambda a: wedge().area(start, a),
                target,
                low,
                previous_target if target > previous_target else 0.0,
                start + 2 * np.pi,
                geom.area,
                tolerance,
            )
            angles.append(angle)
            previous_target = target
        angles.append(start + 2 * np.pi)
        return angles

    if bearing is None:
        return order, cut_angles(np.pi / 2 - 2 * np.pi)
    # Turn all slices by the mean angle between each position and the middle of its slice
    start = -np.pi
    for _ in range(3):
        angles = cut_angles(start)
        middle = (np.array(angles[:-1]) + np.array(angles[1:])) / 2
        start += float(np.angle(np.sum(values[order] * np.exp(1j * (bearing[order] - middle)))))
    return order, cut_angles(start)


def _split_radial(geom: BaseGeometry, fractions: list[float], positions: np.ndarray | None) -> list[BaseGeometry]:
    """Internal: Split a geometry into slices around its centroid (see :func:`_slice_angles`)."""
    values = np.asarray(fractions, dtype=float)
    center, radius = _center_and_radius(geom)
    star = _Star.of(geom, center)
    order, angles = _slice_angles(geom, values, positions, star)
    parts: list[BaseGeometry] = [_empty_part()] * len(values)
    for i, index in enumerate(order):
        if values[index] < 1e-9:
            continue
        start, stop = angles[i], angles[i + 1]
        if star is not None and stop - start < 2 * np.pi - 1e-9:
            parts[index] = star.slice(start, stop)
        else:
            parts[index] = _polygons_of(geom.intersection(_sector(center, radius, start, stop)))
    return parts


def _distances_to_outline(geom: BaseGeometry, center: np.ndarray) -> tuple[float, float]:
    """
    Internal: The mean distance from *center* to the outline of *geom*, and the range of that distance.

    The mean weighs every edge by how far it runs around the center, which leaves out the edges of cuts toward the
    center. Neither value depends on where the vertices of the outline are.
    """
    outline = shapely.boundary(geom)
    points, ring = shapely.get_coordinates(shapely.get_parts(outline), return_index=True)
    edge = ring[1:] == ring[:-1]  # not the step from one ring to the next
    start, end = points[:-1][edge], points[1:][edge]
    middle = (start + end) / 2
    radial = middle - center
    along = end - start
    around = np.abs(radial[:, 0] * along[:, 1] - radial[:, 1] * along[:, 0]) / np.maximum(np.hypot(*radial.T), 1e-300)
    # Simpson's rule on every edge
    at_start, at_middle, at_end = (np.hypot(*(p - center).T) for p in (start, middle, end))
    mean = np.average((at_start + 4 * at_middle + at_end) / 6, weights=around)
    nearest = shapely.distance(outline, shapely.Point(center))
    return float(mean), float(max(at_start.max(), at_end.max()) - nearest)


def _split_radial_treemap(
    geom: BaseGeometry, fractions: list[float], positions: np.ndarray | None, cuts: str, first_cut: str
) -> list[BaseGeometry]:
    """
    Internal: Treemap split in polar form.

    Every cut halves the list of parts by total fraction and divides the piece either by angle, into two
    sectors around the centroid of *geom*, or by ring, into what lies deeper than a distance from the outline
    of *geom* and the rest. A ring cut gives the inner part to the parts nearer the center.
    """
    values = np.asarray(fractions, dtype=float)
    center, radius = _center_and_radius(geom)
    inset: _Inset | None = None  # made for the first ring cut

    # turn: angle of every part clockwise from the seam at the angle "end"; depth: distance from the center
    if positions is None:
        end = np.pi / 2
        turn = depth = np.arange(len(values), dtype=float)
    else:
        end = _slice_angles(geom, values, positions)[1][-1]
        offsets = positions - np.average(positions, axis=0, weights=values)
        turn = np.mod(end - np.arctan2(offsets[:, 1], offsets[:, 0]), 2 * np.pi)
        depth = np.hypot(offsets[:, 0], offsets[:, 1])
    parts: list[BaseGeometry] = [_empty_part()] * len(values)

    def by_shape(piece: BaseGeometry, width: float) -> bool:
        mean, depth_range = _distances_to_outline(piece, center)
        return bool(width * mean >= depth_range)

    def recurse(piece: BaseGeometry, indices: np.ndarray, start: float, stop: float, previous: bool | None) -> None:
        """Divide *piece*, which lies from *start* to *stop* clockwise from the seam."""
        if len(indices) == 1:
            if values[indices[0]] >= 1e-9:
                parts[indices[0]] = piece
            return
        if previous is None:
            by_angle = first_cut == "angle"
        elif cuts == "alternate":
            by_angle = not previous
        elif cuts == "shape":
            by_angle = by_shape(piece, stop - start)
        else:  # positions: along the direction in which the parts differ more
            by_angle = bool(np.ptp(turn[indices]) * depth[indices].mean() >= np.ptp(depth[indices]))
        indices = indices[np.argsort((turn if by_angle else depth)[indices], kind="stable")]
        cumulated = np.cumsum(values[indices])
        k = int(np.argmin(np.abs(cumulated[:-1] - cumulated[-1] / 2))) + 1
        low, high = indices[:k], indices[k:]
        fraction = cumulated[k - 1] / cumulated[-1] if cumulated[-1] > 0 else 0.0
        if fraction < 1e-9 or fraction > 1 - 1e-9:
            recurse(piece, high if fraction < 0.5 else low, start, stop, previous)
            return
        target = fraction * piece.area
        if by_angle:
            wedge = _Wedge(piece, center)
            tolerance = 1e-7 * min(target, piece.area - target)
            middle = _angle_for_area(
                lambda a: wedge.area(end - a, end - start), target, start, 0.0, stop, piece.area, tolerance
            )
            sector = _sector(center, radius, end - middle, end - start)
            first = _polygons_of(piece.intersection(sector))
            second = _polygons_of(piece.difference(sector))
            recurse(first, low, start, middle, by_angle)
            recurse(second, high, middle, stop, by_angle)
        else:
            nonlocal inset
            inset = inset or _Inset(geom, simplify=np.sqrt(geom.area) / 300)
            # within 0.001% of the smaller of the two parts
            core = inset.core(target, 1e-5 * min(target, piece.area - target), piece)[0]
            recurse(_polygons_of(piece.intersection(core)), low, start, stop, by_angle)
            recurse(_polygons_of(piece.difference(core)), high, start, stop, by_angle)

    recurse(geom, np.arange(len(values)), 0.0, 2 * np.pi, None)
    return parts


def _indices_of(structure: int | tuple) -> list[int]:
    """Collect all fraction indices from a treemap structure node."""
    if isinstance(structure, int):
        return [structure]
    _, left, right = structure
    return _indices_of(left) + _indices_of(right)


def _build_treemap_structure(
    fractions: list[float],
    direction: Literal["vertical", "horizontal"],
) -> int | tuple:
    """
    Build a treemap index grouping structure from reference fractions.

    Mirrors the balancing logic of _split_treemap but operates on fraction indices
    rather than geometry. The result records which indices go left vs right at each
    recursive level, independently of any actual geometry or actual fractions.

    Parameters
    ----------
    fractions : list[float]
        Reference fractions used to determine the balancing. Must be non-empty.
    direction : {'vertical', 'horizontal'}
        Starting split direction.

    Returns
    -------
    int or tuple
        Tree node: an int (leaf, single index) or (direction, left, right).
    """

    def _recurse(
        indices: list[int],
        dir_: Literal["vertical", "horizontal"],
    ) -> int | tuple:
        if len(indices) == 1:
            return indices[0]

        if len(indices) == 2:
            return (dir_, indices[0], indices[1])

        values = [fractions[i] for i in indices]
        cumsum: list[float] = []
        running = 0.0
        for v in values:
            running += v
            cumsum.append(running)

        half = cumsum[-1] / 2.0
        best_idx = 0
        best_diff = abs(cumsum[0] - half)
        for i in range(1, len(cumsum) - 1):
            diff = abs(cumsum[i] - half)
            if diff < best_diff:
                best_diff = diff
                best_idx = i

        left_indices = indices[: best_idx + 1]
        right_indices = indices[best_idx + 1 :]
        next_dir: Literal["vertical", "horizontal"] = "horizontal" if dir_ == "vertical" else "vertical"
        return (dir_, _recurse(left_indices, next_dir), _recurse(right_indices, next_dir))

    return _recurse(list(range(len(fractions))), direction)


def _split_with_fixed_structure(
    geom: BaseGeometry,
    fracs: list[float],
    structure: int | tuple,
    tol: float,
) -> list[BaseGeometry]:
    """
    Split a geometry using a fixed tree structure with actual fractions for ratios.

    Applies the index groupings in `structure` (from _build_treemap_structure) but
    computes split positions from `fracs`. Areas exactly match `fracs`; spatial
    layout matches the reference structure.

    Parameters
    ----------
    geom : BaseGeometry
        Geometry to split.
    fracs : list[float]
        Actual (normalized) fractions. Determines split ratios.
    structure : int or tuple
        Tree structure from _build_treemap_structure.
    tol : float
        Tolerance for binary splits.

    Returns
    -------
    list[BaseGeometry]
        Parts ordered by fraction index (same as input fractions order).
    """
    if isinstance(structure, int):
        return [geom]

    direction, left_struct, right_struct = structure
    left_indices = _indices_of(left_struct)
    right_indices = _indices_of(right_struct)

    left_sum = sum(fracs[i] for i in left_indices)
    right_sum = sum(fracs[i] for i in right_indices)
    total = left_sum + right_sum

    if total < 1e-10:
        empty = geom.buffer(1e-10).buffer(-1e10)
        return [empty] * (len(left_indices) + len(right_indices))

    split_frac = max(0.001, min(0.999, left_sum / total))

    try:
        left_geom, right_geom = _split_binary(geom, split_frac, direction=direction, tol=tol)
    except (ValueError, TypeError):
        return [geom] * (len(left_indices) + len(right_indices))

    left_parts = _split_with_fixed_structure(left_geom, fracs, left_struct, tol)
    right_parts = _split_with_fixed_structure(right_geom, fracs, right_struct, tol)
    return left_parts + right_parts


@_points_for_zero_parts(one_share_list_is_whole=True)
def split(
    geom: BaseGeometry,
    fractions: float | Sequence[float],
    direction: Literal["vertical", "horizontal"] = "vertical",
    alternate: bool = True,
    strategy: Literal["sequential", "treemap", "radial", "radial_treemap"] = "sequential",
    tol: float = 0.01,
    treemap_reference: Sequence[float] | None = None,
    positions: Any = None,
    cuts: Literal["shape", "positions", "alternate"] = "shape",
    first_cut: Literal["angle", "ring"] = "angle",
) -> list[BaseGeometry]:
    """
    Split a geometry into multiple parts with specified area fractions.

    This function divides a geometry into N parts. Each fraction specifies the
    relative area of one resulting part. Four splitting strategies are available:

    - **sequential**: Carves off parts one-by-one from edges, optionally alternating
      direction. Creates strip-like or staircase patterns.
    - **treemap**: Recursively partitions using balanced binary splits with automatic
      direction alternation. Creates grid-like patterns with compact regions.
    - **radial**: Slices around the centroid, like a pie chart, each with the angle that gives it its area.
    - **radial_treemap**: A treemap in polar form, with cuts by angle and by ring.

    Parameters
    ----------
    geom : shapely.geometry.base.BaseGeometry
        Input geometry to split. Should be a Polygon or MultiPolygon.
    fractions : float or Sequence[float]
        Target area fractions for the resulting parts.

        - **Single float**: Split into 2 parts with areas (fraction, 1-fraction).
          Must be in range (0, 1).
        - **Sequence of floats**: Split into N parts where N = len(fractions).
          Each value represents the target area fraction for that part.
          Values should be non-negative and sum to approximately 1.0.
          A zero fraction gives a polygon collapsed to a point (zero area) in the corresponding position.
          Example: [0.3, 0.2, 0.5] creates 3 parts with 30%, 20%, 50% of total area.
    direction : {'vertical', 'horizontal'}, default='vertical'
        Initial direction of the splitting line:

        - **'vertical'**: Split along vertical lines (constant x-coordinate)
        - **'horizontal'**: Split along horizontal lines (constant y-coordinate)
    alternate : bool, default=True
        For sequential strategy only. Whether to alternate between vertical and
        horizontal directions for each subsequent split. If False, all splits
        use the same direction. Ignored for treemap strategy (which always alternates).
    strategy : {'sequential', 'treemap', 'radial', 'radial_treemap'}, default='sequential'
        Splitting strategy for N-way splits:

        - **'sequential'**: Parts are carved off one-by-one from the remaining
          geometry. Creates asymmetric strip/staircase patterns. Good when order
          matters or for ranked data.
        - **'treemap'**: Recursive binary partitioning that balances total weight
          on each side at every split. Creates grid-like patterns with compact,
          similarly-shaped regions. Good for categorical data where each part
          should have similar visual prominence.
        - **'radial'**: Slices around the centroid, clockwise from twelve o'clock in the order of the
          fractions. ``direction`` and ``alternate`` do not apply. A geometry that is concave or has several
          parts can give a slice in several pieces.
        - **'radial_treemap'**: Recursive binary partitioning like the treemap, where every cut divides a piece
          by angle, into two sectors around the centroid, or by ring, into an inner part that lies deeper inside
          the outline and the rest. See ``cuts`` and ``first_cut``. ``direction`` and ``alternate`` do not apply.
          With many small parts the rings get thin.
    tol : float, default=0.01
        Absolute tolerance for area matching in each split operation.
    treemap_reference : Sequence[float], optional
        Only used when ``strategy='treemap'``. When provided, the tree grouping
        structure (which fraction indices go left vs right at each recursive level)
        is derived from these reference fractions rather than from ``fractions``.
        The actual split ratios are still computed from ``fractions``, so part
        areas exactly match the data. Must be the same length as ``fractions``.

        Use this to achieve a consistent spatial layout when splitting multiple
        geometries that have different fractions. Pass the same
        ``treemap_reference`` to each call and part[i] will always occupy the
        same relative spatial position regardless of the actual values.

    positions : array-like of shape (N, 2) or sequence of Points, optional
        One point per part, such as where the part is on a map, to arrange the parts like the points. Only for
        ``strategy='treemap'``, ``'radial'`` and ``'radial_treemap'``.

        - **'treemap'**: before each cut the parts are sorted along the longer side of the piece and the piece
          is cut across that side, so that the parts on one side of a cut are those with the lower positions.
          ``direction`` does not apply.
        - **'radial'**: the slices are in the order of the compass directions of the points from their mean,
          and each points about where its point is. The distance from the center has no effect.
        - **'radial_treemap'**: a cut by angle keeps the order of the compass directions, and a cut by ring puts
          the parts whose points are nearer their mean inside. Without ``positions``, the parts are in the order
          of the fractions, clockwise from twelve o'clock and from the inside out.
    cuts : {'shape', 'positions', 'alternate'}, default='shape'
        How ``strategy='radial_treemap'`` chooses between a cut by angle and by ring after the first one:

        - **'shape'**: by angle if the piece is at least as long along the circle as it is deep, else by ring.
        - **'positions'**: by angle if the points of the piece differ at least as much in direction, as a length
          along the circle, as in distance from their mean, else by ring. Needs ``positions``.
        - **'alternate'**: angle and ring in turn.
    first_cut : {'angle', 'ring'}, default='angle'
        The first cut of ``strategy='radial_treemap'``.

    Returns
    -------
    list[BaseGeometry]
        List of geometry parts. For single float input, returns 2 parts.
        For sequence input with N values, returns N parts.
        Parts are ordered corresponding to input fractions.

    Raises
    ------
    ValueError
        If fractions are not valid (out of range, don't sum to ~1, etc.)
    TypeError
        If geom is not a valid Shapely geometry

    Examples
    --------
    Binary split (single fraction):

    >>> from shapely.geometry import Polygon
    >>> from carto_flow.proportional_cartogram import split
    >>>
    >>> rect = Polygon([(0, 0), (10, 0), (10, 5), (0, 5)])
    >>> parts = split(rect, 0.3, direction='vertical')
    >>> len(parts)  # 2 parts
    2
    >>> print(f"Areas: {[round(p.area, 1) for p in parts]}")  # [15.0, 35.0]

    Sequential strategy (default):

    >>> # Split into 4 strips, alternating direction
    >>> parts = split(rect, [0.25, 0.25, 0.25, 0.25], strategy='sequential')
    >>> len(parts)  # 4 parts
    4

    Treemap strategy for grid-like layout:

    >>> # Split into 4 compact regions (2x2 grid pattern)
    >>> parts = split(rect, [0.25, 0.25, 0.25, 0.25], strategy='treemap')
    >>> len(parts)  # 4 parts
    4

    Sequential without alternation (vertical strips):

    >>> parts = split(rect, [0.25, 0.25, 0.25, 0.25], strategy='sequential', alternate=False)

    Consistent layout across geometries with different fractions:

    >>> ref = [0.3, 0.3, 0.4]
    >>> g1 = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
    >>> g2 = Polygon([(0, 0), (3, 0), (3, 1), (0, 1)])
    >>> # part[0] occupies the same relative spatial position in both geometries
    >>> p1 = split(g1, [0.5, 0.2, 0.3], strategy='treemap', treemap_reference=ref)
    >>> p2 = split(g2, [0.1, 0.6, 0.3], strategy='treemap', treemap_reference=ref)

    Parts arranged like given points, here from right to left:

    >>> parts = split(rect, [0.5, 0.3, 0.2], strategy='treemap', positions=[(9, 2), (5, 2), (1, 2)])
    >>> [round(p.centroid.x, 1) for p in parts]
    [7.5, 3.5, 1.0]

    Slices around the centroid:

    >>> parts = split(rect, [0.5, 0.3, 0.2], strategy='radial')
    >>> [round(p.area, 1) for p in parts]
    [25.0, 15.0, 10.0]

    A core and two sectors of the ring around it:

    >>> parts = split(rect, [0.5, 0.3, 0.2], strategy='radial_treemap', first_cut='ring')
    >>> [round(p.area, 1) for p in parts]
    [25.0, 15.0, 10.0]
    """

    def _make_empty() -> BaseGeometry:
        """Create an empty geometry."""
        return geom.buffer(1e-10).buffer(-1e10)

    # Validate strategy
    if strategy not in ("sequential", "treemap", "radial", "radial_treemap"):
        raise ValueError(f"strategy must be 'sequential', 'treemap', 'radial' or 'radial_treemap', got '{strategy}'")
    if cuts not in ("shape", "positions", "alternate"):
        raise ValueError(f"cuts must be 'shape', 'positions' or 'alternate', got {cuts!r}")
    if first_cut not in ("angle", "ring"):
        raise ValueError(f"first_cut must be 'angle' or 'ring', got {first_cut!r}")
    if strategy == "radial_treemap":
        if cuts == "positions" and positions is None:
            raise ValueError("cuts='positions' needs positions")
        if treemap_reference is not None:
            raise ValueError("treemap_reference is for strategy='treemap'")
    if positions is not None:
        if strategy == "sequential":
            raise ValueError("positions needs strategy='treemap', 'radial' or 'radial_treemap'")
        if treemap_reference is not None:
            raise ValueError("positions and treemap_reference both say where the parts go; give one of them")

    if not isinstance(fractions, (int, float)) and len(fractions) == 1:
        if abs(fractions[0] - 1.0) < 1e-9:
            return [geom]  # one part, which is the whole
        fractions = float(fractions[0])

    # A single fraction is a split in two, which the other ways of arranging the parts treat like any other
    if isinstance(fractions, (int, float)) and (strategy.startswith("radial") or positions is not None):
        fractions = [float(fractions), 1.0 - float(fractions)]

    # Handle single fraction (binary split)
    if isinstance(fractions, (int, float)):
        part1, part2 = _split_binary(geom, float(fractions), direction=direction, tol=tol)
        return [part1, part2]

    # Convert to list for easier manipulation
    frac_list = list(fractions)

    # Validate fractions
    if not frac_list:
        raise ValueError("fractions sequence cannot be empty")

    points = None
    if positions is not None:
        points = np.asarray(positions)
        if points.dtype == object:
            points = shapely.get_coordinates(points)
        points = points.astype(float)
        if points.shape != (len(frac_list), 2) or not np.isfinite(points).all():
            raise ValueError(f"positions must hold one point for each of the {len(frac_list)} fractions")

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

    # Dispatch to appropriate strategy
    if strategy == "radial":
        return _split_radial(geom, frac_list, points)
    if strategy == "radial_treemap":
        return _split_radial_treemap(geom, frac_list, points, cuts, first_cut)
    if strategy == "treemap":
        if points is not None:
            return _split_treemap_ordered(geom, frac_list, points, tol)
        if treemap_reference is not None:
            structure = _build_treemap_structure(list(treemap_reference), direction)
            return _split_with_fixed_structure(geom, frac_list, structure, tol)
        return _split_treemap(geom, frac_list, direction, tol)

    # Sequential N-way splitting (default)
    parts: list[BaseGeometry] = []
    remaining = geom
    remaining_fraction = 1.0
    current_dir: Literal["vertical", "horizontal"] = direction

    for target_frac in frac_list[:-1]:  # Process all but last fraction
        # Handle near-zero fractions - produce empty part
        if target_frac < 1e-9:
            parts.append(_make_empty())
            continue

        # Compute relative fraction for this split
        # e.g., if we want 0.3 of total and have 1.0 remaining, split at 0.3/1.0 = 0.3
        # if we want 0.2 of total and have 0.7 remaining, split at 0.2/0.7 ≈ 0.286
        relative_frac = target_frac / remaining_fraction

        # Clamp to valid range
        relative_frac = max(0.001, min(0.999, relative_frac))

        try:
            part, remaining = _split_binary(remaining, relative_frac, direction=current_dir, tol=tol)
            parts.append(part)
            remaining_fraction -= target_frac
        except (ValueError, TypeError) as e:
            warnings.warn(f"Split operation failed at fraction {target_frac}: {e}", stacklevel=2)
            # Add empty geometry for this part and continue
            parts.append(_make_empty())

        # Alternate direction if requested
        if alternate:
            current_dir = "horizontal" if current_dir == "vertical" else "vertical"

    # Add the last remaining part
    parts.append(remaining)

    return parts

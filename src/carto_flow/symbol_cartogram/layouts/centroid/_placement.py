"""Circle and square overlap resolution for centroid-based layout."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from .._pairs import PushRule, measure, pair_reach, random_directions, symbol_extents
from .._pairs import directions as pair_directions


def compact_initial_positions(
    centroid: NDArray[np.floating],
    radius: float,
    count: int,
    spacing: float = 0.0,
) -> NDArray[np.floating]:
    """Arrange `count` circles in a Fibonacci spiral around centroid.

    Produces a compact, non-overlapping arrangement with no coincident starts.

    Parameters
    ----------
    centroid : (2,) array
        Center point for the arrangement.
    radius : float
        Circle radius.
    count : int
        Number of circles to arrange.
    spacing : float
        Gap between circles as fraction of radius. Default: 0.0

    Returns
    -------
    positions : (count, 2) array
        Circle center positions.

    Examples
    --------
    >>> centroid = np.array([0.0, 0.0])
    >>> positions = compact_initial_positions(centroid, 1.0, 7)
    >>> positions.shape
    (7, 2)

    """
    if count == 1:
        return centroid[None, :].copy()
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))  # ~137.5 degrees
    step = 2.0 * radius * (1.0 + spacing)
    positions = np.empty((count, 2))
    for k in range(count):
        r = np.sqrt(k) * step
        theta = k * golden_angle
        positions[k] = centroid + r * np.array([np.cos(theta), np.sin(theta)])
    return positions


def resolve_overlaps(
    positions: NDArray[np.floating],
    radii: NDArray[np.floating],
    *,
    shape: Literal["circle", "square", "rectangle"] = "circle",
    aspect: NDArray[np.floating] | float | None = None,
    push_rule: PushRule = "axis",
    spacing: float = 0.05,
    max_iterations: int = 20,
    overlap_tolerance: float = 1e-4,
    global_step_fraction: float = 0.5,
    local_step_fraction: float = 0.5,
    max_expansion_factor: float = 2.0,
    rng: np.random.Generator | None = None,
) -> tuple[NDArray[np.floating], dict[str, Any]]:
    """Resolve circle or box overlaps via global expansion + local separation.

    Alternates partial global expansion from the weighted centroid with
    partial local pairwise separation until all overlaps are resolved.

    This is a standalone function extracted from TopologyPreservingSimulator
    for reuse in simple layout algorithms that only need overlap resolution.

    Parameters
    ----------
    positions : (n, 2) array
        Symbol center positions, or unit vectors of shape (n, 3) on the sphere. On the sphere the radii are angles in
        radians, distances are arcs, and the global expansion scales the arcs from the mean direction, if the
        symbols lie within a hemisphere around it. Boxes are north-up where they are, see ``_oriented``.
    radii : (n,) array
        Circle radii, or the half-sides of the squares with the same areas for the box shapes.
    shape : {"circle", "square", "rectangle"}
        ``"circle"`` separates along the line between the centers; ``"square"`` and ``"rectangle"`` treat the
        symbols as axis-aligned boxes, so that edges can touch, and separate them as *push_rule* says. Default:
        "circle"
    aspect : float, optional
        Width / height of the rectangles; default 1.
    push_rule : {"axis", "axis_min", "line"}
        Line along which overlapping boxes are pushed apart, see `CentroidLayoutOptions`. Default: "axis"
    spacing : float
        Minimum gap as fraction of average radius. Default: 0.05
    max_iterations : int
        Maximum outer iterations. Default: 20
    overlap_tolerance : float
        Convergence tolerance as fraction of average radius. Default: 1e-4
    global_step_fraction : float
        Fraction of global expansion to apply per iteration (0-1]. Default: 0.5
    local_step_fraction : float
        Fraction of local separation to apply per iteration (0-1]. Default: 0.5
    max_expansion_factor : float
        Maximum expansion factor clamp per iteration. Must be > 1.0. Default: 2.0
    rng : np.random.Generator, optional
        Random number generator for coincident circle handling.
        If None, a default generator with seed 42 is used.

    Returns
    -------
    positions : (n, 2) array
        Resolved positions with no overlaps (or minimal remaining overlap).
    info : dict
        Statistics with keys:
        - "iterations": Number of iterations performed
        - "final_max_overlap": Maximum remaining overlap as fraction of avg radius

    Examples
    --------
    >>> positions = np.array([[0, 0], [0.5, 0], [1, 0]])
    >>> radii = np.array([0.4, 0.4, 0.4])
    >>> resolved, info = resolve_overlaps(positions, radii, spacing=0.1)
    >>> _ = info["iterations"]

    """
    n = len(positions)
    if n == 0:
        return positions.copy(), {"iterations": 0, "final_max_overlap": 0.0}

    # Use provided RNG or create default
    if rng is None:
        rng = np.random.default_rng(42)

    # Work on a copy
    positions = positions.astype(float).copy()
    radii = radii.astype(float).copy()

    dim = positions.shape[1]
    sphere = dim == 3
    if sphere:
        from .._sphere import expand_about_mean

    # Compute scale factor to normalize to unit-ish coordinates
    all_mins = positions - radii[:, None]
    all_maxs = positions + radii[:, None]
    min_coords = all_mins.min(axis=0)
    max_coords = all_maxs.max(axis=0)
    center = (min_coords + max_coords) / 2
    extent = np.max(max_coords - min_coords)
    scale = extent if extent > 0 else 1.0
    if sphere:
        center, scale = np.zeros(3), 1.0

    # Normalize positions and radii
    positions_norm = (positions - center) / scale
    radii_norm = radii / scale

    # Compute spacing in normalized coordinates
    avg_radius = float(np.mean(radii_norm))
    spacing_norm = spacing * avg_radius
    tol_overlap = overlap_tolerance * avg_radius

    # Precompute upper triangular indices for vectorized operations
    i_idx, j_idx = np.triu_indices(n, k=1)
    extents = symbol_extents(radii_norm, shape, aspect, sphere=sphere)
    all_reach = pair_reach(extents, i_idx, j_idx, sphere=sphere)
    oriented = sphere and extents.ndim == 2  # boxes on the sphere, whose test needs the position of the first symbol

    def first_positions(pairs: NDArray[np.intp]) -> NDArray[np.floating] | None:
        return positions_norm[pairs] if oriented else None

    def weighted_centroid() -> NDArray[np.floating]:
        """Compute area-weighted centroid.

        Falls back to the unweighted mean when every symbol is zero-sized
        and the weights carry no information.
        """
        weights = radii_norm**2
        total = float(weights.sum())
        if total <= 0:
            return positions_norm.mean(axis=0)
        return (positions_norm * weights[:, None]).sum(axis=0) / total

    def global_expansion_factor() -> float:
        """Compute the exact global expansion factor to resolve all overlaps."""
        diff = positions_norm[j_idx] - positions_norm[i_idx]
        d, touch = measure(
            diff, all_reach, spacing_norm, sphere=sphere, rule=push_rule, base=first_positions(i_idx), skip_far=True
        )
        d_min = touch + spacing_norm

        valid = (d > 1e-10) & (d < d_min)
        if not np.any(valid):
            return 1.0

        s_pairs = d_min[valid] / d[valid]
        return float(np.max(s_pairs))

    def separate_overlapping_pairs_partial(step_fraction: float = 0.5) -> float:
        """Single pass pushing overlapping circles apart with partial steps."""
        diff = positions_norm[j_idx] - positions_norm[i_idx]
        d, touch = measure(
            diff, all_reach, spacing_norm, sphere=sphere, rule=push_rule, base=first_positions(i_idx), skip_far=True
        )
        d_min = touch + spacing_norm
        overlap = d_min - d

        overlap_mask = overlap > 0
        if not np.any(overlap_mask):
            return 0.0

        max_overlap = float(np.max(overlap[overlap_mask]))

        idx = np.where(overlap_mask)[0]
        diff_overlap = diff[idx]
        d_overlap = d[idx]
        reach_overlap = all_reach[idx]
        overlap_vals = overlap[idx]

        valid_dist = d_overlap > 1e-10
        directions = np.zeros((len(idx), dim))

        if np.any(valid_dist):
            directions[valid_dist] = pair_directions(
                diff_overlap[valid_dist],
                d_overlap[valid_dist],
                reach_overlap[valid_dist],
                spacing_norm,
                sphere=sphere,
                rule=push_rule,
                base=first_positions(i_idx[idx][valid_dist]),
            )

        if np.any(~valid_dist):
            directions[~valid_dist] = random_directions(reach_overlap[~valid_dist], dim, spacing_norm, rng, push_rule)

        shifts = step_fraction * 0.5 * overlap_vals[:, None] * directions

        np.add.at(positions_norm, i_idx[idx], -shifts)
        np.add.at(positions_norm, j_idx[idx], shifts)
        if sphere:  # back onto the sphere
            positions_norm[:] /= np.linalg.norm(positions_norm, axis=1, keepdims=True)

        return max_overlap

    # Main iteration loop
    C = weighted_centroid()
    max_overlap = 0.0
    iterations_done = 0

    for _ in range(max_iterations):
        iterations_done += 1

        # 1. Compute exact global expansion factor
        s_global = global_expansion_factor()

        # 2. Apply partial global expansion (clamped)
        s_global = min(s_global, max_expansion_factor)
        if s_global > 1.0:
            s_applied = 1.0 + global_step_fraction * (s_global - 1.0)
            if not sphere:
                positions_norm = C + s_applied * (positions_norm - C)
            elif s_applied > 1.0 and (expanded := expand_about_mean(positions_norm, C, s_applied)) is not None:
                positions_norm = expanded

        # 3. Single-pass partial local separation
        max_overlap = separate_overlapping_pairs_partial(step_fraction=local_step_fraction)

        # 4. Check convergence
        if max_overlap < tol_overlap:
            break

    # Convert back to original coordinate system
    final_positions = positions_norm * scale + center

    return final_positions, {
        "iterations": iterations_done,
        "final_max_overlap": max_overlap,
    }

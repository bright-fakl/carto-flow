"""Neighbor pairs supplied by the user, and the arrangement of group members by them.

By default the layout finds the neighbors of each region from the shared borders
of the input geometries. A user can instead pass an *adjacency matrix* that says
which regions should touch (for example regions linked by trade, or by a road
network). This module turns that matrix into the strengths that the energy of
``_single.py`` uses (:func:`link_strengths`), and, for ``group_by`` layouts,
lets the members of each group trade tiles so that linked regions touch
(:func:`arrange_members`).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ._anneal import Terms
from ._lattice import Lattice
from ._single import _FULL_SHARE, _best_of_runs, _lattice_terms, _pair_terms


def link_strengths(adjacency: NDArray, n: int) -> NDArray[np.float64]:
    """Symmetric strength in [0, 1] of every pair of a user-supplied adjacency matrix.

    The value of a pair is the larger of its two entries, and the pairs are
    those with a value above 0. The strength of a pair rises in proportion to
    its value and is 1 from the value at which a shared border of that share of
    an outline has the full weight. The diagonal is ignored.

    For example, a value of 0.25 or more gives strength 1 (the pair weighs as a
    long shared border), 0.125 gives 0.5 and 0.02 gives 0.08. The matrix is
    made symmetric first, so a pair needs a value in one direction only.

    Raises
    ------
    ValueError
        If the matrix does not have shape ``(n, n)``, or holds NaN or values
        outside [0, 1].
    """
    matrix = np.array(adjacency, dtype=np.float64)
    if matrix.shape != (n, n):
        raise ValueError(f"adjacency must have shape ({n}, {n}), got {matrix.shape}")
    if np.isnan(matrix).any():
        raise ValueError("adjacency contains NaN; use 0 for pairs that are not neighbors")
    np.fill_diagonal(matrix, 0.0)
    if (matrix < 0).any() or (matrix > 1 + 1e-9).any():
        raise ValueError(
            f"adjacency values must lie between 0 and 1, got {matrix.min():g} to {matrix.max():g}; "
            "use 0 for pairs that are not neighbors and scale other values to at most 1"
        )
    return np.minimum(np.maximum(matrix, matrix.T) / _FULL_SHARE, 1.0)


def arrange_members(
    tile_of: NDArray[np.intp],
    group: NDArray[np.intp],
    links: NDArray[np.float64],
    position: NDArray[np.float64],
    lattice: Lattice,
    step: float,
) -> NDArray[np.intp]:
    """Exchange the tiles of the members of each group to keep neighbor pairs in contact.

    Seeded simulated annealing lowers the weight of the pairs that do not
    touch, or touch in a skewed direction, plus the squared distance, in tile
    steps, of every region from its tile in *tile_of*. Pairs across group
    borders count as well. A region only moves to tiles of its own group, so
    every group keeps its tiles.

    Parameters
    ----------
    tile_of : NDArray[np.intp]
        Tile of each region.
    group : NDArray[np.intp]
        Group of each region.
    links : NDArray[np.float64]
        Symmetric strengths in [0, 1] of the neighbor pairs, shape ``(n, n)``.
    position : NDArray[np.float64]
        Position of each region in the input, shape ``(n, 3)``; directions come from these.
    lattice : Lattice
        Tile centers, normals and neighbors.
    step : float
        Distance between neighboring tile centers.

    Returns
    -------
    NDArray[np.intp]
        New tile of each region.
    """
    n, m = len(tile_of), len(lattice)
    pairs = [(int(a), int(b)) for a, b in zip(*np.nonzero(np.triu(links, 1)), strict=True)]
    if n < 2 or not pairs:
        return tile_of
    start = np.asarray(tile_of, dtype=np.int64)
    group_of_tile = np.full(m, -1, dtype=np.int64)
    group_of_tile[start] = group
    # Cost of a region on a tile: squared distance in tile steps from its starting tile. This
    # keeps the members near where the matching put them unless a pair gains from a move.
    # The annealing code is reused from the one-tile-per-region case. The tiles of a group stay the
    # same set, so the terms on unused tiles, coasts, other contacts and land masses are constant
    # and left at zero; only the neighbor pairs and the displacement cost remain.
    terms = Terms(
        **_lattice_terms(lattice),
        **_pair_terms(n, pairs, [float(links[a, b]) for a, b in pairs]),
        cost=np.ascontiguousarray(lattice.squared_distance(lattice.centers[start]) / step**2),
        position=np.ascontiguousarray(position, dtype=np.float64),
        contact=np.zeros((n, n)),
        side=np.full((n, m), -1, dtype=np.int64),
        coast=np.zeros(n),
        hole=np.zeros(m),
        part=np.zeros(n, dtype=np.int64),
        members=np.arange(n, dtype=np.int64),
        first=np.array([0, n], dtype=np.int64),
        split=0.0,
    )
    # A region may only move to tiles that belong to its own group, so each group keeps its tiles.
    reach = group_of_tile[None, :] == np.asarray(group)[:, None]
    return _best_of_runs(terms, start, reach).astype(np.intp)


def arrange_in_groups(
    assignment: NDArray[np.intp],
    geom_rank: NDArray[np.intp],
    unit_of_geom: NDArray[np.intp],
    links: NDArray[np.float64],
    position: NDArray[np.float64],
    lattice: Lattice,
    step: float,
) -> None:
    """Arrange the members of each group by the supplied pairs, in place, with one tile per region.

    *assignment* holds the region on each tile, or -1; *geom_rank* is the canonical order of the regions, *unit_of_geom* the
    group of each region, *links* the pair strengths and *position* the position of each region, shape ``(n, 3)``.
    """
    order = np.argsort(geom_rank, kind="stable")
    taken = np.flatnonzero(assignment >= 0)
    tile_of: NDArray[np.intp] = np.empty(len(order), dtype=np.intp)
    tile_of[assignment[taken]] = taken
    tile_of = arrange_members(
        tile_of[order], unit_of_geom[order], links[np.ix_(order, order)], position[order], lattice, step
    )
    assignment[tile_of] = order

"""Simulated annealing of the one-tile-per-region energy.

A state gives every region its own tile. The energy sums

- the cost of the tile of each region,
- the weight of every pair of neighbors that does not touch, and a part of it for
  a pair that touches in a skewed direction,
- the weight of every contact of two other regions,
- the weight of a coastal region whose tile on the side of its coast is used,
- the penalty of every unused tile that is surrounded by used tiles,
- a weight for every piece of a land mass beyond the first.

A move sends a region to a nearby tile; the region found there takes the
freed tile or pushes on along a short chain of tiles.

How simulated annealing works
-----------------------------
The search space is far too large to try every arrangement, so the search
walks through arrangements instead. Each step proposes a small random change
(a *move*) and computes how much it changes the energy (``delta``):

- a move that lowers the energy (``delta <= 0``) is always accepted;
- a move that raises it is accepted with probability ``exp(-delta / T)``, where
  ``T`` is the *temperature*.

``T`` starts high, so that the search can climb out of poor arrangements, and
falls steadily to a low value, where nearly only improvements pass. The name
comes from the slow cooling of metal, which lets its atoms settle into a
low-energy structure. The code draws a random threshold
``-T * log(1 - u)`` for a uniform ``u`` and accepts when ``delta`` does not
exceed it; this is the same rule written with one random number. The best
arrangement seen is returned, not the last one.

How the energy is kept cheap
----------------------------
A move changes the tiles of one to twelve regions, so recomputing the whole
energy for each of the millions of moves would be far too slow. Instead
:func:`_local` sums only the terms that those regions can change, before and
after the move, and the difference is ``delta``. Helper arrays are updated in
place as regions move:

- ``occupant[t]``: the region on tile ``t``, or -1;
- ``used_around[t]``: how many neighbors of tile ``t`` are used;
- ``held``: the current lost-border weight of every neighbor pair.

The function ``anneal`` is compiled by numba (``@njit``), which turns the
Python into machine code; this is what makes millions of moves per second
possible. For that reason the code uses plain arrays and loops, not Python
objects.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numba import njit
from numpy.typing import NDArray

_CHAIN = 12  # most regions moved at once
_TURNING = 5  # most regions of a push that changes direction


class Terms(NamedTuple):
    """Arrays of the energy of ``n`` regions on ``m`` tiles with at most ``d`` neighbors each.

    Every field is a plain array or number, because numba compiles functions
    that take such a tuple. The comments give the shape and the meaning;
    ``_single.py`` builds them and explains the weights.
    """

    cost: NDArray[np.float64]  # (n, m) cost of a tile for a region
    nbr: NDArray[np.int64]  # (m, d) neighbors of a tile, padded with -1 at the end
    centers: NDArray[np.float64]  # (m, 2), or (m, 3) unit vectors on the sphere
    position: NDArray[np.float64]  # (n, 2) position of each region in the input, or (n, 3) unit vectors
    border: NDArray[np.float64]  # (n, n) weight of a lost border; 0 for regions that are not neighbors
    friends: NDArray[np.int64]  # (n, k) neighbors of a region, padded with -1 at the end
    contact: NDArray[np.float64]  # (n, n) weight of a contact
    ahead: NDArray[np.int64]  # (m, a) tile one step along each of the a lattice directions, or -1
    side: NDArray[np.int64]  # (n, m) tile that should stay unused when the region is on a tile, or -1
    coast: NDArray[np.float64]  # (n,) weight of a used tile there
    hole: NDArray[np.float64]  # (m,) penalty of the tile when it is unused and all its neighbors are used
    part: NDArray[np.int64]  # (n,) land mass of a region
    touching: NDArray[np.bool_]  # (m, m) whether two tiles are neighbors
    members: NDArray[np.int64]  # (n,) regions ordered by land mass
    first: NDArray[np.int64]  # (parts + 1,) start of each land mass in members
    split: float  # weight of a piece of a land mass beyond the first
    right: float  # cosine of the angle up to which a direction is right
    wrong: float  # cosine of the angle from which a touching pair counts as lost
    curved: bool = False  # tiles and regions are unit vectors on the sphere


@njit(cache=True, inline="always")
def _lost(terms, a, b, tiles):
    """Part of the border of two neighbors that is lost, from 0 to 1.

    0 means the pair touches in about the right direction; 1 means it does not
    touch, or touches in a direction that is too far off. In between, the part
    grows linearly with the cosine of the angle between the direction from tile
    to tile and the direction from centroid to centroid in the input.
    """
    ta = tiles[a]
    tb = tiles[b]
    if not terms.touching[ta, tb]:
        return 1.0
    # (dx, dy): direction between the two tiles; (px, py): direction between the two regions.
    dx = terms.centers[tb, 0] - terms.centers[ta, 0]
    dy = terms.centers[tb, 1] - terms.centers[ta, 1]
    px = terms.position[b, 0] - terms.position[a, 0]
    py = terms.position[b, 1] - terms.position[a, 1]
    if terms.curved:
        # On the sphere both directions are chords of unit vectors. The direction between the regions is
        # projected on the plane tangent at the middle of the two tiles, so that the chords are comparable.
        dz = terms.centers[tb, 2] - terms.centers[ta, 2]
        pz = terms.position[b, 2] - terms.position[a, 2]
        nx = terms.centers[ta, 0] + terms.centers[tb, 0]
        ny = terms.centers[ta, 1] + terms.centers[tb, 1]
        nz = terms.centers[ta, 2] + terms.centers[tb, 2]
        length = np.sqrt(nx * nx + ny * ny + nz * nz)
        if length > 0:
            along = (px * nx + py * ny + pz * nz) / (length * length)
            px -= along * nx
            py -= along * ny
            pz -= along * nz
        norm = np.sqrt((dx * dx + dy * dy + dz * dz) * (px * px + py * py + pz * pz))
        if norm == 0:
            return 0.0
        cos = (dx * px + dy * py + dz * pz) / norm
        return min(max((terms.right - cos) / (terms.right - terms.wrong), 0.0), 1.0)
    norm = np.sqrt((dx * dx + dy * dy) * (px * px + py * py))
    if norm == 0:  # neighbors with one centroid have no direction
        return 0.0
    cos = (dx * px + dy * py) / norm  # cosine of the angle between the two directions
    # Cosines at or above `right` cost nothing, at or below `wrong` cost everything.
    return min(max((terms.right - cos) / (terms.right - terms.wrong), 0.0), 1.0)


@njit(cache=True)
def _borders(terms, tiles):
    """Lost weight of the border of each region and each of its friends, and the place of the region among theirs.

    ``held[a, k]`` is the weight lost on the border between region ``a`` and its
    k-th friend ``b``. ``back[a, k]`` is the position of ``a`` in the friend list
    of ``b``, so that the value can be written to both sides of the pair.
    """
    n, width = terms.friends.shape
    held = np.zeros((n, width))
    back = np.zeros((n, width), np.int64)
    for a in range(n):
        for k in range(width):
            b = terms.friends[a, k]
            if b < 0:
                break
            held[a, k] = terms.border[a, b] * _lost(terms, a, b, tiles)
            for j in range(width):
                if terms.friends[b, j] == a:
                    back[a, k] = j
    return held, back


@njit(cache=True, inline="always")
def _local(terms, tiles, occupant, used_around, movers, n_movers, others, n_others, near, n_near, moving, held, fresh):
    """Sum of every term that a move of *movers* can change.

    ``held`` holds the lost border weights of the state before the move. With
    *fresh* of zero rows those are read; otherwise the weights are computed and
    kept in ``fresh``, one row per mover.

    The terms are:

    1. for each mover: the cost of its tile, the lost weight of the borders with
       its friends, the contact weights with the regions on neighboring tiles,
       and the coast penalty if the tile on its coast side is used;
    2. for regions that do not move but sit next to a changed tile: only the coast
       penalty, since their tile on the coast side may have been taken or freed;
    3. for tiles around a changed tile: the hole penalty of an unused tile with
       all neighbors used.

    The function is called once before and once after the move; the difference is
    the change in energy. A pair of two movers is counted once (``b > a``).
    """
    degree = terms.nbr.shape[1]
    total = 0.0
    for i in range(n_movers):
        a = movers[i]
        ta = tiles[a]
        total += terms.cost[a, ta]
        for k in range(terms.friends.shape[1]):
            b = terms.friends[a, k]
            if b < 0:
                break
            if not moving[b] or b > a:
                if fresh.shape[0]:
                    fresh[i, k] = terms.border[a, b] * _lost(terms, a, b, tiles)
                    total += fresh[i, k]
                else:
                    total += held[a, k]
        for k in range(degree):
            v = terms.nbr[ta, k]
            if v < 0:
                break
            b = occupant[v]
            if b >= 0 and (not moving[b] or b > a):
                total += terms.contact[a, b]
        s = terms.side[a, ta]
        if s >= 0 and occupant[s] >= 0:
            total += terms.coast[a]
    for i in range(n_others):
        a = others[i]
        s = terms.side[a, tiles[a]]
        if s >= 0 and occupant[s] >= 0:
            total += terms.coast[a]
    for i in range(n_near):
        t = near[i]
        if occupant[t] < 0 and used_around[t] == degree:
            total += terms.hole[t]
    return total


@njit(cache=True, inline="always")
def _pieces(terms, land, tiles, occupant, seen, stack, stamp):
    """Number of connected pieces of a land mass.

    Two regions of the land mass are connected when their tiles touch. This is a
    depth-first search over the tiles of the land mass. ``seen`` marks visited
    regions with the value ``stamp``, which is increased for every call, so
    that the array never needs clearing between calls.
    """
    count = 0
    for i in range(terms.first[land], terms.first[land + 1]):
        r = terms.members[i]
        if seen[r] == stamp:
            continue
        count += 1
        seen[r] = stamp
        stack[0] = r
        top = 1
        while top:
            top -= 1
            t = tiles[stack[top]]
            for k in range(terms.nbr.shape[1]):
                v = terms.nbr[t, k]
                if v < 0:
                    break
                b = occupant[v]
                if b >= 0 and terms.part[b] == land and seen[b] != stamp:
                    seen[b] = stamp
                    stack[top] = b
                    top += 1
    return count


@njit(cache=True)
def _linked(terms, land, tile, also, occupant, around, stack):
    """Number of tiles of a land mass next to *tile*, or -1 when they are not connected among themselves.

    The tile *also* counts as one of the land mass; -1 for none.

    This is a cheap test that looks only at the ring of tiles around *tile*: if
    the tiles of the land mass in that ring form one connected group, then
    removing or adding *tile* cannot split or join pieces through it.
    """
    found = 0
    for k in range(terms.nbr.shape[1]):
        v = terms.nbr[tile, k]
        if v < 0:
            break
        b = occupant[v]
        if v == also or (b >= 0 and terms.part[b] == land):
            around[found] = v
            found += 1
    # grow from the first of them; reached ones are moved to the front
    reached = min(found, 1)
    next_ = 0
    while next_ < reached:
        t = around[next_]
        next_ += 1
        for i in range(reached, found):
            if terms.touching[t, around[i]]:
                around[i], around[reached] = around[reached], around[i]
                reached += 1
    return found if reached == found else -1


@njit(cache=True)
def _keeps_pieces(terms, land, pieces, left, taken, occupant, around, stack):
    """Whether a land mass surely keeps its number of *pieces* when its tile *left* is vacated for *taken*.

    True when the tiles of the land mass next to *taken* belong to one piece, so
    that *taken* neither stands alone nor joins pieces, and *left* is not a
    piece of its own and the tiles next to it are connected among themselves.
    False means "count the pieces".

    Counting the pieces of a land mass visits all its regions, so most moves
    are settled by this local test and only the others are counted in full.
    """
    if pieces == 1:  # every tile of the land mass next to taken is in the one piece
        attached = False
        for k in range(terms.nbr.shape[1]):
            v = terms.nbr[taken, k]
            if v < 0:
                break
            b = occupant[v]
            attached = attached or (b >= 0 and terms.part[b] == land)
        return attached and _linked(terms, land, left, -1, occupant, around, stack) >= 0
    also = left if terms.touching[taken, left] else -1
    return (
        _linked(terms, land, taken, also, occupant, around, stack) > 0
        and _linked(terms, land, left, -1, occupant, around, stack) > 0
    )


@njit(cache=True)
def _may_join(terms, land, left, taken, occupant, around, stack):
    """Whether vacating the tile *left* of a land mass for *taken* can leave it with fewer pieces.

    False means it surely cannot: *left* was not a piece of its own, and the
    tiles of the land mass next to *taken* belong to one piece.
    """
    for k in range(terms.nbr.shape[1]):
        v = terms.nbr[left, k]
        if v < 0:
            break
        b = occupant[v]
        if v != taken and b >= 0 and terms.part[b] == land:
            return _linked(terms, land, taken, -1, occupant, around, stack) <= 0
    return True


@njit(cache=True, inline="always")
def _place(terms, tiles, occupant, used_around, movers, where, n_movers):
    """Move *movers* to the tiles *where*.

    All movers leave first and then all arrive, so that a swap or a push, in which
    a mover takes the tile of another, leaves consistent ``occupant`` and
    ``used_around`` arrays.
    """
    degree = terms.nbr.shape[1]
    for i in range(n_movers):
        t = tiles[movers[i]]
        occupant[t] = -1
        for k in range(degree):
            v = terms.nbr[t, k]
            if v < 0:
                break
            used_around[v] -= 1
    for i in range(n_movers):
        t = where[i]
        tiles[movers[i]] = t
        occupant[t] = movers[i]
        for k in range(degree):
            v = terms.nbr[t, k]
            if v < 0:
                break
            used_around[v] += 1


@njit(cache=True, inline="always")
def _keep(terms, movers, n_movers, moving, held, back, fresh):
    """Take over the lost border weights of an accepted move."""
    for i in range(n_movers):
        a = movers[i]
        for k in range(terms.friends.shape[1]):
            b = terms.friends[a, k]
            if b < 0:
                break
            if not moving[b] or b > a:
                held[a, k] = fresh[i, k]
                held[b, back[a, k]] = fresh[i, k]


@njit(cache=True, nogil=True)
def anneal(terms, start, reach, n_moves, high, low, seed):
    """Best tiles seen while annealing from *start* with temperature falling from *high* to *low*.

    Returns the tiles and their energy relative to that of *start*.

    ``reach[r, t]`` tells whether region ``r`` may use tile ``t``.

    Each pass of the main loop does five things:

    1. lower the temperature a little (geometric cooling from *high* to *low*);
    2. pick a random region and a target tile near it (one step, next to a
       neighbor in the input, or two steps);
    3. if another region is on the target tile, decide what happens to it: swap
       places, or be pushed on to the next tile (straight along the direction
       of the move, or along a short winding path), which pushes the region
       there on in turn, until a free tile ends the chain;
    4. compute the change in energy, including the change in the number of
       pieces of the affected land masses;
    5. accept or undo the move (see the module docstring for the rule).

    The count of pieces is the costliest part, so it is skipped when a cheap
    local test shows that the number cannot change.
    """
    np.random.seed(seed)
    n, m = terms.cost.shape
    degree = terms.nbr.shape[1]
    tiles = start.copy()  # tiles[r]: the tile of region r
    occupant = np.full(m, -1)  # occupant[t]: the region on tile t, or -1
    used_around = np.zeros(m, np.int64)
    for r in range(n):
        occupant[tiles[r]] = r
        for k in range(degree):
            v = terms.nbr[tiles[r], k]
            if v >= 0:
                used_around[v] += 1

    n_land = len(terms.first) - 1
    seen = np.zeros(n, np.int64)
    stack = np.zeros(n, np.int64)
    stamp = 0
    count = np.zeros(n_land, np.int64)  # pieces of each land mass now
    extra = 0  # pieces beyond the first, summed over land masses
    for land in range(n_land):
        stamp += 1
        count[land] = _pieces(terms, land, tiles, occupant, seen, stack, stamp)
        extra += count[land] - 1

    held, back = _borders(terms, tiles)
    # Work arrays, allocated once because allocating inside the loop would be slow.
    fresh = np.zeros((_CHAIN, terms.friends.shape[1]))  # lost-border weights after a move
    unused = fresh[:0]  # a zero-row array: tells _local to read `held` instead of computing
    movers = np.zeros(_CHAIN, np.int64)  # regions of the current move
    old = np.zeros(_CHAIN, np.int64)  # their tiles before the move
    new = np.zeros(_CHAIN, np.int64)  # their tiles after the move
    others = np.zeros(2 * _CHAIN * degree, np.int64)  # non-moving regions next to a changed tile
    near = np.zeros(2 * _CHAIN * (degree + 1), np.int64)  # tiles whose surroundings change
    lands = np.zeros(_CHAIN, np.int64)  # land masses touched by the move
    counted = np.zeros(_CHAIN, np.int64)  # their piece counts after the move
    around = np.zeros(degree, np.int64)
    moving = np.zeros(n, np.bool_)  # whether a region is a mover of the current move
    marked_region = np.zeros(n, np.int64)  # "already listed in this move" marks, stamped with the
    marked_tile = np.zeros(m, np.int64)  # move number so that they never need clearing
    energy = 0.0  # energy of the current state relative to the start
    lowest = 0.0  # lowest energy seen
    best = tiles.copy()
    fall = (low / high) ** (1.0 / max(n_moves, 1))  # factor per move for geometric cooling
    temperature = high

    for move in range(1, n_moves + 1):
        temperature *= fall
        r = np.random.randint(n)
        here = tiles[r]
        kind = np.random.random()
        if kind < 0.5:  # one step
            target = terms.nbr[here, np.random.randint(degree)]
        elif kind < 0.85:  # next to one of its neighbors in the input
            k = 0
            while k < terms.friends.shape[1] and terms.friends[r, k] >= 0:
                k += 1
            if k == 0:
                continue
            target = terms.nbr[tiles[terms.friends[r, np.random.randint(k)]], np.random.randint(degree)]
        else:  # two steps
            target = terms.nbr[here, np.random.randint(degree)]
            if target >= 0:
                target = terms.nbr[target, np.random.randint(degree)]
        # Skip targets off the lattice, the same tile, or outside the region's reach.
        if target < 0 or target == here or not reach[r, target]:
            continue

        # The move is a list of (mover, old tile, new tile). The region r goes to the target.
        movers[0] = r
        old[0] = here
        new[0] = target
        size = 1
        s = occupant[target]  # region already on the target tile, if any
        valid = True
        if s >= 0:
            how = np.random.randint(3)
            if how == 0:  # swap
                movers[1] = s
                old[1] = target
                new[1] = here
                size = 2
                valid = reach[s, here]
            else:  # push on, straight along the direction of the step or turning freely
                way = -1
                if how == 1:
                    for k in range(terms.ahead.shape[1]):
                        if terms.ahead[here, k] == target:
                            way = k
                    if way < 0:
                        continue
                longest = _CHAIN if how == 1 else _TURNING
                at = target
                # Walk along the chain: the region on `at` moves to the next tile `onward`. If that
                # tile is also used, its region moves on in turn. The chain ends at a free tile, or
                # at the tile that region r left (a closed loop), and fails if it gets too long, runs
                # off the lattice, leaves a region's reach or returns to a tile it already uses.
                while True:
                    onward = terms.ahead[at, way] if how == 1 else terms.nbr[at, np.random.randint(degree)]
                    if size >= longest or onward < 0 or not reach[s, onward]:
                        valid = False
                        break
                    for i in range(size):
                        if new[i] == onward:
                            valid = False
                    if not valid:
                        break
                    movers[size] = s
                    old[size] = at
                    new[size] = onward
                    size += 1
                    s = occupant[onward]
                    if s < 0 or s == r:
                        break
                    at = onward
        if not valid:
            continue

        # Tiles whose surroundings change (`near`), and the other regions next to them (`others`);
        # these are the places where terms other than the movers' own can change.
        for i in range(size):
            moving[movers[i]] = True
        n_near = 0
        n_others = 0
        for i in range(2 * size):
            t = old[i] if i < size else new[i - size]
            for k in range(-1, degree):
                v = t if k < 0 else terms.nbr[t, k]
                if v < 0:
                    break
                if marked_tile[v] != move:
                    marked_tile[v] = move
                    near[n_near] = v
                    n_near += 1
                q = occupant[v]
                if k >= 0 and q >= 0 and not moving[q] and terms.coast[q] > 0 and marked_region[q] != move:
                    marked_region[q] = move
                    others[n_others] = q
                    n_others += 1

        before = _local(
            terms, tiles, occupant, used_around, movers, size, others, n_others, near, n_near, moving, held, unused
        )
        _place(terms, tiles, occupant, used_around, movers, new, size)
        delta = _local(
            terms, tiles, occupant, used_around, movers, size, others, n_others, near, n_near, moving, held, fresh
        )
        delta -= before

        # Accept when delta <= threshold; this is the same as accepting with probability
        # exp(-delta / temperature) (see the module docstring).
        threshold = -temperature * np.log(1.0 - np.random.random())
        # First test with the best case for the pieces: every extra piece joins up. If the move
        # fails even then, it is rejected without counting any pieces.
        accept = delta - terms.split * extra <= threshold  # pieces can at best join up
        # The piece count is only needed for moves that pass the first test. `whole` is True when
        # a cheap test shows that the number of pieces cannot change, so nothing needs counting.
        n_lands = 0
        change = 0
        if accept:
            one_land = True
            for i in range(1, size):
                one_land = one_land and terms.part[movers[i]] == terms.part[r]
            vacated = occupant[here] < 0
            if one_land and not vacated:  # the land mass covers the same tiles as before
                whole = True
            elif one_land:
                land = terms.part[r]
                whole = _keeps_pieces(terms, land, count[land], here, new[size - 1], occupant, around, stack)
            else:
                whole = False
            if not whole and delta > threshold and one_land:
                # the move needs fewer pieces to pass
                accept = _may_join(terms, terms.part[r], here, new[size - 1], occupant, around, stack)
            if accept and not whole:
                for i in range(size):
                    land = terms.part[movers[i]]
                    known = False
                    for k in range(n_lands):
                        known = known or lands[k] == land
                    if not known:
                        stamp += 1
                        lands[n_lands] = land
                        counted[n_lands] = _pieces(terms, land, tiles, occupant, seen, stack, stamp)
                        change += counted[n_lands] - count[land]
                        n_lands += 1
            delta += terms.split * change
            accept = delta <= threshold
        if accept:
            # Keep the move: store the new border weights and piece counts, remember the best state.
            _keep(terms, movers, size, moving, held, back, fresh)
            extra += change
            for k in range(n_lands):
                count[lands[k]] = counted[k]
            energy += delta
            if energy < lowest - 1e-9:
                lowest = energy
                best[:] = tiles
        else:
            _place(terms, tiles, occupant, used_around, movers, old, size)
        for i in range(size):
            moving[movers[i]] = False
    return best, lowest

"""Repair of assignments of items to places: keeping groups in one piece, and input neighbors next to each other.

An assignment says which item (a region, or the group it belongs to) holds which place (a tile or a Voronoi cell).
The repairs exchange items between places and leave the places as they are.

In the group repair a *label* array has one entry per place: the number of the group that holds it, ``RESERVE`` (usable
but unused) or ``UNUSABLE`` (not allowed). *nbrs* is the list of neighbor places of every place; the docstrings call
the places tiles.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from typing import Any, NoReturn

import numpy as np
import shapely
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

__all__ = ["repair_adjacency", "repair_contiguity"]

#: Cost of a tile that a group may not use (a tile of another land part).
FORBIDDEN = 1.0e6

#: Label of an allowed tile that no group uses, in a label array over the lattice.
RESERVE = -1
#: Label of a tile that is not allowed.
UNUSABLE = -2


#: Rounds of swap and chain search that repair split groups, while a round still lowers their number.
REPAIR_ROUNDS = 5
#: Groups in a chain move.
CHAIN_DEPTH = 4


def components_of(tiles: Sequence[int], nbrs: list[list[int]]) -> list[list[int]]:
    """Connected components of a set of tiles, in order of first tile.

    Two tiles of the set are connected when they are neighbors, directly or
    through other tiles of the set. This is a depth-first search that starts a
    new component at every tile not reached yet.
    """
    members = set(tiles)
    seen: set[int] = set()
    out: list[list[int]] = []
    for t in tiles:
        if t in seen:
            continue
        seen.add(t)
        stack, comp = [t], [t]
        while stack:
            x = stack.pop()
            for u in nbrs[x]:
                if u in members and u not in seen:
                    seen.add(u)
                    stack.append(u)
                    comp.append(u)
        out.append(comp)
    return out


def split_groups(label: NDArray[np.intp], n_groups: int, nbrs: list[list[int]]) -> tuple[int, int]:
    """Number of groups in more than one piece, and the tiles outside their largest piece."""
    split = stray = 0
    for g in range(n_groups):
        tiles = np.flatnonzero(label == g).tolist()
        if len(tiles) < 2:
            continue
        sizes = [len(c) for c in components_of(tiles, nbrs)]
        if len(sizes) > 1:
            split += 1
            stray += len(tiles) - max(sizes)
    return split, stray


def match_members(
    members: NDArray[np.intp],
    counts: NDArray[np.intp],
    cents: NDArray[np.floating],
    tile_centers: NDArray[np.floating],
) -> NDArray[np.intp]:
    """Member of each tile of a group: centroids of the members fitted to the tiles, then matched.

    The tiles of a group form a blob that is smaller or larger than the
    group on the map, and shifted. To decide which member gets which tile,
    the member centroids *cents* are first moved and scaled to cover the blob in the
    same way (same center, same spread). Each member appears once per tile it
    needs (``rep``). A linear assignment then gives every tile the member whose
    fitted centroid is nearest, with no member getting more tiles than it needs.
    Centroids and tile centers are coordinates in one plane.
    """
    rep = np.repeat(np.arange(len(members)), counts[members])  # one entry per tile a member needs
    weights = counts[members].astype(float)
    # Centers (weighted means) and spreads (weighted root-mean-square distance from the center)
    # of the member centroids and of the tile centers.
    mu_c = (cents * weights[:, None]).sum(0) / weights.sum()
    mu_t = tile_centers.mean(0)
    spread_c = float(np.sqrt((weights * ((cents - mu_c) ** 2).sum(1)).sum() / weights.sum()))
    spread_t = float(np.sqrt(((tile_centers - mu_t) ** 2).sum(1).mean()))
    scale = spread_t / spread_c if spread_c > 0 else 1.0
    fitted = (cents[rep] - mu_c) * scale + mu_t  # translate and scale the centroids onto the tiles
    d = ((fitted[:, None, :] - tile_centers[None, :, :]) ** 2).sum(-1)
    rows, cols = linear_sum_assignment(d)
    out = np.empty(len(tile_centers), dtype=np.intp)
    out[cols] = members[rep[rows]]
    return out


def _extra_components(tiles: Iterable[int], nbrs: list[list[int]]) -> int:
    """Number of connected pieces of *tiles* beyond the first; 0 for one piece or none."""
    return max(len(components_of(list(tiles), nbrs)) - 1, 0)


def swap_search(
    label: NDArray[np.intp],
    cost: NDArray[np.floating],
    reserve_cost: NDArray[np.floating],
    nbrs: list[list[int]],
    max_passes: int = 60,
) -> NDArray[np.intp]:
    """Swap tiles between neighboring groups while that reduces split groups.

    For each pair of neighboring groups (a group and the reserve count as
    well) the best exchange of one tile of each, from tiles that border the
    other group, is taken when it lowers the number of extra components of the
    two groups, or leaves it unchanged and lowers the cost. Group sizes do not
    change, and a group never receives a forbidden tile.

    Parameters
    ----------
    label : NDArray[np.intp]
        Group of each lattice tile (``RESERVE``, ``UNUSABLE`` otherwise).
    cost : NDArray[np.floating]
        Group-by-lattice-tile cost, shape ``(G, m)``.
    reserve_cost : NDArray[np.floating]
        Cost of each tile in the reserve, shape ``(m,)``.
    nbrs : list of list of int
        Tile neighbors.
    max_passes : int
        Upper bound on passes over all neighboring pairs. Default: 60.

    Returns
    -------
    NDArray[np.intp]
        Updated labels.
    """
    label = label.copy()
    n_groups = cost.shape[0]
    members: dict[int, set[int]] = {g: set(np.flatnonzero(label == g).tolist()) for g in range(RESERVE, n_groups)}

    def price(g: int, t: int) -> float:
        """Cost of tile *t* held by group *g* (the reserve for a negative *g*)."""
        return float(reserve_cost[t] if g < 0 else cost[g, t])

    for _ in range(max_passes):
        improved = False
        # Pairs of groups that have a tile next to a tile of the other, found by looking at
        # the neighbors of every tile; only such pairs can swap an edge tile.
        pairs: set[tuple[int, int]] = set()
        for g in range(n_groups):
            for t in members[g]:
                for u in nbrs[t]:
                    b = int(label[u])
                    if b != g and b != UNUSABLE:
                        pairs.add((g, b) if b < 0 else (min(g, b), max(g, b)))
        for a, b in sorted(pairs):
            # Candidates: tiles of a that border b, and tiles of b that border a. Exchanging a
            # tile of one for a tile of the other leaves both group sizes unchanged.
            tiles_a = [t for t in sorted(members[a]) if any(label[u] == b for u in nbrs[t])]
            tiles_b = [u for u in sorted(members[b]) if any(label[v] == a for v in nbrs[u])]
            if not tiles_a or not tiles_b:
                continue
            extra_a = _extra_components(members[a], nbrs)
            extra_b = _extra_components(members[b], nbrs) if b >= 0 else 0
            best = None
            for t in tiles_a:
                if b >= 0 and price(b, t) >= FORBIDDEN / 2:  # b may not hold this tile
                    continue
                for u in tiles_b:
                    if price(a, u) >= FORBIDDEN / 2:
                        continue
                    d_cost = price(b, t) + price(a, u) - price(a, t) - price(b, u)  # change in cost
                    if extra_a == 0 and extra_b == 0 and d_cost >= -1e-9:
                        continue  # both groups are whole already, so only a cheaper swap helps
                    after = _extra_components((members[a] - {t}) | {u}, nbrs)
                    if b >= 0:
                        after += _extra_components((members[b] - {u}) | {t}, nbrs)
                    # Rank first by the change in the number of extra pieces, then by cost.
                    key = (after - extra_a - extra_b, d_cost)
                    if (key[0] < 0 or (key[0] == 0 and key[1] < -1e-9)) and (best is None or key < best[0]):
                        best = (key, t, u)
            if best is not None:
                _, t, u = best
                members[a].remove(t)
                members[a].add(u)
                members[b].remove(u)
                members[b].add(t)
                label[t], label[u] = b, a
                improved = True
        if not improved:
            break
    return label


def _extend_chain(
    stray: int,
    groups: list[int],
    tiles: list[int],
    limit: int,
    label: NDArray[np.intp],
    nbrs: list[list[int]],
    price: Callable[[int, int], float],
    out: list[tuple[int, list[int], list[int]]],
) -> None:
    """Collect the chains that start with *groups* and *tiles* and end by taking *stray*.

    ``tiles[i]`` is the tile that ``groups[i]`` takes; the last group takes
    *stray*. A chain ends at the reserve or after *limit* groups.

    Example: the group A has a stray tile S. A chain ``[A, B]`` with tiles
    ``[t1]`` means A takes tile ``t1`` of B (next to A's main piece) and B takes
    S. Net effect: S changes group, and every group keeps its size. The search is
    recursive: it extends the chain by one group at a time, trying each tile
    next to the last group.
    """
    last = groups[-1]
    if len(groups) - 1 == limit or last == RESERVE:
        if last == RESERVE or (any(label[v] == last for v in nbrs[stray]) and price(last, stray) < FORBIDDEN / 2):
            out.append((stray, list(groups), list(tiles)))
        return
    reach = sorted({x for t in np.flatnonzero(label == last).tolist() for x in nbrs[t]})
    for u in reach:
        h = int(label[u])
        if h == UNUSABLE or h in groups or u == stray or u in tiles or price(last, u) >= FORBIDDEN / 2:
            continue
        _extend_chain(stray, [*groups, h], [*tiles, u], limit, label, nbrs, price, out)


def chain_search(
    label: NDArray[np.intp],
    cost: NDArray[np.floating],
    reserve_cost: NDArray[np.floating],
    nbrs: list[list[int]],
    depth: int = 3,
    max_iter: int = 20,
) -> NDArray[np.intp]:
    """Reconnect split groups by shifting tiles along a chain of up to *depth* groups.

    A stray tile of a split group moves to the last group of a chain, each
    group of the chain takes one tile from the next group, and the first
    group takes a tile next to its main piece. A chain is applied when no
    group on it gains a component, the total number of components drops, and
    no group receives a forbidden tile; the cheapest chain of the shortest
    length wins.

    Parameters
    ----------
    label : NDArray[np.intp]
        Group of each lattice tile.
    cost : NDArray[np.floating]
        Group-by-lattice-tile cost, shape ``(G, m)``.
    reserve_cost : NDArray[np.floating]
        Cost of each tile in the reserve, shape ``(m,)``.
    nbrs : list of list of int
        Tile neighbors.
    depth : int
        Maximum number of groups after the split group. Default: 3.
    max_iter : int
        Upper bound on passes over all groups. Default: 20.

    Returns
    -------
    NDArray[np.intp]
        Updated labels.
    """
    label = label.copy()
    n_groups = cost.shape[0]

    def price(g: int, t: int) -> float:
        """Cost of tile *t* held by group *g* (the reserve for a negative *g*)."""
        return float(reserve_cost[t] if g < 0 else cost[g, t])

    def tiles_of(g: int, lab: NDArray[np.intp] | None = None) -> list[int]:
        """Tiles of group *g* in *lab* (the current labels by default)."""
        return np.flatnonzero((label if lab is None else lab) == g).tolist()

    counts: dict[int, int] = {}  # pieces of the groups in the current labels

    def count(g: int) -> int:
        if g not in counts:
            counts[g] = len(components_of(tiles_of(g), nbrs))
        return counts[g]

    for _ in range(max_iter):
        progress = False
        for a in range(n_groups):
            pieces = components_of(tiles_of(a), nbrs)
            if len(pieces) < 2:  # the group is in one piece
                continue
            pieces.sort(key=len, reverse=True)
            main = set(pieces[0])  # the largest piece is the main body of the group
            strays = [t for piece in pieces[1:] for t in piece]
            # Tiles next to the main piece that belong to other groups: where the group could grow.
            firsts = sorted({u for t in main for u in nbrs[t] if label[u] not in (a, UNUSABLE)})
            found = None
            # Try the shortest chains first; stop at the first length that gives an improvement.
            for limit in range(1, depth + 1):
                candidates: list[tuple[int, list[int], list[int]]] = []

                for s in strays:
                    for t1 in firsts:
                        if price(a, t1) < FORBIDDEN / 2:
                            _extend_chain(s, [a, int(label[t1])], [t1], limit, label, nbrs, price, candidates)
                best = None
                for s, groups, tiles in candidates:
                    # Apply the chain to a copy and count the pieces of every group it touches.
                    new = label.copy()
                    for g, t in zip(groups, tiles, strict=False):
                        new[t] = g
                    new[s] = groups[-1]
                    # Keep it only if no group gains a piece and the total number of pieces falls.
                    change = 0
                    for g in groups:
                        if g < 0:
                            continue
                        step = len(components_of(tiles_of(g, new), nbrs)) - count(g)
                        if step > 0:
                            break
                        change += step
                    else:
                        step = 0
                    if step > 0 or change >= 0:
                        continue
                    d_cost = sum(price(g, t) - price(int(label[t]), t) for g, t in zip(groups, tiles, strict=False))
                    d_cost += price(groups[-1], s) - price(a, s)
                    if best is None or (change, d_cost) < best[0]:
                        best = ((change, d_cost), new)
                if best is not None:
                    found = best[1]
                    break
            if found is not None:
                label = found
                counts.clear()
                progress = True
        if not progress:
            break
    return label


def repair_split_groups(
    label: NDArray[np.intp],
    cost: NDArray[np.floating],
    reserve_cost: NDArray[np.floating],
    nbrs: list[list[int]],
) -> NDArray[np.intp]:
    """Repeat swaps and chain moves while a round still reduces the number of split groups.

    The arguments are those of :func:`swap_search`; the result is the new label array.
    """
    n_groups = cost.shape[0]
    for _ in range(REPAIR_ROUNDS):
        before = split_groups(label, n_groups, nbrs)
        label = swap_search(label, cost, reserve_cost, nbrs)
        label = chain_search(label, cost, reserve_cost, nbrs, depth=CHAIN_DEPTH)
        if split_groups(label, n_groups, nbrs) >= before:
            break
    return label


def cell_neighbors(cells: Sequence, min_shared_length: float | None = None) -> list[list[int]]:
    """Neighbors of each polygon: those whose borders run alongside it for at least *min_shared_length*."""
    from .adjacency import contact_tolerance, find_bordering_pairs

    cells = list(cells)
    tolerance = contact_tolerance(cells)
    nbrs: list[list[int]] = [[] for _ in cells]
    for i, j, _ in find_bordering_pairs(cells, buffer=tolerance, min_length=max(tolerance, min_shared_length or 0.0)):
        nbrs[i].append(j)
        nbrs[j].append(i)
    return [sorted(x) for x in nbrs]


def group_codes(groups: Sequence) -> tuple[list, NDArray[np.intp]]:
    """The group values in order of first appearance, and the number of the group of each item."""
    number: dict = {}
    codes = np.array([number.setdefault(g, len(number)) for g in groups], dtype=np.intp)
    return list(number), codes


def group_pieces(codes: NDArray[np.intp], nbrs: list[list[int]]) -> list[list[list[int]]]:
    """Connected pieces of each group, the largest first."""
    if len(codes) == 0:
        return []
    return [
        sorted(components_of(np.flatnonzero(codes == g).tolist(), nbrs), key=len, reverse=True)
        for g in range(int(codes.max()) + 1)
    ]


def split_further(pieces: list[list[int]], input_pieces: list[list[int]]) -> bool:
    """Whether a group is split more than its input, both as pieces with the largest first.

    It is when it has more pieces than the input, or when one of its pieces beside the largest holds more places than
    the input piece of the same rank holds items.
    """
    if len(pieces) > len(input_pieces):
        return True
    return any(len(have) > len(had) for have, had in zip(pieces[1:], input_pieces[1:], strict=False))


def swap_keeps_groups(a: int, b: int, label: NDArray[np.intp], nbrs: list[list[int]]) -> bool:
    """Whether exchanging the labels of the places *a* and *b* leaves no group in more pieces than before."""
    if label[a] == label[b]:
        return True
    for out, into in ((a, b), (b, a)):
        places = np.flatnonzero(label == label[out]).tolist()
        swapped = [into if p == out else p for p in places]
        if len(components_of(swapped, nbrs)) > len(components_of(places, nbrs)):
            return False
    return True


def repair_contiguity(
    cells: Sequence,
    groups: Sequence,
    *,
    geometries: Sequence | None = None,
    min_shared_length: float | None = None,
    **removed: NoReturn,
) -> tuple[NDArray[np.intp], list[tuple[Any, list[int]]]]:
    """Exchange the cells of items so that each group's cells form one connected piece.

    Pairs of neighboring groups swap cells, then stray cells move along chains of up to three other groups. Every
    group keeps its number of cells, and the items of a group whose cells change are matched to its cells by where
    they lie relative to each other. The sizes of the cells are not taken into account.

    Parameters
    ----------
    cells : sequence of shapely geometries
        One cell per item: item *i* holds ``cells[i]``.
    groups : sequence
        Group of each item.
    geometries : sequence of shapely geometries or None
        Input geometry of each item. Their centroids say where each group and item belongs, and a group whose
        geometries are in several pieces may stay as split as they are (see :func:`split_further`). ``None``: the
        cells say where the items belong, and every group is to be in one piece.
    min_shared_length : float or None
        Shortest shared border for two cells to be neighbors.

    Returns
    -------
    slot_of : np.ndarray of int, shape (n,)
        Item *i* gets ``cells[slot_of[i]]``. The identity if no group is split further than its input.
    remaining : list of (group, list of int)
        The cells outside the largest piece of each group that is still split further, one entry per piece.
    """
    if removed:
        raise TypeError(
            f"repair_contiguity() no longer takes {', '.join(removed)} (removed in carto-flow 3.0.0); pass the cells "
            "and groups, and geometries for the input regions."
        )
    n = len(groups)
    slot_of = np.arange(n, dtype=np.intp)
    if n == 0:
        return slot_of, []
    cells = list(cells)
    nbrs = cell_neighbors(cells, min_shared_length)
    names, codes = group_codes(groups)
    xy = shapely.get_coordinates(shapely.centroid(np.array(cells, dtype=object)))
    if geometries is None:
        home, input_pieces = xy, [[np.flatnonzero(codes == g).tolist()] for g in range(len(names))]
    else:
        home = shapely.get_coordinates(shapely.centroid(np.array(list(geometries), dtype=object)))
        input_pieces = group_pieces(codes, cell_neighbors(geometries, min_shared_length))

    def too_split(label: NDArray[np.intp]) -> list[tuple[int, list[list[int]]]]:
        return [(g, p) for g, p in enumerate(group_pieces(label, nbrs)) if split_further(p, input_pieces[g])]

    label = codes
    if too_split(codes):
        centers = np.array([home[codes == g].mean(axis=0) for g in range(len(names))])
        cost = ((centers[:, None, :] - xy[None]) ** 2).sum(-1) / (np.ptp(xy, axis=0) ** 2).sum()
        label = repair_split_groups(codes, cost, np.zeros(n), nbrs)
        for g in range(len(names)):
            members = np.flatnonzero(codes == g)
            places = np.flatnonzero(label == g)
            if not np.array_equal(members, places):
                slot_of[match_members(members, np.ones(n, dtype=np.intp), home[members], xy[places])] = places
    return slot_of, [(names[g], sorted(piece)) for g, pieces in too_split(label) for piece in pieces[1:]]


def repair_adjacency(
    cells: list,
    adj_pairs: list[tuple[int, int]],
    *,
    max_passes: int = 3,
    groups: list | None = None,
    min_shared_length: float | None = None,
) -> np.ndarray:
    """Permute slots so that input-adjacent geometry pairs share an edge.

    Parameters
    ----------
    cells : list
        Shapely geometry objects — one per slot.
    adj_pairs : list of (i, j)
        Pairs of district indices that are adjacent in the input geometries.
    max_passes : int
        Maximum repair passes.
    groups : list or None
        Group of each district. A swap is made only if it leaves no group in more pieces.
    min_shared_length : float or None
        Minimum shared border length for adjacency.

    Returns
    -------
    slot_of : np.ndarray[int], shape (n,)
        Permutation array. Identity if no improvement was found.
    """
    n = len(cells)
    slot_of = np.arange(n, dtype=np.intp)
    dist_at = list(range(n))

    if not adj_pairs:
        return slot_of

    nbrs = cell_neighbors(cells, min_shared_length)
    voronoi_adj = [set(x) for x in nbrs]
    # group of the district in each slot
    label = None if groups is None else group_codes(groups)[1]

    def _v_adj(s1: int, s2: int) -> bool:
        return s2 in voronoi_adj[s1]

    district_pairs: defaultdict[int, list[int]] = defaultdict(list)
    for k, (i, j) in enumerate(adj_pairs):
        district_pairs[i].append(k)
        district_pairs[j].append(k)

    def _net_gain_swap(a: int, b: int) -> int:
        sa, sb = slot_of[a], slot_of[b]
        gain = 0
        seen: set[int] = set()
        for d in (a, b):
            for k in district_pairs[d]:
                if k in seen:
                    continue
                seen.add(k)
                pi, pj = adj_pairs[k]
                si, sj = slot_of[pi], slot_of[pj]
                new_si = sb if pi == a else (sa if pi == b else si)
                new_sj = sb if pj == a else (sa if pj == b else sj)
                before = _v_adj(si, sj)
                after = _v_adj(new_si, new_sj)
                gain += int(after) - int(before)
        return gain

    def _do_swap(a: int, b: int) -> None:
        sa, sb = slot_of[a], slot_of[b]
        slot_of[a], slot_of[b] = sb, sa
        dist_at[sa], dist_at[sb] = b, a
        if label is not None:
            label[sa], label[sb] = label[sb], label[sa]

    for _ in range(max_passes):
        violated_districts: set[int] = set()
        for i, j in adj_pairs:
            if not _v_adj(slot_of[i], slot_of[j]):
                violated_districts.add(i)
                violated_districts.add(j)
        if not violated_districts:
            break

        # For each violated district d, compute which slots would satisfy at least
        # one of its required adjacency pairs — i.e. slots neighboring the current
        # slot of each required partner.  The districts currently at those slots are
        # the only candidates that can produce a positive net gain for d, so we
        # restrict the inner loop to this small set (typically ≤30) instead of all n.
        desirable_candidates: dict[int, set[int]] = {}
        for d in violated_districts:
            cands: set[int] = set()
            for k in district_pairs[d]:
                pi, pj = adj_pairs[k]
                partner = pj if pi == d else pi
                for nb_slot in nbrs[slot_of[partner]]:
                    if nb_slot != slot_of[d]:
                        cands.add(dist_at[nb_slot])
            desirable_candidates[d] = cands - {d}

        locked: set[int] = set()
        improved = False
        for d in list(violated_districts):
            if d in locked:
                continue
            best_gain, best_b = 0, -1
            # First try the small set of geometrically useful candidates.
            # Fall back to all violated districts only if nothing is found.
            for b in desirable_candidates.get(d, ()):
                if b in locked:
                    continue
                gain = _net_gain_swap(d, b)
                if gain > best_gain:
                    if label is not None and not swap_keeps_groups(slot_of[d], slot_of[b], label, nbrs):
                        continue
                    best_gain, best_b = gain, b
            if best_gain <= 0:
                for b in violated_districts:
                    if b == d or b in locked or b in desirable_candidates.get(d, ()):
                        continue
                    gain = _net_gain_swap(d, b)
                    if gain > best_gain:
                        if label is not None and not swap_keeps_groups(slot_of[d], slot_of[b], label, nbrs):
                            continue
                        best_gain, best_b = gain, b
            if best_b >= 0:
                _do_swap(d, best_b)
                locked.add(d)
                locked.add(best_b)
                improved = True
        if not improved:
            break

    return slot_of


def __getattr__(name: str) -> NoReturn:
    if name in ("repair_compactness", "repair_group_assignment"):
        raise AttributeError(
            f"{name} was removed in carto-flow 3.0.0; use repair_contiguity (keeps each group in one piece), followed "
            "by repair_adjacency if wanted."
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

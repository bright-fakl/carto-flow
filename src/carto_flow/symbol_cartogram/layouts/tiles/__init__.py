"""Tile layout: TileLayout and TileLayoutOptions."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from ..base import Layout, _apply_kwargs_to_options, _orient_tiling, _validate_lattice_options
from ..data_prep import LayoutData
from ..layout_result import AlgorithmMetrics, LayoutResult, TileLayoutResult
from ._constraints import anchor_points, border_tiles, find_holes, resolve_anchors, validate_anchors

__all__ = ["TileLayout", "TileLayoutOptions", "TileMetrics"]

_COMPONENTS = ("separate", "connected", "spaced")
_FAR_PART_GAP = 3.0  # gap to the largest part, in tile steps, above which a part counts as far
_REPAIR_ROUNDS = 5  # swap and chain searches repeated while they reduce the number of split groups
_CHAIN_DEPTH = 4  # groups in a chain move
_HOLE_ROUNDS = 8  # solves repeated while holes larger than max_hole_tiles remain
_HOLE_PENALTY = 50.0  # reserve cost added to the tiles of a hole, so that a region takes them
_MEMORY_WARNING_BYTES = 2.0e9  # estimated size of the dense matrices above which the layout warns


@dataclass
class TileMetrics:
    """Algorithm-specific metrics for TileLayout.

    Attributes
    ----------
    tiling : str
        Tiling name.
    tile_size : float
        Size of the lattice tiles.
    n_tiles : int
        Lattice tiles in the window.
    n_allowed : int
        Tiles the assignment could use.
    n_parts : int
        Land parts of the input.
    regions_correct : int
        Geometries with exactly their tile count.
    regions_total : int
        Geometries placed.
    n_split_groups : int
        Groups (the geometries themselves without ``group_by``) whose tiles
        form more than one connected piece.
    n_stray_tiles : int
        Tiles outside the largest piece of their group.
    n_pockets : int
        Unused tiles with more than half of their neighbors used.
    pre_morphed : bool
        Whether the assignment used pre-morphed geometries.
    n_holes : int
        Holes: sets of unused tiles, enclosed by used tiles, that do not reach
        the edge of the lattice window.
    n_hole_tiles : int
        Tiles in all holes.
    """

    tiling: str = ""
    tile_size: float = 0.0
    n_tiles: int = 0
    n_allowed: int = 0
    n_parts: int = 0
    regions_correct: int = 0
    regions_total: int = 0
    n_split_groups: int = 0
    n_stray_tiles: int = 0
    n_pockets: int = 0
    pre_morphed: bool = False
    n_holes: int = 0
    n_hole_tiles: int = 0


@dataclass
class TileLayoutOptions:
    """Options for the tile layout.

    Parameters
    ----------
    tiling : Tiling or str
        Tile shape: a ``Tiling`` instance or ``"square"``, ``"hexagon"``,
        ``"triangle"``, ``"quadrilateral"``. Default ``"hexagon"``.
    compactness : float
        Share of the lattice window that is left unused, on a geometric scale
        in [0, 1]: the layout may use ``round(n * (m / n) ** (1 - compactness))``
        of the ``m`` lattice tiles, where ``n`` tiles are needed. At 1 the
        layout uses exactly ``n`` tiles and follows the outline of the map
        exactly, at the cost of larger displacements; below 1 surplus tiles
        let regions stay near their position. Contiguity of groups is
        repaired for compactness below 1 and not guaranteed at 1 or close to it;
        a warning reports groups left in more than one piece. Default 0.75.
    components : {"separate", "connected", "spaced"}
        Where separate land masses (islands, exclaves) are placed: at their
        own position (``"separate"``), against the block of the largest land
        mass on the side of their position (``"connected"``), or with one
        unused tile between them and the block (``"spaced"``). Regions only
        use tiles of their own land mass in all modes.
    pre_morph : bool
        Morph the geometries into a flow cartogram with equal area per tile
        before the assignment, and assign by the morphed geometries. The land
        masses and the usable tiles still follow the input geometries.
        Recommended when region sizes differ widely. Default False.
    morph_options : MorphOptions or None
        Options for the pre-morph. None gives ``MorphOptions(n_iter=100)``.
    protect_contacts : bool
        With one tile per region, reject a move or swap that lowers the number
        of touching pairs of neighboring regions among the regions it moves,
        and keep the result of the protected descent only if it leaves at least
        as many neighbor pairs touching as the unprotected descent. This keeps
        more neighbors in contact and can allow more false contacts and larger
        displacement. Default False.
    max_hole_tiles : int or None
        Largest hole, in tiles, that the layout leaves. A hole is a connected
        set of unused tiles, enclosed by used tiles, that does not reach the
        edge of the lattice window; holes show mostly at low compactness. None
        (default) leaves holes as the assignment produces them. With 0 the
        layout fills every hole, with N it fills holes of more than N tiles. A
        hole is filled by making its tiles usable (also tiles outside the
        allocation) and solving the assignment again with a cost on leaving
        them unused, so the tile counts do not change and the unused tiles
        move to the outline; this can raise displacements. The layout warns when
        larger holes remain after the repeated solves, and the contact descent
        does not make a move that creates one.
    anchors : dict or None
        Positions that override the geometry. Keys are index labels of the
        input GeoDataFrame (with ``group_by`` the label of any row of the
        group, and one anchor per group); values are either a point
        ``(x, y)`` in data coordinates, or ``{"relative_to": label, "offset":
        (dx, dy)}`` with the offset in tile steps (the distance of neighboring
        tile centers, along the data axes) from the anchored position of the
        region *label*, or from the centroid of its geometry if it is not
        anchored. A region of one tile is fixed to the lattice tile nearest to
        its position, and the other regions are placed around it. The lattice
        window grows to hold positions outside it, up to the longer side of
        the window beyond each edge; ``compactness`` keeps referring to the
        window of the geometries. A region or
        group of more tiles has its geometry moved so that its centroid lies at
        the position, and its tiles follow it, so its tile count and shape
        come from the assignment as usual. The land masses and the usable
        tiles follow the moved geometry. Raises ``ValueError`` for unknown
        labels, two anchors for one region or group, relative anchors that form
        a cycle, positions farther outside the lattice window than it may grow,
        and two regions of one tile on the same tile. Default None.
    spacing : float
        Gap between drawn symbols as a fraction of tile size (0-1). It does
        not change the assignment. Default 0.05.
    rotation : float
        Rotation of the tile lattice in degrees, counter-clockwise, about the
        center of the region that the tiles cover. Default 0.0.
    offset : tuple of float
        Shift of the tile lattice as ``(u, v)`` in multiples of the two
        translation vectors of the lattice (see
        :meth:`~carto_flow.symbol_cartogram.Tiling.with_offset`). Default
        ``(0.0, 0.0)``.
    """

    tiling: object = "hexagon"  # Tiling | str, but avoid circular import
    compactness: float = 0.75
    components: Literal["separate", "connected", "spaced"] = "separate"
    pre_morph: bool = False
    morph_options: object = None  # MorphOptions | None, imported lazily
    protect_contacts: bool = False
    max_hole_tiles: int | None = None
    anchors: dict | None = None
    spacing: float = 0.05
    rotation: float = 0.0
    offset: tuple[float, float] = (0.0, 0.0)

    def validate(self) -> None:
        """Validate options."""
        _validate_lattice_options(self.rotation, self.offset)
        if not 0.0 <= self.compactness <= 1.0:
            raise ValueError(f"compactness must be between 0 and 1, got {self.compactness}")
        if self.components not in _COMPONENTS:
            raise ValueError(f"components must be one of {_COMPONENTS}, got {self.components!r}")
        if self.max_hole_tiles is not None and (
            isinstance(self.max_hole_tiles, bool)
            or not isinstance(self.max_hole_tiles, (int, np.integer))
            or self.max_hole_tiles < 0
        ):
            raise ValueError(f"max_hole_tiles must be None or an integer >= 0, got {self.max_hole_tiles!r}")
        validate_anchors(self.anchors)
        if not 0 <= self.spacing <= 1:
            raise ValueError(f"spacing must be between 0 and 1, got {self.spacing}")


def _part_key(part: shapely.Geometry) -> tuple[float, float, float]:
    """Sort key of a part: largest first, ties by position."""
    c = part.centroid
    return (-round(part.area, 6), round(c.x, 6), round(c.y, 6))


def _warn_far_parts(geometries: list, step: float) -> None:
    """Warn about geometries with a distant part that moves their centroid by more than one tile step."""
    rows = []
    for i, g in enumerate(geometries):
        pieces = list(getattr(g, "geoms", [g]))
        if len(pieces) < 2:
            continue
        main = max(pieces, key=lambda p: p.area)
        if g.centroid.distance(main.centroid) > step and max(main.distance(p) for p in pieces) > _FAR_PART_GAP * step:
            rows.append(i)
    if rows:
        listed = ", ".join(map(str, rows[:5])) + (", ..." if len(rows) > 5 else "")
        warnings.warn(
            f"{len(rows)} geometr{'y has' if len(rows) == 1 else 'ies have'} a part far from the largest one "
            f"(row {listed}). It shifts the position of the region and widens the lattice window; "
            "consider removing or separating such parts",
            UserWarning,
            stacklevel=4,
        )


def _canonical_order(geometries: list, bounds: tuple[float, float, float, float]) -> NDArray[np.intp]:
    """Order of geometries by centroid x, then y, then area, independent of their input order.

    Coordinates are rounded relative to the extent of *bounds* so that
    floating-point noise does not change the order; ties keep the input order.
    """
    extent = max(bounds[2] - bounds[0], bounds[3] - bounds[1], 1e-12)
    cents = np.array([g.centroid.coords[0] for g in geometries], dtype=float)
    key = np.round((cents - np.array(bounds[:2])) / extent * 1e6)
    area = np.round(np.array([g.area for g in geometries]) / max(sum(g.area for g in geometries), 1e-300) * 1e6)
    return np.lexsort((area, key[:, 1], key[:, 0])).astype(np.intp)


def _split_capacity(areas: NDArray[np.floating], k: int) -> NDArray[np.intp]:
    """Split *k* tiles over parts in proportion to their areas; the first part keeps at least one."""
    caps = np.zeros(len(areas), dtype=np.intp)
    if k <= 1 or len(areas) == 1:
        caps[0] = k
        return caps
    share = k * areas / areas.sum()
    caps = np.floor(share).astype(np.intp)
    caps[0] = max(caps[0], 1)
    while caps.sum() < k:
        caps[int(np.argmax(share - caps))] += 1
    while caps.sum() > k and (caps > 1).any():
        caps[int(np.argmax(np.where(caps > 1, caps - share, -np.inf)))] -= 1
    return caps


class TileLayout(Layout):
    """Layout that gives every region tiles of a lattice, by allocation and assignment.

    The layout first allocates the tiles it may use: the silhouette of each
    land mass, with a number of tiles set by ``compactness``. It then assigns
    tiles to regions, or to groups with ``group_by``, so that each gets
    exactly its tile count and stays near its geometry. Regions use only tiles
    of their own land mass. A region with parts far from its main part
    receives a share of its tile count for each remote part when the share
    rounds to a whole tile.

    The tiles are assigned by exact optimal transport with a reserve that takes
    the unused tiles. With one tile per region and no grouping this is the
    transport problem with a capacity of 1 per region, followed by swaps and
    moves that keep neighboring regions in contact. With ``tile_count`` or
    ``group_by``, the capacity is the tile count, and a swap search and chain
    moves, repeated while they help, keep each region or group in one piece. Within a group, tiles go to the
    group's geometries by matching their centroids, after fitting the
    centroids to the tiles by translation and uniform scaling.

    Parameters
    ----------
    options : TileLayoutOptions, optional
        Full options object (positional only). Defaults to TileLayoutOptions().
    **kwargs
        Individual option overrides applied on top of *options*.

    Examples
    --------
    >>> layout = TileLayout()
    >>> layout = TileLayout(compactness=0.5, pre_morph=True)

    Notes
    -----
    The tiles are solved as a dense assignment whose size is the number of
    usable tiles, so time and memory grow with its square; the layout warns
    when the dense matrices are estimated to exceed 2 GB. The result does not
    depend on the order of the input rows. The lattice window
    and tile size follow the geometries: a tile has the mean area of a tile
    needed. ``size_normalization`` does not change the assignment.
    """

    supports_group_by = True

    def __init__(self, options: TileLayoutOptions | None = None, /, **kwargs) -> None:
        if options is None:
            options = TileLayoutOptions()
        self._options = _apply_kwargs_to_options(options, kwargs)
        self._options.validate()

    def _compute(self, data: LayoutData, show_progress: bool = True, save_history: bool = False) -> LayoutResult:
        """Allocate and assign tiles and return the result.

        Parameters
        ----------
        data : LayoutData
            Preprocessed layout data.
        show_progress : bool
            Not used.
        save_history : bool
            Not used.

        Returns
        -------
        LayoutResult
            A :class:`TileLayoutResult`.
        """
        from ...tiling import resolve_tiling
        from ..mosaic import _build_geodataframes, _build_transforms
        from ._allocation import allocate_tiles, allocation_size, land_parts
        from ._assignment import (
            FORBIDDEN,
            chain_search,
            group_cost,
            neighbor_lists,
            split_groups,
            swap_search,
            tile_step,
            transport_labels,
        )

        opts = self._options
        source_gdf = data.source_gdf
        geometries = list(shapely.make_valid(np.asarray(list(source_gdf.geometry), dtype=object)))
        n_geoms = len(geometries)
        counts = (data.counts_G if data.counts_G is not None else np.ones(n_geoms)).astype(np.intp)
        n = int(counts.sum())
        if n == 0:
            raise ValueError("TileLayout needs at least one tile to place")

        # Units: the geometries themselves, or the groups of group_by.
        if data.group_ids_G is not None:
            _, unit_of_geom = np.unique(data.group_ids_G, return_inverse=True)
        else:
            unit_of_geom = np.arange(n_geoms)
        unit_of_geom = unit_of_geom.astype(np.intp)
        n_units = int(unit_of_geom.max()) + 1
        unit_cap = np.bincount(unit_of_geom, weights=counts, minlength=n_units).astype(np.intp)
        unit_geom = [
            shapely.union_all([geometries[i] for i in np.flatnonzero(unit_of_geom == u)]) for u in range(n_units)
        ]

        # Lattice: tiles with the area of one needed tile, over the window of the geometries.
        tiling_obj = _orient_tiling(resolve_tiling(opts.tiling), opts.rotation, opts.offset)
        tile_area = math.fsum(g.area for g in unit_geom) / n
        probe = tiling_obj.generate(bounds=(-1.0, -1.0, 1.0, 1.0), tile_size=1.0)
        unit_area = probe.canonical_tile.area / probe.tile_size**2
        tile_size = float(np.sqrt(tile_area / unit_area))
        minx, miny, maxx, maxy = data.bounds
        width, height = maxx - minx, maxy - miny
        needed = 2.0 * n * tile_area
        if width * height < needed:
            grow = float(np.sqrt(needed / (width * height)))
            cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
            minx, maxx = cx - width * grow / 2, cx + width * grow / 2
            miny, maxy = cy - height * grow / 2, cy + height * grow / 2
        tiling_result = tiling_obj.generate(bounds=(minx, miny, maxx, maxy), tile_size=tile_size)
        centers = np.asarray(tiling_result.centers, dtype=float)
        n_window = len(centers)  # tiles of the window of the geometries, which compactness refers to
        unit_centroid = np.array([g.centroid.coords[0] for g in unit_geom], dtype=float)
        if opts.anchors:  # the window grows to hold the anchored positions
            step = tile_step(centers)
            pts, _ = anchor_points(opts.anchors, list(source_gdf.index), unit_of_geom, unit_cap, unit_centroid, step)
            xy = np.array(list(pts.values()))
            reach = max(maxx - minx, maxy - miny)  # farthest an anchor may lie outside the window
            for key, point in pts.items():
                if (point < np.array([minx, miny]) - reach).any() or (point > np.array([maxx, maxy]) + reach).any():
                    where = tuple(float(v) for v in point)
                    raise ValueError(f"anchor {key!r} at {where} lies outside the lattice window")
            lo, hi = np.minimum(xy.min(0), (minx, miny)), np.maximum(xy.max(0), (maxx, maxy))
            if (lo < (minx, miny)).any() or (hi > (maxx, maxy)).any():
                # grow equally on opposite sides: the lattice is anchored at the window center, so its tiles stay put
                mid = np.array([minx + maxx, miny + maxy]) / 2
                half = np.maximum(mid - lo, hi - mid) + 2 * step
                minx, miny = mid - half
                maxx, maxy = mid + half
                tiling_result = tiling_obj.generate(bounds=(minx, miny, maxx, maxy), tile_size=tile_size)
                centers = np.asarray(tiling_result.centers, dtype=float)
        n_lattice = len(centers)
        if n_lattice < n:
            raise ValueError(f"The lattice window has {n_lattice} tiles for {n} needed")
        nbrs = neighbor_lists(tiling_result.adjacency)
        step = tile_step(centers)

        # Anchors: shift of the anchored units and the lattice tile of the units of one tile.
        shifts: dict[int, tuple[NDArray[np.floating], int | None]] = {}
        if opts.anchors:
            shifts = resolve_anchors(
                opts.anchors, list(source_gdf.index), unit_of_geom, unit_cap, unit_centroid, centers, step
            )

        # Canonical order of the units (by position, then area) so that the result does not depend on row order.
        unit_order = _canonical_order(unit_geom, data.bounds)
        geom_rank = np.empty(n_geoms, dtype=np.intp)
        geom_rank[_canonical_order(geometries, data.bounds)] = np.arange(n_geoms)

        # Pieces: the parts of a unit that receive tiles. A part within one tile of the main part joins it;
        # remote parts receive a share of the unit's tiles that rounds to at least one.
        piece_geom: list = []
        piece_cap: list[int] = []
        piece_unit: list[int] = []
        for u in unit_order.tolist():
            if unit_cap[u] == 0:
                continue
            parts = sorted(getattr(unit_geom[u], "geoms", [unit_geom[u]]), key=_part_key)
            parts = [p for p in parts if not p.is_empty]
            main = parts[0]
            core = [p for p in parts if p.distance(main) < step]
            remote = [p for p in parts if all(p is not q for q in core)]
            shapes = [shapely.union_all(core), *remote]
            caps = _split_capacity(np.array([s.area for s in shapes]), int(unit_cap[u]))
            for shape, cap in zip(shapes, caps.tolist(), strict=True):
                if cap > 0:
                    piece_geom.append(shape)
                    piece_cap.append(cap)
                    piece_unit.append(u)
        n_pieces = len(piece_geom)
        capacity = np.array(piece_cap, dtype=np.intp)
        piece_unit_arr = np.array(piece_unit, dtype=np.intp)

        # Land parts of the input geometries; outlines for the silhouette come from the working geometries.
        working, morphed = self._working_geometries(piece_geom, capacity)
        pin_tile = np.full(n_pieces, -1, dtype=np.intp)
        if shifts:
            from shapely import affinity

            for p, u in enumerate(piece_unit):
                if u in shifts:
                    (dx, dy), tile = shifts[u][0], shifts[u][1]
                    piece_geom[p] = affinity.translate(piece_geom[p], dx, dy)
                    working[p] = affinity.translate(working[p], dx, dy)
                    if tile is not None and piece_unit.count(u) == 1:
                        pin_tile[p] = tile
        parts, piece_part = land_parts(piece_geom)
        need = np.bincount(piece_part, weights=capacity, minlength=len(parts)).astype(np.intp)
        order = np.argsort(-need, kind="stable")
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        piece_part = rank[piece_part]
        need = need[order]
        outlines = []
        for j in range(len(parts)):
            shapes_j = [working[p] for p in np.flatnonzero(piece_part == j)]
            outline = shapely.union_all(shapes_j).buffer(0)
            outlines.append(outline if not outline.is_empty else parts[order[j]])

        _warn_far_parts(geometries, step)

        size = allocation_size(n, n_window, opts.compactness)
        allocation = allocate_tiles(outlines, need, centers, tiling_result.adjacency, size, opts.components)
        allowed = allocation.tiles
        part_of_tile = allocation.part_of_tile.copy()
        pinned = np.flatnonzero(pin_tile >= 0)
        if len(pinned):
            allowed = np.union1d(allowed, pin_tile[pinned]).astype(np.intp)
            part_of_tile[pin_tile[pinned]] = piece_part[pinned]

        dense_bytes = 8.0 * (n_pieces * n_lattice + 3.0 * len(allowed) ** 2)
        if dense_bytes > _MEMORY_WARNING_BYTES:
            warnings.warn(
                f"TileLayout builds dense matrices of about {dense_bytes / 1e9:.1f} GB "
                f"({n_pieces} pieces, {len(allowed)} usable of {n_lattice} lattice tiles); "
                "lower compactness toward 1 or use fewer regions to reduce it",
                UserWarning,
                stacklevel=3,
            )

        plain = data.group_ids_G is None and bool(np.all(capacity == 1)) and n_pieces == n_geoms
        border = border_tiles(nbrs)
        max_hole = opts.max_hole_tiles

        def solve(allowed, part_of_tile, penalty):
            """Cost, labels and reserve cost of the assignment over the allowed tiles."""
            # Transport of the allowed tiles to the pieces, restricted to the land part of each piece.
            cost = np.full((n_pieces, n_lattice), FORBIDDEN)
            foreign = part_of_tile[allowed][None, :] != piece_part[:, None]
            cost[:, allowed] = group_cost(working, centers[allowed], step) + foreign * FORBIDDEN
            for p in pinned:  # the tile of an anchored region is for that region only
                cost[:, pin_tile[p]] = FORBIDDEN
                cost[p, pin_tile[p]] = -FORBIDDEN
            label, reserve_cost = transport_labels(
                cost,
                capacity,
                allowed,
                centers,
                nbrs,
                step,
                neighbor_iterations=0 if plain else 3,
                extra_reserve=penalty,
            )
            if plain:
                label = self._contact_descent(
                    label,
                    allowed,
                    centers,
                    nbrs,
                    working,
                    geometries,
                    piece_unit_arr,
                    part_of_tile,
                    piece_part,
                    step,
                    pin_tile,
                    max_hole,
                )
            else:
                for _ in range(_REPAIR_ROUNDS):
                    before = split_groups(label, n_pieces, nbrs)
                    label = swap_search(label, cost, reserve_cost, nbrs)
                    label = chain_search(label, cost, reserve_cost, nbrs, depth=_CHAIN_DEPTH)
                    if split_groups(label, n_pieces, nbrs) >= before:
                        break
            return cost, label

        penalty = np.zeros(n_lattice) if max_hole is not None else None
        cost, label = solve(allowed, part_of_tile, penalty)
        if max_hole is not None and penalty is not None:
            best = (cost, label, allowed, 10**9)
            for _ in range(_HOLE_ROUNDS):
                holes = [h for h in find_holes(label >= 0, nbrs, border) if len(h) > max_hole]
                size_now = sum(len(h) for h in holes)
                if size_now < best[3]:
                    best = (cost, label, allowed, size_now)
                if not holes:
                    break
                for hole in holes:
                    penalty[hole] = _HOLE_PENALTY
                    usable = set(allowed.tolist())
                    for t in hole:
                        owners = [int(label[u]) for u in nbrs[t] if label[u] >= 0]
                        if t not in usable and owners:  # a tile outside the allocation joins the part around it
                            part_of_tile[t] = np.bincount(piece_part[owners]).argmax()
                    allowed = np.union1d(allowed, hole).astype(np.intp)
                cost, label = solve(allowed, part_of_tile, penalty)
            else:
                holes = [h for h in find_holes(label >= 0, nbrs, border) if len(h) > max_hole]
                size_now = sum(len(h) for h in holes)
                if size_now < best[3]:
                    best = (cost, label, allowed, size_now)
            cost, label, allowed, size_now = best
            if size_now:
                warnings.warn(
                    f"Holes larger than {max_hole} tile(s) remain ({size_now} tiles in holes)",
                    UserWarning,
                    stacklevel=3,
                )
        used = np.flatnonzero(label >= 0)
        n_split_pieces = split_groups(label, n_pieces, nbrs)[0]
        if n_split_pieces:
            warnings.warn(
                f"{n_split_pieces} group(s) are split into more than one piece; contiguity is not guaranteed "
                "for compactness close to 1",
                UserWarning,
                stacklevel=3,
            )
        if np.any(cost[label[used], used] >= FORBIDDEN / 2):
            warnings.warn("Some tiles lie outside the land mass of their region", UserWarning, stacklevel=3)

        # Tiles of each unit go to its geometries.
        assignment = np.full(n_lattice, -1, dtype=np.intp)
        for u in range(n_units):
            tiles = used[piece_unit_arr[label[used]] == u]
            members = np.flatnonzero(unit_of_geom == u).astype(np.intp)
            members = members[np.argsort(geom_rank[members], kind="stable")]
            if len(tiles) == 0:
                continue
            if len(members) == 1:
                assignment[tiles] = members[0]
            else:
                assignment[tiles] = self._match_members(members, counts, geometries, centers[tiles], tiles)

        output_tiles = sorted(np.flatnonzero(assignment >= 0).tolist())
        sizes_G = data.sizes_G if data.sizes_G is not None else data.sizes
        tiles_gdf, regions_gdf = _build_geodataframes(
            assignment,
            output_tiles,
            tiling_result,
            float(tiling_result.tile_size),
            counts,
            source_gdf,
            data.group_ids_G,
        )
        transforms, src_idx = _build_transforms(assignment, output_tiles, tiling_result, sizes_G, spacing=opts.spacing)
        crs = source_gdf.crs.to_wkt() if source_gdf.crs is not None else None
        per_region = np.bincount(assignment[assignment >= 0], minlength=n_geoms)
        regions_correct = int(np.sum(per_region == counts))
        n_split, n_stray = split_groups(label, n_pieces, nbrs)
        final_holes = find_holes(label >= 0, nbrs, border)
        unused = np.flatnonzero(label < 0)
        k_pocket = max(len(x) for x in nbrs) // 2 + 1
        n_pockets = int(sum(1 for t in unused if sum(1 for u in nbrs[t] if label[u] >= 0) >= k_pocket))
        metrics = AlgorithmMetrics(
            converged=regions_correct == n_geoms and n_split == 0,
            iterations=1,
            final_overlaps=0,
            algorithm=TileMetrics(
                tiling=opts.tiling if isinstance(opts.tiling, str) else type(tiling_obj).__name__,
                tile_size=float(tiling_result.tile_size),
                n_tiles=n_lattice,
                n_allowed=len(allowed),
                n_parts=len(parts),
                regions_correct=regions_correct,
                regions_total=n_geoms,
                n_split_groups=n_split,
                n_stray_tiles=n_stray,
                n_pockets=n_pockets,
                pre_morphed=morphed,
                n_holes=len(final_holes),
                n_hole_tiles=sum(len(h) for h in final_holes),
            ),
        )
        return TileLayoutResult(
            canonical_symbol=tiling_obj.canonical_symbol(),
            transforms=transforms,
            base_size=float(tiling_obj.symbol_size_for_tile_size(tiling_result.tile_size)),
            positions=data.geometry_positions if data.geometry_positions is not None else data.positions,
            sizes=data.sizes,
            adjacency=data.adjacency,
            bounds=data.bounds,
            crs=crs,
            metrics=metrics,
            tiling_result=tiling_result,
            assignments=np.array(output_tiles, dtype=np.intp),
            tiles_gdf=tiles_gdf,
            regions_gdf=regions_gdf,
            counts=counts,
            core_tile_indices=allowed,
            pool_tile_indices=allowed,
            valid_mask=data.valid_mask,
            source_indices=src_idx,
            group_ids=data.group_ids_G[src_idx] if data.group_ids_G is not None else None,
        )

    def _working_geometries(self, pieces: list, capacity: NDArray[np.intp]) -> tuple[list, bool]:
        """Geometries the assignment draws tiles to (the pieces, or their flow cartogram) and whether they are morphed."""
        if not self._options.pre_morph or len(pieces) < 2:
            return list(pieces), False
        import geopandas as gpd

        from ....flow_cartogram import create_flow_cartogram
        from ....flow_cartogram.options import MorphOptions

        morph_opts = self._options.morph_options or MorphOptions(n_iter=100, show_progress=False)
        source = gpd.GeoDataFrame({"count": capacity.astype(np.float64)}, geometry=list(pieces))
        try:
            best = create_flow_cartogram(source, "count", options=morph_opts, validate=False).best
            morphed = None if best is None else list(shapely.make_valid(np.asarray(best.geometry, dtype=object)))
        except Exception as error:  # the layout falls back to the input geometries
            warnings.warn(f"pre_morph failed ({error}); using the input geometries", UserWarning, stacklevel=4)
            return list(pieces), False
        if morphed is None or any(g is None or g.is_empty for g in morphed):
            warnings.warn(
                "pre_morph returned no usable geometry; using the input geometries", UserWarning, stacklevel=4
            )
            return list(pieces), False
        return morphed, True

    def _contact_descent(
        self,
        label: NDArray[np.intp],
        allowed: NDArray[np.intp],
        centers: NDArray[np.floating],
        nbrs: list[list[int]],
        working: list,
        geometries: list,
        piece_unit: NDArray[np.intp],
        part_of_tile: NDArray[np.intp],
        piece_part: NDArray[np.intp],
        step: float,
        pin_tile: NDArray[np.intp],
        max_hole: int | None,
    ) -> NDArray[np.intp]:
        """Improve the contacts of regions with one tile each; return the updated labels.

        With ``protect_contacts`` the descent that rejects moves losing contacts
        is run next to the plain descent, and the one that leaves more neighbor
        pairs touching is kept (the protected one on a tie).
        """
        from ....geo_utils.adjacency import find_bordering_pairs
        from ._descent import contact_descent

        n = len(working)
        tile_of: NDArray[np.intp] = np.empty(n, dtype=np.intp)
        used = np.flatnonzero(label >= 0)
        tile_of[label[used]] = used
        targets = np.array([g.centroid.coords[0] for g in working], dtype=float)
        piece_of_unit = np.empty(len(piece_unit), dtype=np.intp)
        piece_of_unit[piece_unit] = np.arange(n)
        pairs = sorted(
            (min(piece_of_unit[i], piece_of_unit[j]), max(piece_of_unit[i], piece_of_unit[j]))
            for i, j, _ in find_bordering_pairs(geometries)
        )

        held = set(pin_tile[pin_tile >= 0].tolist())  # tiles fixed by anchors, usable only by their region

        def descend(protect: bool) -> NDArray[np.intp]:
            return contact_descent(
                tile_of,
                allowed,
                centers,
                nbrs,
                targets,
                pairs,
                step,
                tile_ok=lambda t, g: bool(part_of_tile[t] == piece_part[g])
                and (t == pin_tile[g] if pin_tile[g] >= 0 else t not in held),
                protect_contacts=protect,
                max_hole=max_hole,
            )

        result = descend(self._options.protect_contacts)
        if self._options.protect_contacts:
            plain = descend(False)
            nbr_sets = [set(x) for x in nbrs]

            def touching(tiles: NDArray[np.intp]) -> int:
                return sum(int(tiles[b] in nbr_sets[tiles[a]]) for a, b in pairs)

            if touching(plain) > touching(result):
                result = plain
        tile_of = result
        out = np.where(label == -2, -2, -1).astype(np.intp)
        out[tile_of] = np.arange(n)
        return out

    @staticmethod
    def _match_members(
        members: NDArray[np.intp],
        counts: NDArray[np.intp],
        geometries: list,
        tile_centers: NDArray[np.floating],
        tiles: NDArray[np.intp],
    ) -> NDArray[np.intp]:
        """Geometry of each tile of a group: centroids of the members fitted to the tiles, then matched."""
        cents = np.array([geometries[i].centroid.coords[0] for i in members], dtype=float)
        rep = np.repeat(np.arange(len(members)), counts[members])
        weights = counts[members].astype(float)
        mu_c = (cents * weights[:, None]).sum(0) / weights.sum()
        mu_t = tile_centers.mean(0)
        spread_c = float(np.sqrt((weights * ((cents - mu_c) ** 2).sum(1)).sum() / weights.sum()))
        spread_t = float(np.sqrt(((tile_centers - mu_t) ** 2).sum(1).mean()))
        scale = spread_t / spread_c if spread_c > 0 else 1.0
        fitted = (cents[rep] - mu_c) * scale + mu_t
        d = ((fitted[:, None, :] - tile_centers[None, :, :]) ** 2).sum(-1)
        rows, cols = linear_sum_assignment(d)
        out = np.empty(len(tiles), dtype=np.intp)
        out[cols] = members[rep[rows]]
        return out

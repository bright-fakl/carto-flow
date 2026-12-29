"""A cartogram built from a tilegram document alone; see :meth:`SymbolCartogram.from_tilegram`."""

from __future__ import annotations

import copy
import dataclasses
import itertools
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import shapely
from scipy.sparse import csr_array

from ..geo_utils.plane import RADIUS
from ._resize import _resize, _resized
from ._tilegram_read import (
    _TILEGRAM_VERSION,
    _load,
    _reference,
    _validate,
    gnomonic,
    sphere_tile_vectors,
)
from .tilegram import (
    _MAX_TILES,
    _cannot_apply,
    _canvas_runs,
    _columns,
    _json_value,
    _land_pieces,
    _lonlat_point,
    _region_problems,
    _reject_off_map,
    _rings,
    _same_tiles,
    _sphere_source,
)

if TYPE_CHECKING:
    import geopandas as gpd
    from numpy.typing import NDArray

    from .layouts.layout_result import TileLayoutResult
    from .result import SymbolCartogram
    from .styling import Styling


# ---------------------------------------------------------------------------
# The part of a document that carto-flow uses
# ---------------------------------------------------------------------------


def _keep(item: dict[str, Any], *keys: str) -> dict[str, Any]:
    return {key: copy.deepcopy(item[key]) for key in keys if key in item}


def _ring_of(ring: Any) -> list[list[float]]:
    return _rings(shapely.Polygon(ring))[0]


def _sphere_tiles_of(lattice: dict[str, Any]) -> list[dict[str, Any]]:
    """The tiles of a sphere lattice as a writer gives them: corners counterclockwise, seen from outside."""
    out = []
    for center, corners in zip(*sphere_tile_vectors(lattice), strict=True):
        ring = gnomonic(center, corners)
        assert ring is not None  # noqa: S101 (checked by _validate)
        if not shapely.LinearRing(ring).is_ccw:
            corners = corners[::-1]
        out.append({"center": _lonlat_point(center), "corners": [_lonlat_point(c) for c in corners]})
    return out


def _used_part(document: dict[str, Any]) -> dict[str, Any]:
    """The fields of a valid document that carto-flow uses, with the rings as in GeoJSON.

    A ``crs`` that cannot be parsed is dropped with a warning.
    """
    out: dict[str, Any] = {"format": "tilegram", "version": _TILEGRAM_VERSION}
    source = document["lattice"]
    sphere = source["type"] == "sphere"
    crs = document.get("crs")
    if crs is not None:
        import pyproj

        try:
            geographic = pyproj.CRS.from_user_input(crs).is_geographic
        except pyproj.exceptions.CRSError:
            warnings.warn(f"The crs of the tilegram document cannot be read and is ignored: {crs[:80]!r}", stacklevel=4)
        else:
            if sphere and not geographic:
                warnings.warn(
                    f"The crs of a sphere lattice is geographic; the crs of the tilegram document is ignored: "
                    f"{crs[:80]!r}",
                    stacklevel=4,
                )
            else:
                out["crs"] = crs

    lattice = _keep(source, "type", "basis", "edges", "corner_edges", "canvas")
    if sphere:
        lattice["tiles"] = _sphere_tiles_of(source)
    else:
        key = "tiles" if source["type"] == "explicit" else "prototiles"
        lattice[key] = [
            {**_keep(tile, "center", "neighbors", "corner_neighbors"), "polygon": _ring_of(tile["polygon"])}
            for tile in source[key]
        ]
    out["lattice"] = lattice
    out["regions"] = [_keep(r, "id", "name", "group", "tiles", "properties") for r in document["regions"]]
    if document.get("groups"):
        out["groups"] = [_keep(g, "id", "name", "contiguous") for g in document["groups"]]
    if document.get("relations"):
        out["relations"] = [_keep(r, "a", "b", "weight") for r in document["relations"]]
    references = []
    for reference in document.get("references", []):
        shapes = []
        for shape in reference.get("shapes", []):
            polygons = [_rings(shapely.Polygon(rings[0], rings[1:])) for rings in shape["polygons"]]
            shapes.append({**_keep(shape, "region", "group"), "polygons": polygons})
        if shapes:
            references.append({"id": reference["id"], "shapes": shapes})
    if references:
        out["references"] = references
    out["assignment"] = copy.deepcopy(document["assignment"])
    return out


# ---------------------------------------------------------------------------
# Lattice
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _Lattice:
    """The tiles of the lattice of a document."""

    index: dict[tuple[int, ...], int]  # tile reference to lattice tile
    shapes: list[shapely.Polygon]  # the prototiles, or the tiles of an explicit lattice
    centers: NDArray[np.floating]  # center of each shape, as the document gives it
    shape_of: NDArray[np.intp]  # shape of each tile
    offsets: NDArray[np.floating]  # translation of the shape of each tile
    adjacency: csr_array  # shared edges
    vertex_adjacency: csr_array  # shared corners only
    edge: NDArray[np.bool_]  # tiles on the rim of the lattice

    @property
    def polygons(self) -> list[shapely.Polygon]:
        return [
            shapely.transform(self.shapes[k], lambda c, d=d: c + d)
            for k, d in zip(self.shape_of.tolist(), self.offsets, strict=True)
        ]


def _sparse(pairs: set[tuple[int, int]], n: int) -> csr_array:
    """Symmetric boolean (n, n) matrix of the tile pairs, with sorted column indices."""
    both = sorted(pairs | {(b, a) for a, b in pairs})
    rows = np.array([a for a, _ in both], dtype=np.int32)
    cols = np.array([b for _, b in both], dtype=np.int32)
    matrix = csr_array((np.ones(len(both), dtype=bool), (rows, cols)), shape=(n, n))
    matrix.sort_indices()
    return matrix


def _canvas_tiles(lattice: dict[str, Any]) -> list[tuple[int, ...]]:
    """The tiles ``(i, j, k)`` of the canvas runs of a periodic lattice."""
    runs = [[int(v) for v in run] for run in lattice.get("canvas", [])]
    if sum(last - first + 1 for _, _, first, last in runs) > _MAX_TILES:
        raise ValueError(f"The canvas of the lattice has more than {_MAX_TILES} tiles.")
    return [(i, j, k) for j, k, first, last in runs for i in range(first, last + 1)]


def _periodic(
    lattice: dict[str, Any],
    refs: list[tuple[int, ...]],
    canvas: Sequence[tuple[int, ...]] = (),
    crs: str | None = None,
) -> _Lattice:
    """The tiles of a periodic lattice on which the gaps of a map with the assigned tiles *refs* are found.

    These are the tiles of *canvas* if it holds every one of *refs*. Otherwise they are the tiles of *canvas* and *refs*
    and the cells around *refs*, or around cell (0, 0) without any. Of those cells, the tiles beyond the outline of the
    map of a projected *crs* are no tiles: an empty place next to the outline is not enclosed.
    """
    from .layouts.tiles import _beyond_the_map

    basis = np.asarray(lattice["basis"], dtype=float)
    prototiles = lattice["prototiles"]
    shapes = [shapely.Polygon(p["polygon"]) for p in prototiles]
    n_shapes = len(prototiles)
    tiles = set(canvas)
    if not tiles or not tiles.issuperset(refs):
        cells = np.array([r[:2] for r in refs] or [(0, 0)])
        # Two cells beyond the assigned tiles, so that every enclosed tile is part of the lattice.
        low, high = cells.min(axis=0) - 2, cells.max(axis=0) + 2
        if np.prod(high - low + 1) * n_shapes > _MAX_TILES:
            raise ValueError(f"The assigned tiles span more than {_MAX_TILES} lattice tiles.")
        around = [
            (i, j, k)
            for j in range(int(low[1]), int(high[1]) + 1)
            for i in range(int(low[0]), int(high[0]) + 1)
            for k in range(n_shapes)
        ]
        if crs is not None and refs:
            offsets = np.array([t[:2] for t in around], dtype=float) @ basis
            polygons = [
                shapely.transform(shapes[t[2]], lambda c, d=d: c + d) for t, d in zip(around, offsets, strict=True)
            ]
            around = list(itertools.compress(around, ~_beyond_the_map(polygons, crs)))
        tiles.update(refs, around)
    keys = sorted(tiles, key=lambda t: (t[1], t[0], t[2]))
    index: dict[tuple[int, ...], int] = {key: t for t, key in enumerate(keys)}
    pairs: set[tuple[int, int]] = set()
    corners: set[tuple[int, int]] = set()
    edge = np.zeros(len(keys), dtype=bool)
    for t, (i, j, k) in enumerate(keys):
        for name, found in (("neighbors", pairs), ("corner_neighbors", corners)):
            for di, dj, other in prototiles[k].get(name, []):
                u = index.get((i + int(di), j + int(dj), int(other)))
                if u is not None:
                    found.add((t, u))
                elif name == "neighbors":
                    edge[t] = True
    return _Lattice(
        index=index,
        shapes=shapes,
        centers=np.array([p["center"] for p in prototiles], dtype=float),
        shape_of=np.array([key[2] for key in keys], dtype=np.intp),
        offsets=np.array([key[:2] for key in keys], dtype=float) @ basis,
        adjacency=_sparse(pairs, len(keys)),
        vertex_adjacency=_sparse(corners - pairs, len(keys)),
        edge=edge,
    )


def _explicit(lattice: dict[str, Any]) -> _Lattice:
    tiles = lattice["tiles"]
    shapes = [shapely.Polygon(tile["polygon"]) for tile in tiles]
    n = len(shapes)
    if n > _MAX_TILES:
        raise ValueError(f"The lattice has more than {_MAX_TILES} tiles.")

    def pairs(key: str) -> set[tuple[int, int]]:
        return {(int(a), int(b)) for a, b in lattice.get(key, [])}

    edges = pairs("edges")
    # The rim: tiles that reach the outer boundary of all tiles together.
    size = float(np.sqrt(np.mean(shapely.area(shapes))))
    union = shapely.union_all(shapely.buffer(np.asarray(shapes, dtype=object), 1e-3 * size, join_style="mitre"))
    outer = shapely.union_all([p.exterior for p in getattr(union, "geoms", [union])])
    rim = shapely.dwithin(np.asarray([s.exterior for s in shapes], dtype=object), outer, 2e-3 * size)
    return _Lattice(
        index={(t,): t for t in range(n)},
        shapes=shapes,
        centers=np.array([tile["center"] for tile in tiles], dtype=float),
        shape_of=np.arange(n, dtype=np.intp),
        offsets=np.zeros((n, 2)),
        adjacency=_sparse(edges, n),
        vertex_adjacency=_sparse(pairs("corner_edges") - edges, n),
        edge=np.asarray(rim, dtype=bool),
    )


# ---------------------------------------------------------------------------
# Data and metrics
# ---------------------------------------------------------------------------


def _outlines(document: dict[str, Any], key: str, ids: Sequence[str]) -> list[Any]:
    """Outline of each region or group from the first reference with shapes of that kind, else None."""
    for reference in document.get("references", []):
        parts: dict[str, list[shapely.Polygon]] = {}
        for shape in reference["shapes"]:
            if key in shape:
                parts.setdefault(shape[key], []).extend(
                    shapely.Polygon(rings[0], rings[1:]) for rings in shape["polygons"]
                )
        if parts:
            return [
                shapely.union_all(shapely.make_valid(np.asarray(parts[i], dtype=object))) if parts.get(i) else None
                for i in ids
            ]
    return [None] * len(ids)


def _source_table(document: dict[str, Any], crs: str | None) -> gpd.GeoDataFrame:
    """The data of the document: one row per region, indexed by region id."""
    import geopandas as gpd

    regions = document["regions"]
    labels = [r["id"] for r in regions]
    properties = [r.get("properties") or {} for r in regions]
    columns: dict[str, list[Any]] = {
        str(key): [p.get(key) for p in properties] for key in dict.fromkeys(k for p in properties for k in p)
    }
    for field in ("name", "group"):
        if any(field in r for r in regions):
            columns[field] = [r.get(field) for r in regions]
    columns.pop("geometry", None)
    return gpd.GeoDataFrame(columns, geometry=_outlines(document, "region", labels), index=labels, crs=crs)


def _split(units: list[tuple[list[int], int]], nbrs: list) -> tuple[int, int]:
    """Number of units ``(tiles, allowed pieces)`` in too many pieces, and the tiles outside the allowed pieces."""
    from carto_flow.geo_utils.contiguity import components_of

    split = 0
    stray: set[int] = set()
    for tiles, allowed in units:
        pieces = sorted(components_of(tiles, nbrs), key=len, reverse=True) if tiles else []
        if len(pieces) > allowed:
            split += 1
            stray.update(t for piece in pieces[allowed:] for t in piece)
    return split, len(stray)


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------


class _PlaneTiles:
    """The tiles of a periodic or explicit lattice, and what a layout takes from their surface, the plane."""

    projection: str | None = None

    def __init__(self, document: dict[str, Any], refs: list[tuple[int, ...]]) -> None:
        from .layouts.tiles._assignment import neighbor_lists, tile_step
        from .symbols import _CenteredTileSymbol
        from .tiling import TileTransform, TilingResult

        description = document["lattice"]
        self.crs = document.get("crs")
        canvas = _canvas_tiles(description)
        lattice = (
            _explicit(description)
            if description["type"] == "explicit"
            else _periodic(description, refs, canvas, self.crs)
        )
        self.allowed_all = description["type"] == "explicit"
        self.index = lattice.index
        self.polygons = lattice.polygons
        self.n_tiles = len(self.polygons)
        #: The tiles of the cartogram: all of an explicit lattice; of a periodic one the canvas and the assigned tiles.
        self.shown = (
            np.arange(self.n_tiles, dtype=np.intp)
            if description["type"] == "explicit"
            else np.array(sorted({lattice.index[t] for t in [*canvas, *refs]}), dtype=np.intp)
        )
        centers = lattice.centers[lattice.shape_of] + lattice.offsets
        self.step = tile_step(centers) if self.n_tiles > 1 else np.inf
        self.tile_size = float(np.sqrt(np.mean(shapely.area(np.asarray(lattice.shapes, dtype=object)))))
        self.nbrs = neighbor_lists(lattice.adjacency)
        self.edge = lattice.edge
        self.shape_of = lattice.shape_of
        # Each tile is drawn in full, around the center the document gives it.
        self.symbols = [_CenteredTileSymbol(s, c) for s, c in zip(lattice.shapes, lattice.centers, strict=True)]
        canonical = lattice.shapes[0]
        self.tiling = TilingResult(
            polygons=self.polygons,
            transforms=[TileTransform(center=(float(x), float(y))) for x, y in centers],
            adjacency=lattice.adjacency,
            vertex_adjacency=lattice.vertex_adjacency,
            tile_size=self.tile_size,
            inscribed_radius=float(canonical.exterior.distance(canonical.centroid)),
            canonical_tile=shapely.transform(canonical, lambda c: c - lattice.centers[0]),
        )

    def draw(
        self,
        assignment: NDArray[np.intp],
        output_tiles: list[int],
        counts: NDArray[np.intp],
        source: gpd.GeoDataFrame,
        group_ids_G: NDArray[np.intp] | None,
    ) -> dict[str, Any]:
        """The fields of the result that hold the used tiles."""
        from .layouts.tiles._output import _build_geodataframes, _build_transforms

        tiling = self.tiling._select(self.shown)
        position = np.full(self.n_tiles, -1, dtype=np.intp)
        position[self.shown] = np.arange(len(self.shown))
        local = assignment[self.shown]
        used = position[output_tiles].tolist()
        tiles_gdf, regions_gdf = _build_geodataframes(local, used, tiling, self.tile_size, counts, source, group_ids_G)
        if group_ids_G is not None:
            regions_gdf["target_count"] = [int(counts[group_ids_G == g].sum()) for g in np.unique(group_ids_G)]
        transforms, source_indices = _build_transforms(
            local, used, tiling, np.ones(len(counts)), spacing=0.0, reference_size=1.0
        )
        radius = np.array([symbol.radius for symbol in self.symbols])
        base_size = float(radius.max())
        shape_of = self.shape_of[output_tiles]
        return {
            "tiles_gdf": tiles_gdf,
            "regions_gdf": regions_gdf,
            "transforms": [
                dataclasses.replace(t, scale=t.scale * float(radius[k]) / base_size)
                for t, k in zip(transforms, shape_of.tolist(), strict=True)
            ],
            "source_indices": source_indices,
            "canonical_symbol": self.symbols[0],
            "tile_symbols": [self.symbols[k] for k in shape_of.tolist()],
            "base_size": base_size,
            "sizes": radius[shape_of],
            "tiling_result": tiling,
            "assignments": np.asarray(used, dtype=np.intp),
        }

    def n_pieces(self, outlines: list[Any], caps: list[int]) -> list[int]:
        """Pieces each unit may occupy: the parts of its outline large enough for a tile; 1 without an outline."""
        located = [u for u, g in enumerate(outlines) if g is not None]
        pieces = [1] * len(outlines)
        if located:
            shapes = [shapely.make_valid(outlines[u]) for u in located]
            found = _land_pieces(shapes, np.array([caps[u] for u in located]), self.step)
            for u, n in zip(located, found, strict=True):
                pieces[u] = max(1, int(n))
        return pieces

    def land(self, geometries: list[Any], used: NDArray[np.bool_]) -> tuple[int, tuple[int, int, int], Any]:
        """Parts of the land, the occupancy metrics of the used tiles, and the bounds of the map."""
        from .layouts.tiles._metrics import occupancy_metrics

        located = [g for g in geometries if g is not None]
        land = shapely.union_all(located)
        occupancy = occupancy_metrics(used, self.nbrs, self.polygons, land, self.edge)
        bounds = land.bounds if located else None
        n_parts = len([p for p in getattr(land, "geoms", [land]) if not p.is_empty])
        return n_parts, occupancy, bounds

    def positions(self, geometries: list[Any]) -> NDArray[np.float64]:
        points = [[np.nan, np.nan] if g is None else g.centroid.coords[0] for g in geometries]
        return np.array(points, dtype=float).reshape(-1, 2)


class _SphereTiles:
    """The tiles of a sphere lattice, and what a layout takes from their surface, as on a computed layout."""

    projection = "sphere"
    crs = "EPSG:4326"
    allowed_all = True

    def __init__(self, document: dict[str, Any]) -> None:
        from .layouts.tiles._assignment import neighbor_lists
        from .layouts.tiles._sphere_grid import SphereGrid

        lattice = document["lattice"]
        self.crs = document.get("crs", _SphereTiles.crs)
        centers, corners = sphere_tile_vectors(lattice)
        n = len(centers)
        if n > _MAX_TILES:
            raise ValueError(f"The lattice has more than {_MAX_TILES} tiles.")
        edges = {(int(a), int(b)) for a, b in lattice.get("edges", [])}
        adjacency = _sparse(edges, n)
        self.index = {(t,): t for t in range(n)}
        self.n_tiles = n
        self.shown = np.arange(n, dtype=np.intp)
        self.nbrs = neighbor_lists(adjacency)
        self.grid = SphereGrid(0, 0, centers, corners, self.nbrs)
        # the angle between neighbors, as in a grid; without neighbors, the width of a tile of the mean area
        self.step = self.grid.step if edges else float(np.sqrt(np.mean(self.grid.areas)))
        self.tile_size = self.step * RADIUS
        self._shapes: list[Any] | None = None

    def draw(
        self,
        assignment: NDArray[np.intp],
        output_tiles: list[int],
        counts: NDArray[np.intp],
        source: gpd.GeoDataFrame,
        group_ids_G: NDArray[np.intp] | None,
    ) -> dict[str, Any]:
        """The fields of the result that hold the used tiles."""
        from .layouts._sphere import plane_positions
        from .layouts.layout_result import Transform
        from .layouts.tiles._on_sphere import draw_tiles, tile_tables
        from .tiling import resolve_tiling

        centers = self.grid.centers[output_tiles]
        shapes, outlines = draw_tiles(centers, [self.grid.corners[t] for t in output_tiles])
        region_of = assignment[output_tiles].astype(np.intp)
        tiles_gdf, regions_gdf = tile_tables(outlines, region_of, counts, group_ids_G, source.index)
        radius = np.array([symbol.radius for symbol in shapes])
        base_size = float(radius.mean()) if len(radius) else 1.0
        positions = plane_positions(centers) if output_tiles else np.zeros((0, 2))
        return {
            "tiles_gdf": tiles_gdf,
            "regions_gdf": regions_gdf,
            "transforms": [
                Transform(position=(float(x), float(y)), scale=float(r) / base_size)
                for (x, y), r in zip(positions, radius, strict=True)
            ],
            "source_indices": region_of,
            "canonical_symbol": resolve_tiling(
                "square" if all(len(c) == 4 for c in self.grid.corners) else "hexagon"
            ).canonical_symbol(),
            "tile_symbols": list(shapes),
            "base_size": base_size,
            "sizes": radius,
            "tiling_result": None,
            "assignments": np.asarray(output_tiles, dtype=np.intp),
        }

    def _regions(self, geometries: list[Any]) -> list[Any]:
        """The regions as shapes of the sphere, read once."""
        if self._shapes is None:
            self._shapes = _sphere_source(geometries, self.crs)[0]
        return self._shapes

    def n_pieces(self, outlines: list[Any], caps: list[int]) -> list[int]:
        """Pieces each unit may occupy: the parts of its outline large enough for a tile; 1 without an outline."""
        shapes = _sphere_source(outlines, self.crs)[0]
        located = [u for u, g in enumerate(shapes) if g is not None]
        pieces = [1] * len(outlines)
        if located:
            found = _land_pieces(
                [shapes[u] for u in located], np.array([caps[u] for u in located]), self.step, sphere=True
            )
            for u, n in zip(located, found, strict=True):
                pieces[u] = max(1, int(n))
        return pieces

    def land(self, geometries: list[Any], used: NDArray[np.bool_]) -> tuple[int, tuple[int, int, int], Any]:
        """Parts of the land, the occupancy metrics of the used tiles, and the bounds of the map."""
        from .layouts.tiles._on_sphere import _occupancy, land_cover, land_masses

        located = [g for g in self._regions(geometries) if g is not None]
        n_parts, land_share = 0, np.zeros(self.n_tiles)
        if located:
            n_parts = int(land_masses(located).max()) + 1
            land_share = land_cover(self.grid, located, np.zeros(len(located), dtype=np.intp))[0]
        return n_parts, _occupancy(used, self.nbrs, land_share), (-180.0, -90.0, 180.0, 90.0)

    def positions(self, geometries: list[Any]) -> NDArray[np.float64]:
        from .layouts.tiles._on_sphere import _lonlat

        shapes = self._regions(geometries)
        out = np.full((len(shapes), 2), np.nan)
        located = [i for i, g in enumerate(shapes) if g is not None]
        if located:
            out[located] = _lonlat(np.array([shapes[i].center for i in located]))
        return out


def _layout_from_document(document: dict[str, Any]) -> tuple[TileLayoutResult, gpd.GeoDataFrame]:
    """The tile layout result of a valid *document*, and its data."""
    from .layouts.layout_result import AlgorithmMetrics, TileLayoutResult
    from .layouts.tiles import TileMetrics

    document = _used_part(document)
    description = document["lattice"]
    entries = [(_reference(description, value), label) for value, label in document["assignment"]]
    surface: _PlaneTiles | _SphereTiles = (
        _SphereTiles(document)
        if description["type"] == "sphere"
        else _PlaneTiles(document, [ref for ref, _ in entries])  # type: ignore[misc]
    )

    regions = document["regions"]
    labels = [r["id"] for r in regions]
    region_of = {label: g for g, label in enumerate(labels)}
    source = _source_table(document, surface.crs)
    n_regions = len(regions)
    if "canvas" in description:
        # A tile assigned outside the canvas joins it.
        document["lattice"]["canvas"] = _canvas_runs([*_canvas_tiles(description), *(ref for ref, _ in entries if ref)])
    if isinstance(surface, _PlaneTiles):
        used = [surface.polygons[surface.index[ref]] for ref, _ in entries]  # type: ignore[index]
        _reject_off_map(document["assignment"], used, surface.crs)

    assignment = np.full(surface.n_tiles, -1, dtype=np.intp)
    for ref, label in entries:
        assignment[surface.index[ref]] = region_of[label]  # type: ignore[index]
    taken = np.flatnonzero(assignment >= 0)
    output_tiles = taken[np.argsort(assignment[taken], kind="stable")].tolist()
    held = np.bincount(assignment[taken], minlength=n_regions).astype(np.intp)
    counts = np.array([r.get("tiles", held[g]) for g, r in enumerate(regions)], dtype=np.intp)

    # Groups: a region without a group is a group of its own.
    groups = document.get("groups", [])
    ids = [g["id"] for g in groups]
    group_ids_G = None
    if any("group" in r for r in regions):
        own = iter(range(len(ids), len(ids) + n_regions))
        group_ids_G = np.array([ids.index(r["group"]) if "group" in r else next(own) for r in regions], dtype=np.intp)

    drawn = surface.draw(assignment, output_tiles, counts, source, group_ids_G)

    # Every region, and every group that has to be contiguous, may be in as many pieces as its land receives tiles.
    geometries = list(source.geometry)
    members_of = [[g] for g in range(n_regions)]
    outlines = list(geometries)
    for group, outline in zip(groups, _outlines(document, "group", ids), strict=True):
        members = [g for g, r in enumerate(regions) if r.get("group") == group["id"]]
        if not group.get("contiguous", True) or len(members) < 2:
            continue
        if outline is None:
            shapes = [geometries[g] for g in members if geometries[g] is not None]
            outline = shapely.union_all(shapes) if shapes else None
        members_of.append(members)
        outlines.append(outline)
    allowed = surface.n_pieces(outlines, [int(counts[m].sum()) for m in members_of])
    tiles_of = [np.flatnonzero(assignment == g).tolist() for g in range(n_regions)]
    units = [([t for g in m for t in tiles_of[g]], n) for m, n in zip(members_of, allowed, strict=True)]

    n_split, n_stray = _split(units, surface.nbrs)
    n_parts, (n_pockets, n_holes, n_land_holes), bounds = surface.land(geometries, assignment >= 0)
    n_correct = int(np.sum(held == counts))
    metrics = AlgorithmMetrics(
        converged=n_correct == n_regions and n_split == 0,
        algorithm=TileMetrics(
            tiling="tilegram",
            tile_size=surface.tile_size,
            n_tiles=len(surface.shown),
            n_allowed=len(surface.shown),
            n_parts=n_parts,
            regions_correct=n_correct,
            regions_total=n_regions,
            n_split_groups=n_split,
            n_stray_tiles=n_stray,
            n_pockets=n_pockets,
            n_holes=n_holes,
            n_land_holes=n_land_holes if any(g is not None for g in geometries) else None,
        ),
    )

    # Adjacency of the symbols' regions, from the relations of the document.
    between = np.zeros((n_regions, n_regions))
    for relation in document.get("relations", []):
        a, b = region_of[relation["a"]], region_of[relation["b"]]
        between[a, b] = between[b, a] = float(relation.get("weight", 1.0))

    source_indices = drawn["source_indices"]
    if bounds is None:
        shown = [surface.polygons[t] for t in output_tiles] or surface.polygons  # type: ignore[union-attr]
        bounds = tuple(shapely.total_bounds(np.asarray(shown, dtype=object)))
    group_ids = None
    if group_ids_G is not None:
        group_ids = group_ids_G[source_indices]
    elif np.any(counts != 1):
        group_ids = source_indices.copy()
    x0, y0, x1, y1 = (float(v) for v in bounds)
    result = TileLayoutResult(
        positions=surface.positions(geometries),
        adjacency=between[np.ix_(source_indices, source_indices)],
        bounds=(x0, y0, x1, y1),
        crs=surface.crs,
        layout_type="tilegram",
        metrics=metrics,
        group_ids=group_ids,
        counts=counts,
        allowed_tile_indices=np.arange(len(surface.shown), dtype=np.intp) if surface.allowed_all else None,
        document=document,
        projection=surface.projection,
        **drawn,
    )
    return result, source


def _from_tilegram(
    source: dict[str, Any] | str | Path,
    *,
    size: str | None = None,
    size_scale: Literal["sqrt", "linear", "log"] = "sqrt",
    size_reference: Literal["max", "mean"] | float | None = None,
    size_clip: bool = True,
    spacing: float | None = None,
    styling: Styling | None = None,
) -> SymbolCartogram:
    """The cartogram of a document; see :meth:`SymbolCartogram.from_tilegram`."""
    from .layouts.tiles import TileLayoutOptions
    from .styling import Styling

    if spacing is None:
        spacing = TileLayoutOptions().spacing
    document = _load(source)
    _validate(document)
    result, data = _layout_from_document(document)
    if size is not None or size_reference is not None or size_scale != "sqrt" or not size_clip or spacing != 0:
        result = _resize(
            result,
            data,
            None,
            size=size,
            size_scale=size_scale,
            size_reference=size_reference,
            size_clip=size_clip,
            spacing=spacing,
        )
    if isinstance(styling, dict):
        styling = Styling(**styling)
    cartogram = (styling or Styling()).apply(result)
    cartogram._source_gdf = data
    return cartogram


def _apply_to_document_cartogram(cartogram: SymbolCartogram, document: dict[str, Any]) -> SymbolCartogram:
    """:meth:`SymbolCartogram.apply_tilegram` of a valid document for a cartogram built from a document."""
    from .styling import Styling

    result = cartogram.layout_result
    old = result.document  # type: ignore[union-attr]
    tile_size = float(result.metrics.algorithm.tile_size)  # type: ignore[union-attr]
    lattice = document["lattice"]
    if old["lattice"]["type"] != "periodic":
        references: list[tuple[int, ...]] = [(t,) for t in range(len(old["lattice"]["tiles"]))]
    else:
        references = [_reference(old["lattice"], v) for v, _ in old["assignment"]] or [(0, 0, 0)]  # type: ignore[misc]
        references = list(_periodic(old["lattice"], references).index)
    problems = []
    if not _same_tiles(lattice, old["lattice"], references, tile_size):
        problems.append("the lattice differs from the lattice of the cartogram")
    labels = [r["id"] for r in old["regions"]]
    group_of = [r.get("group") for r in old["regions"]]
    problems += _region_problems(document, labels, group_of, result.counts)  # type: ignore[union-attr]
    if problems:
        raise _cannot_apply(problems)

    # Only the assignment is taken over.
    new_result, _ = _layout_from_document({**old, "assignment": document["assignment"]})
    if result._sizing is not None:  # type: ignore[union-attr]
        new_result = _resized(new_result, result.sizes, result._sizing, result.counts)  # type: ignore[union-attr]
    edited = (cartogram.styling or Styling()).apply(new_result)
    edited._source_gdf = cartogram._source_gdf
    edited._valid_mask = cartogram._valid_mask
    return edited


def _export_document(
    cartogram: SymbolCartogram,
    *,
    properties: Sequence[str] | str | None,
    name: str | None,
    title: str | None,
) -> dict[str, Any]:
    """:meth:`SymbolCartogram.to_tilegram` for a cartogram that was built from a document."""
    from carto_flow import __version__

    kept = copy.deepcopy(cartogram.layout_result.document)  # type: ignore[union-attr]
    head: dict[str, Any] = {
        "format": kept.pop("format"),
        "version": kept.pop("version"),
        "producer": {"name": "carto-flow", "version": __version__},
    }
    if title:
        head["title"] = title
    document = {**head, **kept}
    source = cartogram._source_gdf
    if not properties and not name:
        return document
    if source is None:
        raise ValueError("The cartogram has no data to take the columns from.")
    columns = _columns(properties, name, source)
    for region in document["regions"]:
        row = source.loc[region["id"]]
        if name and _json_value(row[name]) is not None:
            region["name"] = str(_json_value(row[name]))
        if columns:
            values = {column: _json_value(row[column]) for column in columns}
            region["properties"] = {**(region.get("properties") or {}), **values}
    return document

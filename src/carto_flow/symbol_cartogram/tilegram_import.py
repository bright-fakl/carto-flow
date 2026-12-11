"""A cartogram built from a tilegram document alone; see :meth:`SymbolCartogram.from_tilegram`."""

from __future__ import annotations

import copy
import dataclasses
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import shapely
from scipy.sparse import csr_array

from ._tilegram_read import _TILEGRAM_VERSION, _load, _reference, _validate
from .tilegram import (
    _MAX_TILES,
    _cannot_apply,
    _columns,
    _json_value,
    _land_pieces,
    _region_problems,
    _rings,
    _same_tiles,
)

if TYPE_CHECKING:
    import geopandas as gpd
    from numpy.typing import NDArray

    from .layouts.layout_result import TileLayoutResult
    from .result import SymbolCartogram


# ---------------------------------------------------------------------------
# The part of a document that carto-flow uses
# ---------------------------------------------------------------------------


def _keep(item: dict[str, Any], *keys: str) -> dict[str, Any]:
    return {key: copy.deepcopy(item[key]) for key in keys if key in item}


def _ring_of(ring: Any) -> list[list[float]]:
    return _rings(shapely.Polygon(ring))[0]


def _used_part(document: dict[str, Any]) -> dict[str, Any]:
    """The fields of a valid document that carto-flow uses, with the rings as in GeoJSON.

    A ``crs`` that cannot be parsed is dropped with a warning.
    """
    out: dict[str, Any] = {"format": "tilegram", "version": _TILEGRAM_VERSION}
    crs = document.get("crs")
    if crs is not None:
        import geopandas as gpd

        try:
            gpd.GeoSeries([], crs=crs)
            out["crs"] = crs
        except Exception:  # the CRSError of pyproj, which geopandas passes on
            warnings.warn(f"The crs of the tilegram document cannot be read and is ignored: {crs[:80]!r}", stacklevel=4)

    source = document["lattice"]
    key = "tiles" if source["type"] == "explicit" else "prototiles"
    lattice = _keep(source, "type", "basis", "edges", "corner_edges")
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


def _periodic(lattice: dict[str, Any], refs: list[tuple[int, ...]]) -> _Lattice:
    """The cells of a periodic lattice around the assigned tiles *refs*, or around cell (0, 0) without any."""
    basis = np.asarray(lattice["basis"], dtype=float)
    prototiles = lattice["prototiles"]
    n_shapes = len(prototiles)
    cells = np.array([r[:2] for r in refs] or [(0, 0)])
    # Two cells beyond the assigned tiles, so that every enclosed tile is part of the lattice.
    low, high = cells.min(axis=0) - 2, cells.max(axis=0) + 2
    if np.prod(high - low + 1) * n_shapes > _MAX_TILES:
        raise ValueError(f"The assigned tiles span more than {_MAX_TILES} lattice tiles.")
    keys = [
        (i, j, k)
        for j in range(int(low[1]), int(high[1]) + 1)
        for i in range(int(low[0]), int(high[0]) + 1)
        for k in range(n_shapes)
    ]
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
        shapes=[shapely.Polygon(p["polygon"]) for p in prototiles],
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


def _source_table(document: dict[str, Any]) -> gpd.GeoDataFrame:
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
    return gpd.GeoDataFrame(
        columns, geometry=_outlines(document, "region", labels), index=labels, crs=document.get("crs")
    )


def _n_pieces(outlines: list[Any], caps: list[int], step: float) -> list[int]:
    """Pieces each unit may occupy: the parts of its outline large enough for a tile; 1 without an outline."""
    located = [u for u, g in enumerate(outlines) if g is not None]
    pieces = [1] * len(outlines)
    if located:
        shapes = [shapely.make_valid(outlines[u]) for u in located]
        for u, n in zip(located, _land_pieces(shapes, np.array([caps[u] for u in located]), step), strict=True):
            pieces[u] = max(1, int(n))
    return pieces


def _split(units: list[tuple[list[int], int]], nbrs: list) -> tuple[int, int]:
    """Number of units ``(tiles, allowed pieces)`` in too many pieces, and the tiles outside the allowed pieces."""
    from .layouts.tiles._assignment import components_of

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


def _layout_from_document(document: dict[str, Any]) -> tuple[TileLayoutResult, gpd.GeoDataFrame]:
    """The tile layout result of a valid *document*, and its data."""
    from .layouts.layout_result import AlgorithmMetrics, TileLayoutResult
    from .layouts.tiles import TileMetrics
    from .layouts.tiles._assignment import neighbor_lists, tile_step
    from .layouts.tiles._metrics import occupancy_metrics
    from .layouts.tiles._output import _build_geodataframes, _build_transforms
    from .symbols import _CenteredTileSymbol
    from .tiling import TileTransform, TilingResult

    document = _used_part(document)
    description = document["lattice"]
    entries = [(_reference(description, value), label) for value, label in document["assignment"]]
    if description["type"] == "explicit":
        lattice = _explicit(description)
    else:
        lattice = _periodic(description, [ref for ref, _ in entries])  # type: ignore[misc]

    regions = document["regions"]
    labels = [r["id"] for r in regions]
    region_of = {label: g for g, label in enumerate(labels)}
    source = _source_table(document)
    n_regions = len(regions)
    polygons = lattice.polygons
    n_lattice = len(polygons)
    centers = lattice.centers[lattice.shape_of] + lattice.offsets
    transforms = [TileTransform(center=(float(x), float(y))) for x, y in centers]
    tile_size = float(np.sqrt(np.mean(shapely.area(np.asarray(lattice.shapes, dtype=object)))))

    # Each tile is drawn in full, around the center the document gives it.
    symbols = [_CenteredTileSymbol(s, c) for s, c in zip(lattice.shapes, lattice.centers, strict=True)]
    radius = np.array([symbol.radius for symbol in symbols])
    base_size = float(radius.max())
    canonical = lattice.shapes[0]
    tiling = TilingResult(
        polygons=polygons,
        transforms=transforms,
        adjacency=lattice.adjacency,
        vertex_adjacency=lattice.vertex_adjacency,
        tile_size=tile_size,
        inscribed_radius=float(canonical.exterior.distance(canonical.centroid)),
        canonical_tile=shapely.transform(canonical, lambda c: c - lattice.centers[0]),
    )

    assignment = np.full(n_lattice, -1, dtype=np.intp)
    for ref, label in entries:
        assignment[lattice.index[ref]] = region_of[label]  # type: ignore[index]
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

    tiles_gdf, regions_gdf = _build_geodataframes(
        assignment, output_tiles, tiling, tile_size, counts, source, group_ids_G
    )
    if group_ids_G is not None:
        regions_gdf["target_count"] = [int(counts[group_ids_G == g].sum()) for g in np.unique(group_ids_G)]
    symbol_transforms, source_indices = _build_transforms(
        assignment, output_tiles, tiling, np.ones(n_regions), spacing=0.0, reference_size=1.0
    )
    shape_of = lattice.shape_of[output_tiles]
    symbol_transforms = [
        dataclasses.replace(t, scale=t.scale * float(radius[k]) / base_size)
        for t, k in zip(symbol_transforms, shape_of.tolist(), strict=True)
    ]

    # Every region, and every group that has to be contiguous, may be in as many pieces as its land receives tiles.
    geometries = list(source.geometry)
    located = [g for g in geometries if g is not None]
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
    step = tile_step(centers) if n_lattice > 1 else np.inf
    allowed = _n_pieces(outlines, [int(counts[m].sum()) for m in members_of], step)
    tiles_of = [np.flatnonzero(assignment == g).tolist() for g in range(n_regions)]
    units = [([t for g in m for t in tiles_of[g]], n) for m, n in zip(members_of, allowed, strict=True)]

    nbrs = neighbor_lists(lattice.adjacency)
    n_split, n_stray = _split(units, nbrs)
    land = shapely.union_all(located)
    n_pockets, n_holes, n_land_holes = occupancy_metrics(assignment >= 0, nbrs, polygons, land, lattice.edge)
    n_correct = int(np.sum(held == counts))
    metrics = AlgorithmMetrics(
        converged=n_correct == n_regions and n_split == 0,
        algorithm=TileMetrics(
            tiling="tilegram",
            tile_size=tile_size,
            n_tiles=n_lattice,
            n_allowed=n_lattice,
            n_parts=len([p for p in getattr(land, "geoms", [land]) if not p.is_empty]),
            regions_correct=n_correct,
            regions_total=n_regions,
            n_split_groups=n_split,
            n_stray_tiles=n_stray,
            n_pockets=n_pockets,
            n_holes=n_holes,
            n_land_holes=n_land_holes if located else None,
        ),
    )

    # Adjacency of the symbols' regions, from the relations of the document.
    between = np.zeros((n_regions, n_regions))
    for relation in document.get("relations", []):
        a, b = region_of[relation["a"]], region_of[relation["b"]]
        between[a, b] = between[b, a] = float(relation.get("weight", 1.0))

    positions = np.array([[np.nan, np.nan] if g is None else g.centroid.coords[0] for g in geometries], dtype=float)
    if located:
        x0, y0, x1, y1 = land.bounds
    else:
        shown = [polygons[t] for t in output_tiles] or polygons
        x0, y0, x1, y1 = shapely.total_bounds(np.asarray(shown, dtype=object))
    group_ids = None
    if group_ids_G is not None:
        group_ids = group_ids_G[source_indices]
    elif np.any(counts != 1):
        group_ids = source_indices.copy()
    result = TileLayoutResult(
        canonical_symbol=symbols[0],
        transforms=symbol_transforms,
        base_size=base_size,
        positions=positions.reshape(-1, 2),
        sizes=radius[shape_of],
        adjacency=between[np.ix_(source_indices, source_indices)],
        bounds=(float(x0), float(y0), float(x1), float(y1)),
        crs=document.get("crs"),
        layout_type="tilegram",
        metrics=metrics,
        source_indices=source_indices,
        group_ids=group_ids,
        tiling_result=tiling,
        assignments=np.asarray(output_tiles, dtype=np.intp),
        tiles_gdf=tiles_gdf,
        regions_gdf=regions_gdf,
        counts=counts,
        allowed_tile_indices=np.arange(n_lattice, dtype=np.intp) if description["type"] == "explicit" else None,
        tile_symbols=[symbols[k] for k in shape_of.tolist()],
        document=document,
    )
    return result, source


def _from_tilegram(source: dict[str, Any] | str | Path) -> SymbolCartogram:
    """The cartogram of a document; see :meth:`SymbolCartogram.from_tilegram`."""
    from .styling import Styling

    document = _load(source)
    _validate(document)
    result, data = _layout_from_document(document)
    cartogram = Styling().apply(result)
    cartogram._source_gdf = data
    return cartogram


def _apply_to_document_cartogram(cartogram: SymbolCartogram, document: dict[str, Any]) -> SymbolCartogram:
    """:meth:`SymbolCartogram.apply_tilegram` of a valid document for a cartogram built from a document."""
    from .styling import Styling

    result = cartogram.layout_result
    old = result.document  # type: ignore[union-attr]
    tiling = result.tiling_result  # type: ignore[union-attr]
    lattice = document["lattice"]
    if old["lattice"]["type"] == "explicit":
        references: list[tuple[int, ...]] = [(t,) for t in range(len(old["lattice"]["tiles"]))]
    else:
        references = [_reference(old["lattice"], v) for v, _ in old["assignment"]] or [(0, 0, 0)]  # type: ignore[misc]
        references = list(_periodic(old["lattice"], references).index)
    problems = []
    if not _same_tiles(lattice, old["lattice"], references, float(tiling.tile_size)):
        problems.append("the lattice differs from the lattice of the cartogram")
    labels = [r["id"] for r in old["regions"]]
    group_of = [r.get("group") for r in old["regions"]]
    problems += _region_problems(document, labels, group_of, result.counts)  # type: ignore[union-attr]
    if problems:
        raise _cannot_apply(problems)

    # Only the assignment is taken over.
    new_result, _ = _layout_from_document({**old, "assignment": document["assignment"]})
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

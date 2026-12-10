"""A cartogram built from a tilegram document alone; see :meth:`SymbolCartogram.from_tilegram`."""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import shapely
from scipy.sparse import csr_array

from .tilegram import (
    _LATTICE_TOLERANCE,
    _check_header,
    _invalid,
    _json_value,
    _listed,
    _measure,
    _read_assignment,
)

if TYPE_CHECKING:
    import geopandas as gpd
    from numpy.typing import NDArray

    from .layouts.layout_result import TileLayoutResult
    from .result import SymbolCartogram

_MAX_TILES = 200_000  # lattice tiles, the limit of the tile layout


@dataclasses.dataclass
class _Lattice:
    """The tiles of the lattice of a document."""

    explicit: bool
    index: dict[tuple[int, ...], int]  # tile reference to lattice tile
    shapes: list[shapely.Polygon]
    shape_of: NDArray[np.intp]  # shape of each tile: its prototile, or the tile itself
    offsets: NDArray[np.floating]  # translation of the shape of each tile
    adjacency: csr_array  # shared edges
    vertex_adjacency: csr_array  # shared corners only
    edge: NDArray[np.bool_]  # tiles on the rim of the lattice
    has_window: bool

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


def _polygon(ring: Any) -> shapely.Polygon:
    polygon = shapely.Polygon(np.asarray(ring, dtype=float))
    if not polygon.is_valid or polygon.area <= 0:
        raise ValueError("a tile polygon must be a simple ring with an area")
    return polygon


def _periodic(lattice: dict[str, Any], refs: list[tuple[int, ...]]) -> _Lattice:
    """The window of a periodic lattice; without a window, the cells around the assigned tiles *refs*."""
    basis = np.asarray(lattice["basis"], dtype=float)
    if basis.shape != (2, 2) or not np.isfinite(basis).all() or abs(np.linalg.det(basis)) == 0:
        raise ValueError("'basis' must be two independent vectors")
    prototiles = lattice["prototiles"]
    n_shapes = len(prototiles)
    shapes = [_polygon(p["polygon"]) for p in prototiles]

    def offsets(proto: dict[str, Any], key: str) -> list[tuple[int, int, int]]:
        out = [(int(di), int(dj), int(k)) for di, dj, k in proto.get(key, [])]
        if any(not 0 <= k < n_shapes for _, _, k in out):
            raise ValueError(f"'{key}' names a prototile that does not exist")
        return out

    near = [offsets(p, "neighbors") for p in prototiles]
    corner = [offsets(p, "corner_neighbors") for p in prototiles]

    window = lattice.get("window")
    if window is not None:
        keys = list(dict.fromkeys((int(i), int(j), int(k)) for i, j, k in window))
    else:
        if not refs:
            keys = []
        else:
            cells = np.array([r[:2] for r in refs])
            # Two cells beyond the assigned tiles, so that every enclosed tile is part of the lattice.
            low, high = cells.min(axis=0) - 2, cells.max(axis=0) + 2
            if np.prod(high - low + 1) * n_shapes > _MAX_TILES:
                raise ValueError(f"the assigned tiles span more than {_MAX_TILES} lattice tiles")
            keys = [
                (i, j, k)
                for j in range(int(low[1]), int(high[1]) + 1)
                for i in range(int(low[0]), int(high[0]) + 1)
                for k in range(n_shapes)
            ]
    if len(keys) > _MAX_TILES:
        raise ValueError(f"the window has more than {_MAX_TILES} tiles")
    if any(not 0 <= key[2] < n_shapes for key in keys):
        raise ValueError("'window' names a prototile that does not exist")
    index: dict[tuple[int, ...], int] = {key: t for t, key in enumerate(keys)}

    pairs: set[tuple[int, int]] = set()
    corners: set[tuple[int, int]] = set()
    edge = np.zeros(len(keys), dtype=bool)
    for t, (i, j, k) in enumerate(keys):
        for table, found in ((near, pairs), (corner, corners)):
            for di, dj, other in table[k]:
                u = index.get((i + di, j + dj, other))
                if u is not None:
                    found.add((t, u))
                elif table is near:
                    edge[t] = True
    cell = np.array([key[:2] for key in keys], dtype=float).reshape(-1, 2)
    return _Lattice(
        explicit=False,
        index=index,
        shapes=shapes,
        shape_of=np.array([key[2] for key in keys], dtype=np.intp),
        offsets=cell @ basis,
        adjacency=_sparse(pairs, len(keys)),
        vertex_adjacency=_sparse(corners - pairs, len(keys)),
        edge=edge,
        has_window=window is not None,
    )


def _explicit(lattice: dict[str, Any]) -> _Lattice:
    shapes = [_polygon(tile["polygon"]) for tile in lattice["tiles"]]
    n = len(shapes)
    if not 0 < n <= _MAX_TILES:
        raise ValueError(f"'tiles' must hold 1 to {_MAX_TILES} tiles")

    def pairs(key: str) -> set[tuple[int, int]]:
        out = {(int(a), int(b)) for a, b in lattice.get(key, [])}
        if any(not (0 <= a < n and 0 <= b < n) or a == b for a, b in out):
            raise ValueError(f"'{key}' must hold pairs of two different tile indexes")
        return out

    edges = pairs("edges")
    # The rim: tiles that reach the outer boundary of all tiles together.
    size = float(np.sqrt(np.mean(shapely.area(shapes))))
    union = shapely.union_all(shapely.buffer(np.asarray(shapes, dtype=object), 1e-3 * size, join_style="mitre"))
    outer = shapely.union_all([p.exterior for p in getattr(union, "geoms", [union])])
    rim = shapely.dwithin(np.asarray([s.exterior for s in shapes], dtype=object), outer, 2e-3 * size)
    return _Lattice(
        explicit=True,
        index={(t,): t for t in range(n)},
        shapes=shapes,
        shape_of=np.arange(n, dtype=np.intp),
        offsets=np.zeros((n, 2)),
        adjacency=_sparse(edges, n),
        vertex_adjacency=_sparse(pairs("corner_edges") - edges, n),
        edge=np.asarray(rim, dtype=bool),
        has_window=True,
    )


def _read_lattice(document: dict[str, Any]) -> _Lattice:
    lattice = document.get("lattice")
    kind = lattice.get("type") if isinstance(lattice, dict) else None
    if not isinstance(lattice, dict) or kind not in ("periodic", "explicit"):
        raise _invalid(["'lattice' must be an object of type 'periodic' or 'explicit'"])
    try:
        if kind == "explicit":
            return _explicit(lattice)
        refs = []
        if lattice.get("window") is None:
            for entry in document.get("assignment") or []:
                ref = entry[0] if isinstance(entry, list | tuple) and entry else None
                if isinstance(ref, list | tuple) and len(ref) == 3 and all(isinstance(x, int) for x in ref):
                    refs.append(tuple(ref))
        return _periodic(lattice, refs)
    except KeyError as error:
        raise _invalid([f"the lattice has no field {error}"]) from None
    except (TypeError, ValueError) as error:
        raise _invalid([f"the lattice cannot be read: {error}"]) from None


def _read_regions(document: dict[str, Any]) -> list[dict[str, Any]]:
    regions = document.get("regions")
    if not isinstance(regions, list) or not all(isinstance(r, dict) and isinstance(r.get("id"), str) for r in regions):
        raise _invalid(["'regions' must be a list of regions with a text 'id'"])
    ids = [r["id"] for r in regions]
    duplicated = sorted({i for i in ids if ids.count(i) > 1})
    if duplicated:
        raise _invalid([f"duplicate region ids: {_listed(duplicated)}"])
    wrong = [
        r["id"]
        for r in regions
        if "tiles" in r and (not isinstance(r["tiles"], int) or isinstance(r["tiles"], bool) or r["tiles"] < 0)
    ]
    if wrong:
        raise _invalid([f"'tiles' must be a whole number of 0 or more: {_listed(wrong)}"])
    return regions


def _read(document: Any) -> tuple[_Lattice, list[dict[str, Any]], np.ndarray, np.ndarray]:
    """Validate *document*; return its lattice, regions, and the lattice tile and region of every assignment."""
    _check_header(document)
    lattice = _read_lattice(document)
    regions = _read_regions(document)
    labels = [r["id"] for r in regions]
    problems: list[str] = []
    tiles, region = _read_assignment(
        document,
        labels,
        lattice.index,
        problems,
        explicit=lattice.explicit,
        outside_message="tiles that are not in the lattice or its window",
    )
    constraints = document.get("constraints") or {}
    if constraints.get("tile_counts", "fixed") == "fixed" and not any("malformed" in p for p in problems):
        held = np.bincount(region, minlength=len(regions))
        wrong = [
            f"{r['id']!r} has {held[g]} of {r['tiles']}"
            for g, r in enumerate(regions)
            if "tiles" in r and held[g] != r["tiles"]
        ]
        if wrong:
            problems.append(f"regions without their number of tiles: {_listed(wrong)}")
    if not problems and not len(tiles):
        problems.append("no tile is assigned")
    if problems:
        raise _invalid(problems)
    return lattice, regions, tiles, region


def _reference_geometries(document: dict[str, Any], labels: Sequence[str]) -> list[Any]:
    """Input geometry of each region from the first reference with shapes for regions, else None."""
    for reference in document.get("references") or []:
        parts: dict[str, list[shapely.Polygon]] = {}
        try:
            for item in reference.get("shapes") or []:
                if "region" in item:
                    parts.setdefault(item["region"], []).extend(
                        shapely.Polygon(rings[0], rings[1:]) for rings in item["polygons"]
                    )
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            raise _invalid(["'references' holds shapes that cannot be read"]) from None
        if parts:
            return [shapely.make_valid(shapely.union_all(parts[x])) if x in parts else None for x in labels]
    return [None] * len(labels)


def _source_table(document: dict[str, Any], regions: list[dict[str, Any]]) -> gpd.GeoDataFrame:
    """The data of the document: one row per region, indexed by region id."""
    import geopandas as gpd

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
        columns, geometry=_reference_geometries(document, labels), index=labels, crs=document.get("crs")
    )


def layout_from_document(document: dict[str, Any]) -> tuple[TileLayoutResult, gpd.GeoDataFrame]:
    """The tile layout result of *document*, and its data."""
    from .layouts.layout_result import AlgorithmMetrics, TileLayoutResult
    from .layouts.tiles import TileMetrics
    from .layouts.tiles._assignment import neighbor_lists, tile_step
    from .layouts.tiles._output import _build_geodataframes, _build_transforms
    from .symbols import TileSymbol
    from .tiling import TileTransform, TilingResult

    document = copy.deepcopy(document)
    lattice, regions, tiles, region = _read(document)
    source = _source_table(document, regions)
    n_regions = len(regions)
    polygons = lattice.polygons
    n_lattice = len(polygons)
    centers = shapely.get_coordinates(shapely.centroid(np.asarray(polygons, dtype=object)))
    transforms = [TileTransform(center=(float(x), float(y))) for x, y in centers]
    tile_size = float(np.sqrt(np.mean(shapely.area(np.asarray(lattice.shapes, dtype=object)))))

    # Radius of each shape around its centroid: the size at which a TileSymbol fills the tile.
    symbols = [TileSymbol(shape) for shape in lattice.shapes]
    radius = np.array([
        np.max(np.linalg.norm(np.asarray(s.exterior.coords) - s.centroid.coords[0], axis=1)) for s in lattice.shapes
    ])
    base_size = float(radius.max())
    canonical = lattice.shapes[0]
    tiling = TilingResult(
        polygons=polygons,
        transforms=transforms,
        adjacency=lattice.adjacency,
        vertex_adjacency=lattice.vertex_adjacency,
        tile_size=tile_size,
        inscribed_radius=float(canonical.exterior.distance(canonical.centroid)),
        canonical_tile=shapely.transform(canonical, lambda c: c - np.asarray(canonical.centroid.coords[0])),
    )

    assignment = np.full(n_lattice, -1, dtype=np.intp)
    assignment[tiles] = region
    taken = np.flatnonzero(assignment >= 0)
    output_tiles = taken[np.argsort(assignment[taken], kind="stable")].tolist()
    held = np.bincount(region, minlength=n_regions).astype(np.intp)
    counts = np.array([r.get("tiles", held[g]) for g, r in enumerate(regions)], dtype=np.intp)

    # Groups: a region without a group is a group of its own.
    group_ids_G = None
    names = [r.get("group") for r in regions]
    if any(n is not None for n in names):
        ids = list(
            dict.fromkeys(
                [str(g["id"]) for g in document.get("groups") or [] if isinstance(g, dict) and "id" in g]
                + [str(n) for n in names if n is not None]
            )
        )
        own = iter(range(len(ids), len(ids) + n_regions))
        group_ids_G = np.array([next(own) if n is None else ids.index(str(n)) for n in names], dtype=np.intp)

    scale = np.array([float(r.get("scale", 1.0)) for r in regions])
    tiles_gdf, regions_gdf = _build_geodataframes(
        assignment, output_tiles, tiling, tile_size, counts, source, group_ids_G
    )
    symbol_transforms, source_indices = _build_transforms(
        assignment, output_tiles, tiling, scale, spacing=0.0, reference_size=1.0
    )
    shape_of = lattice.shape_of[output_tiles]
    symbol_transforms = [
        dataclasses.replace(t, scale=t.scale * float(radius[k]) / base_size)
        for t, k in zip(symbol_transforms, shape_of.tolist(), strict=True)
    ]

    geometries = list(source.geometry)
    located = [g for g in geometries if g is not None]
    land = shapely.union_all(located)
    n_split, n_stray, (n_pockets, n_holes, n_land_holes) = _measure(
        assignment,
        group_ids_G,
        geometries,
        counts,
        neighbor_lists(lattice.adjacency),
        polygons,
        tile_step(centers),
        lattice.edge,
    )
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
    label_index = {r["id"]: g for g, r in enumerate(regions)}
    between = np.zeros((n_regions, n_regions))
    for relation in document.get("relations") or []:
        try:
            a, b = label_index[relation["a"]], label_index[relation["b"]]
            between[a, b] = between[b, a] = float(relation.get("weight", 1.0))
        except (KeyError, TypeError, ValueError):
            raise _invalid([f"relation {relation!r} must name two regions"]) from None
    adjacency = between[np.ix_(source_indices, source_indices)]

    positions = np.array([[np.nan, np.nan] if g is None else g.centroid.coords[0] for g in geometries], dtype=float)
    used = shapely.union_all([polygons[t] for t in output_tiles])
    group_ids = None
    if group_ids_G is not None:
        group_ids = group_ids_G[source_indices]
    elif np.any(counts != 1):
        group_ids = source_indices.copy()
    tile_symbols = [symbols[k] for k in shape_of.tolist()]
    x0, y0, x1, y1 = (land if located else used).bounds
    result = TileLayoutResult(
        canonical_symbol=symbols[0],
        transforms=symbol_transforms,
        base_size=base_size,
        positions=positions,
        sizes=radius[shape_of] * scale[source_indices],
        adjacency=adjacency,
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
        allowed_tile_indices=np.arange(n_lattice, dtype=np.intp) if lattice.has_window else None,
        tile_symbols=tile_symbols,
        document=document,
    )
    return result, source


def from_tilegram(document: dict[str, Any]) -> SymbolCartogram:
    """The cartogram of *document*; see :meth:`SymbolCartogram.from_tilegram`."""
    from .styling import Styling

    result, source = layout_from_document(document)
    cartogram = Styling().apply(result)
    cartogram._source_gdf = source
    return cartogram


def apply_to_document_cartogram(cartogram: SymbolCartogram, document: dict[str, Any]) -> SymbolCartogram:
    """:meth:`SymbolCartogram.apply_tilegram` for a cartogram that was built from a document."""
    from .styling import Styling

    result = cartogram.layout_result
    old = result.document  # type: ignore[union-attr]
    lattice, regions, _, _ = _read(document)
    before = _read_lattice(old)
    tolerance = _LATTICE_TOLERANCE * float(result.tiling_result.tile_size)  # type: ignore[union-attr]
    same = lattice.explicit == before.explicit and lattice.has_window == before.has_window
    if same and lattice.has_window:
        same = lattice.index.keys() == before.index.keys()
    if same:
        # Compare the tiles of the old lattice, wherever the new one numbers them.
        new_polygons, old_polygons = lattice.polygons, before.polygons
        same = all(
            shapely.equals_exact(shapely.normalize(new_polygons[lattice.index[k]]), shapely.normalize(p), tolerance)
            for k, p in ((k, old_polygons[t]) for k, t in before.index.items())
            if k in lattice.index
        )
    problems = [] if same else ["the lattice differs from the lattice of the cartogram"]

    labels = [r["id"] for r in old["regions"]]
    new_labels = {r["id"] for r in regions}
    missing = [x for x in labels if x not in new_labels]
    extra = sorted(new_labels - set(labels))
    if missing:
        problems.append(f"regions of the data missing from the document: {_listed(missing)}")
    if extra:
        problems.append(f"regions that are not in the data: {_listed(extra)}")
    if not problems and (old.get("constraints") or {}).get("tile_counts", "fixed") == "fixed":
        held = dict.fromkeys(labels, 0)
        for _, label in document["assignment"]:
            held[label] += 1
        wrong = [
            f"{label!r} has {held[label]} of {count}"
            for label, count in zip(labels, result.counts.tolist(), strict=True)  # type: ignore[union-attr]
            if held[label] != count
        ]
        if wrong:
            problems.append(f"regions without their number of tiles: {_listed(wrong)}")
    if problems:
        raise _invalid(problems)

    # Only the assignment is taken over; the record of the edits goes with it.
    merged = {**old, "assignment": document["assignment"]}
    merged.pop("edits", None)
    if "edits" in document:
        merged["edits"] = document["edits"]
    new_result, _ = layout_from_document(merged)
    edited = (cartogram.styling or Styling()).apply(new_result)
    edited._source_gdf = cartogram._source_gdf
    edited._valid_mask = cartogram._valid_mask
    return edited


def export_document(
    cartogram: SymbolCartogram,
    *,
    properties: Sequence[str] | None,
    name: str | None,
    title: str | None,
) -> dict[str, Any]:
    """:meth:`SymbolCartogram.to_tilegram` for a cartogram that was built from a document."""
    from carto_flow import __version__

    document: dict[str, Any] = copy.deepcopy(cartogram.layout_result.document)  # type: ignore[union-attr]
    source = cartogram._source_gdf
    wanted = [*(properties or ()), *([name] if name else [])]
    if wanted:
        if source is None:
            raise ValueError("The cartogram has no data to take the columns from.")
        for column in wanted:
            if column not in source.columns:
                raise ValueError(f"Column {column!r} is not in the data.")
        for region in document["regions"]:
            row = source.loc[region["id"]]
            if name:
                region["name"] = str(row[name])
            if properties:
                values = {column: _json_value(row[column]) for column in properties}
                region["properties"] = {**(region.get("properties") or {}), **values}
    document["producer"] = {"name": "carto-flow", "version": __version__}
    if title:
        document["title"] = title
    return document

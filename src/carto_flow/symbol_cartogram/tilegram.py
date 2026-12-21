"""Tilegram document: export of a tile layout for hand editing and import of the edited tiles.

A tilegram document is a JSON-compatible dictionary that describes a lattice of tiles, the regions placed on it and
the tiles each region holds. :func:`tilegram_schema` returns its JSON Schema. The document is written by
:meth:`SymbolCartogram.to_tilegram` and read by :meth:`SymbolCartogram.apply_tilegram` and
:meth:`SymbolCartogram.from_tilegram`.
"""

from __future__ import annotations

import dataclasses
import datetime
import decimal
import json
import math
from collections.abc import Sequence
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import shapely
from shapely.geometry.polygon import orient

from ._tilegram_read import _TILEGRAM_VERSION, _listed, _load, _reference, _tile_polygons, _validate

if TYPE_CHECKING:
    from isotile import TileSet
    from numpy.typing import NDArray

    from .layouts.layout_result import TileLayoutResult
    from .result import SymbolCartogram
    from .tiling import TilingResult

_OUTLINE_TOLERANCE = 1e-3  # of a tile width: tile outlines that apply_tilegram takes to be the same
_MAX_TILES = 200_000  # lattice tiles, the limit of the tile layout
_APPLY_ADVICE = (
    "apply_tilegram takes a changed assignment only; SymbolCartogram.from_tilegram loads a document as a new cartogram."
)


def tilegram_schema() -> dict[str, Any]:
    """The JSON Schema (draft 2020-12) of the tilegram document, version 1.

    Returns
    -------
    dict
        The schema. A document that ``to_tilegram`` writes is valid against it.
    """
    text = resources.files(__package__).joinpath("tilegram.schema.json").read_text(encoding="utf-8")
    schema: dict[str, Any] = json.loads(text)
    return schema


def _cannot_apply(problems: list[str]) -> ValueError:
    """The error for a valid document that changes more than ``apply_tilegram`` takes over."""
    lines = "\n".join(f"- {p}" for p in problems)
    return ValueError(f"apply_tilegram cannot apply this tilegram document:\n{lines}\n{_APPLY_ADVICE}")


# ---------------------------------------------------------------------------
# Context of a cartogram
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _Context:
    """What export and apply need from a cartogram."""

    result: TileLayoutResult
    tiling: TilingResult
    tile_set: TileSet  # of tiling
    counts: NDArray[np.intp]  # tiles of each region
    assignments: NDArray[np.intp]  # lattice tile of each used tile
    source: Any  # GeoDataFrame of the regions (valid rows)
    source_indices: NDArray[np.intp]  # region of each used tile
    labels: list[str]  # id of each region: the index label of its row, as text
    group_of: list[str | None]  # group id of each region (group_by only)
    groups: list[dict[str, Any]]  # id and name of each group


def _context(cartogram: SymbolCartogram) -> _Context:
    """The tile layout of *cartogram*, or ``ValueError`` if it cannot be exported or applied."""
    from .layouts.layout_result import TileLayoutResult

    result = cartogram.layout_result
    if not isinstance(result, TileLayoutResult) or result.layout_type != "tiles":
        raise ValueError("A tilegram needs a cartogram made with layout='tiles'.")
    if result.projection == "sphere":
        raise ValueError(
            "A tilegram holds a lattice in a plane, and a layout on the sphere (projection='sphere') has none. "
            "Compute the layout in a plane, with an equal-area coordinate system as projection."
        )
    tiling = result.tiling_result
    if (
        tiling is None
        or tiling.tile_set is None
        or result.counts is None
        or result.assignments is None
        or result.source_indices is None
        or result.regions_gdf is None
    ):
        raise ValueError(
            "The cartogram has no tile set: a file written by carto-flow 2 does not hold one. Compute the layout again."
        )
    if cartogram._source_gdf is None:
        raise ValueError("A tilegram needs the input GeoDataFrame: the regions are identified by its index labels.")
    source = cartogram._source_gdf
    if result.valid_mask is not None:
        source = source.loc[result.valid_mask]
    if len(source) != len(result.counts):
        raise ValueError(
            f"The input GeoDataFrame has {len(source)} usable rows but the layout has {len(result.counts)} regions."
        )
    labels = [str(label) for label in source.index]
    if len(set(labels)) != len(labels):
        raise ValueError("The index labels of the input GeoDataFrame must be unique: they identify the regions.")
    group_of, groups = _groups(result, len(labels))
    return _Context(
        result,
        tiling,
        tiling.tile_set,
        result.counts,
        result.assignments,
        source,
        result.source_indices,
        labels,
        group_of,
        groups,
    )


def _groups(result: TileLayoutResult, n_regions: int) -> tuple[list[str | None], list[dict[str, Any]]]:
    """Group id of each region, and the groups. The id and name of a group are its ``group_by`` value."""
    group_of: list[str | None] = [None] * n_regions
    regions = result.regions_gdf
    if "group_id" not in regions.columns or result.group_ids is None or result.source_indices is None:
        return group_of, []
    codes = {int(g): code for g, code in zip(result.source_indices, result.group_ids, strict=True)}
    values = result._group_values
    ids = {code: str(code if values is None else _json_value(values[code])) for code in sorted(set(codes.values()))}
    if len(set(ids.values())) != len(ids):
        raise ValueError("The values of the group_by column must differ as text: they are the group ids.")
    for g, code in codes.items():
        group_of[g] = ids[code]
    groups = []
    for code, group_id in ids.items():
        group = {"id": group_id}
        if values is None or _json_value(values[code]) is not None:
            group["name"] = group_id
        groups.append(group)
    return group_of, groups


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def _ring(coords: Any, digits: int | None = None) -> list[list[float]]:
    points = np.asarray(coords, dtype=float)
    if digits is not None:
        points = np.round(points, digits)
    return [[float(x), float(y)] for x, y in points]


def _rings(polygon: shapely.Polygon, digits: int | None = None) -> list[list[list[float]]]:
    """The rings of a polygon as in GeoJSON: closed, the outer one counterclockwise, the holes clockwise."""
    polygon = orient(polygon, 1.0)
    return [_ring(ring.coords, digits) for ring in (polygon.exterior, *polygon.interiors)]


def _lattice(tile_set: TileSet) -> dict[str, Any]:
    """Periodic lattice of the tile set: basis and prototiles with their neighbor offsets."""
    from isotile.types import KIND_EDGE, KIND_VERTEX

    iso = tile_set.tiling
    n_aspects = iso.type.n_aspects
    prototiles = iso.tiles(np.zeros((n_aspects, 2), dtype=np.int64), np.arange(n_aspects)).polygons()
    table = np.asarray(iso.type.adjacency).tolist()

    def offsets(aspect: int, kind: int) -> list[list[int]]:
        return sorted([du, dv, to] for a, du, dv, to, k in table if a == aspect and k == kind)

    entries = []
    for k, polygon in enumerate(prototiles):
        entries.append({
            "polygon": _rings(polygon)[0],
            "center": [float(c) for c in polygon.centroid.coords[0]],
            "neighbors": offsets(k, KIND_EDGE),
            "corner_neighbors": offsets(k, KIND_VERTEX),
        })
    return {
        "type": "periodic",
        "basis": [[float(x) for x in iso.translation_u], [float(x) for x in iso.translation_v]],
        "prototiles": entries,
    }


def _json_value(value: Any) -> Any:
    """A table value as a JSON value: missing values are None, dates are ISO 8601 text."""
    if isinstance(value, np.datetime64):
        import pandas as pd

        value = pd.Timestamp(value)
    elif hasattr(value, "item"):
        value = value.item()
    if value is None or isinstance(value, bool | str):
        return value
    if isinstance(value, decimal.Decimal):
        if not value.is_finite():
            return None
        return int(value) if value == value.to_integral_value() else float(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, int):
        return value
    try:
        if value != value:  # NaT
            return None
    except (TypeError, ValueError):  # pandas NA
        return None
    if isinstance(value, datetime.date | datetime.time):
        return value.isoformat()
    return str(value)


def _relations(ctx: _Context) -> list[dict[str, Any]]:
    """Pairs of regions that should touch, from the adjacency of the layout; weights above 1 are scaled to 1."""
    result = ctx.result
    adjacency = np.asarray(result.adjacency, dtype=float)
    source = ctx.source_indices
    if adjacency.shape != (len(source), len(source)):
        return []
    top = max(1.0, float(adjacency.max())) if adjacency.size else 1.0
    rows, cols = np.nonzero(np.triu(adjacency, 1))
    weights: dict[tuple[int, int], float] = {}
    for i, j in zip(rows.tolist(), cols.tolist(), strict=False):
        a, b = sorted((int(source[i]), int(source[j])))
        if a != b:
            weights[(a, b)] = max(weights.get((a, b), 0.0), adjacency[i, j] / top)
    out: list[dict[str, Any]] = []
    for (a, b), weight in sorted(weights.items()):
        item: dict[str, Any] = {"a": ctx.labels[a], "b": ctx.labels[b]}
        if weight < 1.0:
            item["weight"] = round(weight, 6)
        out.append(item)
    return out


def _outlines(ctx: _Context) -> dict[str, Any]:
    """The input outlines, simplified to 3 % of a tile width, as a reference layer."""
    tile_size = float(ctx.tiling.tile_size)
    digits = max(0, math.ceil(-math.log10(tile_size)) + 4)
    shapes = []
    for label, geometry in zip(ctx.labels, ctx.source.geometry, strict=False):
        if geometry is None or geometry.is_empty:
            continue
        simple = shapely.simplify(shapely.make_valid(geometry), 0.03 * tile_size)
        polygons = [
            _rings(polygon, digits)
            for polygon in getattr(simple, "geoms", [simple])
            if polygon.geom_type == "Polygon" and not polygon.is_empty
        ]
        if polygons:
            shapes.append({"region": label, "polygons": polygons})
    return {"id": "input", "name": "Input outlines", "shapes": shapes}


def _columns(properties: Sequence[str] | str | None, name: str | None, source: Any) -> list[str]:
    """The property columns as a list; ``ValueError`` for a column that is not in the data."""
    columns = [properties] if isinstance(properties, str) else list(properties or ())
    for column in [*columns, *([name] if name else [])]:
        if column not in source.columns:
            raise ValueError(f"Column {column!r} is not in the input GeoDataFrame.")
    return columns


def _build_tilegram(
    cartogram: SymbolCartogram,
    path: str | Path | None,
    *,
    properties: Sequence[str] | str | None,
    name: str | None,
    title: str | None,
) -> dict[str, Any]:
    """The tilegram document of the tiles of *cartogram*; see :meth:`SymbolCartogram.to_tilegram`."""
    from carto_flow import __version__

    if getattr(cartogram.layout_result, "document", None) is not None:
        from .tilegram_import import _export_document

        document = _export_document(cartogram, properties=properties, name=name, title=title)
    else:
        ctx = _context(cartogram)
        columns = _columns(properties, name, ctx.source)
        size_column = ctx.result._size_column
        if size_column is not None and size_column in ctx.source.columns:
            columns = list(dict.fromkeys([size_column, *columns]))
        regions = []
        for g, label in enumerate(ctx.labels):
            region: dict[str, Any] = {"id": label, "tiles": int(ctx.counts[g])}
            row = ctx.source.iloc[g]
            if name and _json_value(row[name]) is not None:
                region["name"] = str(_json_value(row[name]))
            if ctx.group_of[g] is not None:
                region["group"] = ctx.group_of[g]
            if columns:
                region["properties"] = {column: _json_value(row[column]) for column in columns}
            regions.append(region)

        cell, aspect = ctx.tile_set.cell, ctx.tile_set.aspect
        assignment = [
            [[int(cell[t, 0]), int(cell[t, 1]), int(aspect[t])], ctx.labels[g]]
            for t, g in zip(ctx.assignments.tolist(), ctx.source_indices.tolist(), strict=False)
        ]
        document = {
            "format": "tilegram",
            "version": _TILEGRAM_VERSION,
            "producer": {"name": "carto-flow", "version": __version__},
        }
        if title:
            document["title"] = title
        if ctx.result.crs:
            document["crs"] = ctx.result.crs
        document["lattice"] = _lattice(ctx.tile_set)
        document["regions"] = regions
        if ctx.groups:
            document["groups"] = ctx.groups
        document["relations"] = _relations(ctx)
        document["references"] = [_outlines(ctx)]
        document["assignment"] = assignment
    if path is not None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(document, f, allow_nan=False)
    return document


# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------


def _region_problems(
    document: dict[str, Any], labels: list[str], group_of: list[str | None], counts: NDArray[np.intp]
) -> list[str]:
    """What *document* changes in the regions, groups or tile counts of a cartogram."""
    regions = {r["id"]: r for r in document["regions"]}
    problems = []
    missing = [label for label in labels if label not in regions]
    extra = sorted(set(regions) - set(labels))
    if missing:
        problems.append(f"regions of the cartogram missing from the document: {_listed(missing)}")
    if extra:
        problems.append(f"regions that are not in the cartogram: {_listed(extra)}")
    if problems:
        return problems
    moved = [label for label, group in zip(labels, group_of, strict=True) if regions[label].get("group") != group]
    if moved:
        problems.append(f"regions whose group differs from the cartogram: {_listed(moved)}")
    held = dict.fromkeys(labels, 0)
    for _, label in document["assignment"]:
        held[label] += 1
    changed, wrong = [], []
    for label, count in zip(labels, counts.tolist(), strict=True):
        if regions[label].get("tiles", count) != count:
            changed.append(f"{label!r} ({regions[label]['tiles']} instead of {count})")
        elif held[label] != count:
            wrong.append(f"{label!r} has {held[label]} of {count}")
    if changed:
        problems.append(f"regions whose 'tiles' differs from the cartogram: {_listed(changed)}")
    if wrong:
        problems.append(f"regions without their number of tiles: {_listed(wrong)}")
    return problems


def _same_tiles(
    lattice: dict[str, Any], expected: dict[str, Any], references: list[tuple[int, ...]], tile_size: float
) -> bool:
    """Whether the two lattices have the same tile outlines at *references*, to a thousandth of a tile."""
    if lattice["type"] != expected["type"]:
        return False
    key = "tiles" if lattice["type"] == "explicit" else "prototiles"
    if len(lattice[key]) != len(expected[key]):
        return False
    ours, theirs = _tile_polygons(expected, references), _tile_polygons(lattice, references)
    return bool(np.all(shapely.hausdorff_distance(ours, theirs) <= _OUTLINE_TOLERANCE * tile_size))


def _land_pieces(unit_geom: list, unit_cap: NDArray[np.intp], step: float) -> NDArray[np.intp]:
    """Pieces each unit may occupy: the parts of its land that receive tiles, as the tile layout counts them."""
    from .layouts.tiles import _split_into_pieces

    _, _, piece_unit = _split_into_pieces(unit_geom, unit_cap, np.arange(len(unit_geom)), step)
    return np.bincount(np.asarray(piece_unit, dtype=np.intp), minlength=len(unit_geom))


def _extend_tiling(tiling: TilingResult, references: list[tuple[int, ...]]) -> TilingResult:
    """*tiling* with the lattice tiles around *references* ``(i, j, k)`` added after its own tiles.

    The added tiles fill the box of cells that holds the references and two cells beyond them.
    """
    tile_set = tiling.tile_set
    assert tile_set is not None  # noqa: S101 (checked by _context)
    iso = tile_set.tiling
    cells, aspects = tile_set.cell, tile_set.aspect
    known = {(int(u), int(v), int(a)) for (u, v), a in zip(cells.tolist(), aspects.tolist(), strict=True)}
    wanted = np.array([r[:2] for r in references], dtype=np.int64)
    low, high = wanted.min(axis=0) - 2, wanted.max(axis=0) + 2
    n_aspects = iso.type.n_aspects
    size = (int(high[0]) - int(low[0]) + 1) * (int(high[1]) - int(low[1]) + 1) * n_aspects
    if size + len(known) > _MAX_TILES:
        raise ValueError(f"The assigned tiles span more than {_MAX_TILES} lattice tiles.")
    added = [
        (i, j, k)
        for j in range(int(low[1]), int(high[1]) + 1)
        for i in range(int(low[0]), int(high[0]) + 1)
        for k in range(n_aspects)
        if (i, j, k) not in known
    ]
    # Each added tile is a tile of the same aspect, shifted by whole translation vectors.
    first = {int(a): t for t, a in reversed(list(enumerate(aspects.tolist())))}
    basis = np.array([iso.translation_u, iso.translation_v], dtype=float)
    polygons, transforms = list(tiling.polygons), list(tiling.transforms)
    for i, j, k in added:
        t = first[k]
        shift = (np.array([i, j]) - cells[t]) @ basis
        polygons.append(shapely.transform(tiling.polygons[t], lambda c, d=shift: c + d))
        x, y = tiling.transforms[t].center
        transforms.append(dataclasses.replace(tiling.transforms[t], center=(float(x + shift[0]), float(y + shift[1]))))
    extended = iso.tiles(
        np.concatenate([cells, np.array([r[:2] for r in added], dtype=np.int64).reshape(-1, 2)]),
        np.concatenate([aspects, np.array([r[2] for r in added], dtype=np.int64)]),
    )
    adjacency = extended.adjacency("edge")
    vertex_adjacency = extended.adjacency("vertex-only")
    adjacency.sort_indices()
    vertex_adjacency.sort_indices()
    return dataclasses.replace(
        tiling,
        polygons=polygons,
        transforms=transforms,
        adjacency=adjacency,
        vertex_adjacency=vertex_adjacency,
        tile_set=extended,
    )


def _measure(
    assignment: NDArray[np.intp],
    group_ids_G: NDArray[np.intp] | None,
    geometries: list,
    counts: NDArray[np.intp],
    nbrs: list,
    polygons: list,
    step: float,
) -> tuple[int, int, tuple[int, int, int]]:
    """Split units, stray tiles and the occupancy metrics of an assignment, as the tile layout counts them.

    A unit (a group, else a region) may occupy as many connected pieces as it has land parts.
    """
    from .layouts.tiles._metrics import occupancy_metrics, split_units

    n_regions = len(counts)
    shapes = [shapely.make_valid(g) for g in geometries]
    unit_of_geom = (
        np.unique(group_ids_G, return_inverse=True)[1].astype(np.intp)
        if group_ids_G is not None
        else np.arange(n_regions, dtype=np.intp)
    )
    n_units = int(unit_of_geom.max()) + 1
    unit_cap = np.bincount(unit_of_geom, weights=counts, minlength=n_units).astype(np.intp)
    unit_geom = [shapely.union_all([shapes[i] for i in np.flatnonzero(unit_of_geom == u)]) for u in range(n_units)]
    n_pieces = _land_pieces(unit_geom, unit_cap, step)
    taken = np.flatnonzero(assignment >= 0)
    unit_of_tile = np.full(len(assignment), -1, dtype=np.intp)
    unit_of_tile[taken] = unit_of_geom[assignment[taken]]
    n_split, n_stray = split_units(unit_of_tile, n_pieces, nbrs)
    occupancy = occupancy_metrics(assignment >= 0, nbrs, polygons, shapely.union_all(shapes))
    return n_split, n_stray, occupancy


def _apply_tilegram(cartogram: SymbolCartogram, source: dict[str, Any] | str | Path) -> SymbolCartogram:
    """A new cartogram with the tiles of the document; see :meth:`SymbolCartogram.apply_tilegram`."""
    from .layouts.tiles._assignment import neighbor_lists, tile_step
    from .layouts.tiles._output import _build_geodataframes, _build_transforms
    from .styling import Styling

    document = _load(source)
    _validate(document)
    if getattr(cartogram.layout_result, "document", None) is not None:
        from .tilegram_import import _apply_to_document_cartogram

        return _apply_to_document_cartogram(cartogram, document)
    ctx = _context(cartogram)
    result, tiling = ctx.result, ctx.tiling

    cells, aspects = ctx.tile_set.cell.tolist(), ctx.tile_set.aspect.tolist()
    window: list[tuple[int, ...]] = [(int(u), int(v), int(a)) for (u, v), a in zip(cells, aspects, strict=True)]
    lattice = document["lattice"]
    problems = []
    if not _same_tiles(lattice, _lattice(ctx.tile_set), window, float(tiling.tile_size)):
        problems.append("the lattice differs from the lattice of the cartogram (tiling, tile size or position)")
    problems += _region_problems(document, ctx.labels, ctx.group_of, ctx.counts)
    if problems:
        raise _cannot_apply(problems)
    entries = [(_reference(lattice, value), label) for value, label in document["assignment"]]
    index = {ref: t for t, ref in enumerate(window)}
    if any(ref not in index for ref, _ in entries):
        tiling = _extend_tiling(tiling, [ref for ref, _ in entries])  # type: ignore[misc]
        extended = tiling.tile_set
        assert extended is not None  # noqa: S101
        index = {
            (int(u), int(v), int(a)): t
            for t, ((u, v), a) in enumerate(zip(extended.cell.tolist(), extended.aspect.tolist(), strict=True))
        }
    region_of = {label: g for g, label in enumerate(ctx.labels)}
    n_lattice = len(tiling.polygons)
    assignment = np.full(n_lattice, -1, dtype=np.intp)
    for ref, label in entries:
        assignment[index[ref]] = region_of[label]  # type: ignore[index]

    n_regions = len(ctx.labels)
    counts = ctx.counts
    taken = np.flatnonzero(assignment >= 0)
    output_tiles = taken[np.argsort(assignment[taken], kind="stable")].tolist()

    # Group of each region (group_by only), and the symbol scale each region had.
    source_indices = ctx.source_indices
    group_ids_G = None
    if ctx.groups and result.group_ids is not None:
        group_ids_G = np.full(n_regions, -1, dtype=np.intp)
        group_ids_G[source_indices] = result.group_ids
    scale = np.zeros(n_regions)
    scale[source_indices] = [t.scale for t in result.transforms]

    tiles_gdf, regions_gdf = _build_geodataframes(
        assignment, output_tiles, tiling, float(tiling.tile_size), counts, ctx.source, group_ids_G
    )
    transforms, new_source = _build_transforms(assignment, output_tiles, tiling, scale, spacing=0.0, reference_size=1.0)

    # Metrics of the edited tiles.
    n_split, n_stray, (n_pockets, n_holes, n_land_holes) = _measure(
        assignment,
        group_ids_G,
        list(ctx.source.geometry),
        counts,
        neighbor_lists(tiling.adjacency),
        tiling.polygons,
        tile_step(tiling.centers),
    )
    old = result.metrics
    algorithm = dataclasses.replace(
        old.algorithm,
        n_tiles=n_lattice,
        regions_correct=int(np.sum(np.bincount(assignment[taken], minlength=n_regions) == counts)),
        n_split_groups=n_split,
        n_stray_tiles=n_stray,
        n_pockets=n_pockets,
        n_holes=n_holes,
        n_land_holes=n_land_holes,
    )
    metrics = dataclasses.replace(old, converged=n_split == 0, algorithm=algorithm)

    if result.group_ids is None:
        group_ids = None
    elif group_ids_G is not None:
        group_ids = group_ids_G[new_source]
    else:
        group_ids = new_source.copy()
    layout = dataclasses.replace(
        result,
        tiling_result=tiling,
        transforms=transforms,
        assignments=np.asarray(output_tiles, dtype=np.intp),
        tiles_gdf=tiles_gdf,
        regions_gdf=regions_gdf,
        metrics=metrics,
        source_indices=new_source,
        group_ids=group_ids,
    )
    edited = (cartogram.styling or Styling()).apply(layout)
    edited._source_gdf = cartogram._source_gdf
    edited._valid_mask = cartogram._valid_mask
    return edited

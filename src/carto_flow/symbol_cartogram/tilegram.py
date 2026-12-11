"""Tilegram document: export of a tile layout for hand editing and import of the edited tiles.

A tilegram document is a JSON-compatible dictionary that describes a lattice of tiles, the regions placed on it and
the tiles each region holds. :func:`tilegram_schema` returns its JSON Schema. The document is produced by
:meth:`SymbolCartogram.to_tilegram` and read by :meth:`SymbolCartogram.apply_tilegram` and
:meth:`SymbolCartogram.from_tilegram`.
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Sequence
from importlib import resources
from typing import TYPE_CHECKING, Any

import numpy as np
import shapely

if TYPE_CHECKING:
    from isotile import TileSet
    from numpy.typing import NDArray

    from .layouts.layout_result import TileLayoutResult
    from .result import SymbolCartogram
    from .tiling import TilingResult

#: Version of the document written by :func:`build_tilegram` ("major.minor").
TILEGRAM_VERSION = "1.0"

_MAX_PROBLEMS = 10  # problems listed in the error message of an invalid document
_LATTICE_TOLERANCE = 1e-6  # relative to the tile size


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
    has_groups: bool  # whether the layout used group_by


def _context(cartogram: SymbolCartogram) -> _Context:
    """The tile layout of *cartogram*, or ``ValueError`` if it cannot be exported or applied."""
    from .layouts.layout_result import TileLayoutResult

    result = cartogram.layout_result
    if not isinstance(result, TileLayoutResult) or result.layout_type != "tiles":
        raise ValueError("A tilegram needs a cartogram made with layout='tiles'.")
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
    return _Context(
        result,
        tiling,
        tiling.tile_set,
        result.counts,
        result.assignments,
        source,
        result.source_indices,
        labels,
        "group_id" in result.regions_gdf.columns,
    )


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def _ring(coords: Any, digits: int | None = None) -> list[list[float]]:
    points = np.asarray(coords, dtype=float)
    if digits is not None:
        points = np.round(points, digits)
    return [[float(x), float(y)] for x, y in points]


def _lattice(tile_set: TileSet) -> dict[str, Any]:
    """Periodic lattice of the tile set: basis, prototiles with their neighbor offsets, and the tiles of the window."""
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
            "polygon": _ring(polygon.exterior.coords)[:-1],
            "center": [float(c) for c in polygon.centroid.coords[0]],
            "neighbors": offsets(k, KIND_EDGE),
            "corner_neighbors": offsets(k, KIND_VERTEX),
        })
    return {
        "type": "periodic",
        "basis": [[float(x) for x in iso.translation_u], [float(x) for x in iso.translation_v]],
        "prototiles": entries,
        "window": [
            [int(u), int(v), int(a)]
            for (u, v), a in zip(tile_set.cell.tolist(), tile_set.aspect.tolist(), strict=False)
        ],
    }


def _json_value(value: Any) -> Any:
    """A table value as a JSON value: numpy numbers become Python numbers, missing values None."""
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, bool | int | float | str):
        return value
    try:
        if value != value:  # NaN-like values (pandas NA, NaT)
            return None
    except (TypeError, ValueError):
        pass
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
            [_ring(polygon.exterior.coords, digits)] + [_ring(hole.coords, digits) for hole in polygon.interiors]
            for polygon in getattr(simple, "geoms", [simple])
            if polygon.geom_type == "Polygon" and not polygon.is_empty
        ]
        if polygons:
            shapes.append({"region": label, "polygons": polygons})
    return {"id": "input", "name": "Input outlines", "shapes": shapes}


def build_tilegram(
    cartogram: SymbolCartogram,
    *,
    properties: Sequence[str] | None = None,
    name: str | None = None,
    title: str | None = None,
) -> dict[str, Any]:
    """The tilegram document of the tiles of *cartogram*; see :meth:`SymbolCartogram.to_tilegram`."""
    from carto_flow import __version__

    if getattr(cartogram.layout_result, "document", None) is not None:
        from .tilegram_import import export_document

        return export_document(cartogram, properties=properties, name=name, title=title)
    ctx = _context(cartogram)
    result = ctx.result
    n_regions = len(ctx.labels)
    for column in [*(properties or ()), *([name] if name else [])]:
        if column not in ctx.source.columns:
            raise ValueError(f"Column {column!r} is not in the input GeoDataFrame.")

    # Group and symbol scale of each region; a region without tiles has neither.
    source = ctx.source_indices
    first = np.full(n_regions, -1, dtype=np.intp)
    first[source[::-1]] = np.arange(len(source))[::-1]
    group_of: list[str | None] = [None] * n_regions
    if ctx.has_groups and result.group_ids is not None:
        group_of = [None if first[g] < 0 else str(int(result.group_ids[first[g]])) for g in range(n_regions)]

    regions = []
    for g in range(n_regions):
        region: dict[str, Any] = {"id": ctx.labels[g], "tiles": int(ctx.counts[g])}
        row = ctx.source.iloc[g]
        if name:
            region["name"] = str(row[name])
        if group_of[g] is not None:
            region["group"] = group_of[g]
        if first[g] >= 0:
            region["scale"] = float(result.transforms[first[g]].scale)
        if properties:
            region["properties"] = {column: _json_value(row[column]) for column in properties}
        regions.append(region)

    cell, aspect = ctx.tile_set.cell, ctx.tile_set.aspect
    assignment = [
        [[int(cell[t, 0]), int(cell[t, 1]), int(aspect[t])], ctx.labels[g]]
        for t, g in zip(ctx.assignments.tolist(), source.tolist(), strict=False)
    ]

    document: dict[str, Any] = {
        "format": "tilegram",
        "version": TILEGRAM_VERSION,
        "producer": {"name": "carto-flow", "version": __version__},
    }
    if title:
        document["title"] = title
    if result.crs:
        document["crs"] = result.crs
    document["lattice"] = _lattice(ctx.tile_set)
    document["regions"] = regions
    if ctx.has_groups:
        document["groups"] = [{"id": g} for g in sorted({g for g in group_of if g is not None}, key=int)]
    document["relations"] = _relations(ctx)
    document["references"] = [_outlines(ctx)]
    document["constraints"] = {"tile_counts": "fixed"}
    document["assignment"] = assignment
    return document


# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------


def _check_lattice(lattice: Any, tile_set: TileSet, tile_size: float, problems: list[str]) -> None:
    """Add a problem unless *lattice* is the periodic lattice of *tiling*."""
    if not isinstance(lattice, dict) or lattice.get("type") != "periodic":
        problems.append("the lattice must be of type 'periodic': only the lattice of the cartogram can be applied")
        return
    expected = _lattice(tile_set)
    tolerance = _LATTICE_TOLERANCE * tile_size
    try:
        same = (
            np.allclose(np.asarray(lattice["basis"], dtype=float), expected["basis"], rtol=0.0, atol=tolerance)
            and len(lattice["prototiles"]) == len(expected["prototiles"])
            and all(
                np.shape(a["polygon"]) == np.shape(b["polygon"])
                and np.allclose(np.asarray(a["polygon"], dtype=float), b["polygon"], rtol=0.0, atol=tolerance)
                for a, b in zip(lattice["prototiles"], expected["prototiles"], strict=False)
            )
        )
    except (KeyError, TypeError, ValueError):
        same = False
    if not same:
        problems.append("the lattice differs from the lattice of the cartogram (tiling, tile size or position)")


def _read_assignment(
    document: dict[str, Any],
    labels: Sequence[str],
    index: dict[tuple[int, ...], int],
    problems: list[str],
    *,
    explicit: bool = False,
    outside_message: str = "tiles outside the window of the layout",
) -> tuple[np.ndarray, np.ndarray]:
    """Lattice tile and region index of every entry of the assignment; problems are added to *problems*.

    *index* maps a tile reference, ``(i, j, k)`` or with *explicit* ``(tile,)``, to the lattice tile.
    """
    region_of = {label: g for g, label in enumerate(labels)}
    expected = "[tile, region id]" if explicit else "[[i, j, k], region id]"
    entries = document.get("assignment")
    if not isinstance(entries, list):
        problems.append("'assignment' must be a list")
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)
    tiles: list[int] = []
    regions: list[int] = []
    seen: dict[int, str] = {}
    outside: list[str] = []
    unknown: set[str] = set()
    twice: list[str] = []
    for entry in entries:
        try:
            ref, region_id = entry
            key = (int(ref),) if explicit else tuple(int(x) for x in ref)
            if len(key) != (1 if explicit else 3) or not isinstance(region_id, str):
                raise ValueError
        except (TypeError, ValueError):
            problems.append(f"malformed assignment entry {entry!r}: expected {expected}")
            continue
        if region_id not in region_of:
            unknown.add(region_id)
            continue
        t = index.get(key)
        if t is None:
            outside.append(str(list(key)))
            continue
        if t in seen:
            twice.append(f"{list(key)} ({seen[t]!r} and {region_id!r})")
            continue
        seen[t] = region_id
        tiles.append(t)
        regions.append(region_of[region_id])
    if unknown:
        problems.append(f"the assignment names regions that are not in the data: {_listed(sorted(unknown))}")
    if outside:
        problems.append(f"{outside_message}: {_listed(outside)}")
    if twice:
        problems.append(f"tiles used more than once: {_listed(twice)}")
    return np.asarray(tiles, dtype=np.intp), np.asarray(regions, dtype=np.intp)


def _listed(items: Sequence[str]) -> str:
    shown = ", ".join(items[:_MAX_PROBLEMS])
    return shown + (f", and {len(items) - _MAX_PROBLEMS} more" if len(items) > _MAX_PROBLEMS else "")


def _check_header(document: Any) -> None:
    """Raise unless *document* is a tilegram document of a supported major version."""
    if not isinstance(document, dict):
        raise TypeError("A tilegram document must be a dictionary.")
    if document.get("format") != "tilegram":
        raise ValueError("Not a tilegram document: 'format' must be 'tilegram'.")
    version = document.get("version")
    try:
        major = int(str(version).split(".")[0])
    except ValueError:
        major = -1
    if major != int(TILEGRAM_VERSION.split(".")[0]):
        raise ValueError(
            f"Unsupported tilegram version {version!r}: this reader supports {TILEGRAM_VERSION.split('.')[0]}.x."
        )


def _invalid(problems: list[str]) -> ValueError:
    return ValueError("Invalid tilegram document:\n" + "\n".join(f"- {p}" for p in problems))


def _check_document(document: Any, ctx: _Context) -> tuple[np.ndarray, np.ndarray]:
    """Validate *document* against the cartogram; return lattice tiles and region indexes, or raise ValueError."""
    _check_header(document)
    problems: list[str] = []
    _check_lattice(document.get("lattice"), ctx.tile_set, float(ctx.tiling.tile_size), problems)

    counts = ctx.counts
    regions = document.get("regions")
    if not isinstance(regions, list) or not all(isinstance(r, dict) and isinstance(r.get("id"), str) for r in regions):
        problems.append("'regions' must be a list of regions with a text 'id'")
    else:
        ids = [r["id"] for r in regions]
        duplicated = sorted({i for i in ids if ids.count(i) > 1})
        missing = [label for label in ctx.labels if label not in set(ids)]
        extra = sorted(set(ids) - set(ctx.labels))
        if duplicated:
            problems.append(f"duplicate region ids: {_listed(duplicated)}")
        if missing:
            problems.append(f"regions of the data missing from the document: {_listed(missing)}")
        if extra:
            problems.append(f"regions that are not in the data: {_listed(extra)}")
        wrong = [
            f"{r['id']!r} ({r['tiles']} instead of {counts[ctx.labels.index(r['id'])]})"
            for r in regions
            if r["id"] in set(ctx.labels) and "tiles" in r and r["tiles"] != counts[ctx.labels.index(r["id"])]
        ]
        if wrong:
            problems.append(f"regions whose 'tiles' differs from the data: {_listed(wrong)}")

    cells, aspects = ctx.tile_set.cell.tolist(), ctx.tile_set.aspect.tolist()
    index: dict[tuple[int, ...], int] = {
        (int(u), int(v), int(a)): t for t, ((u, v), a) in enumerate(zip(cells, aspects, strict=False))
    }
    tiles, region = _read_assignment(document, ctx.labels, index, problems)
    held = np.bincount(region, minlength=len(counts))
    wrong_count = [f"{ctx.labels[g]!r} has {held[g]} of {counts[g]}" for g in np.flatnonzero(held != counts).tolist()]
    if wrong_count and not any("malformed" in p for p in problems):
        problems.append(f"regions without their number of tiles: {_listed(wrong_count)}")
    if problems:
        raise _invalid(problems)
    return tiles, region


def _measure(
    assignment: NDArray[np.intp],
    group_ids_G: NDArray[np.intp] | None,
    geometries: list,
    counts: NDArray[np.intp],
    nbrs: list,
    polygons: list,
    step: float,
    edge: NDArray[np.bool_] | None = None,
) -> tuple[int, int, tuple[int, int, int]]:
    """Split units, stray tiles and the occupancy metrics of an assignment.

    A unit (a group, else a region) may occupy as many connected pieces as it has land parts; one without input
    geometry may occupy one.
    """
    from .layouts.tiles import _split_into_pieces
    from .layouts.tiles._metrics import occupancy_metrics, split_units

    n_regions = len(counts)
    shapes = [shapely.Polygon() if g is None else shapely.make_valid(g) for g in geometries]
    unit_of_geom = (
        np.unique(group_ids_G, return_inverse=True)[1].astype(np.intp)
        if group_ids_G is not None
        else np.arange(n_regions, dtype=np.intp)
    )
    n_units = int(unit_of_geom.max()) + 1
    unit_cap = np.bincount(unit_of_geom, weights=counts, minlength=n_units).astype(np.intp)
    unit_geom = [shapely.union_all([shapes[i] for i in np.flatnonzero(unit_of_geom == u)]) for u in range(n_units)]
    located = np.array([u for u in range(n_units) if not unit_geom[u].is_empty], dtype=np.intp)
    _, _, piece_unit = _split_into_pieces(unit_geom, unit_cap, located, step)
    n_pieces = np.bincount(np.asarray(piece_unit, dtype=np.intp), minlength=n_units)
    n_pieces[[u for u in range(n_units) if unit_geom[u].is_empty]] = 1
    taken = np.flatnonzero(assignment >= 0)
    unit_of_tile = np.full(len(assignment), -1, dtype=np.intp)
    unit_of_tile[taken] = unit_of_geom[assignment[taken]]
    n_split, n_stray = split_units(unit_of_tile, n_pieces, nbrs)
    occupancy = occupancy_metrics(assignment >= 0, nbrs, polygons, shapely.union_all(shapes), edge)
    return n_split, n_stray, occupancy


def apply_tilegram(cartogram: SymbolCartogram, document: dict[str, Any]) -> SymbolCartogram:
    """A new cartogram with the tiles of *document*; see :meth:`SymbolCartogram.apply_tilegram`."""
    from .layouts.tiles._assignment import neighbor_lists, tile_step
    from .layouts.tiles._output import _build_geodataframes, _build_transforms
    from .styling import Styling
    from .tilegram_import import apply_to_document_cartogram

    if getattr(cartogram.layout_result, "document", None) is not None:
        return apply_to_document_cartogram(cartogram, document)
    ctx = _context(cartogram)
    result, tiling = ctx.result, ctx.tiling
    tiles, region = _check_document(document, ctx)

    n_regions = len(ctx.labels)
    counts = ctx.counts
    n_lattice = len(tiling.polygons)
    assignment = np.full(n_lattice, -1, dtype=np.intp)
    assignment[tiles] = region
    taken = np.flatnonzero(assignment >= 0)
    output_tiles = taken[np.argsort(assignment[taken], kind="stable")].tolist()

    # Group of each region (group_by only), and the symbol scale each region had.
    source = ctx.source_indices
    group_ids_G = None
    if ctx.has_groups and result.group_ids is not None:
        group_ids_G = np.full(n_regions, -1, dtype=np.intp)
        group_ids_G[source] = result.group_ids
    scale = np.zeros(n_regions)
    scale[source] = [t.scale for t in result.transforms]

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

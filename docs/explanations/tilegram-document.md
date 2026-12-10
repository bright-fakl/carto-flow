# Tilegram Document

## Overview

A tilegram document is a JSON description of a tile map: the lattice of tiles, the regions, and the tiles each region holds. A tile map computed by `TileLayout` can be written as a document, changed by hand in an editor, and read back without solving anything again.

```python
import json

cartogram = create_symbol_cartogram(gdf, "population", layout="tiles")

document = cartogram.to_tilegram(properties=["population"], name="name")
with open("states.tilegram.json", "w") as f:
    json.dump(document, f)

# ... an editor moves tiles and writes the document back ...

with open("states.tilegram.json") as f:
    edited = cartogram.apply_tilegram(json.load(f))
edited.plot("population")
```

`apply_tilegram` returns a new `SymbolCartogram` with the same data and styling. It has the tiles of the document and metrics recomputed for them, and it plots, restyles and saves like a computed cartogram. It works with every tiling, with one tile per region, with `tile_count` and with `group_by`.

The format is independent of carto-flow: an editor needs only the document and its JSON Schema, which `tilegram_schema()` returns.

## Document

Coordinates are planar with y up. Required fields are `format` (`"tilegram"`), `version`, `lattice`, `regions` and `assignment`.

| field | content |
|---|---|
| `version` | `"major.minor"`. A reader rejects an unknown major version and accepts unknown fields of a newer minor version. |
| `producer`, `title`, `crs` | who wrote the document, a title, and the coordinate system of the plane as text |
| `lattice` | the tiles, see below |
| `regions` | `id`, `tiles` (the number of tiles the region should have), and optional `name`, `group`, `scale` (symbol size relative to its tile), `color`, `properties` |
| `groups` | the groups of `group_by`: `id` and optional `name`, `color`, `properties` |
| `relations` | pairs of regions that should touch: `a`, `b`, and `weight` between 0 and 1 (1 if omitted) |
| `references` | background layers in the coordinates of the lattice: `shapes` (polygons of a region or group) or `href` (a GeoJSON file) |
| `constraints` | `tile_counts`: `"fixed"` (default) or `"free"` |
| `assignment` | list of `[tile, region id]`: the tile of each region. This is the source of truth. |
| `edits` | optional record of the changes made |
| `ext` | producer data, one key per namespace; also allowed on regions and groups |

A reader returns unknown fields and every `ext` entry unchanged.

### Lattice

A periodic lattice describes the tiles of the isohedral tilings (hexagon, square, triangle, quadrilateral and the others). A tile is `[i, j, k]`: cell `(i, j)` and prototile `k`. It is the polygon of prototile `k` shifted by `i*u + j*v`, where `u` and `v` are the two vectors of `basis`. Each prototile gives its `polygon` in cell `(0, 0)`, its `center`, its `neighbors` (tiles that share an edge) and its `corner_neighbors` (tiles that share only a corner), both as `[di, dj, k]` offsets from its cell. The optional `window` lists the tiles the producer accepts; without it every tile is accepted.

An explicit lattice lists `tiles` (polygon and center), the pairs of tiles that share an edge (`edges`) and optionally the pairs that share only a corner (`corner_edges`); a tile is its index in `tiles`. carto-flow writes periodic lattices and reads only its own periodic lattice.

## What carto-flow writes

- `regions`: one per input row that has a value. Rows with a null value in the sizing column are not part of the layout and not of the document. A region is identified by the index label of its row, as text, so the index labels must be unique. With `group_by` each region has a `group`, and `groups` lists them; with `tile_count`, `tiles` is the count of the region.
- `lattice`: periodic, with the layout window as `window`.
- `relations`: the bordering pairs the layout used, with their weights.
- `references`: the outlines of the input, simplified to 3 % of a tile width.
- `constraints`: fixed tile counts.

## What apply checks

`apply_tilegram` raises `ValueError`, listing every problem found, when:

- the format is not `tilegram` or the major version is not 1;
- the lattice is not the periodic lattice of the cartogram (other tiling, tile size or position);
- the regions are not exactly the regions of the data, compared by index label, or a region's `tiles` differs from its count in the data;
- a tile of the assignment is outside the layout window, is used twice, or names an unknown region;
- a region does not have its number of tiles.

Only the assignment is used. `edits`, `groups`, `relations`, `references` and `ext` are ignored, so an editor can add to them freely.

A cartogram that was saved with `save()` and read back with `SymbolCartogram.load()` can be exported and applied like the computed one. A file written by carto-flow 2 holds no tile set, so a cartogram read from it cannot.

## Metrics

The metrics of the applied result describe the edited tiles: `regions_correct`, `n_split_groups`, `n_stray_tiles`, `n_pockets`, `n_holes` and `n_land_holes` (see `TileMetrics`). Settings of the layout run (`tiling`, `tile_size`, `n_tiles`, `n_allowed`, `n_parts`, `pre_morphed`) are those of the computed layout. A group may occupy as many connected pieces as it has land parts of the input; a group with more connected pieces counts as split, and the tiles outside its largest pieces as stray.

Source: [tilegram.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/symbol_cartogram/tilegram.py),
[tilegram.schema.json](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/symbol_cartogram/tilegram.schema.json).

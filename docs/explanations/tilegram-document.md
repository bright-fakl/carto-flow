# Tilegram Documents

A [tilegram document](tilegram-format.md) is a JSON description of a tile map. carto-flow writes the tiles of a `TileLayout` as a document, takes back a hand-edited assignment, and loads documents from any producer as cartograms. `tilegram_schema()` returns the JSON Schema of the format.

## Edit a computed tile map

```python
cartogram = create_symbol_cartogram(gdf, "population", layout="tiles")
cartogram.to_tilegram("states.tilegram.json", name="name")

# ... an editor moves tiles and writes the file ...

edited = cartogram.apply_tilegram("states.tilegram.json")
edited.plot("population")
```

`apply_tilegram` returns a new `SymbolCartogram` with the same data and styling, the tiles of the document and metrics recomputed for them. It works with every tiling, with one tile per region, with `tile_count` and with `group_by`. A cartogram that was saved with `save()` and read back with `load()` can be exported and applied too, except from a file written by carto-flow 2, which holds no tile set.

## What is exported

- `regions`: one per input row that has a value in the sizing column. The `id` is the index label of the row as text, so the index labels must be unique. `tiles` is the number of tiles of the region. `properties` holds the sizing column (`size`, else `tile_count`) and the columns given as `properties`. `name` is written from the column given as `name`.
- `groups`: with `group_by`, one per value, with the value as `id` and `name`.
- `lattice`: the periodic lattice of the tiles. For a layout on the sphere (`projection="sphere"`), a [sphere lattice](tilegram-format.md#sphere-lattice) with every tile of the grid, used or not; a tile is referred to by its index.
- `relations`: the bordering pairs the layout used, with their weights.
- `references`: the outlines of the input, simplified to 3 % of a tile width. For a layout on the sphere they are in longitude and latitude, cut at longitude 180, and `crs` is `EPSG:4326`.

Colors, symbol sizes and shapes are not written.

A sphere document is larger than a flat one, as it lists every tile: the lattice is about 0.15 MB for 632 tiles (the world countries) and 1.6 MB for the largest grid, of 6,012 tiles.

## What apply accepts

`apply_tilegram` takes a changed assignment and nothing else. Any tile of the lattice may be used. In the plane the tile set of the cartogram grows to cover tiles outside it, up to 200,000 lattice tiles; on the sphere the lattice is the whole grid.

It raises `ValueError` when the document is invalid. It also raises it for a valid document that changes:

- the tile outlines of the lattice, compared to a thousandth of a tile (on the sphere: the centers and corners of the tiles, in the order of the list);
- the regions, compared by `id`, or the group of a region;
- the number of tiles of a region, in `tiles` or in the assignment.

A map of the whole earth has an outline, and beyond it there is no longitude and latitude. With a projected `crs`, `apply_tilegram` and `from_tilegram` raise `ValueError` for a document that assigns a tile reaching beyond that outline, and name the tiles and regions.

Other fields are ignored, and the data of the cartogram never changes. To change more than the assignment, load the document with `from_tilegram`.

## Load a document

`SymbolCartogram.from_tilegram` builds a cartogram from a document alone, from a dictionary or a file. Only the required fields have to be present.

```python
cartogram = SymbolCartogram.from_tilegram("map.tilegram.json")
cartogram.plot("population")
```

- `properties`, `name` and `group` of the regions are the columns of the data. The index holds the region ids as text: `gdf.index.astype(str)` makes integer labels match.
- Each symbol has the shape of its tile, so a lattice may mix tile shapes. See [Sizes and gap](#sizes-and-gap) for its size.
- A document with a sphere lattice gives a cartogram on the sphere (`projection` is `"sphere"`): its tables and symbols are in longitude and latitude, and it plots like a computed one.
- The input geometry of a region is taken from the first of `references` that holds shapes for regions. A region without such shapes has no geometry and no displacement, and without any shapes `n_land_holes` is `None`. A reference given by `href` is not read.
- A `crs` that cannot be parsed is ignored with a warning.
- A region may hold more or fewer tiles than `tiles`.

The result has `layout_type` `"tilegram"`. It plots, restyles and saves like a computed cartogram, and `apply_tilegram` takes an edited assignment of it. `to_tilegram` writes the fields that carto-flow uses; other fields, `ext` and `title` are not kept.

### Sizes and gap

The document holds no symbol sizes or gap. `from_tilegram` takes `size`, `size_scale`, `size_reference`, `size_clip` and `styling` as `create_symbol_cartogram` does, and `spacing` as `TileLayout` does; `restyle` changes them later.

```python
cartogram = SymbolCartogram.from_tilegram("map.tilegram.json", size="population")
wider = cartogram.restyle(spacing=0.1)
```

`size` names a property of the regions, and every region needs a value. Without it all symbols of a tile shape have one size. `spacing` defaults to 0.05, as in `TileLayout`; `spacing=0` draws the full tiles. A computed cartogram with another `spacing` needs that value passed to get the same symbols.

## Metrics

An applied or loaded cartogram has metrics of its tiles: `regions_correct`, `n_split_groups`, `n_stray_tiles`, `n_pockets`, `n_holes` and `n_land_holes` (see `TileMetrics`).

A unit (a group, else a region) may be in as many separate pieces as the parts of its land that are large enough to receive a tile, as in the tile layout. A unit without an outline may be in one piece.

- After `apply_tilegram`, units and settings are those of the computed layout, and the land is the input geometry.
- After `from_tilegram`, every region and every contiguous group of two or more regions is counted, and the land is the outlines in the document. A document with more than 200,000 lattice tiles around its assigned tiles, or a sphere lattice of more tiles, is not loaded.

Source: [tilegram.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/symbol_cartogram/tilegram.py),
[tilegram_import.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/symbol_cartogram/tilegram_import.py).

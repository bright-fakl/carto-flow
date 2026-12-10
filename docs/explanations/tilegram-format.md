# Tilegram Format 1.0

A tilegram document describes a tile map: a lattice of tiles, a set of regions, and which tiles each region holds. One program (a producer) writes it, an editor displays and changes it, and programs read it back. This page and the JSON Schema define the format.

- JSON Schema (draft 2020-12): [tilegram.schema.json](../schema/tilegram.schema.json), id `urn:tilegram:schema:1`.
- The file is JSON in UTF-8. The usual name ends in `.tilegram.json`.

The document holds the layout (lattice, assignment, number of tiles per region) and the data (names, groups, properties). How the map is drawn (colors, symbol shapes and sizes, labels) is chosen by whoever draws it and is not part of the format.

## Coordinates

Coordinates are planar numbers in the units of `crs`, x pointing east and y pointing north. With a geographic `crs` they are longitude and latitude in degrees. Without a `crs` the plane has no coordinate system.

A **ring** is a list of points `[x, y]` that bounds a polygon. A writer follows GeoJSON (RFC 7946): the first point is repeated at the end, outer rings run counterclockwise and holes clockwise. A reader accepts any start point, either direction, and rings that are open or closed.

## Document

| field | required | content |
|---|---|---|
| `format` | yes | the text `"tilegram"` |
| `version` | yes | the text `"major.minor"`, here `"1.0"` |
| `lattice` | yes | the tiles, see [Lattice](#lattice) |
| `regions` | yes | list of [regions](#regions) |
| `assignment` | yes | list of `[tile, region id]`, see [Assignment](#assignment) |
| `groups` | no | list of [groups](#groups) |
| `relations` | no | list of [pairs of regions](#relations) that should touch |
| `references` | no | list of [background layers](#references) |
| `crs` | no | coordinate system of the plane, as WKT or an authority code such as `"EPSG:5070"`; `null` is the same as absent |
| `title` | no | text |
| `producer` | no | object with the `name` and `version` of the program that wrote the document |
| `ext` | no | [data of programs](#extensions) |

## Lattice

A lattice is `periodic` or `explicit`.

### Periodic lattice

An infinite lattice that repeats a few tile shapes, the **prototiles**, along two vectors.

| field | required | content |
|---|---|---|
| `type` | yes | `"periodic"` |
| `basis` | yes | the two independent vectors `u` and `v` |
| `prototiles` | yes | one or more prototiles |

A prototile has:

| field | required | content |
|---|---|---|
| `polygon` | yes | ring of the tile of cell `(0, 0)` |
| `center` | yes | a point inside the tile, for labels and scaling; writers normally use the centroid, readers use it as given |
| `neighbors` | yes | the tiles that share an edge, as `[di, dj, k]` |
| `corner_neighbors` | no | the tiles that share only a corner, as `[di, dj, k]` |

A tile of the lattice is `[i, j, k]`: whole numbers `i` and `j` for the cell and `k` for the prototile, counted from 0. Its polygon is the polygon of prototile `k` shifted by `i*u + j*v`; its center is shifted the same way. The neighbor `[di, dj, k]` of a tile in cell `(i, j)` is the tile `[i + di, j + dj, k]`.

Neighbor lists agree in both directions: if prototile `a` lists `[di, dj, b]`, prototile `b` lists `[-di, -dj, a]`.

### Explicit lattice

A finite list of tiles of any shape.

| field | required | content |
|---|---|---|
| `type` | yes | `"explicit"` |
| `tiles` | yes | tiles, each with a `polygon` (ring), a `center` (point inside it) and optionally an `id` for display |
| `edges` | yes | pairs of tile indexes that share an edge |
| `corner_edges` | no | pairs of tile indexes that share only a corner |

A tile of an explicit lattice is its index in `tiles`, counted from 0.

## Regions

| field | required | content |
|---|---|---|
| `id` | yes | text, unique among regions |
| `name` | no | text to show |
| `tiles` | no | number of tiles the region is meant to have, a whole number of 0 or more |
| `group` | no | the `id` of one group |
| `properties` | no | object with data of the region |
| `ext` | no | [data of programs](#extensions) |

## Groups

A region belongs to at most one group. Groups are not nested.

| field | required | content |
|---|---|---|
| `id` | yes | text, unique among groups; it does not change |
| `name` | no | text to show; it may be edited |
| `contiguous` | no | `true` (default): the tiles of the group should form one block; `false`: the group only names and describes its regions |
| `properties` | no | object with data of the group |
| `ext` | no | [data of programs](#extensions) |

## Assignment

Each entry is `[tile, region id]`: the region holds the tile. A tile appears at most once. The number of entries of a region may differ from its `tiles`.

## Relations

Pairs of regions that should touch: `a` and `b` are region ids, and `weight` is a number from 0 to 1 (1 if absent) that says how much the pair matters.

## References

Layers in the coordinates of the lattice, drawn behind the tiles to compare the map with. A reference has an `id`, optionally a `name`, and either:

- `shapes`: a list of items with `polygons` and the `region` or `group` they outline. `polygons` is a list of polygons, each a list of rings: the outer ring, then the holes.
- `href`: a GeoJSON file in the same coordinates, as a URL or a path relative to the document file. A feature names its region in `id` or `properties.region`. A relative path cannot be followed for a document that is not a file.

## Pieces

Tiles that are connected through shared edges form one piece. Each region, and each group with `contiguous` true, is judged separately: it may be in as many pieces as its outline in the references has separate parts, or in one piece without an outline. The outline of a group is its own shapes, else the shapes of its regions; outlines that touch form one part.

## Validity

A reader rejects an **invalid** document. A **valid** document may still be unfinished or have flaws; an editor shows these to its user.

| invalid: a reader rejects it | valid: an editor reports it |
|---|---|
| wrong `format`, unknown major version, or `version` not written as `"major.minor"` | a region with more or fewer tiles than `tiles` |
| a required field missing, or a field of the wrong type | a region or group in too many pieces |
| two regions or two groups with the same `id` | related regions that do not touch |
| `assignment`, `relations` or a reference shape naming an unknown region, or a region naming an unknown group | holes or gaps in the map |
| a tile holding two regions | a region with no tiles placed |
| a tile reference that is not a whole number, or does not exist in an explicit lattice | |
| neighbor lists that disagree (A lists B, B does not list A) | |

A prototile index `k` that does not exist, a `basis` of dependent vectors and a polygon without an area are values of the wrong type.

A reader that cannot parse the `crs` warns and ignores it.

## Versions and unknown fields

A reader rejects an unknown major version. It accepts a newer minor version and ignores fields it does not know.

An editor changes the document it read: it writes back the version it read, and keeps the `crs` and every field and `ext` entry that it does not know. A program that loads a document into its own model may drop what it does not use.

## Extensions

`ext` holds data that the format does not define, as one object per program, for example view settings or an edit history in `ext["my-editor"]`. It may appear on the document, a region and a group.

## Example

Two regions on a lattice of unit squares. `north` is meant to have two tiles and has both, `south` has one of two.

```json
{
  "format": "tilegram",
  "version": "1.0",
  "title": "Two regions",
  "lattice": {
    "type": "periodic",
    "basis": [[1, 0], [0, 1]],
    "prototiles": [
      {
        "polygon": [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]],
        "center": [0.5, 0.5],
        "neighbors": [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]],
        "corner_neighbors": [[1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0]]
      }
    ]
  },
  "groups": [{"id": "all", "name": "All regions"}],
  "regions": [
    {"id": "north", "name": "North", "tiles": 2, "group": "all", "properties": {"population": 21}},
    {"id": "south", "name": "South", "tiles": 2, "group": "all", "properties": {"population": 18}}
  ],
  "relations": [{"a": "north", "b": "south"}],
  "assignment": [
    [[0, 1, 0], "north"],
    [[1, 1, 0], "north"],
    [[0, 0, 0], "south"]
  ]
}
```

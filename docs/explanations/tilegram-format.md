# Tilegram Format 1.0

A tilegram document describes a tile map: a lattice of tiles, a set of regions, and which tiles each region holds. One program (a producer) writes it, an editor displays and changes it, and programs read it back. This page and the JSON Schema define the format.

- JSON Schema (draft 2020-12): [tilegram.schema.json](../schema/tilegram.schema.json), id `urn:tilegram:schema:1`.
- The file is JSON in UTF-8. The usual name ends in `.tilegram.json`.

The document holds the layout (lattice, assignment, number of tiles per region) and the data (names, groups, properties). How the map is drawn (colors, symbol shapes and sizes, labels) is chosen by whoever draws it and is not part of the format.

## Coordinates

In a periodic or explicit lattice, coordinates are planar numbers in the units of `crs`, x pointing east and y pointing north. With a geographic `crs` they are longitude and latitude in degrees. Without a `crs` the plane has no coordinate system. The coordinates of a [sphere lattice](#sphere-lattice) are longitude and latitude in degrees.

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
| `crs` | no | coordinate system, as WKT or an authority code such as `"EPSG:5070"`; `null` is the same as absent. With a sphere lattice it is geographic, and absent means longitude and latitude on WGS 84 |
| `title` | no | text |
| `producer` | no | object that describes the program that wrote the document, with the optional texts `name` and `version` |
| `ext` | no | [data of programs](#extensions) |

## Lattice

A lattice is `periodic`, `explicit` or `sphere`.

### Periodic lattice

An infinite lattice that repeats a few tile shapes, the **prototiles**, along two vectors.

| field | required | content |
|---|---|---|
| `type` | yes | `"periodic"` |
| `basis` | yes | the two independent vectors `u` and `v` |
| `prototiles` | yes | one or more prototiles |
| `canvas` | no | the tiles of the map, see [Canvas](#canvas) |

A prototile has:

| field | required | content |
|---|---|---|
| `polygon` | yes | ring of the tile of cell `(0, 0)` |
| `center` | yes | a point inside the tile, for labels and scaling; writers normally use the centroid, readers use it as given |
| `neighbors` | yes | the tiles that share an edge, as `[di, dj, k]` |
| `corner_neighbors` | no | the tiles that share only a corner, as `[di, dj, k]` |

A tile of the lattice is `[i, j, k]`: whole numbers `i` and `j` for the cell and `k` for the prototile, counted from 0. Its polygon is the polygon of prototile `k` shifted by `i*u + j*v`; its center is shifted the same way. The neighbor `[di, dj, k]` of a tile in cell `(i, j)` is the tile `[i + di, j + dj, k]`.

Neighbor lists agree in both directions: if prototile `a` lists `[di, dj, b]`, prototile `b` lists `[-di, -dj, a]`.

#### Canvas

A periodic lattice has no end. `canvas` lists the tiles that the map of the producer consists of, the assigned and the empty ones, as runs `[j, k, first, last]`: the tiles `[i, j, k]` with `first <= i <= last`. A run ends where it starts or later.

A reader shows the tiles of the canvas and the assigned tiles, and without a canvas the assigned tiles only. An assigned tile need not be in the canvas; it belongs to it, and a writer may add it. The canvas does not limit which tiles may be assigned.

### Explicit lattice

A finite list of tiles of any shape.

| field | required | content |
|---|---|---|
| `type` | yes | `"explicit"` |
| `tiles` | yes | tiles, each with a `polygon` (ring), a `center` (point inside it) and optionally an `id` for display |
| `edges` | yes | pairs of tile indexes that share an edge |
| `corner_edges` | no | pairs of tile indexes that share only a corner |

A tile of an explicit lattice is its index in `tiles`, counted from 0.

### Sphere lattice

A finite list of tiles on the globe. The document holds no flat layout: a reader chooses the projection or shows a globe.

| field | required | content |
|---|---|---|
| `type` | yes | `"sphere"` |
| `tiles` | yes | tiles, each with a `center`, `corners` and optionally an `id` for display |
| `edges` | yes | pairs of tile indexes that share an edge |
| `corner_edges` | no | pairs of tile indexes that share only a corner |

A tile of a sphere lattice is its index in `tiles`, counted from 0. The tiles need not cover the sphere.

- **Values.** `center` and each of `corners` are `[longitude, latitude]` in degrees. Writers use longitudes in (-180, 180] and write 0 for a point on a pole; readers accept -180 to 180. The longitudes of a tile are not unwrapped or split.
- **Edges.** An edge is the great circle arc, shorter than 180 degrees, between consecutive corners on a sphere with these coordinates, including the arc from the last corner to the first. The first corner is not repeated.
- **Winding.** Writers order the corners counterclockwise seen from outside the sphere. Readers accept either direction.
- **Poles and longitude 180.** A tile may surround a pole or cross longitude 180; the file has no special form for either.
- **Corners.** A tile has 3 corners or more.

A reader that cannot project can use the regions, the assignment and the neighbor pairs. To draw the tiles as a flat picture in longitude and latitude it has to add points along the great circle arcs (or accept straight segments, which differ little for small tiles), shift the longitude of each corner to within 180 degrees of that of the tile's center, close a ring that winds once around a pole along the pole line, and cut the result at longitude 180.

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

Layers in the coordinates of the lattice, drawn behind the tiles to compare the map with. A reference has an `id`, optionally a `name`, and the layer as `shapes`, `href` or both.

With a sphere lattice a layer is in longitude and latitude as in GeoJSON (RFC 7946), also in an `href` file: edges are straight in longitude and latitude (not great circles), and polygons are cut at longitude 180 and closed along a pole.

- `shapes`: a list of items with `polygons` and the `region` or `group` they outline. `polygons` is a list of polygons, each a list of rings: the outer ring, then the holes.
- `href`: a GeoJSON file in the same coordinates, as a URL or a path relative to the document file. A feature names its region in `id` or `properties.region`. A relative path cannot be followed for a document that is not a file.

## Adjacency and shape of the map

- The neighbor lists (`neighbors`, `edges`) define which tiles are adjacent. Readers do not derive adjacency from the polygons.
- Two regions touch when they hold tiles that share an edge.
- A hole is a group of unassigned tiles, connected through shared edges, with no way out through other unassigned tiles. A sphere has no outside: in a sphere lattice every such group except the largest is a hole.
- The format does not say how many separate pieces a region or group may have. Each program decides what to report. The outlines in `references` are only a background.

## Editing

- Removing a region removes its assignment entries, the relations that name it and the reference shapes that name it.
- Region and group ids do not change.
- The order of the lists has no meaning, except `tiles` of an explicit or a sphere lattice, whose indexes identify the tiles, and `prototiles`, whose indexes are the `k` of a tile.

## Validity

A reader rejects an **invalid** document. A **valid** document may still be unfinished or have flaws; an editor shows these to its user.

| invalid: a reader rejects it | valid: an editor reports it |
|---|---|
| wrong `format`, unknown major version, or `version` not written as `"major.minor"` | a region with more or fewer tiles than `tiles` |
| a required field missing, or a field of the wrong type | a region or group in separate pieces |
| two regions or two groups with the same `id` | related regions that do not touch |
| `assignment`, `relations` or a reference shape naming an unknown region; a region or reference shape naming an unknown group | holes in the map |
| a tile listed twice in `assignment` | a region with no tiles placed |
| a tile reference or edge pair that does not exist in the lattice, or a tile paired with itself in `edges` or `corner_edges` | |
| `neighbors` or `corner_neighbors` that disagree (A lists B, B does not list A) | |

Values of the wrong type include:

- a tile reference that does not have the form of the lattice type, or is not made of whole numbers (`7.0` is a whole number);
- a polygon without an area: its area is at most 1e-9 times the square of the longer side of its bounding box, or its ring crosses itself;
- a `basis` of dependent vectors: the absolute value of its determinant is at most 1e-9 times the product of the two vector lengths.

In a sphere lattice it is also invalid to have:

- a longitude outside -180 to 180, a latitude outside -90 to 90, or fewer than 3 corners;
- a corner 90 degrees or more from the center of its tile;
- a ring that, in the gnomonic projection centered on the center of the tile (where great circles are straight lines), crosses itself, has no area, or does not contain the center.

A reader does not check that tiles do not overlap or that the neighbor pairs match the geometry.

A program may refuse a valid document for its own reasons, such as its size or something it cannot represent. It does not call such a document invalid.

A reader that cannot parse the `crs` warns and ignores it, as it does with a `crs` of a sphere lattice that is not geographic.

## Versions and unknown fields

A reader rejects an unknown major version. It accepts a newer minor version and ignores fields it does not know. A minor version only adds optional fields; a new lattice type needs a new major version.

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

### On the sphere

Three tiles of a sphere lattice that touch each other, the second centered on the north pole:

```json
{
  "format": "tilegram",
  "version": "1.0",
  "crs": "EPSG:4326",
  "lattice": {
    "type": "sphere",
    "tiles": [
      {"center": [0, 26.5651],
       "corners": [[-36, 10.8123], [0, -10.8123], [36, 10.8123], [36, 52.6226], [-36, 52.6226]]},
      {"center": [0, 90],
       "corners": [[-108, 52.6226], [-36, 52.6226], [36, 52.6226], [108, 52.6226], [180, 52.6226]]},
      {"center": [-72, 26.5651],
       "corners": [[-108, 10.8123], [-72, -10.8123], [-36, 10.8123], [-36, 52.6226], [-108, 52.6226]]}
    ],
    "edges": [[0, 1], [0, 2], [1, 2]]
  },
  "regions": [{"id": "a", "tiles": 2}, {"id": "b", "tiles": 1}],
  "relations": [{"a": "a", "b": "b"}],
  "assignment": [[0, "a"], [1, "a"], [2, "b"]]
}
```

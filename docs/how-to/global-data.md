# Cartograms for Global Data

Cartograms are computed from areas in a plane or on a sphere. For the areas of a result to be correct on the earth,
that plane has to be equal-area. The argument `projection=` of the cartogram functions takes care of this.

## The `projection` argument

`create_flow_cartogram`, `create_voronoi_cartogram`, `create_noncontiguous_cartogram`, `partition_geometries`,
`generate_dot_density`, `compact_coverage`, `create_symbol_cartogram` and `create_layout` accept `projection=`:

| `projection` | Where the cartogram is computed |
|---|---|
| `"auto"` (default) | see below |
| an equal-area coordinate system | in that projection |
| `"sphere"` | on the sphere |
| `None` | on the coordinates as given |

With `"auto"`:

- data without a coordinate system, and data in a projection that is equal-area over the data, is computed as given;
- other data that fits in a circle of radius 80 degrees on the earth (a country, a continent) is projected to a Lambert
  azimuthal equal-area projection centered on it;
- larger data uses the sphere, except for a layout that is computed on the sphere only when asked for: the tile layout
  of a symbol cartogram uses the Equal Earth projection, with a warning, and the sphere with `projection="sphere"`.

The choice depends on the data alone. Where it is not the coordinates as given, a warning says what was chosen. If the
sphere method does not support an argument or option of the call, the call raises an error that names it: leave it out,
or choose the coordinates with `projection=`.

The results are in the coordinate system of the input, and the `projection` attribute of a result (for the dataframes
of `partition_geometries` and `generate_dot_density`, `attrs["projection"]`) records what was used: a coordinate
system, `"sphere"` or `None`.

A result computed on the sphere and returned in a projection has points added along edges whose straight segment in the
projection is far from the shortest path, as near the far pole of a conic projection. A region around the point
opposite the center of an azimuthal projection, away from the poles, has no polygon there and gives a warning.

```python
from carto_flow.data import load_world
from carto_flow.flow_cartogram import create_flow_cartogram

africa = load_world().query("continent == 'Africa'")  # longitude and latitude

cartogram = create_flow_cartogram(africa, "pop_est")
result = cartogram.to_geodataframe()  # longitude and latitude
print(cartogram.projection.name)
```

Options that are distances or areas, such as buffers and tolerances, are in the units of the projection of the
computation: meters, if the data was projected.

## Plots and animations

The plot functions and the animations of the cartogram, Voronoi cell and geometry-keyframe kind draw in an equal-area
projection by default, so that the areas on screen are proportional: the projection of the computation, or Equal Earth
for a result computed on the sphere. Their `projection=` argument takes any other coordinate system, or `None` for the
coordinate system of the input; areas in a view that is not equal-area are not proportional. The `projection` of a plot
result is the coordinate system of its axes, for drawing other data on them. Plots of grids, density and velocity fields,
displacements and topology draw the coordinates of the computation.

The animations interpolate in the coordinates of the computation and convert each frame as it is drawn, so that shapes
are cut at the edge of the map and at the horizon as in the plots.

`projection=orthographic(center)` draws a map as a globe, cut off at the horizon (see
[Draw Cartograms on a Globe](globe-views.md#plot-functions-on-a-globe)).

## Choose an equal-area projection

[`equal_area_crs`][carto_flow.geo_utils.equal_area_crs] returns two projections on the WGS 84 ellipsoid:

| `kind` | Projection | Use for |
|---|---|---|
| `"cylindrical"` | Lambert cylindrical equal-area | the whole earth |
| `"laea"` | Lambert azimuthal equal-area, centered on `lon_0`, `lat_0` | a continent or a country |

Instead of `lon_0` and `lat_0`, `equal_area_crs("laea", data=gdf)` takes the data and centers the projection on it.

Other equal-area projections work too, for example Albers, Equal Earth (`EPSG:8857`) and sinusoidal. PROJ computes
Mollweide, Eckert IV and Hammer on a sphere even for data on an ellipsoid; with WGS 84 data their areas are off by up
to about 0.7 %.

A projection that is not equal-area (Web Mercator, Robinson, longitude and latitude used as x and y) gives areas that
are wrong on the earth. The cartogram functions that validate their input warn about this;
[`area_distortion`][carto_flow.geo_utils.area_distortion] measures it.

## Check the areas

[`check_geodesic_areas`][carto_flow.geo_utils.check_geodesic_areas] compares the areas of a result on the earth with
target areas:

```python
from carto_flow.geo_utils import check_geodesic_areas, geodesic_area

# Target of each country: its share of the population times the total area
share = africa["pop_est"] / africa["pop_est"].sum()
check = check_geodesic_areas(result, share * geodesic_area(africa).sum())
print(check.mean_error_pct, check.max_error_pct)
```

The errors are those of the cartogram itself plus the error of the conversion, which is small.

A computation with `projection=None` in a chosen projection can be converted with
[`to_lonlat`][carto_flow.geo_utils.to_lonlat]. It adds vertices along each edge in the plane before the conversion
(`densify`, 25 km by default), because a straight edge in a projection is a curve on the earth. An edge between two
vertices on the same pole runs along the pole, also where the projection draws the pole as an arc. Do not add vertices
in longitude and latitude instead: an edge that crosses the antimeridian would go the long way around the earth.

## Continue from a result

`create_voronoi_cartogram`, `create_symbol_cartogram`, `create_layout` and `compact_coverage` take a cartogram result,
or a `CartogramWorkflow`, in place of a GeoDataFrame. It stands for the table of its `to_geodataframe()`:

```python
flow = create_flow_cartogram(world, "pop_est", projection="sphere")
cells = create_voronoi_cartogram(flow)  # on the sphere, from the edges of the flow cartogram
```

With `projection="auto"` the call continues in the coordinates that the result was computed in (its `projection`
attribute). With any other `projection` it starts from the polygons of the table.

## The whole earth

On the sphere, regions on both sides of longitude 180 are neighbors and regions move across the poles. With `"auto"`,
data of the whole earth uses it:

```python
world = load_world()
cartogram = create_flow_cartogram(world, "pop_est")  # cartogram.projection == "sphere"
```

- The flow cartogram is described in [Flow Cartogram on the Sphere](../explanations/flow-cartogram-sphere.md).
- The noncontiguous cartogram, partitions and dot density maps change each region by itself, in a Lambert azimuthal
  equal-area projection centered on the region. A region split at longitude 180 is scaled, partitioned or sampled as
  one piece. Each region must cover less than half of the earth; a larger one, such as an ocean, raises a `ValueError`
  that names it. `landmarks=` of the noncontiguous cartogram are scaled in the projection of their region.
- Compaction compacts each landmass in its own projection, one after the other, with the coasts of the others as fixed
  obstacles, so that landmasses do not move onto each other. Touching regions that together cover more than half of the
  earth raise a `ValueError`; compact them in a plane, after `to_crs(equal_area_crs())`.
- Voronoi cells are computed on the sphere (see the `projection` argument of
  [`create_voronoi_cartogram`][carto_flow.voronoi_cartogram.api.create_voronoi_cartogram] for what it supports).
- Voronoi and symbol cartograms take `landmarks=`: each region and its cell or symbol are mapped in equal-area
  projections centered on them. The landmarks of a region that covers more than half of the earth stay where they are.

See [Draw Cartograms on a Globe](globe-views.md) to show the results.

## Long edges in longitude and latitude

With a computation on the sphere, an edge of longitude and latitude input that is longer than 1 degree is read as the
shortest path between its end points; this includes the edges of a boundary polygon given to the Voronoi cartogram. A projected computation of longitude and latitude input reads an edge as a straight
line in its projection. In the equal-area projection that `projection="auto"` chooses for regional data, this is close to
the shortest path, so segment such data there too.

The computation draws straight segments between the points it reads. Where two edges, of one polygon or of two, would
cross as such segments although they do not meet in the input, as in a part only meters wide near a pole, points are
added along the lines that the edges mean until they do not. A computation on the sphere raises a `ValueError` for the
rows where the edges of one region still cross with points about 100 m apart. Borders of neighbors that do not have the
same points can cross as shortest paths; these give a `UserWarning`.

GeoJSON data and hand-drawn or simplified maps often mean straight lines in longitude and latitude instead. A border
drawn as one edge along the 49th parallel, from 123 to 95 degrees west, is read as passing north of the parallel, by
almost 1 degree at its middle. Segment such data before the call:

```python
from carto_flow.geo_utils import densify_coverage

gdf = densify_coverage(gdf, 0.25)  # degrees for longitude and latitude
```

The added points count as input points and stay in the output.
[`densify_coverage`][carto_flow.geo_utils.densify_coverage] gives the two neighbors of a border the same points.
`GeoSeries.segmentize` does not always do so, which can open slivers between them.

Input that reaches a pole which its projection puts at infinity, as the south pole in a north polar stereographic or a
Mercator projection, raises a `ValueError`: the edges to the pole cannot be followed. Pass the data in longitude and
latitude instead.

## Polygons at the antimeridian

With `split=True` (the default), a polygon that crosses longitude 180 on the earth is cut there and becomes a `MultiPolygon` with
longitudes in [-180, 180]. This form plots correctly on a flat map and is the form that GeoJSON requires. With
`split=False` each polygon stays in one piece and its longitudes continue beyond 180, which suits a globe view.

## Reproject to a map with another central meridian

`to_crs` moves vertices and does not cut polygons. On a map whose edge is not at longitude 180, such as a map centered
on the Pacific, a polygon that crosses the edge becomes a band across the whole map, with a wrong area. The cartogram
functions read such a polygon as given. Use [`reproject`][carto_flow.geo_utils.reproject], which cuts the polygons at
the edge of the new map:

```python
from carto_flow.geo_utils import reproject

pacific = reproject(world, "+proj=eqearth +lon_0=150")
```

The central meridian is read from the coordinate system. Parts that the edge of the old map had cut apart are joined.
`reproject` applies to longitude and latitude and to maps whose edge is a line of longitude (cylindrical,
pseudocylindrical and conic projections); for azimuthal, oblique, transverse and polar projections use `to_crs`.

Its input must not be torn either: in longitude and latitude a polygon that crosses longitude 180 must be split there.
Reproject the original data, not the result of `to_crs`.

A geometry that is cut or joined has other vertices than before: points where edges cross the edge of the map, points
along a curved edge of the map or a pole, and possibly another order of parts and vertices. All other geometries have
the vertices of `to_crs`, one for one. An animation between the two can interpolate only the latter vertex by vertex.

Results that the cartogram functions return in the coordinate system of the input are cut in the same way.

On the sphere, the parts of a region on the two sides of the edge of the input map are read as one, as at longitude
180, and so is a border that two regions share there. This holds for vertices within 1 m of the edge, so data cut by
other means with a wider gap stays in separate parts. An edge with both ends on the edge of the map is read as running
along it. [`to_lonlat`][carto_flow.geo_utils.to_lonlat] joins the parts in the same way.

## Limits

These apply to planar computations of the whole earth:

- **The result must stay inside the projection.** A cartogram can move vertices, and place symbols, beyond the outline
  of the map, where there is no place on the earth. The cartogram function then warns, and converting the result to
  another coordinate system raises a `ValueError` that names the regions. Where the method has one,
  `projection="sphere"` avoids the outline altogether. Tile layouts place their tiles inside the outline; only symbols
  drawn larger than their tile can reach beyond it.
- **The antimeridian is not one line.** The west and east edges of a world map are unrelated map edges: regions on
  opposite edges are not neighbors, and a contiguous cartogram moves the two sides of longitude 180 independently, so
  that they no longer meet after the conversion.
- **A projection cuts the earth along the meridian `lon_0 + 180`.** Input must not be torn there, see below.

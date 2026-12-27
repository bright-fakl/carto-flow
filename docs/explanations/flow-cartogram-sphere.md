# Flow Cartogram on the Sphere

On a flat map, the west and east edges are unrelated: regions on opposite sides of longitude 180 are not neighbors, and a
contiguous cartogram moves the two sides independently. The poles are lines or points on the edge of the map, and a
region on a pole cannot leave it. `projection="sphere"` computes the flow cartogram on the whole earth instead. The
default `projection="auto"` does this for data that does not fit in a circle of radius 80 degrees (see
[Cartograms for Global Data](../how-to/global-data.md#the-projection-argument)).

```python
from carto_flow.data import load_world
from carto_flow.flow_cartogram import MorphOptions, create_flow_cartogram

world = load_world()  # longitude and latitude
cartogram = create_flow_cartogram(world, "pop_est", projection="sphere", options=MorphOptions(grid=512))
result = cartogram.to_geodataframe()  # in the input system, split at longitude 180
```

## Borders and edges

The regions are read as points on the sphere and borders between them. Points at the same place are one point, so a
border between neighbors is moved once. No input point is moved or removed, except those of cuts: polygons that are cut
at longitude 180 or along a pole line, in longitude and latitude data, are joined, and the output is cut again.

**An edge is the shortest path between its two points.** An edge between two points at 60 degrees north, 40 degrees of
longitude apart, passes north of the parallel. To follow a parallel, or any other line that is not a great circle, the
input needs points along it, for example from
[`densify_coverage`][carto_flow.geo_utils.densify_coverage]. Two neighbors that do not share the same corners, such as rows of
boxes of different widths, need such points too: without them a gap can open between the regions. Points are added on reading so that the shape is kept:

- longitude and latitude edges longer than 1 degree get points along their shortest path;
- projected input gets a point every 25 km along its straight edges, converted with
  [`to_lonlat`][carto_flow.geo_utils.to_lonlat].

A region's area is the area inside its borders, and it is followed from step to step, so that a region that grows over a
pole, or over more than half the sphere, keeps its area. A region that has folded over has a negative area and a density
of zero.

## Coordinates

The geometries of the computation (`to_geodataframe` converts them back) are in a Lambert cylindrical equal-area plane
with `x = R * longitude` and `y = R * sin(authalic latitude)`, where `R` is the radius of the sphere with the area of the
WGS 84 ellipsoid.

In the plane, `x` is not wrapped: a region keeps its `x` while it moves across longitude 180. A region around a pole is
closed along the line of that pole (`y = ±R`). A region whose hole goes around a pole is the band between its exterior
and the hole. A region that encloses both poles, such as a lune between two meridians once the poles have moved off its
corners, is the band of the whole earth (`y` from `-R` to `R`, one turn of `x`) with the rest of the earth as a hole.
The band starts at longitude 180 if no ring of the region crosses it.

[`plot_globe`](../how-to/globe-views.md) draws the result on a globe. `plot` and the geometry animations draw in Equal Earth by default and take `projection=`; the animations of the density and velocity fields use the plane. `plot` and the geometry animations cut the regions at longitude 180 and draw every edge along the shortest path.

## Results and exports

A result keeps the points and borders of the computation. The next step of a workflow, animations and saved files use them, and polygons are built when they are asked for. All states of a run, and all runs on one input, have the same points; `validity="repair-crossings"` adds points to them.

`to_geodataframe`, `to_geojson` and `get_geometry` return the coordinate system of the input. An edge of the cartogram is the shortest path between its two points, and an edge of an exported polygon is a straight line in longitude and latitude. The export has the points of the computation, those of the cuts at longitude 180 and at the poles, and points along the shortest paths where straight edges would cross although the paths do not. `line_tolerance` (meters) adds points where the straight line is farther than this from the shortest path:

```python
result.to_geodataframe(line_tolerance=1000)
```

The points of `line_tolerance` are chosen once for all states of a result, so these keep equal numbers of them. The points against crossings are chosen for each state, so two states can export different numbers of vertices.

Exported polygons are valid. A region whose outlines cross on the sphere (`Cartogram.invalid_regions`) covers the area inside them, also where two of its parts overlap; where regions cross each other on the sphere, the exported polygons overlap. For input in a projected coordinate system, points are also added where straight edges in that projection would cross. A `UserWarning` is raised when the area of an exported region differs from the computed one by more than 1 %. Errors and densities always refer to the computed cartogram.

Exported polygons are not meant as keyframes of an animation: their points at the cuts differ between states. Pass the cartograms or the workflow to the animation, which moves each point along the sphere and closes regions along a pole in each frame.

## The flow

- **The grid** is a longitude-latitude grid of the whole earth. `grid` is the number of cells around the equator, which
  must be even, or `(nx, ny)`; the default of 256 gives 256 x 128 cells, square at the equator. There is no margin, and
  the margin and squareness of a `GridSpec` do not apply.
- **The density** of each region is its value divided by its area on the earth. The cells are filled from the borders,
  with each cell weighted by the share that the region covers. A region around a pole covers the cells up to that pole.
- **The velocity** is the gradient of the solution of the Poisson equation with the Laplace-Beltrami operator of the
  sphere, solved by finite volumes: a Fourier transform in longitude and one tridiagonal system per wavenumber. The poles
  are points without a boundary condition. Next to a pole, the gradient uses the cells on the opposite meridian, so the
  velocity is the same from every side of the pole.
- **Vertices move on the sphere.** Each step moves a vertex along the velocity in three dimensions and puts it back on
  the sphere, so vertices cross longitude 180 and the poles. A region on a pole, such as Antarctica, can leave it, and
  another region then takes its place. The size of a step follows the largest speed on the sphere.
- **Pre-scaling** (`component_scaling="prescale"`) scales every group of touching regions, also across longitude 180,
  toward its target area before the first step. A group is scaled about its center in the Lambert azimuthal equal-area
  projection centered on the group: a point at angle `t` from the center moves along its great circle to the angle
  `t'` with `sin(t'/2) = f sin(t/2)`, which multiplies every area by `f**2`. The center is the area-weighted centroid
  direction of the group. A group that has to shrink is scaled fully; a group that has to grow stops before it overlaps
  another group or reaches the antipode of its center. A group whose values are all zero and the groups of a map that
  covers the whole earth are not scaled. A group that has to shrink and contains the antipode of its center, or has no
  center, raises an error; a growing one is left as it is. `component_scaling="prescale-exact"` scales every group to
  its target area and raises an error when groups then overlap. Landmarks move with their group, and so do displacement
  coordinates with `prescale_coords=True`.
- **Component scaling** (`component_scaling="flow"`) grows and shrinks the landmasses as whole shapes during the morph,
  and moves landmasses to make room for those that grow. The center of a landmass is the area-weighted centroid direction of its polygons. A landmass
  grows along the great circles through its center, equally in all directions, so that its area changes at the wanted
  rate, and it moves by a rotation of the sphere. See
  [Scaling of Separate Landmasses](flow-cartogram-component-scaling.md).
- **The result does not depend on where the poles are.** Rotating the input on the sphere, computing the cartogram and
  rotating it back gives the same borders within a fraction of a grid cell.

## Input

A polygon must not have an edge that spans more than 180 degrees of longitude, except along a pole. Split polygons at
longitude 180, and close a polygon around a pole along longitude ±180 and the pole, as Natural Earth data does for
Antarctica. [`to_lonlat`][carto_flow.geo_utils.to_lonlat] does both for projected coordinates with straight edges inside
their map. Projected input that `to_crs` has torn at the edge of a map is rejected, see
[Projected input](../how-to/global-data.md#projected-input).
Longitudes that continue beyond ±180 are accepted.

## Self-intersections

`validity="repair-crossings"` tests the borders for edges that cross on the sphere and splits them, as in the plane (see
[Output Validity](flow-cartogram-validity.md)). The added vertices are vertices of the output. `lift_geometries` and
`lift_coordinates` take the computed geometries of the input or of a snapshot of the run. The polygons of `align_vertices`
close a ring along a pole with vertices of their own, so a region that goes around a pole in one result and not in
another has different numbers of vertices in them; pass the cartograms to the animation instead.

## Landmarks

Landmarks (`landmarks=`, named GeoDataFrames of points, lines and polygons with a coordinate system) are carried by the flow
as in the plane. Every vertex of a point or line moves on its own on the sphere by the velocity at its position, as the
vertices of the regions do, so landmarks pass the poles and longitude 180 and a landmark outside every region moves with
the field around it. A polygon moves like a region: its points move on the sphere, it is closed along a pole when it goes around one, and
split at the antimeridian in the output. The output edges of landmarks are straight in the plane, and an edge of a landmark may
not span more than 180 degrees of longitude, so split a line at longitude 180. Densify a line that passes within a few
degrees of a pole: an edge between two vertices at different longitudes there winds around the pole in the plane.

`get_landmarks` returns the coordinate system of the input. In longitude and latitude, a point has a longitude in (-180, 180], a line is cut where it
crosses longitude 180 into the parts of a `MultiLineString`, and a polygon is split like a region. Lines are densified like region edges. A vertex that lies on
a pole has the velocity of the pole and leaves it in the direction of that velocity. The area scaling of the flow is not
computed, so `get_landmarks(uniform=True)` and `landmark_probes` raise an error.

## Displacement coordinates

`coords` (`displacement_coords=` of `create_flow_cartogram`) takes coordinates in the system of the input in the three
formats of the plane: points `(n, 2)`, a grid
`(X, Y)` of two arrays of the same shape (a meshgrid), or a mesh `(m, n, 2)`. Every point moves like a landmark point.
`get_coords()` returns the moved points in the same system, format and shape. In longitude and latitude, points have
longitude in (-180, 180], and the grid and mesh formats are not wrapped: their longitudes continue from the input, so a
mesh that spans longitude 180 stays connected, and the values may exceed +-180. The result has no displacement accessor, in the plane
either: the displacement of a point is the difference of the returned and the given position. On the sphere, take it as
the geodesic offset in meters (for example `pyproj.Geod(ellps="WGS84").inv`) or as east and north components; a
difference of longitudes is not a distance, and is distorted toward the poles. `get_coords(uniform=True)` and probes
are not supported.

## Not supported

`projection="sphere"` raises an error for a ladder of grids (`grid="auto"`, `LadderSpec`, `morph_multiresolution`), a
`Grid` object, a grid margin or squareness, an odd number of cells around the equator, `Dx`/`Dy`, `anisotropy`,
`density_mod`, `validity="repair-quadtree"`, `landmark_probes`, `density_rasterization="center"` and `get_landmarks(uniform=True)` /
`get_coords(uniform=True)`. With `"auto"`, the grid and option cases raise the same error for data that `"auto"` computes on
the sphere. The projection is set when a `CartogramWorkflow` is created and cannot change between passes; a workflow that
computes on the sphere raises an error for an option or a ladder that the sphere does not support.

A region that starts or stops going around a pole gains or loses the three vertices of its closure along the pole, and
one that starts or stops enclosing both poles gains or loses the band, so snapshots before and after differ in vertices;
animate them with `interpolation="nearest"`. The density and velocity
fields that `save_internals` keeps are on the longitude-latitude grid (`x = R * longitude`, `y = R * latitude`), and the
velocity is given as its east and north components.

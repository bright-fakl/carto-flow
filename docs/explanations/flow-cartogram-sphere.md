# Flow Cartogram on the Sphere

On a flat map, the west and east edges are unrelated: regions on opposite sides of longitude 180 are not neighbors, and a
contiguous cartogram moves the two sides independently. The poles are lines or points on the edge of the map, and a
region on a pole cannot leave it. `MorphOptions(domain="sphere")` computes the flow cartogram on the whole earth instead.

```python
from carto_flow.data import load_world
from carto_flow.flow_cartogram import MorphOptions, create_flow_cartogram

world = load_world()  # longitude and latitude
cartogram = create_flow_cartogram(world, "pop_est", options=MorphOptions(domain="sphere", grid=512))
result = cartogram.to_geodataframe()  # longitude and latitude, split at longitude 180
```

## Coordinates

The input, in longitude and latitude or in any projection, is converted to a Lambert cylindrical equal-area plane with
`x = R * longitude` and `y = R * sin(authalic latitude)`, where `R` is the radius of the sphere with the area of the WGS 84
ellipsoid. An area in this plane is the area on the earth. The errors that the cartogram reports are therefore errors of
areas on the earth.

In the plane, `x` is not wrapped: a region keeps its `x` while it moves across longitude 180. A region around a pole is
closed along the line of that pole (`y = ±R`). A region whose hole goes around a pole is the band between its exterior
and the hole. A region that encloses both poles, such as a lune between two meridians once the poles have moved off its
corners, is the band of the whole earth (`y` from `-R` to `R`, one turn of `x`) with the rest of the earth as a hole.
The band starts at longitude 180 if no ring of the region crosses it.

[`plot_globe`](../how-to/globe-views.md) draws the result on a globe. `to_geodataframe` and `to_geojson` return longitude
and latitude. `get_geometry`, `plot` and the animations use the plane.

## The flow

- **The grid** is a longitude-latitude grid of the whole earth. `grid` is the number of cells around the equator, which
  must be even, or `(nx, ny)`; the default of 256 gives 256 x 128 cells, square at the equator. There is no margin, and
  the margin and squareness of a `GridSpec` do not apply.
- **The density** of each region is its value divided by its area on the earth. A region around a pole covers the cells
  up to that pole.
- **The velocity** is the gradient of the solution of the Poisson equation with the Laplace-Beltrami operator of the
  sphere, solved by finite volumes: a Fourier transform in longitude and one tridiagonal system per wavenumber. The poles
  are points without a boundary condition. Next to a pole, the gradient uses the cells on the opposite meridian, so the
  velocity is the same from every side of the pole.
- **Vertices move on the sphere.** Each step moves a vertex along the velocity in three dimensions and puts it back on
  the sphere, so vertices cross longitude 180 and the poles. A region on a pole, such as Antarctica, can leave it, and
  another region then takes its place. The size of a step follows the largest speed on the sphere.
- **Pre-scaling** (`prescale_components=True`) shrinks every group of touching regions, also across longitude 180, to
  its target area before the first step. A group is scaled about its center in the Lambert azimuthal equal-area
  projection centered on the group: a point at angle `t` from the center moves along its great circle to the angle
  `t'` with `sin(t'/2) = f sin(t/2)`, which multiplies every area by `f**2`. The center is the area-weighted centroid
  direction of the group. A group whose target area is larger than its area, a group whose values are all zero and the
  groups of a map that covers the whole earth are not scaled, because a group that grows overlaps its neighbors and the
  morph then ends further from the targets than without pre-scaling. A group that contains the antipode of its center
  or has no center raises an error. Landmarks and displacement coordinates are not supported.
- **The result does not depend on where the poles are.** Rotating the input on the sphere, computing the cartogram and
  rotating it back gives the same borders within a fraction of a grid cell.

## Input

A polygon must not have an edge that spans more than 180 degrees of longitude, except along a pole. Split polygons at
longitude 180, and close a polygon around a pole along longitude ±180 and the pole, as Natural Earth data does for
Antarctica. A projected input is converted with [`to_lonlat`][carto_flow.geo_utils.to_lonlat], which does both.
Longitudes that continue beyond ±180 are accepted.

The conversion removes repeated points, the edges along a pole line and edges that go out and back along longitude 180.
An edge that ends at a pole runs along the meridian of its other end. Regions that meet at a pole share the vertex there.

## Not supported

`domain="sphere"` raises an error for a ladder of grids (`grid="auto"`, `LadderSpec`, `morph_multiresolution`), a `Grid`
object, a grid margin or squareness, `Dx`/`Dy`, `anisotropy`, `density_mod`, `prescale_coords`,
`validity` repairs,
`density_rasterization="center"`, landmarks and displacement coordinates. The domain is set when a `CartogramWorkflow` is
created and cannot change between passes. A hole that comes to enclose both poles raises an error.

Polygon edges are straight lines in the plane. Long edges at high latitudes are far from straight lines on the earth, so
densify coarse input, for example with [`densify_coverage`][carto_flow.geo_utils.densify_coverage].

A region that starts or stops going around a pole gains or loses the three vertices of its closure along the pole, and
one that starts or stops enclosing both poles gains or loses the band, so snapshots before and after differ in vertices;
animate them with `interpolation="nearest"`. The density and velocity
fields that `save_internals` keeps are on the longitude-latitude grid (`x = R * longitude`, `y = R * latitude`), and the
velocity is given as its east and north components.

# Flow Cartogram on the Sphere

On a flat map, the west and east edges are unrelated: regions on opposite sides of longitude 180 are not neighbors, and a
contiguous cartogram moves the two sides independently. `projection="sphere"` computes the flow cartogram on the whole
earth instead. The default `projection="auto"` does this for data that does not fit in a circle of radius 80 degrees
(see [Cartograms for Global Data](../how-to/global-data.md#the-projection-argument)).

```python
from carto_flow.data import load_world
from carto_flow.flow_cartogram import MorphOptions, create_flow_cartogram

world = load_world()  # longitude and latitude
cartogram = create_flow_cartogram(world, "pop_est", projection="sphere", options=MorphOptions(grid=512))
result = cartogram.to_geodataframe()  # in the input system, split at longitude 180
```

## Coordinates

The input, in longitude and latitude or in any projection, is converted to a Lambert cylindrical equal-area plane with
`x = R * longitude` and `y = R * sin(authalic latitude)`, where `R` is the radius of the sphere with the area of the WGS 84
ellipsoid. The plane is a rectangle of width `2 pi R` and height `2 R`, and an area in it is the area on the earth. The
errors that the cartogram reports are therefore errors of areas on the earth.

[`plot_globe`](../how-to/globe-views.md) draws the result on a globe. `to_geodataframe`, `to_geojson` and `get_geometry` return the coordinate system of the input. `plot` and the geometry animations draw in Equal Earth by default and take `projection=`; the animations of the density and velocity fields use the plane.

## The flow

- **The grid** covers the rectangle exactly. `grid` is the number of cells around the equator, or `(nx, ny)`; the default
  of 256 gives 256 x 81 cells. There is no margin, and the margin and squareness of a `GridSpec` do not apply.
- **West and east are the same edge.** The density counts a region that reaches over one edge at the other, and a vertex
  near an edge takes the velocity from both sides.
- **The velocity** is the gradient of the solution of the Poisson equation with the Laplace-Beltrami operator of the
  sphere: a Fourier transform in longitude and one tridiagonal system per wavenumber. The size of a step follows the
  largest speed on the sphere.
- **The poles are not crossed.** There is no flow through the pole lines, and a vertex on a pole line stays on it. A region
  at a pole, such as Antarctica, stays at the pole.
- **The result does not depend on the meridian** at which the input is split.

## Input

A polygon must not have an edge that spans more than 180 degrees of longitude, except along a pole. Split polygons at
longitude 180, and close a polygon around a pole along longitude ±180 and the pole, as Natural Earth data does for
Antarctica. A projected input is converted with [`to_lonlat`][carto_flow.geo_utils.to_lonlat], which does both.
Longitudes that continue beyond ±180 are accepted.

## Not supported

`projection="sphere"` raises an error for a ladder of grids (`grid="auto"`, `LadderSpec`, `morph_multiresolution`), a `Grid`
object, `Dx`/`Dy`, `anisotropy`, `density_mod`, `prescale_components`, `validity` repairs,
`density_rasterization="center"`, landmarks and displacement coordinates. With `"auto"`, these lead to the Equal Earth
projection and a warning instead. The projection is set when a `CartogramWorkflow` is created and cannot change between
passes.

Polygon edges are straight lines in the plane. Long edges at high latitudes are far from straight lines on the earth, so
densify coarse input, for example with [`densify_coverage`][carto_flow.geo_utils.densify_coverage].

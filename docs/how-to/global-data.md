# Cartograms for Global Data

Cartograms are computed in a plane, from planar areas. For the areas of a result to be correct on the earth, three
things are needed:

1. compute the cartogram on an equal-area projection,
2. convert the result to longitude and latitude with [`to_lonlat`][carto_flow.geo_utils.to_lonlat],
3. check the areas with [`check_geodesic_areas`][carto_flow.geo_utils.check_geodesic_areas].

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

## Compute, convert and check

```python
from carto_flow.data import load_world
from carto_flow.flow_cartogram import create_flow_cartogram
from carto_flow.geo_utils import check_geodesic_areas, equal_area_crs, geodesic_area, to_lonlat

africa = load_world().query("continent == 'Africa'")

projected = africa.to_crs(equal_area_crs("laea", lon_0=20, lat_0=0))
cartogram = create_flow_cartogram(projected, "pop_est")
result = to_lonlat(cartogram.to_geodataframe())

# Target of each country: its share of the population times the total area
share = africa["pop_est"] / africa["pop_est"].sum()
check = check_geodesic_areas(result, share * geodesic_area(africa).sum())
print(check.mean_error_pct, check.max_error_pct)
```

The errors are those of the cartogram itself plus the error of the conversion, which is small.

`to_lonlat` adds vertices along each edge in the plane before the conversion (`densify`, 25 km by default), because a
straight edge in a projection is a curve on the earth. Do not add vertices in longitude and latitude instead: an edge
that crosses the antimeridian would go the long way around the earth.

## Contiguous cartogram of the whole earth

`MorphOptions(domain="sphere")` computes the flow cartogram on the whole earth, where regions on both sides of longitude
180 are neighbors and regions move across the poles. It takes longitude and latitude and returns them, so the projection and
conversion steps above are not needed:

```python
from carto_flow.data import load_world
from carto_flow.flow_cartogram import MorphOptions, create_flow_cartogram

cartogram = create_flow_cartogram(load_world(), "pop_est", options=MorphOptions(domain="sphere", grid=512))
result = cartogram.to_geodataframe()
```

See [Flow Cartogram on the Sphere](../explanations/flow-cartogram-sphere.md), and [Draw Cartograms on a Globe](globe-views.md) to show
the result.

## Methods that work on each region alone

The noncontiguous cartogram, partitions and dot density maps change each region by itself. With
`local_equal_area=True` they project each region to its own Lambert azimuthal equal-area projection, centered on the
region, and convert the result back:

```python
from carto_flow.data import load_world
from carto_flow.noncontiguous_cartogram import create_noncontiguous_cartogram
from carto_flow.proportional_cartogram import generate_dot_density, partition_geometries

world = load_world()  # longitude and latitude

cartogram = create_noncontiguous_cartogram(world, "pop_est", local_equal_area=True)
parts = partition_geometries(world.assign(share=0.3), "share", local_equal_area=True)
dots = generate_dot_density(world, "pop_est", n_dots=500, local_equal_area=True)
```

The input can be in longitude and latitude or in any projection, and the output is in longitude and latitude. Areas
are those on the earth, shapes are close to true shapes, and a region split at longitude 180 is scaled, partitioned or
sampled as one piece. Each region must be smaller than a hemisphere.

## Polygons at the antimeridian

With `split=True` (the default), a polygon that crosses longitude 180 on the earth is cut there and becomes a `MultiPolygon` with
longitudes in [-180, 180]. This form plots correctly on a flat map and is the form that GeoJSON requires. With
`split=False` each polygon stays in one piece and its longitudes continue beyond 180, which suits a globe view.

## Limits

- **The result of a planar computation must stay inside the projection.** A cartogram can move vertices beyond the outline of the map, for
  example past a pole. Such a point has no longitude and latitude, and `to_lonlat` raises a `ValueError` that names the
  regions. This happens mainly with contiguous cartograms of the whole earth. A cartogram of a continent has room around
  it, and a cartogram that only shrinks regions stays inside.
- **Planar computations do not know that the antimeridian is one line.** The west and east edges of a world map are
  unrelated map edges: regions on opposite edges are not neighbors, and a contiguous cartogram moves the two sides of
  longitude 180 independently, so that they no longer meet after the conversion. The flow cartogram with
  `domain="sphere"` has none of these limits.
- **A projection cuts the earth along the meridian `lon_0 + 180`, and `to_crs` does not cut polygons there.** A polygon
  that crosses this meridian becomes a band across the whole map, with a wrong area. Use a `lon_0` for which no polygon
  crosses it. Data whose polygons are split at longitude 180, such as `load_world()`, works with `lon_0=0`.
- **A region split at longitude 180 is two parts.** Methods that work on a whole region, such as
  `create_noncontiguous_cartogram`, see parts on opposite sides of the map, unless `local_equal_area=True`.

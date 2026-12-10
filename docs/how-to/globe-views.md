# Draw Cartograms on a Globe

[`plot_globe`][carto_flow.globe.plot_globe] draws any carto-flow result, or any GeoDataFrame, as a globe seen from far
away. It converts the coordinates to longitude and latitude, cuts off the far side, and does not draw the cuts of
polygons at longitude 180 as borders.

```python
from carto_flow import MorphOptions, create_flow_cartogram, plot_globe
from carto_flow.data import load_world

world = load_world()
cartogram = create_flow_cartogram(world, "pop_est", options=MorphOptions(domain="sphere", grid=512))

plot_globe(cartogram, "pop_est", view=(20, 10))
```

- `facecolor` (the second argument) is a column, a color or one number per region, as in the other plot functions. For
  a flow cartogram, `"errors_pct"` and `"density"` work too.
- `view` is the longitude and latitude at the center. Without it, the view faces the middle of the data.
- The color scale comes from all regions, so it stays the same when the view changes.

## A globe that turns

[`to_globe_html`][carto_flow.globe_html.to_globe_html] makes one HTML file with a globe that turns by dragging, zooms with
the wheel and shows the values of a region on pointing at it. A notebook shows it inline.

```python
from carto_flow import to_globe_html

to_globe_html(cartogram, "globe.html", "pop_est", norm="log", title="Population", tooltip=["name", "pop_est"])
```

The data is in the file. The d3 library is loaded from `cdn.jsdelivr.net`, so showing the page needs network access.

## Which results can be drawn

The data needs a coordinate system. A projected result is converted with
[`to_lonlat`][carto_flow.geo_utils.to_lonlat], which keeps areas, so compute it in an equal-area projection.

**One continent.** Every cartogram type works: compute it in a Lambert azimuthal equal-area projection centered on the
continent, and draw the result.

```python
from carto_flow import create_symbol_cartogram
from carto_flow.geo_utils import equal_area_crs

africa = load_world().query("continent == 'Africa'")
symbols = create_symbol_cartogram(africa.to_crs(equal_area_crs("laea", lon_0=20, lat_0=0)), "pop_est")

plot_globe(symbols, "pop_est")
```

**The whole earth.** The flow cartogram uses `MorphOptions(domain="sphere")`; the noncontiguous cartogram, partitions
and dot density maps use `local_equal_area=True` (see [Cartograms for Global Data](global-data.md)). A Voronoi
cartogram can be computed in a cylindrical equal-area projection; its cells do not reach across longitude 180. Symbol
cartograms and compaction of the whole earth can move shapes off the map, and then `plot_globe` raises a `ValueError`.

## Layers

A second call on the same axes draws on the same globe, for example dots over the regions:

```python
from carto_flow.proportional_cartogram import generate_dot_density

dots = generate_dot_density(world, "pop_est", n_dots=2000, local_equal_area=True)

globe = plot_globe(world, "#d9d9d9", view=(100, 30))
plot_globe(dots, "crimson", ax=globe.ax, markersize=1)
```

For partitions, select the geometry column to draw, for example `parts.set_geometry("geometry_share")`.

# How-to Guides

Practical notebooks showing how to accomplish specific tasks with carto-flow. Each guide answers one focused question.

## Input

### [Join the Borders of Neighbors](join-borders.md)
Close the narrow gaps and overlaps between neighbors whose copies of a border differ, with `join_borders` and a tolerance that you choose.

## Global Data

### [Cartograms for Global Data](global-data.md)
Choose where a cartogram is computed (`projection=`), and check the areas on the earth.

### [Draw Cartograms on a Globe](globe-views.md)
Show any result as a globe seen from far away, as a figure or as a page that turns, for one continent or the whole earth.

## Flow Cartogram

### [Diagnose and Improve Convergence](diagnose-convergence.ipynb)
Understand what `CONVERGED`, `COMPLETED`, and `STALLED` status mean, read error metrics, and apply the right fix — from iterative refinement with `CartogramWorkflow` to multi-resolution morphing.

### [Save and Export Results](save-and-export-results.ipynb)
Save a cartogram to disk and reload it, or export the morphed geometries to a GeoDataFrame / GeoPackage for use in GIS tools.

### [Scale Separate Landmasses](scale-separate-landmasses.ipynb)
Make continents and islands grow and shrink as whole shapes with `component_scaling="flow"`, and what to try when a map does not converge.

### [Reduce Boundary Distortion](reduce-boundary-distortion.ipynb)
Use `component_scaling`, `DensityBorderExtension`, anisotropy fields, and velocity modifiers like `BoundaryDecay` to control distortion at the edges of your cartogram.

### [Steer the Flow with a Directional Tensor](steer-the-flow-with-a-directional-tensor.ipynb)
Choose along which direction a map is stretched with `DirectionalTensor`: a uniform direction, or a radial or tangential one, compared on the same data.

### [Size Groups by Where Their Members Are](size-groups-by-members.ipynb)
Morph the members and dissolve them to groups, so that the dense parts of a group grow, and blend with an even spread to keep the groups recognizable.

### [Animate the Morphing Process](create-animation.ipynb)
Capture intermediate frames with `snapshot_every`, build an animation with `animate_morph_history()`, and save to GIF or MP4.

### [Co-Morph Landmarks and Coordinates](co-morph-landmarks-and-coordinates.ipynb)
Displace cities, annotations, or point coordinates consistently with the cartogram using `landmarks` (GeoDataFrames) or `displacement_coords` (NumPy arrays).

### [Symbol Cartograms of Points](point-input.md)
Use points and a boundary instead of polygons: what the layouts take from the points, the `point_shapes` option of the layouts that need polygons, and the controls of the symbol size.

### [Pre-Morph Before Symbol and Voronoi Layouts](premorph-before-layouts.ipynb)
Start the symbol and Voronoi layouts from a flow cartogram instead of the raw geometries: how to do it, how many iterations it saves for each layout, and when to skip it.

### [Style Plots and Animations](style-plots.ipynb)
Set the look of the plots and animations in one place with `PlotStyle`: the built-in `default`, `dark` and `classic` styles, palettes by data type, the color scale and the colorbar, and your own registered styles.

## Proportional Cartogram

### [Apply Partitions to a Flow Cartogram](partitions-on-flow-cartogram.ipynb)
Combine the two modules: morph geometries with the flow cartogram, then apply proportional splits or shrinks to show a second variable within each region.

## Symbol Cartogram

### [Style Symbols by Category](style-symbols-by-category.ipynb)
Separate layout computation from styling: map data columns to colors, shapes, opacity, hatching, and labels using `plot()` keyword arguments.

### [Create a Tile-Count Map](tile-count-maps.ipynb)
Use `tile_count` with the tiles layout to give each region an integer number of tiles (e.g. parliamentary seats), see how regions on small land masses are placed, and hold a group's tiles together with `group_by`.

## Grouped Cartogram

### [Make a Cartogram of Groups and Their Members](grouped-cartograms.ipynb)
Make a cartogram of groups, such as states, move their members along, and fill each group with its members, sized within it.

## Compaction

### [Compact the Regions of a Map](compact-regions.ipynb)
Make regions rounder at unchanged areas: the effect of `strength`, `coast_weight`, `adhesion` and `release`, which neighbors change, and compacting a flow cartogram.

## Voronoi Cartogram

### [Choose the Right Backend](voronoi_cartogram/choose-backend.ipynb)
Compare `RasterBackend` (fast, pixel-based) and `ExactBackend` (exact Voronoi geometry, no weights support) with a timing and accuracy comparison and a decision table.

### [Coastal and Peninsula Regions](voronoi_cartogram/coastal-regions.ipynb)
Prevent pixel labels from crossing bays and straits by switching to `distance_mode="geodesic"` — a BFS that propagates only through active (land) pixels.

### [Inspect and Improve Convergence](voronoi_cartogram/inspect-convergence.ipynb)
Read `metrics`, plot convergence curves and area errors, visualize displacement, and tune `n_iter`, `area_cv_tol`, and `component_scaling`.

### [Analyze and Fix Topology](voronoi_cartogram/topology.ipynb)
Detect satellite cells in grouped datasets with `plot_topology()`, and repair them post-hoc with `repair_topology()` or automatically via `TopologyRepair` in `VoronoiOptions`.

### [Customize the Boundary](voronoi_cartogram/boundaries.ipynb)
Change the outer clipping shape (`"union"`, `"bbox"`, `"circle"`, custom geometry) and choose between a fixed and an `ElasticBoundary` outline.

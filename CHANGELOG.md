# Changelog

All notable changes to carto-flow are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and carto-flow uses
[semantic versioning](https://semver.org/spec/v2.0.0.html).

Releases before 2.0.0 have no changelog entry; see the
[git history](https://github.com/bright-fakl/carto-flow/commits/main) for those.

## [Unreleased]

### Changed (compaction: faster placement of islands)

- `compact_coverage` places islands with a spatial index of the regions instead of a union of all of them. The output
  is the same.

### Changed (breaking, 3.0.0: compaction takes `coast_pull` and the areas that a flow cartogram aims at)

- `compact_coverage(..., coast_pull=0.6)` replaces `coast_weight` (0 or more, default 30). `coast_pull` is at least 0
  and less than 1, about the share of a
  coastal bulge half as wide as the region that survives at `strength=1`, and sets the weight
  `2 * pi**2 * coast_pull / (1 - coast_pull)`. A weight `w` is `w / (w + 2 * pi**2)`. The default is the weight 29.6,
  so results at the default differ a little.
- All parameters of `compact_coverage` after `strength` are keyword-only.
- A flow cartogram result, or a `CartogramWorkflow` whose last result is one, is compacted to areas proportional to
  the values of its value column when `target_areas` is not given, instead of keeping the areas that the flow
  cartogram reached. Pass `result.to_geodataframe()` to keep those.

### Fixed (compaction: overflow warnings with target values of zero)

- `compact_coverage` ends a correction of the areas at the first iteration that does not reduce the largest area error, and
  tries a smaller change if the first one does not. Before, a diverging correction ran until it overflowed, with
  `RuntimeWarning: overflow encountered in multiply`, or its result, shortened to a fraction of the mesh spacing, was
  taken as a step. Borders change for maps where that happened, which includes maps with target values of zero.
- The warning about large area changes names the flow cartogram when the areas come from its result, and points to
  the status and area errors of the flow run. Before, it named `target_areas`, which had not been passed.

### Fixed (compaction: missed areas, crashes and long runs with target values of zero)

- `compact_coverage` moves the areas to their targets once more when one of its steps ends after the borders have
  changed. Before, such a step could leave regions off their target area, by up to 0.7 % on the contiguous US
  states with three states at zero. Results change only where that happened.
- A part of a region that has no area no longer ends the run with a `ZeroDivisionError`.
- The outlines of regions with a target value of zero are divided like all others in the first mesh. This avoids
  runs several times longer for some maps (Michigan at zero: about 130 s before, 30 s now). Results of maps with a
  zero value change.

### Changed (breaking, 3.0.0: compaction meshes small detached parts)

- `compact_coverage` compacts every detached part of at least `(release / 2)^2` times the mean region area (0.0625 %
  of it at the default `release`), one limit for the whole map. Before, a detached part below 1 % of its region's
  area kept its shape. Smaller parts still do. Results change with all options at their defaults for maps with
  detached parts between the two limits: their shapes are rounded, and the run can take longer. A region with a
  target value of zero loses its detached parts below this limit; larger ones shrink with the region.
- A warning says when the detached parts that are compacted outnumber the regions.

### Added (compaction: small detached parts can be removed)

- `compact_coverage(..., min_part_area=...)` removes detached parts below a limit, after merging and before
  compaction: a number below 1 for a fraction of the region's area, or an area such as `"100 km2"` or `"500 m2"`.
  The region keeps its area, and its largest part is never removed. Off by default.

### Added (compaction: parts of a region can merge)

- `compact_coverage(..., merge_parts=...)` merges two parts of one region when their coasts come closer than a
  contact distance, with water between them: `True` for 0.025 times the square root of the region's target area,
  another number below 1 for that fraction, or a distance such as `"10 km"` for all regions. A small detached part
  within that distance of the other land of its region, with water between, disappears, and its area goes to the
  other parts of the region. Then small detached parts that are that close to each other are joined into one shape,
  which is treated by its size like any part. The option is off by default.

### Fixed (compaction: small parts keep their shape after arms are cut or parts merge)

- `compact_coverage` keeps at least about 24 vertices on every ring of a small part or region. Before, every border
  was divided at the common spacing again after an arm was cut or borders changed, and a small part could end with 3
  or 4 vertices, as a triangle much smaller than its target. Results change for maps where that happened, and such a
  run can take longer.

### Fixed (compaction: maps with target values of zero)

- `compact_coverage` no longer turns a small ring inside out when it divides the borders again: where equal pieces
  would reverse a ring or leave it without area, its borders keep more vertices. Before, no part of the map could be
  moved to its target afterwards.
- Regions with a target value of zero no longer decide when the step that reaches the areas ends. Before, one that
  could not shrink further could end it for every region, and many regions missed their areas.
- Where the steps toward the areas stop making progress, regions with a target value of zero are first left at the area
  they have, and the steps continue for the others. The input outlines of such regions add no vertices to the first
  mesh. Compacting the result of a flow cartogram with zero values could otherwise leave several regions far from their
  areas.
- Maps with zero values can still take much longer than others, miss some areas by less than 1 %, or fail when the
  targets are far from the input areas.

### Fixed (compaction: arms and peninsulas are kept)

- `compact_coverage` also pulls the coast toward the parts of the input outline that no land covers any more. A thin
  arm or a peninsula could be drawn in almost completely, because the new coast across its base is close to the input
  outline. A filled bay costs nothing. Each landmass is pulled only toward its own lost land. A thin arm
  whose walls have met is cut only if that does not raise the energy, so with `coast_pull > 0` narrow arms can
  stay as thin strips.
- The new pull has the weight of the coast pull (`coast_pull`). Results change for every map with a coast: less land is lost, and
  shapes are a little less round, much less for maps that consist of long narrow land.

### Fixed (compaction: coasts are held along their whole length)

- `compact_coverage` measures the distance of the coast from the input outline along the whole coast, not only at
  the vertices. Vertices could slide away from a bay or headland and leave a long straight line across it that was
  not measured, and a longer descent made this worse.
- Results change for every map with a coast. The same weight of the coast pull (`coast_pull`) holds the coast more
  firmly, most visibly at high `strength` and with `target_areas`.

### Fixed (compaction of detailed coastlines)

- `compact_coverage` needs far less memory and time on detailed coastlines. Where two pieces of the resampled mesh
  would cross, as at the sides of a narrow inlet, only these pieces are split, not the whole border or coast.
- The search for features that lie close to each other holds fewer candidates at a time, with the same results.
- A border or coast with split pieces is divided evenly again before the next of the five steps.
- Results change for maps with such places: the mesh has fewer points there, and the shape can differ visibly on a
  detailed coast.
- A region could lose most of its area where two outlines touch in one point and the borders were divided again
  after a change of neighbors.

### Changed (breaking: Voronoi topology repair keeps groups whole, and `group_by` acts by itself)

- `group_by` now changes the cells without further settings. With equal areas, cells are exchanged between regions
  after the points have settled, to join the pieces of each group, and the directions between neighbors are then
  aligned. A group whose input geometries are in several pieces may stay as split as they are. Groups that could not be joined
  are named in a `UserWarning`. With `weights`, `VoronoiOptions.intra_group_spring` defaults to `0.5`, which makes split
  groups less likely. Neither guarantees that no group is split. Switch off with `fix_topology=False` or `intra_group_spring=0`.
- The repair runs once, after the run. `VoronoiOptions.fix_topology` takes `True`, `False`, `None` (default) or a
  `TopologyRepair`; a number raises a `TypeError`, and so does `TopologyRepair(every=...)`. `TopologyRepair` takes its
  settings by name; `max_passes` defaults to `20` and `adjacency` to `None` (only without `group_by`). A saved result
  with the old settings loads.
- The repair refuses weighted maps, whose areas it does not keep: `fix_topology=True` or a `TopologyRepair` with
  `weights` raise a `ValueError`, and so does `repair_topology()` on a weighted result.
- Groups are joined by swaps and chains of swaps, the method of the symbol tile layout.
  `geo_utils.repair_group_assignment` is removed.
- The compactness stage, and `geo_utils.repair_compactness`, never split a group further. `TopologyRepair` takes
  `compactness` (default: only with `group_by`).
- A point that keeps reversing its move, as between the pull of the group spring and the relaxation, takes shorter
  steps, so that the run settles instead of stopping as `"stalled"`.
- `repair_topology()` aligns directions by default also with `group_by`.
- `geo_utils.repair_contiguity` takes `cells`, `groups`, `geometries` and `min_shared_length`;
  `make_groups_contiguous` takes `gdf` and `group_by`. Their other arguments raise a `TypeError`.
- Fixed: the neighbor and direction stages could split groups.

### Changed (faster Voronoi cartograms of many regions)

- Flat-map Voronoi cartograms are several times faster on maps with many regions: the 3108 US counties take about 40 s
  weighted by population and 15 s with equal areas on two threads, where they took 270 s and 80 s. Power diagrams are
  built by compiled code (Qhull is used where rounding could decide the construction, as for points on a lattice), cells
  away from the boundary are measured without clipping, and the area solve accepts a Newton step that brings the areas
  much closer to their targets.
- Results differ from the previous ones within the area tolerance. Large maps can settle in a somewhat different
  arrangement of equal quality.

### Changed (breaking: one Voronoi method with plain settings; the backends are removed)

`create_voronoi_cartogram` has no `backend=` argument, and `RasterBackend`, `ExactBackend` and `SphereBackend` are
removed. The cell areas, the outline and the coordinates are set by arguments of the function; code that names a removed
class or argument raises an error that names the replacement.

| 2.x | 3.0 |
|---|---|
| `RasterBackend()` | nothing to pass; `weights=` as before |
| `ExactBackend()` | `area_control=False` |
| `SphereBackend()` | `projection="sphere"` |
| `RasterBackend(boundary=ElasticBoundary(strength=s))` | `elasticity=s` (`ElasticBoundary()` is `1.0`) |
| `RasterBackend(resolution=n)` | `VoronoiOptions(grid_resolution=n)`, used by an elastic outline only |
| `generator_anchor`, `adjacency_spring`, `intra_group_spring` of a backend | the same names in `VoronoiOptions` |

- `area_control=False` gives plain Voronoi cells. `weights` with it raise a `ValueError` unless `premorph` or
  `prescale_components` uses them to size the regions. `area_errors` states how far the cells are from the targets, and
  `converged` does not depend on them. The sphere has no plain cells.
- Plain cells differ from those of `ExactBackend`: each step moves a generator to the centroid of its cell instead of
  past it.
- Removed without replacement: land distance (`distance_mode="geodesic"`, with `output_resolution`,
  `cell_smoothing_px`, `VoronoiCartogram.geodesic_debug` and the module `voronoi_cartogram.geodesic`; all distances are
  straight lines, so a cell can take land on the other side of a bay or lake), `AdhesiveBoundary` and
  `adhesion_strength`, `RelaxationSchedule` and `relaxation`, `area_equalizer_rate`, `weight_ramp_iters`, `step_scale`,
  `density_smooth`, `min_boundary_points`, `stall_iterations`, `VoronoiOptions.adj_min_shared_length`, and the exported
  engine classes `BaseField`, `RasterField` and `ExactField`.
- Saved results load as before.

### Fixed (Voronoi cartogram on flat maps: small differences of the input)

- On flat maps, the cells have their target areas at every iteration: power cells are
  solved for equal areas, or for shares of the weights, before each step, and each generator then moves to the centroid
  of its cell. Areas and centroids are measured on the cell polygons instead of being counted on a grid of pixels. Start
  points moved by a meter no longer rearrange a part of the map. Larger differences can still lead to another
  arrangement; this comes from the relaxation itself.
- Each generator moves to the centroid of its cell instead of stepping past it,
  which enlarged small differences.
- Runs without weights give every cell an equal area, with straight edges like the cells of weighted runs.
  `metrics["converged"]` is `False`, with a warning, if the areas miss `area_error_tol`.
- A run stops when its points have settled. `VoronoiOptions.n_iter` defaults to `None`: at most 2000 iterations on
  flat maps (30 on the sphere). `metrics["stop_reason"]` names what ended the run, and a run that reaches the limit or
  stops making progress warns and is not converged. A `tol` replaces the automatic rules (`tol=0` runs `n_iter`
  iterations). With a small `n_iter` the areas are still exact, but cells lie far from their points.
- A generator of weight zero stays where it is.
- `VoronoiOptions.grid_resolution` affects only the elastic outline.
- All results on flat maps change.

### Changed (breaking: the area coefficient of variation of Voronoi cartograms is removed)

- `VoronoiOptions.area_cv_tol`, `metrics["initial_area_cv"]` and `metrics["final_area_cv"]` are removed, on flat maps and
  on the sphere. `mean_area_error_pct` and `max_area_error_pct` judge the areas.
- `convergence_history` holds the largest step of each iteration, in CRS units (meters on the sphere), and
  `VoronoiSnapshot.max_step` replaces `VoronoiSnapshot.area_cv`. `plot_convergence` and the title of the history
  animation show the step, and `plot_convergence` has a log scale by default.
- A file saved by a development version that stored the area CV loads with an empty `convergence_history` and with
  `max_step` as `nan`.

### Changed (warnings of the flow cartogram, tile pre-morph)

- The warning for a stalled morph names `MorphOptions(grid="auto")` when the run used a single grid coarser than 2048
  cells in the plane. So does the warning about regions below a grid cell when no grid up to 2048 cells resolves them.
  Runs on the sphere and ladders of grids are not given this advice.
- `TileLayout(pre_morph=True)` without `morph_options` runs the pre-morph with `MorphOptions()`, which allows 500
  iterations instead of 100. A pre-morph that reached 100 iterations far from its targets now continues, so the layout
  can differ. A pre-morph that converged within 100 iterations is unchanged.

### Fixed (results on maps whose edge is not at longitude 180)

- Results returned in the projection of the input are cut at the edge of its map. Flow, symbol and the other cartograms
  of input centered on the Pacific, for example, returned polygons stretched across the whole map.
- A computation in another projection than that of such input, or in a projection whose edge is not at longitude 180,
  cuts the polygons of the input the same way. `projection="EPSG:8857"` rejected Pacific-centered input as invalid.
- On the sphere, the parts of a region on the two sides of the edge of the input map are read as one, and so is a
  border that two regions share there. `to_lonlat` joins them too. Results could show an outline along the former edge,
  and move or cut the two parts separately. This applies to vertices within 1 m of the edge.

### Added (reprojection without torn polygons)

- `carto_flow.geo_utils.reproject(data, crs)` reprojects to longitude and latitude or to a map whose edge is a line of
  longitude. It reads the central meridian from `crs`, cuts polygons and lines at the edge of the map and joins the
  parts that the edge of the old map had cut. Input of the cartogram functions must not be torn; use this function
  instead of `to_crs` to change the central meridian.

### Fixed (small differences of the input no longer rearrange Voronoi cells on the sphere)

- The Voronoi cartogram with `projection="sphere"` solves for the cell areas on the exact cells in every iteration and
  moves each generator to the exact middle of its cell. Before, moving the start points by 1 m could change which region
  holds several percent of the land, and by 1 km a quarter to three quarters of it. Now 1 m changes nothing visible, and
  1 km changes less than 5 percent on the US states and the countries of the world. Where the cells are small compared
  with the move, as for congressional districts and counties, or the weights differ by orders of magnitude, a small
  change can still lead the relaxation to another arrangement. Cell areas follow the weights also in cases that missed
  them before, such as the continents by population. Runs on large inputs are faster. All sphere results change.
- `area_cv` of an iteration, in `convergence_history` and for `area_cv_tol`, is that of the cells before their areas are
  solved.

### Fixed (results near the far pole of a projection)

- Results on the sphere returned in the projection of the input follow their edges where the projection stretches a
  place of the earth, such as the far pole of a conic projection or the point opposite the center of an azimuthal one.
  Points are added on edges whose straight segment in the projection is far from the edge. Before, regions there had
  areas wrong by large factors. A vertex on a pole takes the longitudes of its neighbors. Results of planar
  computations returned in another projection are converted the same way. Other results gain at most a few points.
- A result with no coordinates in the projection raises a `ValueError`, and one that lies around the point opposite the
  center of an azimuthal projection gives a `UserWarning`.

### Changed (input that reaches a pole at infinity)

- `to_lonlat` and the methods on the sphere raise a `ValueError` that names the rows for projected input with edges to a
  pole that the projection puts at infinity, as the south pole in a north polar stereographic, Mercator or Lambert
  conformal conic projection. Before, the errors were "negative dimensions are not allowed", "vertices outside the
  area that the projection covers" or "coordinates that are not finite". The flow and symbol cartograms still read a
  region that reaches such a pole only along a cut at longitude 180, as Antarctica of the world does. They no longer
  accept a Mercator region with other edges to the pole. `to_lonlat` with `densify=None` is not affected.

### Fixed (conic input that reaches a pole)

- `to_lonlat` adds no points to an edge between two vertices on the same pole where the projection draws the pole as
  an arc, as conic projections do; the edge runs along the pole. Before, the points followed the straight line between
  the vertices, which left a sliver outside the polygon at the pole for every such edge: the world in `+proj=aea` had
  360 of them in Antarctica, and `compact_coverage(..., projection="sphere")` ran out of memory on it.
- Results on the sphere returned in a conic projection follow the pole where an outline runs along it. Before, a
  straight line joined the ends, across the whole map for a region around the pole, and `area_error_pct` of the
  compaction raised an error for such a result.
- Methods on the sphere that take such input include these slivers in the region, so areas and results of Antarctica
  in a conic projection change (area about 0.07 % larger). Other input is converted as before.

### Added (peak memory in the benchmarks)

- The performance pages show the peak memory of every benchmark case next to its run time.
- `benchmarks/run.py` runs all or part of the benchmarks. It keeps the stored results of the cases that do not run and
  of the cases that fail, and each result names the date, machine and commit of its run.

### Fixed (projected input with polygons at a pole or at longitude 180)

- Projected input with a vertex on a pole is read as on the pole. `projection="sphere"` rejected the world in Equal
  Earth or cylindrical equal-area input (`EPSG:8857`, `ESRI:54034`) as an invalid Antarctica.
- Projected input with vertices on the outline of its map is read where the inverse of the projection gave no position
  for them, as for the world in Mollweide or Robinson (`ESRI:54009`, `ESRI:54030`).
- `to_lonlat` returns latitude -90 or 90 for a vertex on a pole and longitude -180 or 180 for a vertex on longitude 180,
  not a position meters beside it.
- A polygon with a vertex on a pole that is converted from an oblique projection, as the symbols and shapes of regions
  near a pole are, is closed along the pole. The edges next to the pole could take a wrong longitude.

### Changed (points taken from a shape no longer depend on its vertices)

- The Voronoi cartogram with `projection="sphere"` starts each generator at the area centroid of its region on the
  sphere, or at a point inside the largest part where the centroid lies outside the region. Before, the start depended
  on where the vertices were. This changes most sphere results.
- The center of a globe view, of `animate_globe` and of `equal_area_crs(data=...)` is the area centroid on the sphere,
  and changes slightly; so do results in a projection that is centered this way, as `projection="auto"` can choose.
- The same applies to the other places that take a point inside a shape: colors by position, the fill of groups in
  grouped cartograms, the planar Voronoi generator of a region whose centroid lies outside it, landmarks, and the
  position of a region of value zero. Colors by position and these points change somewhat. A planar Voronoi cartogram
  of data with a region whose centroid lies outside it, such as a world map, can change in all its cells.

### Added (square tiles on the sphere)

- `TileLayout(tiling="square")` works with `projection="sphere"`: the tiles of a cube sphere, `6 * k * k` four-sided
  tiles with nearly equal areas (95 to 101 percent of the mean), with a pole in the middle of two faces of the cube.
  Neighbors are tiles that share an edge. `to_tilegram` writes them as a sphere lattice with the corner contacts in
  `corner_edges`.
- With `projection="auto"`, square tiles follow the same rule as hexagons: data that covers too much of the earth for one
  local projection is computed on the sphere, not in the Equal Earth projection. Pass `projection="EPSG:8857"` for the
  flat layout.

### Fixed (results on the sphere are valid polygons)

- Results computed on the sphere and returned in longitude and latitude, or in the projection of the input, are valid
  polygons; a world flow cartogram returned an invalid Antarctica. Where straight edges would cross although the edges
  of the computation, the shortest paths, do not, points are added along the paths. The added points are in the
  returned polygons only, not in the result, so states of one result can return different numbers of vertices.
- A region whose outlines cross in the computation is returned as the area inside them, also where two of its parts
  overlap. `Cartogram.invalid_regions` still lists it.

### Fixed (Voronoi on the sphere reads long edges as shortest paths)

- The Voronoi cartogram with `projection="sphere"` reads a longitude and latitude edge longer than 1 degree as the
  shortest path between its end points, as the other methods do. Before, it was a straight line in longitude and
  latitude. This holds for the regions and for a boundary polygon, and so changes the land that the cells cover, their
  areas and the starting positions of the generators. Results for input without such edges, and for projected input,
  are unchanged.
- A boundary polygon with an edge that spans more than 180 degrees of longitude, such as
  `box(-180, -60, 180, 80)`, raises a `ValueError`. Add points along the edge first, for example with
  `shapely.segmentize`.

### Fixed (thin polygons near a pole on the sphere)

- Edges of a map no longer cross where they do not meet in the input, on the sphere and in a flat projection: where the
  straight segments of the computation would cross, of one polygon or of two, points are added on the edges along the
  lines that they mean (the shortest paths for longitude and latitude). A part of a polygon only meters wide near a pole
  was rejected as self-intersecting with `projection="sphere"`; one case is the cell table of a world Voronoi cartogram
  with `premorph=True`, as input to another cartogram. A flow cartogram marks the added points.
- On the sphere, edges of one region that still cross with points about 100 m apart raise a `ValueError` that names the
  rows. Borders of neighbors without the same points that cross as shortest paths give a `UserWarning`.
- Points of the input that differ only by rounding count as one point, and get no added points.

### Changed (isotile 0.1.1 is required)

- The requirement is `isotile>=0.1.1`, which uses less memory and time to generate the tiles of large regions.

### Changed (loaded tilegrams have a gap between the symbols)

- `SymbolCartogram.from_tilegram` draws the symbols with the gap of `TileLayout`, `spacing=0.05`, as a computed
  cartogram has it. Before, each symbol was its full tile; pass `spacing=0` for that.

### Added (symbol sizes and gap after creation, tile cartograms)

- `SymbolCartogram.from_tilegram` takes `size`, `size_scale`, `size_reference`, `size_clip`, `spacing` and `styling`,
  with the meaning they have at creation.
- `SymbolCartogram.restyle` takes `size`, `size_scale`, `size_reference`, `size_clip` and `spacing` for tile cartograms,
  computed or loaded: a given setting replaces the earlier one, and the tiles of every region stay. Other layouts raise
  `ValueError` for them. A file saved by an earlier development version has to be computed again to take them.

### Fixed (compaction, stalled runs are reported)

- `compact_coverage` now warns that it stopped early whenever its last descent stalled: the steps became too small
  before the descent could tell whether it had converged, and a very short border or boundaries that lie very close
  together refused them. Before, it warned only if not a single step was accepted and boundaries close together refused
  the last one, so a descent held by a very short border ended without a warning. The results are unchanged.

### Fixed (tile layout memory for large lattices)

- The memory of `TileLayout` with one tile per region no longer grows with the square of the number of lattice tiles.
  A lattice of 25,000 tiles took 1.6 GB and one of 100,000 tiles 4.6 GB more for one table alone; they now peak at
  about 0.6 GB and 1.2 GB with few regions. Results do not change. A warning reports matrices estimated above 2 GB, as
  with `tile_count` and `group_by`.
- Regions that are very small for the extent of the map no longer exhaust memory: a tile window of more than 200,000
  tiles raises `ValueError` before the lattice is built, with the `tile_scale` that fits. Before, this limit applied
  only to a `tile_scale` below 1.

### Fixed (plots of cartograms without reference outlines)

- `plot_displacement`, `plot_adjacency` with `use_original_positions=True` and `plot_comparison` raise a `ValueError`
  that names the missing reference outlines for a cartogram loaded from a tilegram without them. Before, they raised
  unrelated errors or drew nothing.
- With outlines for only some regions, these plots leave out the others, also in another projection.

### Fixed (compaction, borders that cross or almost touch)

- `compact_coverage` could return two neighbors that overlap, such as New Jersey and Delaware at `strength=1,
  coast_pull=0`: when the borders were divided again after a change of neighbors, borders that share an outline were
  not tested against each other.
- Boundaries that almost touch, such as two coasts a fraction of a meter apart on a map of the world, or the ends of a
  very short border, no longer stall the descent. Before, the compaction could end early without a warning, and the map
  changed much less than it should.
- Results of most maps differ slightly from before, as the compaction reacts to small differences.

### Changed (Voronoi elastic outline: `elasticity` is the share of area mismatch removed)

- `elasticity` p (`ElasticBoundary.strength` in 2.x) sets how far the outline goes: it stops once it has removed the
  share 0.85 p of the area mismatch of the input regions (the share of the map area that belongs to the wrong region). In
  2.x it set the size of one step, and the outline kept moving with every iteration.
- `elasticity=1.0` keeps a weighted run about as far deformed as the default `ElasticBoundary()` of 2.x. Smaller values
  deform much less than the same strength did in 2.x.
- Without weights the outline is driven by the input regions, with weight 1 each, and no longer by the areas of the
  Voronoi cells: it deforms toward regions of equal area. Results with an elastic outline differ from 2.x.

### Fixed (spikes of the Voronoi elastic boundary)

- The elastic outline no longer grows long spikes, and long runs no longer raise `GEOSException`. The boundary
  takes small steps and keeps vertices at most one grid cell apart, and the flow is applied in substeps that keep it
  one-to-one.

### Added (tilegrams of tile layouts on the sphere)

- The tilegram format has a third lattice type, `"sphere"`: every tile with its center and corners in longitude and
  latitude, and the pairs that share an edge. The document holds no flat layout. The version stays `"1.0"`.
- `to_tilegram`, `apply_tilegram` and `from_tilegram` work for tile layouts on the sphere. A cartogram saved with
  `save()` keeps its grid, so that it can be exported after `load()`.

### Changed (`projection="auto"` of the tile layout)

- `TileLayout` with `projection="auto"` computes data that covers too much of the earth for one local projection on the
  sphere, not in the Equal Earth projection. A tiling other than the hexagon and square, or `offset`, raises for such data. Data that
  would need more than the 6,000 tiles of the largest grid is computed in the Equal Earth projection, with a warning.

### Changed (a loaded tilegram shows the tiles of the file)

- `to_tilegram` writes the tiles of the layout, used or not, as the new optional field `lattice.canvas` of a periodic
  lattice, so that `from_tilegram` gives exactly the computed tiles.
- `from_tilegram` no longer adds empty tiles around the assigned ones: a periodic lattice gives the tiles of its
  `canvas` and the assigned tiles, without a canvas the assigned tiles only. Pockets and holes are still found on the
  lattice around them.
- `apply_tilegram` adds to the tiles only those that the document assigns outside them, not the cells around them.
- `plot_tiling` in longitude and latitude leaves out tiles beyond the outline of the map, which a document of another
  producer can hold, instead of raising.

### Fixed (tilegrams of a lattice trimmed to the map)

- `to_tilegram` wrote wrong tile references for a tile layout on a map of the whole earth, where the tiles beyond the
  outline of the map are left out, so that `from_tilegram` placed the tiles elsewhere. `color_by="aspect"` of the tile
  set plot took the aspects of other tiles, and `apply_tilegram` raised `IndexError` for a tile outside the lattice.
- `apply_tilegram` adds no tiles beyond the outline of the map.
- `apply_tilegram` and `from_tilegram` raise `ValueError` for a document that assigns a tile beyond the outline of the
  map of its projected `crs`, and name the tiles and regions.
- `TilingResult` raises `ValueError` if a per-tile field does not have one entry per polygon.

### Fixed (compaction over small islands and across outlines)

- `compact_coverage` no longer moves a coast or a border over a small island, or over another outline that is not
  connected to it. A chord across the mouth of a narrow bay could cover an island in the bay without crossing its
  edges: on the sphere the island of the same region (the table was valid, the borders passed on were not) or of
  another region (the two regions of the result overlapped), and in the plane a small region of its own.
- Results where this occurred differ from before, in places far from it too, as the compaction reacts to small
  differences.

### Added (joining the borders of neighbors)

- `carto_flow.geo_utils.join_borders(geometries, tolerance)` makes neighbors whose copies of a border differ by less
  than the tolerance share it, in the plane (tolerance in the units of the coordinates) or, for longitude and latitude,
  on the globe (tolerance in meters). Rings that do not take part keep their coordinates exactly, and coastlines are not
  simplified. Gaps and straits narrower than the tolerance are closed. Overlaps wider than the tolerance stay.

### Fixed (Voronoi cell areas on the sphere with islands)

- The solve for the cell areas on the sphere no longer stops while cells on an island still have to hand land over to
  other cells across water. Before, a run could end far from its targets, depending on details of the input such as the
  spacing of the points of the outlines (world countries: a mean error of 2410 % for one spacing, 0.002 % for another).
- Two equal tiny regions on a small detached island reach their areas. The solve weighs the borders between cells by
  their length on the land, and measured that length by points 0.5 degrees apart, so a border on an island shorter than
  that could count as absent, and the regions ended up to 32 % off. The length is now that of every stretch of a border
  between two coast lines. Other results on the sphere differ within the tolerance of the solve.

### Fixed (compaction, coast floor)

- `coast_floor` of `compact_coverage` measures the share of coast of a region on the borders that the compaction
  computes with, as the floor itself does. Before, it was measured on the input polygons, where neighbors whose copies of
  a border differ in the last digits counted as coast, and a few countries of the world map were off by up to 0.03.
  Results with `coast_floor` above 0 can differ. Where neighbors overlap or leave gaps wider than the tolerance for
  joining them, that stretch counts as coast, as it does for the rest of the compaction.

### Fixed (neighboring Voronoi cells share the points of their borders)

- The cells of a Voronoi cartogram are clipped to the boundary all at once, not one by one, and on the sphere a corner
  is computed the same way for every cell that has it. Neighbors share the points of their borders, so the cells form
  a coverage: before, they differed by rounding, with all cells on the sphere and, in the plane, plain cells.

### Fixed (Voronoi cartogram of a table of cells on the sphere)

- A Voronoi cartogram with `projection="sphere"` accepts the cell table of another one (`to_geodataframe()`) instead
  of raising `GEOSException`. Regions whose shared borders differ by rounding, as those of such a table did, are
  accepted too: the union of the regions is taken at a precision of 1e-9 degrees (0.1 mm).

### Fixed (compaction, borders between neighbors)

- `compact_coverage` joins neighbors whose copies of a border differ by distance, where before it joined the points of
  one grid cell. Copies that differ by less than the tolerance (two ten-millionths of the map extent; 1 m on the sphere)
  are shared along their whole length, also where they overlap. Before, parts stayed unjoined, and the compaction could
  stop early and change the map much less than asked.
- A shared border is no longer lost next to a second junction within the tolerance of one of its ends (Burundi and
  Rwanda, Belgium and the Netherlands in `load_world()`).
- A border that two regions store identically is not divided by points of other regions, and a needle or a narrow neck
  of one region is not joined to itself.
- A strait or a gap narrower than the tolerance is closed. The tolerance reaches a little farther than the grid did.
- Results differ from before, also for exact input: by a few percent of a region's area at default parameters for most
  regions of the bundled maps, and more at `strength` 1, where regions can end up in other places.

### Fixed (needles in the bundled US states)

- `load_us_states`: two needles of the source data, less than 1 m wide and more than 30 km long, are removed. One
  belonged to Tennessee, between Kentucky and Virginia, and one to North Carolina, between Tennessee and Virginia.
  With the first one, `compact_coverage` returned Tennessee with a second part without visible area. No area changes
  by more than 1 part in 1,000,000; lengths of shared borders and results that are sensitive to small changes of the
  input (compaction, packing and tile layouts) differ from before.

### Changed (a result is passed on to the compaction and from it)

- With `projection="auto"`, `compact_coverage` takes the regions of a result of the plane in the coordinates that the
  result was computed in, without converting them to the input coordinates and back. Results can differ from before:
  the converted table could hold a few more points than the computed regions, and compaction reacts to small
  differences (US states in longitude and latitude: 0.9 % of a region's area, median; 37 % for the District of
  Columbia).
- A `CompactedCoverage` of the plane keeps its borders and its coordinates: with `projection="auto"`,
  `create_voronoi_cartogram`, `create_symbol_cartogram` and `create_layout` continue in the coordinates of the
  compaction. Before, they chose coordinates from its polygons.
- `compact_coverage` accepts a cartogram result in which outlines cross, and takes the area inside such an outline, with
  a warning. Before, it raised for invalid geometries.
- `compact_coverage`: input in which borders cross, as where neighbors overlap, could use up the memory: the borders that
  cross were divided ever finer. Results of such input change.

### Changed (a result on the sphere is passed on as its map)

- `create_voronoi_cartogram`, `create_symbol_cartogram` and `create_layout` take the points and borders of a result on
  the sphere instead of reading its polygons, to which points had been added every 25 km. Symbol layouts and a Voronoi
  `premorph` can differ slightly from before; a `premorph` continues the flow cartogram of the result.
- With `projection="auto"`, a result of `compact_coverage` on the sphere is continued on the sphere, as a flow
  cartogram is. Before, the coordinates were chosen from its polygons.
- A `VoronoiCartogram` on the sphere keeps the points and borders of its cells, also in saved files, and a following
  step takes them: the border between two cells is a shortest path without the points that were added to draw it.
  Results of a following compaction, Voronoi cartogram, symbol or tile layout differ from before. A second Voronoi
  cartogram of US states no longer stops with a `GEOSException`, and compaction no longer warns that the cells do not
  match. The table of the cells (`to_geodataframe()`) passed instead can still raise (#469).
- `projection="sphere"` given to `create_voronoi_cartogram`, `create_symbol_cartogram` or `create_layout` continues a
  result of the sphere from its points and borders, as `"auto"` does. Before, it read the polygons of the result.

### Fixed (Voronoi cartogram from a result with crossing outlines)

- `create_voronoi_cartogram` accepts a cartogram result in which outlines cross, such as a flow cartogram on a coarse
  grid, and takes the area inside such an outline, with a warning. Before, it raised for invalid geometries.

### Changed (flow cartogram on the sphere reads its input once)

- The borders and the points of a run on the sphere come from one reading of the input. Results differ from before at
  the level of rounding, which a long run can amplify (US states on grid 128: 0.1 % of a region's area, median).
- Projected input: the points that reading adds along long edges are always marked as added. Before, for some input,
  such as polygons whose shared vertices differ in the last digits, they could be left unmarked and counted as points
  of the input.

### Added (animations on a globe)

- `animate_globe` animates a flow cartogram with snapshots, a Voronoi cartogram with a recorded history or a list of
  keyframes on a globe, seen from a fixed point (`view=(lon, lat)` or geometries) or turning between two
  (`view=(start, end)`). Landmarks and displacement coordinates are drawn as in the map animations. A gallery example
  shows both views.

### Fixed (compaction next to very small or thin parts)

- `compact_coverage`: a part far smaller than the map that touches other land (for example a triangle of 1 m2 at a
  coast) could stop the compaction of every region connected to it, which were then returned almost unchanged. Results
  change only for maps with a polygon or a hole less than about 1/2000 of the square root of the mean region area across.
- `compact_coverage` warns if it stops early because boundaries that lie very close together block every step.

### Fixed (tile layout on the sphere)

- Regions of several polygons (MultiPolygons) have an outline when the layout looks for coasts, nearby regions and the
  order of the tiles. Before, they had none: coastal regions could count as inland and inland ones as coast.
- `TileLayout(pre_morph=True)` with `projection="sphere"` runs its flow cartogram on the sphere, as described below.
  Before, it ran in the flat equal-area view.

### Changed (symbol layouts on the sphere)

- Areas, middles, neighbors, land masses, coasts and tile land cover of symbol and tile layouts with
  `projection="sphere"` are measured on the sphere, not in a flat equal-area view of it. Regions near a pole are no
  longer neighbors across gaps that the flat view shrinks, and border lengths are the lengths on the earth.

The breaking changes below make the next release 3.0.0. The
[migration guide](https://bright-fakl.github.io/carto-flow/migrating-to-3.0/) gives the old and new form of every affected call.

### Fixed (compaction, regions with needles)

- `compact_coverage`: a region with a needle thinner than a ten-millionth of the map could be returned with an empty
  geometry (Tennessee of `load_us_states()`). No part of a repaired polygon is left out any more.
- `compact_coverage` warns if a region is returned with an empty geometry.

### Breaking changes

- **`size_reference` replaces `size_normalization` and `size_max_value`** in `create_symbol_cartogram`, `create_layout`,
  `prepare_layout_data` and the presets. It is the value whose symbol fills a cell (a region of mean area, or a tile):
  `"max"` as before, `"mean"` for what `"total"` did, or a number. A number sets one size scale for cartograms of the
  same geometries; `size_max_value` was canceled by the scaling to the data, so two datasets got the same largest symbol
  and it only limited the values. Passing a removed argument raises `TypeError`. `size_clip` applies only with a number.
  `Layout.default_size_normalization` is now `default_size_reference`.
- **`compute_symbol_sizes(values, *, scale, size_reference, unit_size, size_clip)`** replaces the arguments
  `target_max_size` and `size_max_value`: `size_reference` (`"max"`, `"mean"` or a number) names the value whose symbol
  has the radius `unit_size`. All arguments after `values` are keyword-only; passing one by position raises `TypeError`.
- **Flow cartograms on the sphere are exported with the points of the computation.** `to_geodataframe`, `to_geojson`
  and `get_geometry` added a point every 25 km along every edge; they add none now, apart from those of the cuts at
  longitude 180 and at the poles. `line_tolerance=` (meters) adds points where the straight lines in longitude and
  latitude are farther than this from the edges of the cartogram, and a `UserWarning` says when the area of a region
  in the export differs from the computed one by more than 1 %.
- **Animations raise for keyframes with different vertices.** `animate_geometry_keyframes` paired the vertices of such
  keyframes by index when no colors were given; every linear interpolation raises `ValueError` now. Cartograms and
  workflows as keyframes are interpolated from the states of the runs, which have the same vertices.
- **Workflows pickled with 2.x do not load.** `load_workflow` raises `ValueError` for them. Files written with
  `Cartogram.save` by 2.x still load.
- **`PackingAdvancedOptions` has no `topology_gate_distance`.** The topology force of the packing layout acts on every
  pair of neighbors at any distance. Passing the option raises `TypeError`.
- **`split` has no `tol` argument.** Every cut gives the requested area. Arguments after `strategy` that were passed by
  position move up by one.
- **`SymbolCartogram.to_geodataframe` keeps the index of the input**, as the other cartograms do; it numbered the rows
  from 0 before. A row with several tiles has its label on every tile, and with `level="group"` a group has the label
  of its first row.
- **`landmarks` is a dict of named GeoDataFrames**, and the result has the same names: `landmarks={"cities": cities}`.
  A single table raises `TypeError`. `Cartogram.landmarks` (new) and `Cartogram.get_landmarks` return a dict of GeoDataFrames with the index and
  columns of the input (before, an array of geometries), and `Cartogram.landmark_area_scaling` an array per set. A set
  whose name starts with an underscore is mapped like the others but is not kept in the history of a flow run.
- **Data that is not equal-area is projected before the computation.** With the new default `projection="auto"`,
  longitude and latitude or e.g. Web Mercator input to `create_flow_cartogram`, `create_voronoi_cartogram`,
  `create_noncontiguous_cartogram`, `partition_geometries`, `generate_dot_density`, `compact_coverage` and the symbol
  functions gives areas
  that are those on the earth. Results are in the coordinate system of the input; distances in options are in meters.
  A warning says what
  `"auto"` chose where that is not the coordinates as given. Pass `projection=None` to compute on the coordinates as
  given.
- **`MorphOptions.component_scaling` replaces `prescale_components`.** `component_scaling="prescale"` does what
  `prescale_components=True` did and `"none"` what `False` did; `None`, the default, is unset and behaves as `"none"`.
  Passing `prescale_components` to `MorphOptions` raises `TypeError`, and assigning it raises `AttributeError`.
  `VoronoiOptions.prescale_components` keeps its name.
- **Pre-scaling stops before landmasses overlap.** With `component_scaling="prescale"` and
  `VoronoiOptions.prescale_components`, a landmass that grows stops where it would overlap another one, so it can start
  the morph below its target area; a landmass that shrinks is scaled fully. Before, every landmass was scaled to its
  target area with a `UserWarning` about overlaps. `component_scaling="prescale-exact"` scales every landmass to its
  target area and raises `ValueError` when landmasses overlap by over 1 % of the smaller region. With
  `projection="sphere"`, `"prescale"` also enlarges landmasses, up to where they would overlap another one.
- **`morph_geometries` and the flow cartogram raise for input without a cartogram.** Values that are all zero raise
  `ValueError` (the morph ended without a result before). `morph_geometries` also raises for a null or empty geometry
  and for a region collapsed to a point with a value other than zero, as `create_flow_cartogram` does.
- **One rule for regions without area.** A region of value zero is a polygon collapsed to a point (zero area) in the
  output of `create_noncontiguous_cartogram`, `split`, `shrink` and `partition_geometries`; before, it was an empty
  geometry, or 0.1 % of the area for a zero core fraction of `shrink`. A point polygon is valid input with the value
  zero. With another value, the symbol layouts use its position and the area-based methods raise `ValueError`
  (`generate_dot_density` dropped the value silently). An empty input geometry raises `ValueError` in the symbol layouts,
  `split`, `shrink`, `partition_geometries` and `generate_dot_density`; the symbol layouts failed with a GEOS error and
  the others returned empty parts or no dots.
- **The deprecated names are removed.** `morph_gdf` and `multiresolution_morph` are removed from `carto_flow` and
  `carto_flow.flow_cartogram`; use `create_flow_cartogram` (a ladder is `MorphOptions(grid=LadderSpec(...))`, per-level
  option lists are available through `CartogramWorkflow.morph_multiresolution`). `Cartogram.latest` is removed; use
  `Cartogram.best` (the returned state) or `Cartogram.last` (the last stored snapshot). `CartogramWorkflow.latest` is
  removed; use `CartogramWorkflow.last`. `History.latest()` is removed; use `History.last()`, or `History.best()` for the
  result of the run.
- **`carto_flow.geo_utils.find_adjacent_pairs` is removed.** Use `find_bordering_pairs(geometries, buffer, min_length)`, which
  takes both distances in coordinate units. `find_adjacent_pairs(g, distance_tolerance=t, min_shared_length=m)` is
  `find_bordering_pairs(g, buffer=t, min_length=max(t, m))`; its default `t` is `contact_tolerance(g)`, 0.1 % of the mean
  of `sqrt(area)`. The shared lengths are now the mean of both directions, and a pair whose border is as long as the minimum
  can fall on the other side. New: `carto_flow.geo_utils.mean_region_diameter` and `contact_tolerance`.
- **`CirclePackingLayout`, `CirclePackingLayoutOptions`, `CirclePackingAdvancedOptions` and the layout key `"topology"` are removed.**
  Use `PackingLayout`, `PackingLayoutOptions`, `PackingAdvancedOptions` and the key `"packing"`. Importing an old class name
  raises `ImportError`; `layout="topology"` raises `ValueError` as an unknown layout.
- **The `grid` and `mosaic` symbol layouts are removed; `layout="tiles"` (`TileLayout`) replaces both.**
  - `layout="grid"` and `layout="mosaic"` raise `ValueError`. Importing `GridBasedLayout`, `GridBasedLayoutOptions`,
    `GridMetrics`, `MosaicLayout`, `MosaicLayoutOptions`, `MosaicMetrics`, `HungarianOptions`, `SymbolShape` or
    `SymbolOrientation` from `carto_flow`, `carto_flow.symbol_cartogram` or `carto_flow.symbol_cartogram.layouts` raises
    `ImportError` that names the replacement (`hasattr` raises the same `ImportError`). The modules
    `symbol_cartogram.layouts.grid` and `.mosaic`, and the classes `GridLayoutResult` and `MosaicLayoutResult`, are gone.
    `SymbolShape` and `SymbolOrientation` were stored by the grid options and never read.
  - The options of the two layouts have no counterpart: `extra_tile_rings`, `min_overlap_frac`, `min_one_tile_per_region`,
    `hungarian_options`, and the grid weights (`origin_weight`, `neighbor_weight`, `topology_weight`), `fill_holes`, `fix_islands`. The
    `compactness` of the grid layout is not the `compactness` of `TileLayout`. `tile_size` is `tile_scale` (an area factor) and `morph` is `pre_morph` (default `False`).
  - `plot_tiling` has no `show_pool`, `core_edgecolor`, `ring_edgecolor` or `pool_linewidth`; `show_allowed` and
    `allowed_edgecolor` draw the allowed tiles. `TilingPlotResult.ring_tiles` is removed and `TilingPlotResult.core_tiles` is renamed `allowed_tiles`. `LayoutData.components` and
    `LayoutData.component_labels` are removed.
  - Saved grid and mosaic cartograms still load, as `TileLayoutResult` with `layout_type` `"grid"` or `"mosaic"`.
    All results differ from those of the removed layouts; arrays of tile indices do not carry over. See the 3.0 migration guide.
- **The tilings are generated by [isotile](https://github.com/bright-fakl/isotile), and `tactile` is no longer a dependency.**
  `SquareTiling`, `HexagonTiling`, `TriangleTiling`, `QuadrilateralTiling` and `IsohedralTiling` keep their constructors and
  convenience classmethods. What `generate` returns changes, and with it every grid and mosaic layout:
  - A tile is returned if it overlaps the region (bounds expanded by `margin`) with positive area. The former classes returned
    tiles that lie outside the region (11 % of the tiles in 19 named cases), left holes in triangle and quadrilateral tilings
    of irregular shapes, and returned no tile at all for a region about its own size away from the origin; the isohedral
    class lacked tiles at the boundary in 18 of the 81 types.
  - For tilings with curved edges the overlap with the region is tested with the curved outline of the tile, so a tile whose
    curve reaches into the region is returned although its straight-edge outline does not.
  - The lattice is anchored at the center of the region for all tilings. It was anchored at the lower-left corner of the
    region (square, hexagon), at the origin (triangle, quadrilateral) or at the center (isohedral). The position of the
    lattice relative to the data changes where each symbol is placed; the mosaic calibration now builds its trial tilings
    on the same lattice as its final tiling.
  - The order of the tiles is not part of the interface; the order of the former classes was row by row or lattice by lattice.
    Arrays of tile indices from an earlier version do not carry over.
  - The vertices of a tile polygon run counterclockwise from the first vertex of the prototile; a clockwise polygon passed
    to `TriangleTiling` or `QuadrilateralTiling` no longer gives clockwise tiles. `canonical_tile` keeps the order of the
    polygon that was passed.
  - `HexagonTiling(pointy_top=False)` generates flat-top tiles. It generated pointy-top tiles for both values and drew
    a flat-top symbol.
  - `QuadrilateralTiling` raises `ValueError` for a self-intersecting polygon.
- **`TileAdjacencyType` is removed.** `Tiling.generate(adjacency_type=)` takes the strings `"edge"` (default), `"vertex"`
  or `"vertex-only"`. The enum values were `"edge"` and `"vertex"`, so a call that passed the string works; an import of
  `TileAdjacencyType` raises `ImportError`.
- **The adjacency of curved tiles is exact.** The adjacency of triangle, quadrilateral and isohedral tilings was computed from
  shared vertices within a tolerance, which reported vertex-only contacts of curved tiles as edge contacts (`wavy_square`,
  `scalloped_quad`). It now comes from the lattice table of the tiling type, so the grid layout and the mosaic repairs see the
  true edge neighbors of these tilings.
- **`TilingResult.adjacency` and `TilingResult.vertex_adjacency` are `scipy.sparse.csr_array`.** They were dense boolean
  `numpy.ndarray` of shape `(n, n)`. The sparse matrices are symmetric, boolean and have sorted column indices in every row,
  and they come from isotile's `TileSet.adjacency`. `adjacency[i, j]`, `adjacency.shape`, `adjacency.T`, `adjacency.nnz`
  and `adjacency.toarray()` work. `adjacency.any()`, `len(adjacency)`, `numpy.where(adjacency[t])`, `numpy.array_equal`
  and a column of the matrix as a boolean mask (`values[adjacency[:, j]]`) raise or give a different result. Use
  `adjacency.indices[adjacency.indptr[t]:adjacency.indptr[t + 1]]` for the neighbors of tile `t`, `adjacency.nnz` for the
  number of entries, or call `toarray()`.
  A result loaded with `SymbolCartogram.load` has an empty `adjacency`, as before. The file format of `save` and `load`
  does not change, and files written by earlier versions load. The layouts give the same assignments as before.
- **`Tiling.generate` has no `compute_adjacency` parameter.** The adjacency matrices are always computed; from the lattice
  table they cost about 3 ms at 10,000 tiles, 2 to 3 percent of `generate`. Remove the argument from calls.
- **`generate_grid` and `compute_grid_symbol_size` are removed**, with `symbol_cartogram.grid`. `SquareTiling().generate(bounds, tile_size=...)`
  and `HexagonTiling().generate(...)` return the cells and their polygons.
- **`IsohedralTiling` edge curves are validated.** A curve that makes the prototile self-intersecting raises `ValueError` naming
  the offending edges; it warned and was repaired with `make_valid`, which changed the neighbors of the tiles. A curve for a
  straight (`I`) edge raises `ValueError`; it was ignored.
- **The symmetry of S and U edge curves is enforced by the position of the control points along the curve.** The first half of the
  points is kept and the second half is derived from it. The former rule kept the points with `x <= 0.5`. Curves that have the
  symmetry by position are unchanged, and the 15 presets give the same control points. A spline is sampled at `max(100, 10 m)`
  points for `m` control points (100 before).
- **`IsohedralTiling.to_dict` writes format version 1.1:** `edge_curves` is absent when there are none, `edge_curve_modes` is
  added, and `frame` is added when the frame is not the identity. Files of version 1.0 load.
- **The private attributes of `IsohedralTiling` are gone** (`_PRESETS`, `_ih`, `_type`, `_edge_curves`, `_edge_curve_modes`). The
  isotile tiling is available as `IsohedralTiling.isotile`. `type_info`, `describe`, `find_types`, `available_types`, `from_preset`,
  `list_presets`, `to_dict`, `from_dict`, `save`, `load` and `plot_prototile` remain and call isotile; `plot_prototile` draws with
  isotile's plot and no longer colors the edges by the categorical colors of the style.

- **`TilingResult.plot(color_by="aspect")` colors by the aspect of the tile.** It colored by the rotation angle. The aspect is the
  index of the tile within the cell of the tiling (`aspect / n_aspects` on the cyclic colormap), so a square or hexagon tiling has
  one color. `color_by="rotation"` is the former behavior. `color_by="aspect"` raises `ValueError` for a result without a tile set
  (loaded from a file or rotated).
- **`GridBasedLayoutOptions.rotation` turns the tile lattice about the center of the region, and the tiles cover the region.**
  It generated the tiles on the region and then rotated the tile result about the origin `(0, 0)`: the rotated tiles left the
  corners of the region uncovered, and data far from the origin (projected coordinates) were moved away from their tiles. A layout
  with `rotation` other than 0 gives other assignments than before. `rotation=0` gives the same tiles as without it.
  `TilingResult.rotate` remains a utility about the origin.

### Added

- **Animations draw landmarks and displacement coordinates.** The flow cartogram animations and
  `animate_voronoi_history` draw the landmarks of a result, moving with the map (`show_landmarks`, on by default;
  `landmark_style`). The flow animations draw displacement coordinates as points with `show_coords=True`
  (`coords_style`). Between two cartograms a set is interpolated if both have it with the same number of geometries and
  vertices. The Voronoi animation needs recorded cells (`record_cells=True`) and places the landmarks in every
  iteration, which takes time.
- `create_symbol_cartogram` and `create_layout` take the result of another cartogram, for example of
  `create_flow_cartogram` or `create_voronoi_cartogram`. It stands for the table that its `to_geodataframe()` returns.
  `projection="auto"` continues in the coordinates that the result was computed in, and `create_symbol_cartogram` uses
  the landmarks of the result unless `landmarks` is given.
- **A cartogram result can be passed to `create_voronoi_cartogram`** in place of a GeoDataFrame; it stands for its
  `to_geodataframe()`. With `projection="auto"` the run continues in the coordinates of the result, and on the sphere
  it follows the shortest paths between the points of a flow cartogram. Without `landmarks=`, the landmarks of the
  result are placed in the cells, from where the result left them.
- **`line_tolerance`** of `Cartogram.to_geodataframe`, `to_geojson` and `get_geometry` and of the same methods of
  `CartogramWorkflow`, for flow cartograms on the sphere. The points are the same for all states of a result.
- `shape="square"` and `shape="rectangle"` of the centroid and packing layouts work on the sphere
  (`projection="sphere"`, and `"auto"` for data that covers much of the earth), where they raised before. Each symbol
  is north-up in the projection centered on it, and overlaps are found by a separating-axis test in a flat
  approximation per pair. `aspect="geometry"`, `"bbox"` and `"moments"` read each region in its own projection there.
- A flow cartogram that does not converge warns when regions with a target below one grid cell are still off, and
  gives their number.
- **Center a globe view on geometries.** `view` of `plot_globe` and `to_globe_html` takes a geometry, GeoSeries or
  GeoDataFrame as well as `(longitude, latitude)`, and centers on it.
- **Draw any map plot as a globe.** The new `orthographic(center)` returns the orthographic coordinate system centered
  on such a point or geometries, to pass as `projection`. Plots and animations with an orthographic `projection` cut the
  shapes off at the horizon, and `plot_tiling` of a tile layout on the sphere draws an ocean disk and a graticule.

- **`CentroidLayout(shape="rectangle")` and `PackingLayout(shape="rectangle")` place rectangles with one aspect ratio.**
  The ratio (width / height, default 1) is the new argument `aspect` of `create_layout` and `create_symbol_cartogram`; each
  rectangle has the area of the circle it replaces, so its area stays proportional to the value. `shape="square"` is
  the rectangle with the aspect 1 under its own name and gives the same positions as `shape="rectangle"`; its canonical symbol
  stays `SquareSymbol`, and the new `RectangleSymbol(aspect)` is kept by `serialize` and `from_serialized`. An `aspect` of 1
  is accepted everywhere; another value raises `ValueError` for `shape="square"`, for circles and for layouts without an
  aspect ratio (the class attribute `supports_aspect`).
- **The option `push_rule` of the centroid and packing layouts sets the line along which overlapping squares and rectangles
  are pushed apart.** `"axis"` (default) uses the coordinate axis on which the offset between the centers is largest relative
  to the extent of the pair, `"axis_min"` the axis with the smaller penetration, and `"line"` the line between the centers.
  `"axis"` and `"axis_min"` are the same for squares, and circles ignore the option. The results of circles and of squares with the default are unchanged.
- **`aspect` takes one ratio per region.** Besides a number, `aspect` of `create_layout` and `create_symbol_cartogram` is
  the name of a column, an array with one ratio per row, or a ratio derived from the polygon of each region:
  `"geometry"` (bounding box of the largest polygon of the region, not clipped), `"bbox"` (bounding box of the whole
  region) and `"moments"` (second moments of the area), the last two clipped to 1/3 to 3. Rectangles of different ratios
  keep the area that the value gives; the centroid and packing layouts separate them with the extents of each pair.
  `LayoutResult.aspects` holds the ratio of each symbol (None when all share one), `symbol_of(i)` gives its
  `RectangleSymbol`, and `serialize` and `from_serialized` keep the ratios. The derived ratios raise for point input, and
  every ratio other than 1 raises for squares, circles and layouts without an aspect, as a
  single ratio does. Results with a number, and of circles and squares, are unchanged.

- **Tile layout on the sphere.** `create_symbol_cartogram(..., layout="tiles", projection="sphere")` gives every region
  one tile of a hexagon grid of the earth: `10 * (m * m + m * n + n * n) + 2` tiles with 12 pentagons, one on each pole,
  of nearly equal area and with edges along great circles. `tile_scale` sets the tile count in steps, `rotation` turns
  the grid about the polar axis, neighbors across longitude 180 count, and `tiles_gdf` and `regions_gdf` are in longitude
  and latitude. `offset` and a tiling other than the hexagon and square raise `ValueError` on the sphere.
- **`plot_tiling` for the tile layout on the sphere.** It draws every tile of the grid, used or not, in Equal Earth with
  the symbols on top, or in the coordinates of its `projection` argument, also for a saved and loaded result.
- **`tile_count`, `group_by` and `compactness` for the tile layout on the sphere.** More than one tile per region and
  groups of regions work as on the plane: the allocation, the transport of tiles to the parts of a region or group and
  the repair of split groups are the planar ones, with great-circle distances. A region or group of several separate
  parts gets tiles near each part, also across longitude 180.
- **`components` and the coast term for the tile layout on the sphere.** `components="connected"` and `"spaced"` set the
  land masses against the block of the largest one along great circles, as on the plane. The tile layout with one tile
  per region leaves the coast side of a coastal region unused as on the plane, with the direction of the coast taken at
  each tile; results of that case on the sphere change. The push of regions along straight lines of the lattice stays
  off on the sphere. `rotation` repeats every 72 degrees.
- **`pre_morph` for the tile layout on the sphere.** `TileLayout(pre_morph=True)` deforms the regions by a flow cartogram
  on the sphere, with the area of each in proportion to its tile count, and assigns tiles by the deformed regions, as on
  the plane; the land masses and the usable tiles follow the input. If the morph fails or returns an empty shape, a
  warning says so and the input regions are used. A morph that stops before the areas reach their targets (on the
  plane as well) warns and names `MorphOptions(n_iter=...)`; the result is unchanged. `TileMetrics.pre_morphed` is set. `pre_morph` raises `ValueError` for point input, on the plane too (the points have no area to
  deform). Results without `pre_morph` and on the plane are unchanged.
- **`Layout.sphere_on_auto` and `resolve_projection(auto_sphere=)`.** A layout with `sphere_on_auto = False` is computed
  on the sphere only with `projection="sphere"`; `"auto"` uses the Equal Earth projection for data of the whole earth.
  The default is `True`.
- **`split` and `partition_geometries` cut at any angle.** `direction` also takes a number: the direction in degrees,
  counterclockwise from the x axis, in which the parts follow each other. 0 is `"vertical"` and 90 `"horizontal"`.
- **`split` can arrange the parts like given points, and cut slices.** `positions=`, one point per part, orders a treemap
  split so that parts stay on the side of each other that their points are. `strategy="radial"` (also in
  `partition_geometries`) cuts slices around the centroid, like a pie chart. `strategy="radial_treemap"` is a treemap
  in polar form that cuts by angle and by ring, with `cuts=` and `first_cut=`.
- **`position_colors` colors regions by where they are.** One color per region, blended from four corner colors, to plot
  a cartogram of the same rows and see where each region went; `by=` colors each group on its own.
- **Grouped cartograms.** `create_grouped_cartogram` makes a flow, Voronoi, symbol or non-contiguous cartogram of
  groups of regions, such as states, and moves the regions, lower levels and landmarks along with their group.
- **`subdivide` fills every shape with its children**, as a weighted Voronoi cartogram or a proportional split, with
  `by_position=True` arranged like the input. Its output can be the parents of a next call.
- **Landmarks in non-contiguous cartograms and `explode_geodataframe`.** `landmarks={name: GeoDataFrame}` is scaled
  or moved with its region.
- **Landmarks in non-contiguous cartograms on the sphere.** `landmarks=` works with `projection="sphere"`, and with
  `"auto"` for data that is computed on the sphere; so do grouped cartograms with `"noncontiguous"`.
- **Point input for symbol cartograms.** `create_symbol_cartogram` and `create_layout` take point geometries with a
  `boundary`, the area to work in. The positions are the points, the neighbors are the Gabriel graph of the points
  limited to the boundary, and symbol sizes are normalized to the area of the boundary and the number of points.
  Neither the sizes nor `collapse_group` depend on the areas of Voronoi cells. A layout with the class attribute
  `needs_point_polygons = True` (the tiles layout) gets one polygon per point: the part of the boundary closest to the
  point (`"cell"`, default), or with `point_shapes="disk"` a disk around the point. The other layouts get no polygons,
  and `point_shapes` raises for them. The tiles layout takes its tile size from the area of the boundary.
  With `projection="sphere"` (packing and centroid layouts) the `boundary` is optional and defaults to the whole earth;
  the positions are the points, the neighbors are the Gabriel graph of the points by great-circle distance limited to
  the boundary, and `projection="auto"` decides from the extent of the boundary, or of the points without one.
- **Landmarks in symbol cartograms.** `create_symbol_cartogram(..., landmarks=...)` returns points or polygons, such as
  cities or subdivisions, placed in the symbols of their regions; `result.landmarks` holds them by name. `landmarks` of
  `create_voronoi_cartogram` takes polygons as well as points.
- `VoronoiCartogram` and `NoncontiguousCartogram` have `save` and `load`. `Cartogram.load` keeps the name of the
  index.
- **`MorphOptions(component_scaling="flow")`.** The separate landmasses of the input grow and shrink as whole shapes
  while the map is morphed, and the flow moves area only between the regions within a landmass. A polygon that shares no
  border with another and does not lie close to a polygon of its own region is a landmass of its own; input with one
  landmass is morphed as before. `component_strength`, `component_blend_width` and `component_reach` set how much of a
  size change the scaling carries out and how far it reaches. In the plane on one grid or a ladder of grids, and with
  `projection="sphere"`. `Dx`/`Dy` and `anisotropy` shape the flow between the regions, not the
  scaling. It takes
  more time than the plain morph. With `save_internals`, `rho` is the
  density of the regions, `rho_flow` the density the flow solver works on, and `vx_scaling` and `vy_scaling` the
  scaling's part of `vx` and `vy`. `Cartogram.components` gives the landmass of every
  polygon. After a `premorph` with `"flow"`, `create_voronoi_cartogram` skips its own
  pre-scaling.
- **A warning when pre-scaling makes components overlap.** Components are scaled without regard to each other.
  The symbol functions with `pre_scale=True` and `prescale_connected_components` now issue a `UserWarning` that names
  the rows when geometries of different components overlap afterwards by over 1 % of the smaller one; their results
  are unchanged. `component_scaling="prescale"` issues it only for overlaps that stopping the growth cannot prevent.
  `prescale_connected_components` has a new argument `overlap` (`"warn"`, `"limit"` or `"raise"`).
- **Symbol cartograms on the sphere.** `create_symbol_cartogram(..., projection="sphere")` and
  `create_layout(..., projection="sphere")` place the symbols of the packing or the centroid layout on the whole earth:
  without overlap across longitude 180 and the poles, each drawn with its area on the earth, in longitude and latitude.
  `compactness` pulls along great circles toward the weighted mean direction. `expansion` applies when the symbols
  lie within a hemisphere.
- **Landmarks in symbol and Voronoi cartograms on the sphere.** `landmarks=` works with `projection="sphere"`, and with
  `"auto"` for data that is computed on the sphere, across longitude 180 and the poles.
- **`compact_coverage` takes a result.** A flow or Voronoi cartogram or a compaction can be passed in place of its
  table. With `projection="auto"` it stays in the coordinates it was computed in; on the sphere, a flow cartogram or a
  compaction passes its points and borders on.
- **`compact_coverage` accepts a target value of zero and point polygons.** A region with `target_areas` value zero
  shrinks as far as its borders allow and loses its islands; before, a `ValueError` was raised. A row that is a polygon
  collapsed to a point stays a point and moves with the region around it.
- **`compact_coverage` moves landmarks along with the map** (`landmarks=`, points). A point of a region stays inside
  that region; positions are approximate.
- **`create_voronoi_cartogram` places landmarks in the cells** (`landmarks=`, points; `result.landmarks`). A point of a
  region ends in its cell, with the orientation of the region kept; positions are approximate.
- **`create_voronoi_cartogram` accepts a weight of zero.** The region ends as a polygon collapsed to a point where its
  generator ends, and the other cells share the area by their weights; before, a `ValueError` was raised. A point
  polygon is accepted as input. At least one weight must be positive.
- **Tilegram documents: hand-edited tiles go back into a tile map.** `SymbolCartogram.to_tilegram()` writes the tiles of
  `layout="tiles"` as a JSON document, `apply_tilegram(document)` returns a new cartogram with the edited assignment and
  recomputed metrics, and `SymbolCartogram.from_tilegram(document)` builds a cartogram from a document of any producer.
  `carto_flow.symbol_cartogram.tilegram_schema()` returns the JSON Schema; the format has its own documentation page.
- `SymbolCartogram.save()` keeps the tile data of a tile layout (tile set, tile adjacency, tile counts, metrics, region table), so a cartogram read back with `load()` has the same layout result as the computed one and supports `to_tilegram` and `apply_tilegram`.
- **Areas on the earth.** `carto_flow.geo_utils` has `equal_area_crs` (cylindrical and azimuthal equal-area
  coordinate systems), `to_lonlat` (projected geometries to longitude and latitude with unchanged areas, split at the
  antimeridian), `geodesic_area`, `check_geodesic_areas` and `area_distortion`. See the how-to page
  [Cartograms for global data](https://bright-fakl.github.io/carto-flow/how-to/global-data/).
- **`equal_area_crs("laea", data=gdf)`** centers the projection on the data.
- **`projection=` on the cartogram functions.** `create_flow_cartogram`, `CartogramWorkflow`,
  `create_voronoi_cartogram`, `create_noncontiguous_cartogram`, `partition_geometries`, `generate_dot_density`,
  `compact_coverage`, `create_symbol_cartogram` and `create_layout` take `"auto"` (default), an equal-area coordinate system, `"sphere"` or `None`. Results record the
  projection that was used.
- **`projection=` on plots and animations.** Results are drawn in an equal-area projection by default (the one of the
  computation, or Equal Earth for the sphere); another coordinate system or `None` (that of the input) can be given.
- **`premorph` in Voronoi cartograms on the sphere.** `create_voronoi_cartogram(..., premorph=True)` and a
  `MorphOptions` work with `projection="sphere"` and with `"auto"` for data computed on the sphere: the flow cartogram
  runs on the sphere and the cells start from the morphed regions. `VoronoiOptions.prescale_components` works with it.
  `VoronoiOptions.generator_anchor` holds the generators near their starting positions; `None` is 0.25 with `premorph` and area control, and 0 otherwise. A `premorph` whose flow
  cartogram does not converge, on the sphere or in a plane, warns and suggests more iterations or a
  `component_scaling`.
- **Cartograms on the sphere.** With `projection="sphere"`, or with `"auto"` for data of the whole earth, the flow
  cartogram, the Voronoi cartogram and the compaction are computed on the sphere, across longitude 180 and the poles;
  the noncontiguous cartogram, partitions and dot density maps treat each region in its own equal-area projection.
  The compaction keeps landmasses from moving onto each other.
- **Rotatable globes.** `to_globe_html` writes an HTML page with a globe of any result that turns, zooms and shows values
  on pointing; the page loads d3 from a public CDN.
- **Globe views.** `plot_globe` draws any cartogram result or GeoDataFrame, polygons or points, as an orthographic globe:
  the far side is cut off, cuts at longitude 180 are not drawn as borders, and a second call on the same axes adds a layer.
- **Flow cartogram on the sphere.** With `projection="sphere"`, the input is converted to a cylindrical equal-area plane
  of the sphere, regions on both sides of longitude 180 are neighbors, the velocity is solved with the Laplace-Beltrami
  operator of the sphere on a longitude-latitude grid, and vertices move on the sphere, across longitude 180 and the
  poles: a region on a pole, such as Antarctica, can leave it and grow or shrink like any other region, and a region that
  reaches from one pole to the other can come to enclose both. `grid` is the number of cells around the equator and must
  be even. `component_scaling="prescale"` scales each group of touching regions toward its target area before the morph, in
  the equal-area projection centered on the group, so that a group that has to shrink, such as Antarctica, does not end
  as a filament.
- **Landmarks and displacement coordinates on the sphere.** `landmarks=` (points, lines and polygons) and
  `displacement_coords=` (points, grid or mesh) are carried by the flow: every vertex of a point or line moves on the
  sphere by the velocity at its position, across the poles and longitude 180, and a polygon moves like a region.
  Landmarks move with their group under `component_scaling="prescale"`, and so do the displacement coordinates with
  `prescale_coords=True`. `Cartogram.get_landmarks` and `get_coords` return the coordinate system of the input; in
  longitude and latitude, lines and polygons are split at the antimeridian, points are wrapped to (-180, 180], and the
  grid and mesh formats keep their shape with longitudes that continue from the input. `landmark_probes` and
  `uniform=True` are not supported on the sphere.
- **Warning for a projection that is not equal-area.** `validate_geometries`, and the cartogram functions that call it,
  warn when the ratio of true area to planar area differs by more than 2 % between the regions.
- **`compact_coverage` makes the regions of a polygon coverage rounder while they keep their areas.** Borders and coasts
  move as if under surface tension; `strength` and `coast_pull` set how far, and `adhesion` (between -1 and 1,
  default 0) the cost of a shared border: `1 - 0.8 * adhesion` stretches of coast, so neighbors part along the coast
  at -1 and the map rounds into one lump at 1. `coast_floor` (between 0 and 1, default 0, off) keeps a minimum coast
  for every coastal region: `coast_floor` times its input share of coast times the circumference of a disk of its
  target area. Coast below the floor is penalized as much as coast tension rewards shortening it, so the floor holds
  with a small shortfall. All parameters after `strength` are keyword-only. The requested parameters are reached in five continuation steps. A border that tension shortens to `release` times the square root of the smaller area (default 0.05) is
  released, and an arm whose walls tension pulls closer than half that is cut, so some neighbors change; the last land
  connection between two regions is kept unless `allow_split=True`. The keyword `target_areas` adjusts areas that are
  already close, for example after a flow cartogram. The module is `carto_flow.compaction`.
  It returns a `CompactedCoverage` with the regions (`to_geodataframe()`), the landmarks and the area errors.
- **`to_geojson(path=None, ...)` on every cartogram result** (`Cartogram`, `CartogramWorkflow`, `SymbolCartogram`,
  `VoronoiCartogram`, `NoncontiguousCartogram`) returns the rows of `to_geodataframe` as GeoJSON text, or writes them to
  `path`. It takes the arguments of `to_geodataframe`. The coordinates stay in the CRS of the cartogram, which is written as the
  `crs` member (the EPSG URN, or the WKT string for a CRS without an EPSG code); GDAL, GeoPandas and GIS software read it.
  `to_wgs84=True` converts the coordinates to WGS 84 as RFC 7946 requires and writes no CRS.
- **`TileLayout` (`layout="tiles"`), one tile layout for one tile per region, `tile_count` and `group_by`.** With one tile
  per region, a shape-aware linear assignment followed by seeded simulated annealing keeps neighbors in contact and close to their direction,
  coastal regions on the coast and land parts apart, with nearby small islands allowed to touch, and avoids enclosed unused tiles over land. With `tile_count` or
  `group_by`, it first allocates the usable tiles from the silhouette of each land part, with `compactness` setting their
  number on the geometric scale `n * (m / n) ** (1 - compactness)` (default 0.75; 1 uses exactly the needed tiles), and
  `components` (`"separate"`, `"connected"`, `"spaced"`) setting how land parts relate. It then assigns tiles by exact
  optimal transport with a reserve that leaves unused tiles on the edge of the allowed set, followed by a swap search and
  chain moves that keep each region or group in one piece, which is not guaranteed at `compactness=1`. A region only uses
  tiles of its own land part. `pre_morph=True` assigns by a flow cartogram of the input. The result is a
  `TileLayoutResult`. New `carto_flow.geo_utils.find_bordering_pairs` finds neighbors by shared border length. See
  [Tile Layout Algorithm](explanations/symbol-cartogram-tile-layout.md).

- **`TileLayout` draws symbols from the sizes of the tiles for one tile per region, `tile_count` and `group_by`.** Symbols were
  drawn from the sizes of the regions, so the size normalization and `tile_size_expansion="shared"` had no effect. The default
  tile has the area that makes the tiles cover the input (the area of the geometries divided by the number of tiles) whatever
  `size_reference` is, and a symbol is drawn at its size from the pipeline relative to that tile: with `"max"` (the
  default of this layout, as for the grid layout) the largest symbol fills its tile, with `"mean"` the symbol areas sum to the
  area of the geometries and the largest symbols are larger than their tiles. `tile_size_expansion="shared"` with `tile_count`
  gives each symbol of a region with k tiles `1 / k` of the area (`1 / sqrt(k)` of the radius) of the symbol of a region with
  one tile. The new option `tile_scale` (default 1.0, a
  factor on the tile area) changes the tiles and the symbols together: a symbol keeps its area relative to its tile. A larger
  tile gives a rounder, more spread-out layout and a different assignment. `TileMetrics.tile_size` stays a length.
  Layouts with default options are unchanged.

- **`compactness` and `components` of `TileLayout` apply to one tile per region.** They applied only with `tile_count` or
  `group_by` and warned that they were ignored otherwise. `compactness` is now `float | None`: None is the default of the
  input, 0.75 with `tile_count` or `group_by` as before, and 0 with one tile per region. With one tile per region, 0 and
  `components="separate"` restrict nothing and give the layout of earlier versions; a larger `compactness`, or `"connected"` or
  `"spaced"`, runs the allocation of the tile-count path and limits each region to the usable tiles of its own land part.
  Layouts with default options are unchanged.

- **`TileLayout` results list the symbols in input row order and carry `group_index` with `tile_count`.** The symbols
  followed the tile index, so `symbols` row i was not input row i, and `get_displacement_vectors()` and `plot_displacement`
  paired symbols with the wrong regions (and raised `ValueError` with `tile_count`). `get_displacement_vectors()` and
  `plot_displacement` now take the origin of each symbol from `source_indices`, which also fixes them for `MosaicLayout`
  with a tile count. With `tile_count`, `group_index` is the region of the symbol; it was missing.

- **`TileLayoutResult` has one field `allowed_tile_indices` and `plot_tiling` takes `show_allowed`.** The tiles the layout
  was allowed to use were stored twice, as `core_tile_indices` and `pool_tile_indices`; both are replaced by
  `allowed_tile_indices`. `plot_tiling` of a tile result marks them with `show_allowed=True` and one edge color
  `allowed_edgecolor`, in place of `show_pool`, `core_edgecolor`, `ring_edgecolor` and `pool_linewidth`. `TileLayoutResult` no
  longer derives from `MosaicLayoutResult`, and `TileLayout` no longer imports code of the mosaic layout. Results of
  `GridBasedLayout` and `MosaicLayout` are unchanged.

- **A saved grid or mosaic cartogram loads as a `TileLayoutResult`.** `SymbolCartogram.load` and
  `LayoutResult.from_serialized` return a `TileLayoutResult` for `layout_type` `"grid"` and `"mosaic"`, with `layout_type`
  kept. `plot`, `restyle` and `plot_tiling` work; metrics and `tiles_gdf` are not stored in the file and are not restored,
  and nothing is recomputed.

- **`rotation` and `offset` options of `GridBasedLayout` and `MosaicLayout`.** `rotation` is in degrees, counter-clockwise, about
  the center of the covered region (the mosaic layout had no rotation). `offset=(u, v)` shifts the lattice by `u` and `v` times
  its two translation vectors; it is periodic, and the default `(0, 0)` is the lattice anchored at the region center. The
  mosaic calibration uses them in its trial and its final tilings.
- **`Tiling.rotated(angle)` and `Tiling.with_offset((u, v))`** return a copy of a tiling with the lattice rotated about the
  center of the region that `generate` covers, or shifted by a fraction of the translation vectors.
- **`TilingResult.tile_set`** is the `isotile.TileSet` of the generated tiles (cell and aspect of each tile, the tiling), in the order
  of `polygons`. It is `None` after `TilingResult.rotate` and for a result loaded from a file.
- **`IsohedralTiling.isotile`** is the underlying `isotile.IsohedralTiling`.
- **`adjacency_type="vertex-only"`** in `Tiling.generate`: tiles that share a vertex and no edge.

- **The stall rule follows the regions that are still above the tolerance (`MorphOptions.wait_for_lagging_regions`, default True).** The
  mean error is dominated by regions that are already close and the max by one region, so a group of lagging regions could
  improve steadily while the run was ended as stalled. A third component of the rule judges the lagging error (the total log2
  error of the regions in excess of `max_tol`, plus the excess of the mean over `mean_tol` times the number of regions), and
  the best iterate is the one with the lowest lagging error. A run whose lagging regions stop improving still stalls and
  `n_iter` bounds the run. In a multiresolution morph with one set of options only the finest level follows the lagging
  regions. `wait_for_lagging_regions=False` restores the earlier rule.
- **`MorphOptions.area_tol_cells` stops a morph early when small regions are small enough in absolute terms.** A region whose
  area is within that many grid cells of its target counts as on target in the convergence test, the stall rule and the choice
  of the best iterate (the condition is `relative error < max_tol` OR `area difference <= area_tol_cells` cells). It is not an
  accuracy option: the morph ends earlier, and excused regions can keep a large relative error. The reported errors stay the
  relative errors, and `Cartogram.n_unresolved` counts the excused regions above `max_tol`. In a multiresolution morph the
  tolerance is the same area at every level. Default 0 (off).
- **A stalled morph says how to continue.** `CartogramWorkflow.morph` and `morph_multiresolution` warn when the run ends
  stalled: `workflow.morph(stall_patience=None, n_iter=N)` continues from the best iterate with the stall rule off.
- **A `PlotStyle` can be saved and loaded.** `PlotStyle.to_dict` / `from_dict` and `PlotStyle.save` / `load` (JSON) make styles
  portable; a colormap is stored by name or, if matplotlib does not have it, as its colors.
- **`Cartogram.save` and `Cartogram.load` keep the vertex lineage** of `validity="repair-crossings"` and `"repair-quadtree"` runs, so a loaded
  cartogram can lift coordinates and take part in `align_vertices`. Files saved earlier load without a lineage.
- **`max_segment_length` densifies the boundaries of the geometry loaders at load time.** `load_us_census`, `load_world` and
  `load_us_states` take `max_segment_length`: no straight segment of the result exceeds it, and the two sides of a shared
  boundary get identical vertices. The unit is the one of the CRS: meters for the census data, degrees for the world and
  US states datasets, which are in EPSG:4326. Densifying in degrees before projecting follows the graticule, so a border
  along a parallel curves correctly (3.5 km off the chord on 6 degrees of the 49th parallel in EPSG:5070). The bundled
  census geometries have segments of at most 5 km, which is too sparse for flow cartograms of districts and counties; 1000
  is a good value for counties (194,000 vertices at 5 km, 769,000 at 1 km).
- **A warning when the input segments are too long for the expected stretch.** A segment grows with the linear enlargement
  of its region, so on input with strongly enlarged regions the straight edges between sparse vertices cross where polygons
  are narrow, which leaves invalid output polygons and raises the error of the coarse levels of a ladder. `create_flow_cartogram`
  and `CartogramWorkflow` now estimate the enlargement of every region from the ratio of its target to its current area and warn
  when more than 0.5 % of the segments are expected to exceed 4 cells of the finest grid, with the `max_segment_length` to
  pass to `densify_coverage`. On the 3,108 counties a ladder from 256 cells reaches 1.5 % mean error instead of 4.2 % with
  segments of 1 km instead of 5 km, and the invalid polygons fall from 321 to 144; the bundled states do not warn.
- **`load_us_census(level="county")` loads the 3,108 contiguous counties** (3,221 with `contiguous_only=False`) from a bundled ACS 2020
  snapshot, with the same population, race and poverty columns as the other levels plus `County Name`. The snapshot is
  coverage-simplified at 1000 m and densified to 5 km segments like the state and district levels.
- **`PackingLayout(shape="square")` packs squares.** The packing simulator treats the symbols as axis-aligned squares with
  the area of the circles: the distance of a pair is the larger axis offset, and overlaps and contacts are resolved
  along that axis, so squares touch along flat edges and slide along each other. The topology, neighbor and compaction forces
  are those of the circle layout. On the census snapshot the squares keep 0.62 of the neighboring pairs close (circles: 0.63).
  The default `shape="circle"` gives the same positions as before.
- **`CentroidLayout(shape="square")` places squares that sit flush.** The layout separates axis-aligned squares with the
  area of the circles (along the axis with the smaller penetration), and its canonical symbol is a square, so squares drawn
  on it leave no gaps and no overlaps. With `spacing=0` the edges touch. The default is `shape="circle"`; a gallery example
  compares the two.
- **`validate_geometries` checks the input of a cartogram.** `carto_flow.geo_utils.validate_geometries(gdf, values, coverage=...)`
  returns a `GeometryReport` with errors (null, empty and invalid geometries, with the reason from
  `shapely.explain_validity`; values that are not finite or are negative), warnings (coordinates in longitude and latitude; polygons that overlap or
  whose shared edges do not match) and information (repeated consecutive vertices). Every issue names the rows by index
  label. `create_flow_cartogram`, `CartogramWorkflow`, `create_voronoi_cartogram` and `create_noncontiguous_cartogram`
  run it first and take `validate=False` to skip it.
- **`MorphOptions(validity="repair-crossings")` keeps the flow cartogram's output polygons from self-intersecting.** Vertices move
  individually, so a region squeezed into a strip narrower than the vertex spacing ends with crossing boundary segments. Every
  `validity_repair_every` windows (default 10; a window is the span between two recomputes of the velocity field) and when the
  run ends, a crossing test over all regions finds the crossing segments. Each is split at the midpoint of its chord at the start
  of the span, and the new vertex is moved through the recorded steps of the span, so it lies on the path the flow gives it; the
  new segments are tested again for at most 14 rounds. No input vertex is moved or removed, the two sides of a shared boundary
  get identical vertices, and the returned best iterate is checked as well. The fields of a span are stored as float32 and a span
  ends early when they reach `validity_memory_mb` (default 128 MB; the memory of the check is bounded by this value plus one field,
  independent of `recompute_every` and `validity_repair_every`; both options apply to `"repair-crossings"` only). The output has more vertices than the
  input: `Cartogram.vertex_lineage` records the insertions and `Cartogram.lift_coordinates` lifts the coordinates of the input, or
  of an earlier snapshot, to the vertex set of the returned geometries. Regions that stay invalid (a fold of the flow itself,
  zero-width features, a hole that leaves its shell) are listed in `Cartogram.invalid_regions`. The number of inserted vertices is capped
  at `max(5000, n // 100)` for `n` input vertices; when a check reaches the cap, the run warns and continues without repair. The
  default `validity="check"` only checks the validity of the output, as before, and changes nothing else. The crossing test is public as `carto_flow.geo_utils.find_crossing_segments` and `find_crossing_pairs`.
- **`MorphOptions(validity="repair-quadtree")` keeps the flow cartogram's output polygons from self-intersecting with a piecewise-affine map.** The method is based on the line densification of Miaji et al. (arXiv:2511.08121).
  At every recompute of the velocity field (a window) a graded quadtree is built from the density and its leaves are triangulated as
  fans. Vertices are inserted where region boundaries cross an edge of the triangulation, so that every segment lies inside one
  triangle; during the window only the nodes of the mesh are advected through the field and the vertices move with the affine map of
  their triangle. Segments cannot cross while no triangle is inverted, so input whose segments are much longer than the grid cells,
  where the crossing test of `validity="repair-crossings"` cannot catch the crossings, stays valid. The mesh is kept for the following windows
  and rebuilt after a repair or when a triangle has shrunk to a small fraction of its area. A leaf squeezed into a sliver with a
  reflex corner has its fan center moved to the centroid of its kernel, the nodes of a leaf that still inverts are limited, and an
  inversion that survives is counted and reported with a warning at the end of the run. Inserted vertices that lie on the chord of
  their neighbors are removed again when the chord crosses no segment and no small ring lies within the tolerance (a heuristic that
  looks at rings of at most 64 vertices). No input vertex is moved or removed; the output has more vertices than with
  `validity="repair-crossings"` and the method takes more time. It stores no velocity fields, so `validity_repair_every` and
  `validity_memory_mb` apply to `"repair-crossings"` only. `Cartogram.vertex_lineage` now records removals as well as insertions
  (`RemovalRound`), `VertexLineage.lift` takes a `state` when a vertex count is shared by two states of the run, and the returned
  best iterate keeps its own vertex set, with the lineage ending at it.
- **Animations of cartograms with inserted vertices.** With `validity="repair-crossings"` the snapshots of a run and the outputs of
  different morphs have different vertices, which linear interpolation cannot handle. `animate_morph_history(...,
  interpolation="linear")` now lifts every snapshot to the vertices of the returned geometries when the snapshots have
  different numbers of vertices, and raises a `ValueError` that names a snapshot that cannot be lifted. `Cartogram.lift_geometries`
  lifts the geometries of the input or of a snapshot to the vertex set and ring structure of the returned geometries.
  `align_vertices(sources)` re-samples the outputs of two or more morphs of the same input (cartograms or workflows, with or
  without lineage) on the union of their vertex positions along the input rings, so that `animate_geometry_keyframes` can
  interpolate between them; every output keeps its shape, area and validity. `animate_geometry_keyframes` raises a
  `ValueError` that points to both when the precomputed animation of colored polygons gets keyframes with different numbers
  of vertices (it raised a broadcast error). With `validity="repair-quadtree"` the lineage ends at the returned best iterate:
  `lift_geometries` takes the `state` like `lift_coordinates`, the animation with `interpolation="linear"` ends at the best
  iterate, and `through="last"` raises a `ValueError` that names the first snapshot after it.
- **`PlotStyle` sets the look of the flow plots and animations in one place.** The surface
  and text colors, the boundary, one palette per data role (sequential, diverging,
  categorical), the color scale and the colorbar are fields of a frozen `PlotStyle`, with
  a matplotlib `rc` dict for the generic settings (`PlotStyle.from_mplstyle` reads a
  matplotlib style sheet). The built-in styles are `"default"`, `"dark"` and `"classic"`
  (the look before styles). `style=` selects a style for a call, `style_context(...)` for a
  block, `set_style(...)` for the session, `register_style(name, style)` adds one and
  `unregister_style(name)` removes one (registered styles live in the memory of the process; the
  how-to shows how to register them at startup);
  an argument of the call wins over the style. `Cartogram.plot`, `plot_cartogram`,
  `plot_comparison`, the field and convergence plots and all the `animate_*` functions take
  `style=`. The role of the data is decided by the data: `"errors_pct"` and any data with
  `center=` are diverging (symmetric around the center), text, categorical and boolean
  columns (or `categorical=True`) are categorical, the rest is sequential. `norm=` (a
  `Normalize`, or `"linear"`, `"log"`, `"auto"`) is accepted by `Cartogram.plot`,
  `plot_cartogram`, `plot_comparison` and the animations of geometry, with `center=` and
  `categorical=`; a logarithmic colorbar has ticks at 1, 2 and 5 per decade in real
  numbers (`1M`, `2M`, `5M`). `save_animation` saves the frames with the surface of the
  figure. Styles combine: `a | b` (or `a.merge(b)`) is a style in which what `b` sets wins
  (the `rc` dicts, palettes and channels merge field by field), and `style=`,
  `style_context` and `set_style` take a sequence of styles or names, merged in order. A
  `vmin` or `vmax` in the call fixes a linear normalization in the plots (with `norm="log"`
  they are the limits of the logarithmic scale), and `norm="linear"`,
  `color_scale="linear"` or `log_span` keep a linear scale for data that spans more than one
  decade.
- **The Voronoi and proportional plots take `style=` too.** `VoronoiCartogram.plot`,
  `plot_cartogram`, `plot_comparison`, `plot_compactness`, `plot_displacement`, the topology and
  convergence plots and `animate_voronoi_history`, and `plot_partitions` and `plot_dot_density`,
  use the surface, the palettes by data role (the categorical colors for the cells of
  `facecolor=None` and for categories, `RdYlBu_r` symmetric around 0 for `"area_error_pct"`,
  the sequential palette for numeric data), the boundary and the colorbar of the style, and
  take `norm=` (the Voronoi plots also `center=` and `categorical=`), `legend_kwargs=` and
  `legend_label=`. The edge color and width default to the style, then to the former values
  (black and 0.4 for the Voronoi cells, white and 0.5 for the partitions). A `PlotStyle` has the new
  fields `reference_facecolor`, `reference_edgecolor`, `reference_linewidth` and `reference_alpha` (the
  context layer: the base of a dot density map, the complement of `plot_partitions`) and
  `annotation_size` (the labels of the Voronoi cells). `save_animation` of the Voronoi module saves
  the frames with the surface of the figure.
- **The symbol plots take `style=` too.** `SymbolCartogram.plot`, `plot_symbols`, `plot_comparison`,
  `plot_adjacency`, `plot_adjacency_heatmap`, `plot_tiling` and `plot_displacement` use the
  surface, the palettes by data role (categorical colors for categories, the sequential palette for
  numbers, the diverging palette with `center=`), the colorbar and the boundary of the style. The
  fill, edge and label colors take their palette from the style unless `cmap` is given; the
  channels `fill`, `alpha`, `edge`, `linewidth` and `label` of a style set the default value or, with
  `range=`, the output range of the data-driven alpha, line width and label size. `hatch_cycle` of a
  style sets the hatch patterns of the categories, and the reference fields set the tiles of
  `plot_tiling`. `plot_symbols` takes `center=`
  and `categorical=`; the original panel of `plot_comparison` takes the palettes of the style and `cmap`, `center`,
  `categorical` and `norm` of the call. The colorbars of the adjacency plots follow the colorbar of the style.
- **A `PlotStyle` sets the colors of the diagnostic overlays.** The new fields `series_color` (the
  convergence curve, the cells and centroids of the Voronoi animation), `accent_color` (displacement
  targets, violated adjacency, the final value of the convergence plot, the displacement arrows of the
  symbol plot, the extra-ring tiles of `plot_tiling`), `positive_color` (the convergence mark, reassigned
  cells) and `highlight_color` (satellite cells, the core tiles of `plot_tiling`) are set by the
  `"default"` and `"dark"` styles and unset in `"classic"`, which keeps the former colors. The base
  layers of the Voronoi displacement, topology and repair plots use the reference fill and the axes edge
  color of the style, and the nodes of `plot_adjacency` the stroke color. `PlotStyle.pick(name, default)`
  returns a field or the default. `VelocityPlotOptions.color` is `None` by default and takes the
  accent color of the style (in `"classic"` black on the bare axes of `plot_velocity_field`, white over the density of the animations), the gray reference lines of the workflow convergence
  plot and the key of the line-width legend of the symbol plot take the axes edge color.
- **A how-to compares the symbol and Voronoi layouts on raw and on flow-pre-morphed geometries** ("Pre-Morph Before Symbol and Voronoi Layouts"): the iterations of each layout, the figures, and when to skip the pre-morph.
- **`alpha_norm`, `linewidth_norm` and `label_fontsize_norm` set how a column is spread over the range of a scalar channel of the symbol plots.** They take `"linear"`, `"sqrt"`, `"log"` (positive data), `"auto"` (logarithmic when the data spans more than `log_span` decades), `"rank"` (equal steps for equal numbers of symbols) or a `Normalize`. `Channel(scale=...)` sets the default of a style (the `"default"` and `"dark"` styles take `"auto"` for the line width, in 1 to 4.5 points). The line-width legend and the alpha colorbar follow the scale.
- **The magnitudes of the velocity field and of the Voronoi displacement take a scale, and the field plots use the palettes of the style.** `VelocityPlotOptions(norm=...)` and the `norm=` of `plot_displacement` of the Voronoi cartogram take a `Normalize` or `"linear"`, `"sqrt"`, `"log"` or `"auto"`; the scale sets the color of the arrows (`color_by="magnitude"`), the opacity (`alpha_by_magnitude`) and the colorbar, and defaults to the color scale of the style, else linear (a logarithmic scale leaves out zero magnitudes). `"sqrt"` is a new color scale for every `norm=` and for `PlotStyle(color_scale=...)`. The density and velocity plots and animations, and the Voronoi displacement arrows, use the sequential palette of the style (the diverging palette for the density relative to the mean) where the call gives no `cmap`, the colorbars of the density and velocity plots and animations are drawn by the style, a style has a new `cyclic` palette role (`Palettes(cyclic=...)`: `hsv` in `"default"` and `"dark"`, because the two ends of `twilight` are as light or as dark as the surface) that colors the direction of the velocity, and the convergence plots use the series and highlight colors of the style, and the remaining plot functions take `style=` too: the density and velocity modulator previews (`preview_modulator`: diverging, sequential and cyclic palettes by what is shown, colorbars of the style) and the tiling plots (`TilingResult.plot`, `plot_tile`, `plot_prototile`: the stroke color for the outlines, the cyclic palette for the aspect, the sequential palette for the rest, the categorical palette for the edge shapes); `"classic"` keeps `viridis`, `RdBu_r`, `plasma`, `C0` and `C1`.
- **`create_noncontiguous_cartogram(gdf, column)` makes a non-contiguous (Olson) cartogram.** The new `noncontiguous_cartogram` module scales every region about its own centroid, keeping its shape, so that its area is proportional to its value. `reference` sets the density at which a region keeps its size: `"densest"` (default; no region grows), `"largest"` (the region with the largest value, as in the R package `cartogram`) or a number; `reference_region` names a region (by index label) that keeps its size, to leave out an outlier such as DC; `max_scale` limits the growth of a region (default 1: nothing grows, with a warning that counts the capped regions); `multipart` scales a multipolygon as one shape about its centroid (`"group"`, default) or each part about its own centroid (`"parts"`). The `NoncontiguousCartogram` result has the scaled `geometries`, the scale factors, the `capped` regions and `area_error_pct`, and `plot(facecolor=..., style=...)` draws the regions over the original outlines, largest first.
- **The algorithm explanation has three figures:** the diffusion idea (two regions before and after the flow), the electrostatic reading of the velocity solve (the potential and the field of two opposite charges) and a one-dimensional example of the loop (density, target density and velocity of three regions at three iterations). `docs/diagrams/make_flow_algorithm_figures.py` draws them with the colors of the default plot style when the documentation is built (a mkdocs hook; the images are not committed).
- **A how-to shows how to steer the flow with a `DirectionalTensor`** ("Steer the Flow with a Directional Tensor"): a horizontal, vertical, radial and tangential preferred direction compared on the same data, with the convergence check and the choice of the ratio.
- **"Style Plots and Animations" is a notebook that shows the plots and the animations.** The how-to was a Markdown page with code blocks and no output; it is now a notebook that the documentation build executes: the built-in styles on the same cartogram, `style_context` and `set_style`, the palettes of the data types, your own style, combined styles and two animations.
- **`morph_timeline(snapshots)` builds the keyframes and times of a morph that holds, eases
  through the morph, holds and returns**, for `animate_geometry_keyframes` with
  `position_mapper=linear_over("time")`.
- **A gallery animation morphs a dot density map into a flow cartogram** (`plot_flow_dot_morph.py`): dots generated on the true-area map are carried as landmarks and drawn at every saved iteration with `get_landmarks(iteration, uniform=True)`.
- **`Cartogram.landmark_area_scaling` and `Cartogram.get_landmarks(iteration, uniform=True)`:**
  the morph sums the divergence of the velocity field along the path of every landmark
  vertex (one bilinear sample per vertex and iteration), which gives the area scaling of
  the flow there; every snapshot stores it (`CartogramSnapshot.landmark_area_scaling`).
  The flow scales the area less near the border of a region than inside, so landmarks that
  are uniform in a region before the morph crowd the border of an expanding region;
  `uniform=True` remaps the distance of point landmarks to the border of their region so
  that they are uniform again at any saved iteration, with moves of a few percent of the
  width of the region and a correction that changes smoothly between iterations, so it
  can be used for the frames of an animation. `MorphOptions(landmark_probes=50)` carries
  probe points, uniform in every region, to measure the crowding independently of the
  landmarks, so that lines, polygons, other point sets and, with
  `Cartogram.get_coords(uniform=True)`, displacement coordinates can be corrected too.
- **`carto_flow.data.load_us_president_2020()` loads the 2020 US presidential election results by state** (51 areas: the votes for Biden and Trump, the official results compiled by the Federal Election Commission, bundled; `scripts/download_fec_2020.py` rebuilds the file and checks the national totals). A gallery example, "Area Bias in an Election Map", draws the results on a choropleth, a non-contiguous cartogram and a flow cartogram and reads the area-weighted Democratic share and the blue share of the area off each map.
- **`create_flow_cartogram(gdf, column, *, landmarks, options, displacement_coords, density_per)`
  is the entry point of the flow cartogram, and `MorphOptions.grid` selects the
  resolution.** An int or `(nx, ny)` is one grid; `GridSpec(size, margin, square)` is one
  grid with its margin and squareness; `LadderSpec(min_resolution, levels, margin, square)`
  and `"auto"` run a ladder of resolutions from coarse to fine. The ladder is run by
  `create_flow_cartogram` and `CartogramWorkflow.morph`, so callers that take a
  `MorphOptions` (the Voronoi `premorph=`, the mosaic layout's `morph_options`) accept it
  without special code. A prebuilt `Grid` is also a `grid` value.
- **`morph_gdf`, `multiresolution_morph` and the workflow morph methods warn when the
  grid cannot resolve the smallest regions; the multiresolution methods accept `min_resolution="auto"` and
  `levels="auto"`.** The warning appears when the smallest target region covers fewer
  than 2.5 cells at the coarsest grid or more than 1 % of the regions are smaller than
  one cell at the finest grid. `"auto"` takes the smallest power of two from 64 to 512
  at which the smallest region covers 2.5 cells, and doubles up to 2048.
- **`create_voronoi_cartogram` warns when `fix_topology` is used with `weights`:**
  the topology repair makes a weighted run much slower and can move generators away
  from their weighted positions. ([#126](https://github.com/bright-fakl/carto-flow/pull/126))
- **A flow cartogram warns when regions of the result are invalid, and
  `Cartogram.invalid_regions` lists them.** A region that is much narrower than a grid
  cell somewhere could be pinched during the morph until its boundary crossed itself,
  and nothing in the result said so. **`Cartogram.get_geometry(repair=True)`** and
  **`Cartogram.to_geodataframe(repair=True)`** make those regions valid
  (`shapely.make_valid`, zero-area parts dropped; a region can become a MultiPolygon
  and its vertices no longer correspond to the input), so the default is `False`:
  animations between cartograms need the vertices of the input in every geometry.
  ([#125](https://github.com/bright-fakl/carto-flow/pull/125))
- **`create_voronoi_cartogram(..., premorph=True | MorphOptions)`** first morphs
  the regions with the flow cartogram by the same weights and runs the Voronoi
  relaxation on the morphed regions; the flow result is kept in
  `result.premorph`. Without weights the morph equalizes the region areas.
  ([#112](https://github.com/bright-fakl/carto-flow/pull/112))
- **`VoronoiOptions(generator_anchor=a)`** pulls each generator toward its
  starting position (strength in `[0, 1]`). The default is `0.25` with `premorph`
  and area control, and `0` otherwise.
  ([#112](https://github.com/bright-fakl/carto-flow/pull/112))
- **`VoronoiOptions.area_error_tol`** (default `0.01`): the tolerance on weighted
  cell areas relative to their share of the boundary area.
  ([#111](https://github.com/bright-fakl/carto-flow/pull/111))

### Changed

- **Results of the flow cartogram keep the points and borders of the computation.** Each step of a workflow on the
  sphere continues from them instead of from the polygons of the step before, so results of later steps differ.
  `Cartogram.save` stores them as encoded binary numbers, from which a loaded cartogram has exactly the same state.
- **The flow cartogram on the sphere computes on shared points with shortest paths between them, and its results
  change.** An edge of the input in longitude and latitude is the shortest path between its two points; edges longer
  than 1 degree get points along them. Polygons cut at longitude 180 or along a pole are one polygon during the
  computation. A border that neighbors share is moved once, and the areas and the density grid are computed from these
  borders. Output polygons are cut at longitude 180 again and can have another number of vertices than before.
- **`validity="repair-crossings"` works on the sphere.** `lift_geometries`, `lift_coordinates` and `align_vertices`
  raise `ValueError` there for a state in which the polygons are closed along a pole differently.
- **With `projection="sphere"`, every method reads longitude and latitude edges as shortest paths.** The symbol,
  Voronoi and compaction methods read their input in the same way as the flow cartogram, so areas and positions of
  input with long edges differ. Densify edges that are meant to follow a parallel.

- **`PackingLayoutOptions.expansion` defaults to `None`** instead of 1.0. `None` is full expansion, and with
  `projection="sphere"` none, without a warning, if the symbols do not lie within a hemisphere. A number above 0 that
  cannot be applied there still warns. Results are unchanged.
- **Straight cuts of `split` are computed instead of searched**, in the `sequential` and `treemap` strategies and in
  `partition_geometries(method="split")`. The position of a cut follows from the sides of the outline, so each part has
  the requested area, however small; before, `tol` bounded the position of the line in coordinate units, and a share
  below 0.1 % of the piece that was cut was rounded up to that. It is about twice as fast on detailed outlines, and
  parts can differ slightly from those of earlier versions. The first part of a cut is now always the left or
  lower one, also between two equal halves.
- **`shrink` is faster**, up to 3.5 times on detailed outlines. It estimates the width of each shell from a grid of
  distances to the outline and corrects it with `buffer`. The shells still match their areas within `tol`, but can
  differ within that tolerance from those of earlier versions.
  Convex polygons with a circle that touches every side, such as circles, squares and hexagons, get exact scaled
  copies, about 7 times faster on symbol cartograms.
- **Radial slices are computed directly** for polygons of one ring whose outline nowhere faces away from the
  centroid, such as circles, squares and hexagons, 3 to 5 times faster. The parts are the same.
- **`tile_map_cartogram` uses the tiles layout.** The hexagons are placed by `TileLayout(tiling="hexagon")` instead of
  the grid layout; the signature is unchanged and the tile choice differs.
- **The README, the tutorial, the how-to guides and the gallery use the tiles layout** (`layout="tiles"`) instead of the
  grid and mosaic layouts.
- **The symbol pipeline and the tiles layout use one neighbor test.** `compute_adjacency` (the `adjacency_mode` and
  `distance_tolerance` arguments of `create_symbol_cartogram` and `create_layout`) finds neighbors by the border they share:
  boundaries must run alongside each other for more than 5 % of the mean region diameter. Regions that only touch at a
  corner are no longer neighbors (US states: Utah-New Mexico and Arizona-Colorado). `distance_tolerance` is now the buffer
  width around each boundary (default 1 % of the mean region diameter) and no longer also the minimum length.
- **The overlay colors of `PlotStyle.dark()` differ under red-green color vision deficiency.** The series, accent, positive and highlight colors changed slightly (`#85b7e0`, `#facc38`, `#54d497`, `#bf9cfc`).
- **`demers_cartogram` packs squares that touch their neighbors.** The preset used the grid layout with a square tiling,
  which put each square in a lattice cell: with the default largest-symbol sizing the squares covered 15 % of the
  geometry area and none of the neighboring squares touched. It now uses `PackingLayout(shape="square")` with
  `size_reference="mean"` (new parameter), so the total square area equals the geometry area and 76 % of the
  neighboring pairs on the census snapshot touch or nearly touch. The grid version is still available as
  `create_symbol_cartogram(gdf, size, layout="grid", styling=Styling(symbol="square"))`.
- **`CentroidLayout` keeps the requested `spacing`.** The cleanup passes after the attraction cycles are capped, so overlaps
  from the last attraction step could remain: on the census snapshot with `spacing=0.05` 34 of 49 circles were closer than
  the spacing, some touching. A final pass now runs until no overlap is left. Symbols move 3 to 10 % farther from their
  centroids on average (more at larger spacing).
- **Invalid input raises a `ValueError` that names the rows.** A self-intersecting polygon, a null or empty geometry or a
  NaN value in the data column used to fail late, for example with a `GEOSException` from inside the morph; the flow,
  Voronoi and non-contiguous cartograms now stop before the run. Repair invalid polygons with `shapely.make_valid` or
  `carto_flow.geo_utils.repair_polygons`, or pass `validate=False`.
- **The flow plots and animations have a new default look.** A tinted surface, a boundary
  slightly darker than the surface, a truncated `YlGnBu` for continuous data, `RdYlBu_r`
  for errors, a logarithmic colorbar for positive data that spans more than one decade,
  and a colorbar with an outline. `style="classic"` (or `set_style("classic")`) gives the
  look of earlier releases. The `cmap` of `Cartogram.plot`, `plot_cartogram` and the
  three animations of geometry is `None` in the signature and resolves to the palette of
  the style for the data role, else to the former default (`"RdYlGn_r"` or `"viridis"`).
- **`facecolor` is the fill of the flow plot and animate functions.** It takes a column
  of the data, a built-in quantity (`"errors_pct"`, `"density"`, and in the animations
  `"original"`), a numeric array with one value per geometry, a list of arrays for the
  animations of keyframes, or a color (`"red"`, `"#d4e6f1"`), which gives a constant
  fill. A string that is a column and also a built-in quantity or a color is read as
  the column, then as the built-in quantity, and a `UserWarning` is issued. A string
  that is none of these raises `ValueError`: `Cartogram.plot(column="typo")` used to draw
  an uncolored map without a message. The built-in quantities have the same names in the
  static and animated plots (`"errors_pct"` is the column `_morph_error_pct`).
- **`VoronoiOptions.prescale_components` also pre-scales the `premorph`.** With
  `premorph=True` the flow-cartogram morph pre-scales its connected components when the
  Voronoi option is set (on the 52 US regions including Alaska, Hawaii and Puerto Rico
  the morph converges in 58 instead of 168 iterations); a `MorphOptions` given as
  `premorph` is used as given when it sets `component_scaling`. To tell an explicit
  setting from the default, `MorphOptions.component_scaling` is `None` by default,
  which behaves as `"none"`.
- **`n_iter` is the total number of iterations of a ladder of resolutions.** Each level
  may use what the previous levels left, and the ladder stops when the total is used up;
  before, every level could use `n_iter`. A list of `MorphOptions` in
  `CartogramWorkflow.morph_multiresolution` keeps one `n_iter` per level.
- **`recompute_every` and `snapshot_every` may be larger than `n_iter`.** The check is removed:
  an interval longer than the run gives one field computation (one snapshot), and the
  remaining iterations of a ladder can fall below the interval.

- **`MorphOptions.adaptive_dt`** (new, default `True`, so flow results change) shrinks the step of the flow
  cartogram when the area errors alternate in sign. Near the target a constant step
  overshoots, the areas alternate around their targets with an amplitude proportional
  to `dt`, and a tolerance below that amplitude is met only by chance. When more than
  30 % of the regions changed the sign of their error in the last 3 iterations, the
  step is multiplied by `1 - 0.6 * share` (down to `dt / 8`) and never grows back;
  the sign of an error counts only above a dead band of `0.1 * log2(1 + max_tol)`,
  and the rule does not depend on `recompute_on_rise`. The first
  steps of a run that starts near the target are limited by the score, so a refinement
  of a converged cartogram continues from it. Of 32 tight-tolerance runs on the
  states and districts 32 converge against 18, the highest true error in the late
  phase of the states at grid 256 and `dt` 0.2 drops from 2.0 % to 0.3 %, and a
  second run on a converged states cartogram takes 1 iteration instead of 4. Runs at
  the default tolerances take the same iterations as before in the 12 cases measured
  at `dt` 0.2 to 0.6 (at most 13 % more at `dt` 0.8); a run that stops after a shrunk
  step stops within the tolerance, not necessarily as close to the target as a
  constant step that lands low.
  `adaptive_dt=False` restores the constant step.
  ([#123](https://github.com/bright-fakl/carto-flow/pull/123))
- **The density is rasterized by the area each region covers in a cell by
  default** (`MorphOptions.density_rasterization="exact"`) instead of by the
  region at the cell center; `"center"` restores the previous behavior. Regions
  smaller than a cell take part in the flow, the coarse level of a multiresolution
  morph no longer plateaus on them (states from grid 128: 63 iterations against
  134; districts: 123 against 231), and rasterization is faster from grid 256 up.
  Results change slightly: the default states run converges in 112 iterations
  instead of 113, and its maximum area error at grid 256 is 0.78 % instead of
  4.36 %.
  ([#119](https://github.com/bright-fakl/carto-flow/pull/119))
- **Flow-cartogram error metrics floor areas relative to the mean target area,
  not at one grid cell.** `MorphOptions.error_floor` (default `1e-3`) replaces the
  floor of `grid.dx * grid.dy`, so the reported errors (`mean_error_pct`,
  `max_error_pct`, the convergence history and the snapshot errors) no longer
  depend on the grid size and are comparable between the levels of a
  multiresolution morph; the initial error of the 432 districts is 513 % on every
  grid (it was 176 % at grid 128 and 509 % at 1024). Runs on the bundled states and
  districts are unchanged. On the counties the reported mean error at grid 256
  is now 58.6 % (it was 4.5 % while the true mean error was 58.5 %). `0` disables
  the floor.
  ([#121](https://github.com/bright-fakl/carto-flow/pull/121))
- **Weighted Voronoi cells follow their weights.** With `weights`, the cells are power diagrams (straight, convex-before-clipping
  cells) and solves the final areas exactly, so every cell is within
  `area_error_tol` of its weight share; on the 49 states the mean area error is
  0.04 % against 77.6 % before. Every weighted result changes. A weighted run that misses the tolerance is
  reported as `converged=False` with a `RuntimeWarning`.
  ([#111](https://github.com/bright-fakl/carto-flow/pull/111))
- **The weighted elastic outline** is driven by the input density carried along by
  the boundary flow, keeps the boundary area at its initial value, and its step is
  about twice as fast.
  ([#111](https://github.com/bright-fakl/carto-flow/pull/111))
- **A flow morph that does not converge returns its best iterate** (lowest
  combined error score), and stops after `stall_patience` consecutive cycles
  without progress. `History.best_iteration` points at the returned snapshot,
  the snapshots stay in iteration order, and `animate_morph_history`,
  `animate_fields` and `animate_workflow_fields` stop at it unless called with
  `through="last"`. New option `MorphOptions.recompute_on_rise` recomputes the
  velocity field early when the score rises; `recompute_every` stays the
  maximum interval.
  ([#110](https://github.com/bright-fakl/carto-flow/pull/110))
- **The FFT is `scipy.fft`; `pyfftw` is no longer a dependency.** The default install no longer includes FFTW, which is
  GPL-licensed. Flow results are equal to rounding. A first run in a new process is usually faster. Repeated large runs
  in one process with one FFT thread (the default) are up to about 15 % slower; `MorphOptions(parallel_fft=2)` helps on
  large grids. `VelocityComputerFFTW` is renamed to `VelocityComputer`; the old name still works. The symbol flow
  layout now uses one FFT thread.

### Deprecated

- **Old parameter names of the plot, animate and preview functions of the four cartogram types.** Each
  concept now has one name, shared by all plot functions (the old names of every module are listed). The old names still work and
  warn, and will be removed in the next major release:

  | function | old name | new name |
  |---|---|---|
  | `Cartogram.plot`, `plot_cartogram`, `plot_comparison` | `column` | `facecolor` |
  | `animate_morph_history`, `animate_workflow` | `color_by` | `facecolor` |
  | `animate_geometry_keyframes` | `column`, `color_values` | `facecolor` |
  | `animate_morph_history`, `animate_geometry_keyframes`, `animate_workflow` | `colorbar`, `colorbar_label`, `colorbar_kwargs` | `legend`, `legend_label`, `legend_kwargs` |
  | `Cartogram.plot`, `plot_cartogram` | `legend_kwds` | `legend_kwargs` |
  | both `preview_modulator` functions | `show_colorbar`, `colorbar_kwargs`, `diff_colorbar_kwargs`, `heatmap_colorbar_kwargs` | `legend`, `legend_kwargs`, `diff_legend_kwargs`, `heatmap_legend_kwargs` |
  | `DensityPlotOptions`, `VelocityPlotOptions` | `colorbar`, `colorbar_kwargs` | `legend`, `legend_kwargs` |
  | `SymbolCartogram.plot`, `plot_symbols` | `column`, `label` | `facecolor`, `labels` |
  | `SymbolCartogram.plot`, `plot_symbols` | `legend_kwds`, `edge_legend_kwds`, `hatch_legend_kwds`, `linewidth_legend_kwds`, `alpha_legend_kwds`, `label_legend_kwds` | the same with `_kwargs` |
  | `plot_comparison` (symbol) | `column` | `facecolor` |
  | `plot_adjacency` | `edge_color`, `edge_cmap`, `edge_alpha`, `edge_width`, `node_size`, `colorbar`, `colorbar_kwds` | `link_color`, `link_cmap`, `link_alpha`, `link_linewidth`, `node_markersize`, `link_legend`, `link_legend_kwargs` |
  | `plot_adjacency_heatmap` | `colorbar`, `colorbar_kwds`, `tick_fontsize` | `legend`, `legend_kwargs`, `tick_labelsize` |
  | `plot_displacement` | `arrow_color`, `arrow_alpha` | keys of `arrows_kwargs` |
  | the `plot_tiling` functions | `assigned_color`, `unassigned_color` | `assigned_facecolor`, `unassigned_facecolor` |
  | the plot methods of a tiling and of a tile | `face_color`, `edge_color`, `colormap` | `facecolor`, `edgecolor`, `cmap` |
  | `VoronoiCartogram.plot`, Voronoi `plot_cartogram`, `plot_comparison` | `column` | `facecolor` |
  | `plot_displacement` (Voronoi) | `geometry_style`, `adjacency_style`, `centroid_style`, `position_style`, `displacement_style` | `geometry_kwargs`, `adjacency_kwargs`, `centroid_kwargs`, `position_kwargs`, `displacement_kwargs` |
  | `animate_voronoi_history` | `cell_style`, `point_style` | `cell_kwargs`, `point_kwargs` |
  | `plot_partitions` | `color_by` | `facecolor` (`"area"`, `"category"`, a column name, a list of columns or a color; `None` is `"area"`) |
  | `plot_partitions` | `background_color`, `complement_color`, `complement_color_by` | `background_facecolor`, `complement_facecolor` (a column or a color) |
  | `plot_partitions`, `plot_dot_density` | `palette` | `cmap` accepts the `{category: color}` dict (when `palette` and a colormap name were both given, the dict replaces the name and the other categories take the `tab10` colors) |
  | `plot_dot_density` | `size`, `base_color`, `base_edgecolor`, `base_linewidth`, `base_alpha` | `markersize`, `reference_facecolor`, `reference_edgecolor`, `reference_linewidth`, `reference_alpha` |

- **`morph_gdf` and `multiresolution_morph`** are deprecated and will be removed in the
  next major release; use `create_flow_cartogram`, with `MorphOptions(grid=LadderSpec(...))`
  for a ladder of resolutions. Per-level option lists remain available through
  `CartogramWorkflow.morph_multiresolution`.
- **`MorphOptions.grid_size`, `grid_margin` and `grid_square`** are deprecated:
  `grid_size` is an alias of `grid` (which now also takes an int, a tuple, `GridSpec`,
  `LadderSpec`, `"auto"` or a `Grid`), and the margin and squareness belong in a `GridSpec`
  or `LadderSpec`. `grid_margin` and `grid_square` default to `None` (0.5 and `False` for an
  int or tuple `grid`).

- **`Cartogram.latest`, `CartogramWorkflow.latest` and `History.latest()`.**
  `Cartogram.best` is the snapshot of the returned state and `Cartogram.last`
  the last stored one; `CartogramWorkflow.last` is the most recent result and
  `History.last()` the last snapshot. `Cartogram.latest` returns `best`. On a
  run that does not converge, `best` is the earlier iterate that the run now
  returns, not the final iterate.
  ([#110](https://github.com/bright-fakl/carto-flow/pull/110))

### Fixed

- **`animate_voronoi_history` shows the whole map.** The axis limits came from the generator points and cut off the
  outline; they cover the cells of all iterations now.
- **Animations use the outline of the style.** The flow cartogram animations drew no region outlines unless
  `edgecolor` and `linewidth` were passed; they use the `edge` and `linewidth` channels of the style, as the plots do.
  `animate_voronoi_history` uses these channels where they differ from the built-in styles, and keeps the series color
  and width 0.4 otherwise.
- **`animate_workflow` of a workflow on the sphere** raised for linear interpolation because its states had different
  numbers of vertices. Animations of cartograms and workflows on the sphere move the points of the states along the
  sphere, also between separate runs and between runs with `validity="repair-crossings"`.
- **A part of a few meters across is no longer read as the whole earth on the sphere.** With
  `projection="sphere"`, and wherever a sphere result is read again, the area of such a part was rounding noise; a
  negative value made the region cover the earth.
- The flow cartogram on the sphere no longer raises "a hole has come to enclose both poles" for a ring that has folded
  over, as around a region much smaller than the grid cells, and carried its fold over a pole. Such a ring keeps its
  small area. No run raises this error or ends early for such a ring.
- **The grid resolution warning of the flow cartogram suggests a grid for the globe on the sphere.** It sized the
  suggested `grid` from the extent of the input, which gave a grid coarser than the one in use. It now suggests none
  when no grid up to 2048 is enough, and names a flat projection for a local input. It also says that regions below
  one cell "may not reach their target areas" instead of "the morph is unlikely to converge". The warning after a run
  about small targets refers to it on the sphere and when no grid is enough. Results are unchanged.
- **A Voronoi cartogram with a landmark on a region collapsed to a point and a weight above zero raises no
  `GEOSException`.** The landmark moves into the region's cell, as it moves with the cell for weight zero: a point to
  the representative point of the cell, a polygon at its own size, clipped to the cell.
- **The flow cartogram shrinks a region of tiny weight to its target.** A region with a positive value and a target
  below `error_floor * mean(target areas)` counted as on target at that floor, and `component_scaling="flow"` scaled
  it only to the floor. The floor of such a region is now at most a quarter of its target, and the component scaling
  uses its target. Regions with value 0 keep the floor. A run whose tiny target cannot be reached can now end
  `stalled` or `completed` with a large error instead of `converged`.
- **Flow and Voronoi cartograms on the sphere accept a region collapsed to a point**, as in a flat projection. A
  region of value zero raised in both; a Voronoi cartogram also raised for one with a weight above zero, which gets a
  cell. The flow moves the point, and a Voronoi cell of weight zero is a point.
- **Plots with a `projection` centered away from longitude 0 draw no shape across the whole map.** A symbol, cell,
  region, tile or outline that crossed the left and right edge of a world or conic projection, such as
  `"+proj=eqearth +lon_0=150"`, was drawn as a bar through the map. It is now cut at the edge. This applies to the plots
  of all cartograms, partitions, dot density and compaction. Animations are covered below. Orthographic views
  are cut at the horizon (see `orthographic`).
- **`plot_tiling(projection=...)` of the tile layout draws the tiles in the coordinates of the symbols.** Only the
  symbols were converted, so tiles and symbols were apart for a `projection` other than the one of the layout, also for
  `projection=None` with a reprojected input. Tiles without a position in the projection are left out, and
  `ValueError` is raised when no tile has one.
- **`plot_globe` of a categorical column takes a `{category: color}` dict as `cmap`**; it raised `ValueError`.
- **Voronoi cartogram on the sphere: the cells of regions with a tiny weight reach their areas.** The solve for the
  cell areas now maximizes the concave dual function of the optimal transport of the land to the generators with the
  cost `-log(cos)`, whose gradient is the area deficit, and sets the offset of each cell off its target to the maximum
  of that function along it, which is where its area equals the target. Before, the cells of regions that hold a
  millionth of the land or less kept up to several hundred times their area, and with them the cells of large regions
  near them. For the 177 countries with a population, `premorph=True` gave 21 cells more than 10 % off, and now gives
  none; without `premorph` the solve also reaches the targets. A solve that already converged takes about as long as
  before, and one that has to resolve tiny targets takes longer. Weights that no cells can follow
  are still reported with a warning. The offset solve on flat maps and the one on the sphere now use the same ascent; a step of the first is accepted when the gradient of the dual function still points along it, so its areas differ slightly from before (within `area_error_tol`).
- **Weighted Voronoi cartograms fit their areas on an outline of separate parts.** With the default `boundary="union"`
  and an outline of several landmasses (countries of the world, the United States with Alaska and Hawaii, Europe), the
  offset solve stalled for weights that differ by orders of magnitude: dozens of cells collapsed and
  the mean area error ran to thousands of percent, while `boundary="bbox"` converged. The solve now maximizes the dual
  function of the areas, which has no such stall, and every cell reaches its area within `area_error_tol`. Results that
  converged before stay within the same tolerance; the run is up to about 2 times slower on them.
- **The warning of a Voronoi cartogram on the sphere that misses its areas names a cause that no weights can remove.**
  Land that is more than 90 degrees from every generator but one stays with that generator, so a region that has to
  shrink below that land, such as Oceania among the continents, keeps it. The warning names the rows and, without
  `premorph`, suggests `premorph=True`. The cells do not change.
- **Centroid layout with squares: symbols with exactly the same center separate along a random axis chosen as in the
  packing layout.** Before, the centroid layout drew its axis in another way. Results change only for squares whose
  centers coincide.
- **A `GeometryCollection` is read as the polygons in it** by the cartogram functions, `split`, `shrink`,
  `subdivide`, `partition_geometries`, `generate_dot_density` and `compact_coverage`; lines and points in it are left out. Before,
  some raised an unclear error, the non-contiguous cartogram returned collections, and `split` gave one part all of
  the area for a nested collection.
- **A region with a very thin hole keeps its area when projected.** Projected coordinates were rounded (to 1 mm, and
  to 1 m when some region was split at longitude 180), which could turn a polygon with a very thin hole into a line, so
  that for example the Voronoi cartogram of the dissolved continents of the world raised `AttributeError` in an
  equal-area projection. Coordinates are no longer rounded: neighbors get the same added vertices on a shared edge, and
  the two sides of a region split at longitude 180 are joined only where the projection puts them in the same place.
- **Neighbors in `load_world` share their borders exactly.** Vertices lay up to a few millimeters off the border of a
  neighbor, which left a hole almost without width in the dissolved Africa; in an equal-area projection the Voronoi
  cartogram of the dissolved continents raised `AttributeError`.

- `split` with `strategy="treemap"` no longer divides by zero when a whole group of the shares is zero, such as
  `[0.6, 0.4, 0, 0]`, and a list holding a single share of 1 returns the whole geometry.
- A weighted `create_voronoi_cartogram` reaches its target areas when the weights differ by orders of magnitude.
  With the default 30 relaxation steps, some generators ended up with empty power cells, and the offset solve either
  failed to restore them or, for generators on separate landmasses, could not change their areas. The solve now
  restarts from offsets that keep every generator inside its own cell, and moves a cell that shares no edge with
  another inside the boundary on its own. Runs that reached their areas are unchanged.
- `explode_geodataframe` removes overlaps with `distance=0` (it moved nothing), separates bodies whose centroids
  coincide, such as a region inside another one (they were left in place), and reaches the requested gap for pairs
  that the neighbor search missed. It warns when bodies are still too close at the end.
- `Cartogram.save` stores the landmarks and the displacement coordinates; they were missing after `Cartogram.load`.
  `get_landmarks(uniform=True)` and `get_coords(uniform=True)` work on a loaded cartogram. Files saved before load as
  they did.
- `component_scaling="prescale"` warns for landmarks outside every geometry, which the pre-scaling does not move.
- **Borders after the conversion to longitude and latitude.** `to_lonlat`, results computed on the sphere and compaction
  added vertices to a shared border at slightly different places from its two sides, so that neighboring regions no
  longer matched. The vertices are now the same from both sides.
- **A hole around a pole** was lost by `to_lonlat(split=False)`.
- **A vertex on a pole** gave the wrong longitudes in `to_lonlat`, in results computed on the sphere and in compaction:
  a vertex on a pole has no longitude of its own, and it took an arbitrary one (0 in most projections), so that a
  polygon with a corner on a pole was bounded by the wrong meridians. The vertex now has the longitude of each of its
  two edges, so the polygon is bounded by the meridians of its edges at both poles. A hole that touches a pole is
  subtracted also with `split=False`.
- **`compact_coverage` with data on a spherical earth model** (such as `+proj=longlat +R=6371000`) raised an error about
  the ellipsoid.
- **`equal_area_crs`** returns projections with names instead of `unknown`, and raises a `ValueError` for
  `kind="laea"` with data that reaches farther than 150 degrees from its center.
- **Voronoi cartogram on the sphere with longitudes from 0 to 360.** The cells were computed for half of the regions
  only, with a mean area error of 32 % instead of 0.2 %. The longitudes are now wrapped to -180 to 180.
- **Voronoi cartogram on the sphere with weights that no cells can follow.** A cell is bounded by great circles, so it
  lies within one hemisphere: with `boundary="bbox"` no cell can hold half of the earth. Such weights made the solve
  diverge, with overlapping cells or an error about a missing number; they now raise a `ValueError` that names the rows.
- **Voronoi cartogram on the sphere with weights that do not match the land of separate parts.** The cells tile the
  boundary (`boundary="union"`, `"bbox"` or a polygon). When it has several parts, such as the land of regions that do
  not touch, and the weights of a part differ from its share of the area, some cells take land across the water and may
  hold land on another continent. A warning before the run now gives the share of the land that changes hands, and
  suggests adding the regions between the parts, morphing first, or a boundary in one piece such as `boundary="bbox"`.
  A result that does not converge because its cells fall into groups with no shared boundary on the land says so. The
  exact area solve stops when its error no longer falls, instead of after 200 iterations: a result that does not
  converge takes seconds instead of minutes.
- **Run time of the Voronoi cartogram on the sphere.** The sample areas, the cell polygons and their derivatives are
  computed in compiled loops, and a cell is intersected only with the parts of the land it can meet. The world takes
  about 3 times less time with `boundary="union"` and 6 times less with `boundary="bbox"`; the cells are unchanged.
- **Cell areas of the Voronoi cartogram on the sphere** were measured as on a sphere with the latitudes of the
  ellipsoid, which left them some tenths of a percent off. A converged result is now refined with the areas of the
  authalic sphere, and `area_errors` are the errors on the ellipsoid.
- **Regions that cover more than half of the earth** with `projection="sphere"`. `geodesic_area` returned the area of
  the rest of the earth, with a negative sign for holes. Noncontiguous and partition cartograms and dot density drew such
  a region at a wrong size, and compaction failed with an `IndexError`; all four now raise an error that names the
  region. The error of the tiles layout for too few tiles now suggests a smaller `tile_scale`.
- **Coasts across narrow water with `component_scaling="flow"`.** A landmass closer than the blend width pulled on its
  neighbor's coast, which could draw the coast out into a thread. Every landmass but the nearest now counts less by the
  square of the ratio of the distances.
- **Landmarks and displacement coordinates with `validity="repair-quadtree"`.** The regions moved with the adaptive
  mesh while landmarks, probes and displacement coordinates moved with the velocity field, so on a coarse grid they ended
  outside their regions. They now move with the mesh.

- **Tile layouts stay inside the map.** With data in a projected coordinate system, tiles are only placed within the
  area that the projection covers. A tile layout of the world could put tiles beyond the outline of the Equal Earth
  map, which have no longitude and latitude. Layouts whose lattice lies within that area are unchanged.
- **Results that reach beyond the outline of a map.** A planar computation can place shapes outside the outline of a
  world map, where there is no place on the earth. The flow, Voronoi, symbol, noncontiguous and compaction functions
  now warn when a result has such shapes, whatever the coordinate system of the input, and the error of converting
  them to another coordinate system names `projection="sphere"`. Vertices that lie outside only by rounding, such as
  those of an unmoved world map at longitude 180, are converted.
- `SymbolCartogram.save()` and `load()` work with datetime, date and timedelta columns and with datetime, period and
  tuple (`MultiIndex`) index labels, which raised an error. The index level names are kept.
- `from carto_flow.symbol_cartogram import *` works: `FlowDensityHistory`, `FlowDensityMetrics`, `PackingHistory` and
  `PackingMetrics` were listed in `__all__` but not imported.
- **Flow cartograms reach tight tolerances instead of settling at an error plateau.** The adaptive step could shrink to
  `dt / 8` at most; once there, the area errors kept alternating around a fixed level. The smallest step is now
  `dt * 1e-5`. Runs that never reach `dt / 8` give identical results. A run that does may take more iterations and end
  more accurate (congressional districts, multiresolution, tolerances 0.2 % / 0.4 %: 334 iterations instead of 280,
  maximum error 0.20 % instead of 0.38 %).
- **The flow cartogram accepts a region collapsed to a point if its value is zero.** Such a polygon (zero area, for
  example after `pre_scale` of a zero-valued region) was reported as invalid and gave divide-by-zero warnings in the
  density of the result. It now stays a point with density 0; with a nonzero value `create_flow_cartogram` raises a
  `ValueError`. `TileLayout(pre_morph=True)` passes a collapsed region with a count of zero, so the other regions are
  still morphed.
- **`TileLayout` no longer raises `IndexError` for a region collapsed to a point.** With `pre_scale=True`, a
  zero-size island has no outline; it now gets no coast share and no coast direction instead of failing in the coast computation.
- **`TileLayout` prints progress, and empty or NaN `tile_count` columns give clear errors.** `show_progress=True` prints
  one `[tiles]` line per phase (lattice, assignment, result, and the pre-morph when `pre_morph=True`). A `tile_count`
  column that is zero in every row raises `ValueError` (it raised `ZeroDivisionError`), and a NaN in `tile_count` raises
  `ValueError` naming the NaN (it reported negative values), for every layout.
- **Square flow grids have a cell size that matches their coordinates.** With `grid_square=True` (the default of
  `LadderSpec`, so every multiresolution run), the cell size was set to the average of the two directions while the
  domain kept its own extent in the longer one, so the nodes of the grid were spaced slightly differently from the cell size
  used to locate a vertex (0.4 % on the county example below, a third of a cell at the far edge). A vertex could be
  placed in the wrong cell and interpolate with a weight outside 0 to 1, which made the displacement jump at cell boundaries where the velocity changes fast and folded polygons. The domain now grows,
  centered, to a whole number of cells of the larger spacing. On the 3,108 counties on a square grid of 128 the number of
  invalid output polygons after 200 iterations falls from 1,350 to 70; states, districts and counties at other grids have
  fewer invalid polygons in most cases and converge as before. The grid of a square run is up to one cell larger than before.
- **The stall rule requires an improvement that follows from the step, so it no longer ends runs on fine grids that
  converge.** A step moves the fastest point `dt` cells, so on a finer grid the error falls more slowly per iteration,
  and the fixed required improvement per window (2 %) stopped runs that were making steady progress: Arizona's 15
  counties stalled at 50 iterations at grids 512 and 1024 although they converge in 384 and 758 iterations, the 3,108
  counties stalled at their start error (929 % mean) at 1024, and the 49 states stalled at 2048 at 168 % mean. A window
  now has to lower the error by `stall_min_efficiency` (default 0.05) times the distance the boundaries moved in the
  window divided by the area-weighted size of the regions, so the requirement falls with the cell size, `dt` and the
  adaptive step, and rises for small regions. The counties at 1024 now reach a 4.2 % mean error (median 0.1 %) in 700
  iterations. The option `stall_min_improvement` of the unreleased stall rule is replaced by `stall_min_efficiency`.
- **`cmap={category: color}` works in the flow, Voronoi and non-contiguous plots.** The dictionary was passed to matplotlib as a colormap and raised `TypeError: unhashable type: 'dict'`; the categories that are not in it take the `tab10` colors.
- **Data-driven edges of the symbol plots are visible without an `edgecolor`, and the scalar channels take a scale.** The edge color defaulted to the boundary color of the style, a faint color made for separating symbols, or to `"none"` in `"classic"`, so a data-driven `linewidth` or a `hatch` could not be seen. A style has a new `"stroke"` channel (the color of an edge that carries data; `"#3b4650"` in `"default"`, `"#c9d1d9"` in `"dark"`, black in `"classic"`) which `plot_symbols` uses when `linewidth` is a column or `hatch` is set and no `edgecolor` is given; the hatch warning is raised only for an explicit `edgecolor="none"`.
- **`legend_kwargs={"label": ...}` of the symbol plots sets the label of the colorbar** (it was ignored in favor of the column name).
- **`plot_partitions` drew the complement black when the partitions were colored by a continuous value**
  (`facecolor="area"` or a numeric column): the missing color value of the complement became NaN and
  was colored with the "bad" color of the colormap instead of `complement_facecolor`.
- **Pre-scaling of the components moves the landmarks with them.** The pre-scaling
  scaled the geometries but left the landmarks where they were, so for a region that was
  scaled down they started outside it (only 39 % of the dots of a shrunken region of a
  two-component test case were inside it at the end). Landmarks are scaled with the
  component that contains them; points outside every region are not moved. The
  displacement coordinates are not: they are not tied to the geometries (a grid carried
  along to show the deformation of the plane may be wanted without the pre-scaling); the
  new `MorphOptions.prescale_coords` scales them too.
- **Landmarks of different geometry types (points with lines or polygons) raised an
  error.** Landmarks may now mix any geometry types. Their coordinates are read and
  written with `shapely.get_coordinates` and `shapely.set_coordinates`, which also
  makes rebuilding the landmark geometries for each snapshot about 30 times faster.
  Z values of landmarks are dropped.
- **The `MorphOptions` presets stopped before converging.** Their iteration limits
  (30, 100 and 300) date from before the stall rule, the exact rasterization and the
  adaptive step: on the bundled states the three presets ended with a mean area
  error of 42 %, 13 % and 49 %. The limits are now 150 (`preset_fast`), 500
  (`preset_balanced`, the same values as `MorphOptions()`) and 1000
  (`preset_high_quality`), and all three converge on the states and congressional
  districts. ([#127](https://github.com/bright-fakl/carto-flow/pull/127))
- **`partition_geometries` returned empty or wrong parts for invalid input
  polygons without an error:** invalid geometries are now repaired with
  `shapely.make_valid` and a warning names the rows.
  ([#125](https://github.com/bright-fakl/carto-flow/pull/125))
- **A region whose ring has a small self-intersection could be missing from the
  density field of the exact rasterizer:** the ring was judged counter-clockwise
  although its signed area was negative, so the region got negative coverage and
  was clipped to zero. Rings are now oriented by their signed area.
  ([#124](https://github.com/bright-fakl/carto-flow/pull/124))
- **Long runs with an elastic outline could drop the mainland and collapse the
  boundary:** when a rebuilt ring was self-intersecting, `make_valid` returned a
  geometry collection and only items of type `Polygon` were kept.
  ([#111](https://github.com/bright-fakl/carto-flow/pull/111))
- **`plot_adjacency` and `plot_displacement` draw every layer in the coordinates of the symbols.** `projection` moved
  only the symbols: the links, nodes, arrows and original geometries stayed in other coordinates, also with the default
  `"auto"` for results on the sphere and for original geometries in longitude and latitude. A link that crosses the edge
  of the map is cut there, and `ValueError` is raised when nothing has a position in the projection.
- **Animations cut shapes like the plots do.** `animate_morph_history`, `animate_workflow` and
  `animate_geometry_keyframes` interpolate in the coordinates of the computation and convert each frame as it is
  drawn. A rotated `projection` drew bars across the map, and an orthographic one moved hidden vertices onto the
  horizon. Regions of a result on the sphere that have moved past longitude 180 are now cut there and drawn on the
  other side; before, they were drawn outside the map, which could shrink the map to a part of the figure. Keyframes in
  longitude and latitude are interpolated across longitude 180, not across the whole map. Geometry between keyframes
  differs slightly, as it is interpolated in other coordinates.
- **`animate_voronoi_history` with an orthographic `projection`** raised `ValueError` when a point was behind the
  horizon.
- **A region containing the point opposite the center of a `laea` or `aeqd` view** filled the whole disk. It is now
  drawn as the part of the disk outside its boundary.

### Performance

- **Placing landmarks into cells is about four times faster** (Voronoi, symbol and grouped cartograms, and the Voronoi
  animation). Where a cell is much larger than its region, the positions change slightly, by less than the size of a
  triangle of the mesh that maps them.
- **The flow cartogram in the plane moves a point that neighbors share once.** A run takes 5 to 20 % less time, and runs
  with `component_scaling="flow"` or `validity="repair-crossings"` profit too. Results differ by rounding. With
  `component_scaling="flow"`, the coast of a landmass is the edges that one polygon of the input has, also where the
  flow squeezes other borders to nothing: results can differ there, most with a ladder of grids.
- **The flow cartogram computes region areas with compiled code.** It did so in a Python loop over the geometries. With
  3,108 US counties a run takes about 14 % less time; results are unchanged.
- **`IsohedralTiling.generate` is up to hundreds of times faster.** The former implementation compared every pair of tiles to remove
  duplicates, so the time grew with the square of the tile count (IH7: 7.4 s for 2,385 tiles, 32 s for 4,491 tiles, with
  adjacency). It now takes 0.12 s and 0.17 s. The grid and mosaic layouts with a curved tiling profit most (the mosaic layout of
  the 432 districts with `scalloped_hexagon`: minutes before, 5 s after). `generate` of the other four tilings with 5,000 tiles
  takes 0.04 to 0.06 s (0.12 to 0.28 s before), with adjacency of triangles and quadrilaterals 20 times faster.
- **`GridBasedLayout` is about 60 times faster on large inputs.** The orientation and neighbor costs of the assignment were
  computed in Python loops over every pair of adjacent regions and every tile. They are now array operations with the same
  results: the layout of the 432 congressional districts with square or hexagon tiles takes 2 s instead of about 130 s, the
  49 states 0.25 s instead of 1.7 s.
- **A flow cartogram iteration does less work outside the FFT.** The velocity solver multiplies by a factor computed
  once, and the density field checks for empty geometries in one call. With 3,108 US counties a run takes about 7 % less
  time; results differ from before by rounding.
- **`projection="sphere"` Voronoi cartograms compute cell areas with compiled code.** The exact solve measured every cell
  by clipping polygons with shapely; it now computes the area of the cell on the land, and the derivative of the areas, from
  the great-circle arcs directly. Inputs with many small regions profit most: 50 and 100 random countries without
  `premorph` take 5 s and 12 s instead of 26 s and 59 s, the 177 countries 15 to 20 s instead of 43 to 49 s. The reported
  area error is now that of the exact cell, and the polygons of the cells have points 0.1 degrees apart along the
  arcs (0.5 before), so the area of a polygon measured on its own agrees with it to about 1e-5.
- **`projection="sphere"` Voronoi cartograms search the owner of each sample only among nearby generators.** The relaxation
  assigned every sample of the land to the generator with the largest weighted dot product by testing all generators. A
  generator is now skipped for a group of nearby samples when its largest possible value there is below the smallest value
  of the best generator, so the owners are the same. With the 177 countries the owner search takes 0.6 s instead of 4.7 s
  and a run 5.5 s instead of 9.6 s (7.1 s instead of 11.5 s with `premorph`); the results are identical.

## [2.0.0] - 2026-09-24

Step-by-step edits for every break below are in the
[migration guide](https://bright-fakl.github.io/carto-flow/migrating-to-2.0/),
including what a caller sees if they change nothing.

### Breaking changes

- **`symbol_cartogram` reorganized into a `layouts/` subpackage.** The layout
  classes, their option dataclasses, `LayoutData`, `LayoutResult`, `Transform`
  and `SimulationHistory` now live in `carto_flow.symbol_cartogram.layouts`;
  `symbol_cartogram.options` keeps only the enums. The modules `layout.py`,
  `layout_result.py`, `data_prep.py` and `placement.py` are gone. Every name is
  still re-exported from `carto_flow.symbol_cartogram`, so package-level imports
  are unaffected; submodule imports are not.
  ([#19](https://github.com/bright-fakl/carto-flow/pull/19))
- **`create_symbol_cartogram` and `create_layout` renamed `value_column` to
  `size`.** The parameter is positional in both, so only keyword callers are
  affected. ([#19](https://github.com/bright-fakl/carto-flow/pull/19))
- **The `preset_*` functions were replaced by named cartogram functions.**
  `preset_dorling`, `preset_topology_preserving`, `preset_demers`,
  `preset_tile_map`, `preset_fast` and `preset_quality` returned kwargs dicts;
  `dorling_cartogram`, `geographic_cartogram`, `demers_cartogram`,
  `tile_map_cartogram`, `centroid_cartogram`, `dorling_grouped_cartogram` and
  `geographic_grouped_cartogram` take a GeoDataFrame and return a
  `SymbolCartogram`. ([#19](https://github.com/bright-fakl/carto-flow/pull/19))
- **`SymbolCartogram.metrics` renamed `placement_metrics`, and
  `SymbolCartogram.simulation_history` removed** in favor of
  `SymbolCartogram.layout_result.history`. Algorithm-specific per-iteration
  arrays (`drift`, `jitter`, `drift_rate`, `velocity`) moved off
  `SimulationHistory` onto its `algorithm` subobject (`PackingHistory` or
  `FlowDensityHistory`), and the scalar summaries onto `AlgorithmMetrics`.
  ([#19](https://github.com/bright-fakl/carto-flow/pull/19))
- **The `physics` layout was removed and the default layout changed from
  `"physics"` to `"packing"`.** `CirclePhysicsLayout`,
  `CirclePhysicsLayoutOptions`, `PhysicsHistory` and `PhysicsMetrics` are gone.
  `CirclePackingLayout` supersedes them: it honors `source_indices` and
  `group_by`, which physics did not.
  ([#54](https://github.com/bright-fakl/carto-flow/pull/54))
- **`LayoutResult.layout_type` records the layout's registry key.** Packing and
  flow-density results reported `layout_type="physics"`; they now report
  `"packing"` and `"flow_density"`.
  ([#54](https://github.com/bright-fakl/carto-flow/pull/54))
- **`group_by` raises for layouts that ignore the grouping.** The grid layout
  passed `group_by` through for labeling only and placed symbols as if it were
  absent; it now raises `ValueError`. The circle packing and flow-density
  layouts warn when the option that acts on the grouping is at its inert default
  (`group_weight=0.0` and `cross_group_pull_scale=1.0`).
  ([#39](https://github.com/bright-fakl/carto-flow/pull/39))
- **`size_normalization` defaults per layout instead of to `"max"`.** The
  layouts that place symbols by radius — circle packing, centroid, flow
  density — default to `"total"`, so total symbol area equals total geometry
  area. The grid layout keeps `"max"`, since its lattice is calibrated from the
  largest symbol; the mosaic layout is unaffected, because its symbol scale
  comes from the tile lattice. An unrecognized value raises `ValueError` instead
  of silently behaving as `"max"`.
  ([#42](https://github.com/bright-fakl/carto-flow/pull/42))
- **Bundled datasets are GeoParquet rather than GeoJSON.** `world.geojson`,
  `us_states.geojson` and `cities.geojson` were replaced by `.parquet` files and
  `pyarrow` became a required dependency. `load_world`, `load_us_states` and
  `load_sample_cities` are unchanged; code that opened the packaged files
  directly is not.
  ([#17](https://github.com/bright-fakl/carto-flow/pull/17))

`MosaicLayout` is new in this release, so its option changes below break only
code written against an unreleased `main`:

- `HungarianOptions.gap_bridge_mult` and `HungarianOptions.disconnected_score_weight`
  were removed; both were measurably inert.
  ([#43](https://github.com/bright-fakl/carto-flow/pull/43))
- `HungarianOptions.max_connectivity_iters` default 15 -> 5, and
  `disconnected_penalty_mult` (float) was replaced by `penalize_disconnected`
  (bool). ([#48](https://github.com/bright-fakl/carto-flow/pull/48))
- `MosaicLayoutOptions.spacing` default 0.0 -> 0.05, matching the grid layout.
  Rendering only. ([#56](https://github.com/bright-fakl/carto-flow/pull/56))

### Added

- `MosaicLayout`, a contiguous tilegram layout for the symbol cartogram: each
  region receives a connected block of lattice tiles, assigned by a Hungarian
  matching over a morphed target field and repaired by chain swaps. Accepts both
  `tile_count` and `group_by`.
  ([#21](https://github.com/bright-fakl/carto-flow/pull/21))
- `FlowDensityLayout`, which advects symbols along the gradient of a smoothed
  density field derived from their target sizes, with `cross_group_pull_scale`
  to separate groups.
  ([#19](https://github.com/bright-fakl/carto-flow/pull/19))
- `voronoi_cartogram`, a new submodule producing area-equalized Voronoi
  cartograms by Lloyd relaxation, with raster and geometric backends, geodesic
  labeling, contiguity analysis and repair, visualization and animation.
  ([#15](https://github.com/bright-fakl/carto-flow/pull/15))
- A bundled ACS 2020 census snapshot. `load_us_census` reads it for its default
  resolution, so the common path needs no Census API key, no network access and
  no optional dependency. Requests outside the snapshot still fall back to
  `censusdis`. Congressional districts were added as a resolution, alongside
  `load_us_state_population` for a yearly population series.
  ([#13](https://github.com/bright-fakl/carto-flow/pull/13),
  [#16](https://github.com/bright-fakl/carto-flow/pull/16),
  [#17](https://github.com/bright-fakl/carto-flow/pull/17))
- `MosaicLayoutOptions.min_one_tile_per_region`, which places a region left
  without any tile on the nearest free cell. A warning names the regions that
  would otherwise disappear.
  ([#47](https://github.com/bright-fakl/carto-flow/pull/47))
- Grouped symbol cartograms: `group_by`, `tile_count`, `collapse_group`,
  `tile_size_expansion` and `pre_scale` on `create_symbol_cartogram` and
  `create_layout`, per-group styling through `Styling.set_group_symbol`,
  `Styling.group_transform` and `Styling.set_group_params`, and the
  `dorling_grouped_cartogram` / `geographic_grouped_cartogram` entry points.
  ([#19](https://github.com/bright-fakl/carto-flow/pull/19))
- Flow cartogram performance options: `MorphOptions.parallel_fft` and
  `parallel_density` for threaded FFT and density rasterization, a bounding-box
  filter, and `MorphOptions.benchmark` with a `Benchmark` object recording
  per-stage timings.
  ([#7](https://github.com/bright-fakl/carto-flow/pull/7),
  [#11](https://github.com/bright-fakl/carto-flow/pull/11),
  [#14](https://github.com/bright-fakl/carto-flow/pull/14))
- Shared geometry utilities in `carto_flow.geo_utils`: `explode_geodataframe`,
  `compute_connected_components`, `components_from_adjacency`,
  `prescale_connected_components`, `densify_coverage`, `repair_contiguity`,
  `repair_adjacency`, `repair_compactness` and `repair_group_assignment`.
  ([#18](https://github.com/bright-fakl/carto-flow/pull/18))

### Changed

- `SymbolCartogram.to_geodataframe(level="group", ...)` read the group index as
  a row index into the source GeoDataFrame, so group attributes were taken from
  an unrelated region whenever a group's first member was not at that row. It
  now reads the group's first source row. Output that relied on the old behavior
  was wrong. ([#57](https://github.com/bright-fakl/carto-flow/pull/57))
- The bundled `world.parquet` was repaired: invalid rings were fixed and
  boundaries densified so the dataset survives reprojection. World cartograms
  differ slightly from 1.x.
  ([#45](https://github.com/bright-fakl/carto-flow/pull/45))
- `MosaicLayoutOptions.interior_bonus` default 0.5 -> 2.0, which reduces split
  regions. ([#40](https://github.com/bright-fakl/carto-flow/pull/40))
- Mosaic component tile pools are disjoint, so a tile can no longer be claimed
  by two geographic components.
  ([#46](https://github.com/bright-fakl/carto-flow/pull/46))

### Fixed

- Flow cartogram: a zero sizing value made `mean_log_error` and `max_log_error`
  infinite for the whole morph, defeating the convergence check and emitting
  divide-by-zero warnings. The convergence loop now floors the area ratio at one
  grid cell area. ([#35](https://github.com/bright-fakl/carto-flow/pull/35))
- `prescale_connected_components` used signed values, so a component whose values
  summed to zero was skipped as carrying no data; it now takes absolute values,
  collapses a zero-target component to exactly zero area, and rejects an all-zero
  dataset. ([#38](https://github.com/bright-fakl/carto-flow/pull/38))
- Symbol cartogram: `plot_adjacency` drew edges from raw tile positions for
  grouped results instead of aggregating tiles back to geometry level; packing
  convergence metrics went non-finite for zero-size symbols; a `tile_count` of
  zero crashed the mosaic layout; an input with no adjacent pairs, or a single
  symbol, crashed or never converged under the packing layout.
  ([#19](https://github.com/bright-fakl/carto-flow/pull/19),
  [#38](https://github.com/bright-fakl/carto-flow/pull/38),
  [#41](https://github.com/bright-fakl/carto-flow/pull/41),
  [#54](https://github.com/bright-fakl/carto-flow/pull/54))
- Mosaic connectivity repair: repair was scored by disconnected tiles rather
  than split regions, stranded ring tiles were never pulled back into empty core
  tiles, enclosed holes survived when their core status differed, and the
  swap-back reach was too short to close longer splits.
  ([#29](https://github.com/bright-fakl/carto-flow/pull/29),
  [#30](https://github.com/bright-fakl/carto-flow/pull/30),
  [#31](https://github.com/bright-fakl/carto-flow/pull/31),
  [#32](https://github.com/bright-fakl/carto-flow/pull/32),
  [#34](https://github.com/bright-fakl/carto-flow/pull/34))
- `MosaicLayout` read the per-symbol group id array as if it were per-geometry,
  corrupting connectivity repair and per-region tile counts.
  ([#23](https://github.com/bright-fakl/carto-flow/pull/23))
- Voronoi cartogram: degenerate cells broke adjacency and line clipping and made
  the area equalizer run away, raster cell extraction lost whole cells, the
  `coverage_simplify` tolerance was interpreted in the wrong units, and
  `simplify_coverage` produced sliver interior rings.
  ([#24](https://github.com/bright-fakl/carto-flow/pull/24),
  [#25](https://github.com/bright-fakl/carto-flow/pull/25),
  [#27](https://github.com/bright-fakl/carto-flow/pull/27),
  [#28](https://github.com/bright-fakl/carto-flow/pull/28))
- `carto_flow.flow_cartogram.__all__` listed `Harmonic`, a name the package
  never defined, which made `from carto_flow.flow_cartogram import *` fail.
  ([#14](https://github.com/bright-fakl/carto-flow/pull/14))

### Performance

- The flow cartogram morph is substantially faster than 1.1.2. Measured on
  contiguous US states with identical geometry and options, serial in both
  versions: 3.5x at a 128-cell grid, 5.3x at the default 256, 10.0x at 512 and
  11.6x at 1024. Iteration counts are identical at every grid size, so the
  convergence path is unchanged — the work per iteration got cheaper. The gain
  is in the density rasterization and FFT solve rather than in vertex
  advection, so it grows with grid size and shrinks as vertex count rises.
  ([#11](https://github.com/bright-fakl/carto-flow/pull/11))
- `repair_contiguity` skips path enumeration for pairs it cannot connect, and
  mosaic calibration skips adjacency computation and vectorizes lattice
  adjacency. ([#36](https://github.com/bright-fakl/carto-flow/pull/36),
  [#44](https://github.com/bright-fakl/carto-flow/pull/44))

[2.0.0]: https://github.com/bright-fakl/carto-flow/releases/tag/2.0.0

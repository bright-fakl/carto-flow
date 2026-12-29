# Voronoi Cartogram

Centroidal Voronoi Tessellation (CVT) cartograms via Lloyd relaxation.

## Overview

The `voronoi_cartogram` module places geometry centroids so that each point
claims an equal-area Voronoi cell, or with weights a power-diagram cell of
weight-proportional area, within the outer union boundary. The result is a set of non-overlapping tiles that
collectively preserve the topology of the input while making cell areas
proportional to a data variable.

**Core Algorithm**: give the cells their target areas → move every generator to
the centroid of its cell → repeat until the generators have stopped moving. The
[explanation](../../explanations/voronoi-cartogram-algorithm.md) describes the algorithm.

```mermaid
graph TD
    A[Input GeoDataFrame] --> B[Prescale components]
    B --> C[Initialize centroids]
    C --> D[Compute cells with their target areas]
    D --> E[Compute cell centroids]
    E --> F[Move generators]
    F --> G[Convergence check]
    G -->|Not converged| D
    G -->|Converged| H[VoronoiCartogram]
```

## Main Interface

| Sub-module | Description |
|------------|-------------|
| **[API](api.md)** | `create_voronoi_cartogram`, `make_groups_contiguous` |
| **[Options](options.md)** | `VoronoiOptions`, `TopologyRepair` — iteration count, stopping criteria, topology repair, springs, anchor, grid of the elastic outline |
| **[Result](result.md)** | `VoronoiCartogram`, `TopologyAnalysis`, `TopologyRepairReport` — positions, cells, metrics, plot & repair methods |
| **[History](history.md)** | `VoronoiSnapshot` — per-iteration snapshot |

## Analysis

| Sub-module | Description |
|------------|-------------|
| **[Contiguity](contiguity.md)** | `make_groups_contiguous` — join the cells of each group of an unweighted cartogram |

## Output

| Sub-module | Description |
|------------|-------------|
| **[Visualization](visualization.md)** | `plot_cartogram`, `plot_comparison`, `plot_convergence`, `plot_displacement`, `plot_topology`, `plot_topology_repair` |
| **[Animation](animation.md)** | `animate_voronoi_history`, `save_animation` |

## Workflow Patterns

### Basic Voronoi Cartogram

```python
import carto_flow.voronoi_cartogram as vor
import carto_flow.data as examples

us_states = examples.load_us_census(population=True)

result = vor.create_voronoi_cartogram(
    us_states,
    weights="Population (Millions)",
)
result.plot(facecolor="Population (Millions)", legend=True)
```

### Cell Areas and Outline

```python
# equal areas (default), or areas by a value
result = vor.create_voronoi_cartogram(gdf)
result = vor.create_voronoi_cartogram(gdf, weights="value")

# plain Voronoi cells of unequal areas
result = vor.create_voronoi_cartogram(gdf, area_control=False)

# an outline that changes shape
result = vor.create_voronoi_cartogram(
    gdf, weights="value",
    elasticity=1.0,
    options=vor.VoronoiOptions(grid_resolution=400),
)

# cells on the sphere
result = vor.create_voronoi_cartogram(world, weights="pop_est", projection="sphere")
```

### Groups and Topology Repair

`group_by` keeps the regions of a group together, such as the districts of a state.
With equal areas cells are exchanged between regions after the points have settled.
With `weights`, a spring pulls the regions of a group together. Neither guarantees
that no group is split. A [grouped cartogram](../../how-to/grouped-cartograms.ipynb),
which gives each group one cell and fills it with the members, keeps groups together
better, with straight borders between them; a group can still be split where the
outline cuts its cell apart.

```python
result = vor.create_voronoi_cartogram(districts, group_by="state")

# the same repair on a result computed without it
result = vor.create_voronoi_cartogram(states)
report = result.repair_topology()
print(report.after)
```

See [Topology Repair](../../explanations/voronoi-cartogram-contiguity.md).

### Recording History

```python
# record_history=True captures every iteration; pass an int to subsample
result = vor.create_voronoi_cartogram(
    gdf, weights="value",
    options=vor.VoronoiOptions(record_history=5),  # snapshot every 5 iters
)
for snap in result.history:
    print(f"Iter {snap.iteration}: max_step={snap.max_step:.4g}")
```

### Export

```python
gdf_result = result.to_geodataframe()
gdf_result.to_file("voronoi_cartogram.gpkg")
```

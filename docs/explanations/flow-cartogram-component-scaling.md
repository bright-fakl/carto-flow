# Scaling of Separate Landmasses

In a flow cartogram, a region changes its area by taking area from its neighbors or giving area to them. Landmasses that
are separated by water have no shared border, so a whole landmass can only grow or shrink by moving its coastline into
the surrounding water. `MorphOptions(component_scaling=...)` selects how the size of a whole landmass changes.

| `component_scaling` | How the size of a landmass changes |
|---|---|
| `"none"` (default) | The flow moves the coastline, step by step, as it moves every other border. |
| `"prescale"` | Before the flow starts, each group of touching regions is scaled toward its target area in one step, without overlapping another group. |
| `"prescale-exact"` | As `"prescale"`, but each group is scaled to its target area; overlapping groups raise an error. |
| `"flow"` | While the flow runs, each landmass grows or shrinks as a whole shape. |

With `"none"`, a coastline that the flow moves a long way can lose its shape: it can be drawn out into a thin thread,
and some maps never reach their target areas.

`"prescale"` is fast, but `"flow"` has two advantages over it:

- **Growing landmasses get room.** `"prescale"` scales each landmass about its own center and does not move it, so a
  growing landmass stops where it would cover the landmass next to it, and the morph has to do the rest by moving
  coastlines. With `"flow"`, landmasses grow and move together, step by step, and make room for each other.
- **Landmarks and displacement coordinates stay consistent with the map.** See
  [Landmarks and displacement coordinates](#landmarks-and-displacement-coordinates).

## What counts as a landmass

carto-flow decides which polygons form a landmass before the morph starts. The options and results call a landmass a
*component*.

1. Polygons that share a border form one landmass, also when they belong to different regions.
2. Islands of one region that lie close together are linked into one landmass. Two polygons count as close when the gap
   between them is less than 4 % of $\sqrt{A}$, where $A$ is the total land area of the map and $\sqrt{A}$ is the side
   of a square with that area. Linking never joins two large landmasses into one.
3. Every other polygon is a landmass of its own, however small it is.

A region that consists of several polygons can therefore belong to several landmasses. For example, an overseas
territory is a landmass of its own.

A map with only one landmass gives the same result with `"flow"` as with `"none"`.

## Pre-scaling without overlap

A landmass that has to shrink is scaled to its target area. The landmasses that have to grow are grown together, each
by the same fraction of its change of area. Where two landmasses meet, the growing ones of the pair keep the size they
have then, and the others grow on. Each landmass therefore stops on its own, and a small island next to a coast also
stops the landmass behind that coast. Shrinking can still make a landmass cover another one that it surrounds; a
warning reports this.

`"prescale-exact"` scales every landmass to its target area and raises a `ValueError` when two landmasses then overlap
by more than 1 % of the area of the smaller region. It suits maps whose landmasses have room to grow.

## What happens during the morph

The morph runs in many small steps. With `"flow"`, a step has two movements that are added together.

**The landmasses grow or shrink.** Each landmass has a target area: the sum of the target areas of its regions. A
region with polygons in several landmasses divides its target area among its polygons in proportion to their areas. The
landmass grows or shrinks about its center, equally in all directions, toward that target area. Its shape stays the
same.

**The regions within a landmass exchange area.** The flow of a plain morph moves borders until every region has its
share of the area of its landmass.

Growing landmasses need room, so the landmasses also move. carto-flow chooses the movements of all landmasses together,
so that the water between two neighboring landmasses widens or narrows in proportion to the growth of those two
landmasses. A pair of landmasses has less influence the farther apart the two landmasses are.

On its own land, a landmass moves exactly as described above. Over water, the movement of a landmass fades with the
distance from its coast, so that the water is deformed smoothly. Where another landmass is closer, the movement fades
faster, so that each side of a narrow strait moves with its own landmass.

## On the sphere

With `projection="sphere"`, a landmass grows from its center along the surface of the globe, moves by turning about the
center of the globe, and all distances are measured along the surface. On the sphere, `"prescale"` and `"prescale-exact"`
follow the same rules as in the plane, with each group of touching regions scaled about its center on the globe. See
[Flow Cartogram on the Sphere](flow-cartogram-sphere.md).

## Settings

The defaults suit most maps. All distances are in the units of the coordinates in which the cartogram is computed, for
example meters.

| Option | Default | What the option sets |
|---|---|---|
| `component_strength` | `1.0` | The part of each landmass's change of size that is done by growing or shrinking the whole landmass, from 0 to 1. The flow between the regions does the rest. |
| `component_blend_width` | $0.0155\sqrt{A}$, at least 1.5 grid cells | The distance from a coast over which the movement of a landmass fades into the water. A larger value deforms a wider strip of water. |
| `component_reach` | $0.163\sqrt{A}$ | The distance over which landmasses influence each other's movement. |

Some options act only on the flow between the regions:
`Dx`, `Dy`, `anisotropy` and `density_mod` change the flow between the regions. They do not change how landmasses grow
and move.

## Landmarks and displacement coordinates

Landmarks, such as cities or routes, and displacement coordinates, such as a grid that shows the deformation, are
carried along with the map.

- With `"flow"`, every point moves with the same continuous movement as the geometries, on land and in the water. Lines
  that cross a coast stay connected.
- With `"prescale"` or `"prescale-exact"`, a landmark on land is scaled with its landmass, but a point in the water is not moved by the
  scaling. A line or a polygon that crosses a coast is therefore broken apart at the coast. Displacement coordinates are
  not scaled at all, unless `prescale_coords=True`, and then in the same way as landmarks.

## Ladders of grids and workflows

A [ladder of grids](flow-cartogram-workflow.md) morphs a map on a coarse grid first and then on finer grids. Every grid
of the ladder uses `"flow"`, with the landmasses of the input map. A later `morph()` of the same workflow also uses the
landmasses of the input map. To use the landmasses of an already morphed map instead, create a new cartogram from the
morphed geometries. Ladders of grids are not available with `projection="sphere"`.

## Inspecting the result

`Cartogram.components` holds the landmass number of every polygon of the input, in the order of
`shapely.get_parts(geometries)`.

With `save_internals=True`, every snapshot holds:

| Field | Content |
|---|---|
| `rho` | The density of the regions. |
| `rho_flow` | The density that drives the flow between the regions. |
| `vx`, `vy` | The velocity that moves the geometries: both movements together. |
| `vx_scaling`, `vy_scaling` | The part of the velocity that grows and moves the landmasses. |

## Limits

- `"flow"` changes the size of landmasses relative to each other. It does not change shapes within a landmass: a region
  that the flow squeezes into a thin strip stays a thin strip.
- A map in which one landmass holds almost all regions, such as the counties of one country, looks much the same as with
  `"none"`.
- A small island far from all other landmasses stays about where it is, also when a large landmass next to it grows.
- Points in the water close to a coast can be strongly distorted. This affects landmarks and displacement coordinates
  that are not on land.
- When a grid cell is wider than the default blend width, the blend width is set to 1.5 grid cells, and the result
  depends on the grid size.
- A step with `"flow"` takes longer than a step of a plain morph, mostly for maps with detailed coastlines. See
  [Flow Cartogram Performance](../performance/flow-cartogram.ipynb).

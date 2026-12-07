"""
Tilegram of Grouped Regions
===========================

One hexagon per US congressional district, with the districts of a state
held together as a single connected block.

``group_by`` names the column that defines the blocks. ``TileLayout`` then
keeps every group's tiles together, so the states remain readable even
though each state is drawn only as a cluster of its own districts.
"""

# %%
# Load the congressional districts.
#
# With no ``tile_count`` column, every region receives exactly one tile, so
# the map holds one hexagon per district.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import carto_flow.data as examples
import carto_flow.symbol_cartogram as smb
from carto_flow import get_style

districts = examples.load_us_census(population=True, level="congressional_district")

# %%
# Give each state a fill color.
#
# The colors cycle through a short palette in alphabetical order of state
# name; they carry no meaning beyond making the block of each state visible
# against its neighbors.
palette = ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3", "#937860", "#64b5cd", "#8c8c8c"]
state_names = sorted(districts["State Name"].unique())
districts["Color band"] = districts["State Name"].map({
    name: f"band {i % len(palette)}" for i, name in enumerate(state_names)
})
color_map = {f"band {i}": color for i, color in enumerate(palette)}

# %%
# Build the tilegram, grouping the districts by state.
symbol_carto = smb.create_symbol_cartogram(
    districts,
    group_by="State Name",
    layout=smb.TileLayout(spacing=0.08),
    show_progress=False,
)

# %%
# Plot the result.
#
# The districts of a state form one patch of color, in roughly the place
# and with roughly the shape the state has on the ground. The number of
# hexagons in a patch is that state's district count, so patch size tracks
# population rather than area. Lattice tiles that no district uses stay
# empty.
fig, ax = plt.subplots(1, 1, figsize=(11, 7))
get_style().apply(fig)

_ = symbol_carto.plot(
    ax=ax,
    facecolor="Color band",
    cmap=color_map,
    edgecolor="white",
    linewidth=0.8,
    labels="State Abbreviation",
    label_fontsize=5.5,
    label_color="w",
    legend=False,
)

ax.set_axis_off()
plt.tight_layout()

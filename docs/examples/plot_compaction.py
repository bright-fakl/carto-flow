"""
Compaction
==========

The countries of South America with rounder shapes and unchanged areas.
Uses `carto_flow.compact_coverage`.
"""

# %%
# Load the countries and project them to an equal-area coordinate system.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import carto_flow.data as examples
from carto_flow import compact_coverage, get_style

world = examples.load_world()
south_america = world[world.continent == "South America"].to_crs("ESRI:102033")

compacted = compact_coverage(south_america, strength=0.3).to_geodataframe()

# %%
# Plot the input and the compacted map.
style = get_style()
colors = [style.palettes.categorical[i % len(style.palettes.categorical)] for i in range(len(south_america))]

fig, axes = plt.subplots(1, 2, figsize=(10, 6), sharex=True, sharey=True)
style.apply(fig)
for ax, gdf, title in zip(axes, (south_america, compacted), ("Input", "Compacted"), strict=False):
    gdf.plot(ax=ax, color=colors, edgecolor="white", linewidth=0.8)
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()

"""
Scaling of Separate Landmasses
==============================

With `component_scaling="flow"` each continent and island grows or shrinks as a whole shape while the flow cartogram
is computed.
"""

# %%
# Build the cartogram of the world population. A map of the whole world is computed on the sphere.

import warnings

import matplotlib.pyplot as plt

from carto_flow.data import load_world
from carto_flow.flow_cartogram import MorphOptions, create_flow_cartogram

# hide the notes about the chosen projection and about small defects of the input borders
warnings.filterwarnings("ignore", category=UserWarning)

world = load_world()

cartogram = create_flow_cartogram(world, "pop_est", options=MorphOptions(component_scaling="flow", show_progress=False))

# %%
# Draw the input map and the cartogram in an equal-area projection.

fig, axes = plt.subplots(2, 1, figsize=(10, 10))
for ax, gdf, title in zip(
    axes, [world, cartogram.to_geodataframe()], ["Countries", "Countries sized by population"], strict=False
):
    gdf.to_crs("EPSG:8857").plot(ax=ax, column=world["continent"], cmap="tab10", edgecolor="black", linewidth=0.2)
    ax.set_title(title)
    ax.set_axis_off()
plt.tight_layout()
plt.show()

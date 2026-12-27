"""
Colors by position
==================

Color every region by where it is on the input map, and see where it went in a cartogram.
"""

import matplotlib.pyplot as plt

from carto_flow import create_flow_cartogram, create_symbol_cartogram, position_colors
from carto_flow.data import load_us_census
from carto_flow.flow_cartogram import MorphOptions

states = load_us_census(population=True)
states["color"] = position_colors(states)

# %%
# The colors are computed from the input map and stored in a column, which a cartogram keeps with its rows.
# Plotted on the cartogram, they show where each state is.

flow = create_flow_cartogram(states, "Population", options=MorphOptions(show_progress=False)).to_geodataframe()
symbols = create_symbol_cartogram(states, "Population", show_progress=False).to_geodataframe()

fig, axes = plt.subplots(1, 3, figsize=(15, 3.5))
for ax, title, frame in zip(axes, ["Input", "Flow cartogram", "Circles"], [states, flow, symbols], strict=True):
    frame.plot(ax=ax, color=frame["color"], edgecolor="white", linewidth=0.3)
    ax.set_title(title)
    ax.set_axis_off()
plt.tight_layout()

# %%
# With ``by``, the regions of every group get the full range of colors, to show the arrangement within a group.

counties = load_us_census(level="county", population=True)
fig, ax = plt.subplots(figsize=(10, 6))
counties.plot(ax=ax, color=position_colors(counties, by="State Name"), linewidth=0)
ax.set_axis_off()
plt.tight_layout()

"""
Grouped Cartogram
=================

States sized by population as a flow cartogram, and each state filled with its counties, sized by their population
and arranged like they are on the map. A county's color says where it is in its state.
"""

import matplotlib.pyplot as plt

from carto_flow import create_grouped_cartogram, position_colors, subdivide
from carto_flow.data import load_us_census
from carto_flow.flow_cartogram import MorphOptions
from carto_flow.geo_utils import densify_coverage

counties = load_us_census(level="county", population=True)
counties = counties[counties.Region == "Northeast"].reset_index(drop=True).to_crs("EPSG:5070")
counties = densify_coverage(counties, max_segment_length=5_000)
colors = position_colors(counties, by="State Name")

result = create_grouped_cartogram(
    "flow", counties, by="State Name", size="Population", options=MorphOptions(show_progress=False)
)
filled, _ = subdivide(
    result.groups, result.members, by="State Name", size="Population", method="proportional", by_position=True
)

fig, axes = plt.subplots(1, 3, figsize=(15, 6))
maps = [
    ("counties", counties, counties.dissolve("State Name")),
    ("moved with their state", result.members, result.groups),
    ("sized by their population", filled, result.groups),
]
for ax, (title, members, states) in zip(axes, maps, strict=True):
    members.plot(ax=ax, color=colors, edgecolor="white", linewidth=0.2)
    states.boundary.plot(ax=ax, color="black", linewidth=0.6)
    ax.set_title(title)
    ax.set_axis_off()
plt.tight_layout()

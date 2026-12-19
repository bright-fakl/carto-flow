"""
Ways to Split a Region
======================

Divide a shape into parts with given shares of its area: as a treemap, as slices around the center, or as a
treemap in polar form that cuts by angle and by ring.
"""

import geopandas as gpd
import matplotlib.pyplot as plt

from carto_flow.data import load_us_census
from carto_flow.proportional_cartogram import split

states = load_us_census(population=True).set_index("State Name").to_crs("EPSG:5070")
shape = states.geometry["Illinois"]
fractions = [0.4, 0.3, 0.2, 0.1]
colors = ["#3a0ca3", "#d00000", "#00b4d8", "#ffba08"]


def draw(ax, parts, title):
    gpd.GeoSeries(list(parts)).plot(ax=ax, color=colors, edgecolor="white", linewidth=0.8)
    ax.set_title(title)
    ax.set_axis_off()


# %%
# The parts follow the order of the fractions. By default the radial treemap chooses each cut from the shape of
# the piece, which on an elongated shape can give the same result as the radial slices; ``cuts="alternate"`` takes
# turns between angle and ring.

variants = {
    "treemap": {"strategy": "treemap"},
    "radial": {"strategy": "radial"},
    "radial treemap, alternating": {"strategy": "radial_treemap", "cuts": "alternate"},
    "radial treemap, ring first": {"strategy": "radial_treemap", "first_cut": "ring"},
}
fig, axes = plt.subplots(1, len(variants), figsize=(14, 4.5))
for ax, (title, options) in zip(axes, variants.items(), strict=True):
    draw(ax, split(shape, fractions, **options), title)
plt.tight_layout()
plt.show()

# %%
# With ``positions``, one point per part, the parts are arranged like the points. Here the first part belongs in
# the south, the second in the north, the third in the west and the fourth in the east.

center = shape.centroid
positions = [
    (center.x, center.y - 1e5),
    (center.x, center.y + 1e5),
    (center.x - 1e5, center.y),
    (center.x + 1e5, center.y),
]

fig, axes = plt.subplots(1, 3, figsize=(11, 4.5))
arranged = {
    "treemap": {"strategy": "treemap"},
    "radial": {"strategy": "radial"},
    "radial treemap, alternating": {"strategy": "radial_treemap", "cuts": "alternate"},
}
for ax, (title, options) in zip(axes, arranged.items(), strict=True):
    draw(ax, split(shape, fractions, positions=positions, **options), title)
plt.tight_layout()
plt.show()

# %%
# ``direction`` sets the angle of the straight cuts: the direction, in degrees counterclockwise from east, in which
# the parts follow each other. ``"vertical"`` is 0 and ``"horizontal"`` is 90. The default strategy with
# ``alternate=False`` cuts parallel strips; the treemap takes turns between the angle and the one at a right angle
# to it.

angles = [0, 30, 60]
fig, axes = plt.subplots(2, len(angles), figsize=(11, 8.5))
for column, angle in enumerate(angles):
    draw(axes[0, column], split(shape, fractions, direction=angle, alternate=False), f"strips, {angle} degrees")
    draw(axes[1, column], split(shape, fractions, direction=angle, strategy="treemap"), f"treemap, {angle} degrees")
plt.tight_layout()
plt.show()

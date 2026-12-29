"""
Voronoi Cartogram with Elastic Boundary
========================================

Population cartogram of US States, once inside the rigid outline and
once with an elastic outline that deforms with the population density.
In both, cell areas are proportional to population.
"""

# %%
# Load dataset and run with a rigid outline (left) and an elastic outline (right).
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import carto_flow.data as examples
import carto_flow.voronoi_cartogram as vor
from carto_flow import get_style

us_states = examples.load_us_census(population=True)

result_fixed = vor.create_voronoi_cartogram(
    us_states,
    weights="Population (Millions)",
)

result_elastic = vor.create_voronoi_cartogram(
    us_states,
    weights="Population (Millions)",
    elasticity=1.0,
    options=vor.VoronoiOptions(grid_resolution=256),
)

# %%
# Plot the two results side by side.
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
get_style().apply(fig)
for ax, res, title in zip(
    axes,
    [result_fixed, result_elastic],
    ["Rigid outline", "elasticity=1.0"],
    strict=False,
):
    res.plot("Population (Millions)", ax=ax)
    ax.set(title=title)
    ax.axis("off")
plt.tight_layout()

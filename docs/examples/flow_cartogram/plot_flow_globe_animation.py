"""
Flow Cartogram on a Globe
=========================

A world population cartogram computed on the sphere, animated on a globe with `animate_globe`: first from a fixed
point of view, then while the globe turns.
"""

# %%
# Build the cartogram with snapshots. Data that covers the whole earth is computed on the sphere.

import carto_flow.data as examples
import carto_flow.flow_cartogram as flow
from carto_flow import animate_globe

world = examples.load_world()

cartogram = flow.create_flow_cartogram(
    world, "pop_est", options=flow.MorphOptions(snapshot_every=10, show_progress=False)
)

# %%
# A fixed view. ``view`` is a ``(longitude, latitude)`` or a geometry to center on.

anim = animate_globe(
    cartogram,
    view=(70, 20),
    duration=3.0,
    fps=8,
    interpolation="linear",
    facecolor="pop_est",
    norm="log",
    figsize=(5, 5),
    title="iteration {iteration:.0f}",
)

# %%
# A turning view: ``view`` is a start and an end. Here the globe turns from South America to East Asia while the
# cartogram forms.

turning = animate_globe(
    cartogram,
    view=(world[world.name == "Brazil"], (110, 30)),
    duration=3.0,
    fps=8,
    interpolation="linear",
    facecolor="pop_est",
    norm="log",
    figsize=(5, 5),
    title="iteration {iteration:.0f}",
)

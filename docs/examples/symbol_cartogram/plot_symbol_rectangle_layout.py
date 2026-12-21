"""
Rectangle Layout
================

Place rectangles of one aspect ratio with the packing layout, and choose how overlapping rectangles are pushed apart.
"""

# %%
# ``shape="rectangle"`` makes the layout treat the symbols as axis-aligned rectangles with the area of the circles. The
# width / height ratio is the argument ``aspect`` of ``create_symbol_cartogram``, the same for all symbols. Draw the
# result with ``RectangleSymbol(aspect)``, the canonical symbol of the layout.

import matplotlib.pyplot as plt

import carto_flow.data as examples
import carto_flow.symbol_cartogram as smb
from carto_flow import get_style

us_states = examples.load_us_census(population=True)

square = smb.create_symbol_cartogram(
    us_states,
    "Population",
    layout=smb.PackingLayout(shape="square", spacing=0.0),
    styling=smb.Styling(symbol="square"),
    show_progress=False,
)
wide = smb.create_symbol_cartogram(
    us_states,
    "Population",
    aspect=1.6,
    layout=smb.PackingLayout(shape="rectangle", spacing=0.0),
    styling=smb.Styling(symbol=smb.RectangleSymbol(1.6)),
    show_progress=False,
)

# %%
# Plot squares and rectangles side by side.

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
get_style().apply(fig)

for ax, carto, title in [
    (axes[0], square, 'Squares (shape="square")'),
    (axes[1], wide, 'Rectangles (shape="rectangle", aspect=1.6)'),
]:
    carto.plot(ax=ax, facecolor="Population (Millions)", legend=False)
    ax.set_title(title)

plt.tight_layout()

# %%
# The option ``push_rule`` sets the line along which two overlapping rectangles are pushed apart: ``"axis"`` (default)
# the coordinate axis with the largest offset relative to the extent of the pair, ``"axis_min"`` the axis with the
# smaller penetration, and ``"line"`` the line between the centers.

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
get_style().apply(fig)

for ax, rule in zip(axes, ["axis", "axis_min", "line"], strict=True):
    carto = smb.create_symbol_cartogram(
        us_states,
        "Population",
        aspect=1.6,
        layout=smb.PackingLayout(shape="rectangle", push_rule=rule, spacing=0.0),
        styling=smb.Styling(symbol=smb.RectangleSymbol(1.6)),
        show_progress=False,
    )
    carto.plot(ax=ax, facecolor="Population (Millions)", legend=False)
    ax.set_title(f'push_rule="{rule}"')

plt.tight_layout()

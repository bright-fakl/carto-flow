"""
Rectangle Layout
================

Place rectangles of one aspect ratio or of the shape of each region with the packing layout, and choose how overlapping
rectangles are pushed apart.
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

# %%
# ``aspect`` also takes one ratio per region: the name of a column, an array with one ratio per row, or a ratio derived
# from the polygon of each region. ``"bbox"`` is the ratio of the bounding box of the whole region, clipped to 1/3 to 3;
# ``"geometry"`` is the ratio of the bounding box of its largest polygon (so that islands do not count), not clipped;
# ``"moments"`` is the ratio of the spread of the area along x and y, clipped to 1/3 to 3. Every rectangle keeps the area
# that its value gives, and the result draws each region with its own rectangle.

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
get_style().apply(fig)

us_states.plot(ax=axes[0], facecolor="none", edgecolor="0.3", linewidth=0.5)
axes[0].set_title("Input")
axes[0].set_axis_off()

for ax, source in zip(axes[1:], ["bbox", "geometry"], strict=True):
    carto = smb.create_symbol_cartogram(
        us_states,
        "Population",
        aspect=source,
        layout=smb.PackingLayout(shape="rectangle", spacing=0.0),
        show_progress=False,
    )
    carto.plot(ax=ax, facecolor="Population (Millions)", legend=False)
    ax.set_title(f'aspect="{source}"')

plt.tight_layout()

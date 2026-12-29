"""Animations of the explanation "Voronoi Cartogram Algorithm".

Draws the two animations of ``docs/explanations/voronoi-cartogram-algorithm.md``: the relaxation of plain cells, and
the relaxation with area control. The cells come from the code that ``create_voronoi_cartogram`` runs
(:class:`~carto_flow.voronoi_cartogram.fields._field.CellField`), and the last state of each animation is checked
against the result of that function. The documentation build runs it through the hook
``docs/hooks/generate_diagrams.py`` and writes the files to ``docs/generated/diagrams``, which is not committed. To
draw them by hand:

    python docs/diagrams/make_voronoi_figures.py [OUTPUT_DIRECTORY]
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import shapely
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.patheffects import withStroke
from PIL import Image
from shapely.geometry import MultiPoint, Polygon

from carto_flow import PlotStyle
from carto_flow.geo_utils.interior import central_points
from carto_flow.voronoi_cartogram import create_voronoi_cartogram
from carto_flow.voronoi_cartogram.fields._field import STEP_AREA_TOL, CellField

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "generated" / "diagrams"
STYLE = PlotStyle.default()
SURFACE = STYLE.rc["figure.facecolor"]
TEXT = STYLE.rc["text.color"]
COLORS = [*STYLE.palettes.categorical, "#b59f73"]

# The toy map: an island and eleven regions, each the part of the island nearest to one seed
OUTLINE = Polygon([
    (0.4, 1.2), (1.6, 0.5), (3.2, 0.9), (4.6, 0.3), (6.4, 0.8), (7.6, 0.4), (9.4, 1.4), (9.8, 3.0), (8.8, 3.8),
    (9.4, 5.2), (8.2, 6.4), (6.6, 5.8), (5.2, 6.6), (3.4, 6.2), (2.4, 7.0), (0.8, 6.2), (1.0, 4.6), (0.2, 3.4),
])  # fmt: skip
SEEDS = [
    (1.02, 5.69), (1.6, 1.99), (4.22, 5.26), (4.37, 2.06), (5.67, 4.91), (6.91, 1.4), (7.13, 3.03), (7.06, 4.36),
    (8.44, 2.83), (7.54, 4.35), (8.31, 4.73),
]  # fmt: skip
VALUES = np.array([6, 18, 7, 15, 9, 11, 13, 10, 4, 8, 5], dtype=float)
NAMES = "ABCDEFGHIJK"

# Time of a frame of a motion, in milliseconds
FRAME = 80
# End of the axis of the bars, in % of the map
BAR_LIMIT = 23.0


def toy_map() -> gpd.GeoDataFrame:
    cells = shapely.voronoi_polygons(MultiPoint(SEEDS), extend_to=OUTLINE, ordered=True)
    return gpd.GeoDataFrame({"value": VALUES}, geometry=[OUTLINE.intersection(c) for c in shapely.get_parts(cells)])


def _path(geometry) -> MplPath:
    """The rings of a polygon or multipolygon as one path; empty for a cell without area."""
    rings = [
        MplPath(np.asarray(ring.coords), closed=True)
        for part in shapely.get_parts(geometry)
        if part.geom_type == "Polygon" and not part.is_empty
        for ring in (part.exterior, *part.interiors)
    ]
    return MplPath.make_compound_path(*rings) if rings else MplPath(np.zeros((0, 2)))


class _Canvas:
    """A map of the cells beside a bar for the size of each cell; collects the frames of an animation."""

    def __init__(self, targets: np.ndarray, bar_title: str, target_label: str) -> None:
        self.targets = 100.0 * targets / targets.sum()
        n = len(targets)
        fill = [tuple(0.55 * np.array(to_rgb(c)) + 0.45) for c in COLORS[:n]]
        self.fig = plt.figure(figsize=(8.4, 4.8), dpi=100, facecolor=SURFACE)
        self.title = self.fig.text(0.02, 0.945, "", fontsize=13, fontweight="bold", color=TEXT, va="center")
        self.note = self.fig.text(0.02, 0.875, "", fontsize=11, color=TEXT, va="center")

        ax = self.map = self.fig.add_axes((0.01, 0.02, 0.65, 0.80))
        ax.set_xlim(0.0, 10.0)
        ax.set_ylim(0.1, 7.2)
        ax.set_aspect("equal")
        ax.axis("off")
        self.cells = [ax.add_patch(PathPatch(_path(OUTLINE), facecolor=c, edgecolor=TEXT, lw=0.9)) for c in fill]
        ax.add_patch(PathPatch(_path(OUTLINE), facecolor="none", edgecolor=TEXT, lw=2.0))
        self.arrows = ax.add_collection(LineCollection([], colors=TEXT, linewidths=1.2, zorder=3))
        self.middles = ax.scatter([], [], s=30, marker="o", facecolors="white", edgecolors=TEXT, lw=1.2, zorder=4)
        self.points = ax.scatter(np.zeros(n), np.zeros(n), s=28, color=TEXT, zorder=5)
        self.labels = [
            ax.text(
                0,
                0,
                name,
                fontsize=10,
                fontweight="bold",
                color=TEXT,
                ha="center",
                va="bottom",
                zorder=6,
                path_effects=[withStroke(linewidth=2.5, foreground=color)],
            )
            for name, color in zip(NAMES[:n], fill, strict=True)
        ]

        bars = self.fig.add_axes((0.70, 0.09, 0.24, 0.70), facecolor=SURFACE)
        y = np.arange(n)
        self.bars = bars.barh(y, self.targets, height=0.7, color=fill, edgecolor=TEXT, linewidth=0.8)
        bars.vlines(self.targets, y - 0.48, y + 0.48, colors=TEXT, linewidths=2.5, zorder=3)
        bars.set_yticks(y, list(NAMES[:n]), fontsize=9, fontweight="bold")
        bars.set_ylim(n - 0.4, -0.6)
        # the largest cell of either animation fits on the axis
        bars.set_xlim(0.0, BAR_LIMIT)
        bars.set_xticks([0, 10, 20], ["0", "10", "20 %"], fontsize=8)
        bars.tick_params(length=0, colors=TEXT)
        for spine in bars.spines.values():
            spine.set_visible(False)
        bars.set_title(f"{bar_title}\n{target_label}", fontsize=9, color=TEXT, loc="left")
        self.values = [
            bars.text(BAR_LIMIT + 1.0, k, "", fontsize=8, color=TEXT, va="center", ha="left", clip_on=False) for k in y
        ]
        self.frames: list[Image.Image] = []
        self.durations: list[int] = []

    def add(self, cells, points, title: str, note: str, duration: int = FRAME, middles=None) -> None:
        areas = 100.0 * shapely.area(cells) / OUTLINE.area
        if areas.max() >= BAR_LIMIT:
            raise RuntimeError("a bar does not fit on its axis")
        for patch, cell, bar, value, area in zip(self.cells, cells, self.bars, self.values, areas, strict=True):
            patch.set_path(_path(cell))
            bar.set_width(area)
            value.set_text(f"{area:.0f}")
        self.points.set_offsets(points)
        for label, (x, y) in zip(self.labels, points, strict=True):
            label.set_position((x, y + 0.09))
        self.middles.set_offsets(np.zeros((0, 2)) if middles is None else middles)
        self.arrows.set_segments([] if middles is None else np.stack([points, middles], axis=1))
        self.title.set_text(title)
        self.note.set_text(note)
        self.fig.canvas.draw()
        self.frames.append(Image.fromarray(np.asarray(self.fig.canvas.buffer_rgba())).convert("RGB"))
        self.durations.append(duration)

    def save(self, path: Path) -> None:
        # one palette for all frames, so that a color stays the same from frame to frame
        sample = self.frames[:: max(1, len(self.frames) // 8)]
        strip = Image.new("RGB", (sample[0].width, sample[0].height * len(sample)))
        for k, frame in enumerate(sample):
            strip.paste(frame, (0, k * frame.height))
        palette = strip.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in self.frames]
        path.parent.mkdir(parents=True, exist_ok=True)
        frames[0].save(
            path, save_all=True, append_images=frames[1:], duration=self.durations, loop=0, optimize=True, disposal=1
        )
        plt.close(self.fig)


def _ease(count: int):
    """Shares of a motion in *count* frames that starts and ends slowly."""
    return (1.0 - np.cos(np.pi * np.arange(1, count + 1) / count)) / 2.0


def _check(field: CellField, result) -> None:
    """The last state of an animation is the result of ``create_voronoi_cartogram``."""
    cells = field.get_cells()
    if not np.allclose(field.points, result.positions, rtol=0.0, atol=1e-8):
        raise RuntimeError("the points of the animation differ from those of create_voronoi_cartogram")
    if not np.allclose(shapely.area(cells), shapely.area(result.cells), rtol=0.0, atol=1e-8):
        raise RuntimeError("the cells of the animation differ from those of create_voronoi_cartogram")


def relaxation_animation(path: Path) -> None:
    """Plain cells: every step moves each point to the middle of its cell."""
    gdf = toy_map()
    result = create_voronoi_cartogram(gdf, area_control=False)
    steps = result.metrics["n_iterations"]
    field = CellField(central_points(list(gdf.geometry)), OUTLINE, area_control=False)
    zero = np.zeros(len(gdf))
    canvas = _Canvas(np.ones(len(gdf)), "Cell area, % of the map", "line: equal share")

    def cells_at(points):
        return field._diagram().cells(points, zero)

    def title(step):
        return f"Step {step} of {steps}: move each point to the middle of its cell"

    canvas.add(
        cells_at(field.points), field.points, "Start", "Plain cells: each place belongs to the nearest point", 2000
    )
    for step in range(1, steps + 1):
        before = field.get_points()
        cells = cells_at(before)
        middles = field._diagram().centroids(before, zero)[1]
        field.relax()
        after = field.get_points()
        if step <= 4:
            note = "Circles mark the middle of each cell"
            canvas.add(cells, before, title(step), note, 1300 if step == 1 else 800, middles=middles)
            for share in _ease(8):
                points = before + share * (after - before)
                canvas.add(cells_at(points), points, title(step), "The points move, and the cells follow")
            canvas.durations[-1] = 500
        elif step <= 20 or step % 3 == 0 or step == steps:
            canvas.add(cells_at(after), after, title(step), "The same step, repeated", 160 if step <= 20 else 100)
    _check(field, result)
    canvas.add(
        field.get_cells(),
        field.points,
        f"Settled after {steps} steps",
        "The cells are evenly spread, of roughly equal size",
        4000,
    )
    canvas.save(path)


def area_control_animation(path: Path) -> None:
    """Area control: every step resizes the cells to their targets, then moves the points."""
    gdf = toy_map()
    result = create_voronoi_cartogram(gdf, weights="value")
    steps = result.metrics["n_iterations"]
    field = CellField(central_points(list(gdf.geometry)), OUTLINE, weights=VALUES)
    canvas = _Canvas(VALUES, "Cell area, % of the map", "line: target")

    def cells_at(points, offsets):
        return field._diagram().cells(points, offsets)

    canvas.add(
        cells_at(field.points, field._offsets),
        field.points,
        "Start",
        "Each place belongs to the nearest point: the sizes miss the targets",
        2500,
    )
    detailed = 3
    for step in range(1, steps + 1):
        before = field.get_points()
        start_offsets = field._offsets.copy()
        # the solve that field.relax() makes before it moves the points; it leaves the field unchanged
        fit = field._solve_offsets(STEP_AREA_TOL, want_cells=True)
        field.relax()
        after = field.get_points()

        def moved_offsets(points, fit=fit, before=before):
            # a point keeps its power distance to the middle of its cell, as in CellField.relax
            return fit.offsets + ((fit.centroids - points) ** 2 - (fit.centroids - before) ** 2).sum(axis=1)

        if not np.allclose(moved_offsets(after), field._offsets):
            raise RuntimeError("the offsets of the animation differ from those of the relaxation")
        if step <= detailed:
            resize = f"Step {step} of {steps}, first half: resize the cells"
            move = f"Step {step} of {steps}, second half: move the points"
            for share in _ease(8):
                offsets = start_offsets + share * (fit.offsets - start_offsets)
                canvas.add(cells_at(before, offsets), before, resize, "The points stay. Only the offsets change.")
            canvas.add(
                fit.cells,
                before,
                resize,
                "Every cell has its target area. Circles: the middle of each cell.",
                2200 if step == 1 else 1500,
                middles=fit.centroids,
            )
            for share in _ease(8):
                points = before + share * (after - before)
                canvas.add(cells_at(points, moved_offsets(points)), points, move, "Each point moves to the middle")
            canvas.add(
                cells_at(after, field._offsets),
                after,
                move,
                "The moved points give new cells, and their sizes are wrong again",
                2500 if step == 1 else 1600,
            )
        else:
            canvas.add(
                fit.cells,
                before,
                f"Step {step} of {steps}, shown after resizing",
                "The sizes are right; points and shapes are still settling",
                700 if step == detailed + 1 else 220,
            )
    _check(field, result)
    canvas.add(
        field.get_cells(),
        field.points,
        f"Settled after {steps} steps",
        "Every cell has its target area, and the points have settled",
        4000,
    )
    canvas.save(path)


def generate(out=OUT):
    relaxation_animation(out / "voronoi_relaxation.gif")
    area_control_animation(out / "voronoi_area_control.gif")


if __name__ == "__main__":
    generate(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT)

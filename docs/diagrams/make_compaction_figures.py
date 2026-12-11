"""Figures of the explanation "How Compaction Works".

Draws the figures of ``docs/explanations/compaction.md`` by compacting small examples. The documentation build runs it
through the hook ``docs/hooks/generate_diagrams.py`` and writes the files to ``docs/generated/diagrams``, which is not
committed. To draw them by hand:

    python docs/diagrams/make_compaction_figures.py [OUTPUT_DIRECTORY]
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import geopandas as gpd
import matplotlib.pyplot as plt
from shapely.geometry import Polygon, box

from carto_flow import PlotStyle, compact_coverage

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "generated" / "diagrams"
STYLE = PlotStyle.default()
SURFACE = STYLE.rc["figure.facecolor"]
TEXT = STYLE.rc["text.color"]
COLORS = list(STYLE.palettes.categorical)[:3]


def _panels(name, geometries, variants, out):
    results = [("input", geometries)]
    gdf = gpd.GeoDataFrame(geometry=geometries, crs="EPSG:3857")
    results += [
        (title, list(compact_coverage(gdf, **options).to_geodataframe().geometry)) for title, options in variants
    ]
    fig, axes = plt.subplots(1, len(results), figsize=(3 * len(results), 3), sharex=True, sharey=True)
    for ax, (title, shapes) in zip(axes, results, strict=False):
        gpd.GeoSeries(shapes).plot(ax=ax, color=COLORS[: len(shapes)], edgecolor=TEXT, linewidth=1.2)
        ax.set_title(title, fontsize=10, color=TEXT)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / name, facecolor=SURFACE, dpi=110, bbox_inches="tight")
    plt.close(fig)


def generate(out=OUT):
    three = [
        Polygon([(0, 0), (1000, 0), (1000, 1000), (500, 1000), (0, 1000)]),
        Polygon([(1000, 0), (2000, 0), (2000, 1000), (1500, 1000), (1000, 1000)]),
        Polygon([(500, 1000), (1000, 1000), (1500, 1000), (1500, 2000), (500, 2000)]),
    ]
    _panels(
        "compaction_strength.png",
        three,
        [
            ("strength=0.05\ncoast_weight=0", {"strength": 0.05, "coast_weight": 0.0}),
            ("strength=0.3\ncoast_weight=0", {"strength": 0.3, "coast_weight": 0.0}),
            ("strength=1\ncoast_weight=0", {"strength": 1.0, "coast_weight": 0.0}),
            ("strength=0.3\ncoast_weight=300", {"coast_weight": 300.0}),
        ],
        Path(out),
    )
    _panels(
        "compaction_adhesion.png",
        [box(0, 0, 1000, 1000), box(1000, 0, 2000, 1000)],
        [(f"adhesion={a:g}", {"strength": 1.0, "coast_weight": 0.0, "adhesion": a}) for a in (-1.0, 0.0, 1.0)],
        Path(out),
    )


if __name__ == "__main__":
    generate(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT)

"""
Rotatable globes as HTML.

:func:`to_globe_html` writes one HTML file that draws a cartogram on a globe with d3-geo. The reader can turn the
globe by dragging, zoom with the wheel and read the values of a region by pointing at it. The file holds the data; the
d3 library is loaded from a public CDN, so showing the file needs network access.
"""

from __future__ import annotations

import html
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import shapely
from matplotlib import colormaps
from matplotlib.colors import Colormap, ListedColormap, Normalize, to_hex

from ._fill import fill_plan
from .geo_utils.sphere import _central_point
from .globe import _BUILTINS, _borders, _lonlat
from .style import _si, resolve_style

__all__ = ["GlobeHTML", "to_globe_html"]

_D3_URL = "https://cdn.jsdelivr.net/npm/d3@7.9.0/dist/d3.min.js"
_D3_HASH = "sha384-CjloA8y00+1SDAUkjs099PVfnY2KmDC2BZnws9kh8D/lX1s46w6EPhpXdqMfjK6i"
#: Longest edge in degrees; d3 joins vertices by great circles, which leave parallels over longer edges.
_STEP = 1.0
#: Coordinates are rounded to this many degrees (about 1 km) to keep the file small.
_PRECISION = 0.01


class GlobeHTML(str):
    """The HTML page of a globe. A notebook shows it inline."""

    __slots__ = ()

    def _repr_html_(self) -> str:
        return (
            f'<iframe srcdoc="{html.escape(self, quote=True)}" width="100%" height="620" '
            'style="border:0" sandbox="allow-scripts"></iframe>'
        )


def to_globe_html(
    data: Any,
    path: str | Path | None = None,
    facecolor: Any = None,
    *,
    view: tuple[float, float] | None = None,
    cmap: Any = None,
    norm: Any = None,
    center: float | None = None,
    categorical: bool | None = None,
    legend: bool = True,
    legend_label: str | None = None,
    tooltip: str | Sequence[str] | None = None,
    title: str | None = None,
    edgecolor: Any = None,
    linewidth: float | None = None,
    ocean: Any = None,
    graticule: float | None = 30.0,
    style: Any = None,
) -> GlobeHTML:
    """Make an HTML page with a globe of a cartogram or a GeoDataFrame that can be turned and zoomed.

    Parameters
    ----------
    data : GeoDataFrame, GeoSeries or result
        Polygons or points with a coordinate system, or a cartogram result with ``to_geodataframe()``. The active
        geometry column is drawn.
    path : str or Path, optional
        File to write the page to.
    facecolor : str, array-like, or None
        Fill, as for :func:`~carto_flow.globe.plot_globe`.
    view : (longitude, latitude), optional
        The point at the center when the page opens. Defaults to the middle of the data.
    cmap, norm, center, categorical, legend, legend_label
        As in the other plot functions.
    tooltip : str or sequence of str, optional
        Columns shown when pointing at a region. Defaults to the first text column and the column of the fill.
    title : str, optional
        Heading of the page.
    edgecolor, linewidth, ocean, graticule : optional
        As for :func:`~carto_flow.globe.plot_globe`.
    style : PlotStyle or str, optional
        Style of the colors (default: the style of the block or session).

    Returns
    -------
    GlobeHTML
        The page as a string, which a notebook shows inline.

    Examples
    --------
    >>> from carto_flow import to_globe_html
    >>> to_globe_html(cartogram, "globe.html", "pop_est", norm="log")
    """
    st = resolve_style(style)
    frame = _lonlat(data)
    geometries = np.asarray(frame.geometry.values, dtype=object)
    view = _central_point(geometries) if view is None else (float(view[0]), float(view[1]))
    if not -90.0 <= view[1] <= 90.0:
        raise ValueError(f"the latitude of view must be in [-90, 90], got {view[1]}")

    columns = frame.columns
    geometry_name = frame.geometry.name
    frame, fill = fill_plan(
        frame,
        facecolor,
        categorical,
        center,
        builtins={name: column for name, column in _BUILTINS.items() if column in columns},
        diverging=("_morph_error_pct",),
        labels={"_morph_error_pct": "area error (%)", "_morph_density": "density"},
        none_kwargs={"facecolor": st.channel_value("fill", "steelblue")},
        stacklevel=3,
    )
    colors, guide = _colors(frame, fill, st, cmap, norm, center)
    if not legend:
        guide = None
    elif guide is not None:
        guide["label"] = legend_label if legend_label is not None else fill.label

    names = _tooltip_columns(frame, tooltip, fill.column, geometry_name)
    features = []
    for row, (geometry, color) in enumerate(zip(geometries, colors, strict=True)):
        shape = _shape(geometry)
        if shape is None:
            continue
        values = [[name, _text(frame[column].iloc[row])] for column, name in names]
        features.append({"type": "Feature", "geometry": shape, "properties": {"color": color, "values": values}})

    features = _merge_points(features)

    borders = _borders(geometries)
    if len(borders):
        lines = shapely.segmentize(shapely.line_merge(shapely.multilinestrings(borders)), _STEP)
        parts = [shapely.get_coordinates(line).round(2).tolist() for line in shapely.get_parts(lines)]
        border_shape = {"type": "MultiLineString", "coordinates": parts}
    else:
        border_shape = None

    rc = st.rc_params()
    settings: dict[str, Any] = {
        "view": [round(view[0], 3), round(view[1], 3)],
        "ocean": to_hex(st.pick("reference_facecolor", "#dde8f0") if ocean is None else ocean),
        "edge": to_hex(edgecolor if edgecolor is not None else st.channel_value("edge", "#333333")),
        "width": float(linewidth if linewidth is not None else st.channel_value("linewidth", 0.5)),
        "graticule": graticule or 0,
        "page": to_hex(rc.get("figure.facecolor", "white")),
        "text": to_hex(rc.get("text.color", "black")),
        "guide": guide,
        "title": title or "",
    }
    page = GlobeHTML(
        _PAGE.replace("__TITLE__", html.escape(title or "Globe"))
        .replace("__D3_URL__", _D3_URL)
        .replace("__D3_HASH__", _D3_HASH)
        .replace("__SETTINGS__", _embed(settings))
        .replace("__FEATURES__", _embed({"type": "FeatureCollection", "features": features}))
        .replace("__BORDERS__", _embed(border_shape))
    )
    if path is not None:
        Path(path).write_text(page, encoding="utf-8")
    return page


def _merge_points(features: list[dict]) -> list[dict]:
    """One feature for all points with the same color and values, which keeps a dot map small."""
    merged: dict[str, dict] = {}
    out = []
    for feature in features:
        if feature["geometry"]["type"] != "MultiPoint":
            out.append(feature)
            continue
        key = json.dumps(feature["properties"])
        if key in merged:
            merged[key]["geometry"]["coordinates"] += feature["geometry"]["coordinates"]
        else:
            merged[key] = feature
            out.append(feature)
    return out


def _embed(value: Any) -> str:
    """*value* as JSON that is safe inside a script element."""
    return json.dumps(value, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")


def _shape(geometry: Any) -> dict | None:
    """GeoJSON geometry in the form d3 expects: clockwise outer rings, short edges."""
    if geometry is None or geometry.is_empty:
        return None
    if geometry.geom_type in ("Point", "MultiPoint"):
        coordinates = shapely.get_coordinates(geometry).round(2).tolist()
        return {"type": "MultiPoint", "coordinates": coordinates}
    parts = shapely.get_parts(
        shapely.set_precision(shapely.segmentize(shapely.make_valid(geometry), _STEP), _PRECISION)
    )
    polygons = []
    for part in shapely.get_parts(parts):
        # d3 reads a ring without area as one that covers the whole sphere
        if part.geom_type != "Polygon" or not part.area > _PRECISION**2:
            continue
        part = shapely.orient_polygons(part, exterior_cw=True)
        rings = [part.exterior, *part.interiors]
        polygons.append([
            shapely.get_coordinates(ring).round(2).tolist()
            for ring in rings
            if shapely.Polygon(ring).area > _PRECISION**2
        ])
    return {"type": "MultiPolygon", "coordinates": polygons} if polygons else None


def _text(value: Any) -> str:
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.4g}"
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return f"{value:,}"
    return str(value)


def _tooltip_columns(frame: Any, tooltip: Any, filled: str | None, geometry_name: str) -> list[tuple[str, str]]:
    """The (column, name) pairs of the values shown for a region."""
    import pandas as pd

    if tooltip is None:
        names = [
            c
            for c in frame.columns
            if c != geometry_name
            and not str(c).startswith("_")
            and (pd.api.types.is_string_dtype(frame[c]) or frame[c].dtype == object)
        ][:1]
        if filled is not None and filled != "_facecolor" and filled not in names:
            names.append(filled)
    else:
        names = [tooltip] if isinstance(tooltip, str) else list(tooltip)
        missing = [c for c in names if c not in frame.columns]
        if missing:
            raise ValueError(f"tooltip columns not in the data: {missing}")
    shown = {"_morph_error_pct": "area error (%)", "_morph_density": "density"}
    return [(c, shown.get(c, str(c))) for c in names]


def _colormap(cmap: Any) -> Colormap:
    return cmap if isinstance(cmap, Colormap) else colormaps[cmap]


def _colors(
    frame: Any, fill: Any, st: Any, cmap: Any, norm: Any, center: float | None
) -> tuple[list[str], dict | None]:
    """One color per row, and the content of the legend."""
    n = len(frame)
    if fill.role is None:
        color = fill.kwargs.get("facecolor", "steelblue")
        if not isinstance(color, str) and np.asarray(color).ndim == 2:
            return [to_hex(c) for c in color], None
        return [to_hex(color)] * n, None

    column = frame[fill.column]
    if fill.role == "categorical":
        categories = list(np.unique(column.dropna()))
        if isinstance(cmap, Mapping):
            from .style import Palettes, PlotStyle

            palette = PlotStyle(palettes=Palettes(categorical=dict(cmap))).categorical_colors(categories)
        elif cmap is None:
            palette = st.categorical_colors(categories)
        else:
            palette = None
        if palette is None:
            listed = _colormap(cmap if cmap is not None else "tab10")
            if isinstance(listed, ListedColormap):
                palette = [to_hex(listed(i % listed.N)) for i in range(len(categories))]
            else:
                palette = [to_hex(listed(i / max(len(categories) - 1, 1))) for i in range(len(categories))]
        by_category = {c: to_hex(color) for c, color in zip(categories, palette, strict=False)}
        guide = {"kind": "categories", "items": [[str(c), by_category[c]] for c in categories]}
        return [by_category.get(v, "#bbbbbb") for v in column], guide

    values = np.asarray(column, dtype=float)
    finite = values[np.isfinite(values)]
    if not len(finite):
        return ["#bbbbbb"] * n, None
    scale = st.resolve_norm(norm, fill.role, values, center=center)
    if scale is None:
        scale = Normalize(finite.min(), finite.max())
    colormap = _colormap(cmap if cmap is not None else (st.colormap(fill.role) or "viridis"))
    colors = [to_hex(colormap(scale(v))) if np.isfinite(v) else "#bbbbbb" for v in values]
    stops = np.linspace(0.0, 1.0, 11)
    guide = {
        "kind": "colorbar",
        "stops": [to_hex(colormap(t)) for t in stops],
        "ticks": [_si(float(scale.inverse(t))) for t in (0.0, 0.5, 1.0)],
    }
    return colors, guide


_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  html, body { margin: 0; height: 100%; font: 14px system-ui, sans-serif; }
  canvas { display: block; width: 100%; height: 100%; cursor: grab; touch-action: none; }
  #title, #legend, #tip { position: fixed; }
  #title { top: 10px; left: 12px; font-size: 17px; }
  #legend { left: 12px; bottom: 12px; }
  #legend .item span { display: inline-block; width: 12px; height: 12px; margin-right: 6px; }
  #legend { min-width: 220px; }
  #bar { width: 220px; height: 12px; }
  #ticks { display: flex; justify-content: space-between; width: 220px; }
  #tip { display: none; pointer-events: none; padding: 4px 8px; border-radius: 4px; background: #222; color: #fff; }
  #error { padding: 20px; }
</style>
</head>
<body>
<canvas id="globe"></canvas>
<div id="title"></div>
<div id="legend"></div>
<div id="tip"></div>
<script src="__D3_URL__" integrity="__D3_HASH__" crossorigin="anonymous"></script>
<script>
"use strict";
const settings = __SETTINGS__;
const data = __FEATURES__;
const borders = __BORDERS__;
document.body.style.background = settings.page;
document.body.style.color = settings.text;
if (typeof d3 === "undefined") {
  document.body.innerHTML = '<p id="error">This globe needs the d3 library from cdn.jsdelivr.net, which did not load.</p>';
} else {
  draw();
}

function element(parent, tag, text) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  parent.appendChild(node);
  return node;
}

function legend() {
  const guide = settings.guide, box = document.getElementById("legend");
  document.getElementById("title").textContent = settings.title;
  if (!guide) return;
  if (guide.label) element(box, "div", guide.label);
  if (guide.kind === "categories") {
    for (const [name, color] of guide.items) {
      const row = element(box, "div");
      row.className = "item";
      element(row, "span").style.background = color;
      row.appendChild(document.createTextNode(name));
    }
  } else {
    const bar = element(box, "div");
    bar.id = "bar";
    bar.style.background = "linear-gradient(to right," + guide.stops.join(",") + ")";
    const ticks = element(box, "div");
    ticks.id = "ticks";
    for (const tick of guide.ticks) element(ticks, "span", tick);
  }
}

function draw() {
  legend();
  const canvas = document.getElementById("globe"), context = canvas.getContext("2d");
  const tip = document.getElementById("tip");
  const projection = d3.geoOrthographic().clipAngle(90).rotate([-settings.view[0], -settings.view[1]]);
  const path = d3.geoPath(projection, context).pointRadius(2);
  const graticule = settings.graticule ? d3.geoGraticule().step([settings.graticule, settings.graticule])() : null;
  const sphere = {type: "Sphere"};
  let width = 0, height = 0, zoom = 1, pending = false;

  function paint(object, fill, stroke, lineWidth) {
    context.beginPath();
    path(object);
    if (fill) { context.fillStyle = fill; context.fill(); }
    if (stroke) { context.strokeStyle = stroke; context.lineWidth = lineWidth; context.stroke(); }
  }

  function render() {
    pending = false;
    context.clearRect(0, 0, width, height);
    paint(sphere, settings.ocean, null, 0);
    if (graticule) paint(graticule, null, "rgba(128,128,128,0.5)", 0.5);
    for (const feature of data.features) {
      const color = feature.properties.color;
      const points = feature.geometry.type === "MultiPoint";
      // a stroke in the fill color closes the hairline between the parts of a region cut at longitude 180
      paint(feature, color, points ? null : color, 0.5);
    }
    if (borders) paint(borders, null, settings.edge, settings.width);
    paint(sphere, null, "#888", 1);
  }

  function redraw() {
    if (!pending) { pending = true; requestAnimationFrame(render); }
  }

  function resize() {
    const ratio = window.devicePixelRatio || 1;
    width = canvas.clientWidth;
    height = canvas.clientHeight;
    canvas.width = width * ratio;
    canvas.height = height * ratio;
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    projection.translate([width / 2, height / 2]).scale(zoom * 0.47 * Math.min(width, height));
    redraw();
  }

  function find(x, y) {
    const radius = projection.scale();
    if (Math.hypot(x - width / 2, y - height / 2) > radius) return null;
    const at = projection.invert([x, y]);
    for (let i = data.features.length - 1; i >= 0; i--) {
      const feature = data.features[i];
      if (feature.geometry.type === "MultiPoint") {
        for (const point of feature.geometry.coordinates) {
          const p = projection(point);
          if (d3.geoDistance(point, at) < Math.PI / 2 && Math.hypot(p[0] - x, p[1] - y) < 5) return feature;
        }
      } else if (d3.geoContains(feature, at)) {
        return feature;
      }
    }
    return null;
  }

  function show(event) {
    const feature = find(event.offsetX, event.offsetY);
    if (!feature || !feature.properties.values.length) { tip.style.display = "none"; return; }
    tip.textContent = "";
    for (const [name, value] of feature.properties.values) element(tip, "div", name + ": " + value);
    tip.style.display = "block";
    tip.style.left = event.clientX + 12 + "px";
    tip.style.top = event.clientY + 12 + "px";
  }

  d3.select(canvas).call(d3.drag().on("drag", (event) => {
    const angle = 60 / projection.scale();
    const [lambda, phi] = projection.rotate();
    projection.rotate([lambda + event.dx * angle, Math.max(-90, Math.min(90, phi - event.dy * angle))]);
    tip.style.display = "none";
    redraw();
  }));
  canvas.addEventListener("wheel", (event) => {
    event.preventDefault();
    zoom = Math.max(0.5, Math.min(20, zoom * Math.exp(-event.deltaY * 0.0015)));
    resize();
  }, {passive: false});
  canvas.addEventListener("pointermove", show);
  canvas.addEventListener("pointerleave", () => { tip.style.display = "none"; });
  window.addEventListener("resize", resize);
  resize();
}
</script>
</body>
</html>
"""

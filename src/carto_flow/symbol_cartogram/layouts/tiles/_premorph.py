"""The pre-morph of the tile layout: pieces deformed by a flow cartogram, in the plane or on the sphere."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any

import geopandas as gpd
import numpy as np
import shapely
from numpy.typing import NDArray

from ....geo_utils.plane import along_shortest_paths, plane_crs


def morph_pieces(
    pieces: Sequence,
    capacity: NDArray[np.intp],
    morph_options: Any,
    show_progress: bool,
    *,
    sphere: bool = False,
    stacklevel: int = 4,
) -> tuple[list, bool]:
    """The pieces deformed by a flow cartogram with areas in proportion to their tile counts.

    Returns the shapes and whether they are morphed. On the sphere (*sphere*), *pieces* and the shapes are in the
    cylindrical equal-area plane of the layout, and the flow cartogram runs on the sphere. If the morph fails or
    returns an empty shape, the pieces are returned as they are, with a warning. A piece of zero area has no area to
    grow: it enters with a count of zero and stays a point.
    """
    from ....flow_cartogram import CartogramWorkflow, create_flow_cartogram
    from ....flow_cartogram.options import MorphOptions, MorphStatus

    options = morph_options or MorphOptions(n_iter=100, show_progress=show_progress)
    if show_progress:
        print("[tiles] pre-morph")
    flat = np.array([g.area == 0 for g in pieces])
    # the flow cartogram takes polygons only: a collapsed piece (a point) goes in as a polygon of one point
    shapes = [shapely.Polygon([g.bounds[:2]] * 4) if is_flat else g for g, is_flat in zip(pieces, flat, strict=True)]
    counts = {"count": np.where(flat, 0.0, np.asarray(capacity).astype(np.float64))}
    try:
        if sphere:
            # the flow cartogram computes in the plane the pieces are in: they are handed over as they are
            source = gpd.GeoDataFrame(counts, geometry=_with_shortest_edges(shapes), crs=plane_crs())
            workflow = CartogramWorkflow(source, "count", options=options, projection="sphere", _computed=True)
            cartogram = workflow.morph()
        else:
            source = gpd.GeoDataFrame(counts, geometry=shapes)
            cartogram = create_flow_cartogram(source, "count", options=options, validate=False)
        best = cartogram.best
        morphed = None if best is None else list(shapely.make_valid(np.asarray(best.geometry, dtype=object)))
    except Exception as error:  # the layout falls back to the input geometries
        warnings.warn(f"pre_morph failed ({error}); using the input geometries", UserWarning, stacklevel=stacklevel)
        return list(pieces), False
    if morphed is None or any(g is None or g.is_empty for g in morphed):
        warnings.warn(
            "pre_morph returned no usable geometry; using the input geometries", UserWarning, stacklevel=stacklevel
        )
        return list(pieces), False
    if cartogram.status != MorphStatus.CONVERGED:
        errors = cartogram.get_errors()
        detail = (
            "" if errors is None else f" (mean error {errors.mean_error_pct:.2g} %, max {errors.max_error_pct:.3g} %)"
        )
        advice = "more iterations may help: morph_options=MorphOptions(n_iter=...)"
        warnings.warn(
            f"pre_morph stopped before the areas reached their targets{detail}, so the tile layout takes its targets "
            f"from shapes that are off; {advice}",
            UserWarning,
            stacklevel=stacklevel,
        )
    return morphed, True


def _with_shortest_edges(shapes: list) -> list:
    """The shapes with points every 25 km on the shortest paths of their edges; collapsed shapes as they are."""
    return [g if g.area == 0 else along_shortest_paths(g) for g in shapes]

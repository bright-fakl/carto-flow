"""The pre-morph of the tile layout: pieces deformed by a flow cartogram, in the plane or on the sphere."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any

import geopandas as gpd
import numpy as np
import pyproj
import shapely
from numpy.typing import NDArray

from ...._map import Map, sphere, view
from .._shapes import SphereShape, lonlat, shapes_of

_WGS84 = pyproj.CRS.from_epsg(4326)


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

    Returns the shapes and whether they are morphed. On the sphere (*sphere*), *pieces* and the returned shapes are
    :class:`~.._shapes.SphereShape`, and the flow cartogram runs on the sphere. If the morph fails or returns an empty
    shape, the pieces are returned as they are, with a warning. A piece of zero area has no area to grow: it enters with
    a count of zero and stays a point.
    """
    from ....flow_cartogram import create_flow_cartogram
    from ....flow_cartogram.options import LadderSpec, MorphOptions, MorphStatus
    from ....flow_cartogram.resolution import MAX_RESOLUTION

    options = morph_options or MorphOptions(show_progress=show_progress)
    if show_progress:
        print("[tiles] pre-morph")
    flat = np.array([g.area == 0 for g in pieces])
    polygons = [_lonlat_polygon(g) for g in pieces] if sphere else pieces
    # the flow cartogram takes polygons only: a collapsed piece (a point) goes in as a polygon of one point
    shapes = [shapely.Polygon([g.bounds[:2]] * 4) if is_flat else g for g, is_flat in zip(polygons, flat, strict=True)]
    counts = {"count": np.where(flat, 0.0, np.asarray(capacity).astype(np.float64))}
    source = gpd.GeoDataFrame(counts, geometry=shapes, crs=_WGS84 if sphere else None)
    extra: dict[str, Any] = {"projection": "sphere"} if sphere else {}
    try:
        cartogram = create_flow_cartogram(source, "count", options=options, validate=False, **extra)
        best = cartogram.best
        if best is None:
            morphed = None
        elif sphere:
            state = best._state
            morphed = shapes_of(state.map(), state.ring_areas)
        else:
            morphed = list(shapely.make_valid(np.asarray(best.geometry, dtype=object)))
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
        remedies = []
        grid = cartogram.grid
        ladder = isinstance(options.grid_spec, LadderSpec)
        if not sphere and not ladder and grid is not None and max(grid.sx, grid.sy) < MAX_RESOLUTION:
            remedies.append('MorphOptions(grid="auto")')
        if cartogram.status != MorphStatus.STALLED or not remedies:  # a stalled run does not use more iterations
            remedies.append("MorphOptions(n_iter=...)")
        advice = f"morph_options={' or '.join(remedies)} may bring the areas closer"
        warnings.warn(
            f"pre_morph stopped before the areas reached their targets{detail}, so the tile layout takes its targets "
            f"from shapes that are off; {advice}",
            UserWarning,
            stacklevel=stacklevel,
        )
    return morphed, True


def _lonlat_polygon(shape: SphereShape) -> Any:
    """A shape of the sphere as polygons in longitude and latitude."""
    if shape.area == 0:
        return shape.centroid
    parts = []
    for rings, _ in shape.polygons:
        vertices = sphere.from_lonlat(lonlat(np.vstack(rings)))
        offsets = np.concatenate([[0], np.cumsum([len(r) for r in rings])]).astype(np.int64)
        n = len(rings)
        region = Map(
            sphere,
            vertices,
            np.arange(len(vertices)),
            offsets,
            np.zeros(n, dtype=np.int64),
            np.zeros(1, dtype=np.int64),
            1,
            np.full(len(vertices), -1),
            np.full(len(vertices), -1),
            np.zeros(len(vertices)),
            np.zeros(1, dtype=bool),
        )
        parts.append(view(region)[0])
    return parts[0] if len(parts) == 1 else shapely.union_all(parts)

"""
Keyframes of animations that are states of cartograms (:mod:`._state`).

Frames between two such keyframes are made from the states rather than from their polygons: on the sphere the points
move along the sphere and the polygons of each frame close their rings along a pole where the frame needs it, and in any
coordinates states with different vertices, as a validity method leaves them, get one vertex set first.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import shapely

from ..geo_utils.plane import to_plane
from ._regions import PlaneRegions, SphereRegions
from ._state import State, blend, curve, drawing_pieces, resample, same_vertices
from .alignment import _state_positions
from .cartogram import DRAWING_TOLERANCE

__all__ = ["ATTRIBUTE", "Keyframe", "keyframe_of", "state_keyframes", "with_inputs"]

#: Key of the ``attrs`` of a GeoDataFrame frame that holds its :class:`Keyframe`.
ATTRIBUTE = "carto_flow_keyframe"

Between = Callable[[int, int, float], np.ndarray]


@dataclass(frozen=True, eq=False)
class Keyframe:
    """A state and the morphs that led to it from the input, for a GeoDataFrame or a cartogram."""

    state: State | None
    chain: tuple
    geometries: Any
    computed: Any  # the coordinates of the computation

    def __deepcopy__(self, memo: dict) -> Keyframe:
        return self  # not changed; pandas copies ``attrs`` with every frame


def keyframe_of(source: Any, chain: Sequence[Any] | None = None) -> Keyframe | None:
    """The keyframe of a cartogram, or of a GeoDataFrame that carries one and still has its geometries; else None."""
    best = getattr(source, "best", None)
    if best is not None:
        resolution = getattr(source, "_resolution", None)
        computed = None if resolution is None else resolution.used
        chain = (source,) if chain is None else tuple(chain)
        return Keyframe(best._state, chain, best.geometry, computed)
    attrs = getattr(source, "attrs", None)
    frame = None if attrs is None else attrs.get(ATTRIBUTE)
    if frame is None:
        return None
    given = np.asarray(source.geometry.values, dtype=object)
    own = np.asarray(frame.geometries, dtype=object)
    if len(given) != len(own) or not np.all(shapely.equals_exact(given, own)):
        return None
    return frame


def _ring_sizes(geometries: Any) -> tuple:
    rings = shapely.get_rings(shapely.get_parts(np.asarray(geometries, dtype=object)))
    return tuple(shapely.get_num_coordinates(rings).tolist())


def _input_keyframe(frame: Any, cartogram: Any) -> Keyframe | None:
    """The keyframe of a GeoDataFrame that is the input of *cartogram*; else None.

    The input is read again as the run read it, which adds the points that it added.
    """
    source = getattr(cartogram, "_source_gdf", None)
    resolution = getattr(cartogram, "_resolution", None)
    if source is None or resolution is None or len(source) != len(frame):
        return None
    import geopandas as gpd

    given = frame.geometry
    if given.crs is None and resolution.input_crs is not None:
        given = given.set_crs(resolution.input_crs)
    converted = to_plane(gpd.GeoDataFrame(geometry=given)) if resolution.sphere else resolution.forward(given)
    geometries = np.asarray(getattr(converted, "geometry", converted).values, dtype=object)
    own = np.asarray(source.geometry.values, dtype=object)
    scale = max(1.0, float(np.nanmax(np.abs(shapely.total_bounds(own)))))
    if not np.all(shapely.equals_exact(geometries, own, tolerance=1e-9 * scale)):
        return None
    regions = SphereRegions.from_plane(own) if resolution.sphere else PlaneRegions(list(own))
    state = State.of(regions)
    return Keyframe(state, (), state.geometries(), resolution.used)


def with_inputs(frames: Sequence[Keyframe | None], sources: Sequence[Any]) -> tuple[list, list]:
    """*frames* with those of GeoDataFrames that are the input of a cartogram among *sources*, and for every keyframe
    the source that says in which coordinates its geometries are.
    """
    out, owners = list(frames), list(sources)
    cartograms = [source for source in sources if hasattr(source, "_view_coordinates")]
    for i, (frame, source) in enumerate(zip(frames, sources, strict=True)):
        if frame is not None or hasattr(source, "_view_coordinates"):
            continue
        for cartogram in cartograms:
            found = _input_keyframe(source, cartogram)
            if found is not None:
                out[i], owners[i] = found, cartogram
                break
    return out, owners


def state_keyframes(
    frames: Sequence[Keyframe | None], given: Sequence[Any] | None = None
) -> tuple[list[list[Any]], Between] | None:
    """The polygons of every keyframe and ``between(i, j, t)`` for the frames between two of them, in the coordinates
    of the computation.

    None if the keyframes are interpolated vertex by vertex instead: in the plane when their polygons have the same
    vertices, and when not all keyframes are states of one input. *given* are the geometries of the keyframes as they
    were passed, where those of *frames* can differ.
    """
    if not frames or any(frame is None for frame in frames):
        return None
    keyframes: list[Keyframe] = list(frames)  # type: ignore[arg-type]
    if any(frame.computed != keyframes[0].computed for frame in keyframes):
        return None
    on_sphere = [frame.state is not None and frame.state.on_sphere for frame in keyframes]
    if not all(on_sphere):
        polygons = [frame.geometries for frame in keyframes] if given is None else given
        if any(on_sphere) or len({_ring_sizes(geometries) for geometries in polygons}) == 1:
            return None
    states = [
        frame.state if frame.state is not None else State.of(PlaneRegions(frame.geometries)) for frame in keyframes
    ]
    first = states[0].layout
    if any(
        not np.array_equal(state.layout.polygon_offsets, first.polygon_offsets)
        or not np.array_equal(state.layout.region_offsets, first.region_offsets)
        for state in states[1:]
    ):
        return None
    if not all(same_vertices(states[0], state) for state in states[1:]):
        try:
            positions = [
                _state_positions(state, list(frame.chain), i)
                for i, (state, frame) in enumerate(zip(states, keyframes, strict=True))
            ]
            states = resample(states, positions)
        except ValueError:
            return None
    if states[0].on_sphere:
        pieces = drawing_pieces(states, DRAWING_TOLERANCE)
        states = [curve(state, pieces) for state in states]

    def between(i: int, j: int, t: float) -> np.ndarray:
        return np.asarray(blend(states[i], states[j], t), dtype=object)

    return [state.geometries() for state in states], between

"""Geometry of pairs of symbols, shared by the layouts that detect and remove overlaps.

A pair has a *reach*: the center distance at which the two symbols touch. It is one number for circles (the sum of
the radii) and one number per axis for axis-aligned boxes (the sums of the half-widths and of the half-heights).
Squares are boxes with equal extents. The array that holds the reach says which kind of pair it describes:
``reach.ndim == 1`` for circles, ``reach.ndim == 2`` with one column per axis for boxes.

The layouts add the spacing themselves: a pair overlaps when ``dist < reach + spacing``.

Examples
--------
>>> import numpy as np
>>> radii = np.array([1.0, 2.0, 1.0])
>>> i, j = np.array([0, 0]), np.array([1, 2])
>>> positions = np.array([[0.0, 0.0], [3.0, 1.0], [0.0, 1.5]])
>>> diff = positions[j] - positions[i]
>>> reach = pair_reach(symbol_extents(radii, "circle"), i, j)
>>> dist, touch = measure(diff, reach, spacing=0.0)
>>> bool(dist[0] >= touch[0]), bool(dist[1] >= touch[1])
(True, False)
>>> reach = pair_reach(symbol_extents(radii, "square"), i, j)
>>> dist, touch = measure(diff, reach, spacing=0.0)  # the larger offset, relative to the reach, decides
>>> dist.tolist(), touch.tolist()
([3.0, 1.5], [3.0, 2.0])
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def symbol_extents(radii: NDArray[np.floating], shape: str) -> NDArray[np.floating]:
    """Half-extents of symbols: the radii, shape ``(n,)``, for circles; one column per axis, shape ``(n, 2)``, for
    boxes. For squares *radii* are the half-sides."""
    if shape == "square":
        return np.repeat(radii[:, None], 2, axis=1)
    return radii


def pair_reach(extents: NDArray[np.floating], i: NDArray[np.intp], j: NDArray[np.intp]) -> NDArray[np.floating]:
    """Reach of the pairs ``(i, j)``: the sums of the half-extents, shape ``(m,)`` or ``(m, 2)``."""
    return extents[i] + extents[j]


def pair_axis(diff: NDArray[np.floating], reach: NDArray[np.floating], spacing: float) -> NDArray[np.intp]:
    """Axis along which pairs of boxes touch and separate: the one with the largest offset relative to the reach
    plus spacing."""
    return (np.abs(diff) / np.maximum(reach + spacing, 1e-300)).argmax(axis=1)


def measure(
    diff: NDArray[np.floating],
    reach: NDArray[np.floating],
    spacing: float,
    *,
    sphere: bool = False,
    euclidean: NDArray[np.floating] | None = None,
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """Center distance of pairs and the reach to compare it with.

    Parameters
    ----------
    diff : (m, 2) or (m, 3) array
        Offsets from the first to the second symbol of each pair; chords between unit vectors on the sphere.
    reach : (m,) or (m, 2) array
        Reach of the pairs, see `pair_reach`.
    spacing : float
        Minimum gap, in the units of the offsets. Only the choice of the axis for boxes reads it; the caller adds
        it to the reach.
    sphere : bool
        The offsets are chords on the unit sphere and the distance is the arc. Only for circles.
    euclidean : (m,) array, optional
        ``np.linalg.norm(diff, axis=1)`` if the caller has it.

    Returns
    -------
    dist, touch : (m,) arrays
        The center distance of each pair and the distance at which the pair touches, along the same line: two
        symbols overlap if ``dist < touch + spacing``. For circles the distance is the Euclidean distance (the arc
        on the sphere) and *touch* is the reach; for boxes both are taken along the axis of the pair, so *touch* is
        one of the two numbers of the reach. `directions` takes the full reach, not *touch*.
    """
    if reach.ndim == 1:
        if euclidean is None:
            euclidean = np.linalg.norm(diff, axis=1)
        if sphere:  # arc length from the chord
            return 2.0 * np.arcsin(np.clip(euclidean / 2.0, 0.0, 1.0)), reach
        return euclidean, reach
    if sphere:
        raise ValueError("boxes are not supported on the sphere")
    rows = np.arange(len(diff))
    axis = pair_axis(diff, reach, spacing)
    return np.abs(diff)[rows, axis], reach[rows, axis]


def directions(
    diff: NDArray[np.floating],
    dist: NDArray[np.floating],
    reach: NDArray[np.floating],
    spacing: float,
    *,
    sphere: bool = False,
) -> NDArray[np.floating]:
    """Unit vectors along which pairs touch and separate: the line between the centers for circles, the axis of the
    pair for boxes. *dist* is the first result of `measure`, *reach* the full reach of the pairs; the offsets must not
    be zero."""
    if reach.ndim == 1:
        if sphere:  # *dist* holds arcs there
            return diff / np.linalg.norm(diff, axis=1)[:, None]
        return diff / dist[:, None]
    rows = np.arange(len(diff))
    axis = pair_axis(diff, reach, spacing)
    out = np.zeros_like(diff)
    out[rows, axis] = np.sign(diff[rows, axis])
    return out


def random_directions(
    reach: NDArray[np.floating], dim: int, spacing: float, rng: np.random.Generator
) -> NDArray[np.floating]:
    """Directions along which pairs with coincident centers separate, one per row of *reach*: a random unit vector,
    turned into the axis of the pair for boxes."""
    dirs = rng.standard_normal((len(reach), dim))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    return directions(dirs, np.ones(len(reach)), reach, spacing) if reach.ndim == 2 else dirs

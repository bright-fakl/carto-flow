"""Geometry of pairs of symbols, shared by the layouts that detect and remove overlaps.

A pair has a *reach*: the center distance at which the two symbols touch. It is one number for circles (the sum of
the radii) and one number per axis for axis-aligned boxes (the sums of the half-widths and of the half-heights).
Squares are boxes with equal extents. The array that holds the reach says which kind of pair it describes:
``reach.ndim == 1`` for circles, ``reach.ndim == 2`` with one column per axis for boxes. On the sphere two boxes have
no common axes: their reach keeps the extents of both, in four columns, and they are compared by the separating-axis
test of ``_oriented``.

The layouts add the spacing themselves: a pair overlaps when ``dist < reach + spacing``.

Boxes separate by a *push rule*, which decides along which line a pair touches and is pushed apart: ``"axis"``
along the coordinate axis with the largest offset relative to the reach, ``"axis_min"`` along the axis with the
smaller penetration, ``"line"`` along the line between the centers.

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

from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ..symbols import CircleSymbol, RectangleSymbol, SquareSymbol, Symbol
from ._oriented import separating_axis

#: Shapes that separate as axis-aligned boxes.
BOX_SHAPES = ("square", "rectangle")
#: Values of the push rule of boxes.
PUSH_RULES = ("axis", "axis_min", "line")
PushRule = Literal["axis", "axis_min", "line"]

_COINCIDENT = 1e-10
#: Factor on the reach of boxes on the sphere. The layouts measure distances on a sphere, while the symbols are drawn
#: on the WGS84 ellipsoid, where the same angle is up to 0.6 % shorter: without the margin, drawn boxes that touch in
#: the layout can overlap. It changes where boxes are placed, not their drawn sizes.
SPHERE_BOX_MARGIN = 1.006


def shape_sizes(sizes: NDArray[np.floating], shape: str) -> NDArray[np.floating]:
    """Sizes of the symbols of *shape* from the radii of the circles with the same areas: the half-sides of the
    squares, which a rectangle has as well (see `symbol_extents`)."""
    return sizes * (np.sqrt(np.pi) / 2) if shape in BOX_SHAPES else sizes


def shape_symbol(shape: str, aspect: NDArray[np.floating] | None = None) -> Symbol:
    """Canonical symbol of a layout that separates symbols as *shape*. A rectangle has the ratio all symbols share
    (default 1); with different ratios (see `shape_aspects`) it is the square."""
    if shape == "rectangle":
        return RectangleSymbol(float(aspect[0]) if aspect is not None and _same(aspect) else 1.0)
    return SquareSymbol() if shape == "square" else CircleSymbol()


def shape_aspects(shape: str, aspect: NDArray[np.floating] | None = None) -> NDArray[np.floating] | None:
    """The ratio of each symbol if the symbols of a rectangle layout differ in it, else None."""
    if shape == "rectangle" and aspect is not None and not _same(aspect):
        return aspect
    return None


def _same(values: NDArray[np.floating]) -> bool:
    return bool(np.all(values == values[0]))


def symbol_extents(
    radii: NDArray[np.floating], shape: str, aspect: NDArray[np.floating] | float | None = None, *, sphere: bool = False
) -> NDArray[np.floating]:
    """Half-extents of symbols: the radii, shape ``(n,)``, for circles; one column per axis, shape ``(n, 2)``, for
    boxes. For boxes *radii* are the half-sides of the squares with the same areas; a rectangle with the ratio
    *aspect* (width / height, one for all symbols or one per symbol, default 1) has the half-width ``sqrt(aspect)``
    and the half-height ``1 / sqrt(aspect)`` times that. A square is the rectangle with the aspect 1.

    On the sphere the radii are angles, ``2 asin(half-side / 2R)`` of the half-side in the projection of the symbol,
    and the extents of a box are that angle of each of its own half-sides."""
    if shape not in BOX_SHAPES:
        return radii
    ratio = np.ones(len(radii)) if shape == "square" or aspect is None else np.broadcast_to(aspect, radii.shape)
    factors = np.column_stack([np.sqrt(ratio), 1.0 / np.sqrt(ratio)])
    if sphere:  # the sine of the half-angle is proportional to the length in the projection
        return 2.0 * np.arcsin(np.clip(np.sin(radii / 2.0)[:, None] * factors, 0.0, 1.0))
    return radii[:, None] * factors


def pair_reach(
    extents: NDArray[np.floating], i: NDArray[np.intp], j: NDArray[np.intp], *, sphere: bool = False
) -> NDArray[np.floating]:
    """Reach of the pairs ``(i, j)``: the sums of the half-extents, shape ``(m,)`` or ``(m, 2)``. Boxes on the sphere
    keep the half-extents of both symbols, shape ``(m, 4)``, enlarged by `SPHERE_BOX_MARGIN`."""
    if sphere and extents.ndim == 2:
        return SPHERE_BOX_MARGIN * np.hstack([extents[i], extents[j]])
    return extents[i] + extents[j]


def pair_axis(
    diff: NDArray[np.floating], reach: NDArray[np.floating], spacing: float, rule: PushRule = "axis"
) -> NDArray[np.intp]:
    """Axis along which pairs of boxes touch and separate: with ``"axis"`` the one with the largest offset relative
    to the reach plus spacing, with ``"axis_min"`` the one with the smaller penetration."""
    if rule == "axis_min":
        return (np.abs(diff) - reach).argmax(axis=1)
    return (np.abs(diff) / np.maximum(reach + spacing, 1e-300)).argmax(axis=1)


def measure(
    diff: NDArray[np.floating],
    reach: NDArray[np.floating],
    spacing: float,
    *,
    sphere: bool = False,
    euclidean: NDArray[np.floating] | None = None,
    rule: PushRule = "axis",
    base: NDArray[np.floating] | None = None,
    skip_far: bool = False,
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """Center distance of pairs and the reach to compare it with.

    Parameters
    ----------
    diff : (m, 2) or (m, 3) array
        Offsets from the first to the second symbol of each pair; chords between unit vectors on the sphere.
    reach : (m,), (m, 2) or (m, 4) array
        Reach of the pairs, see `pair_reach`.
    spacing : float
        Minimum gap, in the units of the offsets. Only the choice of the axis or line for boxes reads it; the caller
        adds it to the reach.
    sphere : bool
        The offsets are chords on the unit sphere and the distance is the arc.
    euclidean : (m,) array, optional
        ``np.linalg.norm(diff, axis=1)`` if the caller has it.
    rule : {"axis", "axis_min", "line"}
        Push rule of boxes, see the module description. Circles ignore it.
    base : (m, 3) array, optional
        Unit vectors of the first symbol of each pair; needed for boxes on the sphere.
    skip_far : bool
        For boxes on the sphere: do not test pairs too far apart to overlap or touch, see `separating_axis`. For
        callers that use the distances of overlapping and touching pairs only.

    Returns
    -------
    dist, touch : (m,) arrays
        The center distance of each pair and the distance at which the pair touches, along the same line: two
        symbols overlap if ``dist < touch + spacing``. For circles the distance is the Euclidean distance (the arc
        on the sphere) and *touch* is the reach. For boxes with the axis rules both are taken along the axis of the
        pair, so *touch* is one of the two numbers of the reach; with ``"line"`` the distance is Euclidean and
        *touch* the distance at which the boxes touch along the line between the centers (the smallest one over all
        directions if the centers coincide). `directions` takes the full reach, not *touch*.
    """
    if reach.ndim == 1:
        if euclidean is None:
            euclidean = np.linalg.norm(diff, axis=1)
        if sphere:  # arc length from the chord
            return 2.0 * np.arcsin(np.clip(euclidean / 2.0, 0.0, 1.0)), reach
        return euclidean, reach
    if sphere:
        assert base is not None  # noqa: S101
        return separating_axis(base, diff, reach, spacing, rule, skip_far=skip_far)[:2]
    if rule == "line":
        if euclidean is None:
            euclidean = np.linalg.norm(diff, axis=1)
        sized = euclidean > _COINCIDENT
        unit = np.abs(diff) / np.where(sized, euclidean, 1.0)[:, None]
        with np.errstate(divide="ignore"):  # a unit vector along an axis has a zero component
            along = np.where(unit > 0, (reach + spacing) / np.where(unit > 0, unit, 1.0), np.inf)
        touch = np.where(sized, along.min(axis=1), (reach + spacing).min(axis=1))
        return euclidean, touch - spacing
    rows = np.arange(len(diff))
    axis = pair_axis(diff, reach, spacing, rule)
    return np.abs(diff)[rows, axis], reach[rows, axis]


def directions(
    diff: NDArray[np.floating],
    dist: NDArray[np.floating],
    reach: NDArray[np.floating],
    spacing: float,
    *,
    sphere: bool = False,
    rule: PushRule = "axis",
    base: NDArray[np.floating] | None = None,
) -> NDArray[np.floating]:
    """Unit vectors along which pairs touch and separate: the line between the centers for circles and with the
    push rule ``"line"``, the axis of the pair for boxes otherwise. *dist* is the first result of `measure`, *reach*
    the full reach of the pairs; the offsets must not be zero. Boxes on the sphere need *base*, as in `measure`."""
    if reach.ndim == 1:
        if sphere:  # *dist* holds arcs there
            return diff / np.linalg.norm(diff, axis=1)[:, None]
        return diff / dist[:, None]
    if sphere:
        assert base is not None  # noqa: S101
        return separating_axis(base, diff, reach, spacing, rule)[2]
    if rule == "line":
        return diff / np.linalg.norm(diff, axis=1)[:, None]
    rows = np.arange(len(diff))
    axis = pair_axis(diff, reach, spacing, rule)
    out = np.zeros_like(diff)
    out[rows, axis] = np.sign(diff[rows, axis])
    return out


def random_directions(
    reach: NDArray[np.floating], dim: int, spacing: float, rng: np.random.Generator, rule: PushRule = "axis"
) -> NDArray[np.floating]:
    """Directions along which pairs with coincident centers separate, one per row of *reach*: a random unit vector,
    turned into the axis of the pair for boxes with an axis rule in the plane."""
    dirs = rng.standard_normal((len(reach), dim))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    if reach.ndim == 2 and dim == 2 and rule != "line":
        return directions(dirs, np.ones(len(reach)), reach, spacing, rule=rule)
    return dirs

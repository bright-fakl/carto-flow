"""Steps of a nested cartogram: the levels, and the stages that move or reshape them."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class Level:
    """One level of a nested cartogram.

    Parameters
    ----------
    method : {"voronoi", "flow", "circles", "tiles", "noncontiguous"}
        Cartogram type of the level. A group level can be ``"voronoi"``, ``"flow"``, ``"circles"`` or ``"tiles"``
        (one symbol per group). A member level can also be ``"noncontiguous"``.
    by : str, optional
        Column that assigns every input row to its group. A level with ``by`` is a cartogram of the groups, and a level
        without it a cartogram of the input rows.
    size : str, optional
        Column that the areas of the level are proportional to. On the outer level it is summed over the rows of each
        group, or read from ``data``. Without ``size``, the regions of the level get equal areas: all groups, or all
        members of a group.
    data : DataFrame, optional
        Outer level only. A table with one row per group, holding ``size`` for values that do not add up from the input
        rows. The groups are identified by a column named like ``by``, or by the index.
    options : object or dict, optional
        Options of the cartogram type: ``VoronoiOptions`` for ``"voronoi"``, ``MorphOptions`` for ``"flow"``, a layout
        object or its key for ``"circles"`` and ``"tiles"``, and a dict of keyword arguments of
        ``create_noncontiguous_cartogram`` for ``"noncontiguous"``.
    backend : RasterBackend, optional
        Backend of the cartogram type, as for ``create_voronoi_cartogram``.
    premorph : bool or MorphOptions, optional
        For a group level, or a member level without groups. Morph the regions with the flow cartogram before the Voronoi run, as for
        ``create_voronoi_cartogram``. It keeps the groups closer to their positions in the input, in particular when
        their sizes differ strongly from their areas. None is True for a Voronoi group level and False for a member level
        without groups.
    """

    method: str
    by: str | None = None
    size: str | None = None
    data: Any = None
    options: Any = None
    backend: Any = None
    premorph: Any = None

    def __post_init__(self) -> None:
        if self.data is not None and (self.by is None or self.size is None):
            raise ValueError("Level: data is a table of group values and needs both by and size")


@dataclass(frozen=True)
class Explode:
    """Move the groups apart, each with its members. Without a group level, every member moves on its own.

    Parameters
    ----------
    gap : float or False, default 0.0
        Distance to open between neighboring groups, in the units of the coordinates of the computation (meters for
        projected data). 0 only removes overlaps. ``False`` moves nothing and turns off the overlap removal that is
        otherwise applied to a result whose groups overlap.
    max_iter : int, default 1000
        Maximum number of iterations, see :func:`carto_flow.geo_utils.explode_geodataframe`.
    """

    gap: float | Literal[False] = 0.0
    max_iter: int = 1000

    def __post_init__(self) -> None:
        if self.gap is not False and not (math.isfinite(self.gap) and self.gap >= 0):
            raise ValueError(f"Explode: gap must be 0 or more, or False, got {self.gap!r}")


@dataclass(frozen=True)
class Compact:
    """Make regions rounder while they keep their areas, with :func:`carto_flow.compact_coverage`.

    Before the first level it acts on the input regions, between the levels on the groups, and after the last level on
    the members.

    Parameters
    ----------
    strength : float, default 0.3
        Greater than 0 and at most 1, see :func:`carto_flow.compact_coverage`.
    """

    strength: float = 0.3

    def __post_init__(self) -> None:
        if not 0 < self.strength <= 1:
            raise ValueError(f"Compact: strength must be greater than 0 and at most 1, got {self.strength!r}")

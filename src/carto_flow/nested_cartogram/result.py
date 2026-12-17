"""Result of a nested cartogram."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import geopandas as gpd
    import matplotlib.axes


@dataclass(frozen=True)
class StepRecord:
    """A step of the pipeline and what it produced.

    Attributes
    ----------
    step : Level, Explode or Compact
        The step as given, or the ``Explode`` added to remove overlap between groups.
    result : object
        For a level that runs once (the groups, or members without groups) its cartogram object, for the members of
        groups a dict of cartogram objects keyed by group, and for ``Compact`` the :class:`~carto_flow.compaction.CompactedCoverage`. None for ``Explode``. They describe the
        state at that step, in the coordinates of the computation; later steps do not change them.
    """

    step: Any
    result: Any = field(default=None, repr=False)


@dataclass
class NestedCartogram:
    """A cartogram of groups and of the members of each group.

    Attributes
    ----------
    members : GeoDataFrame
        The input rows, with their index and columns and the final geometry. With a member level, the column
        ``area_error_pct`` holds the deviation of a member's area from its share of its group's area (without groups:
        of the total area), in percent.
    groups : dict of str to GeoDataFrame
        Per grouping column, one row per group, indexed by the group, with the final geometry, the value the group is
        sized by (if any) and the column ``area_error_pct``: the deviation of the group's area from its share of the
        area of all groups, in percent. Empty without a group level.
    steps : list of StepRecord
        The steps in execution order.
    """

    members: gpd.GeoDataFrame
    groups: dict[str, gpd.GeoDataFrame]
    steps: list[StepRecord] = field(default_factory=list)

    def plot(
        self,
        column: str | None = None,
        ax: matplotlib.axes.Axes | None = None,
        *,
        figsize: tuple[float, float] = (10, 6),
        border_color: str = "black",
        border_width: float = 0.8,
        member_edgecolor: str = "white",
        member_linewidth: float = 0.2,
        **kwargs: Any,
    ) -> matplotlib.axes.Axes:
        """Plot the members with the borders of the groups on top.

        Parameters
        ----------
        column : str, optional
            Column of ``members`` to color by. Without it, members are colored by their group, if there are groups.
        ax : Axes, optional
            Axes to draw on. A new figure is created without it.
        figsize : tuple, default (10, 6)
            Size of the new figure.
        border_color, border_width
            Color and line width of the group borders.
        member_edgecolor, member_linewidth
            Color and line width of the member borders.
        **kwargs
            Passed to ``GeoDataFrame.plot`` for the members.
        """
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=figsize)
        key = next(iter(self.groups), None)
        if column is None and key is not None and "color" not in kwargs:
            column = key
            kwargs.setdefault("categorical", True)
            kwargs.setdefault("cmap", "Set2")
        drawn = self.members[self.members.area > 0]
        drawn.plot(ax=ax, column=column, edgecolor=member_edgecolor, linewidth=member_linewidth, **kwargs)
        if key is not None:
            groups = self.groups[key]
            groups[groups.area > 0].boundary.plot(ax=ax, color=border_color, linewidth=border_width)
        ax.set_axis_off()
        ax.set_aspect("equal")
        return ax

    def __repr__(self) -> str:
        counts = "".join(f"{len(g)} groups by {k!r}, " for k, g in self.groups.items())
        methods = [s.step.method for s in self.steps if hasattr(s.step, "method")]
        return f"NestedCartogram({' + '.join(methods)}, {counts}{len(self.members)} members)"


__all__: Sequence[str] = ["NestedCartogram", "StepRecord"]

"""Nested cartograms: a cartogram of groups and, inside each group, a cartogram of its members.

Functions
---------
create_nested_cartogram
    Run the levels and stages of a nested cartogram.

Examples
--------
>>> from carto_flow import Level, create_nested_cartogram
>>> result = create_nested_cartogram(  # doctest: +SKIP
...     counties,
...     steps=[Level("voronoi", by="state", size="population"), Level("voronoi", size="population")],
... )
"""

from .api import create_nested_cartogram
from .result import NestedCartogram, StepRecord
from .steps import Compact, Explode, Level

__all__ = ["Compact", "Explode", "Level", "NestedCartogram", "StepRecord", "create_nested_cartogram"]

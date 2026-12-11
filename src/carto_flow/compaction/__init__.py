"""Compaction of polygon coverages: rounder regions at unchanged areas.

Functions
---------
compact_coverage
    Move the borders and coasts of a coverage as if under surface tension, holding the region areas.

Examples
--------
>>> from carto_flow.compaction import compact_coverage
>>> compacted = compact_coverage(gdf, strength=0.3).to_geodataframe()  # doctest: +SKIP
"""

from .api import compact_coverage
from .result import CompactedCoverage

__all__ = ["CompactedCoverage", "compact_coverage"]

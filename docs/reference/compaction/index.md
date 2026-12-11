# Compaction

Rounder regions at unchanged areas: borders and coasts move as if under surface tension.

## Overview

The `compaction` module takes any polygon coverage, for example a country's states or a finished flow cartogram, and makes the regions more compact while every region keeps its area. Neighbors keep sharing their borders, so no gaps or overlaps open between them. Borders that become very short are released, so a map can lose some neighbor relations and gain others.

## Main Interface

| Sub-module | Description |
|------------|-------------|
| **[API](api.md)** | `compact_coverage`: compaction strength, coast weight, adhesion, release, splitting, target areas, landmarks; the result object `CompactedCoverage` |

## Quick Start

```python
from carto_flow import compact_coverage

result = compact_coverage(states, strength=0.3)
compacted = result.to_geodataframe()
```

The function returns a `CompactedCoverage`: the regions with new geometries, the landmarks and the area errors.

See [How compaction works](../../explanations/compaction.md) for the quantity that is minimized and the rules for neighbor changes, and [Compact the Regions of a Map](../../how-to/compact-regions.ipynb) for worked examples.

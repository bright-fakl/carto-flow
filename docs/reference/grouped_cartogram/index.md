# Grouped Cartogram

Cartograms of groups of regions, such as the states of counties, and the subdivision of shapes into their members.

| Function | Description |
|----------|-------------|
| **[`create_grouped_cartogram`](api.md)** | A flow, Voronoi, symbol or non-contiguous cartogram of the groups, with the members moved along |
| **[`subdivide`](api.md)** | Every shape filled with its children, as a Voronoi cartogram or a proportional split |

```python
from carto_flow import create_grouped_cartogram, subdivide

result = create_grouped_cartogram("flow", counties, by="State Name", size="Population")
filled, _ = subdivide(result.groups, result.members, by="State Name", size="Population")
```

See [Make a cartogram of groups and their members](../../how-to/grouped-cartograms.ipynb).

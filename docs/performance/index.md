# Performance

Runtime benchmarks of carto-flow, one page per cartogram type. The numbers come from the benchmark suites in `benchmarks/`, which the benchmark workflow runs on a CI runner and stores in `benchmark_results.json`. They are comparable within one run, not across machines.

- [Flow cartogram](flow-cartogram.ipynb): grid size, parallelism, single and multi-resolution, vertex count.
- [Voronoi cartogram](voronoi.ipynb): raster and exact backends on US states and congressional districts.
- [Proportional cartogram](proportional.ipynb): partition by shrinking and by splitting.
- [Noncontiguous cartogram](noncontiguous.ipynb): scaling the regions about their centers.
- [Symbol cartogram](symbol-cartogram.ipynb): the centroid, packing, flow density and tiles layouts against the number of regions and symbols.
- [Dot density map](dot-density.ipynb): runtime against the number of dots.
- [Compaction](compaction.ipynb): runtime for three datasets and three parameter sets.
- [Comparison with other implementations](comparison.ipynb): accuracy against time for carto-flow, go-cart, R `cartogram`, R `cartogramR` and the Python `cartogram` package.

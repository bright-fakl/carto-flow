# Performance

Run time and peak memory benchmarks of carto-flow, one page per cartogram type. The numbers come from the benchmark suites in `benchmarks/` and are stored in `benchmark_results.json`. They are comparable within one run, not across machines.

The benchmark workflow runs the suites on a CI runner. `benchmarks/run.py` also runs any part of them:

```bash
uv sync --group benchmark
uv run python benchmarks/run.py                                      # all benchmarks
uv run python benchmarks/run.py benchmarks/test_voronoi_cartogram.py  # one file
uv run python benchmarks/run.py -k sphere                            # the cases that match
```

A run replaces the stored results of the cases it runs and keeps all others. Every stored result names its run, with the date, machine and commit, and each page lists the runs behind its numbers. A case that fails keeps its earlier result and is listed on the page.

Peak memory is the resident memory of the process, so it includes the memory of numpy, numba and GEOS. Every case is measured in a process of its own, apart from the timing. It is measured on Linux only.

- [Flow cartogram](flow-cartogram.ipynb): grid size, parallelism, single and multi-resolution, vertex count.
- [Voronoi cartogram](voronoi.ipynb): raster and exact backends on US states and congressional districts.
- [Proportional cartogram](proportional.ipynb): partition by shrinking and by splitting.
- [Noncontiguous cartogram](noncontiguous.ipynb): scaling the regions about their centers.
- [Symbol cartogram](symbol-cartogram.ipynb): the centroid, packing, flow density and tiles layouts against the number of regions and symbols.
- [Dot density map](dot-density.ipynb): runtime against the number of dots.
- [Compaction](compaction.ipynb): runtime for three datasets and three parameter sets.
- [Comparison with other implementations](comparison.ipynb): accuracy against time for carto-flow, go-cart, R `cartogram`, R `cartogramR` and the Python `cartogram` package.

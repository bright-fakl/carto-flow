"""What the examples in the docstrings assume.

``pytest --doctest-modules src/carto_flow`` runs them. An example says what it is about; the data and the earlier
results that it starts from, such as ``gdf`` or ``cartogram``, are made here. Every example runs in a directory of
its own, so that those that write files leave nothing behind.
"""

from __future__ import annotations

import json
import re

import matplotlib
import pytest
from _pytest.doctest import DoctestItem

matplotlib.use("Agg")


def _regions():
    """Sixteen squares with the columns that the examples use."""
    import geopandas as gpd
    from shapely.geometry import box

    values = [3.0, 1.0, 2.0, 5.0, 1.0, 4.0, 2.0, 6.0, 1.0, 2.0, 3.0, 4.0, 1.0, 5.0, 2.0, 3.0]
    size = 100_000
    data = dict.fromkeys(("population", "pop", "pop_2010", "pop_2020", "pop_est", "value"), values)
    data |= dict.fromkeys(("gdp_per_capita", "gdp_md_est", "total_gdp"), values[::-1])
    data["name"] = data["State Name"] = data["STATE"] = [f"region {i}" for i in range(16)]
    data["iso_a3"] = [f"R{i}" for i in range(16)]
    for name, labels in {"category": "ABC", "region": "ABC"}.items():
        data[name] = [labels[i % 3] for i in range(16)]
    data["continent"] = ["Europe", "Africa", "Asia", "Europe"] * 4
    data["land_use"] = ["urban", "rural", "forest", "urban"] * 4
    squares = [box(x * size, y * size, (x + 1) * size, (y + 1) * size) for y in range(4) for x in range(4)]
    return gpd.GeoDataFrame(data, geometry=squares, crs="EPSG:5070")


class _Makers:
    """One method for every name that an example may use without making it."""

    def __init__(self, module: str) -> None:
        self.module = module
        self.made: dict = {}

    def __call__(self, name: str):
        if name not in self.made:
            self.made[name] = getattr(self, f"_{name}")()
        return self.made[name]

    def _gdf(self):
        return _regions()

    _world_gdf = _gdf_2020 = _gdf_2021 = _gdf_2022 = _gdf1 = _gdf2 = _gdf3 = _result1 = _result2 = _gdf

    def _pop_2020(self):
        return self("gdf")["population"].to_numpy()

    _pop_2021 = _pop_2022 = _pop_2020

    def _states(self):
        from carto_flow.data import load_us_census

        return load_us_census(population=True)

    def _workflow(self):
        from carto_flow import CartogramWorkflow, MorphOptions

        workflow = CartogramWorkflow(self("gdf"), "population")
        workflow.morph(options=MorphOptions(snapshot_every=1, save_internals=True, show_progress=False))
        return workflow

    def _cartogram(self):
        if "symbol_cartogram" in self.module:
            return self("result")
        return self("workflow").last

    def _result(self):
        if "symbol_cartogram" in self.module or "geo_utils" in self.module:
            from carto_flow.symbol_cartogram import create_symbol_cartogram

            return create_symbol_cartogram(self("gdf"), "population", show_progress=False)
        if "voronoi_cartogram" in self.module:
            from carto_flow.voronoi_cartogram import create_voronoi_cartogram

            return create_voronoi_cartogram(self("gdf"))
        return self("cartogram")

    def _layout_result(self):
        return self("result").layout_result

    def _layout(self):
        from carto_flow.symbol_cartogram import PackingLayout

        return PackingLayout()

    def _tile_size(self):
        return 10_000.0

    def _keyframes(self):
        gdf = self("gdf")
        return [gdf, gdf, gdf, gdf]

    def _comparison(self):
        from carto_flow.flow_cartogram.comparison import compare_results

        return compare_results(self("gdf"), self("cartogram"))

    def _report(self):
        from carto_flow.flow_cartogram.metrics import validate_result

        return validate_result(self("cartogram"))

    def _opts(self):
        from carto_flow import MorphOptions

        return MorphOptions()

    def _coord_info(self):
        from carto_flow.geo_utils import unpack_geometries

        return unpack_geometries(list(self("gdf").geometry), precompute_ring_info=True)

    def _displacement_vector(self):
        import numpy as np

        return np.zeros(2)

    _displacement = _displacement_vector

    def _transform(self):
        return lambda coords: coords

    def _density(self):
        import numpy as np

        return np.random.default_rng(0).random((80, 100))

    def _aspect_array(self):
        return self("density")

    def _polygon1(self):
        from shapely.geometry import box

        return box(1, 1, 4, 4)

    def _polygon2(self):
        from shapely.geometry import box

        return box(5, 5, 9, 9)


def _files(source: str, make: _Makers) -> None:
    """The files that an example reads."""
    if "regions.geojson" in source:
        make("gdf").to_file("regions.geojson")
    if "layout.json" in source and "json.load" in source:
        with open("layout.json", "w") as file:
            json.dump(make("result").layout_result.serialize(), file)
    if "states.tilegram.json" in source or "to_tilegram(" in source:
        from carto_flow.symbol_cartogram import TileLayout, create_symbol_cartogram

        tiles = create_symbol_cartogram(make("gdf"), "population", layout=TileLayout(), show_progress=False)
        tiles.to_tilegram("states.tilegram.json", name="State Name")
        make.made["cartogram"] = tiles
    for name, make_and_save in {
        "cartogram.json": lambda: make("cartogram").save("cartogram.json"),
        "output/cartogram.json": lambda: make("cartogram").save("output/cartogram.json"),
        "checkpoint.pkl": lambda: _save_workflow(make("workflow")),
    }.items():
        if re.search(rf"load\w*\(\s*['\"]{re.escape(name)}['\"]", source):
            make_and_save()


def _save_workflow(workflow) -> None:
    from carto_flow.flow_cartogram.serialization import save_workflow

    save_workflow(workflow, "checkpoint.pkl")


@pytest.fixture(autouse=True)
def _docstring_example(request, tmp_path, monkeypatch):
    """Make what a docstring example assumes; other tests are left alone."""
    if not isinstance(request.node, DoctestItem):
        yield
        return
    import matplotlib.pyplot as plt
    import numpy as np

    import carto_flow

    monkeypatch.chdir(tmp_path)
    (tmp_path / "output").mkdir()
    test = request.node.dtest
    namespace = request.getfixturevalue("doctest_namespace")
    # the public names, and the modules that examples use
    test.globs.update({name: getattr(carto_flow, name) for name in carto_flow.__all__ if name not in test.globs})
    namespace.update(np=np, plt=plt, json=json)
    source = "".join(example.source for example in test.examples)
    make = _Makers(test.name)
    _files(source, make)
    for name in sorted(set(re.findall(r"\b[A-Za-z_]\w*\b", source))):
        # not the names that the example binds itself before using them
        first = re.search(rf"^.*?\b{name}\b.*$", source, re.M)
        if hasattr(_Makers, f"_{name}") and not re.match(rf"{name}(, *\w+)* *=[^=]", first[0]):
            test.globs[name] = make(name)
    yield
    plt.close("all")

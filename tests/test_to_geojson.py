"""to_geojson on every cartogram result returns the rows of to_geodataframe as GeoJSON."""

from __future__ import annotations

import io
import json

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import box

from carto_flow.flow_cartogram import CartogramWorkflow, MorphOptions, create_flow_cartogram
from carto_flow.noncontiguous_cartogram import create_noncontiguous_cartogram
from carto_flow.symbol_cartogram import PackingLayout, create_symbol_cartogram
from carto_flow.voronoi_cartogram import ExactBackend, VoronoiOptions, create_voronoi_cartogram


def _gdf() -> gpd.GeoDataFrame:
    rng = np.random.default_rng(3)
    geoms = [box(c, r, c + 1, r + 1) for r in range(3) for c in range(3)]
    return gpd.GeoDataFrame(
        {"population": rng.integers(100, 10_000, size=9).astype(float), "name": [f"r{i}" for i in range(9)]},
        geometry=geoms,
    )


def _flow():
    return create_flow_cartogram(_gdf(), "population", options=MorphOptions(grid=32, n_iter=5, show_progress=False))


def _workflow():
    workflow = CartogramWorkflow(_gdf(), "population", options=MorphOptions(grid=32, n_iter=5, show_progress=False))
    workflow.morph()
    return workflow


def _noncontiguous():
    return create_noncontiguous_cartogram(_gdf(), "population")


def _voronoi():
    return create_voronoi_cartogram(_gdf(), backend=ExactBackend(), options=VoronoiOptions(n_iter=5))


def _symbol():
    return create_symbol_cartogram(_gdf(), "population", layout=PackingLayout(max_iterations=20), show_progress=False)


@pytest.mark.parametrize("make", [_flow, _workflow, _noncontiguous, _voronoi, _symbol])
def test_to_geojson_matches_to_geodataframe(make, tmp_path):
    result = make()
    frame = result.to_geodataframe()

    text = result.to_geojson()
    data = json.loads(text)
    assert data["type"] == "FeatureCollection"
    assert len(data["features"]) == len(frame)
    assert [f["properties"]["name"] for f in data["features"]] == list(frame["name"])

    path = tmp_path / "out.geojson"
    assert result.to_geojson(path) is None
    assert path.read_text(encoding="utf-8") == text


def _projected(crs):
    gdf = _gdf()
    gdf.geometry = gdf.geometry.scale(1e5, 1e5, origin=(0, 0))
    return gdf.set_crs(crs) if crs is not None else gdf


@pytest.mark.parametrize("crs", ["EPSG:3857", "ESRI:102008", None])
def test_to_geojson_keeps_the_crs(crs):
    result = create_noncontiguous_cartogram(_projected(crs), "population")
    back = gpd.read_file(io.StringIO(result.to_geojson()))
    expected = result.to_geodataframe()
    if crs is None:
        assert back.crs is None or back.crs.to_epsg() == 4326
    else:
        assert back.crs.equals(expected.crs)
    np.testing.assert_allclose(back.total_bounds, expected.total_bounds, rtol=1e-9)


def test_to_geojson_wgs84():
    result = create_noncontiguous_cartogram(_projected("ESRI:102008"), "population")
    document = json.loads(result.to_geojson(to_wgs84=True))
    assert "crs" not in document
    assert abs(np.array(document["features"][0]["geometry"]["coordinates"][0][0])).max() <= 180


@pytest.mark.parametrize("crs", ["EPSG:3857", "ESRI:102008", None])
@pytest.mark.parametrize("kind", ["flow", "workflow", "symbol"])
def test_save_and_load_keep_the_crs(kind, crs, tmp_path):
    from carto_flow.flow_cartogram import Cartogram
    from carto_flow.flow_cartogram.serialization import load_workflow, save_workflow
    from carto_flow.symbol_cartogram import SymbolCartogram

    gdf = _projected(crs)
    options = MorphOptions(grid=32, n_iter=5, show_progress=False)
    path = tmp_path / "result.json"
    if kind == "flow":
        create_flow_cartogram(gdf, "population", options=options).save(path)
        loaded = Cartogram.load(path)
    elif kind == "workflow":
        workflow = CartogramWorkflow(gdf, "population", options=options)
        workflow.morph()
        save_workflow(workflow, path)
        loaded = load_workflow(path)
    else:
        layout = PackingLayout(max_iterations=20)
        create_symbol_cartogram(gdf, "population", layout=layout, show_progress=False).save(path)
        loaded = SymbolCartogram.load(path)

    assert loaded.to_geodataframe().crs == gdf.crs
    if crs is not None:
        assert gpd.read_file(io.StringIO(loaded.to_geojson())).crs.equals(gdf.crs)

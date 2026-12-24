"""A cartogram result as the input of the Voronoi cartogram."""

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import box

from carto_flow.flow_cartogram import CartogramWorkflow, MorphOptions, create_flow_cartogram
from carto_flow.voronoi_cartogram import (
    RasterBackend,
    SphereBackend,
    VoronoiCartogram,
    VoronoiOptions,
    create_voronoi_cartogram,
)

pytestmark = pytest.mark.filterwarnings("ignore:Polygon overlaps a neighbor", "ignore:projection='auto'")

VALUES = [1.0, 3.0, 2.0, 4.0]
OPTIONS = VoronoiOptions(n_iter=10)
MORPH = MorphOptions(grid=128, n_iter=60, show_progress=False)


def _squares(west, south, size, crs):
    boxes = [box(west + size * i, south + size * j, west + size * (i + 1), south + size * (j + 1)) for i, j in CORNERS]
    boxes = shapely.segmentize(boxes, size / 20)
    return gpd.GeoDataFrame({"value": VALUES}, geometry=boxes, crs=crs)


CORNERS = [(0, 0), (1, 0), (0, 1), (1, 1)]


def _cells(result):
    return np.asarray(result.to_geodataframe().geometry.values, dtype=object)


def _difference(a, b):
    """Largest area in which a cell of *a* differs from that of *b*, as a share of the cell."""
    return (shapely.area(shapely.symmetric_difference(_cells(a), _cells(b))) / shapely.area(_cells(a))).max()


def _voronoi(data, **kwargs):
    return create_voronoi_cartogram(data, weights="value", options=OPTIONS, **kwargs)


@pytest.fixture(scope="module")
def plane():
    frame = _squares(0, 0, 100_000, "EPSG:6933")
    return frame, create_flow_cartogram(frame, "value", options=MORPH)


@pytest.fixture(scope="module")
def projected():
    frame = _squares(0, 40, 5, "EPSG:4326")
    return frame, create_flow_cartogram(frame, "value", options=MORPH)


@pytest.fixture(scope="module")
def sphere():
    frame = _squares(150, 20, 30, "EPSG:4326")
    boxes = [box(150, 20, 180, 50), box(-180, 20, -150, 50), box(150, 50, 180, 70), box(-180, 50, -150, 70)]
    frame["geometry"] = boxes
    return frame, create_flow_cartogram(frame, "value", options=MORPH, projection="sphere")


@pytest.mark.parametrize("projection", ["auto", None])
def test_result_in_the_plane_equals_its_polygons(plane, projection):
    _, flow = plane
    result = _voronoi(flow, projection=projection)
    assert _difference(result, _voronoi(flow.to_geodataframe(), projection=projection)) == 0


def test_result_with_the_anchor_equals_premorph(plane):
    frame, flow = plane
    chained = _voronoi(flow, backend=RasterBackend(generator_anchor=0.25))
    assert _difference(chained, _voronoi(frame, premorph=MORPH)) == 0


def test_auto_continues_in_the_projection_of_the_result(projected):
    _, flow = projected
    result = _voronoi(flow)
    assert result.projection == flow.projection
    assert result.to_geodataframe().crs.to_epsg() == 4326
    assert _difference(result, _voronoi(flow.to_geodataframe(), projection=flow.projection)) < 1e-5


def test_other_projection_uses_the_exported_polygons(projected):
    _, flow = projected
    a = _voronoi(flow, projection="EPSG:6933")
    assert _difference(a, _voronoi(flow.to_geodataframe(), projection="EPSG:6933")) == 0


def test_result_in_the_plane_on_the_sphere_is_its_polygons(projected):
    _, flow = projected
    backend = SphereBackend(resolution=100)
    a = _voronoi(flow, projection="sphere", backend=backend)
    assert _difference(a, _voronoi(flow.to_geodataframe(), projection="sphere", backend=backend)) == 0


def test_result_on_the_sphere(sphere):
    _, flow = sphere
    backend = SphereBackend(resolution=200)
    result = _voronoi(flow, backend=backend)
    assert result.projection == "sphere" and result.metrics["converged"]
    # the polygons with points along the shortest paths give the same cells; those without do not cover the same land
    curved = flow.to_geodataframe(line_tolerance=100.0)
    assert _difference(result, _voronoi(curved, projection="sphere", backend=backend)) < 1e-2
    land = shapely.union_all(curved.geometry.values)
    cells = shapely.union_all(_cells(result))
    straight = shapely.union_all(flow.to_geodataframe().geometry.values)
    off = shapely.symmetric_difference(cells, land).area
    assert off < 1e-4 * land.area
    assert shapely.symmetric_difference(cells, straight).area > 10 * off


def test_sphere_result_with_an_argument_the_sphere_does_not_support(sphere):
    _, flow = sphere
    frame = flow.to_geodataframe()
    frame["group"] = [0, 0, 1, 1]
    flow_like = create_voronoi_cartogram(frame, weights="value", options=OPTIONS, projection="sphere")
    result = _voronoi(flow_like, group_by="group")
    assert result.projection != "sphere"


def test_workflow_loaded_result_and_voronoi_result(plane, tmp_path):
    frame, flow = plane
    workflow = CartogramWorkflow(frame, "value")
    workflow.morph(options=MORPH)
    assert _difference(_voronoi(workflow), _voronoi(workflow.to_geodataframe())) == 0

    flow.save(tmp_path / "flow.json")
    assert _difference(_voronoi(type(flow).load(tmp_path / "flow.json")), _voronoi(flow)) == 0

    first = _voronoi(flow)
    first.save(tmp_path / "voronoi.json")
    again = _voronoi(VoronoiCartogram.load(tmp_path / "voronoi.json"))
    assert _difference(again, _voronoi(first.to_geodataframe())) == 0

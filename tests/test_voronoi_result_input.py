"""A cartogram result as the input of the Voronoi cartogram."""

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import box

from carto_flow import compact_coverage
from carto_flow.data import load_world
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


def _landmarks(frame):
    """A point and a polygon landmark inside every region, off its center."""
    bounds = frame.geometry.bounds
    x = (bounds.minx + 0.2 * (bounds.maxx - bounds.minx)).to_numpy()
    y = (bounds.miny + 0.3 * (bounds.maxy - bounds.miny)).to_numpy()
    size = 0.1 * float((bounds.maxx - bounds.minx).iloc[0])
    squares = [box(a, b, a + size, b + size) for a, b in zip(x, y, strict=True)]
    return {
        "cities": gpd.GeoDataFrame({"name": list("abcd")}, geometry=shapely.points(x, y), crs=frame.crs),
        "parks": gpd.GeoDataFrame(geometry=shapely.segmentize(squares, size / 4), crs=frame.crs),
    }


def _apart(a, b):
    """Largest distance between two dicts of landmark sets."""
    return max(shapely.hausdorff_distance(a[name].geometry.values, b[name].geometry.values).max() for name in a)


@pytest.mark.parametrize(
    ("west", "south", "size", "crs", "kwargs"),
    [
        (0, 0, 100_000, "EPSG:6933", {}),
        (0, 40, 5, "EPSG:4326", {}),
        (10, 10, 30, "EPSG:4326", {"projection": "sphere"}),
    ],
    ids=["plane", "projected", "sphere"],
)
def test_the_landmarks_of_a_result_are_used_where_it_left_them(west, south, size, crs, kwargs):
    frame = _squares(west, south, size, crs)
    given = _landmarks(frame)
    flow = create_flow_cartogram(frame, "value", options=MORPH, landmarks=given, **kwargs)
    assert _apart(flow.landmarks, given) > 0.01 * size
    backend = SphereBackend(resolution=200) if kwargs else None

    result = _voronoi(flow, backend=backend)
    assert list(result.landmarks) == ["cities", "parks"]
    assert list(result.landmarks["cities"]["name"]) == list("abcd")
    polygons = flow.to_geodataframe(line_tolerance=100.0) if kwargs else flow.to_geodataframe()
    same = _voronoi(polygons, backend=backend, projection=flow.projection, landmarks=flow.landmarks)
    assert _apart(result.landmarks, same.landmarks) < 1e-2 * size
    original = _voronoi(polygons, backend=backend, projection=flow.projection, landmarks=given)
    assert _apart(result.landmarks, original.landmarks) > 10 * _apart(result.landmarks, same.landmarks)
    cells = result.to_geodataframe().geometry
    assert all(
        cell.buffer(1e-3 * size).covers(point)
        for cell, point in zip(cells, result.landmarks["cities"].geometry, strict=True)
    )

    # given landmarks replace those of the result, and an empty dict takes none
    assert list(_voronoi(flow, backend=backend, landmarks={"own": given["cities"]}).landmarks) == ["own"]
    assert _voronoi(flow, backend=backend, landmarks={}).landmarks is None


def test_the_landmarks_of_a_voronoi_result_and_of_a_flow_result_on_another_surface(projected):
    frame, _ = projected
    given = _landmarks(frame)
    first = _voronoi(frame, landmarks=given)
    again = _voronoi(first)
    same = _voronoi(first.to_geodataframe(), projection=first.projection, landmarks=first.landmarks)
    assert _apart(again.landmarks, same.landmarks) < 1e-3

    flow = create_flow_cartogram(frame, "value", options=MORPH, landmarks=given)
    backend = SphereBackend(resolution=200)
    result = _voronoi(flow, projection="sphere", backend=backend)
    expected = _voronoi(flow.to_geodataframe(), projection="sphere", backend=backend, landmarks=flow.landmarks)
    assert _apart(result.landmarks, expected.landmarks) == 0


def test_landmark_lines_of_a_result_are_left_out(plane):
    frame, _ = plane
    lines = gpd.GeoDataFrame(geometry=[shapely.LineString([(1000, 1000), (90_000, 90_000)])], crs=frame.crs)
    options = MORPH.copy_with(landmark_probes=50)
    flow = create_flow_cartogram(frame, "value", options=options, landmarks={"roads": lines})
    with pytest.warns(UserWarning, match="'roads'.*left out"):
        assert _voronoi(flow).landmarks is None


def test_a_result_with_a_crossing_outline_is_accepted():
    class Result:
        def to_geodataframe(self) -> gpd.GeoDataFrame:
            bowtie = shapely.Polygon([(1, 0), (2, 1.01), (2, 0), (1, 1)])
            return gpd.GeoDataFrame(geometry=[shapely.box(0, 0, 1, 1), bowtie])

    with pytest.warns(UserWarning, match="not valid polygons") as caught:
        cells = create_voronoi_cartogram(Result()).to_geodataframe()
    assert sum("not valid polygons" in str(w.message) for w in caught) == 1
    assert cells.geometry.is_valid.all()
    assert cells.area.sum() > 1.0


def test_a_sphere_result_with_a_region_shrunk_to_a_sliver_is_accepted():
    """The regions of a result are not read into the plane again, where such an outline can cross itself."""
    flow = create_flow_cartogram(load_world(), "pop_est", projection="sphere")
    with pytest.warns(UserWarning, match="not valid polygons"):
        cells = create_voronoi_cartogram(flow)
    assert len(cells.to_geodataframe()) == len(load_world())


def _fail(*args, **kwargs):
    raise AssertionError("the polygons of the result were read")


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_the_premorph_of_a_sphere_result_continues_from_its_map(sphere, monkeypatch):
    _, flow = sphere
    monkeypatch.setattr("carto_flow.flow_cartogram.workflow.read_to_plane", _fail)
    result = _voronoi(flow, premorph=MORPH)
    assert len(result.premorph.best._state.points) == len(flow.best._state.points)


def test_a_compaction_of_the_sphere_is_continued_on_the_sphere():
    frame = _squares(10, 40, 5, "EPSG:4326")
    compacted = compact_coverage(frame, projection="sphere")
    result = _voronoi(compacted)
    assert result._resolution.sphere
    assert len(_cells(result)) == len(frame)

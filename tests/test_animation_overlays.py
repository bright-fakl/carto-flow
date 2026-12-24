"""Landmarks, displacement coordinates and region outlines in animations."""

import warnings

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import shapely
from matplotlib.colors import to_hex

from carto_flow import PlotStyle
from carto_flow.flow_cartogram import CartogramWorkflow, MorphOptions
from carto_flow.flow_cartogram.animation import (
    animate_geometry_keyframes,
    animate_morph_history,
    animate_workflow,
    linear_over,
    morph_timeline,
)
from carto_flow.geo_utils import disk_map
from carto_flow.geo_utils.landmarks import place_landmarks
from carto_flow.geo_utils.view import frame_geometries
from carto_flow.style import Channel
from carto_flow.voronoi_cartogram import VoronoiOptions, create_voronoi_cartogram
from carto_flow.voronoi_cartogram.animation import animate_voronoi_history

OPTIONS = MorphOptions(n_iter=20, snapshot_every=5, show_progress=False)
RED = PlotStyle.default().copy_with(channels={"edge": Channel(value="#ff0000"), "linewidth": Channel(value=3.0)})


def _regions(crs="EPSG:3035", size=1e5):
    squares = np.array([shapely.box(i, j, i + 1, j + 1) for i in range(3) for j in range(3)])
    return gpd.GeoDataFrame(
        {"v": np.arange(1.0, 10.0)}, geometry=shapely.transform(squares, lambda c: c * size), crs=crs
    )


def _landmarks(crs="EPSG:3035", size=1e5):
    def frame(*geometries):
        scaled = shapely.transform(np.array(geometries), lambda c: c * size)
        return gpd.GeoDataFrame(geometry=list(scaled), crs=crs)

    return {
        "points": frame(shapely.Point(0.5, 0.5), shapely.Point(2.2, 1.4)),
        "line": frame(shapely.LineString([(0.2, 1.5), (1.5, 1.6), (2.8, 1.5)])),
        "area": frame(shapely.box(1.2, 1.2, 1.8, 1.8)),
        "_hidden": frame(shapely.Point(1.0, 1.0)),
    }


def _workflow(landmarks=None, coords=None, runs=1, crs="EPSG:3035", size=1e5, **kwargs):
    workflow = CartogramWorkflow(_regions(crs, size), "v", landmarks=landmarks, coords=coords, **kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for _ in range(runs):
            workflow.morph(options=OPTIONS)
    return workflow


@pytest.fixture(scope="module")
def workflow():
    coords = np.array([[5e4, 5e4], [1.5e5, 2.5e5], [2.5e5, 5e4]])
    return _workflow(_landmarks(), coords, runs=2)


def _draw(anim, frame):
    anim._init_draw()
    anim._func(frame)
    ax = anim._fig.axes[0]
    plt.close(anim._fig)
    return ax


def _overlays(ax):
    """Positions of the points and vertices of the lines among the collections drawn over the regions."""
    points = [c.get_offsets().data for c in ax.collections[1:] if type(c).__name__ == "PathCollection"]
    lines = [c.get_segments() for c in ax.collections if type(c).__name__ == "LineCollection"]
    return points, lines


@pytest.mark.parametrize("precompute", [True, False])
@pytest.mark.parametrize("facecolor", ["errors_pct", None])
def test_history_draws_landmarks_at_their_recorded_positions(workflow, precompute, facecolor):
    cartogram = workflow[1]
    anim = animate_morph_history(cartogram, duration=1, fps=5, precompute=precompute, facecolor=facecolor)
    ax = _draw(anim, 4)

    points, lines = _overlays(ax)
    final = cartogram.get_landmarks()
    assert len(points) == 1
    np.testing.assert_allclose(points[0], shapely.get_coordinates(final["points"].geometry))
    np.testing.assert_allclose(lines[0][0], shapely.get_coordinates(final["line"].geometry))
    assert len(ax.collections) == 4  # regions, points, line, outline of the polygon; not the hidden set


def test_history_blends_landmarks_between_snapshots(workflow):
    cartogram = workflow[1]
    snapshots = cartogram.snapshots.through_best()
    n = len(snapshots)
    anim = animate_morph_history(
        cartogram, duration=1, fps=2 * n - 1, interpolation="linear", position_mapper=linear_over("index")
    )

    points, _ = _overlays(_draw(anim, 1))  # halfway between the first two snapshots

    first, second = (shapely.get_coordinates(np.asarray(s.landmarks, dtype=object)[:2]) for s in snapshots[:2])
    np.testing.assert_allclose(points[0], (first + second) / 2)


def test_coords_are_drawn_on_request_only(workflow):
    cartogram = workflow[1]
    points, _ = _overlays(_draw(animate_morph_history(cartogram, duration=1, fps=5, show_coords=True), 4))
    assert [len(p) for p in points] == [2, 3]
    np.testing.assert_allclose(points[1], cartogram.get_coords())

    points, lines = _overlays(
        _draw(animate_morph_history(cartogram, duration=1, fps=5, show_landmarks=False, show_coords=True), 4)
    )
    assert [len(p) for p in points] == [3]
    assert not lines


def test_show_coords_without_coords_raises():
    cartogram = _workflow()[1]
    with pytest.raises(ValueError, match="displacement coordinates"):
        animate_morph_history(cartogram, show_coords=True)


def test_unknown_style_key_raises(workflow):
    with pytest.raises(ValueError, match="landmark_style"):
        animate_morph_history(workflow[1], landmark_style={"size": 3})


def test_keyframes_start_at_the_input_landmarks(workflow):
    anim = animate_geometry_keyframes([_regions(), workflow[1]], duration=1, fps=5)
    source = shapely.get_coordinates(_landmarks()["points"].geometry)
    moved = shapely.get_coordinates(workflow[1].get_landmarks()["points"].geometry)

    np.testing.assert_allclose(_overlays(_draw(anim, 0))[0][0], source)
    np.testing.assert_allclose(_overlays(_draw(anim, 2))[0][0], (source + moved) / 2)


def test_keyframes_switch_between_sets_that_do_not_match():
    landmarks = _landmarks()
    one = _workflow({"points": landmarks["points"]})[1]
    other = _workflow({"points": landmarks["points"].iloc[:1]})[1]
    anim = animate_geometry_keyframes([one, other], duration=1, fps=11)

    assert len(_overlays(_draw(anim, 4))[0][0]) == 2
    anim = animate_geometry_keyframes([one, other], duration=1, fps=11)
    assert len(_overlays(_draw(anim, 6))[0][0]) == 1


def test_timeline_and_workflow_draw_landmarks(workflow):
    final = shapely.get_coordinates(workflow[2].get_landmarks()["points"].geometry)
    points, _ = _overlays(_draw(animate_workflow(workflow, duration=2, fps=5), 9))
    np.testing.assert_allclose(points[0], final)

    keyframes, times = morph_timeline(workflow[1], back=0)
    anim = animate_geometry_keyframes(
        keyframes, keyframe_times=times, position_mapper=linear_over("time"), duration=2, fps=5, show_coords=True
    )
    points, _ = _overlays(_draw(anim, 9))
    np.testing.assert_allclose(points[0], shapely.get_coordinates(workflow[1].get_landmarks()["points"].geometry))
    np.testing.assert_allclose(points[1], workflow[1].get_coords())


def test_sphere_blends_landmarks_along_the_sphere():
    """A point that moves between two cartograms on either side of longitude 180 stays near it."""
    regions = gpd.GeoDataFrame(
        {"v": [1.0, 3.0]},
        geometry=[shapely.box(160, 40, 180, 60), shapely.box(-180, 40, -160, 60)],
        crs=4326,
    )
    landmarks = {"points": gpd.GeoDataFrame(geometry=[shapely.Point(179.5, 50)], crs=4326)}
    workflow = CartogramWorkflow(regions, "v", landmarks=landmarks, projection="sphere")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        cartogram = workflow.morph(options=OPTIONS)
    anim = animate_geometry_keyframes([regions, cartogram], duration=1, fps=5, projection=None)

    x = _overlays(_draw(anim, 2))[0][0][0, 0]
    end = cartogram.get_landmarks()["points"].geometry.x.iloc[0]
    expected = 179.5 + ((end - 179.5 + 180) % 360 - 180) / 2
    assert ((x - expected + 180) % 360 - 180) == pytest.approx(0, abs=0.5)


def _outline(anim):
    collection = _draw(anim, 1).collections[0]
    edge = collection.get_edgecolor()
    return (to_hex(edge[0]) if len(edge) else "none", float(collection.get_linewidth()[0]))


@pytest.mark.parametrize("precompute", [True, False])
@pytest.mark.parametrize("style, expected", [(None, ("#dde4ea", 0.8)), (RED, ("#ff0000", 3.0))])
def test_flow_animations_use_the_outline_of_the_style(workflow, precompute, style, expected):
    cartogram = workflow[1]
    keywords = {"duration": 1, "fps": 5, "style": style, "precompute": precompute}
    assert _outline(animate_morph_history(cartogram, facecolor="v", **keywords)) == expected
    assert _outline(animate_geometry_keyframes([_regions(), cartogram], facecolor="v", **keywords)) == expected
    assert _outline(animate_workflow(workflow, **keywords)) == expected


def test_outline_of_the_call_comes_first(workflow):
    anim = animate_morph_history(workflow[1], duration=1, fps=5, style=RED, ec="#0000ff", lw=1.5)
    assert _outline(anim) == ("#0000ff", 1.5)


@pytest.fixture(scope="module")
def voronoi():
    options = VoronoiOptions(record_history=True, record_cells=True, n_iter=3, show_progress=False)
    landmarks = {name: frame for name, frame in _landmarks().items() if name != "line"}
    return create_voronoi_cartogram(_regions(), weights="v", landmarks=landmarks, options=options)


def test_voronoi_draws_landmarks_in_the_cells(voronoi):
    anim = animate_voronoi_history(voronoi)
    ax = _draw(anim, len(voronoi.history.snapshots) - 1)

    expected = shapely.get_coordinates(voronoi.landmarks["points"].geometry)
    drawn = [c.get_offsets().data for c in ax.collections if len(c.get_offsets().data) == 2]
    np.testing.assert_allclose(drawn[0], expected)
    assert len(_draw(animate_voronoi_history(voronoi, show_landmarks=False), 0).collections) == 2


@pytest.mark.parametrize(
    "style, expected",
    [
        (None, ("#2c6e9e", 0.4)),
        ("dark", ("#85b7e0", 0.4)),
        (RED, ("#ff0000", 3.0)),
    ],
)
def test_voronoi_uses_an_outline_that_a_style_sets(voronoi, style, expected):
    assert _outline(animate_voronoi_history(voronoi, style=style)) == expected


def test_placing_into_a_much_larger_cell_keeps_the_mesh_small(monkeypatch):
    """A small region with a large cell takes the triangle size of the cell, not of the region."""
    sizes = []
    init = disk_map._Domain.__init__

    def recorded(self, rings, phases, h):
        init(self, rings, phases, h)
        sizes.append(len(self.P))

    monkeypatch.setattr(disk_map._Domain, "__init__", recorded)
    region, cell = shapely.box(0, 0, 1, 1), shapely.box(0, 0, 100, 100)

    moved = place_landmarks([shapely.Point(0.5, 0.5)], [region], [cell])

    assert moved[0].distance(shapely.Point(50, 50)) < 1
    assert max(sizes) < 10_000


@pytest.mark.parametrize("record_cells", [True, False])
@pytest.mark.parametrize(
    "crs, size, projection",
    [("EPSG:3035", 1e5, "auto"), (4326, 10.0, "auto"), (4326, 10.0, None), (4326, 10.0, "+proj=ortho +lon_0=15")],
)
def test_voronoi_animation_shows_the_whole_map(record_cells, crs, size, projection):
    options = VoronoiOptions(record_history=True, record_cells=record_cells, n_iter=3, show_progress=False)
    result = create_voronoi_cartogram(_regions(crs, size), weights="v", options=options)
    source, view = result._view(projection)
    cells = [result.cells, *(s.cells for s in result.history.snapshots if s.cells is not None)]

    ax = _draw(animate_voronoi_history(result, projection=projection), 0)

    for frame in cells:
        xmin, ymin, xmax, ymax = shapely.total_bounds(frame_geometries(frame, source, view))
        assert ax.get_xlim()[0] <= xmin and xmax <= ax.get_xlim()[1]
        assert ax.get_ylim()[0] <= ymin and ymax <= ax.get_ylim()[1]

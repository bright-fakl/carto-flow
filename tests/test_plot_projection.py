"""The ``projection=`` argument of the plot functions and animations."""

import matplotlib

matplotlib.use("Agg")

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pytest
from shapely.geometry import box

from carto_flow import compact_coverage
from carto_flow.data import load_world
from carto_flow.flow_cartogram import MorphOptions, create_flow_cartogram
from carto_flow.flow_cartogram.animation import animate_geometry_keyframes, animate_morph_history, morph_timeline
from carto_flow.flow_cartogram.visualization import plot_comparison
from carto_flow.geo_utils import equal_area_crs
from carto_flow.noncontiguous_cartogram import create_noncontiguous_cartogram
from carto_flow.proportional_cartogram import (
    partition_geometries,
    plot_dot_density,
    plot_partitions,
)
from carto_flow.voronoi_cartogram import VoronoiOptions, create_voronoi_cartogram
from carto_flow.voronoi_cartogram.animation import animate_voronoi_history

pytestmark = pytest.mark.filterwarnings("ignore")

OPTIONS = MorphOptions(grid=64, show_progress=False)


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def _blocks():
    geometries = [box(x, y, x + 5, y + 5) for y in (40, 45) for x in (0, 5, 10)]
    return gpd.GeoDataFrame({"v": [1.0, 2.0, 3.0, 1.0, 2.0, 1.0]}, geometry=geometries, crs="EPSG:4326")


def _plots(gdf, **kwargs):
    """Every plot function, with its result."""
    flow = create_flow_cartogram(gdf, "v", options=OPTIONS)
    noncontiguous = create_noncontiguous_cartogram(gdf, "v")
    voronoi = create_voronoi_cartogram(gdf, weights="v")
    parts = partition_geometries(gdf.assign(s=0.5), "s")
    return {
        "flow": (flow.projection, flow.plot(**kwargs)),
        "flow comparison": (flow.projection, plot_comparison(gdf, flow, **kwargs)),
        "noncontiguous": (noncontiguous.projection, noncontiguous.plot(**kwargs)),
        "voronoi": (voronoi.projection, voronoi.plot(labels=True, label_location="generator", **kwargs)),
        "partitions": (parts.attrs["projection"], plot_partitions(parts, **kwargs)),
        "dots": (parts.attrs["projection"], plot_dot_density(gdf, columns="v", n_dots=20, **kwargs)),
    }


def _axes(plot):
    return getattr(plot, "ax_right", getattr(plot, "ax", None))


def test_default_is_the_projection_of_the_computation():
    gdf = _blocks()
    for name, (used, plot) in _plots(gdf).items():
        assert plot.projection == used, name
        assert np.abs(_axes(plot).get_xlim()).max() > 10_000, name  # meters, not degrees


@pytest.mark.parametrize("projection", [None, "EPSG:4326"])
def test_other_coordinates(projection):
    for name, (_, plot) in _plots(_blocks(), projection=projection).items():
        assert plot.projection.to_epsg() == 4326, name
        assert np.abs(_axes(plot).get_xlim()).max() < 30, name


def test_compaction():
    gdf = _blocks()
    result = compact_coverage(gdf, 0.3)
    assert np.abs(result.plot().get_xlim()).max() > 10_000
    plt.close("all")
    assert np.abs(result.plot(projection=None).get_xlim()).max() < 30


def test_sphere_results_are_drawn_in_equal_earth():
    world = load_world()
    flow = create_flow_cartogram(world, "pop_est", options=OPTIONS)
    plot = flow.plot()
    assert plot.projection.to_epsg() == 8857
    x0, x1 = plot.ax.get_xlim()
    assert -2.0e7 < x0 < -1.5e7
    assert 1.5e7 < x1 < 2.0e7
    assert world.pipe(lambda w: create_noncontiguous_cartogram(w, "pop_est").plot()).projection.to_epsg() == 8857
    view = flow._view_geometries(flow._computed_geometry(), "auto")
    exact = gpd.GeoSeries(flow.get_geometry(), crs=world.crs).to_crs(8857)
    np.testing.assert_allclose(sum(g.area for g in view), exact.to_crs(equal_area_crs()).area.sum(), rtol=0.02)


def test_data_without_a_crs_is_drawn_as_it_is():
    gdf = _blocks().set_crs(None, allow_override=True)
    flow = create_flow_cartogram(gdf, "v", options=OPTIONS)
    assert flow.plot().projection is None


def _draw(animation):
    animation._func(0)
    animation._func(5)
    return animation._fig.axes[0].get_xlim()


def test_animations():
    gdf = _blocks()
    options = MorphOptions(grid=64, show_progress=False, snapshot_every=5)
    flow = create_flow_cartogram(gdf, "v", options=options)
    voronoi = create_voronoi_cartogram(gdf, weights="v", options=VoronoiOptions(n_iter=10, record_history=True))
    for animate in (
        lambda **k: animate_morph_history(flow, **k),
        lambda **k: animate_geometry_keyframes([gdf, flow], **k),
        lambda **k: animate_voronoi_history(voronoi, **k),
    ):
        assert np.abs(_draw(animate())).max() > 10_000
        assert np.abs(_draw(animate(projection=None))).max() < 30


def test_animation_of_the_sphere_keeps_the_structure():
    flow = create_flow_cartogram(
        load_world(), "pop_est", options=MorphOptions(grid=64, show_progress=False, snapshot_every=20)
    )
    keyframes, times = morph_timeline(flow)
    animation = animate_geometry_keyframes(keyframes[:3], keyframe_times=times[:3], duration=1.0)
    assert np.abs(_draw(animation)).max() > 1.5e7
    computed = flow._computed_geometry()
    assert [len(g.__geo_interface__["coordinates"]) for g in flow._view_geometries(computed, "auto")] == [
        len(g.__geo_interface__["coordinates"]) for g in computed
    ]

"""Animations on a globe."""

import matplotlib

matplotlib.use("Agg")
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pyproj
import pytest
import shapely

from carto_flow import animate_globe
from carto_flow._globe_animation import Globe, active_globe
from carto_flow.flow_cartogram import MorphOptions, create_flow_cartogram
from carto_flow.flow_cartogram.animation import animate_geometry_keyframes, save_animation
from carto_flow.voronoi_cartogram import VoronoiOptions, create_voronoi_cartogram

LONLAT = pyproj.CRS.from_epsg(4326)


def _regions(west=-20.0, crs="EPSG:4326"):
    squares = [
        shapely.box(west + 20 * i, -10 + 20 * j, west + 20 * i + 20, 10 + 20 * j) for i in (0, 1) for j in (0, 1)
    ]
    return gpd.GeoDataFrame({"v": [1.0, 2.0, 3.0, 4.0]}, geometry=squares, crs=crs)


def _frames(anim, frames):
    """The vertices of the regions, borders and points drawn in each of *frames*."""
    anim._init_draw()
    out = []
    for frame in frames:
        anim._func(frame)
        ax = anim._fig.axes[0]
        vertices = [path.vertices for c in ax.collections for path in c.get_paths() if c.get_offsets().shape[0] <= 1]
        points = [c.get_offsets().data for c in ax.collections if c.get_offsets().shape[0] > 1]
        out.append(np.vstack([np.empty((0, 2)), *[v for v in vertices if len(v)], *points]))
    return out


def _on_globe(xy):
    xy = xy[np.isfinite(xy).all(axis=1)]
    return np.all(np.hypot(*xy.T) <= 1.0 + 1e-9)


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def cartogram():
    landmarks = {"places": gpd.GeoDataFrame(geometry=[shapely.Point(0, 0), shapely.Point(180, 0)], crs="EPSG:4326")}
    options = MorphOptions(n_iter=10, snapshot_every=5, show_progress=False)
    return create_flow_cartogram(_regions(), "v", options=options, projection="sphere", landmarks=landmarks)


def test_view_turns_the_shorter_way():
    globe = Globe(((170, 0), (-170, 40)), ocean=None, graticule=None, edgecolor="k", linewidth=1)
    globe.frames = 3
    assert globe.view(0) == (170, 0)
    assert globe.view(1) == (180, 20)
    assert globe.view(2) == (190, 40)


def test_view_takes_one_place_or_two():
    country = _regions().iloc[[0]]
    one = Globe(country, ocean=None, graticule=None, edgecolor="k", linewidth=1)
    assert one.places[0] == one.places[1] == pytest.approx((-10, 0), abs=0.5)
    two = Globe([country.geometry.iloc[0], (30, 10)], ocean=None, graticule=None, edgecolor="k", linewidth=1)
    assert two.places[1] == (30, 10)


def test_nothing_is_drawn_behind_the_horizon():
    globe = Globe((0, 0), ocean=None, graticule=30, edgecolor="k", linewidth=1)
    given = np.array([shapely.box(60, -10, 120, 10), shapely.box(150, -10, 170, 10), shapely.Point(180, 0)])
    cut, hidden, point = globe.regions(given, 0, LONLAT)
    assert cut.bounds[2] == pytest.approx(1.0, abs=1e-5) and cut.bounds[0] == pytest.approx(
        np.sin(np.pi / 3) * np.cos(np.pi / 18), abs=1e-3
    )
    assert hidden.is_empty
    assert np.isnan(shapely.get_coordinates(point)).all()
    assert _on_globe(globe._borders[0].reshape(-1, 2))


def test_cuts_at_longitude_180_are_not_borders():
    globe = Globe((180, 0), ocean=None, graticule=None, edgecolor="k", linewidth=1)
    halves = shapely.multipolygons([shapely.box(170, -10, 180 - 1e-7, 10), shapely.box(-180 + 1e-7, -10, -170, 10)])
    globe.regions(np.array([halves]), 0, LONLAT)
    x = globe._borders[0][:, :, 0]
    assert not np.any((np.abs(x[:, 0]) < 1e-3) & (np.abs(x[:, 1]) < 1e-3))


@pytest.mark.parametrize("view", [(20, 10), ((-60, 0), (100, 20))])
def test_flow_history_with_landmarks(cartogram, view, tmp_path):
    anim = animate_globe(cartogram, view=view, duration=1.0, fps=3, interpolation="linear")
    assert active_globe() is None
    assert all(len(xy) and _on_globe(xy) for xy in _frames(anim, range(3)))
    assert any(c.get_offsets().shape[0] for c in anim._fig.axes[0].collections)
    save_animation(anim, tmp_path / "globe.gif", fps=3, dpi=30)
    assert (tmp_path / "globe.gif").stat().st_size > 0


@pytest.mark.parametrize("options", [{"facecolor": "v"}, {"precompute": False}])
def test_keyframes(options):
    start = _regions()
    end = start.set_geometry(start.geometry.translate(10, 5))
    anim = animate_globe([start, end], view=((0, 0), (120, 0)), duration=1.0, fps=3, **options)
    first, middle, last = _frames(anim, range(3))
    assert _on_globe(np.vstack([first, middle, last]))
    assert first[:, 0].mean() > last[:, 0].mean()  # the regions move left as the view turns east


def test_voronoi_history_in_a_projected_system():
    options = VoronoiOptions(n_iter=3, record_history=True, record_cells=True, show_progress=False)
    result = create_voronoi_cartogram(_regions().to_crs("EPSG:8857"), options=options)
    anim = animate_globe(result, view=((-30, 20), (60, 0)))
    assert all(_on_globe(xy) for xy in _frames(anim, range(len(result.history))))


def test_default_view_is_the_middle_of_the_data():
    anim = animate_globe([_regions(west=60), _regions(west=60)], duration=1.0, fps=2)
    xy = _frames(anim, [0])[0]
    borders = anim._fig.axes[0].collections[-1].get_paths()
    assert len(borders) and abs(np.vstack([p.vertices for p in borders])[:, 0].mean()) < 0.05
    assert _on_globe(xy)


def test_map_animations_are_unchanged_afterwards():
    animate_globe([_regions(), _regions()], duration=1.0, fps=2)
    anim = animate_geometry_keyframes([_regions(), _regions()], duration=1.0, fps=2, projection=None)
    anim._init_draw()
    assert anim._fig.axes[0].get_xlim()[1] > 2


def test_errors():
    with pytest.raises(ValueError, match="view, not projection"):
        animate_globe([_regions(), _regions()], projection="EPSG:8857")
    with pytest.raises(ValueError, match="coordinate system"):
        animate_globe([_regions(crs=None), _regions(crs=None)])

"""The lattice description that the tile solver works on."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from carto_flow.symbol_cartogram.layouts.tiles import _anneal, _single
from carto_flow.symbol_cartogram.layouts.tiles._lattice import Lattice, lift


def _square_lattice(nx: int = 3, ny: int = 3) -> Lattice:
    centers = np.array([(i, j) for j in range(ny) for i in range(nx)], dtype=float)
    nbrs = [
        [u for u in range(len(centers)) if abs(centers[u] - c).sum() == 1.0]  # edge neighbors
        for c in centers
    ]
    return Lattice.planar(centers, nbrs)


def _terms(lattice: Lattice, position: np.ndarray) -> _anneal.Terms:
    """Terms of two regions on a lattice; only the fields that the direction of a pair reads are meaningful."""
    n, m = len(position), len(lattice)
    return _anneal.Terms(
        **_single._lattice_terms(lattice),
        **_single._pair_terms(n, [(0, 1)], [1.0]),
        cost=np.zeros((n, m)),
        position=position,
        contact=np.zeros((n, n)),
        side=np.full((n, m), -1, dtype=np.int64),
        coast=np.zeros(n),
        hole=np.zeros(m),
        part=np.zeros(n, dtype=np.int64),
        members=np.arange(n, dtype=np.int64),
        first=np.array([0, n], dtype=np.int64),
        split=0.0,
    )


def test_planar_lattice_lies_in_the_plane_with_one_normal():
    lattice = _square_lattice()
    assert lattice.centers.shape == (9, 3)
    assert np.all(lattice.centers[:, 2] == 0)
    assert np.all(lattice.normals == (0.0, 0.0, 1.0))
    assert len(lattice) == 9


def test_planar_lattice_finds_the_directions_it_shares():
    lattice = _square_lattice()
    assert lattice.ahead.shape == (9, 4)  # right, up, left, down in the order found
    center = 4
    assert sorted(lattice.ahead[center].tolist()) == [1, 3, 5, 7]
    # the corner has two neighbors; the other two directions end at the edge
    assert sorted(lattice.ahead[0].tolist()) == [-1, -1, 1, 3]


def test_squared_distance_to_the_centers():
    lattice = _square_lattice()
    d = lattice.squared_distance(lift(np.array([[0.0, 0.0], [1.0, 2.0]])))
    assert d.shape == (2, 9)
    assert d[0, 4] == 2.0 and d[1, 4] == 1.0 and d[0, 0] == 0.0 and d[1, 7] == 0.0


def test_lift_adds_a_zero_z_coordinate():
    assert lift(np.array([[1.0, 2.0]])).tolist() == [[1.0, 2.0, 0.0]]


@pytest.mark.parametrize(("tile", "lost"), [(5, 0.0), (7, 0.5837), (8, 1.0)])
def test_direction_of_a_pair_on_a_planar_lattice(tile, lost):
    # Regions 0 and 1 lie east-west of each other in the input and region 0 is on the center tile. Region 1 on
    # the tile to the east costs nothing, a quarter turn off costs part of the border and a tile that does
    # not touch costs all of it.
    lattice = _square_lattice()
    terms = _terms(lattice, lift(np.array([[0.0, 0.0], [1.0, 0.0]])))
    assert _anneal._lost(terms, 0, 1, np.array([4, tile], dtype=np.int64)) == pytest.approx(lost, abs=1e-4)


def test_direction_of_a_pair_does_not_depend_on_where_the_lattice_lies():
    # The same lattice and regions after a rotation in 3D, with the normals rotated too, give equal losses:
    # the direction of the regions is judged in the plane perpendicular to the normals.
    lattice = _square_lattice()
    rotation = Rotation.from_rotvec([0.4, -0.9, 0.7])
    turned = Lattice(rotation.apply(lattice.centers), rotation.apply(lattice.normals), lattice.nbrs, lattice.ahead)
    xy = np.array([[0.0, 0.0], [0.9, 0.5]])
    for tiles in ([4, 5], [4, 7], [4, 8], [0, 1], [0, 4]):
        flat = _anneal._lost(_terms(lattice, lift(xy)), 0, 1, np.array(tiles, dtype=np.int64))
        tilted = _anneal._lost(_terms(turned, rotation.apply(lift(xy))), 0, 1, np.array(tiles, dtype=np.int64))
        assert tilted == pytest.approx(flat, abs=1e-12)

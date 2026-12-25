"""Neighbors of a map of the sphere that touch without sharing points, joined."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import sphere
from .map import Map

__all__ = ["join_neighbors"]


def join_neighbors(map_: Map, tolerance: float) -> Map:
    """The map with neighbors that touch without sharing points joined.

    Points closer than *tolerance* meters become one point, and a point of one region on an edge of another (a
    T-junction) is inserted into that edge.
    """
    tolerance = tolerance / sphere.RADIUS
    points = map_.points
    pairs = cKDTree(points).query_pairs(tolerance, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(points), len(points)))
    label = connected_components(graph, directed=False)[1]
    first = np.unique(label, return_index=True)[1]
    vertices = first[label][map_.ring_vertices]

    offsets = map_.ring_offsets
    count = np.diff(offsets)
    ring = np.repeat(np.arange(len(count)), count)
    region = map_.ring_region
    following = np.arange(1, len(vertices) + 1)
    following[offsets[1:][count > 0] - 1] = offsets[:-1][count > 0]
    ends = vertices[following]
    edge = np.flatnonzero(vertices != ends)

    used = np.unique(vertices)
    a, b = points[vertices[edge]], points[ends[edge]]
    half = 0.5 * np.linalg.norm(b - a, axis=1)
    near = cKDTree(points[used]).query_ball_point(0.5 * (a + b), half + tolerance)
    e = np.repeat(edge, [len(found) for found in near])
    p = used[np.concatenate([np.asarray(found, dtype=np.int64) for found in near])] if len(edge) else e
    keep = (p != vertices[e]) & (p != ends[e])
    e, p = e[keep], p[keep]
    a, b, q = points[vertices[e]], points[ends[e]], points[p]
    normal = np.cross(a, b)
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-30)[:, None]
    keep = np.abs(np.einsum("ij,ij->i", q, normal)) <= tolerance
    keep &= np.einsum("ij,ij->i", np.cross(a, q), normal) > 0
    keep &= np.einsum("ij,ij->i", np.cross(q, b), normal) > 0
    e, p = e[keep], p[keep]

    # only a point of another region joins an edge, and a ring passes it once
    members = set(zip(vertices.tolist(), region[ring].tolist(), strict=True))
    regions_of: dict[int, set[int]] = {}
    for v, g in members:
        regions_of.setdefault(v, set()).add(g)
    in_ring = set(zip(ring.tolist(), vertices.tolist(), strict=True))
    along = np.linalg.norm(points[p] - points[vertices[e]], axis=1)
    inserts: dict[int, list[int]] = {}
    for k in np.lexsort((along, e)):
        at, point = int(e[k]), int(p[k])
        r = int(ring[at])
        if regions_of[point] - {int(region[r])} and (r, point) not in in_ring:
            in_ring.add((r, point))
            inserts.setdefault(at, []).append(point)

    out: list[int] = []
    sizes = np.zeros(len(count), dtype=np.int64)
    for i, v in enumerate(vertices.tolist()):
        new = [v] if v != ends[i] or count[ring[i]] == 1 else []
        new += inserts.get(i, [])
        out += new
        sizes[ring[i]] += len(new)
    return replace(
        map_,
        ring_vertices=np.asarray(out, dtype=np.int64),
        ring_offsets=np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64),
    )

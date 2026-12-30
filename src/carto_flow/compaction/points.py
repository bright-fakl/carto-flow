"""Positions inside regions, carried from the input to the compacted coverage.

The compaction moves borders only, so the position of a point inside a region has to be derived from them. Each part of a
region is mapped onto the unit disk twice, from its input outline and from its output outline, with matching positions
on the two circles (the original position of each mesh vertex gives the correspondence). A point goes through the first
map and back through the second. Both maps are piecewise linear on a triangulation, with mean value weights and a convex
boundary, so they do not fold (Floater 2003): a point inside the input part ends inside the output part.

A part with holes is not a disk. A slit from each hole to the outer border, along edges of the triangulation, turns it
into one; the slits of the two triangulations start and end at matching boundary positions.

Islands are moved as rigid bodies, and their points with them. Where the maps are not available (the part gained or
lost a hole, or its outline could not be triangulated), and for points outside all regions, a point moves like the mesh
vertex nearest to it. Every point of a region that ends outside it is then moved just inside.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import shapely

from ..geo_utils.disk_map import inside_region, through_disk
from .mesh import signed_area


def carry(
    points: np.ndarray,
    originals: Sequence[Any],
    outputs: Sequence[Any],
    parts: list,
    islands: list,
    anchor: np.ndarray,
    vertices: np.ndarray,
    h: float,
    absorbed: Sequence[Any] = (),
    merged: bool = False,
) -> np.ndarray:
    """New positions of ``points`` (n x 2) of a compacted coverage.

    ``originals`` and ``outputs`` are the geometries of the regions before and after, ``parts`` and ``islands`` as
    returned by the engine, ``anchor`` and ``vertices`` the mesh vertices before and after and ``h`` the size of the
    triangles of the maps. A point of a region ends inside the output geometry of that region.

    ``absorbed`` are the islands that merged with the land of their region, and ``merged`` whether any parts were
    joined. A point of such an island moves like the nearest mesh vertex, and a polygon of joined parts is mapped from
    the outline that the original positions of its vertices describe.
    """
    tree = shapely.STRtree(shapely.points(anchor))
    # default: like the nearest mesh vertex
    out = points + (vertices - anchor)[[tree.nearest(shapely.Point(p)) for p in points]]
    polygons, region_of = shapely.get_parts(np.asarray(list(originals), dtype=object), return_index=True)
    containing = shapely.STRtree(polygons)
    members: dict = {}
    for n, p in enumerate(points):
        hits = containing.query(shapely.Point(p), predicate="intersects")
        if len(hits):
            members.setdefault(int(hits.min()), []).append(n)
    for k, index in members.items():
        part, region = polygons[k], int(region_of[k])
        inside = points[index]
        # the mesh may have snapped the vertices of an island a little: compare by overlap
        rigid = [(a, b) for r, a, b in islands if r == region and a.intersection(part).area > 0.5 * part.area]
        if any(r == region and a.intersection(part).area > 0.5 * part.area for r, a in absorbed):
            pass  # like the nearest mesh vertex
        elif rigid:
            before, after = rigid[0]
            out[index] = inside + (np.array(after.exterior.coords[0]) - np.array(before.exterior.coords[0]))
        else:
            # the output polygon of this part: the one whose outer ring started on its outline
            pieces = [rings for r, rings in parts if r == region]
            if pieces:
                rings = min(
                    pieces, key=lambda rings: np.median(shapely.distance(shapely.points(rings[0][1]), part.exterior))
                )
                source = _joined_source(part, rings, originals[region]) if merged else part
                moved = None if source is None else through_disk(inside, source, rings, h)
                if moved is not None:
                    out[index] = moved
        for n in index:
            out[n] = inside_region(out[n], outputs[region])
    return out


def _joined_source(part: Any, rings: list, original: Any) -> Any:
    """The input polygon to map onto the output polygon with the mesh ``rings``: ``part``, or for joined parts the
    polygon of the original positions of the vertices; None if that is not a valid polygon."""
    anchors = shapely.Polygon(rings[0][1], [anchor for _, anchor in rings[1:]])
    shapely.prepare(anchors)
    others = [p for p in shapely.get_parts(original) if not p.equals(part)]
    if not any(shapely.contains(anchors, p.representative_point()) for p in others):
        return part
    return anchors if anchors.is_valid else None


def mesh_parts(rings: list, X: np.ndarray, anchor: np.ndarray) -> list:
    """The polygons of a mesh as ``(region, [(positions, original positions) per ring, the outer ring first])``."""
    grouped: dict = {}
    for region, part, ids in rings:
        grouped.setdefault((region, part), []).append((X[ids], anchor[ids]))
    out = []
    for (region, _), loops in grouped.items():
        loops.sort(key=lambda loop: -signed_area(loop[0]))
        if signed_area(loops[0][0]) > 0:
            out.append((region, loops))
    return out

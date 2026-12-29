"""Geometry hygiene shared by the cell field and the elastic outline."""

from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon


def drop_sliver_holes(geom):
    """Remove numerically degenerate interior rings from a (Multi)Polygon.

    Unioning a polygonal coverage (the usual way the outer boundary is built)
    leaves behind interior rings with an area at the noise floor of the
    coordinate magnitudes -- typically ``1e-11`` to ``1e-6`` square metres for
    projected metre coordinates.  They are invisible, but GEOS overlay is not
    robust against them: ``intersection(cell, boundary)`` can collapse a
    perfectly ordinary cell that happens to contain such a ring to a
    zero-area ``LineString``, even though ``boundary.covers(cell)`` is
    ``True``.  Dropping the slivers up front avoids that.

    A ring is dropped when ``area <= 1e-9 * scale * perimeter``, i.e. when it
    is thinner than the coordinate resolution at this magnitude (*scale* is the
    largest coordinate magnitude in play).  That is a wide margin: on the US
    districts the 273 sliver rings sit at most ``1.3e-8`` of the threshold and
    the 14 real holes (down to 559 m2) at least ``855`` times above it.
    """
    if geom is None or geom.is_empty or geom.geom_type not in ("Polygon", "MultiPolygon"):
        return geom
    minx, miny, maxx, maxy = geom.bounds
    # Rounding noise scales with the coordinate magnitude, not just the extent.
    scale = max(maxx - minx, maxy - miny, abs(minx), abs(maxx), abs(miny), abs(maxy))
    if not np.isfinite(scale) or scale <= 0.0:
        return geom
    width = 1e-9 * scale
    import shapely as sh

    parts = sh.get_parts(geom)
    has_holes = sh.get_num_interior_rings(parts) > 0
    changed = False
    for k in np.where(has_holes)[0]:
        part = parts[k]
        keep = [r for r in part.interiors if Polygon(r).area > width * r.length]
        if len(keep) != len(part.interiors):
            changed = True
            parts[k] = Polygon(part.exterior, keep)
    if not changed:
        return geom
    if len(parts) == 1:
        return parts[0]
    from shapely.geometry import MultiPolygon

    return MultiPolygon(list(parts))


def _keep_polygonal(geom):
    """Reduce *geom* to its polygonal parts.

    Clipping a Voronoi cell to the boundary can yield a ``GeometryCollection``
    with zero-area line/point parts, or collapse the cell entirely to a
    ``LineString``/``MultiLineString``. Non-polygonal geometry breaks
    downstream consumers (``shapely.boundary`` returns None/empty, and
    ``shapely.coverage_simplify`` raises), so keep the polygonal parts and
    return an empty polygon when there are none. Polygonal input is returned
    unchanged.
    """
    import shapely as sh

    geom_type = geom.geom_type
    if geom_type in ("Polygon", "MultiPolygon"):
        return geom
    if sh.is_empty(geom):
        return sh.Polygon()
    parts = [g for g in getattr(geom, "geoms", ()) if g.geom_type in ("Polygon", "MultiPolygon")]
    return sh.union_all(parts) if parts else sh.Polygon()

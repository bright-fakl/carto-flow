"""The elastic outline: the boundary of the map, deformed by a flow that the input regions drive."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from ._geometry import _keep_polygonal, drop_sliver_holes

# Elastic boundary: the step of one iteration is ELASTIC_STEP times the
# velocity, at most ELASTIC_STEP cell radii.
ELASTIC_STEP = 0.1

# Elastic boundary: the share of the initial area mismatch of the input regions
# that the boundary removes at strength 1.  Removing more than this takes the
# outline into the noise of the carried density.
ELASTIC_SHARE_AT_FULL_STRENGTH = 0.85

# Elastic boundary: the boundary stops after this many iterations without a
# smaller area mismatch.
ELASTIC_PATIENCE = 20

# Elastic boundary: largest product of step and velocity gradient in one
# substep.  Below 1 the map x -> x + u(x) is one-to-one.
ELASTIC_MAX_STRAIN = 0.5


def _refine_rings(rings: list[NDArray[np.float64]], spacing: float) -> list[NDArray[np.float64]]:
    """Rings (open, (n, k)) with vertices added so that no edge is longer than *spacing*.

    The first two columns are the coordinates; all columns are interpolated.
    """
    vertices = np.vstack(rings)
    ends = np.cumsum([len(r) for r in rings])
    starts = ends - [len(r) for r in rings]
    following = np.arange(1, len(vertices) + 1)
    following[ends - 1] = starts
    edges = vertices[following] - vertices
    pieces = np.maximum(np.ceil(np.hypot(edges[:, 0], edges[:, 1]) / spacing).astype(np.intp), 1)
    start = np.repeat(np.arange(len(vertices)), pieces)
    step = np.arange(pieces.sum()) - np.repeat(np.cumsum(pieces) - pieces, pieces)
    refined = vertices[start] + (step / pieces[start])[:, None] * edges[start]
    return np.split(refined, np.cumsum(np.add.reduceat(pieces, starts))[:-1])


class ElasticOutline:
    """The boundary of the cells, deformed by an FFT velocity field while the points relax.

    Parameters
    ----------
    boundary : shapely (Multi)Polygon
        The boundary to start from, without sliver holes.
    geometries : sequence of shapely Geometry
        Input regions, one per generator. Their density (weight per region area) drives the boundary and is carried
        along by its flow (see :meth:`step`).
    weights : ndarray
        One weight per region, zero or positive.
    elasticity : float
        In ``(0, 1]``. The boundary moves until the share ``ELASTIC_SHARE_AT_FULL_STRENGTH * elasticity`` of the area
        mismatch of the input regions is removed.
    resolution : int
        Grid resolution (longest dimension) of the velocity field.
    cell_radius : float
        Square root of the mean cell area; limits the step.

    Attributes
    ----------
    boundary : shapely (Multi)Polygon
        The current boundary.
    done : bool
        The boundary has stopped for good.
    debug : dict or None
        Diagnostic arrays of the last deformation step.
    """

    def __init__(
        self,
        boundary,
        geometries,
        weights: NDArray[np.float64],
        *,
        elasticity: float,
        resolution: int,
        cell_radius: float,
    ) -> None:
        self.boundary = boundary
        self.done = False
        self.debug: dict[str, np.ndarray] | None = None
        self._initial_boundary = boundary
        self._elasticity = float(elasticity)
        self._resolution = resolution
        self._cell_radius = cell_radius
        self._init_vertices()
        self._precompute_grid()
        self._init_mass_particles(geometries, weights)
        self._init_region_outlines(geometries)

    def _precompute_grid(self) -> None:
        """Grid of the velocity field: the boundary's bounding box padded by half its size on every side."""
        import shapely as sh

        res = self._resolution
        minx, miny, maxx, maxy = self._initial_boundary.bounds
        pad_x = 0.5 * (maxx - minx)
        pad_y = 0.5 * (maxy - miny)
        minx -= pad_x
        maxx += pad_x
        miny -= pad_y
        maxy += pad_y
        width = maxx - minx
        height = maxy - miny
        if width >= height:
            nx = res
            ny = max(1, round(res * height / width))
        else:
            ny = res
            nx = max(1, round(res * width / height))
        xs = np.linspace(minx, maxx, nx)
        ys = np.linspace(miny, maxy, ny)
        gx, gy = np.meshgrid(xs, ys)
        self._grid_pts_x = gx.ravel().astype(np.float32)
        self._grid_pts_y = gy.ravel().astype(np.float32)
        self._active_mask = sh.contains_xy(self._initial_boundary, self._grid_pts_x, self._grid_pts_y)
        self._pixel_area = float(width * height) / (nx * ny)
        self._grid_nx = nx
        self._grid_ny = ny
        self._grid_dx = float(xs[1] - xs[0]) if nx > 1 else float(width)
        self._grid_dy = float(ys[1] - ys[0]) if ny > 1 else float(height)
        self._grid_x_coords = xs.copy()
        self._grid_y_coords = ys.copy()
        self._vel_computer = self._make_vel_computer()

    def _make_vel_computer(self):
        from carto_flow.flow_cartogram.velocity import VelocityComputer

        nx, ny = self._grid_nx, self._grid_ny
        dx, dy = self._grid_dx, self._grid_dy

        class _G:
            sx = nx
            sy = ny
            pass

        g = _G()
        g.dx = dx  # type: ignore[attr-defined]
        g.dy = dy  # type: ignore[attr-defined]
        return VelocityComputer(g)  # type: ignore[arg-type]

    def _init_vertices(self) -> None:
        """The exterior rings of the boundary, simplified to half a grid cell.

        Sub-pixel detail is meaningless for the deformation and causes expensive ``make_valid`` and union calls each
        iteration.
        """
        minx, miny, maxx, maxy = self.boundary.bounds
        tolerance = max(maxx - minx, maxy - miny) / self._resolution * 0.5
        simplified = self.boundary.simplify(tolerance, preserve_topology=True)
        polygons = getattr(simplified, "geoms", [simplified])
        # original and current position of every vertex
        self._original_rings = [np.array(p.exterior.coords)[:-1] for p in polygons if p.geom_type == "Polygon"]
        self._current_rings = [ring.copy() for ring in self._original_rings]

    def _init_mass_particles(self, geometries, weights: NDArray[np.float64]) -> None:
        """Seed one particle per active pixel carrying the input density there.

        The density of a pixel inside input region *i* is ``w_i / area_i``;
        pixels in no region get the mean density.  The particles move with
        the boundary flow, so their histogram is the input density deformed
        by the boundary changes made so far.
        """
        import shapely as sh

        mask = self._active_mask
        xy = np.column_stack([self._grid_pts_x[mask], self._grid_pts_y[mask]]).astype(np.float64)
        geoms = np.asarray(list(geometries), dtype=object)
        region_density = weights / np.maximum(sh.area(geoms), 1e-300)
        mass = np.full(len(xy), float(weights.sum()) / float(self.boundary.area))
        pi, gi = sh.STRtree(geoms).query(sh.points(xy), predicate="within")
        mass[pi] = region_density[gi]
        self._mass_xy = xy
        self._mass_density = mass
        self._mass_weights = weights

    def _init_region_outlines(self, geometries) -> None:
        """Store the outlines of the input regions, which the boundary flow carries along.

        The outlines are simplified to half a grid cell and keep vertices at
        most one grid cell apart.  Their carried areas, relative to their
        initial ones, scale the exact areas of the input regions.
        """
        import shapely as sh

        geoms = np.asarray(list(geometries), dtype=object)
        spacing = min(self._grid_dx, self._grid_dy)
        parts, part_region = sh.get_parts(geoms, return_index=True)
        parts = sh.segmentize(sh.simplify(parts, 0.5 * spacing, preserve_topology=True), spacing)
        rings, ring_part = sh.get_rings(parts, return_index=True)
        coords, ring = sh.get_coordinates(rings, return_index=True)
        # Drop the closing point of every ring.
        closing = np.r_[ring[1:] != ring[:-1], True]
        self._outline_xy = coords[~closing]
        ring = ring[~closing]
        self._ring_start = np.searchsorted(ring, np.arange(len(rings)))
        self._next_vertex = np.arange(1, len(ring) + 1)
        self._next_vertex[np.r_[self._ring_start[1:], len(ring)] - 1] = self._ring_start
        self._vertex_origin = self._ring_start[ring]
        exterior = np.r_[True, ring_part[1:] != ring_part[:-1]]
        self._ring_sign = np.where(exterior, 1.0, -1.0)
        self._ring_region = part_region[ring_part]
        self._region_areas = sh.area(geoms)
        self._outline_areas = self._areas_of_outlines(self._outline_xy)
        self._initial_mismatch = self._area_mismatch(self._outline_xy)
        self._smallest_mismatch = self._initial_mismatch
        self._iterations_without_progress = 0

    def _areas_of_outlines(self, xy: NDArray[np.float64]) -> NDArray[np.float64]:
        """Area of each input region as enclosed by the outline vertices *xy*."""
        x, y = (xy - xy[self._vertex_origin]).T
        following = self._next_vertex
        ring_area = 0.5 * np.abs(np.add.reduceat(x * y[following] - x[following] * y, self._ring_start))
        areas = np.bincount(self._ring_region, weights=self._ring_sign * ring_area, minlength=len(self._region_areas))
        return areas.astype(np.float64)

    def _area_mismatch(self, xy: NDArray[np.float64]) -> float:
        """Share of the map area that belongs to the wrong region, for the outline vertices *xy*."""
        scale = self._areas_of_outlines(xy) / np.where(self._outline_areas > 0, self._outline_areas, 1.0)
        areas = self._region_areas * scale
        weights = self._mass_weights
        return 0.5 * float(np.abs(areas / areas.sum() - weights / weights.sum()).sum())

    def _mass_density_grid(self) -> np.ndarray:
        """Histogram of the particle densities on the grid; the initial mean density outside the boundary.

        Inside the boundary the histogram is scaled so that it holds the total
        weight, as the cell-based density does: particles that drift just
        outside the (vertex-sampled) boundary do not drain mass from it.  The
        interior mean density is then the total weight over the current
        boundary area, while the exterior keeps the mean over the initial
        area, so a shrinking boundary is pushed back out and vice versa.
        """
        nx, ny = self._grid_nx, self._grid_ny
        xy = self._mass_xy
        ix = np.clip(np.rint((xy[:, 0] - self._grid_x_coords[0]) / self._grid_dx).astype(np.intp), 0, nx - 1)
        iy = np.clip(np.rint((xy[:, 1] - self._grid_y_coords[0]) / self._grid_dy).astype(np.intp), 0, ny - 1)
        rho = np.bincount(iy * nx + ix, weights=self._mass_density, minlength=nx * ny)
        active = self._active_mask
        total = float(self._mass_weights.sum())
        inside_mass = float(rho[active].sum()) * self._pixel_area
        if inside_mass > 0.0:
            rho[active] *= total / inside_mass
        # Exterior reference: the mean over the initial active pixels (one
        # particle each), so that the pixel-count area, not the polygon area,
        # is what returns to its initial value.
        rho[~active] = total / (len(xy) * self._pixel_area)
        return rho.reshape(ny, nx)

    # -- Boundary deformation -----------------------------------------------

    def step(
        self, points: NDArray[np.float64], anchors: NDArray[np.float64] | None
    ) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
        """Deform the boundary, the carried densities and the given points; returns the moved points and anchors.

        The velocity solves ``div v = rho / mean(rho) - 1``, where ``rho`` is
        the density of the input regions carried along by the flow.  It grows
        the regions that are denser than the mean and shrinks the others.  One
        step is ``ELASTIC_STEP * v``, at most ``ELASTIC_STEP`` cell radii at each
        point.

        The boundary stops for good once the mismatch between the area shares
        of the carried regions and their weight shares has fallen by the share
        ``ELASTIC_SHARE_AT_FULL_STRENGTH * elasticity``; the last step is
        shortened to end there.  It also stops after ``ELASTIC_PATIENCE``
        iterations without a smaller mismatch.
        """
        if self.done or not self._current_rings:
            return points, anchors

        import shapely as sh

        target = (1.0 - ELASTIC_SHARE_AT_FULL_STRENGTH * self._elasticity) * self._initial_mismatch
        mismatch = self._area_mismatch(self._outline_xy)
        if mismatch < self._smallest_mismatch:
            self._smallest_mismatch = mismatch
            self._iterations_without_progress = 0
        else:
            self._iterations_without_progress += 1
        if mismatch <= target or self._iterations_without_progress > ELASTIC_PATIENCE:
            self.done = True
            return points, anchors

        rho_2d = self._mass_density_grid()

        pressure = rho_2d / rho_2d.mean() - 1.0
        vx, vy = self._vel_computer.compute(pressure)

        speed = np.hypot(vx, vy)
        vmax = float(speed.max())
        if vmax <= 1e-12:
            self.done = True
            return points, anchors
        # Each point is limited on its own: the high density of one tiny region
        # does not slow down the rest of the boundary.
        scale = ELASTIC_STEP * np.minimum(1.0, self._cell_radius / np.maximum(speed, 1e-300))
        ux, uy = vx * scale, vy * scale
        vx, vy = vx / vmax, vy / vmax

        outlines = self._flow(self._outline_xy, ux, uy)
        after = self._area_mismatch(outlines)
        if after < target:
            fraction = (mismatch - target) / (mismatch - after)
            ux, uy = fraction * ux, fraction * uy
            outlines = self._flow(self._outline_xy, ux, uy)
            self.done = True
        self._outline_xy = outlines

        # Advect the boundary, with vertices at most one grid cell apart so
        # that the edges follow the flow.
        spacing = min(self._grid_dx, self._grid_dy)
        # The original position of every vertex is refined along with it.
        refined = _refine_rings(
            [np.hstack([v, v0]) for v, v0 in zip(self._current_rings, self._original_rings, strict=True)],
            spacing,
        )
        rings = [r[:, :2] for r in refined]
        self._original_rings = [r[:, 2:] for r in refined]
        moved = self._flow(np.vstack(rings), ux, uy)
        self._current_rings = np.split(moved, np.cumsum([len(v) for v in rings])[:-1])
        self._mass_xy = self._flow(self._mass_xy, ux, uy)

        points = self._flow(points, ux, uy)
        if anchors is not None:
            anchors = self._flow(anchors, ux, uy)

        vertices = np.vstack(self._current_rings)
        areas = self._region_areas * self._areas_of_outlines(self._outline_xy) / self._outline_areas
        weights = self._mass_weights
        displacement = vertices - np.vstack(self._original_rings)
        self.debug = {
            "area_pressure": (weights / weights.sum()) / (areas / areas.sum()) - 1.0,
            "rho": rho_2d.copy(),
            "vx": vx.copy(),
            "vy": vy.copy(),
            "vertex_xy": vertices.copy(),
            "vertex_disp": np.linalg.norm(displacement, axis=1),
            "vertex_disp_vec": displacement,
        }

        self.boundary = drop_sliver_holes(self._rebuild_boundary(self._current_rings))
        sh.prepare(self.boundary)
        self._active_mask = sh.contains_xy(self.boundary, self._grid_pts_x, self._grid_pts_y)
        return points, anchors

    def _flow(self, xy: NDArray[np.float64], ux: NDArray[np.float64], uy: NDArray[np.float64]) -> NDArray[np.float64]:
        """Points *xy* displaced by the grid field ``(ux, uy)``, in substeps that keep the map one-to-one.

        With substeps of at most ``ELASTIC_MAX_STRAIN`` times the inverse of
        the field's Lipschitz constant, distinct points stay distinct, so the
        flow does not fold the boundary over itself.
        """
        from carto_flow.flow_cartogram.displacement import displace_coords_numba

        lipschitz = math.sqrt(
            sum(
                float(np.abs(np.diff(u, axis=axis)).max(initial=0.0) / h) ** 2
                for u in (ux, uy)
                for axis, h in ((1, self._grid_dx), (0, self._grid_dy))
            )
        )
        n = max(1, math.ceil(lipschitz / ELASTIC_MAX_STRAIN))
        xs, ys = self._grid_x_coords, self._grid_y_coords
        for _ in range(n):
            xy = displace_coords_numba(xy, xs, ys, ux, uy, 1.0 / n, self._grid_dx, self._grid_dy)
        return xy

    def _rebuild_boundary(self, rings: list):
        """Boundary (Multi)Polygon from the displaced rings.

        Rings that displacement made self-intersecting are repaired with
        ``make_valid``; all polygonal parts are kept (``make_valid`` can nest
        them in a GeometryCollection).  Parts are unioned only where they
        overlap or touch; disjoint parts are collected as they are.
        """
        import shapely as sh

        coords = np.vstack(rings)
        ring_index = np.repeat(np.arange(len(rings)), [len(v) for v in rings])
        polys = sh.polygons(sh.linearrings(coords, indices=ring_index))
        invalid = ~sh.is_valid(polys)
        if invalid.any():
            polys = polys.copy()
            polys[invalid] = [_keep_polygonal(g) for g in sh.make_valid(polys[invalid])]
        parts = sh.get_parts(polys)
        parts = parts[~sh.is_empty(parts) & (sh.get_type_id(parts) == 3)]
        if len(parts) == 0:
            return self.boundary
        if len(parts) == 1:
            return parts[0]
        # Pairs of parts with intersecting envelopes, the larger part first: the
        # test prepares the first geometry, and preparing the small one instead
        # would scan the large outline once for every small part inside it.
        left, right = sh.STRtree(parts).query(parts)
        areas = sh.area(parts)
        first = (areas[left] > areas[right]) | ((areas[left] == areas[right]) & (left < right))
        left, right = left[first], right[first]
        sh.prepare(parts[np.unique(left)])
        hit = sh.intersects(parts[left], parts[right])
        overlapping = np.unique(np.concatenate([left[hit], right[hit]]))
        if len(overlapping) == 0:
            return sh.multipolygons(parts)
        merged = sh.get_parts(sh.union_all(parts[overlapping]))
        rest = np.delete(parts, overlapping)
        all_parts = np.concatenate([merged[sh.get_type_id(merged) == 3], rest])
        return all_parts[0] if len(all_parts) == 1 else sh.multipolygons(all_parts)

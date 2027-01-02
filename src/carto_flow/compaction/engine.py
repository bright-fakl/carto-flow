"""Continuation, minimization and topology changes.

Problem: the solver (``solver.py``) lowers the energy on a fixed mesh, but the best shape may need a different
neighbor structure. The engine alternates the two, and it reaches the requested parameters in steps, so that every
topology change is decided on a shape close to equilibrium.

Steps of :func:`compact`:

1. Build the mesh from the map of the input (``mesh.build_mesh``). Detached parts below the floor (:func:`part_floor`)
   are not in it. With ``min_areas``, detached parts below these limits are removed (``removal.small_parts``), after
   the merges of the start, and the mesh is built again without them.
2. Continuation: for t = 0.2, 0.4, ..., 1 (``STEPS`` steps) run rounds at strength ``t * strength``, border cost
   ``1 + t * (cost - 1)`` and area targets ``A + t * (T - A)`` (input area ``A``, requested area ``T``), starting from
   the result of the step before. A region with target zero has its small target from the first step on.
3. Round: build a :class:`~carto_flow.compaction.problem.Problem` for the current mesh and solve it to convergence.
   Every border that may be released has a barrier at its release length ``l``, so the descent holds it at about
   ``l`` instead of shortening it to nothing. If a releasable border is already shorter than ``l`` at the start of the
   round (after a topology change), it is released at once, without a descent. With a coast floor, the energy has
   a penalty on the coast that each region has below its floor.
4. Plan the topology changes on the converged shape: release the borders shorter than ``RELEASE_SLACK * l``, in the
   order of their length relative to ``l``, and zip the collapsed arms that ``surgery.find_thin_arms`` reports (walls
   closer than ``l_w / 2``, with ``l_w = release * sqrt(target area)`` of the region).
5. Apply the changes that do not touch each other, check that every changed polygon is still valid, build a new mesh
   and resample its arcs (``mesh.resample_arcs``). The original positions (anchors) and the coast marks carry over;
   new vertices are anchored where they are created.
   With ``merge``, the start comes before step 2: large parts that touch merge, and on the input outlines the islands
   near their land are absorbed and the others that are close to each other joined (``merge.start_islands``). In each
   round the plan also has the pairs of parts of one region that touch, which are joined after the releases and zips
   (``merge``), and the islands that touch their region, which stop being islands.
6. A step ends when no change is pending, after the second round of the step in which no change could be applied, or
   after ``MAX_ROUNDS`` rounds. If the mesh has changed since its last descent, one more descent follows. If pieces
   of the mesh were split because they would cross, the next step starts by dividing these arcs evenly again.
7. Build the output polygons (``islands.assemble``).

Safeguards against loops: a release that would undo an earlier one (the same two regions would meet again) is refused
and its border is protected from then on; a border whose release gives an invalid mesh with every tried length of the
new border is protected too. Both hold for the rest of the run, over all steps.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection
from dataclasses import dataclass

import numpy as np
import shapely

from .._map import Map, read_polygons, view
from .islands import assemble
from .merge import (
    Contact,
    find_contacts,
    index_rings,
    join_rings,
    outline_edges,
    start_islands,
    touching_islands,
    water_between,
    wide_enough,
)
from .mesh import WATER, Mesh, _outlines, build_mesh, coast_share, mesh_from_rings, resample_arcs
from .obstacles import Obstacles
from .problem import Outline, Problem
from .removal import small_parts, without
from .solver import solve
from .surgery import exchange, find_thin_arms, retract, retraction_parts, rings_valid
from .sweep import Outlines, components, winding

# area target of a region whose target is zero, relative to the mean target
ZERO_TARGET = 1e-6
STEPS = 5  # continuation steps from the input to the requested parameters
MAX_ROUNDS = 60  # per step
MAX_ITERATIONS = 2000  # per descent
RELEASE_SLACK = 1.1  # a border held by its barrier waits slightly above its release length
NEW_BORDER = 1.5  # length of the border created by a release, in release lengths
ZIP_WIDTH = 0.5  # an arm is zipped where its walls are closer than this times the release length of its region


@dataclass
class EngineResult:
    """Output polygons (one per region), the number of rounds and iterations run, and whether the last step ended
    because no change was pending (not because of the round limit). The final mesh vertices are given with their
    original positions, so that positions outside the mesh can follow the deformation."""

    geometries: list
    anchor: np.ndarray  # original position of each vertex of the final mesh
    vertices: np.ndarray  # final position of each vertex
    rings: list  # (region, part, vertex ids) of the final mesh
    islands: list  # (region, island before, island after)
    rounds: int
    iterations: int
    finished: bool  # no topology change was pending when the run ended
    # regions at the features that blocked the last descent; empty if it was not blocked
    blocked: tuple = ()
    merges: int = 0  # pairs of parts that were joined
    absorbed: tuple = ()  # (region, polygon) of the islands that merged with the land of their region
    joined: bool = False  # whether any islands were joined with each other
    removed: tuple = ()  # (region, polygon) of the detached parts below the limit, which are gone
    extra_parts: int = 0  # meshed parts beyond one per region


def _outline_segments(mesh: Mesh, areas: np.ndarray) -> Outline:
    """The original coast: the ring edges of the input mesh that only one ring uses.

    The coast pull of the energy measures the distance to these segments throughout the run, and the pull of lost land
    measures the distance from points along them to the coast of their landmass. These points and their weights are
    those of Simpson's rule on every segment, in units of ``areas``, the area of each region. A vertex that two
    segments share is one point with the sum of their weights.
    """
    use: dict = defaultdict(int)
    owner: dict = {}  # ring edge -> its part and its two vertices in the direction of the ring
    for _, p, ids in mesh.rings:
        for a, b in zip(ids, np.roll(ids, -1), strict=False):
            key = (min(a, b), max(a, b))
            use[key] += 1
            owner[key] = (p, a, b)
    keys = [k for k, c in use.items() if c == 1]
    part, start, end = np.array([owner[k] for k in keys]).T
    edges = np.column_stack([start, end])
    A, B = mesh.X[edges[:, 0]], mesh.X[edges[:, 1]]
    tree = shapely.STRtree(shapely.linestrings(np.stack([A, B], axis=1)))
    area = np.asarray(areas, float)[mesh.part_region[part]]
    sixth = np.linalg.norm(B - A, axis=1) / area / 6
    vertices, inverse = np.unique(edges, return_inverse=True)
    land = mesh.part_land[part]
    vertex_land = np.zeros(len(vertices), np.int64)
    vertex_land[inverse.ravel()] = np.repeat(land, 2)
    return Outline(
        tree,
        A,
        B,
        points=np.vstack([mesh.X[vertices], (A + B) / 2]),
        weights=np.concatenate([np.bincount(inverse.ravel(), np.repeat(sixth, 2)), 4 * sixth]),
        land=np.concatenate([vertex_land, land]),
    )


def _keeps_clear(trial: tuple, parts: Collection, problem: Problem, X: np.ndarray, outlines: Outlines) -> bool:
    """Whether the rings of ``parts`` in ``trial`` (rings, positions, anchors) cross no obstacle, and the change from
    the mesh at ``X`` leaves every other outline and obstacle on the side it was on."""
    new = np.asarray(trial[1])
    after = [new[np.asarray(ids)] for _, part, ids in trial[0] if part in parts]
    if problem.obstacles is not None and any(len(problem.obstacles.hits(r, np.roll(r, -1, axis=0))) for r in after):
        return False
    if not outlines.several:
        return True
    changed = [np.asarray(ids) for _, part, ids in problem.mesh.rings if part in parts]
    before = [X[ids] for ids in changed]
    own = np.unique(outlines.labels[np.searchsorted(outlines.used, np.concatenate(changed))])
    loops = before + after
    box = np.array([np.min([r.min(axis=0) for r in loops], axis=0), np.max([r.max(axis=0) for r in loops], axis=0)])
    points = outlines.around(box, own)
    if not len(points):
        return True
    return bool(np.all(sum(winding(points, r) for r in before) == sum(winding(points, r) for r in after)))


def _apply(
    problem: Problem,
    X: np.ndarray,
    anchor: np.ndarray,
    releases: list,
    arms: list,
    history: set,
    protected: set,
    contacts: list,
    collapsed: np.ndarray,
) -> tuple[list, list, list, bool, np.ndarray, np.ndarray, int]:
    """Apply the releases, then the zips and then the merges that do not touch each other. Returns (rings, positions,
    anchors, whether any applied, landmass of each part, landmass of each outline point, number of merges).

    The changes are tried in order on a trial copy. One is skipped if it touches vertices that an earlier one in this
    round has changed (the plan was made for the old mesh), and it is kept only if the changed polygons are valid and
    do not overlap (``rings_valid``) and cross no obstacle and pass over no other outline. A release is retried with shorter new borders (times 0.6, up to four tries); if
    all fail, the border is protected. A zip that gives invalid polygons is retried on half of each walk, down to two
    vertices.
    """
    mesh = problem.mesh
    region = mesh.part_region
    # working copies of the mesh data; each change edits these lists, and ``touched`` collects the vertices that
    # earlier changes of this round have edited
    rings = [(r, p, [int(v) for v in ids]) for r, p, ids in mesh.rings]
    positions, anchors = list(X), list(anchor)
    touched: set = set()
    applied = False
    label = components([np.append(ids, ids[0]) for *_, ids in mesh.rings], len(X))
    outlines = _outlines(X, np.unique(np.concatenate([ids for *_, ids in mesh.rings])), label, problem.obstacles)
    # releases first, shortest border (relative to its release length) first
    for arc in releases:
        if problem.kind[arc] is None or touched.intersection(int(v) for v in mesh.arcs[arc]):
            continue
        # left, right: the parts on the two sides of the border; k, m: the parts (or water) at its two ends
        left, right, k, m = problem.kind[arc]
        parted = frozenset((int(region[left]), int(region[right])))
        joined = frozenset(int(region[x]) if x != WATER else WATER for x in (k, m))
        # history holds (regions that met, regions that parted) of earlier releases
        if (joined, parted) in history:  # would undo an earlier release: keep the border instead
            protected.add(problem.arc_key(arc))
            continue
        parts = {x for x in problem.kind[arc] if x != WATER}  # the polygons that the release changes
        # half the length of the new border: its end points lie this far from the middle of the old border
        offset = 0.5 * NEW_BORDER * problem.release_length[arc]
        changed = None
        for _ in range(4):  # try on a copy; if the result is invalid, retry with a shorter new border
            trial = list(rings), list(positions), list(anchors)
            changed = exchange(*trial, problem, X, arc, offset)
            if (
                changed is not None
                and rings_valid(trial[0], np.asarray(trial[1]), parts)
                and _keeps_clear(trial, parts, problem, X, outlines)
            ):
                break
            changed = None
            offset *= 0.6
        if changed is None:
            protected.add(problem.arc_key(arc))
            continue
        history.add((parted, joined))  # remembered so that this release is never undone
        rings, positions, anchors = trial
        touched |= changed
        applied = True
    # then the zips of collapsed arms: ring index, tip vertex and the vertices along the two walls
    for ri, tip, forward, backward in arms:
        if touched.intersection(forward) or touched.intersection(backward):
            continue
        parts = retraction_parts(problem, mesh.rings[ri][1], forward, backward)
        n_forward, n_backward = len(forward), len(backward)
        changed = None
        # try on a copy; if the result is invalid, retry on half of each wall, down to two vertices
        while changed is None and min(n_forward, n_backward) >= 2:
            trial = list(rings), list(positions), list(anchors)
            changed = retract(*trial, problem, X, ri, tip, forward[:n_forward], backward[:n_backward])
            if changed is not None and not (
                rings_valid(trial[0], np.asarray(trial[1]), parts) and _keeps_clear(trial, parts, problem, X, outlines)
            ):
                changed = None
            # a zip that is possible but would raise the energy is not made: the pull of the coast holds the arm
            elif changed is not None and problem.energy_rise(rings, trial[0], np.asarray(trial[1])) > 0:
                changed = None
                break
            n_forward = (n_forward + 1) // 2 if n_forward > 2 else 1
            n_backward = (n_backward + 1) // 2 if n_backward > 2 else 1
        if changed is None:
            continue
        rings, positions, anchors = trial
        touched |= changed
        applied = True
    rings, part_land, point_land, merges = _merge(problem, np.asarray(positions), rings, contacts, collapsed, touched)
    return rings, positions, anchors, applied or merges > 0, part_land, point_land, merges


def _merge(
    problem: Problem, X: np.ndarray, rings: list, contacts: list, collapsed: np.ndarray, touched: set
) -> tuple[list, np.ndarray, np.ndarray, int]:
    """Join the parts of each contact that does not touch an earlier change of this round.

    A merge is made only if the neck that it makes is at least as wide as a collapsed arm, the merged polygons are
    valid, the area that they add is water, and the energy does not rise. It is tried with the whole run that touches and then with the least length alone, shortened by 0.6 up to
    three times. ``collapsed`` is the width of a collapsed arm in every region, which sets how much coast is removed.
    Contacts at vertices of a stretch that could not be removed are not tried again. Returns (rings,
    landmass of each part, landmass of each outline point, number of merges).
    """
    part_land, point_land = problem.mesh.part_land, problem.outline.land
    merges = 0
    if not contacts:
        return rings, part_land, point_land, merges
    index, outlines = index_rings(rings), outline_edges(rings, X)
    tried: set = set()
    known: dict = {}  # what the energy test computes from the rings before a merge
    for _, vertex, edge in contacts:
        users = index[0].get(vertex)
        if not users or vertex in tried or touched.intersection((vertex, *edge)):
            continue
        region = rings[min(users)][0]
        length = NEW_BORDER * collapsed[region] / ZIP_WIDTH
        for run, factor in ((True, 1.0), (False, 1.0), (False, 0.6), (False, 0.36), (False, 0.216)):
            joined = join_rings(rings, index, X, vertex, edge, collapsed[region], factor * length, run)
            if joined is None:
                break
            trial, part, lost, removed = joined
            tried.update(removed[0] + removed[1])
            if touched.intersection(removed[0] + removed[1]):
                continue
            if not (
                wide_enough(X, removed, collapsed[region])
                and water_between(outlines, X, removed, problem.obstacles)
                and rings_valid(trial, X, {part})
            ):
                continue
            keep, drop = part_land[part], part_land[lost]
            new_land = (np.where(part_land == drop, keep, part_land), np.where(point_land == drop, keep, point_land))
            if problem.energy_rise(rings, trial, X, (part_land, point_land), new_land, known) > 0:
                continue
            rings, (part_land, point_land) = trial, new_land
            index, outlines = index_rings(rings), outline_edges(rings, X)
            known = {}
            touched |= set(removed[0]) | set(removed[1])
            merges += 1
            break
    return rings, part_land, point_land, merges


def _rebuild(
    mesh: Mesh,
    rings: list,
    positions: list,
    anchors: list,
    coast: np.ndarray,
    islands: list,
    obstacles: Obstacles | None,
) -> tuple[Mesh, np.ndarray, np.ndarray]:
    """The mesh of the rings after a topology change, with its anchors and coast marks."""
    # new mesh from the edited rings; ``used`` maps its vertices to the old numbering, for anchor and coast
    rings = [(r, p, np.array(ids)) for r, p, ids in rings]
    mesh, used = mesh_from_rings(np.asarray(positions), rings, mesh.n_regions, mesh.spacing, islands, mesh.part_land)
    anchor = np.asarray(anchors)[used]
    coast = np.concatenate([coast, np.zeros(len(positions) - len(coast), bool)])[used]
    # the new borders have uneven spacing: divide every arc into equal pieces again
    return resample_arcs(mesh, anchor, coast, obstacles)


def _regions_at(mesh: Mesh, vertices: tuple) -> tuple:
    """The regions whose rings use one of the vertices."""
    if not vertices:
        return ()
    return tuple(sorted({int(r) for r, _, ids in mesh.rings if np.isin(ids, vertices).any()}))


def part_floor(release: float, targets: np.ndarray) -> float:
    """The area below which a detached part is not meshed: that of a square of the width of a collapsed arm in a region
    of the mean target area. One value for the whole map."""
    return float((ZIP_WIDTH * release) ** 2 * np.mean(targets))


def compact(
    map_: Map,
    targets: np.ndarray,
    strength: float,
    coast_weight: float,
    border_cost: float,
    release: float,
    allow_split: bool,
    coast_floor: float,
    obstacles: Obstacles | None = None,
    merge: Contact | None = None,
    floor_area: float | None = None,
    min_areas: np.ndarray | None = None,
    start_areas: np.ndarray | None = None,
) -> EngineResult:
    """Compact a coverage so that region i has area targets[i].

    Parameters are those of :func:`carto_flow.compaction.compact_coverage`, with ``border_cost`` the cost of a shared
    border in stretches of coast (from ``adhesion``); ``map_`` is the map of the input in the plane, read from
    polygons, ``targets`` the target areas of its regions, zero or positive, and ``obstacles`` fixed land in the same
    plane that the regions must not cross. ``merge`` is the contact distance in the units of the plane, or None for no
    merging. ``start_areas`` are the areas of the regions before a change of area: the targets of the steps go from
    them to ``targets``. None if no change is requested. Returns the output polygons with the statistics of the run.
    """
    original = list(view(map_))
    targets = np.asarray(targets, float)
    empty = targets <= 0
    if floor_area is None:
        floor_area = part_floor(release, targets)
    # for merging: the width of a collapsed arm in every region, and the distance at which its parts touch
    collapsed = ZIP_WIDTH * release * np.sqrt(np.where(empty, ZERO_TARGET * targets.mean(), targets))
    widths = collapsed if merge is None else merge.widths(np.where(empty, ZERO_TARGET * targets.mean(), targets))
    # A region with target zero shrinks as far as its borders allow: its area target is tiny but positive, which the
    # solver needs, and its islands, which keep their size, are dropped.
    targets = np.where(empty, ZERO_TARGET * targets.mean(), targets)
    protected: set = set()  # keys of borders that may not be released any more
    history: set = set()
    input_map = map_
    # coast floor: region i keeps a coast of at least coast_floor * f_i * (perimeter of a disk of its target area)
    floor = coast_floor * coast_share(input_map) * 2 * np.sqrt(np.pi * np.asarray(targets)) if coast_floor else None

    def start(map_: Map, original: list, at_start: list) -> tuple:
        """The mesh of the input after the merges of the start, with what belongs to it. ``at_start`` are the islands
        that have been absorbed."""
        # the mesh of the input; the original outline and the islands come from it
        first = build_mesh(map_, island_area=floor_area, obstacles=obstacles)
        first.islands = [(r, polygon) for r, polygon in first.islands if not empty[r]]
        # anchor: the position each vertex is pulled back to; coast: the vertices pulled to the original outline
        mesh, anchor, coast = first, first.X.copy(), first.outline.copy()
        # measured in the larger of the input and the target area: the input coast of a region that shrinks to little
        # keeps its length, and a tiny unit would make it pull without bound
        outline = _outline_segments(first, np.maximum(targets, shapely.area(original)))
        merges, absorbed = 0, []
        # Large parts that touch in the input merge before the first descent, which may move them apart, from the
        # nearest contact on and until there is none left to merge. The energy that decides is the requested one.
        if merge is not None:
            if at_start:
                tree = shapely.STRtree([polygon for _, polygon in at_start])
                kept = []
                for region, polygon in mesh.islands:
                    hit = tree.query(polygon.representative_point(), predicate="intersects")
                    if any(at_start[k][0] == region for k in hit):
                        absorbed.append((region, polygon))
                    else:
                        kept.append((region, polygon))
                first.islands = mesh.islands = kept
            applied = True
            while applied:
                problem = Problem(
                    mesh, targets, anchor, coast, outline, strength, coast_weight, border_cost, allow_split,
                    protected, release, floor, obstacles,
                    empty,
                )  # fmt: skip
                contacts: list = find_contacts(mesh, problem.owner, mesh.X, widths)
                rings, positions, anchors, applied, part_land, point_land, joined = _apply(
                    problem, mesh.X, anchor, [], [], history, protected, contacts, collapsed
                )
                merges += joined
                if applied:
                    mesh.part_land, outline = part_land, outline._replace(land=point_land)
                    mesh, anchor, coast = _rebuild(mesh, rings, positions, anchors, coast, first.islands, obstacles)
        return first, mesh, anchor, coast, outline, merges, absorbed

    # For merging, on the input outlines: the islands that are close to their land, to be absorbed, and then those close
    # to each other, to be joined. The mesh is that of the joined outlines.
    bridged, at_start = None, list[tuple]()
    if merge is not None:
        lengths_removed = NEW_BORDER * collapsed / ZIP_WIDTH
        bridged, at_start = start_islands(original, widths, collapsed, lengths_removed, empty, obstacles, floor_area)
    if bridged is not None:
        original, map_ = bridged, read_polygons(bridged)
    first, mesh, anchor, coast, outline, merges, absorbed = start(map_, original, at_start)
    # The small detached parts are removed from what the merges have left, and the start is made again without them.
    removed: list = []
    if min_areas is not None:
        removed = small_parts(mesh, anchor, without(original, absorbed), min_areas)
    if removed:
        original = without(original, absorbed + removed)
        protected.clear()
        history.clear()
        first, mesh, anchor, coast, outline, merges, _ = start(read_polygons(original), original, [])
    extra_parts = mesh.n_parts - len(np.unique(mesh.part_region))

    iterations = rounds = 0
    finished = False
    blocked: tuple = ()  # of the last descent
    relaxed = True  # whether the mesh has had a descent since its last change of vertices
    start_areas = targets if start_areas is None else np.asarray(start_areas, float)
    # a difference within rounding is no change: interpolating would perturb the run
    # A region with target zero has no area to move toward: its target only says to shrink, from the first step on.
    start_areas = np.where(empty | np.isclose(start_areas, targets, rtol=1e-9, atol=0), targets, start_areas)
    # continuation: strength, border cost and area targets go from the input values (strength 0, cost 1, input areas)
    # to the requested ones
    for t in np.arange(1, STEPS + 1) / STEPS:
        step_strength, step_cost = strength * t, 1 + (border_cost - 1) * t
        step_targets = np.where(start_areas == targets, targets, (1 - t) * start_areas + t * targets)
        step_rounds = idle = 0
        finished = False
        # Split pieces (see ``mesh._uncross``) are needed for the outline that they were made for. The descent of the
        # last step has smoothed it, and uneven pieces stay crumpled, so divide these arcs evenly again.
        if mesh.split is not None and t > 1 / STEPS:
            mesh, anchor, coast = resample_arcs(mesh, anchor, coast, obstacles, only=mesh.split)
            relaxed = False
        # a round: descent, then changes of neighbors; ends when nothing changes any more
        while step_rounds < MAX_ROUNDS:
            step_rounds += 1
            # the energy, constraints and releasable borders of the current mesh; rebuilt because the mesh changes
            problem = Problem(
                mesh,
                step_targets,
                anchor,
                coast,
                outline,
                step_strength,
                coast_weight,
                step_cost,
                allow_split,
                protected,
                release,
                floor,
                obstacles,
                empty,
            )
            lengths = problem.arc_lengths(mesh.X)
            short = np.where(problem.releasable & (lengths < problem.release_length))[0]
            contacts = []  # parts of one region that touch
            near: list = []  # islands that touch their region
            others: list = []  # and those that do not
            if len(short):  # borders already below their release length: release them without a descent
                X = mesh.X
                releases = sorted(short, key=lambda a: lengths[a] / problem.release_length[a])
                arms = []
            else:
                solution = solve(problem, MAX_ITERATIONS)
                iterations += solution.iterations
                blocked = _regions_at(mesh, solution.blocked)
                X = solution.X
                relaxed = True
                # borders that tension has shortened to about their release length, and collapsed arms
                lengths = problem.arc_lengths(X)
                waiting = np.where(problem.releasable & (lengths < RELEASE_SLACK * problem.release_length))[0]
                releases = sorted(waiting, key=lambda a: lengths[a] / problem.release_length[a])
                arms = find_thin_arms(problem, X, ZIP_WIDTH * release)
                if merge is not None:
                    contacts = find_contacts(mesh, problem.owner, X, widths)
                    near, others = touching_islands(mesh, X, anchor, widths, obstacles)
            if near:  # their area goes to the meshed parts: the next descent gives it to them
                absorbed += near
                first.islands = mesh.islands = others
            if not releases and not arms and not contacts and not near:  # no change pending: this step is done
                finished = True
                mesh.X = X
                break
            rings, positions, anchors, applied, part_land, point_land, joined = _apply(
                problem, X, anchor, [int(a) for a in releases], arms, history, protected, contacts, collapsed
            )
            merges += joined
            if joined:
                mesh.part_land, outline = part_land, outline._replace(land=point_land)
            # Only merges and islands were pending, and no parts were joined: the mesh is as it was. The step is done,
            # except that the last one needs another descent to give the area of the islands to the meshed parts.
            if not applied and not releases and not arms:
                mesh.X = X
                if near and t == 1:
                    continue
                finished = True
                break
            if not applied:  # every pending change was skipped or failed; the failed releases are now protected
                mesh.X = X
                idle += 1
                if idle >= 2:  # the pending changes could not be applied and are now protected or failed
                    finished = True
                    break
                continue
            mesh, anchor, coast = _rebuild(mesh, rings, positions, anchors, coast, first.islands, obstacles)
            relaxed = False
        # The step can end on a changed mesh: at the round limit, or when releases of borders that are already short
        # could not be applied. Its areas are those of the resampled borders, so descend once more.
        if not relaxed:
            problem = Problem(
                mesh,
                step_targets,
                anchor,
                coast,
                outline,
                step_strength,
                coast_weight,
                step_cost,
                allow_split,
                protected,
                release,
                floor,
                obstacles,
                empty,
            )
            solution = solve(problem, MAX_ITERATIONS)
            iterations += solution.iterations
            blocked = _regions_at(mesh, solution.blocked)
            mesh.X = solution.X
            relaxed = True
        rounds += step_rounds
    islands: list = []
    output = assemble(mesh, mesh.X, anchor, original, moved=islands, obstacles=obstacles)
    return EngineResult(
        output,
        anchor,
        mesh.X,
        mesh.rings,
        islands,
        rounds,
        iterations,
        finished,
        blocked,
        merges,
        tuple(absorbed),
        bridged is not None,
        tuple(removed),
        extra_parts,
    )

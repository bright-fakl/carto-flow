"""Rounds of minimization and topology changes."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import shapely

from .islands import assemble
from .mesh import WATER, Mesh, build_mesh, mesh_from_rings
from .problem import Problem
from .solver import solve
from .surgery import exchange, find_tips, retract, retraction_parts, rings_valid

MAX_ROUNDS = 40
MAX_ITERATIONS = 600  # per round
ITERATIONS_AFTER_RETRACTION = 120
MAX_RETRACTIONS = 12  # per region; a region whose arm keeps growing back stops being retracted


@dataclass
class EngineResult:
    geometries: list
    rounds: int
    iterations: int
    finished: bool  # no topology change was pending when the run ended


def _outline_segments(mesh: Mesh) -> tuple:
    use: dict = defaultdict(int)
    for _, _, ids in mesh.rings:
        for a, b in zip(ids, np.roll(ids, -1), strict=False):
            use[(min(a, b), max(a, b))] += 1
    edges = np.array([k for k, c in use.items() if c == 1])
    A, B = mesh.X[edges[:, 0]], mesh.X[edges[:, 1]]
    return shapely.STRtree(shapely.linestrings(np.stack([A, B], axis=1))), A, B


def _plan(problem: Problem, X: np.ndarray, releases: list, retractions: dict, cut_thin_arms: bool) -> list:
    """The topology changes of a round: ("exchange", arc, fallback tip or None) and ("retract", tip)."""
    if releases:
        return [("exchange", int(a), None) for a in releases]
    if not cut_thin_arms:
        return []
    operations: list = []
    for ri, junction, forward, backward, stops in find_tips(problem, X):
        # a releasable border from the tip to a junction within reach is released
        border = None
        for walk, stop in zip((forward, backward), stops, strict=False):
            if stop is None:
                continue
            arc = next(
                (
                    a
                    for a, ids in enumerate(problem.mesh.arcs)
                    if {int(ids[0]), int(ids[-1])} == {junction, stop} and len(ids) <= len(walk) + 1
                ),
                None,
            )
            if arc is not None and problem.releasable[arc]:
                border = arc
                break
        tip = (ri, junction, forward, backward) if len(forward) > 1 and len(backward) > 1 else None
        if border is not None:
            operations.append(("exchange", border, tip))
        elif tip is not None and retractions[problem.mesh.rings[ri][0]] < MAX_RETRACTIONS:
            operations.append(("retract", tip, None))  # otherwise the arm itself is retracted
    return operations


def _apply(
    problem: Problem,
    X: np.ndarray,
    anchor: np.ndarray,
    operations: list,
    retractions: dict,
    history: set,
    protected: set,
) -> tuple[list, list, list, bool]:
    """Apply the operations that do not touch each other. Returns (rings, positions, anchors, whether any applied)."""
    mesh = problem.mesh
    region = mesh.part_region
    rings = [(r, p, [int(v) for v in ids]) for r, p, ids in mesh.rings]
    positions, anchors = list(X), list(anchor)
    touched: set = set()
    applied = False
    queue = list(operations)
    while queue:
        kind, target, fallback = queue.pop(0)
        trial = list(rings), list(positions), list(anchors)
        changed = None
        if kind == "exchange":
            if problem.kind[target] is None or touched.intersection(int(v) for v in mesh.arcs[target]):
                continue
            left, right, k, m = problem.kind[target]
            parted = frozenset((int(region[left]), int(region[right])))
            joined = frozenset(int(region[x]) if x != WATER else WATER for x in (k, m))
            if (joined, parted) in history:  # would undo an earlier exchange: keep the border instead
                protected.add(problem.arc_key(target))
                continue
            offset = 0.5 * problem.release_length[target]
            parts = {x for x in problem.kind[target] if x != WATER}
            for _ in range(4):
                trial = list(rings), list(positions), list(anchors)
                changed = exchange(*trial, problem, X, target, offset)
                if changed is not None and rings_valid(trial[0], np.asarray(trial[1]), parts):
                    break
                changed = None
                offset *= 0.4
            if changed is not None:
                history.add((parted, joined))
            elif fallback is not None and retractions[mesh.rings[fallback[0]][0]] < MAX_RETRACTIONS:
                queue.insert(0, ("retract", fallback, None))  # retract the arm instead
            else:
                protected.add(problem.arc_key(target))
        else:
            ri, junction, forward, backward = target
            if touched.intersection(forward) or touched.intersection(backward):
                continue
            owner_region, part, _ = mesh.rings[ri]
            parts = retraction_parts(problem, part, forward, backward)
            n_forward, n_backward = len(forward), len(backward)
            while changed is None and min(n_forward, n_backward) >= 2:
                trial = list(rings), list(positions), list(anchors)
                changed = retract(*trial, problem, X, ri, junction, forward[:n_forward], backward[:n_backward])
                if changed is not None and not rings_valid(trial[0], np.asarray(trial[1]), parts):
                    changed = None
                n_forward = (n_forward + 1) // 2 if n_forward > 2 else 1
                n_backward = (n_backward + 1) // 2 if n_backward > 2 else 1
            retractions[owner_region] += 1 if changed is not None else 4  # failures use up the allowance faster
        if changed is None:
            continue
        touched |= changed
        rings, positions, anchors = trial
        applied = True
    return rings, positions, anchors, applied


def compact(
    geometries: Sequence[Any],
    targets: np.ndarray,
    strength: float,
    coast_weight: float,
    stickiness: float,
    allow_split: bool,
    cut_thin_arms: bool = True,
) -> EngineResult:
    """Compact a coverage so that region i has area targets[i]."""
    original = list(geometries)
    first = build_mesh(original)
    mesh, anchor, coast = first, first.X.copy(), first.outline.copy()
    outline = _outline_segments(first)
    protected: set = set()
    history: set = set()
    retractions: dict = defaultdict(int)

    def problem_for(mesh, anchor, coast):
        return Problem(
            mesh, targets, anchor, coast, outline, strength, coast_weight, stickiness, allow_split, protected
        )

    iterations = rounds = idle = 0
    retracted = finished = False
    while rounds < MAX_ROUNDS:
        rounds += 1
        problem = problem_for(mesh, anchor, coast)
        solution = solve(problem, ITERATIONS_AFTER_RETRACTION if retracted else MAX_ITERATIONS)
        iterations += solution.iterations
        X = solution.X
        operations = _plan(problem, X, solution.releases, retractions, cut_thin_arms)
        if not operations:
            finished = True
            if not retracted:
                mesh.X = X
            break
        rings, positions, anchors, applied = _apply(problem, X, anchor, operations, retractions, history, protected)
        if applied:
            rings = [(r, p, np.array(ids)) for r, p, ids in rings]
            mesh, used = mesh_from_rings(np.asarray(positions), rings, mesh.n_regions, mesh.spacing, first.islands)
            anchor = np.asarray(anchors)[used]
            coast = np.concatenate([coast, np.zeros(len(positions) - len(coast), bool)])[used]
        else:
            mesh.X = X
        retracted = applied and any(kind == "retract" for kind, _, _ in operations)
        idle = 0 if applied else idle + 1
        if idle >= 2:  # two rounds without a successful change: nothing changes any more
            finished = True
            break
    if retracted:  # the run ended right after a retraction: relax once more
        problem = problem_for(mesh, anchor, coast)
        solution = solve(problem, MAX_ITERATIONS)
        iterations += solution.iterations
        mesh.X = solution.X
    return EngineResult(assemble(mesh, mesh.X, anchor, original), rounds, iterations, finished)

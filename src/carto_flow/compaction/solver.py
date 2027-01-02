"""Minimization on a fixed mesh: move the areas to their targets, then descend with the areas held.

Problem: lower the energy of ``problem.Problem`` without changing any area and without letting any boundary cross
another.

Steps of :func:`solve`:

1. ``_reach_areas``: the resampled mesh and the targets rarely agree exactly (and with ``target_areas`` they differ
   on purpose), so first move every part to its target area in small steps.
2. Repeat: compute the energy gradient, turn it into an area-preserving direction (``Problem.tangent``), take a step
   against it, and project back onto the target areas (``Problem.project``). A step is accepted only if it is safe
   (``_Safety``), keeps every area, keeps protected borders long enough and lowers the energy. Otherwise the step size
   is halved. After an accepted step the step size grows by a factor of 1.2, and coast edges that have grown long are
   measured at more points from then on (``Problem.refine_coast``).
3. Stop when the energy no longer falls, the vertices no longer move, or the iteration limit is reached. A border that
   tension shortens stops at the barrier of ``Problem.energy``; the engine decides afterwards whether to release it.

The descent is *stalled* if the step size falls to its minimum before enough steps were accepted to apply the tests of
step 3, and a feature refused the last step: boundaries too close to move past each other, or an arc too short to be
shortened. A step size that falls to its minimum without such a feature means that there is nothing left to gain,
for example on a map whose regions are already round.

This is a projected gradient descent with a backtracking line search ("backtracking": try a step, halve it until it
works). The step length is measured in mesh spacings ``h``: a typical vertex moves ``step_size * h``
(``step_size`` is at most 0.45), and no vertex moves more than ``0.4 h``.

Features that almost touch, such as two coasts a meter apart on a map with a spacing of 40 km, may move by less than
their distance relative to each other in one step. The smoothing metric of ``Problem.prepare`` ties them together, so
that the direction of the descent moves them together and the step length stays that of the rest of the map.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from . import _kernels as K
from .problem import Problem

# A ring whose extent is below this many mesh spacings gets the second crossing test of ``_kernels.unsafe``.
SMALL_RING = 0.01


def small_vertices(problem: Problem, count: int) -> np.ndarray:
    """Mask over ``count`` vertices of those on a ring far smaller than the mesh spacing."""
    small = np.zeros(count, bool)
    for _, _, ids in problem.mesh.rings:
        if np.ptp(problem.mesh.X[ids], axis=0).max() < SMALL_RING * problem.h:
            small[ids] = True
    return small


@dataclass
class Solution:
    """Result of :func:`solve`: the vertex positions and the number of descent iterations used.

    ``blocked`` is empty unless the descent stalled (see the module docstring); it then holds the vertices of the
    feature that refused the last step.
    """

    X: np.ndarray
    iterations: int
    blocked: tuple = field(default=())


class _Safety:
    """Step test that keeps the mesh free of crossings: two features at distance d may not move by d or more
    relative to each other, which still lets thin parts slide.

    A feature pair is a vertex and an edge of the boundary that are closer than ``radius`` (twice the spacing). If the
    vertex and the two ends of the edge all move by almost the same displacement, the pair is safe even when the
    displacement is large; if they move apart or toward each other by 0.9 of their distance or more, the step is unsafe.
    The pairs are found once and reused until some vertex has moved by more than half of ``radius - h``.

    Pairs of a ring far smaller than the mesh spacing (:func:`small_vertices`) get a second test, so that such a ring
    does not hold back the long edges next to it (see ``_kernels.unsafe``).

    The obstacles of the problem take part with vertices that do not move, numbered after those of the mesh.
    """

    def __init__(self, problem: Problem):
        self.problem = problem
        self.radius = 2.0 * problem.h
        self.reference: np.ndarray | None = None
        self.pairs: tuple = ()
        self.distance: np.ndarray = np.empty(0)
        self.positions: np.ndarray = np.empty((0, 2))  # of the last call of clearance, obstacle vertices included
        self.small: np.ndarray = np.empty(0, bool)  # pairs with a point or a segment of a very small ring
        self.fixed: np.ndarray = np.empty((0, 2))  # obstacle vertices that occur in a pair

    def clearance(self, X: np.ndarray) -> np.ndarray:
        """Distance of each vertex to the nearest other feature, capped at the spacing. The solver pins vertices whose
        clearance is very small."""
        h = self.problem.h
        if self.reference is None or K.max_norm(X - self.reference) > 0.5 * (self.radius - h):
            self.pairs = self.problem.near_pairs(X, self.radius)
            obstacles = self.problem.obstacles
            if obstacles is not None:
                p, a, b, self.fixed = obstacles.near_pairs(X, self.problem.ua, self.problem.ub, self.radius)
                self.pairs = tuple(np.concatenate(both) for both in zip(self.pairs, (p, a, b), strict=True))
            p, a, b = self.pairs
            small = small_vertices(self.problem, len(X) + len(self.fixed))
            self.small = small[p] | (small[a] & small[b])
            self.reference = X.copy()
        self.positions = self._with_fixed(X, self.fixed).copy()
        clearance, self.distance = K.clearance(self.positions, *self.pairs, h)
        return clearance[: len(X)]

    def near(self) -> tuple:
        """The pairs of the last call of :meth:`clearance`: (vertex, segment start, segment end, distance)."""
        return (*self.pairs, self.distance)

    def _with_fixed(self, values: np.ndarray, fixed: np.ndarray) -> np.ndarray:
        """Values of the mesh vertices, followed by those of the obstacle vertices."""
        return np.vstack([values, fixed]) if len(fixed) else values

    def check(self, step: np.ndarray) -> tuple | None:
        """Test a step (displacement of every vertex).

        Returns None if the step is too long to be tested (some vertex moves 0.45 spacings or more, so the pairs found
        for the current positions might not cover all that come close), else (number of unsafe pairs, mask of unsafe
        pairs, relative displacement of each pair). Refers to the positions of the last call of :meth:`clearance`.
        """
        if not K.max_norm(step) < 0.45 * self.problem.h:
            return None
        step = self._with_fixed(step, np.zeros_like(self.fixed))
        return K.unsafe(step, self.positions, *self.pairs, self.distance, self.small)

    def damp(self, step: np.ndarray, result: tuple) -> np.ndarray:
        """The step with the displacement of the vertices of unsafe pairs shortened, so that their relative
        displacement becomes 0.6 of their distance; other vertices keep their step."""
        n = self.problem.n + len(self.fixed)
        factor = K.damping(n, *self.pairs, self.distance, result[1], result[2])[: len(step)]
        return step * factor[:, None]

    def closest(self, mask: np.ndarray) -> tuple:
        """The mesh vertices of the closest pair among those of ``mask``."""
        k = np.flatnonzero(mask)[np.argmin(self.distance[mask])]
        return tuple(int(pair[k]) for pair in self.pairs if pair[k] < self.problem.n)


def percentile95(values: np.ndarray) -> float:
    """``np.percentile(values, 95)`` of a 1-d array, bit for bit, from a partial sort of the two elements it
    interpolates between.

    With n values, the 95th percentile lies at the position ``(n - 1) * 0.95`` of the sorted values, between the values
    a and b at the two neighboring integer positions, at the fraction g between them. It is computed as numpy computes
    it: ``a + (b - a) * g``, or ``b - (b - a) * (1 - g)`` if g is at least 0.5.
    """
    n = len(values)
    position = (n - 1) * 0.95
    if n < 2 or np.isnan(values).any():
        return float(np.percentile(values, 95))
    lower = int(position)
    a, b = np.partition(values, (lower, lower + 1))[lower : lower + 2]
    fraction = position - lower
    difference = b - a
    return float(b - difference * (1 - fraction) if fraction >= 0.5 else a + difference * fraction)


def _limit(step: np.ndarray, longest: float) -> np.ndarray:
    """The step with every vertex displacement longer than ``longest`` shortened to that length."""
    step = np.clip(step, -1e150, 1e150)  # the square of a larger component overflows in the length
    length = np.linalg.norm(step, axis=1)
    return step * np.minimum(1.0, longest / np.maximum(length, 1e-300))[:, None]


def _reach_areas(problem: Problem, safety: _Safety, X: np.ndarray, ramp: int = 20) -> np.ndarray:
    """Move the part areas to their targets in steps. Where a step is unsafe only the vertices involved are damped.
    Parts that cannot reach their target keep the area they have reached.

    Each step asks for a fraction of the remaining area change: 1/20 at first (``ramp``), growing by 1.5 after an
    accepted step and halving after a rejected one. The steps stall when the largest error has fallen by less than
    2 % over the last 40 steps, or the fraction has become tiny. The stuck parts are then those whose area has moved,
    over these steps, by less than 2 % of the change that they still need, for example because a neighbor blocks them;
    if there are none, the part with the largest error. The target of a stuck part is set to the area it has, and the
    steps continue for the other parts. A part that has not reached its target at the end gets its target set to the
    area it reached, so the later minimization holds that area.

    The parts of a region whose target is zero (``Problem.vanishing``) have no area to reach: their target only says to
    shrink. They are moved toward it with the others, but the steps end by the errors of the other parts alone, and
    before a part is held as stuck, the vanishing parts are held at the areas they have and the steps continue for
    the others. A part without area keeps its target, as the system of equations needs a positive one.
    """
    h = problem.h
    fraction = 1.0 / ramp  # share of the remaining area change that one step asks for
    free = ~problem.vanishing  # parts whose error decides when the steps end: not vanishing and not stuck

    def error(X: np.ndarray) -> float:
        return float(np.max(np.abs(problem.part_area(X) / problem.Tp - 1)[free], initial=0.0))

    errors = [error(X)]
    areas_before: deque = deque([problem.part_area(X)], maxlen=40)  # of the last steps, to find the stuck parts
    held = not problem.vanishing.any()
    while errors[-1] > 1e-6 and len(errors) < 50 * ramp:
        # aim at a fraction of the remaining change of every part area, using the linearized area conditions
        prepared = problem.prepare(X, safety.clearance(X), safety.near())
        areas = problem.part_area(X)
        step = problem.project(X, areas + fraction * (problem.Tp - areas), prepared) - X
        accepted = False
        if np.all(np.isfinite(step)):
            step = _limit(step, 0.4 * h)
            for _ in range(8):
                result = safety.check(step)
                if result is None:
                    step = 0.5 * step
                elif result[0]:
                    step = safety.damp(step, result)
                else:
                    accepted = problem.arcs_ok(X + step)
                    break
        if accepted:
            X = X + step
            fraction = min(1.5 * fraction, 1.0)
        else:
            fraction *= 0.5
        errors.append(error(X))
        areas_before.append(problem.part_area(X))
        # stalled: the steps have become tiny or the error has stopped falling
        if fraction < 1e-4 or (len(errors) > 40 and errors[-1] > 0.98 * errors[-40]):
            areas = problem.part_area(X)
            if not held:  # first stop asking the parts that are to shrink away, which may be what holds up the steps
                problem.Tp = np.where(problem.vanishing & (areas > 0), areas, problem.Tp)
                held = True
            else:  # hold the stuck parts; each part once, so the steps end
                off = np.abs(areas / problem.Tp - 1)
                moved = np.abs(areas - areas_before[0])
                stuck = free & (off > 1e-6) & (moved < 0.02 * np.abs(problem.Tp - areas))
                if not stuck.any():
                    stuck[np.argmax(np.where(free, off, -1.0))] = True
                free &= ~stuck
                problem.Tp = np.where(stuck & (areas > 0), areas, problem.Tp)
            fraction, errors = 1.0 / ramp, [error(X)]
            areas_before.clear()
            areas_before.append(areas)
    areas = problem.part_area(X)
    problem.Tp = np.where((areas > 0) & (np.abs(areas / problem.Tp - 1) > 1e-5), areas, problem.Tp)
    return X


def _areas_held(problem: Problem, new: np.ndarray, old: np.ndarray) -> bool:
    """Whether no part is further from its target area (relative error) at ``new`` than at ``old``, up to 1e-6."""
    after = np.abs(problem.part_area(new) / problem.Tp - 1)
    before = np.abs(problem.part_area(old) / problem.Tp - 1)
    return bool(np.all(after < np.maximum(1e-6, before + 1e-6)))


def _short_arc_ends(problem: Problem, excess: np.ndarray) -> tuple:
    """The end vertices of the arc with the largest positive value of ``excess``; empty if no value is positive."""
    k = int(np.argmax(excess))
    if not excess[k] > 0:
        return ()
    ids = problem.mesh.arcs[k]
    return int(ids[0]), int(ids[-1])


def _refusing_arcs(problem: Problem, new: np.ndarray, X: np.ndarray, rise: float) -> tuple:
    """The ends of the arc that alone refused the step from ``X`` to ``new``, which raised the energy by ``rise``:
    one that the step makes shorter than ``arc_min``, or one whose barrier accounts for the rise. Empty if the step
    would be refused without any arc."""
    too_short = problem.arc_min - problem.arc_lengths(new)
    if np.any(too_short > 0):
        return _short_arc_ends(problem, too_short)
    barrier = problem.barrier(new) - problem.barrier(X)
    return _short_arc_ends(problem, barrier) if 0 <= rise < np.sum(barrier) else ()


def solve(
    problem: Problem,
    max_iterations: int = 2000,
    window: int = 30,
    energy_tol: float = 2e-3,
    move_tol: float = 0.1,
    refresh: int = 5,
) -> Solution:
    """Minimize the energy of a problem.

    Stops when over ``window`` accepted steps the energy decreased by less than ``energy_tol`` of the total
    decrease, or 95 % of the vertices moved less than ``move_tol`` spacings, or the iteration limit is reached.

    The movement test compares the positions with those at the last checkpoint, one every ``window`` accepted steps.
    The factorization is recomputed every ``refresh`` iterations and reused in between.
    """
    h = problem.h
    safety = _Safety(problem)
    # phase 1: move the part areas to their targets; phase 2 (the loop below) lowers the energy with areas held
    X = _reach_areas(problem, safety, problem.mesh.X.copy())
    step_size = 0.1  # in mesh spacings; adapted by the line search
    energy, gradient = problem.energy(X)
    history = [energy]
    prepared: tuple | None = None
    checkpoint: np.ndarray | None = None
    it = 0
    refused: tuple = ()  # vertices of the feature that refused the last rejected step
    while it < max_iterations and step_size > 1e-4:
        it += 1
        clearance = safety.clearance(X)  # distance of each vertex to the nearest other boundary
        # the factorization of the constraint system is expensive and changes slowly: refresh it every few steps
        if prepared is None or it % refresh == 1:
            prepared = problem.prepare(X, clearance, safety.near())
        # steepest descent direction in the smoothing metric with the areas held to first order
        direction = -problem.tangent(gradient, prepared)
        # most vertices move about step_size * h; the few with much larger directions are clamped
        alpha = step_size * h / max(percentile95(np.linalg.norm(direction, axis=1)), 1e-300)
        step = _limit(alpha * direction, 0.4 * h)
        new = None  # accepted new positions
        unsafe: np.ndarray | None = None  # pairs that the undamped step would bring to cross
        # find a step that keeps the boundaries apart: damp the vertices of unsafe pairs and test again
        for attempt in range(6):
            result = safety.check(step)  # cheap test first: project only a step that passes it
            if attempt == 0 and result is not None and result[0]:
                unsafe = result[1]
            if result is not None and result[0] == 0:
                candidate = problem.project(X + step, problem.Tp, prepared)
                result = safety.check(candidate - X)
                if result is not None and result[0] == 0:
                    new = candidate
            if new is not None or result is None:
                break
            step = safety.damp(step, result)
        # accept only if the energy fell, the polygons and arcs are valid, and no area got further from its target
        refused = safety.closest(unsafe) if unsafe is not None else ()
        if new is not None:
            new_energy, new_gradient = problem.energy(new)
            if not (
                np.isfinite(new_energy)
                and new_energy < energy
                and problem.arcs_ok(new)
                and _areas_held(problem, new, X)
            ):
                refused = refused or _refusing_arcs(problem, new, X, new_energy - energy)
                new = None
        if new is None:  # no acceptable step: try a smaller one
            step_size *= 0.5
            continue
        X, energy, gradient = new, new_energy, new_gradient
        if problem.refine_coast(X):  # coast edges have grown: measure them at more points from here on
            energy, gradient = problem.energy(X)
        step_size = min(step_size * 1.2, 0.45)  # a successful step: try a larger one next time
        history.append(energy)
        k = len(history)
        # stop test 1: almost no vertex has moved since the last checkpoint
        if (k - 1) % window == 0:
            if checkpoint is not None and percentile95(np.linalg.norm(X - checkpoint, axis=1)) < move_tol * h:
                break
            checkpoint = X.copy()
        # stop test 2: the energy has stopped falling
        if k > window and history[-window] - energy < energy_tol * (history[0] - energy):
            break
    # stalled: the step size collapsed before the stop tests could apply, and a feature refused the last step
    blocked = refused if step_size <= 1e-4 and len(history) <= window else ()
    return Solution(X, it, blocked)

"""Minimization on a fixed mesh: move the areas to their targets, then descend with the areas held."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import _kernels as K
from .problem import Problem


@dataclass
class Solution:
    X: np.ndarray
    iterations: int
    releases: list = field(default_factory=list)  # arcs that reached their release length


class _Safety:
    """Step test that keeps the mesh free of crossings: two features at distance d may not move by d or more
    relative to each other, which still lets thin parts slide."""

    def __init__(self, problem: Problem):
        self.problem = problem
        self.radius = 2.0 * problem.h
        self.reference: np.ndarray | None = None
        self.pairs: tuple = ()
        self.distance: np.ndarray = np.empty(0)

    def clearance(self, X: np.ndarray) -> np.ndarray:
        """Distance of each vertex to the nearest other feature, capped at the spacing."""
        h = self.problem.h
        if self.reference is None or K.max_norm(X - self.reference) > 0.5 * (self.radius - h):
            self.pairs = self.problem.near_pairs(X, self.radius)
            self.reference = X.copy()
        clearance, self.distance = K.clearance(X, *self.pairs, h)
        return clearance

    def check(self, step: np.ndarray) -> tuple | None:
        """None if the step is too long to be tested, else (number of unsafe pairs, mask, relative displacement).
        Refers to the positions of the last call of :meth:`clearance`."""
        if not K.max_norm(step) < 0.45 * self.problem.h:
            return None
        return K.unsafe(step, *self.pairs, self.distance)

    def damp(self, step: np.ndarray, result: tuple) -> np.ndarray:
        factor = K.damping(self.problem.n, *self.pairs, self.distance, result[1], result[2])
        return step * factor[:, None]


def _limit(step: np.ndarray, longest: float) -> np.ndarray:
    length = np.linalg.norm(step, axis=1)
    return step * np.minimum(1.0, longest / np.maximum(length, 1e-300))[:, None]


def _reach_areas(problem: Problem, safety: _Safety, X: np.ndarray, ramp: int = 20) -> np.ndarray:
    """Move the part areas to their targets in steps. Where a step is unsafe only the vertices involved are damped.
    Parts that cannot reach their target keep the area they have reached."""
    h = problem.h
    fraction = 1.0 / ramp
    errors = [np.max(np.abs(problem.part_area(X) / problem.Tp - 1))]
    while errors[-1] > 1e-6 and len(errors) < 50 * ramp:
        prepared = problem.prepare(X, safety.clearance(X))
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
        errors.append(np.max(np.abs(problem.part_area(X) / problem.Tp - 1)))
        if fraction < 1e-4 or (len(errors) > 40 and errors[-1] > 0.98 * errors[-40]):
            break
    areas = problem.part_area(X)
    problem.Tp = np.where(np.abs(areas / problem.Tp - 1) > 1e-5, areas, problem.Tp)
    return X


def _areas_held(problem: Problem, new: np.ndarray, old: np.ndarray) -> bool:
    after = np.abs(problem.part_area(new) / problem.Tp - 1)
    before = np.abs(problem.part_area(old) / problem.Tp - 1)
    return bool(np.all(after < np.maximum(1e-6, before + 1e-6)))


def solve(
    problem: Problem,
    max_iterations: int = 600,
    window: int = 30,
    energy_tol: float = 2e-3,
    move_tol: float = 0.1,
    refresh: int = 5,
) -> Solution:
    """Minimize the energy of a problem.

    Stops when over ``window`` accepted steps the energy decreased by less than ``energy_tol`` of the total
    decrease, or 95 % of the vertices moved less than ``move_tol`` spacings, or the iteration limit is reached; and
    as soon as a releasable border is shorter than its release length.
    """
    h = problem.h
    safety = _Safety(problem)
    X = _reach_areas(problem, safety, problem.mesh.X.copy())
    step_size = 0.1
    energy, gradient = problem.energy(X)
    history = [energy]
    prepared: tuple | None = None
    checkpoint: tuple | None = None
    it = 0
    while it < max_iterations and step_size > 1e-4:
        it += 1
        clearance = safety.clearance(X)
        if prepared is None or it % refresh == 1:
            prepared = problem.prepare(X, clearance)
        direction = -problem.tangent(gradient, prepared)
        # most vertices move about step_size * h; the few with much larger directions are clamped
        alpha = step_size * h / max(np.percentile(np.linalg.norm(direction, axis=1), 95), 1e-300)
        step = _limit(alpha * direction, 0.4 * h)
        new = None
        for _ in range(6):
            result = safety.check(step)  # cheap test first: project only a step that passes it
            if result is not None and result[0] == 0:
                candidate = problem.project(X + step, problem.Tp, prepared)
                result = safety.check(candidate - X)
                if result is not None and result[0] == 0:
                    new = candidate
            if new is not None or result is None:
                break
            step = safety.damp(step, result)
        if new is not None:
            new_energy, new_gradient = problem.energy(new)
            if not (
                np.isfinite(new_energy)
                and new_energy < energy
                and problem.arcs_ok(new)
                and _areas_held(problem, new, X)
            ):
                new = None
        if new is None:
            step_size *= 0.5
            continue
        X, energy, gradient = new, new_energy, new_gradient
        step_size = min(step_size * 1.2, 0.45)
        history.append(energy)
        lengths = problem.arc_lengths(X)
        releases = np.where(problem.releasable & (lengths < problem.release_length) & (lengths < 0.5 * problem.L0))[0]
        if len(releases):
            return Solution(X, it, list(releases))
        k = len(history)
        if (k - 1) % window == 0:
            if checkpoint is not None and np.percentile(np.linalg.norm(X - checkpoint[0], axis=1), 95) < move_tol * h:
                # keep going while a releasable border is still shrinking toward its release length
                shrinking = problem.releasable & (lengths < 4 * problem.release_length)
                shrinking &= checkpoint[1] - lengths > 0.05 * problem.release_length
                if not shrinking.any():
                    break
            checkpoint = (X.copy(), lengths)
        if k > window and history[-window] - energy < energy_tol * (history[0] - energy):
            break
    return Solution(X, it)

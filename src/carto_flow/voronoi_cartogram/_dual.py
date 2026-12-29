"""Ascent on the concave dual function of the area-fitting problem of a Voronoi cartogram.

The offsets of the cells (one number per generator) that give each cell its target area maximize a concave function
whose gradient is the target minus the area of each cell and whose negated Hessian is a graph Laplacian, with the
length of the boundary shared by two cells as weight. The flat power diagram and the cells on the sphere differ in how
areas and boundary lengths are measured and in how an offset is moved; the damped Newton steps and the ascent loop
are the same and live here.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.sparse import identity as sparse_identity
from scipy.sparse import issparse
from scipy.sparse.linalg import splu


def damped_solve(hessian: Any, residual: np.ndarray, damping: float) -> np.ndarray:
    """The Levenberg-Marquardt direction ``(H + damping * h I) step = residual``, with zero mean.

    *hessian* is the negated Hessian of the dual (dense or sparse) and ``h`` the median of its positive diagonal
    entries. A cell without a boundary on the land has no diagonal entry, so the damping alone sets its step. The
    Laplacian is singular (a common shift of the offsets changes nothing); the tiny ridge selects one solution.
    """
    n = len(residual)
    diagonal = hessian.diagonal() if issparse(hessian) else np.diag(hessian)
    typical = float(np.median(diagonal[diagonal > 0.0])) if (diagonal > 0.0).any() else 1.0
    shift = (1e-12 + damping) * typical
    if issparse(hessian):
        # the matrix is symmetric positive definite: no pivoting, and an ordering for a symmetric pattern
        factor = splu(
            (hessian + shift * sparse_identity(n)).tocsc(),
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        )
        step = factor.solve(residual - residual.mean())
    else:
        step = np.linalg.solve(hessian + shift * np.eye(n), residual - residual.mean())
    return step - step.mean()


def _closer(target: np.ndarray, before: np.ndarray, after: np.ndarray, t: float) -> bool:
    """Whether a fraction *t* of a Newton step reduced the area residual, without emptying another cell, by at least
    half of what the linear model predicts."""
    if np.count_nonzero(after <= 0.0) > np.count_nonzero(before <= 0.0):
        return False
    return bool(np.linalg.norm(target - after) <= (1.0 - 0.5 * t) * np.linalg.norm(target - before))


def ascend(
    w: np.ndarray,
    state: Any,
    *,
    iterations: int,
    direction: Callable[[Any, float], np.ndarray],
    trial: Callable[[np.ndarray, np.ndarray, float], tuple[np.ndarray, Any]],
    target: np.ndarray,
    areas: Callable[[Any], np.ndarray],
    done: Callable[[np.ndarray, Any], bool],
    after: Callable[[np.ndarray, Any, np.ndarray, Any], tuple[np.ndarray, Any]] = lambda w0, s0, w1, s1: (w1, s1),
    tries: int = 10,
    halvings: int = 0,
    admissible: Callable[[Any, Any], bool] = lambda s0, s1: True,
    smaller_residual: bool = False,
) -> tuple[np.ndarray, Any, bool]:
    """Levenberg-Marquardt ascent from *w*; returns the offsets, their state and whether *done* said so.

    *state* is whatever the geometry computes at an offset (areas, derivative). Each iteration takes the
    ``direction(state, damping)``, moves a fraction ``t`` of it (1, then halved up to *halvings* times) with
    ``trial(w, step, t)`` to a new ``(w, state)``, *areas* giving the areas of a state, and keeps it if the gradient of the dual, ``target - areas(state_new)``, still points along the step; if no
    fraction is accepted the damping grows tenfold, up to *tries* times, and the ascent ends if none is. The damping
    starts at 1e-6, shrinks by 0.3 after a full step and is not reset. ``after`` may move the accepted offsets
    further. A step to a state for which ``admissible(state, state_new)`` is false is not accepted. With
    ``smaller_residual`` a step is also accepted if it reduces the norm of the gradient enough: close to the solution a
    full Newton step ends at a gradient that is orders of magnitude smaller but of either sign, which the first test
    rejects half of the time. ``done(w, state)`` is asked at the start of every iteration and at the end.
    """
    damping = 1e-6
    for _ in range(iterations):
        if done(w, state):
            return w, state, True
        accepted = None
        for _ in range(tries):
            step = direction(state, damping)
            t = 1.0
            while accepted is None and t > 0.5**halvings * 0.99:
                w_new, state_new = trial(w, step, t)
                if admissible(state, state_new) and (
                    # F is larger at the end of the step if the gradient there still points along it
                    (target - areas(state_new)) @ (w_new - w) >= 0.0
                    or (smaller_residual and _closer(target, areas(state), areas(state_new), t))
                ):
                    accepted = (t, w_new, state_new)
                else:
                    t *= 0.5
            if accepted is not None:
                break
            damping *= 10.0
        if accepted is None:
            break
        t, w_new, state_new = accepted
        w, state = after(w, state, w_new, state_new)
        damping = damping * 0.3 if t == 1.0 else damping
    return w, state, done(w, state)

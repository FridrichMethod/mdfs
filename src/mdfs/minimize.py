"""Energy minimization to relax a structure before dynamics.

A freshly-protonated (e.g. AlphaFold) structure typically has small steric
clashes; running dynamics directly can be unstable. Minimizing first removes
those clashes. Two methods are provided: a robust capped steepest descent and
L-BFGS via :func:`scipy.optimize.minimize`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax import grad, jit, value_and_grad
from scipy.optimize import minimize as scipy_minimize

from mdfs.constants import EPS as _EPS
from mdfs.types import EnergyFn

logger = logging.getLogger(__name__)

# Per-atom force (kJ/mol/nm) that no relaxed structure keeps: float32 round-off leaves up
# to about 25 on poly_A, unresolved overlaps leave 1e5 or more.
_LBFGS_FORCE_TOL = 100.0


@dataclass(frozen=True)
class MinimizationResult:
    """Outcome of an energy minimization."""

    positions: jax.Array  # (N, 3) minimized positions, nm
    energy: float  # final potential energy, kJ/mol
    initial_energy: float  # potential energy before minimization, kJ/mol
    n_steps: int  # iterations actually performed
    converged: bool  # whether the minimizer met its convergence criterion


def steepest_descent(
    energy_fn: EnergyFn,
    R0: jax.Array,
    n_steps: int = 500,
    learning_rate: float = 1e-6,
    max_step: float = 0.002,
    eps: float = _EPS,
    force_tol: float = 10.0,
) -> MinimizationResult:
    """Steepest descent with a per-atom displacement cap (``max_step`` nm).

    Robust from clashy starts: the cap prevents a single large force from
    exploding the geometry. A fixed step is only stable while ``learning_rate`` is below
    ``2 / lambda_max``, ``lambda_max`` being the largest curvature (Hessian eigenvalue):
    about 1.3e-6 nm^2 mol/kJ for poly_A, just above the default. Soft modes relax
    slowly at that rate, so for deeper minimization prefer :func:`minimize_energy` (L-BFGS).

    Always takes ``n_steps`` steps, then sets ``converged`` if the largest per-atom force
    is below ``force_tol`` (kJ/mol/nm); a few hundred steps rarely get a protein there.
    """
    force_fn = grad(energy_fn)
    e0 = float(energy_fn(R0))

    @jit
    def step(R: jax.Array) -> jax.Array:
        g = force_fn(R)
        disp = -learning_rate * g
        norms = jnp.linalg.norm(disp, axis=1, keepdims=True)
        scale = jnp.minimum(1.0, max_step / (norms + eps))
        return R + disp * scale

    R = R0
    for _ in range(n_steps):
        R = step(R)
    max_force = float(jnp.max(jnp.linalg.norm(force_fn(R), axis=1)))
    return MinimizationResult(
        positions=R,
        energy=float(energy_fn(R)),
        initial_energy=e0,
        n_steps=n_steps,
        converged=max_force < force_tol,
    )


def minimize_energy(
    energy_fn: EnergyFn,
    R0: jax.Array,
    max_iter: int = 5000,
) -> MinimizationResult:
    """Minimize with L-BFGS (:func:`scipy.optimize.minimize`, ``method="L-BFGS-B"``).

    The optimizer runs in Python on the flattened float64 coordinates and calls the
    jitted energy and gradient, which keep the dtype of ``R0``. It stops at convergence,
    so ``max_iter`` is only an upper bound (poly_A takes about 2000 iterations).

    The optimizer stops once the energy changes by a negligible fraction. Overlapping atoms
    make the energy so large that this can happen far from a minimum, so ``converged`` also
    requires all per-atom forces to be below 100 kJ/mol/nm; if they are not, run
    :func:`steepest_descent` first. In float32, round-off can end the search just short of
    the minimum, sometimes reported as not converged; use float64 for a tight minimum.
    """
    shape, dtype = R0.shape, jnp.result_type(R0)
    e0 = float(energy_fn(R0))
    energy_and_grad = jit(value_and_grad(energy_fn))

    def objective(x: np.ndarray) -> tuple[float, np.ndarray]:
        energy, gradient = energy_and_grad(jnp.asarray(x.reshape(shape), dtype=dtype))
        return float(energy), np.asarray(gradient, dtype=np.float64).ravel()

    res = scipy_minimize(
        objective,
        np.asarray(R0, dtype=np.float64).ravel(),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": max_iter},
    )
    max_force = float(np.linalg.norm(res.jac.reshape(shape), axis=1).max())
    converged = bool(res.success) and max_force < _LBFGS_FORCE_TOL
    if not converged:
        logger.warning(
            "L-BFGS minimization did not converge (%s; largest force %.3g kJ/mol/nm); "
            "returning the last iterate.",
            res.message,
            max_force,
        )
    return MinimizationResult(
        positions=jnp.asarray(res.x.reshape(shape), dtype=dtype),
        energy=float(res.fun),
        initial_energy=e0,
        n_steps=int(res.nit),
        converged=converged,
    )

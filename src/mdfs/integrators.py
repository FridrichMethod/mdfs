"""Time integrators (velocity-Verlet for NVE, BAOAB Langevin for NVT).

Forces are obtained by automatic differentiation of a pure energy function
``energy_fn(R) -> scalar`` (periodic boundary conditions, if any, are baked into
that closure; positions themselves are never wrapped). This keeps integrators
independent of how the energy/neighbor list is constructed.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import grad, jit

from mdfs.constants import BOLTZMANN_KJ_PER_MOL_K
from mdfs.constraints import (
    ConstraintSet,
    apply_position_constraint,
    apply_velocity_constraint,
)
from mdfs.types import EnergyFn, ShiftFn


class State(NamedTuple):
    """Dynamical state of the system."""

    R: jax.Array  # (N, 3) positions, nm
    V: jax.Array  # (N, 3) velocities, nm/ps
    box: jax.Array  # (3,) orthorhombic side lengths, nm (zeros for vacuum)
    t: float | jax.Array  # time, ps (a traced scalar inside jit)


def _as_col(mass: jax.Array | float, like: jax.Array) -> jax.Array:
    """Broadcast a scalar or ``(N,)`` mass to a ``(N, 1)`` column matching ``like``."""
    if jnp.ndim(mass) == 0:
        return jnp.full((like.shape[0], 1), mass)
    mass = jnp.asarray(mass)
    return mass[:, None] if mass.ndim == 1 else mass


def kinetic_energy(V: jax.Array, mass: jax.Array | float) -> jax.Array:
    """Kinetic energy ``0.5 * sum(m * v**2)`` in kJ/mol."""
    m = _as_col(mass, V)
    return 0.5 * jnp.sum(m * V * V)


def temperature(
    V: jax.Array,
    mass: jax.Array | float,
    kB: float = BOLTZMANN_KJ_PER_MOL_K,
    n_dof: int | None = None,
) -> jax.Array:
    """Instantaneous temperature ``2 * KE / (n_dof * kB)`` in kelvin.

    ``n_dof`` defaults to ``3 * N`` (no constraints, no COM removal).
    """
    if n_dof is None:
        n_dof = 3 * V.shape[0]
    return 2.0 * kinetic_energy(V, mass) / (n_dof * kB)


def _check_constraint_masses(mass: jax.Array | float, constraints: ConstraintSet) -> None:
    """Raise ``ValueError`` if ``constraints`` was built for masses other than ``mass``.

    A mismatch breaks momentum and energy conservation while bond lengths still look right.
    """
    inputs = (mass, constraints.pairs, constraints.w_a, constraints.w_b)
    if any(isinstance(x, jax.core.Tracer) for x in inputs):
        return  # no concrete values to compare, e.g. when differentiating through mass
    pairs = np.asarray(constraints.pairs)
    m = np.asarray(mass, dtype=np.float64)
    m_pair = np.full(pairs.shape, m.item()) if m.size == 1 else m.reshape(-1)[pairs]
    w_pair = np.column_stack([constraints.w_a, constraints.w_b])
    if not np.allclose(1.0 / m_pair, w_pair, rtol=1e-4, atol=0.0):
        raise ValueError(
            "constraints was built with different masses than the integrator's mass; "
            "pass the integration masses (after any HMR) to make_constraint_set or "
            "setup_hbond_constraints."
        )


def velocity_verlet(
    energy_fn: EnergyFn,
    shift_fn: ShiftFn,
    dt: float,
    mass: jax.Array | float,
    constraints: ConstraintSet | None = None,
) -> Callable[[State], State]:
    """Velocity-Verlet (NVE) stepper. Returns ``step(state) -> state``.

    With ``constraints``, this is RATTLE: positions are projected onto the
    constraint manifold after the drift and velocities after the final kick.

    Raises:
        ValueError: if ``constraints`` was built with masses other than ``mass``.
    """
    if constraints is not None:
        _check_constraint_masses(mass, constraints)
    force_fn = grad(energy_fn)

    @jit
    def step(state: State) -> State:
        R, V, box, t = state
        m = _as_col(mass, R)
        F = -force_fn(R)  # same as the last step's f_new; recomputed so State stays minimal
        v_half = V + 0.5 * dt * F / m
        r_unc = shift_fn(R, v_half * dt)
        if constraints is None:
            r_new = r_unc
        else:
            r_new = apply_position_constraint(R, r_unc, constraints)
            v_half = v_half + (r_new - r_unc) / dt  # RATTLE position-correction velocity
        f_new = -force_fn(r_new)
        v_new = v_half + 0.5 * dt * f_new / m
        if constraints is not None:
            v_new = apply_velocity_constraint(r_new, v_new, constraints)
        return State(r_new, v_new, box, t + dt)

    return step


@dataclass(frozen=True)
class LangevinParams:
    """Langevin thermostat parameters."""

    gamma: float  # friction, 1/ps
    temperature: float  # target temperature, K
    kB: float = BOLTZMANN_KJ_PER_MOL_K


def langevin_baoab(
    energy_fn: EnergyFn,
    shift_fn: ShiftFn,
    dt: float,
    mass: jax.Array | float,
    params: LangevinParams,
    constraints: ConstraintSet | None = None,
) -> Callable[[State, jax.Array], tuple[State, jax.Array]]:
    """BAOAB Langevin (NVT) stepper. Returns ``step(state, key) -> (state, key)``.

    The O step is the exact Ornstein-Uhlenbeck velocity update
    ``V <- c V + sqrt((1 - c^2) kT / m) xi`` with ``c = exp(-gamma dt)``. With
    ``constraints`` this is constrained (g-)BAOAB: positions are projected after
    each half-drift and velocities after each velocity update.

    Positions are sampled accurately at the usual timesteps, but the kinetic temperature
    of the returned velocities reads low, by a fraction of about ``(w dt)^2 / 4`` for a
    mode of angular frequency ``w``. Do not raise ``params.temperature`` to compensate.

    Raises:
        ValueError: if ``constraints`` was built with masses other than ``mass``.
    """
    if constraints is not None:
        _check_constraint_masses(mass, constraints)
    force_fn = grad(energy_fn)
    gamma, temp, kB = params.gamma, params.temperature, params.kB
    c = jnp.exp(-gamma * dt)
    half = 0.5 * dt

    def drift(r: jax.Array, v: jax.Array) -> tuple[jax.Array, jax.Array]:
        r_unc = shift_fn(r, half * v)
        if constraints is None:
            return r_unc, v
        r_new = apply_position_constraint(r, r_unc, constraints)
        return r_new, v + (r_new - r_unc) / half  # RATTLE position-correction velocity

    def vconstrain(r: jax.Array, v: jax.Array) -> jax.Array:
        return v if constraints is None else apply_velocity_constraint(r, v, constraints)

    @jit
    def step(state: State, key: jax.Array) -> tuple[State, jax.Array]:
        R, V, box, t = state
        m = _as_col(mass, R)
        sigma = jnp.sqrt((1.0 - c * c) * kB * temp / m)

        # The first B repeats the last step's final force; recomputed so State stays minimal.
        V = vconstrain(R, V + half * -force_fn(R) / m)  # B
        R, V = drift(R, V)  # A
        key, sub = jax.random.split(key)  # O
        V = vconstrain(R, c * V + sigma * jax.random.normal(sub, V.shape))
        R, V = drift(R, V)  # A
        V = vconstrain(R, V + half * -force_fn(R) / m)  # B
        return State(R, V, box, t + dt), key

    return step


def maxwell_boltzmann_velocities(
    key: jax.Array,
    mass: jax.Array | float,
    temperature: float,
    n_atoms: int,
    kB: float = BOLTZMANN_KJ_PER_MOL_K,
    constraints: ConstraintSet | None = None,
    positions: jax.Array | None = None,
) -> jax.Array:
    """Sample ``(N, 3)`` velocities from the Maxwell-Boltzmann distribution at ``temperature``.

    For a constrained run, pass ``constraints`` and ``positions`` so the along-bond
    components (which the constraints forbid) are projected out; otherwise the raw
    sample carries ~kT in each of the K constraint directions and the initial
    temperature (reported with ``3N - K`` dof) is overstated.

    The sample keeps a small net momentum, consistent with ``3N`` degrees of freedom.
    In a long NVE run it carries the molecule far from the origin, where float32
    coordinates are coarse; remove it first with ``V -= (m * V).sum(0) / m.sum()``,
    ``m`` being the ``(N, 1)`` masses, and count 3 fewer degrees of freedom.

    Raises:
        ValueError: if ``constraints`` is given without ``positions``.
    """
    m = jnp.broadcast_to(_as_col(mass, jnp.zeros((n_atoms, 1))), (n_atoms, 1))
    v = jax.random.normal(key, (n_atoms, 3)) * jnp.sqrt(kB * temperature / m)
    if constraints is not None:
        if positions is None:
            raise ValueError("constraints also needs positions, to project out bond velocities")
        v = apply_velocity_constraint(positions, v, constraints)
    return v

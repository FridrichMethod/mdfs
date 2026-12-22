"""High-level simulation drivers (NVE and Langevin NVT).

These wire together a periodic/free :mod:`mdfs.space`, the total energy from
:mod:`mdfs.energy`, and an integrator from :mod:`mdfs.integrators`, returning an
initial :class:`~mdfs.integrators.State` and a JIT-compiled stepper.

Nonbonded forces default to the dense ``(N, N)`` path (``NonbondedSet.pairs is
None``), which suits the small systems mdfs targets. A pair list can be passed
instead, but it is fixed when the stepper is built and :func:`run` never updates it;
see :func:`mdfs.partition.neighbor_list` for how long it stays valid.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mdfs.constants import BOLTZMANN_KJ_PER_MOL_K
from mdfs.constraints import ConstraintSet
from mdfs.energy import BondedSet, NonbondedSet, total_energy_fn
from mdfs.integrators import (
    LangevinParams,
    State,
    langevin_baoab,
    velocity_verlet,
)
from mdfs.space import free as space_free
from mdfs.space import periodic as space_periodic
from mdfs.types import DisplacementFn, ShiftFn

logger = logging.getLogger(__name__)


def _build_space(box: jax.Array | None) -> tuple[DisplacementFn, ShiftFn, jax.Array]:
    if box is None:
        displacement_fn, shift_fn = space_free()
        return displacement_fn, shift_fn, jnp.zeros((3,))
    sim_box = jnp.asarray(box)
    displacement_fn, shift_fn = space_periodic(sim_box)
    return displacement_fn, shift_fn, sim_box


def _check_cutoffs(box: jax.Array, nonbonded: NonbondedSet) -> None:
    """Check that pair forces vanish by ``min(box) / 2``, where the nearest image changes."""
    dsf = nonbonded.dsf
    cutoffs = {"r_cut_lj": nonbonded.r_cut_lj, "dsf.r_cut": None if dsf is None else dsf.r_cut}
    missing = [name for name, r_cut in cutoffs.items() if r_cut is None]
    if missing:
        logger.warning(
            "Periodic box without %s: LJ or Coulomb forces without a cutoff jump at half the box "
            "length, so they must be zero or the system smaller than that.",
            " and ".join(missing),
        )
    for name, r_cut in cutoffs.items():
        # A traced box or r_cut (e.g. a gradient with respect to it) has no concrete value.
        if r_cut is None or isinstance(box, jax.core.Tracer) or isinstance(r_cut, jax.core.Tracer):
            continue
        # The tolerance admits r_cut == min(box) / 2 with a box rounded to float32.
        if float(r_cut) > 0.5 * float(np.asarray(box).min()) * (1 + 1e-6):
            raise ValueError(f"{name}={r_cut} nm exceeds half the shortest box length of {box} nm.")


def make_energy_fn(
    box: jax.Array | None,
    bonded: BondedSet,
    nonbonded: NonbondedSet,
) -> tuple[Callable[[jax.Array], jax.Array], ShiftFn, jax.Array]:
    """Return ``(energy_fn(R), shift_fn, sim_box)`` for the given parameters/box.

    Each call compiles a new ``energy_fn``. To rebuild it with changing parameters, e.g.
    while fitting them, put ``jax.jit`` around the whole loss function.

    Raises:
        ValueError: If a cutoff exceeds half the shortest box length, where the
            minimum-image convention breaks down.
    """
    displacement_fn, shift_fn, sim_box = _build_space(box)
    if box is not None:
        _check_cutoffs(box, nonbonded)  # not sim_box, which is always traced under jit
    # Reporters call this between steps; without jit it would run op by op, slowly on GPU.
    energy_fn = jax.jit(total_energy_fn(displacement_fn, bonded, nonbonded))
    return energy_fn, shift_fn, sim_box


def simulate_nve(
    R0: jax.Array,
    V0: jax.Array,
    box: jax.Array | None,
    bonded: BondedSet,
    nonbonded: NonbondedSet,
    dt: float,
    mass: jax.Array | float,
    constraints: ConstraintSet | None = None,
) -> tuple[State, Callable[[State], State]]:
    """Build ``(state, step_fn)`` for an NVE (velocity-Verlet / RATTLE) simulation.

    Pass ``constraints`` (and a ``bonded`` set with those bonds removed, e.g. via
    :func:`mdfs.setup_hbond_constraints`) to constrain bonds for a larger timestep.
    """
    energy_fn, shift_fn, sim_box = make_energy_fn(box, bonded, nonbonded)
    step_fn = velocity_verlet(energy_fn, shift_fn, dt, mass, constraints=constraints)
    return State(R=R0, V=V0, box=sim_box, t=0.0), step_fn


def simulate_langevin(
    R0: jax.Array,
    V0: jax.Array,
    box: jax.Array | None,
    bonded: BondedSet,
    nonbonded: NonbondedSet,
    dt: float,
    mass: jax.Array | float,
    gamma: float,
    temperature: float,
    kB: float = BOLTZMANN_KJ_PER_MOL_K,
    constraints: ConstraintSet | None = None,
) -> tuple[State, Callable[[State, jax.Array], tuple[State, jax.Array]]]:
    """Build ``(state, step_fn)`` for a Langevin (BAOAB, NVT) simulation.

    Pass ``constraints`` (with a matching reduced ``bonded`` set) to constrain
    bonds for a larger timestep; see :func:`mdfs.setup_hbond_constraints`.
    """
    energy_fn, shift_fn, sim_box = make_energy_fn(box, bonded, nonbonded)
    params = LangevinParams(gamma=gamma, temperature=temperature, kB=kB)
    step_fn = langevin_baoab(energy_fn, shift_fn, dt, mass, params, constraints=constraints)
    return State(R=R0, V=V0, box=sim_box, t=0.0), step_fn


def run(
    step_fn: Callable[..., Any],
    state: State,
    n_steps: int,
    *,
    key: jax.Array | None = None,
    report_interval: int = 0,
    callback: Callable[[int, State], None] | None = None,
) -> State:
    """Step a simulation ``n_steps`` times.

    For NVE leave ``key=None`` (``step_fn(state) -> state``); for Langevin pass a
    PRNG ``key`` (``step_fn(state, key) -> (state, key)``). When ``report_interval``
    and ``callback`` are set, the callback is invoked as ``callback(step, state)``;
    ``step`` counts from 1 in every call.

    The advanced key is not returned, so split off a new ``key`` for each call
    (``key, sub = jax.random.split(key)``). Reusing one replays the same noise, and
    the sampled temperature is then wrong.
    """
    for step in range(n_steps):
        if key is None:
            state = step_fn(state)
        else:
            state, key = step_fn(state, key)
        if report_interval and callback and (step + 1) % report_interval == 0:
            callback(step + 1, state)
    return state

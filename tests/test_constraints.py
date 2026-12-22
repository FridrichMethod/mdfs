"""Tests for LINCS bond constraints and constrained integrators."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mdfs
from mdfs import constraints as C


@pytest.fixture(scope="module")
def constrained(poly_a_params):
    """poly_A with H-bond constraints + minimized, constraint-satisfying positions."""
    sp = poly_a_params
    nb = mdfs.to_nonbonded_set(sp)
    # Minimize with the full bonded energy so X-H bonds sit at r0 (unrestrained
    # hydrogens would otherwise drift and break the LINCS projection).
    bonded_full = mdfs.to_bonded_set(sp)
    full_energy_fn, _, _ = mdfs.make_energy_fn(None, bonded_full, nb)
    R0 = mdfs.minimize_energy(full_energy_fn, jnp.asarray(sp.positions), max_iter=300).positions
    cset, bonded = C.setup_hbond_constraints(
        sp.bonds, sp.bond_r0, sp.masses, bonded_full, sp.n_atoms
    )
    energy_fn, _, _ = mdfs.make_energy_fn(None, bonded, nb)
    R0 = C.apply_position_constraint(R0, R0, cset)
    return sp, cset, bonded, nb, energy_fn, R0


def _bond_lengths(R, pairs):
    R = np.asarray(R)
    p = np.asarray(pairs)
    return np.linalg.norm(R[p[:, 0]] - R[p[:, 1]], axis=1)


def _toy_trimer():
    """A bent H-C-H: ``(mass, R0, cset)`` with two 0.109 nm constraints sharing the carbon."""
    mass = np.array([12.0, 1.0, 1.0])
    d = 0.109
    R0 = d * jnp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-0.28, 0.96, 0.0]])
    # Mixed atom order, so the sign of the LINCS coupling matters.
    cset = C.make_constraint_set(np.array([[0, 1], [2, 0]]), np.array([d, d]), mass, 3)
    return mass, R0, cset


def _make_stepper(integrator, energy_fn, dt, mass, cset):
    """A constrained ``(state, key) -> (state, key)`` stepper without thermostat noise."""
    _, shift = mdfs.free()
    if integrator == "baoab":
        params = mdfs.LangevinParams(gamma=0.0, temperature=300.0)
        return mdfs.langevin_baoab(energy_fn, shift, dt, mass, params, constraints=cset)
    step = mdfs.velocity_verlet(energy_fn, shift, dt, mass, constraints=cset)
    return lambda state, key: (step(state), key)


def test_selection_and_dof(poly_a_params):
    sp = poly_a_params
    pairs, lengths = C.select_hbond_constraints(sp.bonds, sp.bond_r0, sp.masses)
    assert pairs.shape[0] == 52  # H-bonds in protonated poly_A
    assert lengths.shape == (52,)
    cset = C.make_constraint_set(pairs, lengths, sp.masses, sp.n_atoms)
    assert C.constrained_dof(cset) == 3 * sp.n_atoms - 52


def test_remove_constrained_bonds(poly_a_params):
    sp = poly_a_params
    bonded = mdfs.to_bonded_set(sp)
    pairs, _ = C.select_hbond_constraints(sp.bonds, sp.bond_r0, sp.masses)
    reduced = C.remove_constrained_bonds(bonded, pairs)
    assert reduced.bonds.shape[0] == bonded.bonds.shape[0] - pairs.shape[0]
    heavy = (sp.masses[sp.bonds] > 2.5).all(axis=1)
    assert np.array_equal(reduced.k_r, sp.bond_k[heavy])
    assert np.array_equal(reduced.r0, sp.bond_r0[heavy])


def test_hmr_constraints_need_pre_hmr_selection_masses(poly_a_params):
    # Regression: HMR inflates H mass above the selection threshold, so selecting with
    # the integration (HMR) masses finds ZERO constraints; pre-HMR selection_masses fixes it.
    sp = poly_a_params
    bonded = mdfs.to_bonded_set(sp)
    hmr = mdfs.repartition_hydrogen_masses(sp.masses, sp.bonds)
    bad, _ = C.setup_hbond_constraints(sp.bonds, sp.bond_r0, hmr, bonded, sp.n_atoms)
    assert bad.pairs.shape[0] == 0  # the silent-no-op the review caught
    cset, _ = C.setup_hbond_constraints(
        sp.bonds, sp.bond_r0, hmr, bonded, sp.n_atoms, selection_masses=sp.masses
    )
    assert cset.pairs.shape[0] == 52  # all H-bonds; coupling still uses HMR masses
    assert float(1.0 / max(cset.w_a.max(), cset.w_b.max())) == pytest.approx(3.024, abs=0.01)


def test_position_projection_restores_bonds(constrained):
    _sp, cset, _bonded, _nb, _energy_fn, R0 = constrained
    target = np.asarray(cset.lengths)
    perturbed = R0 + jax.random.normal(jax.random.PRNGKey(0), R0.shape) * 0.01
    unc = np.max(np.abs(_bond_lengths(perturbed, cset.pairs) - target))
    R_c = C.apply_position_constraint(R0, perturbed, cset)
    dev = np.max(np.abs(_bond_lengths(R_c, cset.pairs) - target))
    # a single LINCS projection of a large (~0.1 A) perturbation restores bonds ~100x
    assert dev < 5e-4 < unc  # nm


def test_position_projection_is_accurate_at_4fs_with_hmr(constrained):
    # One length correction leaves ~1e-4 here, enough to heat a 4 fs NVE run steadily.
    sp, _cset, _bonded, _nb, _efn, R0 = constrained
    mass = mdfs.repartition_hydrogen_masses(sp.masses, sp.bonds)
    pairs, lengths = C.select_hbond_constraints(sp.bonds, sp.bond_r0, sp.masses)
    cset = C.make_constraint_set(pairs, lengths, mass, sp.n_atoms)
    V = mdfs.maxwell_boltzmann_velocities(
        jax.random.PRNGKey(0), mass, 300.0, sp.n_atoms, constraints=cset, positions=R0
    )
    R = C.apply_position_constraint(R0, R0 + 0.004 * V, cset)
    assert np.max(np.abs(_bond_lengths(R, pairs) / lengths - 1.0)) < 2e-5


def test_velocity_projection_removes_along_bond(constrained):
    _sp, cset, _bonded, _nb, _efn, R0 = constrained
    V = jax.random.normal(jax.random.PRNGKey(1), R0.shape)
    Vc = np.asarray(C.apply_velocity_constraint(R0, V, cset))
    pairs = np.asarray(cset.pairs)
    u = np.asarray(R0)[pairs[:, 0]] - np.asarray(R0)[pairs[:, 1]]
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    along = np.sum(u * (Vc[pairs[:, 0]] - Vc[pairs[:, 1]]), axis=1)
    assert np.max(np.abs(along)) < 5e-5


def test_maxwell_boltzmann_respects_constraints(constrained):
    sp, cset, _bonded, _nb, _efn, R0 = constrained
    mass = jnp.asarray(sp.masses)
    v = mdfs.maxwell_boltzmann_velocities(
        jax.random.PRNGKey(0), mass, 300.0, sp.n_atoms, constraints=cset, positions=R0
    )
    pairs = np.asarray(cset.pairs)
    vv = np.asarray(v)
    u = np.asarray(R0)[pairs[:, 0]] - np.asarray(R0)[pairs[:, 1]]
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    along = np.sum(u * (vv[pairs[:, 0]] - vv[pairs[:, 1]]), axis=1)
    assert np.max(np.abs(along)) < 5e-5


def test_maxwell_boltzmann_requires_positions_with_constraints():
    mass, _R0, cset = _toy_trimer()
    with pytest.raises(ValueError, match="positions"):
        mdfs.maxwell_boltzmann_velocities(jax.random.PRNGKey(0), mass, 300.0, 3, constraints=cset)


def test_energy_logger_uses_constraint_dof(constrained):
    sp, cset, _bonded, _nb, energy_fn, R0 = constrained
    from mdfs.integrators import State

    state = State(R=R0, V=jnp.ones((sp.n_atoms, 3)), box=jnp.zeros(3), t=0.0)
    log = mdfs.EnergyLogger(energy_fn, sp.masses, constraints=cset, log_to_logger=False)
    log(0, state)
    expected = float(mdfs.temperature(state.V, sp.masses, n_dof=mdfs.constrained_dof(cset)))
    assert log.records[0]["temperature_K"] == pytest.approx(expected)


def test_constrained_nve_holds_bonds_at_2fs(constrained):
    sp, cset, bonded, nb, energy_fn, R0 = constrained
    mass = jnp.asarray(sp.masses)
    V0 = C.apply_velocity_constraint(
        R0, mdfs.maxwell_boltzmann_velocities(jax.random.PRNGKey(0), mass, 300.0, sp.n_atoms), cset
    )
    state, step = mdfs.simulate_nve(R0, V0, None, bonded, nb, dt=0.002, mass=mass, constraints=cset)
    total = []
    for _ in range(1000):
        state = step(state)
        total.append(float(energy_fn(state.R)) + float(mdfs.kinetic_energy(state.V, mass)))
    total = np.array(total)
    dev = np.max(np.abs(_bond_lengths(state.R, cset.pairs) - np.asarray(cset.lengths)))
    assert dev < 1e-3  # nm; bonds stay near target throughout
    assert jnp.all(jnp.isfinite(state.R))
    # RATTLE conserves total energy at 2 fs (catches velocity-correction sign/factor bugs)
    assert (total.max() - total.min()) / abs(total.mean()) < 0.05


def test_constrained_baoab_temperature(constrained):
    sp, cset, bonded, nb, _energy_fn, R0 = constrained
    mass = jnp.asarray(sp.masses)
    dof = C.constrained_dof(cset)
    V0 = C.apply_velocity_constraint(
        R0, mdfs.maxwell_boltzmann_velocities(jax.random.PRNGKey(0), mass, 300.0, sp.n_atoms), cset
    )
    state, step = mdfs.simulate_langevin(
        R0,
        V0,
        None,
        bonded,
        nb,
        dt=0.002,
        mass=mass,
        gamma=10.0,
        temperature=300.0,
        constraints=cset,
    )
    temps: list[float] = []
    key = jax.random.PRNGKey(1)
    for i in range(4000):
        state, key = step(state, key)
        if i >= 2000 and i % 20 == 0:
            temps.append(float(mdfs.temperature(state.V, mass, n_dof=dof)))
    assert np.mean(temps) == pytest.approx(300.0, rel=0.1)


@pytest.mark.parametrize("integrator", ["verlet", "baoab"])
def test_constrained_steppers_hold_constraints_and_energy(integrator):
    # With gamma = 0 BAOAB has no thermostat, so energy conservation tests its RATTLE terms.
    mass, R0, cset = _toy_trimer()

    def energy_fn(R):
        return 500.0 * jnp.sum(R * R)

    step = _make_stepper(integrator, energy_fn, 0.002, mass, cset)
    key = jax.random.PRNGKey(0)
    V0 = mdfs.maxwell_boltzmann_velocities(key, mass, 300.0, 3, constraints=cset, positions=R0)

    def body(carry, _):
        state, key = step(*carry)
        a, b = cset.pairs[:, 0], cset.pairs[:, 1]
        bond, rel_v = state.R[a] - state.R[b], state.V[a] - state.V[b]
        length = jnp.linalg.norm(bond, axis=1)
        along = jnp.sum(bond * rel_v, axis=1) / length
        total = energy_fn(state.R) + mdfs.kinetic_energy(state.V, mass)
        return (state, key), (length - cset.lengths, along, total)

    state = mdfs.State(R0, V0, jnp.zeros(3), jnp.asarray(0.0))
    _, (dev, along, total) = jax.lax.scan(body, (state, key), None, length=2000)
    assert float(jnp.max(jnp.abs(dev))) < 1e-4  # nm
    assert float(jnp.max(jnp.abs(along))) < 1e-3  # nm/ps
    assert float((total.max() - total.min()) / total.mean()) < 0.02


@pytest.mark.parametrize("integrator", ["verlet", "baoab"])
def test_constrained_steppers_reject_mismatched_masses(integrator):
    _mass, _R0, cset = _toy_trimer()
    with pytest.raises(ValueError, match="masses"):
        _make_stepper(integrator, jnp.sum, 0.002, np.array([8.0, 3.0, 3.0]), cset)


def test_constrained_stepper_accepts_every_mass_form():
    mass, R0, cset = _toy_trimer()
    for m in (jnp.asarray(mass, dtype=jnp.float32), mass[:, None]):
        _make_stepper("verlet", jnp.sum, 0.002, m, cset)
    equal = C.make_constraint_set(cset.pairs, cset.lengths, np.full(3, 2.0), 3)
    _make_stepper("verlet", jnp.sum, 0.002, 2.0, equal)

    # Traced values cannot be compared, but tracing through the setup must keep working:
    # grad traces the mass, and jit traces the arrays of a set built inside it.
    def final_x(m, cset):
        step = _make_stepper("verlet", lambda R: jnp.sum(R[:, 0]), 0.002, m, cset)
        state, _ = step(mdfs.State(R0, jnp.zeros((3, 3)), jnp.zeros(3), 0.0), None)
        return jnp.sum(state.R[:, 0])

    assert jnp.all(jnp.isfinite(jax.grad(final_x)(jnp.asarray(mass), cset)))
    assert jnp.isfinite(jax.jit(lambda: final_x(mass, _toy_trimer()[2]))())

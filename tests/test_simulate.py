"""Tests for the high-level simulation drivers and run loop."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mdfs


def _setup(poly_a_params):
    sp = poly_a_params
    bonded = mdfs.to_bonded_set(sp)
    nb = mdfs.to_nonbonded_set(sp)  # dense default
    R0 = jnp.asarray(sp.positions)
    V0 = jnp.zeros((sp.n_atoms, 3))
    return sp, bonded, nb, R0, V0


def test_make_energy_fn_free_vs_periodic(poly_a_params):
    _sp, bonded, nb, R0, _ = _setup(poly_a_params)
    e_free, _, box_free = mdfs.make_energy_fn(None, bonded, nb)
    assert jnp.isfinite(e_free(R0))
    assert jnp.all(box_free == 0)
    box = jnp.array([5.0, 5.0, 5.0])
    _, _, sim_box = mdfs.make_energy_fn(box, bonded, nb)
    assert jnp.allclose(sim_box, box)


def test_simulate_nve_runs(poly_a_params):
    sp, bonded, nb, R0, V0 = _setup(poly_a_params)
    state, step = mdfs.simulate_nve(R0, V0, None, bonded, nb, dt=0.0005, mass=sp.masses)
    state = mdfs.run(step, state, 5)
    assert jnp.all(jnp.isfinite(state.R))
    assert float(state.t) == pytest.approx(5 * 0.0005)


def test_simulate_langevin_runs_with_key(poly_a_params):
    sp, bonded, nb, R0, V0 = _setup(poly_a_params)
    state, step = mdfs.simulate_langevin(
        R0, V0, None, bonded, nb, dt=0.0005, mass=sp.masses, gamma=2.0, temperature=300.0
    )
    state = mdfs.run(step, state, 5, key=jax.random.PRNGKey(0))
    assert jnp.all(jnp.isfinite(state.R))
    assert float(state.t) == pytest.approx(5 * 0.0005)


def test_run_callback_invoked(poly_a_params):
    sp, bonded, nb, R0, V0 = _setup(poly_a_params)
    state, step = mdfs.simulate_nve(R0, V0, None, bonded, nb, dt=0.0005, mass=sp.masses)
    seen = []
    mdfs.run(step, state, 6, report_interval=2, callback=lambda s, st: seen.append(s))
    assert seen == [2, 4, 6]


def _toy_water(origin):
    """One flexible water-like molecule (O, H, H) with no nonbonded interactions."""
    R0 = jnp.asarray(origin) + jnp.array([[0.0, 0.0, 0.0], [0.096, 0.0, 0.0], [-0.024, 0.093, 0.0]])
    bonded = mdfs.BondedSet(
        bonds=jnp.array([[0, 1], [0, 2]]),
        k_r=jnp.full(2, 4.0e5),
        r0=jnp.full(2, 0.096),
        angles=jnp.array([[1, 0, 2]]),
        k_theta=jnp.array([400.0]),
        theta0=jnp.array([1.82]),
        torsions=jnp.zeros((0, 4), dtype=int),
        periodicity=jnp.zeros(0),
        torsion_k=jnp.zeros(0),
        phase=jnp.zeros(0),
    )
    return R0, bonded, _toy_nonbonded(3, eps=0.0), jnp.array([16.0, 1.0, 1.0])


def _toy_nonbonded(n, eps):
    """``n`` identical neutral LJ particles (sigma 0.3 nm) with no exceptions."""
    return mdfs.NonbondedSet(
        types=jnp.arange(n),
        q=jnp.zeros(n),
        lj_params=mdfs.LJMixParams(eps_type=jnp.full(n, eps), sig_type=jnp.full(n, 0.3)),
        exclude_mask=jnp.zeros((n, n), dtype=bool),
        exc_pairs=jnp.zeros((0, 2), dtype=int),
        exc_qq=jnp.zeros(0),
        exc_sigma=jnp.zeros(0),
        exc_eps=jnp.zeros(0),
        r_cut_lj=1.4,
        dsf=mdfs.DSFParams(alpha=0.0, r_cut=1.4),
    )


@pytest.mark.parametrize("constrained", [False, True])
def test_molecule_crossing_box_face_matches_centered_run(constrained):
    # Regression: wrapping atoms one by one into the box tore molecules apart at a face,
    # because bonded terms and constraints use raw coordinate differences.
    box = jnp.full(3, 3.0)
    final = []
    for x in (1.0, 2.8):  # stays inside the box / crosses the x = 3 face
        R0, bonded, nb, mass = _toy_water([x, 1.5, 1.5])
        V0 = jnp.tile(jnp.array([2.0, 0.0, 0.0]), (3, 1))
        if constrained:
            cset = mdfs.make_constraint_set(bonded.bonds, bonded.r0, mass, 3)
            bonded = mdfs.remove_constrained_bonds(bonded, cset.pairs)
            R0 = mdfs.apply_position_constraint(R0, R0, cset)
            state, step = mdfs.simulate_langevin(
                R0, V0, box, bonded, nb, 0.001, mass, 1.0, 300.0, constraints=cset
            )
            state = mdfs.run(step, state, 200, key=jax.random.PRNGKey(0))
        else:
            state, step = mdfs.simulate_nve(R0, V0, box, bonded, nb, dt=0.0005, mass=mass)
            state = mdfs.run(step, state, 400)
        final.append(state.R - jnp.array([x, 0.0, 0.0]))
    assert float(final[1][0, 0]) > 0.2  # the second run really crossed the face
    assert jnp.allclose(final[0], final[1], atol=1e-8)


@pytest.mark.parametrize("driver", ["nve", "langevin"])
def test_drivers_apply_minimum_image(driver):
    # Two LJ atoms 0.4 nm apart through the box face (2.6 nm apart directly) attract
    # each other through the face, so both must move toward it.
    box = jnp.full(3, 3.0)
    R0 = jnp.array([[0.2, 1.5, 1.5], [2.8, 1.5, 1.5]])
    empty = _toy_water([0.0, 0.0, 0.0])[1]
    bonded = empty._replace(
        bonds=empty.bonds[:0],
        k_r=empty.k_r[:0],
        r0=empty.r0[:0],
        angles=empty.angles[:0],
        k_theta=empty.k_theta[:0],
        theta0=empty.theta0[:0],
    )
    nb = _toy_nonbonded(2, eps=1.0)
    if driver == "nve":
        state, step = mdfs.simulate_nve(R0, jnp.zeros((2, 3)), box, bonded, nb, 0.002, 12.0)
        state = mdfs.run(step, state, 20)
    else:
        state, step = mdfs.simulate_langevin(
            R0, jnp.zeros((2, 3)), box, bonded, nb, 0.002, 12.0, 1.0, 0.0
        )
        state = mdfs.run(step, state, 20, key=jax.random.PRNGKey(0))
    assert float(state.R[0, 0]) < 0.2 - 1e-5
    assert float(state.R[1, 0]) > 2.8 + 1e-5


def test_make_energy_fn_rejects_cutoff_beyond_half_box():
    bonded, nb = _toy_water([0.0, 0.0, 0.0])[1:3]  # both cutoffs are 1.4 nm
    with pytest.raises(ValueError, match="r_cut_lj"):
        mdfs.make_energy_fn(jnp.array([3.0, 3.0, 2.0]), bonded, nb)
    with pytest.raises(ValueError, match=r"dsf\.r_cut"):
        mdfs.make_energy_fn(jnp.full(3, 2.0), bonded, nb._replace(r_cut_lj=1.0))
    # A constant box is also checked under jit.
    with pytest.raises(ValueError, match="r_cut_lj"):
        jax.jit(lambda R: mdfs.make_energy_fn(np.full(3, 2.0), bonded, nb)[0](R))(jnp.zeros((3, 3)))
    # Exactly half the box is legal, although float32(2.8) / 2 rounds to just below 1.4.
    mdfs.make_energy_fn(jnp.full(3, 2.8, dtype=jnp.float32), bonded, nb)


def test_make_energy_fn_warns_on_box_without_cutoff(caplog):
    bonded, nb = _toy_water([0.0, 0.0, 0.0])[1:3]
    mdfs.make_energy_fn(jnp.full(3, 3.0), bonded, nb)
    assert not caplog.records
    mdfs.make_energy_fn(jnp.full(3, 3.0), bonded, nb._replace(dsf=None, r_cut_lj=None))
    assert len(caplog.records) == 1
    assert "r_cut_lj and dsf.r_cut" in caplog.text


def test_make_energy_fn_works_under_jax_transforms():
    bonded = _toy_water([0.0, 0.0, 0.0])[1]
    R = jnp.array([[0.2, 1.5, 1.5], [2.8, 1.5, 1.5], [1.5, 1.5, 1.5]])
    nb = _toy_nonbonded(3, eps=1.0)
    box = jnp.full(3, 3.0)

    def energy(R, box):
        return mdfs.make_energy_fn(box, bonded, nb)[0](R)

    assert jnp.isclose(jax.jit(lambda R: energy(R, box))(R), energy(R, box))
    dE_dbox = jax.grad(energy, argnums=1)(R, box)
    assert jnp.all(jnp.isfinite(dE_dbox))
    assert abs(float(dE_dbox[0])) > 0.0  # atoms 0 and 1 interact through the x face

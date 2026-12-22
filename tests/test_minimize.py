"""Tests for energy minimization."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

import mdfs
from mdfs.minimize import minimize_energy, steepest_descent


def _quadratic(center):
    def energy_fn(R):
        return jnp.sum((R - center) ** 2)

    return energy_fn


def _poly_a_energy_fn(sp):
    return mdfs.make_energy_fn(None, mdfs.to_bonded_set(sp), mdfs.to_nonbonded_set(sp))[0]


def _max_force(energy_fn, R):
    return float(jnp.max(jnp.linalg.norm(jax.grad(energy_fn)(R), axis=1)))


def test_steepest_descent_decreases_quadratic():
    center = jnp.array([[1.0, -2.0, 0.5]])
    energy_fn = _quadratic(center)
    R0 = jnp.zeros((1, 3))
    res = steepest_descent(energy_fn, R0, n_steps=500, learning_rate=0.05, max_step=0.5)
    assert res.energy < res.initial_energy
    assert res.energy < 1e-3
    assert res.converged


def test_steepest_descent_caps_step_and_reports_unconverged():
    res = steepest_descent(lambda R: 1e6 * jnp.sum(R**2), jnp.array([[1.0, 0.0, 0.0]]), n_steps=1)
    assert float(res.positions[0, 0]) == pytest.approx(1.0 - 0.002, abs=1e-9)
    assert not res.converged


def test_steepest_descent_default_step_is_stable_on_poly_a(poly_a_params):
    # Above 2 / lambda_max the stiff bonds oscillate and the largest force never decays.
    energy_fn = _poly_a_energy_fn(poly_a_params)
    R0 = jnp.asarray(poly_a_params.positions)
    res = steepest_descent(energy_fn, R0)
    assert _max_force(energy_fn, res.positions) < 0.1 * _max_force(energy_fn, R0)


def test_minimize_energy_finds_quadratic_minimum():
    center = jnp.array([[1.0, -2.0, 0.5]])
    res = minimize_energy(_quadratic(center), jnp.zeros((1, 3), dtype=jnp.float32), max_iter=200)
    assert res.energy < 1e-8
    assert res.converged
    assert res.positions.dtype == jnp.float32  # the optimizer's float64 stays internal


def test_minimize_energy_reports_unconverged(caplog):
    energy_fn = _quadratic(jnp.array([[1.0, -2.0, 0.5]]))
    res = minimize_energy(energy_fn, jnp.zeros((1, 3)), max_iter=0)
    assert not res.converged
    assert "did not converge" in caplog.text


def test_minimize_energy_unconverged_while_forces_are_large(caplog):
    # A huge energy, as with overlapping atoms, hides real progress from L-BFGS-B's own
    # stopping test, which is relative to the energy.
    res = minimize_energy(lambda R: 1e13 + 1e3 * jnp.sum(R**2), jnp.array([[5.0, 0.0, 0.0]]))
    assert not res.converged
    assert "did not converge" in caplog.text


def test_minimize_relaxes_poly_a(poly_a_params):
    energy_fn = _poly_a_energy_fn(poly_a_params)
    res = minimize_energy(energy_fn, jnp.asarray(poly_a_params.positions))
    assert res.converged
    assert res.energy < -500.0  # from about +250 kJ/mol
    assert _max_force(energy_fn, res.positions) < 10.0

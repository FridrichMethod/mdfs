"""Unit tests for the differentiable energy terms."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mdfs
from mdfs import energy
from mdfs.constants import ONE_4PI_EPS0


def test_bond_energy_analytic():
    R = jnp.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.12]])
    bonds = jnp.array([[0, 1]])
    k = jnp.array([1000.0])
    r0 = jnp.array([0.1])
    # 0.5 * 1000 * (0.12 - 0.10)^2 = 0.2
    assert float(energy.bond_energy(R, bonds, k, r0)) == pytest.approx(0.2, rel=1e-6)


def test_angle_energy_right_angle():
    R = jnp.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    angles = jnp.array([[0, 1, 2]])
    k = jnp.array([10.0])
    theta0 = jnp.array([np.pi / 2])  # exactly at equilibrium -> 0
    assert float(energy.angle_energy(R, angles, k, theta0)) == pytest.approx(0.0, abs=1e-9)
    # displaced equilibrium contributes 0.5 k (pi/2)^2 when theta0 = 0
    e = float(energy.angle_energy(R, angles, k, jnp.array([0.0])))
    assert e == pytest.approx(0.5 * 10.0 * (np.pi / 2) ** 2, rel=1e-6)


# Planar trans arrangement (atom 3 on the opposite side of the j-k axis) -> phi = pi.
_TRANS = [[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]


def test_dihedral_phi_known():
    R = jnp.array(_TRANS)
    phi = float(energy.dihedral_phi(R, jnp.array([[0, 1, 2, 3]]))[0])
    assert abs(abs(phi) - np.pi) < 1e-6


def test_dihedral_sign_follows_iupac():
    # Looking along j -> k, the far bond is a quarter turn clockwise -> phi = +pi/2.
    R = jnp.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
    dih = jnp.array([[0, 1, 2, 3]])
    assert float(energy.dihedral_phi(R, dih)[0]) == pytest.approx(np.pi / 2, rel=1e-9)
    # Only a phase other than 0 or pi makes the torsion energy depend on that sign.
    n, k, phase = jnp.array([1.0]), jnp.array([2.0]), jnp.array([np.pi / 3])
    expected = 2.0 * (1.0 + math.cos(np.pi / 2 - np.pi / 3))
    assert float(energy.torsion_energy(R, dih, n, k, phase)) == pytest.approx(expected, rel=1e-9)


def test_torsion_energy_analytic():
    R = jnp.array(_TRANS)
    dih = jnp.array([[0, 1, 2, 3]])
    # phi = pi; k(1+cos(1*pi - 0)) = k(1 + (-1)) = 0
    e = float(energy.torsion_energy(R, dih, jnp.array([1.0]), jnp.array([5.0]), jnp.array([0.0])))
    assert e == pytest.approx(0.0, abs=1e-6)
    # n=2: k(1+cos(2pi)) = 2k
    e2 = float(energy.torsion_energy(R, dih, jnp.array([2.0]), jnp.array([5.0]), jnp.array([0.0])))
    assert e2 == pytest.approx(10.0, rel=1e-6)


def test_lj_minimum_at_2_pow_1_6_sigma():
    sigma, eps = 0.3, 1.5
    rmin = 2.0 ** (1.0 / 6.0) * sigma
    val = float(energy.lj_12_6(jnp.array(eps), jnp.array(sigma), jnp.array(rmin)))
    assert val == pytest.approx(-eps, rel=1e-6)


def test_coulomb_plain():
    q = 0.5
    r = 0.4
    val = float(energy.coulomb_plain(jnp.array(q), jnp.array(r), ONE_4PI_EPS0))
    assert val == pytest.approx(ONE_4PI_EPS0 * q / r, rel=1e-6)


def test_bond_force_equals_negative_grad():
    R = jnp.array([[0.0, 0.0, 0.0], [0.13, 0.02, -0.01]])
    bonds = jnp.array([[0, 1]])
    k, r0 = jnp.array([500.0]), jnp.array([0.1])

    def e(x):
        return energy.bond_energy(x, bonds, k, r0)

    g = np.array(jax.grad(e)(R))
    # central finite difference
    eps = 1e-5
    fd = np.zeros_like(g)
    Rn = np.array(R)
    for a in range(2):
        for d in range(3):
            p = Rn.copy()
            p[a, d] += eps
            m = Rn.copy()
            m[a, d] -= eps
            fd[a, d] = (float(e(jnp.array(p))) - float(e(jnp.array(m)))) / (2 * eps)
    assert np.max(np.abs(g - fd)) < 1e-4


def test_angle_gradient_finite_near_collinear():
    # Nearly collinear: tiny perturbation off a straight line.
    R = jnp.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 1e-7, 0.0]])
    angles = jnp.array([[0, 1, 2]])
    k, theta0 = jnp.array([100.0]), jnp.array([np.pi])

    def e(x):
        return energy.angle_energy(x, angles, k, theta0)

    g = np.array(jax.grad(e)(R))
    assert np.all(np.isfinite(g))


def test_dihedral_gradient_finite():
    R = jnp.array([[1.0, 1.0, 0.1], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, -0.1]])
    dih = jnp.array([[0, 1, 2, 3]])

    def e(x):
        return energy.torsion_energy(x, dih, jnp.array([2.0]), jnp.array([3.0]), jnp.array([0.0]))

    g = np.array(jax.grad(e)(R))
    assert np.all(np.isfinite(g))


def test_exception_energy_matches_manual():
    R = jnp.array([[0.0, 0.0, 0.0], [0.35, 0.0, 0.0]])
    disp, _ = mdfs.free()
    nb = energy.NonbondedSet(
        pairs=jnp.zeros((0, 2), dtype=jnp.int32),
        types=jnp.arange(2),
        q=jnp.array([0.0, 0.0]),
        lj_params=energy.LJMixParams(jnp.zeros(2), jnp.ones(2)),
        exclude_mask=jnp.zeros((2, 2), dtype=bool),
        exc_pairs=jnp.array([[0, 1]]),
        exc_qq=jnp.array([0.2]),
        exc_sigma=jnp.array([0.3]),
        exc_eps=jnp.array([1.0]),
    )
    r = 0.35
    expected = (
        float(energy.lj_12_6(jnp.array(1.0), jnp.array(0.3), jnp.array(r))) + ONE_4PI_EPS0 * 0.2 / r
    )
    assert float(energy.exception_energy(R, nb, disp)) == pytest.approx(expected, rel=1e-6)
    lj_only = float(energy.exception_energy(R, nb._replace(k_e=0.0), disp))
    assert lj_only == pytest.approx(expected - ONE_4PI_EPS0 * 0.2 / r, rel=1e-6)


@pytest.mark.parametrize("pairs", [None, [[0, 1], [0, 2], [1, 2]]], ids=["dense", "pairs"])
def test_epsilon_gradient_finite_with_zero_epsilon_atom(pairs):
    # Hydroxyl and water hydrogens have epsilon = 0, where sqrt(eps_i * eps_j) is infinitely steep.
    R = jnp.array([[0.0, 0.0, 0.0], [0.35, 0.0, 0.0], [0.0, 0.4, 0.0]])
    disp, _ = mdfs.free()

    def e(eps_type):
        nb = energy.NonbondedSet(
            pairs=None if pairs is None else jnp.array(pairs),
            types=jnp.arange(3),
            q=jnp.zeros(3),
            lj_params=energy.LJMixParams(eps_type, jnp.array([0.3, 0.32, 0.1])),
            exclude_mask=jnp.zeros((3, 3), dtype=bool),
            exc_pairs=jnp.zeros((0, 2), dtype=jnp.int32),
            exc_qq=jnp.zeros(0),
            exc_sigma=jnp.zeros(0),
            exc_eps=jnp.zeros(0),
        )
        return energy.nonbonded_energy(R, nb, disp)

    eps_type = jnp.array([1.0, 0.5, 0.0])
    g = np.array(jax.grad(e)(eps_type))
    assert np.all(np.isfinite(g))
    h = jnp.array([1e-5, 0.0, 0.0])
    fd = (float(e(eps_type + h)) - float(e(eps_type - h))) / 2e-5
    assert g[0] == pytest.approx(fd, rel=1e-6)


@pytest.mark.parametrize("r", [0.2, 0.4, 0.9])
def test_dsf_matches_fennell_gezelter(r):
    qiqj, alpha, rc = 0.5, 2.0, 1.0
    # Damped Coulomb erfc(alpha r)/r, minus its value and slope at the cutoff.
    shift = math.erfc(alpha * rc) / rc
    slope = math.erfc(alpha * rc) / rc**2 + (
        2.0 * alpha / math.sqrt(math.pi) * math.exp(-((alpha * rc) ** 2)) / rc
    )
    expected = ONE_4PI_EPS0 * qiqj * (math.erfc(alpha * r) / r - shift + slope * (r - rc))
    val = float(energy.coulomb_dsf_pair(jnp.array(qiqj), jnp.array(r), alpha, rc))
    assert val == pytest.approx(expected, rel=1e-9)


def test_dsf_value_and_force_zero_at_cutoff():
    rc, alpha, qiqj = 1.0, 2.0, 0.5
    e_at_rc = float(
        energy.coulomb_dsf_pair(jnp.array(qiqj), jnp.array(rc), alpha, rc, ONE_4PI_EPS0)
    )
    assert abs(e_at_rc) < 1e-9
    dedr = float(
        jax.grad(lambda r: energy.coulomb_dsf_pair(jnp.array(qiqj), r, alpha, rc, ONE_4PI_EPS0))(
            jnp.array(rc)
        )
    )
    assert abs(dedr) < 1e-6  # shifted-force: derivative also vanishes at the cutoff


def _two_atom_cutoff_nb(r_cut_lj):
    return energy.NonbondedSet(
        pairs=jnp.array([[0, 1]]),
        types=jnp.arange(2),
        q=jnp.array([0.5, -0.5]),
        lj_params=energy.LJMixParams(jnp.array([1.0, 1.0]), jnp.array([0.3, 0.3])),
        exclude_mask=jnp.zeros((2, 2), dtype=bool),
        exc_pairs=jnp.zeros((0, 2), dtype=jnp.int32),
        exc_qq=jnp.zeros(0),
        exc_sigma=jnp.zeros(0),
        exc_eps=jnp.zeros(0),
        r_cut_lj=r_cut_lj,
        dsf=energy.DSFParams(alpha=1.0, r_cut=r_cut_lj),
    )


def test_nonbonded_cutoff_excludes_far_pairs():
    disp, _ = mdfs.free()
    nb = _two_atom_cutoff_nb(0.5)
    far = jnp.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # beyond cutoff -> 0
    assert abs(float(energy.nonbonded_energy(far, nb, disp))) < 1e-9
    near = jnp.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.35]])  # within cutoff -> nonzero
    assert abs(float(energy.nonbonded_energy(near, nb, disp))) > 1e-6


def test_dsf_uses_nonbonded_coulomb_constant():
    disp, _ = mdfs.free()
    nb = _two_atom_cutoff_nb(0.5)
    R = jnp.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.35]])
    no_coulomb = float(energy.nonbonded_energy(R, nb._replace(k_e=0.0), disp))
    no_charge = float(energy.nonbonded_energy(R, nb._replace(q=jnp.zeros(2)), disp))
    assert no_coulomb == pytest.approx(no_charge, rel=1e-9)


def test_dsf_keeps_its_own_cutoff():
    disp, _ = mdfs.free()
    nb = _two_atom_cutoff_nb(0.5)
    R = jnp.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.35]])
    # Any LJ cutoff below 0.35 nm removes the LJ term only.
    e = float(energy.nonbonded_energy(R, nb._replace(r_cut_lj=0.3), disp))
    no_lj = nb._replace(lj_params=nb.lj_params._replace(eps_type=jnp.zeros(2)))
    assert e == pytest.approx(float(energy.nonbonded_energy(R, no_lj, disp)), rel=1e-9)
    assert abs(e) > 1.0


def test_dihedral_grad_finite_at_exact_collinearity():
    # First three atoms exactly collinear -> n1 = 0; gradient must stay finite (not NaN).
    R = jnp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 1.0, 0.0]])
    dih = jnp.array([[0, 1, 2, 3]])

    def e(r):
        return energy.torsion_energy(r, dih, jnp.array([2.0]), jnp.array([3.0]), jnp.array([0.0]))

    assert np.all(np.isfinite(np.array(jax.grad(e)(R))))


def test_lj_energy_shift_continuous_at_cutoff():
    # Near the LJ well, shift_lj=True drives the energy to ~0 at the cutoff; False does not.
    rc, sig, eps = 0.36, 0.3, 1.0
    disp, _ = mdfs.free()

    def nb(shift):
        return energy.NonbondedSet(
            types=jnp.arange(2),
            q=jnp.zeros(2),
            lj_params=energy.LJMixParams(jnp.array([eps, eps]), jnp.array([sig, sig])),
            exclude_mask=jnp.zeros((2, 2), dtype=bool),
            exc_pairs=jnp.zeros((0, 2), dtype=jnp.int32),
            exc_qq=jnp.zeros(0),
            exc_sigma=jnp.zeros(0),
            exc_eps=jnp.zeros(0),
            r_cut_lj=rc,
            dsf=None,
            shift_lj=shift,
        )

    R = jnp.array([[0.0, 0.0, 0.0], [rc - 1e-4, 0.0, 0.0]])  # just inside the cutoff
    assert abs(float(energy.nonbonded_energy(R, nb(True), disp))) < 1e-2  # shifted ~ 0
    assert abs(float(energy.nonbonded_energy(R, nb(False), disp))) > 0.1  # unshifted = LJ value


def test_dense_nonbonded_cutoff_and_grad_finite():
    """Dense (N, N) path: cutoff masks far pairs and forces stay finite (no scatter)."""
    disp, _ = mdfs.free()
    nb = energy.NonbondedSet(
        types=jnp.arange(3),
        q=jnp.array([0.5, -0.5, 0.0]),
        lj_params=energy.LJMixParams(jnp.array([1.0, 1.0, 1.0]), jnp.array([0.3, 0.3, 0.3])),
        exclude_mask=jnp.zeros((3, 3), dtype=bool),
        exc_pairs=jnp.zeros((0, 2), dtype=jnp.int32),
        exc_qq=jnp.zeros(0),
        exc_sigma=jnp.zeros(0),
        exc_eps=jnp.zeros(0),
        r_cut_lj=1.0,
        dsf=energy.DSFParams(alpha=1.0, r_cut=1.0),
    )  # pairs=None -> dense
    R = jnp.array([[0.0, 0.0, 0.0], [0.35, 0.0, 0.0], [5.0, 0.0, 0.0]])  # atom 2 beyond cutoff
    assert abs(float(energy.nonbonded_energy(R, nb, disp))) > 1e-6
    g = np.array(jax.grad(lambda r: energy.nonbonded_energy(r, nb, disp))(R))
    assert np.all(np.isfinite(g))

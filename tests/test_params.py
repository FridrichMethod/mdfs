"""Tests for OpenMM parameter extraction and JAX set builders."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import openmm
import pytest
from openmm import app, unit

import mdfs

POLY_A_PDB = Path(__file__).resolve().parent.parent / "assets" / "poly_A.pdb"

WATER_PDB = """\
HETATM    1  O   HOH A   1       0.000   0.000   0.000  1.00  0.00           O
HETATM    2  H1  HOH A   1       0.957   0.000   0.000  1.00  0.00           H
HETATM    3  H2  HOH A   1      -0.240   0.927   0.000  1.00  0.00           H
END
"""


def _toy_system() -> openmm.System:
    """Two bonded atoms: about the smallest OpenMM ``System`` that mdfs can read."""
    system = openmm.System()
    bond = openmm.HarmonicBondForce()
    nonbonded = openmm.NonbondedForce()
    for charge in (1.0, -1.0):
        system.addParticle(12.0)
        nonbonded.addParticle(charge, 0.3, 0.0)
    bond.addBond(0, 1, 0.15, 1000.0)
    system.addForce(bond)
    system.addForce(nonbonded)
    return system


def _extract_toy(system: openmm.System) -> mdfs.SystemParams:
    positions = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]) * unit.nanometer
    return mdfs.extract_system_params(system, app.Topology(), positions)


def test_poly_a_counts(poly_a_params):
    sp = poly_a_params
    # ff19SB + addHydrogens(pH 7) on the 10-residue polyalanine (OpenMM 8.5).
    assert sp.n_atoms == 103
    assert sp.bonds.shape == (102, 2)
    assert sp.angles.shape == (183, 3)
    assert sp.torsions.shape == (171, 4)
    assert sp.exclude_pairs.shape[0] == 534


def test_masses_and_charges(poly_a_params):
    sp = poly_a_params
    assert np.all(sp.masses > 0)
    assert sp.masses.shape == (sp.n_atoms,)
    # hydrogens ~1 amu present, heavy atoms heavier
    assert sp.masses.min() < 2.0
    assert sp.masses.max() > 10.0
    # nonbonded arrays are per-particle
    assert sp.charges.shape == (sp.n_atoms,)
    assert sp.sigma.shape == (sp.n_atoms,)
    assert sp.epsilon.shape == (sp.n_atoms,)


def test_exclude_mask_symmetric(poly_a_params):
    mask = poly_a_params.exclude_mask()
    assert mask.shape == (poly_a_params.n_atoms,) * 2
    assert np.array_equal(mask, mask.T)
    assert not np.any(np.diag(mask))  # no self-exclusions on the diagonal


def test_builders_shapes(poly_a_params):
    sp = poly_a_params
    bonded = mdfs.to_bonded_set(sp)
    assert bonded.bonds.shape == sp.bonds.shape
    assert bonded.k_r.shape == (sp.bonds.shape[0],)
    nb = mdfs.to_nonbonded_set(sp)  # dense default
    assert nb.types.shape == (sp.n_atoms,)
    assert nb.q.shape == (sp.n_atoms,)
    assert nb.pairs is None  # dense (N, N) path
    assert nb.dsf is None and nb.r_cut_lj is None  # plain vacuum defaults
    nb_pairs = mdfs.to_nonbonded_set(sp, mdfs.all_pairs(sp.n_atoms))
    assert nb_pairs.pairs is not None  # explicit pair-list path
    dsf = mdfs.DSFParams(alpha=0.5, r_cut=1.0)
    nb_cut = mdfs.to_nonbonded_set(sp, k_e=1.0, r_cut_lj=0.9, dsf=dsf, shift_lj=False)
    assert (nb_cut.k_e, nb_cut.r_cut_lj, nb_cut.dsf, nb_cut.shift_lj) == (1.0, 0.9, dsf, False)


def test_system_params_from_pdb_roundtrip():
    sp, topology = mdfs.system_params_from_pdb(POLY_A_PDB)
    assert sp.n_atoms == topology.getNumAtoms() == 103


def test_system_params_from_pdb_keeps_water_bonds(tmp_path):
    """OpenMM makes water rigid by default, which would leave its atoms unbonded here."""
    pdb = tmp_path / "water.pdb"
    pdb.write_text(WATER_PDB)
    sp, _ = mdfs.system_params_from_pdb(pdb, ffxml="amber14/tip3p.xml", add_hydrogens=False)
    assert sp.bonds.shape == (2, 2)
    assert sp.angles.shape == (1, 3)


@pytest.mark.parametrize(
    ("spoil", "message"),
    [
        pytest.param(
            lambda system: system.addConstraint(0, 1, 0.15), "rigidWater=False", id="constraint"
        ),
        pytest.param(
            lambda system: system.addForce(openmm.CustomExternalForce("x")),
            "CustomExternalForce",
            id="unsupported-force",
        ),
        pytest.param(
            lambda system: system.addForce(openmm.HarmonicBondForce()),
            "HarmonicBondForce",
            id="duplicate-force",
        ),
        pytest.param(lambda system: system.setParticleMass(1, 0.0), "massless", id="zero-mass"),
    ],
)
def test_extract_rejects_systems_it_cannot_represent(spoil, message):
    system = _toy_system()
    spoil(system)
    with pytest.raises(ValueError, match=message):
        _extract_toy(system)


def test_extract_ignores_cm_motion_remover():
    """``createSystem`` adds a CMMotionRemover by default; it carries no energy."""
    system = _toy_system()
    system.addForce(openmm.CMMotionRemover())
    assert _extract_toy(system).bonds.shape == (1, 2)


def test_ion_pair_with_empty_bonded_forces():
    """Force objects without terms still give a usable energy (here plain Coulomb)."""
    system = _toy_system()
    system.removeForce(0)
    for force in (
        openmm.HarmonicBondForce(),
        openmm.HarmonicAngleForce(),
        openmm.PeriodicTorsionForce(),
    ):
        system.addForce(force)
    sp = _extract_toy(system)
    disp, _ = mdfs.free()
    energy_fn = mdfs.total_energy_fn(disp, mdfs.to_bonded_set(sp), mdfs.to_nonbonded_set(sp))
    assert float(energy_fn(jnp.asarray(sp.positions))) == pytest.approx(-mdfs.ONE_4PI_EPS0 / 0.5)


def test_ff14sb_matches_full_openmm_system():
    """ff14SB has no CMAP, so mdfs reproduces the complete OpenMM energy and forces."""
    ffxml = "amber14/protein.ff14SB.xml"
    sp, topology = mdfs.system_params_from_pdb(POLY_A_PDB, ffxml=ffxml)
    context = openmm.Context(
        app.ForceField(ffxml).createSystem(topology),
        openmm.VerletIntegrator(0.001),
        openmm.Platform.getPlatformByName("Reference"),
    )
    context.setPositions(sp.positions)
    state = context.getState(getEnergy=True, getForces=True)
    e_ref = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    f_ref = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)

    disp, _ = mdfs.free()
    energy_fn = mdfs.total_energy_fn(disp, mdfs.to_bonded_set(sp), mdfs.to_nonbonded_set(sp))
    energy, grad = jax.jit(jax.value_and_grad(energy_fn))(jnp.asarray(sp.positions))
    assert float(energy) == pytest.approx(e_ref, abs=1e-3)
    np.testing.assert_allclose(-np.asarray(grad), f_ref, atol=1e-3)

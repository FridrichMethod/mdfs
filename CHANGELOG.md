# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- `examples/differentiate_trajectory.py`: the gradient of an observable through a short
  trajectory with respect to a force-field parameter and the initial positions, checked
  against finite differences.

### Fixed

- **Periodic runs survive a molecule crossing a box face.** The shift function of
  `periodic()` wrapped each atom separately, which tore bonds apart and destroyed the
  run. `periodic()` no longer wraps positions; call `wrap()` for output.
- **Dihedral sign.** `dihedral_phi` had the opposite sign from OpenMM and MDTraj, so force
  fields with torsion phases other than 0 or pi (e.g. `amberfb15.xml`) gave wrong torsion
  energies and forces. Results with the bundled ff19SB do not change.
- **Unsupported systems are rejected.** `extract_system_params` raises `ValueError` for
  constraints, unsupported or duplicate force classes (e.g. CHARMM36, implicit solvent),
  virtual sites, and massless atoms, instead of silently dropping terms.
- **Water keeps its bonds and angles** in `system_params_from_pdb`; OpenMM's default rigid
  water left its atoms unbonded.
- **`minimize_energy` no longer stops early.** It uses SciPy L-BFGS-B and relaxes poly_A
  to about -600 kJ/mol in float32 and float64; the previous BFGS stopped after one
  iteration in float32. The default `max_iter` is 5000 (was 1000).
- **`steepest_descent` is stable by default.** The default `learning_rate` is 1e-6 (was
  2e-5, about 15 times above the stability limit for poly_A, so stiff bonds oscillated
  instead of relaxing).
- **`MinimizationResult.converged` reflects the remaining forces.** `steepest_descent`
  always reported True; it now compares the largest per-atom force with the new
  `force_tol` argument (default 10 kJ/mol/nm). `minimize_energy` also requires that force
  to be below 100 kJ/mol/nm.
- **LINCS applies two length corrections** with a right-hand side that converges. With
  one, constrained NVE at 4 fs with HMR heated steadily (about +3 kJ/mol/ps on poly_A,
  now zero within error). Constrained trajectories change numerically.
- **Mismatched constraint masses are rejected.** `velocity_verlet`, `langevin_baoab`, and
  the `simulate_*` drivers raise `ValueError` when `constraints` was built with different
  masses than the integrator's `mass`, which silently gave wrong dynamics.
- `maxwell_boltzmann_velocities` raises `ValueError` when `constraints` is given without
  `positions`; the constraints were silently ignored.
- Gradients with respect to Lennard-Jones epsilon are finite when an atom has epsilon = 0
  (hydroxyl and water hydrogens); they were NaN.
- A custom `NonbondedSet.k_e` also applies to the main Coulomb sum under DSF; it rescaled
  only the 1-4 pairs.
- Systems whose bond, angle, or torsion force has no terms (e.g. an ion pair) no longer
  raise `IndexError`.
- `TrajectoryRecorder` saves the periodic box as the trajectory unit cell.

### Changed

- **Breaking:** `MinimizationResult.converged` is a required field (no default).
- `make_energy_fn`, `simulate_nve`, and `simulate_langevin` raise `ValueError` when
  `r_cut_lj` or `dsf.r_cut` exceeds half the shortest box side, and log a warning when a
  box is given without cutoffs.
- `make_energy_fn` returns a jitted energy function, so `EnergyLogger` reports are much
  cheaper, especially on GPU.
- The examples and the notebook minimize to convergence. `examples/nve_vacuum.py` reports
  the rms energy fluctuation instead of a relative drift, and `examples/nvt_periodic.py`
  uses a DSF `alpha` of 0.5 /nm instead of 2.0, which overdamped the electrostatics of an
  isolated peptide.
- `ONE_4PI_EPS0` is 138.93545764438198, the value OpenMM 8.5 uses (was 138.935456). This
  improves nonbonded agreement with OpenMM from about 1e-8 to 3e-12 relative.
- The CMAP warning says that the omitted term is part of the backbone phi/psi potential
  and points to `ffxml="amber14/protein.ff14SB.xml"`, which mdfs covers fully.
- Documentation: when a neighbor list is valid and what it costs, why the reported
  temperature reads low at large timesteps, float32 versus float64, and why HMR leaves
  equilibrium structure unchanged.

### Removed

- **Breaking:** the `constraints`, `nonbonded_method`, and `remove_cm_motion` keywords of
  `system_params_from_pdb`. The first silently deleted the constrained bonds and the
  other two had no effect; use `setup_hbond_constraints` and
  `to_nonbonded_set(r_cut_lj=..., dsf=...)` instead.
- **Breaking:** the `DSFParams.k_e` field. Set `k_e` on `NonbondedSet` or
  `to_nonbonded_set` instead.

### Tests

- New checks of BAOAB position sampling and friction rate, bond lengths, along-bond
  velocities, and energy in both constrained steppers, per-atom-mass velocity sampling,
  and gradients through a short trajectory.
- New checks of DSF against the Fennell-Gezelter formula, the minimum image in the energy
  and the drivers, molecules crossing a box face, neighbor-list rebuilds, and ff14SB
  against the complete OpenMM system. The OpenMM comparison tolerances are tighter.
- The HMR stability test no longer depends on where the energy is sampled.
- Tests run on CPU by default; set `JAX_PLATFORMS=cuda` to use the GPU.

## [0.1.1] - 2026-06-22

Maintainability release: a consistency pass over numerical-softening handling and
the value-type conventions. No behavior change — the energy/force outputs are
identical (every new argument defaults to the previous value), and the OpenMM
machine-precision validation suite is unchanged.

### Changed

- **Single `EPS` source of truth** (`mdfs.constants.EPS`). Every function that
  applies a numerical-softening floor now takes an explicit `eps: float = EPS`
  argument instead of a bare literal (e.g. `1e-12`) or a module global, across
  `energy`, `constraints`, and `minimize`. Callers can override the floor per call.
- **`eps` is threaded uniformly through the whole energy graph** (`bond_energy`,
  `angle_energy`, `torsion_energy`, `dihedral_phi`, `lj_12_6`, `coulomb_plain`,
  `coulomb_dsf_pair`, `exception_energy`, the dense/pair nonbonded paths, and
  `total_energy_fn`), so one `eps` controls every floor; previously
  `_nonbonded_dense` exposed an `eps` it did not fully apply.
- The LJ soft-core floor fraction is now a named constant (`_LJ_FLOOR_FRAC`)
  rather than a magic literal, and `k_e` defaults to `ONE_4PI_EPS0` on
  `coulomb_plain`/`coulomb_dsf_pair` (matching `DSFParams`/`NonbondedSet`).

### Documentation

- Documented the NamedTuple-vs-dataclass convention (NamedTuple for pytree value
  types in the differentiable core; frozen dataclass for host-side records/config)
  and the single-`EPS` rule in `CLAUDE.md`.

## [0.1.0] - 2026-06-21

First tagged release: a runnable, validated, differentiable MD engine. `mdfs`
simulates from a PDB end to end (add hydrogens -> assign Amber ff19SB -> minimize
-> NVE/NVT, vacuum or periodic) with forces from `jax.grad`, validated against
OpenMM to machine precision (minus CMAP). Small/medium-system scope; see the
README "Limitations".

### Performance

- **LINCS bond constraints** (`mdfs.constraints`: `setup_hbond_constraints`,
  `apply_position_constraint`/`apply_velocity_constraint`) with RATTLE
  velocity-Verlet and constrained BAOAB. Constraining X-H bonds gives a robust
  2 fs timestep, and 4 fs combined with HMR (~2,200 ns/day on poly_A). Non-iterative
  4th-order matrix expansion + one length correction (JIT-friendly); temperature
  uses `constrained_dof` = 3N - K. See `examples/nvt_constraints.py`.
- **Hydrogen mass repartitioning** (`repartition_hydrogen_masses`) moves mass onto
  hydrogens so dt = 2 fs is stable without constraints, ~4x more ns/day (poly_A:
  ~400 -> ~1,400 ns/day). Mass-conserving; see `examples/nvt_hmr.py`.
- **Dense (N, N) nonbonded path, now the default.** Forces come from `jax.grad`
  of the energy; with a pair list the gradient must scatter-add O(N^2) pair
  contributions onto atoms, which is very slow on GPU. The dense formulation
  builds pairwise terms by broadcasting and reduces along an axis (no scatter),
  giving 3.4x–~2,600x faster dynamics (e.g. 2,060 atoms: ~0.1 -> 265 ns/day) and
  making the GPU the fastest backend. Pass an explicit pair list / neighbor list
  for the O(N) pair-list path on larger systems. See `benchmarks/`.

### Fixed

- **HMR + LINCS no longer silently selects zero constraints.** Hydrogen detection
  keyed off the integration masses, so HMR-inflated H (3.024 amu) exceeded the
  threshold and no bonds were constrained. `setup_hbond_constraints` now takes
  `selection_masses` (pass the pre-HMR masses); `select_hbond_constraints` warns
  when it finds no hydrogen bonds.
- **Dihedral force is finite at exact collinearity** (unnormalized Blondel-Karplus
  with an `atan2` degeneracy guard; previously `atan2(0,0)` produced NaN forces).
- **Neighbor-list rebuild trigger uses the minimum image**, so a periodic box-face
  crossing no longer forces a spurious O(N^2) rebuild every step.
- **Constraint-aware reporting/sampling.** `EnergyLogger` accepts `constraints` to
  use `3N-K` dof; `maxwell_boltzmann_velocities` accepts `constraints`/`positions`
  to project the initial velocities; LJ cutoff is energy-shifted by default.
- **Force-field loading now works.** `params.py` was rewritten to read
  fully-resolved parameters from `ForceField.createSystem` via OpenMM's public
  API instead of reverse-engineering private internals (which were incompatible
  with OpenMM 8.x). This unblocks every downstream step.
- **Physical units.** The Langevin thermostat now uses the correct Boltzmann
  constant and electrostatics use the correct Coulomb constant
  (`mdfs.constants`); the previous reduced-unit defaults (`kB = 1`, `k_e = 1`)
  produced unphysical temperatures and forces.
- **Per-atom masses** are taken from the force field instead of a single scalar.
- **NaN-safe angle/dihedral gradients** via `atan2` with softened norms.
- **`run()` drives NVE correctly** (NVE vs Langevin dispatch fixed).
- **Packaging:** subpackages now ship correctly (`ffxml`, `utils` packages).

### Added

- Improper torsions and exception-based 1-4 interactions (matching OpenMM).
- Energy minimization (`steepest_descent`, BFGS `minimize_energy`).
- Trajectory and energy reporters (`TrajectoryRecorder`, `EnergyLogger`).
- Maxwell-Boltzmann velocity sampling and kinetic-energy/temperature helpers.
- Physics test suite validated against OpenMM, plus a poly_A end-to-end regression.
- House-style tooling: Makefile, strict ruff/mypy/bandit, pre-commit, CI, docs.

### Removed

- AlphaFold-derived `common/` modules (license-incompatible, unused) and the
  superseded bond-graph `topology.py`.
- `uv` as a runtime dependency (it is a dev/installer tool).

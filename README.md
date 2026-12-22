# mdfs

**Molecular dynamics from scratch** -- a small, JAX-based, *differentiable* MD
engine. Energy terms are written explicitly and forces come from `jax.grad`.
OpenMM assigns force-field parameters (Amber ff19SB) and adds hydrogens; MDTraj
handles trajectory output.

[![CI](https://github.com/FridrichMethod/mdfs/actions/workflows/ci.yml/badge.svg)](https://github.com/FridrichMethod/mdfs/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg?logo=python&logoColor=white)](https://www.python.org/downloads/release/python-3120/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://img.shields.io/badge/mypy-checked-blue.svg)](https://mypy-lang.org/)

> **Author:** [Zhaoyang Li](mailto:zhaoyangli@stanford.edu)

## Contents

- [Installation](#installation)
- [Quickstart](#quickstart)
- [Layout](#layout)
- [Units](#units)
- [Limitations](#limitations)
- [See also](#see-also)

## Installation

`mdfs` uses a `uv`-managed virtual environment (`.venv`, Python 3.12). The GPU
path is JAX (`jax[cuda12]`); OpenMM runs on CPU.

```bash
# One-shot (creates .venv, installs the package + dev tools + CUDA JAX):
make venv

# Or manually:
uv venv .venv --python 3.12
uv pip install -p .venv/bin/python -e ".[dev,mypy]" "jax[cuda12]"
```

Verify the GPU is visible:

```bash
.venv/bin/python -c "import jax; print(jax.devices())"
```

For a CPU-only setup, drop `"jax[cuda12]"`.

## Quickstart

Run a short vacuum simulation of the bundled polyalanine and write a trajectory
and energy log:

```python
import jax
import mdfs

jax.config.update("jax_enable_x64", True)  # float64; JAX defaults to float32
mdfs.configure_logging()  # show progress

# PDB -> add hydrogens -> resolve ff19SB parameters via OpenMM
sp, openmm_top = mdfs.system_params_from_pdb("assets/poly_A.pdb")

bonded = mdfs.to_bonded_set(sp)
nonbonded = mdfs.to_nonbonded_set(sp)  # dense (N, N) path (fast forces; default)
energy_fn, _, _ = mdfs.make_energy_fn(None, bonded, nonbonded)

# Relax the structure before dynamics
R0 = mdfs.minimize_energy(energy_fn, jax.numpy.asarray(sp.positions)).positions

# NVT (Langevin) dynamics at 300 K
key = jax.random.PRNGKey(0)
V0 = mdfs.maxwell_boltzmann_velocities(key, sp.masses, 300.0, sp.n_atoms)
state, step = mdfs.simulate_langevin(
    R0, V0, box=None, bonded=bonded, nonbonded=nonbonded,
    dt=0.0005, mass=sp.masses, gamma=2.0, temperature=300.0,
)

traj = mdfs.TrajectoryRecorder(mdfs.mdtraj_topology_from_openmm(openmm_top))
log = mdfs.EnergyLogger(energy_fn, sp.masses)
mdfs.run(step, state, 2000, key=jax.random.PRNGKey(1),  # use a new key for every run()
         report_interval=50, callback=mdfs.combine_callbacks(traj, log))

traj.save("poly_A.xtc")
log.save_csv("poly_A_energy.csv")
```

The logged temperature first drops to about 160 K, because the minimized structure
absorbs half of the kinetic energy. It takes about 2 ps to reach 300 K, longer than this
1 ps run.

A complete walkthrough is in `notebooks/md_simulation.ipynb`. It needs the `notebook`
extra (Jupyter and Matplotlib):

```bash
uv pip install -p .venv/bin/python -e ".[notebook]"
```

## Examples and benchmarks

[`examples/`](examples) has runnable scripts covering each configuration — NVE/NVT,
vacuum/periodic, minimization, and differentiating through a trajectory (see
[`examples/README.md`](examples/README.md)).
[`benchmarks/`](benchmarks) measures throughput and size scaling
(see [`benchmarks/README.md`](benchmarks/README.md)).

## Layout

```
src/mdfs/      package (see AGENTS.md for a module-by-module map)
assets/        poly_A.pdb test system
notebooks/     end-to-end demo
tests/         mirrors src/ (+ regressions/ for the poly_A e2e)
```

## Units

OpenMM/Amber units throughout: length **nm**, time **ps**, mass **amu**, energy
**kJ/mol**, charge **e**. See `src/mdfs/constants.py`.

## Limitations

- **No CMAP.** In ff19SB, CMAP is the backbone phi/psi torsion potential of the
  non-terminal residues (their cosine terms are zero), so default runs do not reproduce
  ff19SB backbone conformational preferences. For a force field that mdfs covers fully,
  pass `ffxml="amber14/protein.ff14SB.xml"` (ships with OpenMM). All other bonded
  (incl. impropers) and nonbonded terms are implemented: in float64, energies and forces
  match an OpenMM `NoCutoff` system to about 1e-11 relative *minus the CMAP term*.
- **Unsupported systems are rejected.** Reading an OpenMM `System` raises `ValueError` if
  it has constraints, virtual sites, massless atoms, or force classes that mdfs does not
  implement (for example those of CHARMM36 or implicit solvent).
- **Water is flexible.** Its bonds and angle stay harmonic. LINCS can constrain the O-H
  bonds but not the H-O-H angle, so rigid water models are not reproduced.
- **Electrostatics:** plain Coulomb in vacuum (no cutoff); a damped-shifted-force
  (DSF) option is provided for cutoff/periodic use. No Ewald/PME.
- **Timestep.** Unconstrained, use a small timestep (`dt = 0.0005 ps`). For larger
  steps: hydrogen mass repartitioning (`mdfs.repartition_hydrogen_masses`) runs at
  `dt = 0.002 ps`, or LINCS H-bond constraints (`mdfs.setup_hbond_constraints`,
  RATTLE/constrained-BAOAB) give a robust `dt = 0.002 ps` and, combined with HMR,
  `dt = 0.004 ps` (the fastest configuration; see `benchmarks/`). With HMR, pass the
  pre-HMR masses as `selection_masses`. See `examples/nvt_hmr.py` and
  `examples/nvt_constraints.py`. The reported temperature reads low at large steps: for
  poly_A at a 300 K target, about 285-290 K at 2 fs and 268 K at 4 fs. Positions are
  still sampled accurately, so do not raise the target to compensate.
- **Precision.** JAX defaults to float32, which is faster on GPU and fine for short runs;
  the Quickstart and the examples enable float64. The OpenMM agreement above assumes
  float64. In float32 the accumulated time drifts (by 1-2% over 1 ns at
  `dt = 0.0005 ps`), but `step * dt` is exact.
- **Small/medium-system scope.** Forces come from `jax.grad` of the energy. The
  default **dense (N, N)** nonbonded path makes that gradient a fast GPU reduction
  (e.g. ~420 ns/day at 100 atoms, ~265 at 2,000, ~75 at 5,000) but uses O(N^2)
  memory, which is practical up to a few thousand atoms; see [`benchmarks/`](benchmarks).
  For larger or solvated systems use OpenMM/GROMACS.
- **Neighbor lists are not updated during a run.** With a list from
  `mdfs.partition.neighbor_list`, the force loop scales with the number of listed pairs,
  but there is no cell list, so each build and the exclusion mask are still O(N^2). The
  stepper keeps the pairs it was built with: once an atom has moved `skin / 2`, call
  `update` and build a new stepper (which recompiles), or new neighbors silently do not
  interact. Also set both `r_cut_lj` and `dsf`, with cutoffs no larger than the `r_cut` of
  the list; otherwise interactions are silently truncated at the list radius.

## See also

- [JAX, M.D.](https://github.com/google/jax-md) -- differentiable, hardware-accelerated MD
- [OpenMM](https://github.com/openmm/openmm) -- high-performance MD toolkit
- [MDTraj](https://github.com/mdtraj/mdtraj) -- MD trajectory analysis

# Examples

Runnable demos covering the MD configurations mdfs implements. Run from the repo
root with the project's `.venv`:

```bash
.venv/bin/python examples/<name>.py
```

| Example | Ensemble | PBC | Nonbonded | Shows |
| --- | --- | --- | --- | --- |
| [`minimize.py`](minimize.py) | n/a | n/a | plain | steepest-descent vs L-BFGS minimization |
| [`nve_vacuum.py`](nve_vacuum.py) | NVE | no | plain LJ+Coulomb, dense | velocity-Verlet; energy conservation |
| [`nvt_vacuum.py`](nvt_vacuum.py) | NVT | no | plain LJ+Coulomb, dense | Langevin BAOAB; reporters (XTC + energy CSV) |
| [`nvt_periodic.py`](nvt_periodic.py) | NVT | yes | DSF + LJ cutoff, MIC | periodic box, damped-shifted-force electrostatics |
| [`nvt_hmr.py`](nvt_hmr.py) | NVT | no | plain LJ+Coulomb, dense | hydrogen mass repartitioning -> dt = 2 fs (~4× faster) |
| [`nvt_constraints.py`](nvt_constraints.py) | NVT | no | plain LJ+Coulomb, dense | LINCS H-bond constraints (RATTLE/BAOAB) -> dt = 2 fs |
| [`differentiate_trajectory.py`](differentiate_trajectory.py) | NVE | no | plain LJ+Coulomb, dense | gradient through 20 steps with respect to a charge scale and the initial positions |

All examples use the bundled `assets/poly_A.pdb` (10-residue polyalanine, 103 atoms
after adding hydrogens) and run on whatever device JAX selects (`JAX_PLATFORMS=cpu`
to force CPU). `float64` is enabled in the examples for accurate energetics.

Expected output (indicative; hydrogens are placed randomly, so every run differs a little):

- `minimize.py`: L-BFGS converges to about -605 to -620 kJ/mol; the 500 steepest-descent
  steps reach about 100 kJ/mol.
- `nve_vacuum.py`: total-energy rms fluctuation of 0.1 to 0.2 kJ/mol over 2 ps.
- NVT with dt = 0.5 fs (`nvt_vacuum.py`, `nvt_periodic.py`): mean temperature of about 285
  to 300 K.
- NVT with dt = 2 fs (`nvt_hmr.py`, `nvt_constraints.py`): mean temperature of about 265 to
  295 K.
- `differentiate_trajectory.py`: autodiff and finite differences agree to about six digits.

The NVT target is 300 K. These runs last only 2 to 4 ps, so the printed mean scatters by
several kelvin. The kinetic temperature also reads low at larger timesteps: for poly_A, long
runs average about 285 to 290 K at 2 fs. Positions are still sampled accurately, so do not
raise the target to compensate.

See [`../benchmarks/`](../benchmarks) for throughput and size-scaling numbers.

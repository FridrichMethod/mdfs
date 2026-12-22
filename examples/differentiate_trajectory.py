"""Gradient of an observable through a short poly_A trajectory.

Differentiates the radius of gyration after 20 NVE steps with respect to a charge
scaling factor and the initial positions, and checks both against finite differences.
Reverse mode keeps every step in memory, so this suits short trajectories only.

Run:
    python examples/differentiate_trajectory.py
"""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)  # finite differences need the precision

import jax.numpy as jnp

import mdfs
from mdfs.paths import REPO_ROOT


def main() -> None:
    sp, _ = mdfs.system_params_from_pdb(REPO_ROOT / "assets" / "poly_A.pdb")
    bonded = mdfs.to_bonded_set(sp)
    nonbonded = mdfs.to_nonbonded_set(sp)
    mass = jnp.asarray(sp.masses)
    R0 = jnp.asarray(sp.positions)
    V0 = mdfs.maxwell_boltzmann_velocities(jax.random.PRNGKey(0), mass, 300.0, sp.n_atoms)

    def final_rg(scale: jax.Array | float, R_init: jax.Array) -> jax.Array:
        # Rebuild the parameter set from the scalar here: jax.grad rejects a whole set, since
        # its index arrays are integers (unless allow_int=True). The 1-4 pairs hold their own
        # charge products, so scale exc_qq with q, or the gradient leaves them out.
        nb = nonbonded._replace(q=scale * nonbonded.q, exc_qq=scale**2 * nonbonded.exc_qq)
        state, step = mdfs.simulate_nve(R_init, V0, None, bonded, nb, dt=0.0005, mass=mass)
        R = mdfs.run(step, state, n_steps=20).R
        center = mass @ R / mass.sum()
        return jnp.sqrt(mass @ jnp.sum((R - center) ** 2, axis=1) / mass.sum())

    rg, (d_scale, d_R0) = jax.value_and_grad(final_rg, argnums=(0, 1))(1.0, R0)

    h = 1e-4
    fd_scale = (final_rg(1.0 + h, R0) - final_rg(1.0 - h, R0)) / (2 * h)
    dR = jnp.zeros_like(R0).at[0, 0].set(h)  # x of the first atom
    fd_x0 = (final_rg(1.0, R0 + dR) - final_rg(1.0, R0 - dR)) / (2 * h)

    print(f"radius of gyration after 20 steps (10 fs) = {rg:.4f} nm")
    print(f"  d/d(charge scale): autodiff {d_scale: .6e}, finite difference {fd_scale: .6e}")
    print(f"  d/d(R0[0, 0]):     autodiff {d_R0[0, 0]: .6e}, finite difference {fd_x0: .6e}")


if __name__ == "__main__":
    main()

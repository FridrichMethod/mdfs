"""Displacement and shift functions for free (vacuum) and periodic (MIC) space."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from mdfs.types import DisplacementFn, ShiftFn


def free() -> tuple[DisplacementFn, ShiftFn]:
    """Unbounded Euclidean space (no PBC)."""

    def displacement_fn(Ra: jax.Array, Rb: jax.Array) -> jax.Array:
        return Rb - Ra

    def shift_fn(R: jax.Array, dR: jax.Array) -> jax.Array:
        return R + dR

    return displacement_fn, shift_fn


def periodic(box: jax.Array) -> tuple[DisplacementFn, ShiftFn]:
    """Orthorhombic periodic space with the Minimum-Image Convention (MIC).

    ``box`` is shape (D,) with side lengths (e.g., ``jnp.array([Lx, Ly, Lz])``) in nm.

    - displacement_fn returns the nearest-image displacement.
    - shift_fn drifts positions **without** wrapping them. Bonded terms and constraints
      use raw coordinate differences, so wrapping atoms one by one would tear apart any
      molecule that crosses a box face. Start from whole molecules, and use :func:`wrap`
      only on coordinates meant for output.

    Note: For MIC to be valid, short-range cutoffs should satisfy r_cut <= min(box)/2.
    """
    box = jnp.asarray(box)
    inv_box = 1.0 / box

    def displacement_fn(Ra: jax.Array, Rb: jax.Array) -> jax.Array:
        # nearest-image displacement for orthorhombic boxes
        dR = Rb - Ra
        return dR - box * jnp.round(dR * inv_box)

    def shift_fn(R: jax.Array, dR: jax.Array) -> jax.Array:
        return R + dR

    return displacement_fn, shift_fn


def wrap(R: jax.Array, box: jax.Array) -> jax.Array:
    """Wrap coordinates atom by atom into [0, L) under orthorhombic PBC, for output only.

    Do not simulate from the result: molecules that straddle a box face are split.
    """
    box = jnp.asarray(box)
    inv_box = 1.0 / box
    return R - box * jnp.floor(R * inv_box)

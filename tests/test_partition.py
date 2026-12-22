"""Tests for the neighbor-pair providers."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from mdfs.partition import all_pairs, neighbor_list
from mdfs.space import free, periodic, wrap


def test_all_pairs_count_and_content():
    n = 6
    pairs = np.array(all_pairs(n))
    assert pairs.shape == (n * (n - 1) // 2, 2)
    assert np.all(pairs[:, 0] < pairs[:, 1])
    # all unique unordered pairs present
    s = {tuple(p) for p in pairs}
    assert len(s) == n * (n - 1) // 2


def test_neighbor_list_prunes_by_cutoff():
    disp, _ = free()
    R = jnp.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [5.0, 0.0, 0.0]])
    fns = neighbor_list(disp, r_cut=1.0, skin=0.2)
    nbrs = fns.allocate(R)
    pairs = {tuple(p) for p in np.array(nbrs.pairs)}
    assert (0, 1) in pairs  # within cutoff+skin
    assert (0, 2) not in pairs  # far apart


def test_neighbor_list_update_keeps_when_static():
    disp, _ = free()
    R = jnp.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    fns = neighbor_list(disp, r_cut=1.0, skin=0.2)
    nbrs = fns.allocate(R)
    nbrs2 = fns.update(R, nbrs)  # no movement -> unchanged
    assert np.array_equal(np.array(nbrs.pairs), np.array(nbrs2.pairs))


def test_neighbor_list_rebuilds_after_half_skin_move():
    box = jnp.array([3.0, 3.0, 3.0])
    disp, _ = periodic(box)
    fns = neighbor_list(disp, r_cut=0.8, skin=0.4)  # list radius 1.2 nm, rebuild after 0.2 nm
    R = jnp.array([[0.1, 1.5, 1.5], [1.6, 1.5, 1.5], [2.9, 1.5, 1.5]])
    nbrs = fns.allocate(R)
    assert {tuple(p) for p in np.array(nbrs.pairs)} == {(0, 2)}  # neighbors through the box face
    nbrs = fns.update(R.at[1, 0].set(1.85), nbrs)  # 1-2 distance shrinks from 1.3 to 1.05 nm
    assert {tuple(p) for p in np.array(nbrs.pairs)} == {(0, 2), (1, 2)}
    assert float(nbrs.ref_R[1, 0]) == pytest.approx(1.85)  # the new reference


def test_neighbor_list_no_spurious_rebuild_on_pbc_wrap():
    # An atom crossing a box face wraps by ~L in raw coords but moves little under MIC;
    # the rebuild trigger must use MIC so it does not rebuild every boundary crossing.
    box = jnp.array([3.0, 3.0, 3.0])
    disp, _ = periodic(box)
    fns = neighbor_list(disp, r_cut=0.8, skin=0.4)  # rebuild threshold = 0.2 nm
    R = jnp.array([[0.1, 1.5, 1.5], [1.5, 1.5, 1.5]])
    nbrs = fns.allocate(R)
    # wraps to ~2.95; the minimum-image move is only 0.15 nm
    R2 = wrap(R + jnp.array([[-0.15, 0.0, 0.0], [0.0, 0.0, 0.0]]), box)
    nbrs2 = fns.update(R2, nbrs)
    assert np.array_equal(np.asarray(nbrs2.ref_R), np.asarray(R))  # no spurious rebuild

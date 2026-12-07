# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests of finn.util.taps, the code generator of the banked input_gen."""

import pytest

import math
import numpy as np

from finn.util import taps

INNER_SHUFFLES = [
    (8, 3, 4),
    (8, 4, 4),
    (8, 6, 4),
    (12, 8, 4),
    (16, 12, 8),
    (8, 5, 8),
    (16, 6, 8),
    (4, 7, 2),
    (6, 4, 2),
    (16, 16, 8),
    (16, 16, 16),
    (32, 24, 8),
    (9, 12, 3),
    (15, 20, 5),
    (6, 9, 3),
]
LANES = [
    (6, 6, 1, 3, 3, 1, 1, 1, 1, 2),
    (9, 9, 3, 3, 3, 2, 2, 1, 1, 2),
    (8, 10, 2, 3, 2, 1, 2, 2, 2, 2),
    (12, 9, 1, 3, 2, 1, 2, 2, 3, 3),
    (5, 8, 2, 1, 1, 1, 1, 1, 1, 4),
    (10, 10, 4, 5, 5, 1, 1, 1, 1, 2),
]


def members() -> list[taps.Spec]:
    return [taps.inner_shuffle_spec(*a) for a in INNER_SHUFFLES] + [
        taps.lanes_spec(*a) for a in LANES
    ]


@pytest.mark.parametrize("r,j,s", INNER_SHUFFLES)
def test_taps_inner_shuffle_mapping(r, j, s):
    # S banks; with a skew, its modulus is gcd(J, S), and the bank digit
    # alone determines the bank rows
    spec = taps.inner_shuffle_spec(r, j, s)
    bm = taps.search(spec)
    assert bm is not None and bm.nb == s and bm.k == 1
    if bm.skew:
        assert bm.gm == math.gcd(j, s)
    assert taps.phase_mask(spec, bm) == 2


@pytest.mark.parametrize("spec", members(), ids=str)
def test_taps_mapping_is_conflict_free_with_rotation_and_phase(spec):
    bm = taps.search(spec)
    assert bm is not None
    frames = taps.full_period_frames(spec, bm)
    assert taps.conflict(spec, bm, frames) is None
    assert taps.constant_delta(spec, bm, frames)
    mask = taps.phase_mask(spec, bm)
    assert mask is not None and taps.phase_ok(spec, bm, mask, frames)


def test_taps_conflict_detection():
    # a transpose read with one bank per beat cannot work in a single bank row
    spec = taps.inner_shuffle_spec(8, 4, 4)
    assert taps.conflict(spec, taps.BankMap(4, 1, 0, 1, 4), 3) == "read conflict at beat 0"
    assert taps.conflict(spec, taps.BankMap(4, 4, 0, 1, 4), 3) is not None
    # the same atom twice in a beat has no mapping at all
    assert taps.search(taps.Spec(16, 1, ((8, 1),), ((2, 0),))) is None


@pytest.mark.parametrize("spec", members()[::3], ids=str)
@pytest.mark.parametrize("addr_reg", [False, True])
def test_taps_capacity_is_minimal_and_stall_free(spec, addr_reg):
    cap = taps.stall_free_cap(spec, addr_reg)
    lat, fp_delay = 1, 1 + addr_reg
    ref = taps.schedule(spec, 1 << 40, 4, lat, fp_delay)
    assert np.array_equal(taps.schedule(spec, cap, 4, lat, fp_delay), ref)
    try:
        slower = not np.array_equal(taps.schedule(spec, cap - 1, 4, lat, fp_delay), ref)
    except RuntimeError:
        slower = True
    assert slower


def test_taps_generics():
    g = taps.generics(taps.inner_shuffle_spec(16, 12, 8))
    assert {k: g[k] for k in ("NB", "K", "SKEW", "Q", "G", "PHASE")} == dict(
        NB=8, K=1, SKEW=1, Q=3, G=4, PHASE=2
    )
    assert g["ROW_OR"] == 0 and g["ADDR_REG"] == 0 and g["CAP"] > 0
    # power-of-two transposes need no carry into the base row
    assert taps.generics(taps.inner_shuffle_spec(16, 16, 16))["ROW_OR"] == 1
    with pytest.raises(ValueError):
        taps.generics(taps.Spec(16, 1, ((16, 1),)))
    with pytest.raises(ValueError):
        taps.lanes_spec(6, 6, 1, 3, 3, 1, 1, 1, 1, 3)

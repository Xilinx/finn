# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Run finn-rtllib/input_gen/tb/input_gen_taps_tb.sv in xsim for parallel-tap
specifications with the bank mapping, phase and capacity finn.util.taps
derives: InnerShuffle transposes (also against the dedicated inner_shuffle),
depthwise pixel lanes and parallel windows. With full-rate handshakes, the
testbench also checks that the capacity is stall-free."""

import pytest

import os
import re

from finn.util import taps
from finn.util.basic import make_build_dir, robust_rmtree
from finn.util.launcher import run_tool

RTLLIB = os.path.join(os.environ["FINN_ROOT"], "finn-rtllib")
SOURCES = [
    "input_gen/hdl/input_gen.sv",
    "skid/skid.sv",
    "fifo/hdl/fifo.sv",
    "inner_shuffle/elasticmem.sv",
    "inner_shuffle/inner_shuffle.sv",
    "input_gen/tb/input_gen_taps_tb.sv",
]


def inner_shuffle(r, j, s, dut=0):
    "InnerShuffle (R, J) -> (J, R) with S elements per beat (testbench MODE 1)."
    return taps.inner_shuffle_spec(r, j, s), {"MODE": 1, "DUT": dut, "R": r, "J": j, "S": s}


def lanes(h, w, cf, kh, kw, sh, sw, dh, dw, n_lanes):
    "Depthwise pixel lanes (testbench MODE 2)."
    geometry = dict(H=h, W=w, CF=cf, KH=kh, KW=kw, SH=sh, SW=sw, DH=dh, DW=dw, L=n_lanes)
    return taps.lanes_spec(h, w, cf, kh, kw, sh, sw, dh, dw, n_lanes), {"MODE": 2, **geometry}


def window(h, w, kh, kw, s, d, par_rows):
    """A window of kernel rows (par_rows) or of kernel columns per beat over a
    single-channel feature map, through the generic nest (testbench MODE 0)."""
    oh, ow = (h - (kh - 1) * d - 1) // s + 1, (w - (kw - 1) * d - 1) // s + 1
    seq = [(oh, s * w), (ow, s)]
    if par_rows:
        par = [(kh, d * w), (kw, d)]
    else:
        seq.append((kh, d * w))
        par = [(kw, d)]
    spec = taps.Spec(h * w, 1, tuple(seq), tuple(par))
    generics = {
        "MODE": 0,
        "NEST_I": 1,
        "NEST_FM_SIZE": h * w,
        "NEST_D": len(seq),
        "PAR_P": len(par),
    }
    for n, (dim, coef) in enumerate(seq):
        generics[f"NEST_DIM{n}"], generics[f"NEST_COEF{n}"] = dim, coef
    for n, (dim, coef) in enumerate(par):
        generics[f"PAR_DIM{n}"], generics[f"PAR_COEF{n}"] = dim, coef
    return spec, generics


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(inner_shuffle(8, 3, 4), id="is-r8-j3-s4"),
        pytest.param(inner_shuffle(8, 4, 4), id="is-r8-j4-s4"),
        pytest.param(inner_shuffle(16, 12, 8), id="is-r16-j12-s8"),
        pytest.param(inner_shuffle(16, 16, 16), id="is-r16-j16-s16"),
        pytest.param(inner_shuffle(6, 4, 2, dut=1), id="is-r6-j4-s2-dedicated"),
        pytest.param(lanes(6, 6, 1, 3, 3, 1, 1, 1, 1, 2), id="lanes-6x6-k3-L2"),
        pytest.param(lanes(9, 9, 3, 3, 3, 2, 2, 1, 1, 2), id="lanes-9x9-cf3-s2-L2"),
        pytest.param(lanes(12, 9, 1, 3, 2, 1, 2, 2, 3, 3), id="lanes-12x9-d2x3-L3"),
        pytest.param(lanes(10, 10, 4, 5, 5, 1, 1, 1, 1, 2), id="lanes-10x10-cf4-k5-L2"),
        pytest.param(window(7, 9, 3, 3, 1, 1, False), id="window-kw"),
        pytest.param(window(8, 9, 3, 3, 1, 1, True), id="window-khkw"),
    ],
)
@pytest.mark.parametrize("full_rate", [False, True])
@pytest.mark.fpgadataflow
@pytest.mark.vivado
def test_fpgadataflow_input_gen_taps_rtl(case, full_rate, finn_test_seed):
    spec, generics = case
    generics = {
        **generics,
        "FRAMES": 3,
        "SEED": finn_test_seed % (1 << 31),
        "FULL_RATE": int(full_rate),
    }
    if generics.get("DUT", 0) == 0:
        generics.update(taps.generics(spec))

    sim_dir = make_build_dir("input_gen_taps_tb_")
    with open(os.path.join(sim_dir, "tb.prj"), "w") as f:
        for src in SOURCES:
            f.write("sv work %s/%s\n" % (RTLLIB, src))
    cmd = ["xelab", "-relax", "-prj", "tb.prj", "work.input_gen_taps_tb", "-s", "tb", "-R"]
    for name, value in generics.items():
        cmd += ["-generic_top", f"{name}={value}"]
    # transcript outside sim_dir, simulator log from sim_dir, as in
    # test_fpgadataflow_input_gen_rtl (tool dispatchers copying directories)
    log_dir = make_build_dir("input_gen_taps_tb_log_")
    run_tool(
        cmd,
        cwd=sim_dir,
        replay=os.path.join(sim_dir, "sim.sh"),
        transcript=os.path.join(log_dir, "sim"),
    )
    with open(os.path.join(sim_dir, "xsim.log")) as f:
        log = f.read()

    results = re.findall(r"^RESULT (PASS|FAIL) ", log, re.MULTILINE)
    assert results == ["PASS"], log[-3000:]
    assert re.search(r"^(Error|Fatal):", log, re.MULTILINE) is None, log[-3000:]
    robust_rmtree(sim_dir)
    robust_rmtree(log_dir)

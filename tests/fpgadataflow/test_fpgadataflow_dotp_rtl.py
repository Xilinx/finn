# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Run the self-checking testbenches of finn-rtllib/dotp in xsim.

The dot-product library is not used by a FINN operator yet (DotProd follows);
these testbenches are its regression net:

- ``dotp_add_multi_tb``: the pipelined multi-input adder,
- ``dotp_tb``: the lane-sliced core, dense and pixel-lane operand packing,
- ``dotp_8sx9_dsp58_tb``: the DSP58 INT8 core,
- ``dotp_axi_tb``: the AXI-Stream wrapper, dense, per-channel, pixel lanes,
  tiled and pumped, on DSP48E1, DSP48E2 and DSP58,
- ``dotp_mvu_tb``: the equivalence with ``mvu_vvu_axi`` on the configurations
  of ``finn-rtllib/mvu/tb/mvu_axi_tb.sv`` and ``vvu_axi_tb.sv``, outputs and
  output beat cycles at full rate,
- ``colbuf_window_tb`` (finn-rtllib/window): the column buffers serving the
  dense windows of DotProd, against im2col under random gaps and
  backpressure, and their cycles at full rate against
  ``finn.util.window.Window.colbuf_run``.
"""

import pytest

import os
import re

from finn.util.basic import make_build_dir, robust_rmtree
from finn.util.launcher import run_tool
from finn.util.window import Window

RTLLIB = os.path.join(os.environ["FINN_ROOT"], "finn-rtllib")


def _hdl(lib: str, *names: str) -> list:
    return [os.path.join(RTLLIB, lib, "hdl", name) for name in names]


DOTP_CORE = _hdl("dotp", "dotp_pkg.sv", "dotp_add_multi.sv", "dotp.sv")
DOTP_AXI = (
    DOTP_CORE
    + _hdl("dotp", "dotp_8sx9_dsp58.sv")
    + [os.path.join(RTLLIB, "skid", "skid.sv")]
    + _hdl("dotp", "dotp_weights_tile.sv", "dotp_axi.sv")
)
MVU = [
    os.path.join(RTLLIB, "mvu", name)
    for name in [
        "mvu_pkg.sv",
        "add_multi.sv",
        "mvu.sv",
        "mvu_vvu_8sx9_dsp58.sv",
        "replay_buffer.sv",
        "weights_buff_tile.sv",
        "mvu_vvu_axi.sv",
    ]
]

# testbench -> design sources
TESTBENCHES = {
    "dotp_add_multi_tb": _hdl("dotp", "dotp_pkg.sv", "dotp_add_multi.sv"),
    "dotp_tb": DOTP_CORE,
    "dotp_8sx9_dsp58_tb": _hdl("dotp", "dotp_8sx9_dsp58.sv"),
    "dotp_axi_tb": DOTP_AXI,
    "dotp_mvu_tb": MVU
    + _hdl("input_gen", "input_gen.sv")
    + DOTP_AXI
    + [os.path.join(RTLLIB, "dotp", "tb", "dotp_mvu_axi.sv")],
    "colbuf_window_tb": _hdl("delay", "delay.sv") + _hdl("window", "colbuf_window.sv"),
}
# library of a testbench outside dotp
TB_LIB = {"colbuf_window_tb": "window"}


@pytest.mark.parametrize("tb", list(TESTBENCHES))
@pytest.mark.fpgadataflow
@pytest.mark.vivado
def test_fpgadataflow_dotp_rtl(tb: str):
    sources = TESTBENCHES[tb] + [os.path.join(RTLLIB, TB_LIB.get(tb, "dotp"), "tb", tb + ".sv")]
    glbl = os.path.join(os.environ["XILINX_VIVADO"], "data/verilog/src/glbl.v")

    sim_dir = make_build_dir(tb + "_")
    with open(os.path.join(sim_dir, "tb.prj"), "w") as f:
        for src in sources:
            f.write("sv work %s\n" % src)
        f.write("verilog work %s\n" % glbl)
    # The transcript goes outside sim_dir: a tool dispatcher may run xelab in a
    # copy of its working directory and copy that back afterwards, which would
    # replace the transcript written meanwhile by its stale copy (finn-lsf).
    log_dir = make_build_dir(tb + "_log_")
    run_tool(
        ["xelab", "-relax", "-prj", "tb.prj", "-L", "unisims_ver"]
        + ["work." + tb, "work.glbl", "-s", "tb", "-R"],
        cwd=sim_dir,
        replay=os.path.join(sim_dir, "sim.sh"),
        transcript=os.path.join(log_dir, "sim"),
    )
    # Read the simulator's own log rather than the transcript: a tool dispatcher may
    # hand back the tool's standard output incompletely, but it copies the working
    # directory back.
    with open(os.path.join(sim_dir, "xsim.log")) as f:
        log = f.read()

    results = re.findall(r"^RESULT (PASS|FAIL)\b.*$", log, re.MULTILINE)
    assert results == ["PASS"], log[-3000:]
    checks = re.search(r"^RESULT PASS checks=(\d+)$", log, re.MULTILINE)
    assert checks is not None and int(checks.group(1)) > 0, log[-3000:]
    assert re.search(r"^(Error|Fatal):", log, re.MULTILINE) is None, log[-3000:]
    if tb == "dotp_mvu_tb":
        # every configuration reports its full-rate output timing against mvu_vvu_axi
        cycles = re.findall(
            r"^CYCLES t=\d+ th=(\d+) first=(\d+)/(\d+) last=(\d+)/(\d+) equal=(\d+)/(\d+)$",
            log,
            re.MULTILINE,
        )
        assert len(cycles) == 26, log[-3000:]
        for th, first_ref, first, last_ref, last, equal, beats in cycles:
            assert first == first_ref and int(last) <= int(last_ref)
            if th == "1":
                assert equal == beats
    if tb == "colbuf_window_tb":
        # every configuration's full-rate cycles per frame as the model's
        cycles = re.findall(
            r"^CYCLES H=(\d+) W=(\d+) KH=(\d+) KW=(\d+) SH=(\d+) SW=(\d+) G=(\d+) NF=(\d+) "
            r"per_frame=(\d+) beats=\d+$",
            log,
            re.MULTILINE,
        )
        assert len(cycles) == 12, log[-3000:]
        for *geo, per_frame in cycles:
            h, w, kh, kw, sh, sw, g, nf = map(int, geo)
            win = Window(h, w, 1, kh, kw, sh, sw, 1, 1, 1, g, nf, colbuf=True)
            assert win.cycles() == int(per_frame), (geo, win.cycles(), per_frame)
    robust_rmtree(sim_dir)
    robust_rmtree(log_dir)

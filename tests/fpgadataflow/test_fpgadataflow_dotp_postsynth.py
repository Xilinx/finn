# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Post-synthesis simulation of dotp_axi.

Synthesizes a dense dotp_axi out of context, writes its functional netlist and
simulates it with ``dotp_postsynth_tb`` against the integer matrix product.
Behavioral simulation cannot catch a wrong configuration of the DSP primitives
(e.g. the INMODE of the DSP58 INT8 mode, #1784); the netlist simulation runs
the unisim models of the primitives the synthesis instantiated.

- ``dsp58``: 6-bit signed activations x 4-bit narrow weights on Versal take the
  INT8 mode (``dotp_8sx9_dsp58``, 3 MACs per slice, chain segments of 3).
- ``dsp48e2``: the same layer on UltraScale+ takes the lane-sliced core ``dotp``.
"""

import pytest

import os
import re

from finn import resources
from finn.util.basic import make_build_dir, robust_rmtree, tcl_list
from finn.util.launcher import run_tool
from finn_test_helpers import prj_word

RTLLIB = resources.path("rtllib")
SOURCES = [
    os.path.join(RTLLIB, "dotp", "hdl", "dotp_pkg.sv"),
    os.path.join(RTLLIB, "dotp", "hdl", "dotp_add_multi.sv"),
    os.path.join(RTLLIB, "dotp", "hdl", "dotp.sv"),
    os.path.join(RTLLIB, "dotp", "hdl", "dotp_8sx9_dsp58.sv"),
    os.path.join(RTLLIB, "skid", "skid.sv"),
    os.path.join(RTLLIB, "dotp", "hdl", "dotp_weights_tile.sv"),
    os.path.join(RTLLIB, "dotp", "hdl", "dotp_axi.sv"),
]
# the parameters of dotp_postsynth_tb (its defaults)
TB_GENERICS = {"PE": 2, "SIMD": 8, "AW": 6, "WW": 4, "ACCU": 18}
# DSP generation -> (part, VERSION, SEGMENTLEN)
TARGETS = {
    "dsp58": ("xcvc1902-vsva2197-2MP-e-S", 3, 3),
    "dsp48e2": ("xczu7ev-ffvc1156-2-e", 2, 0),
}


@pytest.mark.parametrize("target", list(TARGETS))
@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
def test_fpgadataflow_dotp_postsynth(target: str):
    part, version, segmentlen = TARGETS[target]
    tb = TB_GENERICS
    generics = {
        "VERSION": version,
        "ACTIVATION_BROADCASTING": 1,
        "PE": tb["PE"],
        "SIMD": tb["SIMD"],
        "SEGMENTLEN": segmentlen,
        "ACTIVATION_WIDTH": tb["AW"],
        "WEIGHT_WIDTH": tb["WW"],
        "ACCU_WIDTH": tb["ACCU"],
        "NARROW_WEIGHTS": 1,
        "SIGNED_ACTIVATIONS": 1,
        "TH": 1,
        "FORCE_BEHAVIORAL": 0,
    }
    work = make_build_dir("dotp_postsynth_%s_" % target)
    log_dir = make_build_dir("dotp_postsynth_%s_log_" % target)
    with open(os.path.join(work, "synth.tcl"), "w") as f:
        f.write("read_verilog -sv %s\n" % tcl_list(*SOURCES))
        f.write(
            "synth_design -top dotp_axi -part %s -mode out_of_context %s\n"
            % (part, " ".join("-generic %s=%d" % kv for kv in generics.items()))
        )
        f.write("write_verilog -mode funcsim -force netlist.v\n")
    run_tool(
        ["vivado", "-mode", "batch", "-source", "synth.tcl", "-nojournal", "-log", "synth.log"],
        cwd=work,
        replay=os.path.join(work, "synth.sh"),
        transcript=os.path.join(log_dir, "synth"),
    )

    glbl = os.path.join(os.environ["XILINX_VIVADO"], "data/verilog/src/glbl.v")
    tb_src = os.path.join(RTLLIB, "dotp", "tb", "dotp_postsynth_tb.sv")
    with open(os.path.join(work, "tb.prj"), "w") as f:
        f.write("verilog work netlist.v\n")
        f.write("sv work %s\n" % prj_word(tb_src))
        f.write("verilog work %s\n" % prj_word(glbl))
    run_tool(
        ["xelab", "-relax", "-timescale", "1ns/1ps", "-prj", "tb.prj"]
        + ["-L", "unisims_ver", "-L", "unimacro_ver", "-L", "secureip"]
        + sum((["-generic_top", "%s=%d" % kv] for kv in tb.items()), [])
        + ["work.dotp_postsynth_tb", "work.glbl", "-s", "tb", "-R"],
        cwd=work,
        replay=os.path.join(work, "sim.sh"),
        transcript=os.path.join(log_dir, "sim"),
    )
    # the simulator's own log, which a tool dispatcher copies back with the directory
    with open(os.path.join(work, "xsim.log")) as f:
        log = f.read()
    results = re.findall(r"^RESULT (PASS|FAIL)\b.*$", log, re.MULTILINE)
    assert results == ["PASS"], log[-3000:]
    checks = re.search(r"^RESULT PASS checks=(\d+)$", log, re.MULTILINE)
    assert checks is not None and int(checks.group(1)) > 0, log[-3000:]
    assert re.search(r"^(Error|Fatal):", log, re.MULTILINE) is None, log[-3000:]
    robust_rmtree(work)
    robust_rmtree(log_dir)

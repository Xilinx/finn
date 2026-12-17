# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""DotProd_rtl with compressor trees (addMultiImpl = "compressor", the
default) for the fabric additions of the lane-sliced core.

The layers of ``test_fpgadataflow_dotprod`` run in node-level rtlsim and as a
stitched IP against the Python execution. The compressor trees read their
schedules from the project cache of WriteCompressorCache, which PrepareIP
writes: every configuration the HDL elaborates must be a cache hit
(add_multi_comp warns on a miss). Out-of-context synthesis compares the LUTs of the
compressor trees with those of the binary adder trees (dotp_add_multi).
"""

import pytest

import copy
import glob
import json
import numpy as np
import os
import re
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.general import GiveUniqueNodeNames
from test_fpgadataflow_dotprod import CLK_NS, LAYERS, PART, PART_DSP58, _prepare
from test_fpgadataflow_dotprod_stitched import fold, prepare, random_input, run, stitch

import finn.core.onnx_exec as oxe
from finn import resources
from finn.transformation.fpgadataflow.create_stitched_ip import CreateStitchedIP
from finn.transformation.fpgadataflow.prepare_ip import PrepareIP
from finn.transformation.fpgadataflow.prepare_rtlsim import PrepareRTLSim
from finn.transformation.fpgadataflow.set_exec_mode import SetExecMode
from finn.transformation.fpgadataflow.specialize_layers import SpecializeLayers
from finn.util import finnlib
from finn.util.basic import make_build_dir, robust_rmtree
from finn.util.launcher import run_tool
from finn.util.vivado import parse_ooc_synth_results, synth_ooc_utilization
from finn_test_helpers import prj_word

#: The compressor trees in the kernel library: the SV netlist builder, then the
#: VHDL schedule reader and adder (VHDL-2019), instantiated by dotp_add_multi.
COMPRESSOR_FILES = [
    "arith/compressor_pkg.sv",
    "arith/compressor_counters.sv",
    "arith/compressor.sv",
    "arith/schedule_core.vhdl",
    "arith/add_multi_comp.vhdl",
]

compressor_sched = finnlib.load_module("arith/compressor_sched.py")

PART_7SERIES = "xc7z020clg400-1"  # DSP48E1

MISS = "add_multi_comp: no schedule"


def _use_compressor(model, part):
    """The DotProd_rtl node, which takes the compressor trees by default, and
    the configurations of its trees."""
    inst = getCustomOp(model.get_nodes_by_op_type("DotProd_rtl")[0])
    assert inst.get_nodeattr("addMultiImpl") == "compressor"
    configs = inst.get_add_multi_configs(model, part)
    assert configs, "the layer has no compressor trees"
    return inst, configs


def _narrow(model, inp):
    """Narrows the weights of the DotProd node (never the most negative value
    of their type). Returns the reference output of the narrowed layer, by the
    Python execution _prepare checks against ONNX, and the original weights."""
    inst = getCustomOp(model.get_nodes_by_op_type("DotProd")[0])
    name = inst.onnx_node.input[1]
    w = model.get_initializer(name)
    narrowed = np.maximum(w, inst.get_input_datatype(1).min() + 1).astype(np.float32)
    assert (narrowed != w).any(), "the layer's weights are narrow already"
    model.set_initializer(name, narrowed)
    return oxe.execute_onnx(model, inp)[model.graph.output[0].name], w


# (layer, part, narrow): signed (high parts) and unsigned (low parts) trees on
# 7-series, UltraScale+ and Versal; dense, depthwise pixel lanes, SIMD 144;
# narrow weights (one less guard bit, another lane slicing) on UltraScale+
CASES = [
    ("fc", PART, True),
    ("fc", PART_DSP58, False),
    ("fc", PART_7SERIES, False),
    ("fc_th", PART, True),
    ("depthwise_lanes", PART, False),
    ("conv64_s144", PART_DSP58, False),
]


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
@pytest.mark.parametrize(
    "case", CASES, ids=["-".join(c[:2]) + ("-narrow" if c[2] else "") for c in CASES]
)
def test_fpgadataflow_dotprod_compressor(case: tuple[str, str, bool]) -> None:
    name, part, narrow = case
    model, inp, y = _prepare(name)
    if narrow:
        y, wide = _narrow(model, inp)
    simd, pe, th, lanes = LAYERS[name][1]
    inst = getCustomOp(model.get_nodes_by_op_type("DotProd")[0])
    for k, v in dict(SIMD=simd, PE=pe, mem_mode="internal_decoupled").items():
        inst.set_nodeattr(k, v)
    inst.set_nodeattr("preferred_impl_style", "rtl")
    model = model.transform(SpecializeLayers(part))
    inst = getCustomOp(model.get_nodes_by_op_type("DotProd_rtl")[0])
    inst.set_nodeattr("TH", th)
    inst.set_nodeattr("Lanes", lanes)
    inst, configs = _use_compressor(model, part)
    # the trees as synthesized, so that the cache is read (rtlsim defaults to
    # the behavioral sum, compressorSim)
    inst.set_nodeattr("compressorSim", "netlist")
    if narrow:
        # the narrow weights take another lane slicing, hence other trees
        assert inst.narrow_weights(model)
        name_w = inst.onnx_node.input[1]
        narrowed = model.get_initializer(name_w)
        model.set_initializer(name_w, wide)
        assert inst.get_add_multi_configs(model, part) != configs, "same trees as wide weights"
        model.set_initializer(name_w, narrowed)
    print("CONFIGS %s %s %s" % (name, part, configs))
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(PrepareIP(part, CLK_NS))
    model = model.transform(PrepareRTLSim())
    model = model.transform(SetExecMode("rtlsim"))
    inst = getCustomOp(model.get_nodes_by_op_type("DotProd_rtl")[0])

    # the cache holds the configurations of the layer
    index = inst.get_nodeattr("compressor_cache")
    assert index and index == model.get_metadata_prop("compressor_cache")
    assert sorted(compressor_sched.read_cache(index)) == configs

    got = oxe.execute_onnx(model, inp)[model.graph.output[0].name]
    assert (got == y).all(), "compressor trees: kernel output differs from the ONNX layer"

    # every compressor tree found its schedule in the cache
    sim_dir = os.path.dirname(os.path.dirname(os.path.dirname(inst.get_nodeattr("rtlsim_so"))))
    with open(os.path.join(sim_dir, "rtlsim.log")) as f:
        log = f.read()
    assert MISS not in log, "cache miss during elaboration"


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
def test_fpgadataflow_dotprod_compressor_stitched() -> None:
    """The stitched IP (Vivado project, module reference, VHDL-2019 sources
    and the cache as memory initialization files) in rtlsim, with the
    compressor trees as synthesized."""
    name, part = "conv", PART_DSP58
    model = prepare(name)
    inp = random_input(model)
    y = run(model, inp)
    model = fold(model, name, "rtl", "internal_decoupled", part)
    inst, _ = _use_compressor(model, part)
    inst.set_nodeattr("compressorSim", "netlist")
    model = stitch(model, part)
    with open(
        os.path.join(model.get_metadata_prop("vivado_stitch_proj"), "all_verilog_srcs.txt")
    ) as f:
        srcs = f.read().split()
    assert any(s.endswith(".idx") for s in srcs), "the cache index is not in the stitched project"
    assert (run(model, inp) == y).all(), "stitched IP differs from the Python execution"


def _ooc_luts(name: str, part: str, compressor: bool) -> tuple[dict, str]:
    model = prepare(name)
    model = fold(model, name, "rtl", "internal_decoupled", part)
    if compressor:
        _use_compressor(model, part)
    else:
        inst = getCustomOp(model.get_nodes_by_op_type("DotProd_rtl")[0])
        inst.set_nodeattr("addMultiImpl", "tree")
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(PrepareIP(part, CLK_NS))
    model = model.transform(CreateStitchedIP(part, CLK_NS, run_pnr=True))
    proj = model.get_metadata_prop("vivado_stitch_proj")
    return parse_ooc_synth_results(proj), proj


# Shape Builder messages of relative placement sets that collide or do not fit
SHAPE_WARNINGS = ("[Shape Builder 18-137]", "[Shape Builder 18-146]")


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
def test_fpgadataflow_dotprod_compressor_luts() -> None:
    """Out-of-context synthesis, place and route of a layer with SIMD 144
    on Versal: the compressor trees read their schedules from the cache in
    the Vivado runs too, and the LUTs of the layer with compressor trees
    against those with binary adder trees (recorded in
    dotprod_compressor_luts.jsonl in the build directory), and the relative
    placement of the compressors honoured in the stitched design."""
    name, part = "conv64_s144", PART_DSP58
    tree, _ = _ooc_luts(name, part, False)
    comp, proj = _ooc_luts(name, part, True)
    logs = glob.glob(os.path.join(proj, "**", "*.vds"), recursive=True)
    logs += glob.glob(os.path.join(proj, "**", "runme.log"), recursive=True)
    assert logs, f"no synthesis logs in {proj}"
    for log in logs:
        with open(log, errors="replace") as f:
            assert MISS not in f.read(), f"cache miss in {log}"
    result = {"case": name, "part": part, "tree": tree, "compressor": comp}
    print("LUTS %s" % json.dumps(result))
    with open(
        os.path.join(os.environ["FINN_BUILD_DIR"], "dotprod_compressor_luts.jsonl"), "a"
    ) as f:
        f.write(json.dumps(result) + "\n")
    # the relative placement shapes of the compressors (HU_SET per compressor
    # instance) build in placement: no shapes over a slice's capacity and no
    # overlapping instances of different compressors in one shape
    # the stitched project's own log carries the placement of run_pnr
    impl_log = os.path.join(proj, "vivado.log")
    assert os.path.isfile(impl_log), f"no implementation log in {proj}"
    for log in logs + [impl_log]:
        with open(log, errors="replace") as f:
            text = f.read()
        for msg in SHAPE_WARNINGS:
            assert msg not in text, f"{msg} in {log}"
    assert comp["DSP"] == tree["DSP"], (tree, comp)


# (family, part, N, ARG_WIDTH, signed): the low and high parts of the
# lane-sliced core (SIMD addends of the lane width, of 2 signed bits)
ADD_CASES = [
    ("7series", PART_7SERIES, 16, 12, False),
    ("7series", PART_7SERIES, 64, 7, False),
    ("7series", PART_7SERIES, 144, 2, True),
    ("versal", PART_DSP58, 16, 12, False),
    ("versal", PART_DSP58, 64, 7, False),
    ("versal", PART_DSP58, 144, 2, True),
    ("ultrascale", PART, 32, 9, False),
    ("ultrascale", PART, 144, 2, True),
]
FAMILY_CODES = {f: i for i, f in enumerate(compressor_sched.FAMILIES)}
GLBL = "data/verilog/src/glbl.v"


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
@pytest.mark.parametrize(
    "case", ADD_CASES, ids=["-".join(map(str, c[:1] + c[2:])) for c in ADD_CASES]
)
def test_dotp_add_multi_compressor_luts(case: tuple[str, str, int, int, bool]) -> None:
    """Out-of-context synthesis of dotp_add_multi alone, three pipeline
    stages: the LUTs of the compressor tree (schedule from the cache) against
    the binary adder tree (recorded in dotp_add_multi_luts.jsonl in the build
    directory)."""
    family, part, n, w, signed = case
    rtllib = resources.join("finnlib", "rtl")
    build_dir = make_build_dir("test_dotp_add_multi_luts_")
    try:
        index = os.path.join(build_dir, "cache", "add_multi.idx")
        os.makedirs(os.path.dirname(index))
        cache = compressor_sched.write_cache(
            index, [compressor_sched.schedule_add(family, n, w, signed)]
        )
        sources = [os.path.join(rtllib, "linalg/dotp_pkg.sv")]
        sources += [os.path.join(rtllib, f) for f in COMPRESSOR_FILES]
        sources += [os.path.join(rtllib, "linalg/dotp_add_multi.sv")]
        generics = dict(N=n, DEPTH=3, ARG_WIDTH=w)
        if signed:
            generics.update(ARG_LO=-(1 << (w - 1)), ARG_HI=(1 << (w - 1)) - 1)
        util = {}
        for impl in ("tree", "compressor"):
            run_dir = os.path.join(build_dir, impl)
            os.makedirs(run_dir)
            g = dict(generics)
            srcs = sources
            if impl == "compressor":
                g.update(COMPRESSOR=1, FAMILY=FAMILY_CODES[family], CACHE="add_multi.idx")
                srcs = sources + [str(f) for f in cache]
            util[impl] = synth_ooc_utilization("dotp_add_multi", srcs, part, run_dir, g)
            with open(os.path.join(run_dir, "synth_ooc.stdout.log"), errors="replace") as f:
                assert MISS not in f.read(), f"cache miss in {run_dir}"
        result = {"family": family, "n": n, "w": w, "signed": signed}
        result.update({impl: {k: u.get(k, 0) for k in ("LUT", "FF")} for impl, u in util.items()})
        print("ADDLUTS %s" % json.dumps(result))
        out = os.path.join(os.environ["FINN_BUILD_DIR"], "dotp_add_multi_luts.jsonl")
        with open(out, "a") as f:
            f.write(json.dumps(result) + "\n")
        assert util["compressor"]["LUT"] > 0
    finally:
        robust_rmtree(build_dir)


def _node_rtlsim(model, part: str, sim: str, inp: dict) -> tuple[np.ndarray, int]:
    """Output and cycles of node rtlsim with the compressor trees in rtlsim
    mode ``sim`` (compressorSim)."""
    inst = getCustomOp(model.get_nodes_by_op_type("DotProd_rtl")[0])
    inst.set_nodeattr("compressorSim", sim)
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(PrepareIP(part, CLK_NS))
    model = model.transform(PrepareRTLSim())
    model = model.transform(SetExecMode("rtlsim"))
    got = oxe.execute_onnx(model, inp)[model.graph.output[0].name]
    inst = getCustomOp(model.get_nodes_by_op_type("DotProd_rtl")[0])
    return got, inst.get_nodeattr("cycles_rtlsim")


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
def test_fpgadataflow_dotprod_compressor_behavioral() -> None:
    """The behavioral sum that rtlsim takes for the compressor trees by
    default gives the outputs and cycles of the trees as synthesized."""
    name, part = "fc", PART
    model, inp, y = _prepare(name)
    simd, pe, th, lanes = LAYERS[name][1]
    inst = getCustomOp(model.get_nodes_by_op_type("DotProd")[0])
    for k, v in dict(SIMD=simd, PE=pe, mem_mode="internal_decoupled").items():
        inst.set_nodeattr(k, v)
    inst.set_nodeattr("preferred_impl_style", "rtl")
    model = model.transform(SpecializeLayers(part))
    inst, _ = _use_compressor(model, part)
    assert inst.get_nodeattr("compressorSim") == "behavioral", "rtlsim default"
    behav = _node_rtlsim(copy.deepcopy(model), part, "behavioral", inp)
    netlist = _node_rtlsim(copy.deepcopy(model), part, "netlist", inp)
    assert (behav[0] == y).all() and (netlist[0] == y).all()
    assert behav[1] == netlist[1], "cycles: behavioral %d, netlist %d" % (behav[1], netlist[1])


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.parametrize("behavioral", [0, 1])
@pytest.mark.parametrize("family", list(compressor_sched.FAMILIES))
def test_dotp_add_multi_tb_compressor(family: str, behavioral: int) -> None:
    """dotp_add_multi_tb with the compressor trees as synthesized (schedules
    computed at elaboration) and with their behavioral sum."""
    rtllib = resources.join("finnlib", "rtl")
    sources = [os.path.join(rtllib, "linalg", f) for f in ("dotp_pkg.sv", "dotp_add_multi.sv")]
    sources += [os.path.join(rtllib, f) for f in COMPRESSOR_FILES]
    sources += [os.path.join(rtllib, "linalg/dotp_add_multi_tb.sv")]
    sim_dir = make_build_dir("dotp_add_multi_tb_comp_")
    with open(os.path.join(sim_dir, "tb.prj"), "w") as f:
        for src in sources:
            f.write("%s work %s\n" % ("vhdl2019" if src.endswith(".vhdl") else "sv", prj_word(src)))
        f.write("verilog work %s\n" % prj_word(os.path.join(os.environ["XILINX_VIVADO"], GLBL)))
    generics = dict(COMPRESSOR=1, FAMILY=FAMILY_CODES[family], FORCE_BEHAVIORAL=behavioral)
    cmd = ["xelab", "-relax", "-prj", "tb.prj", "-L", "unisims_ver", "-L", "unisim"]
    cmd += ["work.dotp_add_multi_tb", "work.glbl", "-s", "tb", "-R"]
    for k, v in generics.items():
        cmd += ["-generic_top", "%s=%d" % (k, v)]
    log_dir = make_build_dir("dotp_add_multi_tb_comp_log_")
    run_tool(cmd, cwd=sim_dir, transcript=os.path.join(log_dir, "sim"))
    with open(os.path.join(sim_dir, "xsim.log")) as f:
        log = f.read()
    assert re.findall(r"^RESULT (PASS|FAIL)\b.*$", log, re.MULTILINE) == ["PASS"], log[-3000:]
    assert re.search(r"^(Error|Fatal):", log, re.MULTILINE) is None, log[-3000:]
    robust_rmtree(sim_dir)
    robust_rmtree(log_dir)

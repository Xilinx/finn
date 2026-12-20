# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""The models of the DotProd layer against the hardware: the FIFO tree
model against the token access vectors of node rtlsim, the resource
estimates against out-of-context synthesis."""

import pytest

import json
import math
import numpy as np
import os
from qonnx.core.datatype import DataType
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.general import GiveUniqueNodeNames
from qonnx.transformation.infer_datatypes import InferDataTypes
from test_fpgadataflow_dotprod import PART, PART_DSP58, conv, deconv, fc
from test_fpgadataflow_dotprod_stitched import (
    CHAINS,
    _fc_chain,
    fold,
    isolate,
    prepare,
    stitch,
)
from typing import Any

from finn.analysis.fpgadataflow.dataflow_performance import dataflow_performance
from finn.transformation.bipolar_to_xnor import ConvertBipolarToXnorPopcount
from finn.transformation.fpgadataflow.annotate_cycles import AnnotateCycles
from finn.transformation.fpgadataflow.create_stitched_ip import CreateStitchedIP
from finn.transformation.fpgadataflow.fifo_sizing.tree_models.base import (
    get_tree_model,
    input_window,
)
from finn.transformation.fpgadataflow.hlssynth_ip import HLSSynthIP
from finn.transformation.fpgadataflow.infer_dotprod import InferDotProd
from finn.transformation.fpgadataflow.prepare_ip import PrepareIP
from finn.transformation.fpgadataflow.set_fifo_depths import xsi_fifosim
from finn.transformation.fpgadataflow.specialize_layers import SpecializeLayers
from finn.util.vivado import parse_ooc_synth_results
from finn_test_helpers import tree_model_test_up_to_rotation

CLK_NS = 5

# (layer, backend, mem_mode)
TREE_CASES = [
    ("fc", "hls", "internal_embedded"),
    ("conv", "hls", "internal_embedded"),
    ("grouped", "hls", "internal_decoupled"),
    ("deconv", "hls", "internal_embedded"),
    ("fc", "rtl", "internal_decoupled"),
    ("fc_th", "rtl", "internal_decoupled"),
    ("conv", "rtl", "internal_decoupled"),
    ("conv_th", "rtl", "internal_decoupled"),
    ("conv1d", "rtl", "internal_decoupled"),
    ("depthwise", "rtl", "internal_decoupled"),
    ("depthwise_lanes", "rtl", "internal_decoupled"),
    ("deconv", "rtl", "internal_decoupled"),
    ("conv_window", "hls", "internal_embedded"),
    ("depthwise_window", "hls", "internal_embedded"),
    ("conv_window", "rtl", "internal_decoupled"),
    ("depthwise_window_lanes", "rtl", "internal_decoupled"),
    ("conv_split", "hls", "internal_embedded"),
    ("conv_split", "rtl", "internal_decoupled"),
    ("depthwise_split", "rtl", "internal_decoupled"),
    # weights fetched over AXI-MM (MLO loop bodies), ready as from memstream;
    # TH > 1 replays a matrix once per group of TH vectors (PR #1793)
    ("fc", "rtl", "external_mem"),
    ("fc_th", "rtl", "external_mem"),
    ("conv_th", "rtl", "external_mem"),
    # fabric dot products: the latency of the fully pipelined compressor trees
    ("fc", "fabric", "internal_decoupled"),
    ("conv", "fabric", "internal_decoupled"),
]


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
@pytest.mark.parametrize("case", TREE_CASES, ids=["-".join(c) for c in TREE_CASES])
def test_dotprod_tree_model(case: tuple[str, str, str], monkeypatch) -> None:
    """The tree model against the rtlsim token access vectors of the node,
    up to a shared rotation (the phase of the recorded window)."""
    monkeypatch.setenv("LIVENESS_THRESHOLD", "10000000")
    name, impl, mem_mode = case
    model = fold(prepare(name), name, impl, mem_mode, PART)
    inst = getCustomOp(model.graph.node[0])
    assert get_tree_model(inst) is not None, "the tree model declines"
    # token counts are what FIFO sizing integrates: tight; the rtlsim period
    # carries a fifth of the wind-up (latency, first window): loose
    assert tree_model_test_up_to_rotation(
        model, ("DotProd",) + case, PART, CLK_NS, 0.01, 0.2, 4, 64
    ), "DotProd tree model does not match rtlsim"


E2, D58 = PART, PART_DSP58
DEC, EMB = "internal_decoupled", "internal_embedded"


def _conv16() -> Any:
    return conv([1, 16, 16, 16], 32, 3, "UINT4", "INT4", pads=[1] * 4)


def _dw32() -> Any:
    return conv([1, 32, 12, 12], 32, 3, "UINT8", "INT8", group=32, pads=[1] * 4)


# name -> (layer, backend, part, (SIMD, PE, TH, Lanes), mem_mode)
RES_CASES: dict[str, tuple[Any, str, str, tuple[int, int, int, int], str]] = {
    "fc_large-hls": (lambda: fc([4, 256], 128, "INT8", "INT8"), "hls", E2, (16, 8, 1, 1), DEC),
    "fc_large-rtl": (lambda: fc([4, 256], 128, "INT8", "INT8"), "rtl", E2, (16, 8, 1, 1), DEC),
    "fc_large-rtl-dsp58": (
        lambda: fc([4, 256], 128, "INT8", "INT8"),
        "rtl",
        D58,
        (16, 8, 1, 1),
        DEC,
    ),
    "fc_th-rtl": (lambda: fc([4, 64], 32, "UINT4", "INT4"), "rtl", E2, (8, 4, 2, 1), DEC),
    "fc_embedded-hls": (lambda: fc([4, 64], 32, "UINT4", "INT4"), "hls", E2, (4, 2, 1, 1), EMB),
    # below 4 bits, SpecializeLayers maps the products of DotProd_hls to LUTs
    "fc_narrow-hls": (lambda: fc([4, 256], 64, "UINT2", "INT2"), "hls", E2, (16, 4, 1, 1), DEC),
    "conv-hls": (_conv16, "hls", E2, (4, 4, 1, 1), DEC),
    "conv-rtl": (_conv16, "rtl", E2, (4, 4, 1, 1), DEC),
    "conv_window-rtl": (_conv16, "rtl", E2, (48, 4, 1, 1), DEC),
    "conv_window-hls": (_conv16, "hls", E2, (48, 4, 1, 1), DEC),
    # SIMD 48, 24, 18: columns of 16, 8 or 2 channels (G = 1, 1, 3), column buffers
    # 21 or 32 entries deep
    "conv_split-rtl": (_conv16, "rtl", E2, (24, 4, 1, 1), DEC),
    "conv_split-hls": (_conv16, "hls", E2, (24, 4, 1, 1), DEC),
    "conv_split8-rtl": (_conv16, "rtl", E2, (18, 4, 1, 1), DEC),
    "depthwise_lanes-rtl": (_dw32, "rtl", E2, (1, 8, 1, 2), DEC),
    "depthwise_window-rtl-dsp58": (_dw32, "rtl", D58, (9, 8, 1, 1), DEC),
    # fabric dot products (dotpImpl fabric): points of the 2026-12-07 sweep
    "fc_fabric_2x2": (lambda: fc([4, 128], 16, "UINT2", "INT2"), "fabric", E2, (32, 4, 1, 1), DEC),
    "fc_fabric_4x4-dsp58": (
        lambda: fc([4, 128], 16, "UINT4", "INT4"),
        "fabric",
        D58,
        (32, 4, 1, 1),
        DEC,
    ),
    "fc_fabric_xnor": (
        lambda: fc([4, 128], 16, "BIPOLAR", "BIPOLAR").transform(ConvertBipolarToXnorPopcount()),
        "fabric",
        E2,
        (32, 4, 1, 1),
        DEC,
    ),
    "deconv-hls": (
        lambda: deconv([1, 8, 8, 8], 8, 3, "UINT4", "INT4", strides=[2, 2], pads=[1, 1, 1, 1]),
        "hls",
        E2,
        (2, 2, 1, 1),
        DEC,
    ),
}


#: Known outliers of the LUT estimate (measured over estimate): Vitis HLS
#: takes six DSPs for the 4 x 4 bit products of embedded weights (268 / 408);
#: FINN-R's model underestimates the 2 x 2 bit LUT products (1150 / 802);
#: Vivado 2024.2 maps the weight memstream of conv_window-rtl to twice the
#: LUTRAMs of 2026.1 (1540 / 772, the layer 3603 / 2450 LUTs; the kernel
#: itself the same), at the edge of the 30 % already before the deeper column
#: buffers (3559).
LUT_TOLERANCE = {"fc_embedded-hls": 0.6, "fc_narrow-hls": 0.35, "conv_window-rtl": 0.35}


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
@pytest.mark.parametrize("name", RES_CASES)
def test_dotprod_res_estimate(name: str) -> None:
    """The resource estimates against out-of-context synthesis, place and
    route of the layer alone: DSPs exact (HLS: within 15 % or 6, Vitis HLS
    maps some products and adders to DSPs on its own), BRAM within one block
    or 10 %, URAM exact, LUTs within 30 %."""
    layer, impl, part, (simd, pe, th, lanes), mem_mode = RES_CASES[name]
    model = isolate(layer().transform(InferDotProd()))
    inst = getCustomOp(model.graph.node[0])
    attrs: dict[str, Any] = {"SIMD": simd, "PE": pe, "mem_mode": mem_mode}
    attrs["preferred_impl_style"] = {"rtl": "rtl_dsp", "fabric": "rtl_fabric"}.get(impl, impl)
    for k, v in attrs.items():
        inst.set_nodeattr(k, v)
    model = model.transform(SpecializeLayers(part))
    inst = getCustomOp(model.graph.node[0])
    if impl in ("rtl", "fabric"):
        inst.set_nodeattr("TH", th)
        inst.set_nodeattr("Lanes", lanes)
    if impl == "fabric":
        inst.set_nodeattr("dotpImpl", "fabric")
    assert inst.get_config_errors() == []
    est = {
        "DSP": inst.dsp_estimation(part),
        "BRAM_18K": inst.bram_estimation(part),
        "URAM": inst.uram_estimation(part),
        "LUT": inst.lut_estimation(part),
    }
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(PrepareIP(part, CLK_NS))
    model = model.transform(HLSSynthIP())
    model = model.transform(CreateStitchedIP(part, CLK_NS, run_pnr=True))
    ret = parse_ooc_synth_results(model.get_metadata_prop("vivado_stitch_proj"))
    syn = {
        "DSP": ret.get("DSP", 0),
        "BRAM_18K": ret.get("BRAM_18K", 0) + 2 * ret.get("BRAM_36K", 0),
        "URAM": ret.get("URAM", 0),
        "LUT": ret.get("LUT", 0),
    }
    result = json.dumps({"case": name, "est": est, "syn": syn})
    with open(os.path.join(os.environ["FINN_BUILD_DIR"], "dotprod_res_estimate.jsonl"), "a") as f:
        f.write(result + "\n")
    # Vitis HLS maps some products and adders to DSPs at its own discretion
    dsp_tol = max(6, math.ceil(0.15 * syn["DSP"])) if impl == "hls" else 0
    assert abs(est["DSP"] - syn["DSP"]) <= dsp_tol, (est, syn)
    assert abs(est["BRAM_18K"] - syn["BRAM_18K"]) <= max(1, math.ceil(0.1 * syn["BRAM_18K"]))
    assert est["URAM"] == syn["URAM"], (est, syn)
    tol = LUT_TOLERANCE.get(name, 0.3)
    assert abs(est["LUT"] - syn["LUT"]) <= tol * syn["LUT"], (est, syn)


@pytest.mark.fpgadataflow
@pytest.mark.parametrize("name", ["fc_th", "conv_th", "fc", "depthwise_lanes"])
def test_dotprod_weight_beats(name: str) -> None:
    """The weight stream of an inference has the beat count of #1793: the
    matrix is replayed once per group of TH vectors (LANES pixels) over a
    WSIMD-wide port, WMEM*(PE*SIMD/WSIMD)*ceil(vectors/(TH*LANES)) beats; the
    tree model's window on it is a pass per group of outputs."""
    model = fold(prepare(name), name, "rtl", "external", PART)
    inst = getCustomOp(model.graph.node[0])
    layout = inst.get_weight_layout()
    pe, simd = inst.get_nodeattr("PE"), inst.get_nodeattr("SIMD")
    groups = math.ceil(inst.get_vectors() / (inst.get_tile_height() * inst.get_pixel_lanes()))
    beats = layout.tiles * (pe * simd // layout.wsimd) * groups
    assert math.prod(inst.get_folded_input_shape(1)[:-1]) == beats
    assert len(inst.get_tav_io_dict()["inputs"]["in1"]) == beats
    win_in, win_out = input_window(inst, 1)
    outs = inst.get_number_output_values()
    assert win_in * outs == win_out * beats


@pytest.mark.fpgadataflow
def test_dotprod_accumulator_follows_input_type() -> None:
    """An input datatype widened after InferDotProd (InferDataTypes behind a
    changed producer) widens the accumulator to the dot products of the new
    type, which then hold the extreme values."""
    model = fc([2, 256], 6, "INT4", "INT3").transform(InferDotProd())
    node = model.get_nodes_by_op_type("DotProd")[0]
    inst = getCustomOp(node)
    narrow = inst.get_output_datatype()
    model.set_tensor_datatype(node.input[0], DataType["INT8"])
    model = model.transform(InferDataTypes())
    inst = getCustomOp(model.get_nodes_by_op_type("DotProd")[0])
    wide = inst.get_output_datatype()
    assert wide.bitwidth() > narrow.bitwidth()
    w = model.get_initializer(node.input[1])
    # the extreme dot products of each output channel over INT8 inputs
    hi = np.maximum(-128 * w, 127 * w).sum(axis=0)
    lo = np.minimum(-128 * w, 127 * w).sum(axis=0)
    assert all(wide.allowed(v) for v in np.concatenate([hi, lo]))
    assert not all(narrow.allowed(v) for v in np.concatenate([hi, lo]))


# (layer, backend, part): dense HLS, TH > 1, the window, pixel lanes, deconv
STEADY_CASES = [
    ("fc", "hls", PART),
    ("conv", "hls", PART),
    ("fc_th", "rtl", PART_DSP58),
    ("conv_th", "rtl", PART),
    ("conv_window", "rtl", PART),
    ("depthwise_lanes", "rtl", PART),
    ("deconv", "hls", PART),
]


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
@pytest.mark.parametrize("case", STEADY_CASES, ids=["-".join(c[:2]) for c in STEADY_CASES])
def test_dotprod_steady_state_cycles(case: tuple[str, str, str]) -> None:
    """get_exp_cycles() is the steady-state cycles per inference (what
    AnnotateCycles, dataflow_performance and SetFolding take it for): the
    interval between inferences in a multi-inference stitched-IP rtlsim.
    get_exp_latency() is the single inference, first input to last output."""
    name, impl, part = case
    model = fold(prepare(name), name, impl, "internal_decoupled", part)
    model = stitch(model, part)
    inst = getCustomOp(model.get_nodes_by_op_type("DotProd_" + impl)[0])
    exp, latency = inst.get_exp_cycles(), inst.get_exp_latency()
    ret = xsi_fifosim(model, n_inferences=6, max_iters=10 * latency + 1000, behav=False)
    interval = int(ret["interval_cycles"])
    print("STEADY %s-%s interval %d expected %d latency %d" % (name, impl, interval, exp, latency))
    assert latency >= exp
    assert abs(interval - exp) <= 0.02 * exp + 2, f"interval {interval}, expected {exp}"


@pytest.mark.fpgadataflow
@pytest.mark.parametrize("simd", [8, 18])
@pytest.mark.parametrize("pumped", [0, 1])
def test_dotprod_dsp58_segment_within_chain(simd: int, pumped: int) -> None:
    """The DSP58 INT8 chain segment never exceeds the chain dotp_axi builds:
    pumped compute halves the SIMD elements per DSP chain."""
    model = fc([1, 72], 4, "INT8", "INT8").transform(InferDotProd())
    inst = getCustomOp(model.get_nodes_by_op_type("DotProd")[0])
    inst.set_nodeattr("SIMD", simd)
    inst.set_nodeattr("PE", 4)
    inst.set_nodeattr("preferred_impl_style", "rtl_dsp")
    model = model.transform(SpecializeLayers(PART_DSP58))
    inst = getCustomOp(model.get_nodes_by_op_type("DotProd_rtl")[0])
    inst.set_nodeattr("pumpedCompute", pumped)
    g = inst.get_generics(PART_DSP58, 10.0)
    chain = ((simd + pumped) // (1 + pumped) + 2) // 3
    assert 1 <= g["SEGMENTLEN"] <= chain, (g["SEGMENTLEN"], chain)


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
@pytest.mark.parametrize("chain", CHAINS, ids=["chain%d" % i for i in range(len(CHAINS))])
def test_dotprod_chain_critical_path_covers_latency(chain: list) -> None:
    """dataflow_performance's critical path sums the latencies of the layers
    (latency_estimate), not their cycles per inference: in a shallow chain
    the fill of the DotProd composites exceeds the per-frame cycles, and the
    critical path must cover the first-output latency of stitched rtlsim
    (it sets the liveness thresholds and watchdogs of the simulations)."""
    model = _fc_chain().transform(InferDotProd())
    for node, (impl, simd, pe, mem_mode) in zip(model.graph.node, chain):
        inst = getCustomOp(node)
        style = "rtl_dsp" if impl == "rtl" else impl
        attrs = {"SIMD": simd, "PE": pe, "mem_mode": mem_mode, "preferred_impl_style": style}
        for k, v in attrs.items():
            inst.set_nodeattr(k, v)
    model = stitch(model.transform(SpecializeLayers(PART)), PART)
    model = model.transform(AnnotateCycles())
    perf = model.analysis(dataflow_performance)
    per_frame_sum = sum(
        int(getCustomOp(n).get_nodeattr("cycles_estimate"))
        for n in model.graph.node
        if n.op_type.startswith("DotProd")
    )
    ret = xsi_fifosim(model, n_inferences=1, max_iters=10 * perf["critical_path_cycles"] + 1000)
    latency = int(ret["latency_cycles"])
    print(
        "CRITICAL %d LATENCY %d PER-FRAME SUM %d"
        % (perf["critical_path_cycles"], latency, per_frame_sum)
    )
    assert perf["critical_path_cycles"] >= latency

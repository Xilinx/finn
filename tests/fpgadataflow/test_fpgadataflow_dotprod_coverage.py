# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""DotProd capabilities beyond the layers of ``test_fpgadataflow_dotprod``.

The cases that the tests of the retired matrix-vector, vector-vector,
sliding-window and padding layers covered and the other DotProd tests do
not: transposed convolutions whose pads crop, with output_padding and
dilation; mixed bipolar and integer operands; the DSP48E1 datapath with
and without narrow weights; segmented DSP58 chains at a fast clock; the
initiation interval of the HLS kernel; deep weight memories of every RAM
style; embedded weight tiles beyond 8191 bits; tiling where a weight tile
takes several beats of the weight stream; dynamic weights of an
attention; and depthwise layers behind a slow producer.
"""

import pytest

import numpy as np
from onnx import TensorProto, helper
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.general import GiveUniqueNodeNames
from qonnx.transformation.infer_datatypes import InferDataTypes
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.util.basic import gen_finn_dt_tensor, qonnx_make_model
from test_fpgadataflow_dotprod import PART, PART_DSP58, conv, deconv, fc
from test_fpgadataflow_dotprod_stitched import (
    isolate,
    prepare,
    random_input,
    run,
    stitch,
)
from typing import Any, Callable

import finn.core.onnx_exec as oxe
from finn import xsi as finnxsi
from finn.core.rtlsim_exec import rtlsim_exec
from finn.transformation.bipolar_to_xnor import ConvertBipolarToXnorPopcount
from finn.transformation.fpgadataflow.compile_cppsim import CompileCppSim
from finn.transformation.fpgadataflow.hlssynth_ip import HLSSynthIP
from finn.transformation.fpgadataflow.infer_dotprod import InferDotProd
from finn.transformation.fpgadataflow.prepare_cppsim import PrepareCppSim
from finn.transformation.fpgadataflow.prepare_ip import PrepareIP
from finn.transformation.fpgadataflow.prepare_rtlsim import PrepareRTLSim
from finn.transformation.fpgadataflow.set_exec_mode import SetExecMode
from finn.transformation.fpgadataflow.specialize_layers import SpecializeLayers
from finn_test_helpers import assert_hls_ii

PART_DSP48E1 = "xc7z020clg400-1"
CLK_NS = 5


def _narrow(model: ModelWrapper) -> ModelWrapper:
    """The layer with its weights clipped to the narrow range of their type."""
    wdt = model.get_tensor_datatype("w")
    w = model.get_initializer("w")
    model.set_initializer("w", np.clip(w, wdt.min() + 1, wdt.max()))
    return model


def _infer(model: ModelWrapper) -> tuple[ModelWrapper, dict[str, np.ndarray], np.ndarray]:
    """The layer through InferDotProd (an XNOR popcount for bipolar operands
    on both sides), its input and the output of the ONNX layer, which the
    Python execution of the DotProd reproduces."""
    idt, wdt = model.get_tensor_datatype("inp"), model.get_tensor_datatype("w")
    x = gen_finn_dt_tensor(idt, model.get_tensor_shape("inp"))
    y = oxe.execute_onnx(model, {"inp": x})["out"]
    if idt == wdt == DataType["BIPOLAR"]:
        model = model.transform(ConvertBipolarToXnorPopcount())
        x = (x + 1) / 2  # the graph input switched to BINARY
    model = model.transform(InferDotProd())
    assert [n.op_type for n in model.graph.node if n.op_type.startswith("DotProd")] == ["DotProd"]
    inp = {model.graph.input[0].name: x}
    assert np.array_equal(run(model, inp), y), "Python execution of DotProd"
    return model, inp, y


def _specialize(
    model: ModelWrapper, impl: str, part: str, fold: tuple[int, ...], **attrs: Any
) -> ModelWrapper:
    """Fold (SIMD, PE[, TH, Lanes]) and specialize the DotProd of model."""
    simd, pe, th, lanes = tuple(fold) + (1, 1)[len(fold) - 2 :]
    inst = getCustomOp(model.get_nodes_by_op_type("DotProd")[0])
    style = "rtl_dsp" if impl == "rtl" else impl
    attrs = {"SIMD": simd, "PE": pe, "preferred_impl_style": style, **attrs}
    for k, v in attrs.items():
        inst.set_nodeattr(k, v)
    model = model.transform(SpecializeLayers(part))
    nodes = model.get_nodes_by_op_type("DotProd_" + impl)
    assert len(nodes) == 1, "SpecializeLayers did not take DotProd_" + impl
    inst = getCustomOp(nodes[0])
    if impl == "rtl":
        inst.set_nodeattr("TH", th)
        inst.set_nodeattr("Lanes", lanes)
    assert inst.get_config_errors() == []
    return model.transform(GiveUniqueNodeNames())


def _simulate(model: ModelWrapper, exec_mode: str, part: str, clk: float) -> ModelWrapper:
    if exec_mode == "cppsim":
        model = model.transform(PrepareCppSim())
        model = model.transform(CompileCppSim())
    else:
        model = model.transform(PrepareIP(part, clk))
        model = model.transform(HLSSynthIP())
        model = model.transform(PrepareRTLSim())
    return model.transform(SetExecMode(exec_mode))


# -----------------------------------------------------------------------------
# Transposed convolutions: pads that crop, output_padding and dilation


def _deconv_out(size: int, k: int, s: int, d: int, op: int, begin: int, end: int) -> int:
    return s * (size - 1) + op + d * (k - 1) + 1 - begin - end


@pytest.mark.fpgadataflow
@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("stride", [[1, 1], [2, 3]])
# [H_begin, W_begin, H_end, W_end]; beyond dilation * (k - 1) they crop (#1484)
@pytest.mark.parametrize("pads", [[0, 0, 0, 0], [1, 1, 1, 1], [2, 2, 2, 2], [3, 1, 0, 2]])
@pytest.mark.parametrize("output_padding", [[0, 0], [1, 0]])
@pytest.mark.parametrize("dil", [[1, 1], [2, 1]])
def test_infer_dotprod_deconv_pads(
    k: int, stride: list[int], pads: list[int], output_padding: list[int], dil: list[int]
) -> None:
    """InferDotProd takes a ConvTranspose with any pads, also those that crop
    its output, output_padding and dilation, into a single DotProd that
    reproduces it."""
    if output_padding[0] >= stride[0]:
        pytest.skip("output_padding must be smaller than the stride")
    if k == 1 and dil != [1, 1]:
        pytest.skip("dilation has no effect for k=1")
    ishape = [1, 2, 7, 6]
    oshape = [
        _deconv_out(ishape[2 + i], k, stride[i], dil[i], output_padding[i], pads[i], pads[2 + i])
        for i in range(2)
    ]
    if min(oshape) < 1:
        pytest.skip("pads crop the whole output")
    attrs = dict(strides=stride, pads=pads, output_padding=output_padding, dilations=dil)
    model = deconv(ishape, 3, k, "INT4", "INT4", **attrs)
    assert model.get_tensor_shape("out")[2:] == oshape
    model, _, _ = _infer(model)
    node = model.get_nodes_by_op_type("DotProd")[0]
    assert getCustomOp(node).get_nodeattr("Kind") == "deconv"
    assert not model.get_nodes_by_op_type("ConvTranspose")


# -----------------------------------------------------------------------------
# Layers in node-level simulation

# name -> layer
LAYERS: dict[str, Callable[[], ModelWrapper]] = {
    # pads crop at the begin of H (5 > 2 * (3 - 1)) and the end of W, output
    # padding in H, dilated in H
    "deconv_crop": lambda: deconv(
        [1, 2, 5, 4],
        3,
        3,
        "INT4",
        "INT3",
        strides=[2, 2],
        pads=[5, 1, 1, 3],
        output_padding=[1, 0],
        dilations=[2, 1],
    ),
    "fc_bipolar_in": lambda: fc([2, 12], 6, "BIPOLAR", "INT4"),
    "fc_bipolar_w": lambda: fc([2, 12], 6, "INT4", "BIPOLAR"),
    "depthwise_bipolar_in": lambda: conv([1, 4, 5, 5], 4, 3, "BIPOLAR", "UINT4", group=4),
    # make_layer gives the weights the most negative value: not narrow
    "fc": lambda: fc([4, 12], 6, "INT4", "INT4"),
    "fc_narrow": lambda: _narrow(fc([4, 12], 6, "INT4", "INT4")),
    "conv_th": lambda: conv([1, 4, 5, 6], 4, 3, "INT4", "INT3"),
    "depthwise_lanes": lambda: conv(
        [1, 4, 6, 8], 4, 3, "UINT3", "INT4", group=4, strides=[1, 2], pads=[0, 1, 0, 1]
    ),
    "fc_int8": lambda: fc([3, 48], 4, "INT8", "INT8"),
    # dot products of a single beat at SIMD = 2: two 4-bit products into an
    # 8-bit accumulator, which Vitis HLS maps to a deeply pipelined DSP
    "fc_single_beat": lambda: _narrow(fc([16, 2], 4, "INT4", "INT4")),
}

# (layer, backend, exec_mode, part, clock, folding (SIMD, PE[, TH, Lanes]))
NODE_CASES = [
    ("deconv_crop", "hls", "cppsim", PART, CLK_NS, (2, 3)),
    ("deconv_crop", "hls", "rtlsim", PART, CLK_NS, (1, 3)),
    ("deconv_crop", "rtl", "rtlsim", PART, CLK_NS, (2, 3)),
    ("fc_bipolar_in", "hls", "cppsim", PART, CLK_NS, (4, 3)),
    ("fc_bipolar_in", "hls", "rtlsim", PART, CLK_NS, (4, 3)),
    ("fc_bipolar_w", "hls", "cppsim", PART, CLK_NS, (4, 2)),
    ("depthwise_bipolar_in", "hls", "cppsim", PART, CLK_NS, (1, 2)),
    # every beat marked last: II = 1 in rtlsim, beyond the csynth II
    ("fc_single_beat", "hls", "rtlsim", PART, CLK_NS, (2, 1)),
    # DSP48E1, a 7-series part
    ("fc", "rtl", "rtlsim", PART_DSP48E1, CLK_NS, (4, 2)),
    ("fc_narrow", "rtl", "rtlsim", PART_DSP48E1, CLK_NS, (4, 2)),
    ("conv_th", "rtl", "rtlsim", PART_DSP48E1, CLK_NS, (2, 2, 2, 1)),
    ("depthwise_lanes", "rtl", "rtlsim", PART_DSP48E1, CLK_NS, (1, 2, 1, 2)),
    # DSP58 INT8 chain of 6 slices in segments of 2 at 1.66 ns
    ("fc_int8", "rtl", "rtlsim", PART_DSP58, 1.66, (16, 2)),
]


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
@pytest.mark.parametrize(
    "case",
    NODE_CASES,
    ids=["-".join([c[0], c[1], c[2], c[3].split("-")[0], str(c[4])]) for c in NODE_CASES],
)
def test_fpgadataflow_dotprod_node(case: tuple) -> None:
    """The layer in cppsim or rtlsim against the ONNX layer; rtlsim holds
    cycles_rtlsim (one inference) against get_exp_latency()."""
    name, impl, exec_mode, part, clk, folding = case
    model, inp, y = _infer(LAYERS[name]())
    model = _specialize(model, impl, part, folding, mem_mode="internal_decoupled")
    model = _simulate(model, exec_mode, part, clk)
    assert np.array_equal(run(model, inp), y), "kernel output differs from the ONNX layer"
    if exec_mode == "rtlsim":
        inst = getCustomOp(model.get_nodes_by_op_type("DotProd_" + impl)[0])
        cycles, exp = inst.get_nodeattr("cycles_rtlsim"), inst.get_exp_latency()
        assert abs(cycles - exp) <= 0.02 * exp + 8, f"cycles {cycles}, expected {exp}"
        if impl == "hls":
            assert_hls_ii(inst)


# -----------------------------------------------------------------------------
# HLS kernel: initiation interval

# (layer of test_fpgadataflow_dotprod, (SIMD, PE), mem_mode)
II_CASES = [
    ("fc", (12, 8), "internal_embedded"),  # unfolded
    ("fc", (4, 2), "internal_decoupled"),
    ("fc_xnor", (4, 4), "internal_embedded"),
    ("depthwise", (1, 3), "internal_embedded"),
    ("conv_window", (12, 3), "internal_decoupled"),
    ("deconv", (2, 2), "internal_embedded"),
]


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
@pytest.mark.parametrize(
    "case", II_CASES, ids=["%s-simd%d-pe%d-%s" % (c[0], *c[1], c[2][9:]) for c in II_CASES]
)
def test_fpgadataflow_dotprod_hls_ii(case: tuple[str, tuple[int, int], str]) -> None:
    """The free-running top of DotProd_hls and each of its processes reach
    II = 1 for any folding and memory mode."""
    name, folding, mem_mode = case
    model = _specialize(prepare(name), "hls", PART, folding, mem_mode=mem_mode)
    model = model.transform(PrepareIP(PART, 10))
    model = model.transform(HLSSynthIP())
    assert_hls_ii(getCustomOp(model.graph.node[0]))


# -----------------------------------------------------------------------------
# Wide weight tiles of embedded weights


# name -> (layer, (SIMD, PE)): foldings of benchmark models with embedded
# weights, tiles of PE*SIMD weights beyond the 8191 bits of AP_INT_MAX_W,
# held in a ROM per PE of SIMD weights per word
WIDE_EMBEDDED = {
    "cnv_w1a1": (lambda: fc([1, 576], 64, "BIPOLAR", "BIPOLAR"), (576, 16)),  # 9216 bits
    "tfc_w2a2": (lambda: fc([1, 784], 64, "INT2", "INT2"), (392, 16)),  # 12544 bits
}


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
@pytest.mark.parametrize("exec_mode", ["cppsim", "rtlsim"])
@pytest.mark.parametrize("name", WIDE_EMBEDDED)
def test_fpgadataflow_dotprod_wide_embedded(name: str, exec_mode: str) -> None:
    """Embedded weights whose tile exceeds 8191 bits."""
    layer, folding = WIDE_EMBEDDED[name]
    model, inp, y = _infer(layer())
    model = _specialize(model, "hls", PART, folding, mem_mode="internal_embedded")
    inst = getCustomOp(model.graph.node[0])
    assert inst.get_weight_layout().tile_bits > 8191
    model = _simulate(model, exec_mode, PART, CLK_NS)
    assert np.array_equal(run(model, inp), y), "kernel output differs from the ONNX layer"


# -----------------------------------------------------------------------------
# Stitched IP: deep weight memories


def _write_weights(words: list[int]) -> Callable[[Any], None]:
    """A pre-hook writing the memstream words over AXI-lite, then resetting
    the design to drop the weights fetched before."""

    def hook(sim: Any) -> None:
        sim.write_axilite(
            "s_axilite_0", iter([(4 * i, format(v, "x")) for i, v in enumerate(words)])
        )
        sim.run()
        finnxsi.reset_rtlsim(sim)

    return hook


def _read_weights(n: int, readback: list[int]) -> Callable[[Any], None]:
    """A post-hook reading n memstream words over AXI-lite into readback."""

    def hook(sim: Any) -> None:
        addrs = [4 * i for i in range(n)]
        handle = sim.read_axilite("s_axilite_0", iter(addrs))
        sim.run()
        readback.extend(int(handle[a], 16) for a in addrs)

    return hook


# (backend, ram_style, part)
DEPTH_CASES = [
    ("hls", "block", PART),
    ("rtl", "distributed", PART_DSP58),
    # URAM without initialization: the weights are written at runtime
    ("rtl", "ultra", PART),
]


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
@pytest.mark.parametrize(
    "case", DEPTH_CASES, ids=["-".join([c[0], c[1], c[2].split("-")[0]]) for c in DEPTH_CASES]
)
def test_fpgadataflow_dotprod_large_depth(case: tuple[str, str, str]) -> None:
    """A 128 x 128 matrix unfolded (PE = SIMD = 1): a memstream of 16384
    lines in each RAM style, in stitched-IP rtlsim."""
    impl, ram_style, part = case
    model, _, _ = _infer(fc([1, 128], 128, "INT4", "INT4"))
    model = isolate(model)
    inp = random_input(model)
    y = run(model, inp)
    rtw = int(ram_style == "ultra")
    attrs = {"mem_mode": "internal_decoupled", "ram_style": ram_style}
    model = _specialize(model, impl, part, (1, 1), runtime_writeable_weights=rtw, **attrs)
    node = model.graph.node[0]
    inst = getCustomOp(node)
    assert inst.get_weight_layout().tiles == 128 * 128
    model = stitch(model, part)
    if not rtw:
        assert np.array_equal(run(model, inp), y), "stitched IP differs from the Python execution"
        return
    w = model.get_initializer(node.input[1])
    words = inst.get_weight_layout().memstream_runtime_words(inst.get_logical_weights(w))
    readback: list[int] = []
    ctx = dict(inp)
    rtlsim_exec(model, ctx, _write_weights(words), _read_weights(len(words), readback))
    assert readback == words, "weights read back over AXI-lite"
    assert np.array_equal(ctx[model.graph.output[0].name], y), "stitched IP with written weights"


# -----------------------------------------------------------------------------
# Stitched IP: tiles over several beats of the weight stream


def _stitched_cycles(model: ModelWrapper, inp: dict[str, np.ndarray]) -> tuple[int, float]:
    """The cycles of one frame in stitched-IP rtlsim and the steady-state
    cycles of a frame, the extra cycles of three frames over one."""
    name = model.graph.input[0].name
    cycles = []
    for frames in (1, 3):
        rtlsim_exec(model, {name: np.concatenate([inp[name]] * frames)})
        cycles.append(int(model.get_metadata_prop("cycles_rtlsim")))
    return cycles[0], (cycles[1] - cycles[0]) / 2


# (TH, mem_mode, part): PE * SIMD = 8 weights per tile; TH = 3 streams them
# in two beats of WSIMD = 4 (fewer beats than TH), TH = 9 in eight of one
TILED = [
    (3, "external_mem", PART),
    (9, "external_mem", PART),
    (3, "internal_decoupled", PART_DSP58),
]


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
@pytest.mark.parametrize(
    "case", TILED, ids=["th%d-%s-%s" % (c[0], c[1], c[2].split("-")[0]) for c in TILED]
)
def test_fpgadataflow_dotprod_tiled_wsimd(case: tuple[int, str, str]) -> None:
    """Tiling (TH > 1) where TH does not divide PE*SIMD and a tile takes
    several narrower beats of the weight stream, in stitched-IP rtlsim. With
    the weights fetched over AXI-MM, get_exp_latency() matches a single frame
    and get_exp_cycles(), which takes the fetch at WSIMD weights per beat,
    the steady-state cycles of a frame."""
    th, mem_mode, part = case
    model, _, _ = _infer(fc([1, 9, 16], 6, "UINT4", "INT4"))
    model = isolate(model)
    inp = random_input(model)
    y = run(model, inp)
    model = _specialize(model, "rtl", part, (4, 2, th), mem_mode=mem_mode)
    inst = getCustomOp(model.graph.node[0])
    layout = inst.get_weight_layout()
    assert layout.wsimd < 8 and layout.nw < th
    model = stitch(model, part)
    assert np.array_equal(run(model, inp), y), "stitched IP differs from the Python execution"
    if mem_mode == "external_mem":
        inst = getCustomOp(model.get_nodes_by_op_type("DotProd_rtl")[0])
        exp, latency = inst.get_exp_cycles(), inst.get_exp_latency()
        single, per_frame = _stitched_cycles(model, inp)
        print(
            "CYCLES th%d exp %d latency %d single %d per_frame %g"
            % (th, exp, latency, single, per_frame)
        )
        assert np.isclose(latency, single, rtol=0.1, atol=20), (latency, single)
        assert np.isclose(exp, per_frame, rtol=0.1, atol=20), (exp, per_frame)


# -----------------------------------------------------------------------------
# Stitched IP: dynamic weights of an attention


def _dynamic_matmul(lead: list[int], n: int, k: int, mh: int, dt: str) -> ModelWrapper:
    """A MatMul of two activations, (*lead, N, K) x (*lead, K, MH)."""
    ishape, wshape = lead + [n, k], lead + [k, mh]
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["inp", "w"], ["out"])],
        "dynamic_matmul",
        [
            helper.make_tensor_value_info("inp", TensorProto.FLOAT, ishape),
            helper.make_tensor_value_info("w", TensorProto.FLOAT, wshape),
        ],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, None)],
    )
    model = ModelWrapper(qonnx_make_model(graph, producer_name="dotprod-test"))
    model.set_tensor_datatype("inp", DataType[dt])
    model.set_tensor_datatype("w", DataType[dt])
    return model.transform(InferShapes()).transform(InferDataTypes())


# (lead dimensions, N, K, MH, datatype, backend, part, (SIMD, PE))
DYNAMIC = [
    ([1, 3], 4, 16, 8, "INT8", "rtl", PART_DSP58, (8, 4)),  # (batch, heads)
    ([1], 6, 16, 8, "INT4", "hls", PART, (4, 2)),  # a single head
]


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
@pytest.mark.parametrize("case", DYNAMIC, ids=["lead%d-%s" % (len(c[0]), c[5]) for c in DYNAMIC])
def test_fpgadataflow_dotprod_dynamic_attention(case: tuple) -> None:
    """A MatMul of two activations of attention shape through InferDotProd
    (dynamic weights, one matrix per head) in stitched-IP rtlsim."""
    lead, n, k, mh, dt, impl, part, folding = case
    model = _dynamic_matmul(lead, n, k, mh, dt)
    inp = {
        name: gen_finn_dt_tensor(DataType[dt], model.get_tensor_shape(name))
        for name in ("inp", "w")
    }
    y = run(model, inp)
    model = model.transform(InferDotProd())
    inst = getCustomOp(model.get_nodes_by_op_type("DotProd")[0])
    assert inst.get_nodeattr("mem_mode") == "dynamic"
    assert inst.get_weight_matrices() == int(np.prod(lead))
    assert np.array_equal(run(model, inp), y), "Python execution of dynamic weights"
    model = _specialize(model, impl, part, folding)
    model = stitch(model, part)
    assert np.array_equal(run(model, inp), y), "stitched IP differs from the ONNX graph"


# -----------------------------------------------------------------------------
# Stitched IP: depthwise layers behind a slow producer


def _throttle(throttle: tuple[float, int]) -> Callable[[Any], None]:
    """A pre-hook throttling the input streams of the simulation: after
    throttle[0] beats, throttle[1] idle cycles."""

    def hook(sim: Any) -> None:
        stream_input = sim.stream_input
        sim.stream_input = lambda name, values: stream_input(name, values, throttle=throttle)

    return hook


# (kernel, backend, folding (SIMD, PE[, TH, Lanes])) of a depthwise layer of
# four channels over 4 x 4: a 4 x 4 kernel has a single window
SLOW_PRODUCER = [
    (4, "rtl", (1, 1)),
    (3, "rtl", (1, 2, 1, 2)),  # pixel lanes
    (2, "rtl", (4, 4)),  # window of 2 x 2 taps
    (4, "hls", (1, 1)),
]


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
@pytest.mark.parametrize(
    "case",
    SLOW_PRODUCER,
    ids=["k%d-%s-simd%d-pe%d" % (c[0], c[1], *c[2][:2]) for c in SLOW_PRODUCER],
)
def test_fpgadataflow_dotprod_depthwise_slow_producer(case: tuple, monkeypatch) -> None:
    """A depthwise layer whose producer sends a beat every 33 cycles
    completes two frames (no deadlock, #1698) with the right output."""
    # the default watchdog, so a deadlock aborts quickly
    monkeypatch.delenv("LIVENESS_THRESHOLD", raising=False)
    k, impl, folding = case
    model, _, _ = _infer(conv([1, 4, 4, 4], 4, k, "INT4", "INT3", group=4))
    model = isolate(model)
    frames = [random_input(model) for _ in range(2)]
    y = np.concatenate([run(model, x) for x in frames])
    model = _specialize(model, impl, PART, folding, mem_mode="internal_decoupled")
    model = stitch(model, PART)
    name = model.graph.input[0].name
    ctx = {name: np.concatenate([x[name] for x in frames])}
    rtlsim_exec(model, ctx, pre_hook=_throttle((1, 32)))
    # the throttle took effect: 32 idle cycles after each input beat
    inst = getCustomOp(model.get_nodes_by_op_type("DotProd_" + impl)[0])
    beats = 2 * int(np.prod(inst.get_folded_input_shape()[:-1]))
    assert int(model.get_metadata_prop("cycles_rtlsim")) >= 32 * beats
    assert np.array_equal(ctx[model.graph.output[0].name], y), "output behind a slow producer"

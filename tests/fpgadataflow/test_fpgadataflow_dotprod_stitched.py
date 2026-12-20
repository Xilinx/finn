# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Stitched-IP rtlsim of DotProd layers with their weight servers.

Each case isolates the DotProd node of one layer of
``test_fpgadataflow_dotprod`` (channels-last, without the Transposes
InferDotProd puts around convolutions), stitches it with FIFOs and simulates
the stitched IP against the Python execution of the node, which that test
holds against the ONNX layer. Covered: the memstream hierarchy
(internal_decoupled), the HLS core alone (internal_embedded), the weight
stream as a graph input (external), fetch_weights over AXI-MM
(external_mem) and the dynamic loader with one matrix per
vector group (dynamic); pumped compute and memory, runtime-writeable
weights over AXI-lite, and the weight IODMA of external weights. A chain of
two layers needs a width converter and FIFOs between them. CreateStitchedIP
runs the stream check in every case.
"""

import pytest

import copy
import numpy as np
import os
from onnx import TensorProto, helper
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.general import GiveUniqueNodeNames
from qonnx.transformation.infer_datatypes import InferDataTypes
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.util.basic import gen_finn_dt_tensor, qonnx_make_model
from test_fpgadataflow_dotprod import CLK_NS, LAYERS, PART, PART_DSP48E1, PART_DSP58, fc
from typing import Any

import finn.core.onnx_exec as oxe
from finn.core.rtlsim_exec import rtlsim_exec
from finn.transformation.bipolar_to_xnor import ConvertBipolarToXnorPopcount
from finn.transformation.fpgadataflow.create_stitched_ip import CreateStitchedIP
from finn.transformation.fpgadataflow.hlssynth_ip import HLSSynthIP
from finn.transformation.fpgadataflow.infer_dotprod import InferDotProd
from finn.transformation.fpgadataflow.insert_dwc import InsertDWC
from finn.transformation.fpgadataflow.insert_fifo import InsertFIFO
from finn.transformation.fpgadataflow.insert_iodma import InsertIODMA
from finn.transformation.fpgadataflow.prepare_ip import PrepareIP
from finn.transformation.fpgadataflow.specialize_layers import SpecializeLayers
from finn.util.basic import make_build_dir
from finn.util.data_packing import weight_stream_to_memory_image


def isolate(model: ModelWrapper) -> ModelWrapper:
    """The DotProd node of model alone, with its input and output in the
    node's (channels-last) shapes and its weights as initializer."""
    node = model.get_nodes_by_op_type("DotProd")[0]
    inst = getCustomOp(node)
    i, w, o = node.input[0], node.input[1], node.output[0]
    graph = helper.make_graph(
        [node],
        "dotprod",
        [helper.make_tensor_value_info(i, TensorProto.FLOAT, inst.get_normal_input_shape())],
        [helper.make_tensor_value_info(o, TensorProto.FLOAT, inst.get_normal_output_shape())],
    )
    iso = ModelWrapper(qonnx_make_model(graph, producer_name="dotprod-stitched"))
    iso.set_initializer(w, model.get_initializer(w))
    for t in (i, w, o):
        iso.set_tensor_datatype(t, model.get_tensor_datatype(t))
    return iso.transform(InferShapes())


def to_graph_input(model: ModelWrapper, name: str, shape: tuple[int, ...]) -> None:
    """Turn the initializer name into a graph input of the given shape."""
    model.del_initializer(name)
    for vi in [vi for vi in model.graph.value_info if vi.name == name]:
        model.graph.value_info.remove(vi)
    model.graph.input.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, list(shape)))


def prepare(name: str) -> ModelWrapper:
    model = LAYERS[name][0]()
    if model.get_tensor_datatype("inp") == DataType["BIPOLAR"]:
        model = model.transform(ConvertBipolarToXnorPopcount())
    return isolate(model.transform(InferDotProd()))


def fold(model: ModelWrapper, name: str, impl: str, mem_mode: str, part: str) -> ModelWrapper:
    simd, pe, th, lanes = LAYERS[name][1]
    node = model.get_nodes_by_op_type("DotProd")[0]
    inst = getCustomOp(node)
    inst.set_nodeattr("SIMD", simd)
    inst.set_nodeattr("PE", pe)
    inst.set_nodeattr("mem_mode", mem_mode)
    inst.set_nodeattr(
        "preferred_impl_style", {"rtl": "rtl_dsp", "fabric": "rtl_fabric"}.get(impl, impl)
    )
    model = model.transform(SpecializeLayers(part))
    if impl in ("rtl", "fabric"):
        inst = getCustomOp(model.get_nodes_by_op_type("DotProd_rtl")[0])
        inst.set_nodeattr("TH", th)
        inst.set_nodeattr("Lanes", lanes)
        inst.set_nodeattr("dotpImpl", "fabric" if impl == "fabric" else "dsp")
    return model


def stitch(model: ModelWrapper, part: str) -> ModelWrapper:
    model = model.transform(InsertDWC())
    model = model.transform(InsertFIFO(create_shallow_fifos=True))
    model = model.transform(SpecializeLayers(part))
    model = model.transform(GiveUniqueNodeNames())
    for node in model.graph.node:
        if node.op_type.startswith("DotProd"):
            errs = getCustomOp(node).get_config_errors()
            assert errs == [], errs
    model = model.transform(PrepareIP(part, CLK_NS))
    model = model.transform(HLSSynthIP())
    model = model.transform(CreateStitchedIP(part, CLK_NS))
    model.set_metadata_prop("exec_mode", "rtlsim")
    return model


def run(model: ModelWrapper, inputs: dict[str, np.ndarray]) -> np.ndarray:
    return oxe.execute_onnx(model, inputs)[model.graph.output[0].name]


def random_input(model: ModelWrapper) -> dict[str, np.ndarray]:
    name = model.graph.input[0].name
    x = gen_finn_dt_tensor(model.get_tensor_datatype(name), model.get_tensor_shape(name))
    return {name: x}


# (layer, backend, mem_mode, part)
CASES = [
    ("fc", "hls", "internal_decoupled", PART),
    ("conv", "hls", "internal_decoupled", PART),
    ("deconv", "hls", "internal_decoupled", PART),
    ("fc_xnor", "hls", "internal_embedded", PART),
    ("fc", "rtl", "internal_decoupled", PART),
    ("conv_th", "rtl", "internal_decoupled", PART),
    ("fc_th", "rtl", "internal_decoupled", PART_DSP58),
    ("depthwise_lanes", "rtl", "internal_decoupled", PART),
    ("conv_window", "rtl", "internal_decoupled", PART),
    ("depthwise_window", "hls", "internal_decoupled", PART),
    ("conv_split", "rtl", "internal_decoupled", PART),
    ("conv_split_xnor", "hls", "internal_embedded", PART),
    ("grouped", "rtl", "external", PART),
    ("conv_xnor", "hls", "external", PART),
    # weights fetched over AXI-MM from the image in memblock.dat
    ("fc", "rtl", "external_mem", PART),
    ("fc_th", "rtl", "external_mem", PART),
    ("conv", "rtl", "external_mem", PART_DSP58),
    # a 2-bit weight beat: fetch_weights packs several beats per byte
    ("fc_subbyte", "rtl", "external_mem", PART),
]


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
@pytest.mark.parametrize("case", CASES, ids=["-".join(c[:3]) for c in CASES])
def test_fpgadataflow_dotprod_stitched(case: tuple[str, str, str, str]) -> None:
    name, impl, mem_mode, part = case
    model = prepare(name)
    inp = random_input(model)
    y = run(model, inp)
    model = fold(model, name, impl, mem_mode, part)
    if mem_mode == "external":
        # the weight stream is an input of the stitched IP; stitched rtlsim
        # takes the batch from the last input, so these layers have one frame
        node = model.graph.node[0]
        inst = getCustomOp(node)
        w_name = node.input[1]
        stream = inst.get_weight_stream(model.get_initializer(w_name))
        to_graph_input(model, w_name, stream.shape)
        # the stream carries weight values (BIPOLAR as +-1), not their encoding
        model.set_tensor_datatype(w_name, inst.get_input_datatype(1))
        inp[w_name] = stream
    model = stitch(model, part)
    assert np.array_equal(run(model, inp), y), "stitched IP differs from the Python execution"


def dynamic_fc(vecs: list[int], k: int, mh: int) -> tuple[ModelWrapper, dict[str, np.ndarray]]:
    """A MatMul of activations (*vecs, K) with one (K, MH) matrix per group
    of vecs[-1] vectors, both graph inputs, as a DotProd with dynamic
    weights."""
    idt, wdt = DataType["INT4"], DataType["INT3"]
    model = fc(vecs + [k], mh, idt.name, wdt.name).transform(InferDotProd())
    model = isolate(model)
    node = model.graph.node[0]
    inst = getCustomOp(node)
    inst.set_nodeattr("mem_mode", "dynamic")
    w_name = node.input[1]
    w = gen_finn_dt_tensor(wdt, inst.get_weight_shape())
    to_graph_input(model, w_name, w.shape)
    model.set_tensor_datatype(w_name, wdt)
    inst.minimize_accumulator_width(model)
    inp = random_input(model)
    inp[w_name] = w
    return model, inp


# (backend, part, PE): PE = MH = 6 loads every output column per beat
DYNAMIC = [("hls", PART, 2), ("rtl", PART, 2), ("rtl", PART_DSP48E1, 6)]


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
@pytest.mark.parametrize(
    "case", DYNAMIC, ids=["%s-%s-pe%d" % (c[0], c[1][:7], c[2]) for c in DYNAMIC]
)
def test_fpgadataflow_dotprod_stitched_dynamic(case: tuple[str, str, int]) -> None:
    """One matrix per (batch, head): the dynamic loader takes each matrix
    and replays it for the vectors of its group."""
    impl, part, pe = case
    model, inp = dynamic_fc([2, 2, 3], 8, 6)
    x, w = inp[model.graph.input[0].name], inp[model.graph.input[1].name]
    y = run(model, inp)
    assert np.array_equal(y, np.matmul(x, w)), "Python execution of dynamic weights"
    inst = getCustomOp(model.graph.node[0])
    inst.set_nodeattr("SIMD", 4)
    inst.set_nodeattr("PE", pe)
    inst.set_nodeattr("preferred_impl_style", "rtl_dsp" if impl == "rtl" else impl)
    model = model.transform(SpecializeLayers(part))
    model = stitch(model, part)
    assert np.array_equal(run(model, inp), y), "stitched IP differs from the Python execution"


def _fc_chain() -> ModelWrapper:
    """Two MatMuls (INT4 x INT3, then the accumulator x INT2) as DotProds."""
    rng = np.random.default_rng(7)
    w0 = gen_finn_dt_tensor(DataType["INT3"], (12, 8))
    w1 = gen_finn_dt_tensor(DataType["INT2"], (8, 6))
    w0.flat[rng.integers(w0.size)] = -4
    nodes = [
        helper.make_node("MatMul", ["inp", "w0"], ["mid"]),
        helper.make_node("MatMul", ["mid", "w1"], ["out"]),
    ]
    graph = helper.make_graph(
        nodes,
        "dotprod_chain",
        [helper.make_tensor_value_info("inp", TensorProto.FLOAT, [2, 3, 12])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, None)],
        initializer=[
            helper.make_tensor("w0", TensorProto.FLOAT, w0.shape, w0.flatten()),
            helper.make_tensor("w1", TensorProto.FLOAT, w1.shape, w1.flatten()),
        ],
    )
    model = ModelWrapper(qonnx_make_model(graph, producer_name="dotprod-chain"))
    model.set_tensor_datatype("inp", DataType["INT4"])
    model.set_tensor_datatype("w0", DataType["INT3"])
    model.set_tensor_datatype("w1", DataType["INT2"])
    model = model.transform(InferShapes())
    return model.transform(InferDataTypes())


# per layer: (backend, SIMD, PE, mem_mode)
CHAINS: list[list[tuple[str, int, int, str]]] = [
    [("rtl", 4, 2, "internal_decoupled"), ("hls", 4, 3, "internal_decoupled")],
    [("hls", 6, 4, "internal_embedded"), ("hls", 2, 1, "internal_decoupled")],
]


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
@pytest.mark.parametrize("chain", CHAINS, ids=["chain%d" % i for i in range(len(CHAINS))])
def test_fpgadataflow_dotprod_stitched_chain(chain: list[tuple[str, int, int, str]]) -> None:
    """InsertDWC and InsertFIFO between two DotProds of different folding."""
    model = _fc_chain()
    inp = random_input(model)
    y = run(model, inp)
    model = model.transform(InferDotProd())
    assert [n.op_type for n in model.graph.node] == ["DotProd", "DotProd"]
    attrs: dict[str, Any]
    for node, (impl, simd, pe, mem_mode) in zip(model.graph.node, chain):
        inst = getCustomOp(node)
        style = "rtl_dsp" if impl == "rtl" else impl
        attrs = {"SIMD": simd, "PE": pe, "mem_mode": mem_mode, "preferred_impl_style": style}
        for k, v in attrs.items():
            inst.set_nodeattr(k, v)
    assert np.array_equal(run(model, inp), y)
    model = model.transform(SpecializeLayers(PART))
    model = stitch(model, PART)
    ops = [n.op_type for n in model.graph.node]
    assert any(op.startswith("StreamingDataWidthConverter") for op in ops), ops
    assert np.array_equal(run(model, inp), y), "stitched IP differs from the ONNX graph"


# (layer, backend, part, attributes): pumped compute (dotp_axi on ap_clk2x)
# and pumped memory (the memstream on ap_clk2x, half-width lines); mem_mode
# is the weight source (internal_decoupled unless given)
PUMPED = [
    ("fc", "rtl", PART_DSP58, {"pumpedCompute": 1}),
    ("fc", "rtl", PART_DSP48E1, {"pumpedCompute": 1}),
    ("fc", "rtl", PART_DSP58, {"pumpedCompute": 1, "mem_mode": "external_mem"}),
    ("conv", "rtl", PART, {"pumpedCompute": 1, "pumpedMemory": 1}),
    ("depthwise_window", "rtl", PART, {"pumpedCompute": 1}),
    ("fc", "hls", PART, {"pumpedMemory": 1}),
]


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
@pytest.mark.parametrize(
    "case",
    PUMPED,
    ids=[
        "-".join([c[0], c[1], c[2][:7]] + sorted(c[3][k] if k == "mem_mode" else k for k in c[3]))
        for c in PUMPED
    ],
)
def test_fpgadataflow_dotprod_stitched_pumped(case: tuple[str, str, str, dict]) -> None:
    """Pumped layers in a stitched IP with an ap_clk2x input."""
    name, impl, part, attrs = case
    model = prepare(name)
    inp = random_input(model)
    y = run(model, inp)
    attrs = dict(attrs)
    model = fold(model, name, impl, attrs.pop("mem_mode", "internal_decoupled"), part)
    inst = getCustomOp(model.graph.node[0])
    for k, v in attrs.items():
        inst.set_nodeattr(k, v)
    assert inst.get_verilog_top_module_intf_names()["clk2x"] == ["ap_clk2x"]
    model = stitch(model, part)
    assert np.array_equal(run(model, inp), y), "stitched IP differs from the Python execution"


@pytest.mark.fpgadataflow
def test_dotprod_pumped_tiled_rejected() -> None:
    """Pumped compute with tiling (TH > 1) is a configuration error, as it
    was for the legacy tiled RTL layer."""
    model = fold(prepare("fc_th"), "fc_th", "rtl", "internal_decoupled", PART)
    inst = getCustomOp(model.graph.node[0])
    assert inst.get_config_errors() == []
    inst.set_nodeattr("pumpedCompute", 1)
    assert inst.get_config_errors() == ["pumpedCompute needs SIMD > 1 and no tiling"]


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
@pytest.mark.parametrize("impl", ["hls", "rtl"])
def test_fpgadataflow_dotprod_runtime_weights(impl: str) -> None:
    """Runtime-writeable weights: the memstream reads back the weights of the
    build over AXI-lite as the words of the driver's weight files, and
    weights written at runtime take effect."""
    name = "conv"
    model = prepare(name)
    node = model.graph.node[0]
    w_old = model.get_initializer(node.input[1])
    inp = random_input(model)
    w_new = gen_finn_dt_tensor(model.get_tensor_datatype(node.input[1]), w_old.shape)
    ref = copy.deepcopy(model)
    ref.set_initializer(node.input[1], w_new)
    y_new = run(ref, inp)
    model = fold(model, name, impl, "internal_decoupled", PART)
    inst = getCustomOp(model.graph.node[0])
    inst.set_nodeattr("runtime_writeable_weights", 1)
    assert inst.get_verilog_top_module_intf_names()["axilite"] == ["s_axilite"]
    layout = inst.get_weight_layout()
    old_words = layout.memstream_runtime_words(inst.get_logical_weights(w_old))
    new_words = layout.memstream_runtime_words(inst.get_logical_weights(w_new))
    # the driver's weight file holds the same words
    path = os.path.join(make_build_dir("dotprod_rtw_"), "w.dat")
    inst.make_weight_file(w_new, "decoupled_runtime", path)
    with open(path) as f:
        assert [int(v, 16) for v in f.read().split()] == new_words
    model = stitch(model, PART)
    # two frames: the first flushes the weights in flight
    x = np.concatenate([inp[model.graph.input[0].name]] * 2)
    readback: list[int] = []

    def read_weights(sim: Any) -> None:
        addrs = [4 * i for i in range(len(old_words))]
        handle = sim.read_axilite("s_axilite_0", iter(addrs))
        sim.run()
        readback.extend(int(handle[a], 16) for a in addrs)

    rtlsim_exec(model, {model.graph.input[0].name: x}, pre_hook=read_weights)
    assert readback == old_words

    def write_weights(sim: Any) -> None:
        writes = [(4 * i, format(v, "x")) for i, v in enumerate(new_words)]
        sim.write_axilite("s_axilite_0", iter(writes))
        sim.run()

    ctx = {model.graph.input[0].name: x}
    rtlsim_exec(model, ctx, pre_hook=write_weights)
    y = ctx[model.graph.output[0].name]
    assert np.array_equal(y[1:], y_new), "outputs with the written weights"


@pytest.mark.fpgadataflow
def test_dotprod_weight_iodma() -> None:
    """External weights of a DotProd (graph initializer) get a weight IODMA
    holding one pass of the declared weight stream, (beats, WSIMD), which
    it replays."""
    model = prepare("fc_th")
    model = fold(model, "fc_th", "rtl", "external", PART)
    node = model.graph.node[0]
    inst = getCustomOp(node)
    w = model.get_initializer(node.input[1])
    model = model.transform(InsertIODMA(max_intfwidth=32))
    model = model.transform(GiveUniqueNodeNames())
    dmas = model.get_nodes_by_op_type("IODMA_hls")
    assert len(dmas) == 3
    wdma = [d for d in dmas if model.get_initializer(d.input[0]) is not None][0]
    layout = inst.get_weight_layout()
    image = model.get_initializer(wdma.input[0])
    assert image.shape == (layout.beats, layout.wsimd)
    assert np.array_equal(image, inst.get_iodma_weight_image(w))
    # the IODMA reads the memory image of the pass, each beat padded to bytes
    dma = getCustomOp(wdma)
    dma_bits = int(np.prod(dma.get_normal_input_shape())) * dma.get_input_datatype().bitwidth()
    mem = weight_stream_to_memory_image(image, inst.get_input_datatype(1))
    assert dma_bits == 8 * len(mem)

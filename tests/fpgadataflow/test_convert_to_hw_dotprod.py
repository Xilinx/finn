# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Graphs through InferDotProd, SetFolding, SpecializeLayers and node-by-node
simulation of their DotProd layers against the ONNX execution of the
original graph: CNV w1a1 through the dataflow builder's streamlining (XNOR
popcounts, HLS cppsim), and a MobileNet-style integer
graph (dense, depthwise, grouped, dilated and transposed convolutions and a
classifier, RTL rtlsim)."""

import pytest

import numpy as np
import torch
from brevitas.export import export_qonnx
from importlib import resources
from onnx import TensorProto, helper
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.general import GiveUniqueNodeNames
from qonnx.transformation.infer_datatypes import InferDataTypes
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.transformation.lower_convs_to_matmul import LowerConvsToMatMul
from qonnx.util.basic import gen_finn_dt_tensor, qonnx_make_model
from qonnx.util.cleanup import cleanup as qonnx_cleanup
from test_fpgadataflow_dotprod import conv, fc

import finn.core.onnx_exec as oxe
import finn.transformation.streamline.absorb as absorb
from finn.builder.build_dataflow_config import DataflowBuildConfig
from finn.builder.build_dataflow_steps import (
    step_qonnx_to_finn,
    step_streamline,
    step_tidy_up,
)
from finn.transformation.bipolar_to_xnor import ConvertBipolarToXnorPopcount
from finn.transformation.fpgadataflow.compile_cppsim import CompileCppSim
from finn.transformation.fpgadataflow.infer_dotprod import InferDotProd
from finn.transformation.fpgadataflow.prepare_cppsim import PrepareCppSim
from finn.transformation.fpgadataflow.prepare_ip import PrepareIP
from finn.transformation.fpgadataflow.prepare_rtlsim import PrepareRTLSim
from finn.transformation.fpgadataflow.set_exec_mode import SetExecMode
from finn.transformation.fpgadataflow.set_folding import SetFolding
from finn.transformation.fpgadataflow.specialize_layers import SpecializeLayers
from finn.transformation.streamline import Streamline
from finn.transformation.streamline.reorder import MakeMaxPoolNHWC
from finn.util.basic import make_build_dir, robust_rmtree
from finn.util.test import get_test_model_trained

PART = "xczu7ev-ffvc1156-2-e"
CLK_NS = 5


def _dotprods(model: ModelWrapper) -> list:
    return [n for n in model.graph.node if n.op_type.startswith("DotProd")]


def _run(model: ModelWrapper, x: np.ndarray) -> np.ndarray:
    return oxe.execute_onnx(model, {model.graph.input[0].name: x})[model.graph.output[0].name]


def _streamline_lowered(model: ModelWrapper) -> ModelWrapper:
    """The streamlining with convolutions lowered to Im2Col + MatMul, as the
    builder ran it before DotProd: the reference for the Transposes left."""
    model = model.transform(absorb.AbsorbScalarBiasIntoMultiThreshold())
    model = model.transform(Streamline())
    model = model.transform(LowerConvsToMatMul())
    model = model.transform(MakeMaxPoolNHWC())
    model = model.transform(absorb.AbsorbTransposeIntoMultiThreshold())
    model = model.transform(MakeMaxPoolNHWC())
    return model.transform(absorb.AbsorbConsecutiveTransposes())


def _cnv_w1a1() -> ModelWrapper:
    build_dir = make_build_dir(prefix="test_dotprod_cnv_")
    try:
        onnx_path = f"{build_dir}/cnv_w1a1.onnx"
        export_qonnx(
            get_test_model_trained("CNV", 1, 1), torch.randn(1, 3, 32, 32), onnx_path, dynamo=False
        )
        qonnx_cleanup(onnx_path, out_file=onnx_path)
        return ModelWrapper(onnx_path)
    finally:
        robust_rmtree(build_dir)


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
def test_convert_to_hw_dotprod_cnv_w1a1() -> None:
    """CNV w1a1 through step_streamline: every
    convolution and matrix-vector product becomes a DotProd (8 XNOR
    popcounts), no lowering to MatMul, the transposes cancel, the thresholds
    stay MultiThresholds; folded by SetFolding and run in cppsim."""
    model = _cnv_w1a1()
    ref = resources.files("finn.qnn-data") / "cifar10/cifar10-test-data-class3.npz"
    with resources.as_file(ref) as fn:
        x = (np.load(fn)["arr_0"].astype(np.float32) / 255).reshape(1, 3, 32, 32)
    cfg = DataflowBuildConfig(output_dir="", synth_clk_period_ns=CLK_NS, generate_outputs=[])
    model = step_qonnx_to_finn(model, cfg)
    model = step_tidy_up(model, cfg)
    y = _run(model, x)
    lowered = _streamline_lowered(model)
    model = step_streamline(model, cfg)
    ops = [n.op_type for n in model.graph.node]
    assert ops.count("DotProd") == 9 and "Im2Col" not in ops and "MatMul" not in ops
    # the Transposes cancel as those of LowerConvsToMatMul do
    lowered_ops = [n.op_type for n in lowered.graph.node]
    assert ops.count("Transpose") == lowered_ops.count("Transpose"), (ops, lowered_ops)
    insts = [getCustomOp(n) for n in _dotprods(model)]
    assert [i.get_nodeattr("Kind") for i in insts] == ["conv"] * 6 + ["fc"] * 3
    assert [i.is_xnor() for i in insts] == [False] + [True] * 8
    # the float scaling behind the last layer may round differently
    assert np.allclose(_run(model, x), y, rtol=1e-5, atol=1e-5), "Python execution"

    # embedded weights: the streamed ones of CNV would take 100 MB of npy for cppsim
    for inst in insts:
        inst.set_nodeattr("mem_mode", "internal_embedded")
    model = model.transform(SpecializeLayers(PART))
    model = model.transform(SetFolding(target_cycles_per_frame=20000, two_pass_relaxation=False))
    assert all(n.op_type == "DotProd_hls" for n in _dotprods(model))
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(PrepareCppSim())
    model = model.transform(CompileCppSim())
    model = model.transform(SetExecMode("cppsim"))
    assert np.allclose(_run(model, x), y, rtol=1e-5, atol=1e-5), "cppsim of the DotProd layers"


def _mobilenet_style() -> ModelWrapper:
    """A MobileNet-style integer graph (activations quantized to INT4): dense
    stem with stride 2 and padding, depthwise / pointwise pairs, a grouped and
    a dilated convolution, an upsampling ConvTranspose, global pooling and a
    classifier MatMul."""
    rng = np.random.default_rng(8)
    nodes = []
    # Quant to INT4 between the layers: integer tensors, exact in float32
    inits = [
        helper.make_tensor("scale", TensorProto.FLOAT, [], [1.0]),
        helper.make_tensor("zeropt", TensorProto.FLOAT, [], [0.0]),
        helper.make_tensor("bits", TensorProto.FLOAT, [], [4.0]),
    ]

    def quant(src: str, dst: str) -> None:
        nodes.append(
            helper.make_node(
                "Quant",
                [src, "scale", "zeropt", "bits"],
                [dst],
                domain="qonnx.custom_op.general",
                signed=1,
                narrow=0,
                rounding_mode="ROUND",
            )
        )

    layers = [
        ("Conv", dict(kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1]), [8, 3, 3, 3]),
        ("Conv", dict(kernel_shape=[3, 3], pads=[1, 1, 1, 1], group=8), [8, 1, 3, 3]),
        ("Conv", dict(kernel_shape=[1, 1]), [16, 8, 1, 1]),
        (
            "Conv",
            dict(kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1], group=16),
            [16, 1, 3, 3],
        ),
        ("Conv", dict(kernel_shape=[3, 3], pads=[1, 1, 1, 1], group=4), [16, 4, 3, 3]),
        ("Conv", dict(kernel_shape=[3, 3], dilations=[2, 2], pads=[2, 2, 2, 2]), [8, 16, 3, 3]),
        (
            "ConvTranspose",
            dict(kernel_shape=[4, 4], strides=[2, 2], pads=[1, 1, 1, 1]),
            [8, 8, 4, 4],
        ),
    ]
    t = "inp"
    for i, (op, attrs, wshape) in enumerate(layers):
        w = rng.integers(-2, 3, size=wshape).astype(np.float32)
        inits.append(helper.make_tensor(f"w{i}", TensorProto.FLOAT, w.shape, w.flatten()))
        nodes.append(helper.make_node(op, [t, f"w{i}"], [f"a{i}"], **attrs))
        quant(f"a{i}", f"t{i}")
        t = f"t{i}"
    nodes.append(helper.make_node("GlobalAveragePool", [t], ["gap"]))
    nodes.append(helper.make_node("Flatten", ["gap"], ["flat"]))
    quant("flat", "rnd")
    w = rng.integers(-4, 4, size=(8, 10)).astype(np.float32)
    inits.append(helper.make_tensor("w_fc", TensorProto.FLOAT, w.shape, w.flatten()))
    nodes.append(helper.make_node("MatMul", ["rnd", "w_fc"], ["out"]))
    graph = helper.make_graph(
        nodes,
        "mobilenet_style",
        [helper.make_tensor_value_info("inp", TensorProto.FLOAT, [1, 3, 16, 16])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, None)],
        initializer=inits,
    )
    model = ModelWrapper(qonnx_make_model(graph, producer_name="dotprod-test"))
    model.set_tensor_datatype("inp", DataType["INT4"])
    # 4-bit weights: the narrowest that SpecializeLayers takes to DotProd_rtl
    for init in inits[3:]:
        model.set_tensor_datatype(init.name, DataType["INT4"])
    model = model.transform(InferShapes())
    return model.transform(InferDataTypes())


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
def test_convert_to_hw_dotprod_mobilenet_style() -> None:
    model = _mobilenet_style()
    rng = np.random.default_rng(9)
    x = rng.integers(-8, 8, size=(1, 3, 16, 16)).astype(np.float32)
    y = _run(model, x)
    model = model.transform(InferDotProd())
    insts = [getCustomOp(n) for n in _dotprods(model)]
    kinds = [i.get_lowering().kind for i in insts]
    assert kinds == ["conv", "depthwise", "conv", "depthwise", "conv", "conv", "deconv", "fc"]
    assert np.array_equal(_run(model, x), y), "Python execution after InferDotProd"

    model = model.transform(SpecializeLayers(PART))
    model = model.transform(SetFolding(target_cycles_per_frame=300, two_pass_relaxation=False))
    assert all(n.op_type == "DotProd_rtl" for n in _dotprods(model))
    dw = [getCustomOp(n) for n in _dotprods(model) if getCustomOp(n).get_lowering().lanes]
    assert any(
        i.uses_window() or i.get_nodeattr("Lanes") > 1 for i in dw
    ), "SetFolding takes several taps or pixel lanes for a depthwise layer"
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(PrepareIP(PART, CLK_NS))
    model = model.transform(PrepareRTLSim())
    model = model.transform(SetExecMode("rtlsim"))
    assert np.array_equal(_run(model, x), y), "rtlsim of the DotProd layers"


def _layer(op: str, wdt: str = "INT3", idt: str = "INT4", **attrs) -> ModelWrapper:
    """One Conv (or MatMul) layer."""
    if op == "MatMul":
        return fc([1, 12], 8, idt, wdt)
    return conv([1, 8, 6, 6], 8, 3, idt, wdt, **attrs)


@pytest.mark.fpgadataflow
def test_infer_dotprod_rejects() -> None:
    """InferDotProd leaves alone what DotProd does not compute: float
    operands and the plain product of two bipolar operands (to be converted
    to an XNOR popcount first)."""
    for model in (_layer("Conv", idt="FLOAT32"), _layer("MatMul", "BIPOLAR", "BIPOLAR")):
        model = model.transform(InferDotProd())
        assert not _dotprods(model)


@pytest.mark.fpgadataflow
@pytest.mark.parametrize(
    "layer,mem_mode,impl",
    [
        (dict(op="Conv", wdt="INT4"), "internal_decoupled", "fabric"),
        (dict(op="Conv", wdt="INT4", group=8), "internal_decoupled", "fabric"),
        (dict(op="Conv", wdt="INT4"), "internal_embedded", "hls"),
        (dict(op="Conv", wdt="UINT4"), "internal_decoupled", "hls"),
        (dict(op="Conv"), "internal_decoupled", "fabric"),
        (dict(op="Conv", idt="UINT2", wdt="INT4"), "internal_decoupled", "fabric"),
        (dict(op="Conv", idt="UINT2", wdt="INT4"), "internal_embedded", "hls"),
        (dict(op="Conv", idt="INT5", wdt="INT4"), "internal_decoupled", "rtl"),
        (dict(op="Conv", pads=[1] * 4, idt="UINT8", wdt="INT8"), "external", "rtl"),
        (dict(op="MatMul", wdt="BIPOLAR"), "internal_decoupled", "hls"),
    ],
)
def test_specialize_dotprod(layer: dict, mem_mode: str, impl: str) -> None:
    """SpecializeLayers takes DotProd_rtl where dotp_axi supports the operands
    and the weights are streamed: fabric dot products (dotpImpl fabric) for
    w * a <= 16 bits, the DSP cores for wider operands from 4 bits; else
    DotProd_hls, with LUT multipliers for operands below 4 bits."""
    model = _layer(**layer).transform(InferDotProd())
    getCustomOp(_dotprods(model)[0]).set_nodeattr("mem_mode", mem_mode)
    model = model.transform(SpecializeLayers(PART))
    backend = "rtl" if impl == "fabric" else impl
    assert [n.op_type for n in _dotprods(model)] == ["DotProd_" + backend]
    inst = getCustomOp(_dotprods(model)[0])
    narrow = min(inst.get_input_datatype(i).bitwidth() for i in (0, 1)) < 4
    if impl == "hls":
        assert inst.get_nodeattr("resType") == ("lut" if narrow else "auto")
    else:
        assert inst.get_nodeattr("dotpImpl") == ("fabric" if impl == "fabric" else "dsp")


@pytest.mark.fpgadataflow
def test_specialize_dotprod_xnor() -> None:
    """An XNOR popcount (BIPOLAR x BIPOLAR) with streamed weights takes the
    fabric dot products of DotProd_rtl, with embedded weights DotProd_hls."""
    for mem_mode, impl in (("internal_decoupled", "rtl"), ("internal_embedded", "hls")):
        model = _layer("MatMul", "BIPOLAR", "BIPOLAR").transform(ConvertBipolarToXnorPopcount())
        model = model.transform(InferDotProd())
        getCustomOp(_dotprods(model)[0]).set_nodeattr("mem_mode", mem_mode)
        model = model.transform(SpecializeLayers(PART))
        assert [n.op_type for n in _dotprods(model)] == ["DotProd_" + impl]
        if impl == "rtl":
            assert getCustomOp(_dotprods(model)[0]).get_nodeattr("dotpImpl") == "fabric"


@pytest.mark.fpgadataflow
@pytest.mark.parametrize(
    "layer,max_bits,style,exp",
    [
        # the lever: the widest w * a on the fabric
        (dict(op="Conv", wdt="INT4", idt="INT4"), 16, "", "fabric"),
        (dict(op="Conv", wdt="INT4", idt="INT4"), 8, "", "dsp"),
        (dict(op="Conv", wdt="INT2", idt="UINT2"), 0, "", "hls"),
        (dict(op="Conv", wdt="INT8", idt="INT8"), 64, "", "fabric"),
        # "rtl" follows it too, from 2 bits on the DSP slices beyond it
        (dict(op="Conv", wdt="INT4", idt="INT4"), 16, "rtl", "fabric"),
        (dict(op="Conv", wdt="INT4", idt="INT4"), 8, "rtl", "dsp"),
        (dict(op="Conv", wdt="INT8", idt="UINT2"), 8, "rtl", "dsp"),
        # "hls", "rtl_dsp" and "rtl_fabric" take precedence over it
        (dict(op="Conv", wdt="INT4", idt="INT4"), 16, "hls", "hls"),
        (dict(op="Conv", wdt="INT4", idt="INT4"), 16, "rtl_dsp", "dsp"),
        (dict(op="Conv", wdt="INT8", idt="INT8"), 0, "rtl_fabric", "fabric"),
        # where the asked core cannot compute the layer: HLS, with a warning
        (dict(op="Conv", wdt="UINT4", idt="UINT4"), 16, "rtl_dsp", "hls"),
    ],
)
def test_specialize_dotprod_fabric_lever(layer: dict, max_bits: int, style: str, exp: str) -> None:
    """SpecializeLayers' fabric_max_bits (DataflowBuildConfig
    fabric_dotp_max_bits) bounds the fabric dot products that DotProd_rtl takes
    automatically or with preferred_impl_style "rtl"; "hls", "rtl_dsp" and
    "rtl_fabric" override it."""
    model = _layer(**layer).transform(InferDotProd())
    getCustomOp(_dotprods(model)[0]).set_nodeattr("preferred_impl_style", style)
    model = model.transform(SpecializeLayers(PART, fabric_max_bits=max_bits))
    inst = getCustomOp(_dotprods(model)[0])
    if exp == "hls":
        assert _dotprods(model)[0].op_type == "DotProd_hls"
    else:
        assert _dotprods(model)[0].op_type == "DotProd_rtl"
        assert inst.get_nodeattr("dotpImpl") == exp


@pytest.mark.fpgadataflow
@pytest.mark.parametrize("group", [1, 2, 8])
def test_set_folding_dotprod(group: int) -> None:
    """SetFolding reaches its target with legal foldings: SIMD within the
    channels of a group, PE within its outputs; beyond them several kernel
    positions per beat (dense with G = 1, depthwise) and pixel lanes. A
    dense layer takes the SIMD between the channels and the window beat
    that the target needs (as the legacy layers did), the channel folds as
    window columns."""
    model = _layer("Conv", group=group).transform(InferDotProd())
    # the RTL backend on the DSP slices, for its pixel lanes
    getCustomOp(_dotprods(model)[0]).set_nodeattr("preferred_impl_style", "rtl_dsp")
    model = model.transform(SpecializeLayers(PART))
    for target in (10000, 1000, 300, 50):
        model = model.transform(
            SetFolding(
                target_cycles_per_frame=target, mvau_wwidth_max=256, two_pass_relaxation=False
            )
        )
        inst = getCustomOp(_dotprods(model)[0])
        assert inst.get_config_errors() == []
        if target == 50 and group == 8:
            assert inst.uses_window() and inst.get_nodeattr("SIMD") in (3, 9)
        if target == 50 and group == 1:
            assert inst.uses_window() and inst.get_nodeattr("SIMD") in (24, 72)
        if target == 50 and group == 2:
            assert not inst.uses_window() and inst.get_nodeattr("SIMD") == 4
        if target == 1000 and group == 1:
            # 16 pixels x 8 rows x 72 / SIMD cycles: SIMD 12, the channel folds
            # as columns of 4 channels (KH x 1 x 4, no split), S = 6 sub-beats
            # from the column buffers
            assert inst.get_nodeattr("SIMD") == 12, inst.get_nodeattr("SIMD")
            win = inst.get_window()
            assert inst.uses_window() and win.split == 1 and win.colbuf


@pytest.mark.fpgadataflow
def test_infer_dotprod_dynamic_matmul() -> None:
    """A MatMul of two activations, (B, H, N, K) x (B, H, K, MH), becomes a
    DotProd with dynamic weights, one matrix per (batch, head)."""
    ishape, wshape = [2, 2, 3, 8], [2, 2, 8, 6]
    node = helper.make_node("MatMul", ["a", "b"], ["out"])
    graph = helper.make_graph(
        [node],
        "dynamic_matmul",
        [
            helper.make_tensor_value_info("a", TensorProto.FLOAT, ishape),
            helper.make_tensor_value_info("b", TensorProto.FLOAT, wshape),
        ],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, None)],
    )
    model = ModelWrapper(qonnx_make_model(graph, producer_name="dotprod-test"))
    model.set_tensor_datatype("a", DataType["INT4"])
    model.set_tensor_datatype("b", DataType["INT3"])
    model = model.transform(InferShapes()).transform(InferDataTypes())
    inp = {
        "a": gen_finn_dt_tensor(DataType["INT4"], ishape),
        "b": gen_finn_dt_tensor(DataType["INT3"], wshape),
    }
    y = oxe.execute_onnx(model, inp)["out"]
    model = model.transform(InferDotProd())
    insts = [getCustomOp(n) for n in _dotprods(model)]
    assert len(insts) == 1 and insts[0].get_nodeattr("mem_mode") == "dynamic"
    assert insts[0].get_weight_matrices() == 4
    assert np.array_equal(oxe.execute_onnx(model, inp)["out"], y)
    odt = insts[0].get_output_datatype()
    # datatype bounds: 8 products of INT4 x INT3
    assert odt.min() <= 8 * -8 * 3 and odt.max() >= 8 * 64

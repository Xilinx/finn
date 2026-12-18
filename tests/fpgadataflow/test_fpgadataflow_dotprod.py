# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""The DotProd layer per kind and backend against the ONNX execution of the
original layer.

Each case builds one ONNX layer (MatMul, Conv, ConvTranspose), runs it as the
reference, converts it with InferDotProd and checks the Python execution, then
folds and specializes it and checks cppsim (HLS) or rtlsim (HLS, RTL) against
the reference. rtlsim cases also hold cycles_rtlsim (a single inference)
against get_exp_latency(). The mutation tests show that a wrong weight
order or read nest fails these checks.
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
from typing import Any

import finn.core.onnx_exec as oxe
from finn.custom_op.fpgadataflow import hlsbackend
from finn.custom_op.fpgadataflow.dotprod import DotProd
from finn.custom_op.fpgadataflow.hls.dotprod_hls import ap_int_max_w_streamed
from finn.transformation.bipolar_to_xnor import ConvertBipolarToXnorPopcount
from finn.transformation.fpgadataflow.compile_cppsim import CompileCppSim
from finn.transformation.fpgadataflow.hlssynth_ip import HLSSynthIP
from finn.transformation.fpgadataflow.infer_dotprod import InferDotProd
from finn.transformation.fpgadataflow.prepare_cppsim import PrepareCppSim
from finn.transformation.fpgadataflow.prepare_ip import PrepareIP
from finn.transformation.fpgadataflow.prepare_rtlsim import PrepareRTLSim
from finn.transformation.fpgadataflow.set_exec_mode import SetExecMode
from finn.transformation.fpgadataflow.specialize_layers import SpecializeLayers
from finn.util.dotp_lowering import ConvLowering
from finn.util.launcher import expected_release
from finn.util.weight_layout import WeightLayout
from finn_test_helpers import assert_hls_ii, assert_midstream_reset

PART = "xczu7ev-ffvc1156-2-e"  # DSP48E2
PART_DSP58 = "xcvc1902-vsva2197-2MP-e-S"
PART_DSP48E1 = "xc7z020clg400-1"
CLK_NS = 5


def make_layer(op: str, ishape: list[int], wshape: list[int], idt: str, wdt: str, **attrs: Any):
    """A graph of one MatMul, Conv or ConvTranspose with static weights."""
    rng = np.random.default_rng(sum(map(ord, f"{op}{ishape}{wshape}{attrs}")))
    w_dt = DataType[wdt]
    w = gen_finn_dt_tensor(w_dt, wshape)
    if w_dt.signed() and w_dt != DataType["BIPOLAR"]:
        # make the weights take the most negative value: not narrow
        w.flat[rng.integers(w.size)] = w_dt.min()
    node = helper.make_node(op, ["inp", "w"], ["out"], **attrs)
    graph = helper.make_graph(
        [node],
        "dotprod_layer",
        [helper.make_tensor_value_info("inp", TensorProto.FLOAT, ishape)],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, None)],
        initializer=[helper.make_tensor("w", TensorProto.FLOAT, w.shape, w.flatten())],
    )
    model = ModelWrapper(qonnx_make_model(graph, producer_name="dotprod-test"))
    model.set_tensor_datatype("inp", DataType[idt])
    model.set_tensor_datatype("w", w_dt)
    model = model.transform(InferShapes())
    return model.transform(InferDataTypes())


def conv(ishape, mh, k, idt, wdt, group=1, **attrs):
    nd = len(ishape) - 2
    kernel = [k] * nd if isinstance(k, int) else k
    wshape = [mh, ishape[1] // group] + kernel
    return make_layer("Conv", ishape, wshape, idt, wdt, kernel_shape=kernel, group=group, **attrs)


def deconv(ishape, mh, k, idt, wdt, **attrs):
    nd = len(ishape) - 2
    kernel = [k] * nd
    return make_layer(
        "ConvTranspose", ishape, [ishape[1], mh] + kernel, idt, wdt, kernel_shape=kernel, **attrs
    )


def fc(ishape, mh, idt, wdt):
    return make_layer("MatMul", ishape, [ishape[-1], mh], idt, wdt)


# name -> (layer, folding (SIMD, PE, TH, Lanes))
LAYERS: dict[str, tuple[Any, tuple[int, int, int, int]]] = {
    "fc": (lambda: fc([2, 3, 12], 8, "INT4", "INT3"), (4, 2, 1, 1)),
    "fc_th": (lambda: fc([4, 12], 6, "UINT4", "INT4"), (3, 3, 2, 1)),
    "fc_xnor": (lambda: fc([2, 16], 8, "BIPOLAR", "BIPOLAR"), (4, 4, 1, 1)),
    "fc_unsigned_w": (lambda: fc([1, 10], 6, "INT5", "UINT3"), (5, 3, 1, 1)),
    # a weight tile of PE*SIMD*W = 9216 bits, beyond the 8191 bits of the
    # other ap_ints (one stream beat; one ROM word per PE when embedded)
    "fc_wide": (lambda: fc([2, 576], 32, "INT2", "INT2"), (288, 16, 1, 1)),
    "conv": (
        lambda: conv([1, 4, 7, 6], 6, 3, "INT3", "INT4", strides=[2, 1], pads=[1, 0, 1, 2]),
        (2, 3, 1, 1),
    ),
    "conv_th": (lambda: conv([1, 4, 5, 6], 4, 3, "INT4", "INT3"), (2, 2, 2, 1)),
    "conv1d": (
        lambda: conv([1, 3, 12], 4, 3, "UINT5", "INT4", dilations=[2], pads=[2, 1]),
        (3, 2, 1, 1),
    ),
    "conv_xnor": (lambda: conv([1, 8, 5, 5], 4, 3, "BIPOLAR", "BIPOLAR"), (4, 2, 1, 1)),
    "grouped": (
        lambda: conv([1, 8, 5, 5], 6, 3, "INT4", "INT4", group=2, pads=[1] * 4),
        (2, 3, 1, 1),
    ),
    "depthwise": (
        lambda: conv([1, 6, 6, 6], 6, 3, "INT4", "INT3", group=6, pads=[1] * 4),
        (1, 3, 1, 1),
    ),
    "depthwise_lanes": (
        lambda: conv(
            [1, 4, 6, 8], 4, 3, "UINT3", "INT4", group=4, strides=[1, 2], pads=[0, 1, 0, 1]
        ),
        (1, 2, 1, 2),
    ),
    # several kernel positions per beat (window): SIMD = KH x G columns of
    # all channels (dense) or of PE channels (depthwise)
    "conv_window": (
        lambda: conv([1, 4, 7, 6], 6, 3, "INT3", "INT4", strides=[2, 1], pads=[1, 0, 1, 2]),
        (12, 3, 1, 1),
    ),
    "conv1d_window": (
        lambda: conv([1, 3, 12], 4, 3, "UINT5", "INT4", dilations=[2], pads=[2, 1]),
        (9, 2, 1, 1),
    ),
    "depthwise_window": (
        lambda: conv([1, 6, 6, 6], 6, 3, "INT4", "INT3", group=6, pads=[1] * 4),
        (3, 3, 1, 1),
    ),
    "depthwise_window_lanes": (
        lambda: conv(
            [1, 4, 6, 8], 4, 3, "UINT3", "INT4", group=4, strides=[1, 2], pads=[0, 1, 0, 1]
        ),
        (9, 2, 1, 2),
    ),
    # a SIMD between the read nest's and the window's: dense, the channel
    # folds as columns of E channels with beats of KH x G columns, split
    # into R = KH*G*E/SIMD dot-product beats where KH does not divide SIMD;
    # depthwise, R = KH*G/SIMD; two frames each
    "conv_split": (
        lambda: conv([2, 6, 6, 6], 4, 3, "INT4", "INT3", pads=[1] * 4),
        (9, 2, 1, 1),  # E = 3, G = 1, S = 6
    ),
    "conv_split27": (
        lambda: conv([2, 6, 6, 6], 4, 3, "INT4", "INT3", pads=[1] * 4),
        (27, 4, 1, 1),  # E = 3, G = 3, S = 2
    ),
    "conv_split_lt": (
        lambda: conv([2, 8, 7, 6], 6, 3, "UINT3", "INT4", strides=[2, 1], pads=[1, 0, 1, 2]),
        (6, 3, 1, 1),  # SIMD < C, not dividing it: E = 2, G = 1, S = 12
    ),
    "conv_split_res": (
        lambda: conv([2, 4, 5, 6], 4, [2, 3], "INT4", "INT3", pads=[0, 1, 0, 1]),
        (3, 2, 1, 1),  # KH = 2 does not divide SIMD: E = 1, G = 3, R = 2
    ),
    "conv_split_xnor": (
        lambda: conv([2, 6, 5, 5], 4, 3, "BIPOLAR", "BIPOLAR"),
        (9, 2, 1, 1),
    ),
    "depthwise_split": (
        lambda: conv([2, 4, 7, 9], 4, [3, 5], "INT4", "INT3", group=4, pads=[1, 2, 1, 2]),
        (5, 2, 1, 1),  # G = 5, R = 3
    ),
    # C = 64, 3 x 3: the legacy SIMD values between C and K*K*C
    **{
        f"conv64_s{simd}": (
            lambda: conv([1, 64, 4, 4], 4, 3, "INT2", "INT2"),
            (simd, 2, 1, 1),
        )
        for simd in (72, 96, 144, 288)
    },
    # extreme folding: no neuron fold (PE = MH), a single beat per dot
    # product (SIMD = MW), both; a weight beat narrower than a byte
    "fc_nf1_sf1": (lambda: fc([2, 16], 8, "INT4", "INT3"), (16, 8, 1, 1)),
    "fc_sf1": (lambda: fc([2, 16], 8, "INT4", "INT3"), (16, 2, 1, 1)),
    "fc_nf1": (lambda: fc([2, 16], 8, "INT4", "INT3"), (4, 8, 1, 1)),
    "fc_subbyte": (lambda: fc([2, 6], 4, "INT4", "INT2"), (1, 1, 1, 1)),
    # 8-bit unsigned activations (the INT8 core of DSP58 takes them as 9 bits)
    "fc_uint8": (lambda: fc([2, 24], 4, "UINT8", "INT8"), (8, 2, 1, 1)),
    "depthwise_int8_lanes": (
        lambda: conv(
            [1, 4, 6, 8], 4, 3, "UINT8", "INT8", group=4, strides=[1, 2], pads=[0, 1, 0, 1]
        ),
        (1, 2, 1, 2),
    ),
    # 2D dilation in the read nest and in the window (whole pixels)
    "conv_dil2d": (
        lambda: conv([1, 4, 9, 9], 4, 3, "INT4", "INT3", dilations=[2, 2]),
        (4, 2, 1, 1),
    ),
    "conv_dil2d_window": (
        lambda: conv([1, 4, 9, 9], 4, 3, "INT4", "INT3", dilations=[2, 2]),
        (12, 2, 1, 1),
    ),
    "conv_dil21": (
        lambda: conv([1, 4, 9, 9], 4, 3, "INT4", "INT3", dilations=[2, 1]),
        (12, 2, 1, 1),
    ),
    "depthwise_dil2d": (
        lambda: conv([1, 4, 9, 9], 4, 3, "INT4", "INT3", group=4, dilations=[2, 2]),
        (1, 2, 1, 1),
    ),
    # depthwise XNOR popcount and depthwise unsigned weights (HLS only)
    "depthwise_xnor": (
        lambda: conv([1, 4, 5, 5], 4, 3, "BIPOLAR", "BIPOLAR", group=4),
        (1, 2, 1, 1),
    ),
    "depthwise_unsigned_w": (
        lambda: conv([1, 4, 5, 5], 4, 3, "INT4", "UINT4", group=4),
        (1, 2, 1, 1),
    ),
    # pads beyond the kernel size
    "conv_bigpad": (
        lambda: conv([1, 4, 6, 6], 4, 3, "INT4", "INT3", pads=[3, 0, 4, 1]),
        (2, 2, 1, 1),
    ),
    # one input channel per group broadcast to two outputs (issue #918)
    "grouped_mult": (
        lambda: conv([1, 4, 5, 5], 8, 3, "INT4", "INT4", group=4, pads=[1] * 4),
        (1, 2, 1, 1),
    ),
    "deconv": (
        lambda: deconv([1, 4, 4, 5], 4, 4, "INT3", "INT3", strides=[2, 2], pads=[1, 1, 2, 1]),
        (2, 2, 1, 1),
    ),
    "deconv1d": (
        lambda: deconv([1, 2, 6], 3, 3, "INT4", "INT4", strides=[2], pads=[2, 0]),
        (1, 3, 1, 1),
    ),
}


def _prepare(name: str) -> tuple[ModelWrapper, dict[str, np.ndarray], np.ndarray]:
    """The layer after InferDotProd, its input and the reference output."""
    model = LAYERS[name][0]()
    idt = model.get_tensor_datatype("inp")
    x = gen_finn_dt_tensor(idt, model.get_tensor_shape("inp"))
    y = oxe.execute_onnx(model, {"inp": x})["out"]
    if idt == DataType["BIPOLAR"]:
        model = model.transform(ConvertBipolarToXnorPopcount())
        x = (x + 1) / 2  # the graph input switched to BINARY
    model = model.transform(InferDotProd())
    assert len(model.get_nodes_by_op_type("DotProd")) == 1
    inp = {model.graph.input[0].name: x}
    got = oxe.execute_onnx(model, inp)[model.graph.output[0].name]
    assert np.array_equal(got, y), f"{name}: Python execution of DotProd"
    return model, inp, y


def _build(
    model: ModelWrapper,
    name: str,
    impl: str,
    exec_mode: str,
    mem_mode: str,
    part: str,
    **attrs: Any,
):
    """Folds, specializes and prepares the layer for exec_mode; ``attrs``
    are further node attributes of the specialized layer."""
    simd, pe, th, lanes = LAYERS[name][1]
    node = model.get_nodes_by_op_type("DotProd")[0]
    inst = getCustomOp(node)
    inst.set_nodeattr("SIMD", simd)
    inst.set_nodeattr("PE", pe)
    inst.set_nodeattr("mem_mode", mem_mode)
    inst.set_nodeattr("preferred_impl_style", impl)
    model = model.transform(SpecializeLayers(part))
    node = model.get_nodes_by_op_type("DotProd_" + impl)[0]
    inst = getCustomOp(node)
    if impl == "rtl":
        inst.set_nodeattr("TH", th)
        inst.set_nodeattr("Lanes", lanes)
    for key, value in attrs.items():
        inst.set_nodeattr(key, value)
    assert inst.get_config_errors() == []
    model = model.transform(GiveUniqueNodeNames())
    if exec_mode == "cppsim":
        model = model.transform(PrepareCppSim())
        model = model.transform(CompileCppSim())
    else:
        model = model.transform(PrepareIP(part, CLK_NS))
        model = model.transform(HLSSynthIP())
        model = model.transform(PrepareRTLSim())
    return model.transform(SetExecMode(exec_mode))


def _check(model: ModelWrapper, inp: dict[str, np.ndarray], y: np.ndarray, exec_mode: str) -> None:
    got = oxe.execute_onnx(model, inp)[model.graph.output[0].name]
    assert np.array_equal(got, y), "kernel output differs from the ONNX layer"
    if exec_mode == "rtlsim":
        node = [n for n in model.graph.node if n.op_type.startswith("DotProd")][0]
        inst = getCustomOp(node)
        cycles, exp = inst.get_nodeattr("cycles_rtlsim"), inst.get_exp_latency()
        print("CYCLES %s %s %d %d" % (node.name, node.op_type, cycles, exp))
        # the latency model of the composite (the tree model over one inference)
        assert abs(cycles - exp) <= 0.02 * exp + 8, f"cycles {cycles}, expected {exp}"
        if node.op_type == "DotProd_hls":
            assert_hls_ii(inst)
            assert_midstream_reset(model, "DotProd_hls", inp, y)


# (layer, backend, exec_mode, mem_mode, part)
CASES = (
    [
        (name, "hls", "cppsim", "internal_embedded", PART)
        for name in LAYERS
        if not name.endswith(("_th", "_lanes"))
    ]
    + [
        ("conv", "hls", "cppsim", "internal_decoupled", PART),
        ("fc_xnor", "hls", "cppsim", "external", PART),
        ("deconv", "hls", "rtlsim", "internal_decoupled", PART),
        ("depthwise", "hls", "rtlsim", "internal_embedded", PART),
        ("conv_window", "hls", "rtlsim", "internal_decoupled", PART),
        ("conv_split", "hls", "rtlsim", "internal_decoupled", PART),
        ("conv_split_res", "hls", "rtlsim", "internal_decoupled", PART),
        ("depthwise_split", "hls", "rtlsim", "internal_embedded", PART),
        ("conv_split_xnor", "hls", "rtlsim", "internal_decoupled", PART),
        ("fc_wide", "hls", "cppsim", "internal_decoupled", PART),
        ("fc_wide", "hls", "rtlsim", "internal_decoupled", PART),
        ("fc_nf1_sf1", "hls", "rtlsim", "internal_embedded", PART),
        ("fc_subbyte", "hls", "rtlsim", "internal_decoupled", PART),
        ("fc_uint8", "hls", "rtlsim", "internal_decoupled", PART),
        ("conv_dil2d", "hls", "rtlsim", "internal_decoupled", PART),
        ("depthwise_dil2d", "hls", "rtlsim", "internal_embedded", PART),
        ("depthwise_xnor", "hls", "rtlsim", "internal_embedded", PART),
        ("depthwise_unsigned_w", "hls", "rtlsim", "internal_decoupled", PART),
        ("grouped_mult", "hls", "rtlsim", "internal_decoupled", PART),
    ]
    + [
        (name, "rtl", "rtlsim", "internal_decoupled", PART)
        for name in LAYERS
        if not name.endswith(("_xnor", "_unsigned_w", "_wide"))
    ]
    + [
        ("conv", "rtl", "rtlsim", "external", PART_DSP58),
        ("depthwise_lanes", "rtl", "rtlsim", "internal_decoupled", PART_DSP58),
        ("conv_window", "rtl", "rtlsim", "external", PART_DSP58),
        ("conv64_s144", "rtl", "rtlsim", "external", PART_DSP58),
        ("fc_uint8", "rtl", "rtlsim", "internal_decoupled", PART_DSP58),
        ("fc_uint8", "rtl", "rtlsim", "internal_decoupled", PART_DSP48E1),
        ("depthwise_int8_lanes", "rtl", "rtlsim", "internal_decoupled", PART_DSP58),
    ]
)


def _case_id(case: tuple[str, str, str, str, str]) -> str:
    """layer-backend-exec_mode-mem_mode, with the DSP generation if not the default part's."""
    suffix = {PART_DSP58: ["dsp58"], PART_DSP48E1: ["dsp48e1"]}.get(case[4], [])
    return "-".join(list(case[:4]) + suffix)


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
@pytest.mark.parametrize("case", CASES, ids=[_case_id(c) for c in CASES])
def test_fpgadataflow_dotprod(case: tuple[str, str, str, str, str]) -> None:
    name, impl, exec_mode, mem_mode, part = case
    # a streamed weight tile is one ap_int beat; embedded tiles are read per PE
    if name == "fc_wide" and mem_mode != "internal_embedded" and ap_int_max_w_streamed() < 9216:
        pytest.skip("Vitis HLS before 2026.1 limits ap_int to 8191 bits")
    model, inp, y = _prepare(name)
    model = _build(model, name, impl, exec_mode, mem_mode, part)
    _check(model, inp, y, exec_mode)


def _reverse_tiles(self: WeightLayout, w: np.ndarray) -> np.ndarray:
    return _get_tiles(self, w)[::-1].copy()


def _swap_kernel_levels(self: ConvLowering, simd: int = 1, pe: int = 1) -> Any:
    nest = _read_nest(self, simd, pe)
    dims, coefs = list(nest.dims), list(nest.coefs)
    # exchange the coefficients of the KH and KW levels (the kernel is square)
    coefs[-3], coefs[-2] = coefs[-2], coefs[-3]
    return type(nest)(nest.fm_size, tuple(dims), tuple(coefs), nest.marker)


def _im2col_order(self: DotProd) -> list[int]:
    """The weight columns in im2col order, not in the window's."""
    return list(range(self.get_lowering().k))


def _reversed_split_order(self: DotProd) -> list[int]:
    """The weight columns of the window's order with the slices of each
    window beat reversed, as if the width split served the highest first."""
    win = self.get_window()
    order = np.asarray(_window_order(self))
    beat = order.size // win.subbeats  # elements of a window beat
    return order.reshape(-1, win.split, beat // win.split)[:, ::-1].ravel().tolist()


_get_tiles = WeightLayout.get_tiles
_read_nest = ConvLowering.read_nest
_window_order = DotProd.get_window_order

MUTATIONS = [
    ("tiles", "conv", "hls", "cppsim"),
    ("tiles", "conv", "rtl", "rtlsim"),
    ("order", "conv_window", "hls", "cppsim"),
    ("order", "conv_window", "rtl", "rtlsim"),
    ("nest", "conv_th", "hls", "cppsim"),
    ("nest", "conv_th", "rtl", "rtlsim"),
    ("split", "conv_split_res", "hls", "cppsim"),
    ("split", "conv_split_res", "rtl", "rtlsim"),
    ("split", "depthwise_split", "hls", "cppsim"),
]


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
@pytest.mark.parametrize("mutation", MUTATIONS, ids=["-".join(m) for m in MUTATIONS])
def test_fpgadataflow_dotprod_mutated(mutation: tuple[str, str, str, str], monkeypatch) -> None:
    """A wrong tile order of the weight stream, a wrong read nest, weight
    columns not in the window's order or not in the order of its width split,
    applied after the Python check, make the kernel output differ from the
    layer."""
    kind, name, impl, exec_mode = mutation
    model, inp, y = _prepare(name)
    if kind == "tiles":
        monkeypatch.setattr(WeightLayout, "get_tiles", _reverse_tiles)
    elif kind == "order":
        monkeypatch.setattr(DotProd, "get_window_order", _im2col_order)
    elif kind == "split":
        monkeypatch.setattr(DotProd, "get_window_order", _reversed_split_order)
    else:
        monkeypatch.setattr(ConvLowering, "read_nest", _swap_kernel_levels)
    mem_mode = "internal_embedded" if impl == "hls" else "internal_decoupled"
    model = _build(model, name, impl, exec_mode, mem_mode, PART)
    with pytest.raises(AssertionError, match="kernel output differs"):
        _check(model, inp, y, exec_mode)


# (layer, pad value, backend, part): padding with a nonzero value (Im2Col
# pad_value), in the RTL pad stage and in HLS
PAD_VALUES = [
    ("conv", -3, "rtl", PART),
    ("depthwise_window", 5, "rtl", PART_DSP58),
    ("conv1d", 17, "rtl", PART),
    ("conv", -3, "hls", PART),
]


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
@pytest.mark.parametrize(
    "case", PAD_VALUES, ids=["%s-%d-%s" % (c[0], c[1], c[2]) for c in PAD_VALUES]
)
def test_fpgadataflow_dotprod_pad_value(case: tuple[str, int, str, str]) -> None:
    """A nonzero pad value against the Python execution of the layer."""
    name, value, impl, part = case
    model, inp, _ = _prepare(name)
    node = model.get_nodes_by_op_type("DotProd")[0]
    inst = getCustomOp(node)
    inst.set_nodeattr("PadValue", value)
    assert inst.get_lowering().pad.any()
    assert inst.get_input_datatype(0).allowed(value)
    y = oxe.execute_onnx(model, inp)[model.graph.output[0].name]
    exec_mode = "rtlsim"
    model = _build(model, name, impl, exec_mode, "internal_decoupled", part)
    _check(model, inp, y, exec_mode)


# name -> (C, IFM, MH, idt, wdt, SIMD, PE, backend): layers of the cnv and
# gtsrb benchmarks at the SIMD of their legacy folding, 3 x 3 kernels.
# Channel folds as columns: S <= 2 sub-beats per window are served by the
# window core, more by the column buffers (both backends).
LEGACY_SIMD = {
    "cnv-w2a2-L1-rtl": (64, 30, 64, "UINT2", "INT2", 288, 4, "rtl"),  # window, S = 2
    "cnv-w2a2-L4-rtl": (128, 5, 256, "UINT2", "INT2", 96, 1, "rtl"),  # colbuf, S = 12
    "cnv-w2a2-L5-rtl": (256, 3, 256, "UINT2", "INT2", 18, 1, "rtl"),  # colbuf, S = 128, G = 3
    "conv-int8-rtl": (64, 30, 64, "INT8", "INT8", 72, 4, "rtl"),  # colbuf, S = 8, G = 3
    "cnv-w2a2-L4-hls": (128, 5, 256, "UINT2", "INT2", 96, 1, "hls"),
    "cnv-w2a2-L5-hls": (256, 3, 256, "UINT2", "INT2", 18, 1, "hls"),
    "gtsrb-L5-hls": (256, 3, 256, "BIPOLAR", "BIPOLAR", 48, 1, "hls"),
}


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
@pytest.mark.parametrize("name", LEGACY_SIMD)
def test_fpgadataflow_dotprod_legacy_simd(name: str) -> None:
    """The window serves the legacy SIMD of the benchmark layers without a
    width split (KH divides SIMD): the column buffers at the legacy rate,
    steady-state cycles within 1 % of NF*SF*OH*OW; the window core holds its
    tap chain for the CF beats of a pixel column after the last sub-beat,
    which costs up to (CF-1)/(NF*S) of the windows' cycles (within 5 % here).
    rtlsim outputs and latency as modelled."""
    c, ifm, mh, idt, wdt, simd, pe, impl = LEGACY_SIMD[name]
    LAYERS[name] = (lambda: conv([1, c, ifm, ifm], mh, 3, idt, wdt), (simd, pe, 1, 1))
    try:
        model, inp, y = _prepare(name)
        model = _build(model, name, impl, "rtlsim", "internal_decoupled", PART)
    finally:
        del LAYERS[name]
    inst = getCustomOp([n for n in model.graph.node if n.op_type.startswith("DotProd")][0])
    win = inst.get_window()
    assert win.split == 1
    assert win.colbuf == (win.subbeats >= 4)
    oh = ifm - 2
    legacy = oh * oh * (mh // pe) * (9 * c // simd)
    bound = 1.01 if win.colbuf else 1.05
    assert legacy <= inst.get_exp_cycles() <= bound * legacy, (inst.get_exp_cycles(), legacy)
    _check(model, inp, y, "rtlsim")


# backend, exec_mode: the column buffers with the input a band ahead
BAND_AHEAD = [("hls", "cppsim"), ("hls", "rtlsim"), ("rtl", "rtlsim")]


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
@pytest.mark.parametrize("case", BAND_AHEAD, ids=["-".join(c) for c in BAND_AHEAD])
def test_fpgadataflow_dotprod_colbuf_band_ahead(case: tuple[str, str]) -> None:
    """Column buffers whose input completes the next band while the windows
    of the current one are still served: the input as wide as the kernel and
    the stride (W = KW = SW in columns) at the least depth, eight replays
    per window. Telling the bands apart by their parity, the read took the
    write two bands ahead for its own band and waited for its columns, the
    write for free entries: a deadlock (no output, cppsim times out). HLS
    stalls as a whole with its consumer, so that its write gets ahead by the
    replays alone; the RTL took backpressure to get there."""
    impl, exec_mode = case
    name = "conv_band_ahead"
    LAYERS[name] = (
        lambda: conv([1, 3, 4, 2], 8, [3, 2], "INT4", "INT3", strides=[1, 2]),
        (9, 1, 1, 1),
    )
    try:
        model, inp, y = _prepare(name)
        model = _build(
            model, name, impl, exec_mode, "internal_decoupled", PART, windowImpl="colbuf"
        )
    finally:
        del LAYERS[name]
    inst = getCustomOp([n for n in model.graph.node if n.op_type.startswith("DotProd")][0])
    win = inst.get_window()
    assert win.colbuf and win.w == win.kw == win.sw and win.colbuf_depth == win.colbuf_min_depth
    # the last window beat of each band but the last is loaded after the
    # last column of the next band is taken
    frames = 3
    load, accept, _ = win.colbuf_run(np.zeros(frames * win.h * win.w, dtype=np.int64))
    per_band = win.ow * win.nf * win.subbeats
    for band in range(frames * win.oh - 1):
        f, b = divmod(band + 1, win.oh)
        last_word = (f * win.h + win.kh - 1 + b * win.sh) * win.w + win.w - 1
        assert load[(band + 1) * per_band - 1] > accept[last_word], band
    _check(model, inp, y, exec_mode)


def _member_reset_ignored() -> bool:
    """Whether the Vitis HLS set up ignores the reset pragmas inside the kernel
    classes (before 2025.2), so that only FINN_RESET resets their objects."""
    release = expected_release()
    return release is not None and release < (2025, 2)


# (layer, mem_mode): the kernel objects of the replay (fc), and of the read
# nest, the dot products with streamed weights and the output reorder (deconv)
RESET_CLASS_CASES = [("fc", "internal_embedded"), ("deconv", "internal_decoupled")]


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
@pytest.mark.parametrize("case", RESET_CLASS_CASES, ids=["-".join(c) for c in RESET_CLASS_CASES])
def test_fpgadataflow_dotprod_hls_class_reset(case: tuple[str, str], monkeypatch) -> None:
    """With the reset left to the kernel classes alone (the FINN_RESET line
    omitted from the top), DotProd_hls restarts cleanly from a reset in the middle of a frame
    from Vitis HLS 2025.2 on, and does not on the releases that ignore a reset
    pragma on a member: the mid-frame reset check (in _check for every rtlsim
    case) detects a missing reset, unless the first frame already fails."""
    name, mem_mode = case
    monkeypatch.setattr(hlsbackend, "reset_line", lambda name: [])
    model, inp, y = _prepare(name)
    model = _build(model, name, "hls", "rtlsim", mem_mode, PART)

    def check() -> None:
        got = oxe.execute_onnx(model, inp)[model.graph.output[0].name]
        assert np.array_equal(got, y), "kernel output differs from the ONNX layer"
        assert_midstream_reset(model, "DotProd_hls", inp, y)

    if _member_reset_ignored():
        # a kernel state without a reset may already corrupt the first frame
        # (seen for deconv on 2024.2: wrong output before any mid-frame reset)
        with pytest.raises(AssertionError):
            check()
    else:
        check()

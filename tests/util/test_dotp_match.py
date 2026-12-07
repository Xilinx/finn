# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Recognition of the dot-product layers of real and MobileNet-style graphs:
every match, run by the lowering's reference executor on the tensor its nodes
consume, reproduces the tensor they produce."""

import pytest

import numpy as np
import torch
from brevitas.export import export_qonnx
from importlib import resources
from onnx import TensorProto, helper
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.transformation.bipolar_to_xnor import ConvertBipolarMatMulToXnorPopcount
from qonnx.transformation.fold_constants import FoldConstants
from qonnx.transformation.general import (
    GiveReadableTensorNames,
    GiveUniqueNodeNames,
    GiveUniqueParameterTensors,
)
from qonnx.transformation.infer_datatypes import InferDataTypes
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.transformation.lower_convs_to_matmul import LowerConvsToMatMul
from qonnx.util.basic import qonnx_make_model
from qonnx.util.cleanup import cleanup as qonnx_cleanup

import finn.core.onnx_exec as oxe
import finn.transformation.streamline.absorb as absorb
from finn.transformation.bipolar_to_xnor import ConvertBipolarToXnorPopcount
from finn.transformation.qonnx.convert_qonnx_to_finn import ConvertQONNXtoFINN
from finn.transformation.streamline import Streamline
from finn.transformation.streamline.reorder import MakeMaxPoolNHWC
from finn.util.basic import make_build_dir, robust_rmtree
from finn.util.dotp_lowering import Lowering, execute
from finn.util.dotp_match import DotpMatch, match_dotps
from finn.util.test import get_test_model_trained


def _folding(lw: Lowering) -> tuple[int, int]:
    """A folding with SIMD and PE > 1 where legal: the largest divisors up to 8."""
    cin = lw.ishape[-1] // getattr(lw, "groups", 1)
    simd = 1 if lw.lanes else max(d for d in range(1, 9) if cin % d == 0)
    pe = max(d for d in range(1, 9) if (lw.mh // getattr(lw, "groups", 1)) % d == 0)
    return simd, pe


def _nhwc(x: np.ndarray) -> np.ndarray:
    return x.transpose(0, 2, 3, 1) if x.ndim == 4 else x


def _check_matches(
    model: ModelWrapper, ctx: dict[str, np.ndarray], matches: list[DotpMatch]
) -> None:
    for m in matches:
        x, y = ctx[m.inp], ctx[m.out]
        if m.layout == "NCHW":
            x, y = _nhwc(x), _nhwc(y)
        for simd, pe in [(1, 1), _folding(m.lowering)]:
            got = execute(m.lowering, x, m.weight, simd, pe, xnor=m.xnor)
            assert np.allclose(got, y, rtol=1e-6, atol=1e-4), f"{m.nodes[-1].name} {simd} {pe}"
        assert m.lowering.weights(m.weight).shape[-1] == m.lowering.k


def _cnv_w1a1() -> tuple[ModelWrapper, np.ndarray]:
    build_dir = make_build_dir(prefix="test_dotp_match_cnv_")
    try:
        onnx_path = f"{build_dir}/cnv_w1a1.onnx"
        export_qonnx(
            get_test_model_trained("CNV", 1, 1), torch.randn(1, 3, 32, 32), onnx_path, dynamo=False
        )
        qonnx_cleanup(onnx_path, out_file=onnx_path)
        model = ModelWrapper(onnx_path)
    finally:
        robust_rmtree(build_dir)
    model = model.transform(ConvertQONNXtoFINN())
    model = model.transform(InferShapes())
    model = model.transform(FoldConstants())
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(GiveUniqueParameterTensors())
    model = model.transform(GiveReadableTensorNames())
    model = model.transform(Streamline())
    ref = resources.files("finn.qnn-data") / "cifar10/cifar10-test-data-class3.npz"
    with resources.as_file(ref) as fn:
        x = (np.load(fn)["arr_0"].astype(np.float32) / 255).reshape(1, 3, 32, 32)
    return model, x


def _context(model: ModelWrapper, x: np.ndarray) -> dict[str, np.ndarray]:
    iname = model.graph.input[0].name
    return oxe.execute_onnx(model, {iname: x}, return_full_exec_context=True)


@pytest.mark.util
@pytest.mark.parametrize("lowered", [True, False])
def test_dotp_match_cnv_w1a1(lowered: bool) -> None:
    """CNV w1a1 in FINN's lowered form (Im2Col + XnorPopcountMatMul, as the
    dataflow build streamlines it) and with its convolutions kept (Conv and
    XnorPopcountConv)."""
    model, x = _cnv_w1a1()
    if lowered:
        model = model.transform(LowerConvsToMatMul())
        model = model.transform(MakeMaxPoolNHWC())
        model = model.transform(absorb.AbsorbTransposeIntoMultiThreshold())
        model = model.transform(absorb.AbsorbConsecutiveTransposes())
        model = model.transform(ConvertBipolarMatMulToXnorPopcount())
    else:
        model = model.transform(ConvertBipolarToXnorPopcount())
    model = model.transform(Streamline())
    matches = match_dotps(model)
    assert [m.lowering.kind for m in matches] == ["conv"] * 6 + ["fc"] * 3
    assert [m.xnor for m in matches] == [False] + [True] * 8
    if lowered:
        assert all(len(m.nodes) == 2 and m.nodes[0].op_type == "Im2Col" for m in matches[:6])
    assert [m.lowering.k for m in matches[:6]] == [27, 576, 576, 1152, 1152, 2304]
    _check_matches(model, _context(model, x), matches)


@pytest.mark.util
def test_dotp_match_tfc_w1a1() -> None:
    build_dir = make_build_dir(prefix="test_dotp_match_tfc_")
    try:
        onnx_path = f"{build_dir}/tfc_w1a1.onnx"
        export_qonnx(
            get_test_model_trained("TFC", 1, 1), torch.randn(1, 1, 28, 28), onnx_path, dynamo=False
        )
        qonnx_cleanup(onnx_path, out_file=onnx_path)
        model = ModelWrapper(onnx_path)
    finally:
        robust_rmtree(build_dir)
    model = model.transform(ConvertQONNXtoFINN())
    model = model.transform(InferShapes())
    model = model.transform(FoldConstants())
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(GiveReadableTensorNames())
    model = model.transform(Streamline())
    model = model.transform(ConvertBipolarToXnorPopcount())
    model = model.transform(Streamline())
    matches = match_dotps(model)
    assert [m.lowering.kind for m in matches] == ["fc"] * 4
    assert [(m.lowering.k, m.lowering.mh) for m in matches] == [
        (784, 64),
        (64, 64),
        (64, 64),
        (64, 10),
    ]
    rng = np.random.default_rng(7)
    x = rng.integers(0, 256, size=(1, 1, 28, 28)).astype(np.float32) / 255
    _check_matches(model, _context(model, x), matches)


def _mobilenet_style(grouped: bool) -> ModelWrapper:
    """A MobileNet-style integer graph (layers clipped to INT4): dense stem with
    stride 2, depthwise / pointwise pairs, a dilated and a grouped convolution,
    an upsampling ConvTranspose and a classifier MatMul."""
    rng = np.random.default_rng(8)
    nodes = []
    inits = [
        helper.make_tensor("cmin", TensorProto.FLOAT, [], [-8.0]),
        helper.make_tensor("cmax", TensorProto.FLOAT, [], [7.0]),
    ]
    layers: list[tuple[str, dict[str, object], list[int]]] = [
        ("Conv", dict(kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1]), [8, 3, 3, 3]),
        ("Conv", dict(kernel_shape=[3, 3], pads=[1, 1, 1, 1], group=8), [8, 1, 3, 3]),
        ("Conv", dict(kernel_shape=[1, 1]), [16, 8, 1, 1]),
        (
            "Conv",
            dict(kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1], group=16),
            [16, 1, 3, 3],
        ),
        ("Conv", dict(kernel_shape=[1, 1]), [16, 16, 1, 1]),
        ("Conv", dict(kernel_shape=[3, 3], dilations=[2, 2], pads=[2, 2, 2, 2]), [16, 16, 3, 3]),
        (
            "ConvTranspose",
            dict(kernel_shape=[4, 4], strides=[2, 2], pads=[1, 1, 1, 1]),
            [16, 8, 4, 4],
        ),
    ]
    if grouped:
        layers.insert(
            5, ("Conv", dict(kernel_shape=[3, 3], pads=[1, 1, 1, 1], group=4), [16, 4, 3, 3])
        )
    t = "inp"
    for i, (op, attrs, wshape) in enumerate(layers):
        w = rng.integers(-2, 3, size=wshape).astype(np.float32)
        inits.append(helper.make_tensor(f"w{i}", TensorProto.FLOAT, w.shape, w.flatten()))
        if op == "Conv":
            # LowerConvsToMatMul reads every attribute explicitly
            attrs = dict(strides=[1, 1], dilations=[1, 1], pads=[0] * 4, group=1) | attrs
        nodes.append(helper.make_node(op, [t, f"w{i}"], [f"a{i}"], **attrs))
        # small integers between the layers keep float32 execution exact
        nodes.append(helper.make_node("Clip", [f"a{i}", "cmin", "cmax"], [f"t{i}"]))
        t = f"t{i}"
    nodes.append(helper.make_node("GlobalAveragePool", [t], ["gap"]))
    nodes.append(helper.make_node("Flatten", ["gap"], ["flat"]))
    w = rng.integers(-2, 3, size=(8, 10)).astype(np.float32)
    inits.append(helper.make_tensor("w_fc", TensorProto.FLOAT, w.shape, w.flatten()))
    nodes.append(helper.make_node("MatMul", ["flat", "w_fc"], ["out"]))
    graph = helper.make_graph(
        nodes,
        "mobilenet_style",
        [helper.make_tensor_value_info("inp", TensorProto.FLOAT, [1, 3, 16, 16])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, None)],
        initializer=inits,
    )
    model = ModelWrapper(qonnx_make_model(graph, producer_name="dotp-match-test"))
    model.set_tensor_datatype("inp", DataType["INT4"])
    for init in inits[2:]:
        model.set_tensor_datatype(init.name, DataType["INT3"])
    model = model.transform(InferShapes())
    return model.transform(InferDataTypes())


@pytest.mark.util
@pytest.mark.parametrize("lowered", [True, False])
def test_dotp_match_mobilenet_style(lowered: bool) -> None:
    """Without the lowering every kind is recognized at the ONNX level; FINN's
    lowering turns the pointwise convolutions into MatMuls over the pixels
    (matrix-vector products with leading dimensions) and cannot lower grouped
    convolutions, so that variant goes without one."""
    model = _mobilenet_style(grouped=not lowered)
    if lowered:
        model = model.transform(LowerConvsToMatMul())
        kinds = ["conv", "depthwise", "fc", "depthwise", "fc", "conv", "deconv", "fc"]
    else:
        kinds = ["conv", "depthwise", "conv", "depthwise", "conv", "conv", "conv", "deconv", "fc"]
    matches = match_dotps(model)
    assert [m.lowering.kind for m in matches] == kinds
    if lowered:
        assert matches[2].lowering.macs == 8 * 8 * 16 * 8  # pointwise: pixels as vectors
    else:
        assert getattr(matches[5].lowering, "groups") == 4
    rng = np.random.default_rng(9)
    x = rng.integers(-8, 8, size=(1, 3, 16, 16)).astype(np.float32)
    _check_matches(model, _context(model, x), matches)

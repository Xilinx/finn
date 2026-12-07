# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Bipolar convolutions as XNOR popcounts: execution equivalence and the
absorption of the 2P - K correction into the following MultiThreshold."""

import pytest

from importlib import resources
import numpy as np
import torch
from brevitas.export import export_qonnx
from onnx import TensorProto, helper
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.transformation.fold_constants import FoldConstants
from qonnx.transformation.general import (
    GiveReadableTensorNames,
    GiveUniqueNodeNames,
    GiveUniqueParameterTensors,
)
from qonnx.transformation.infer_datatypes import InferDataTypes
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.util.basic import qonnx_make_model
from qonnx.util.cleanup import cleanup as qonnx_cleanup

import finn.core.onnx_exec as oxe
from finn.transformation.bipolar_to_xnor import (
    ConvertBipolarConvToXnorPopcount,
    ConvertBipolarToXnorPopcount,
)
from finn.transformation.qonnx.convert_qonnx_to_finn import ConvertQONNXtoFINN
from finn.transformation.streamline import Streamline
from finn.util.basic import make_build_dir, robust_rmtree
from finn.util.test import get_test_model_trained


def _bipolar_conv_model(
    ishape: list[int],
    mh: int,
    kernel: list[int],
    strides: list[int],
    dilations: list[int],
    group: int,
    pads: list[int],
    maxpool: bool,
    rng: np.random.Generator,
) -> ModelWrapper:
    """[MultiThreshold to BIPOLAR, [MaxPool]] -> bipolar Conv -> [MultiThreshold].
    1D models take a BIPOLAR graph input and end in the Conv."""
    c, nd = ishape[1], len(ishape) - 2
    w = rng.choice([-1.0, 1.0], size=[mh, c // group] + kernel).astype(np.float32)
    k = int(np.prod(w.shape[1:]))
    nodes, inits = [], [helper.make_tensor("w", TensorProto.FLOAT, w.shape, w.flatten())]
    conv_in = "inp"
    if nd == 2:
        thr = rng.integers(-1, 2, size=(c, 1)).astype(np.float32)
        inits.append(helper.make_tensor("t_in", TensorProto.FLOAT, thr.shape, thr.flatten()))
        nodes.append(
            helper.make_node(
                "MultiThreshold",
                ["inp", "t_in"],
                ["bp"],
                domain="qonnx.custom_op.general",
                out_dtype="BIPOLAR",
                out_scale=2.0,
                out_bias=-1.0,
            )
        )
        conv_in = "bp"
        if maxpool:
            nodes.append(
                helper.make_node("MaxPool", ["bp"], ["mp"], kernel_shape=[2, 2], strides=[2, 2])
            )
            conv_in = "mp"
    conv_out = "out" if nd == 1 else "acc"
    nodes.append(
        helper.make_node(
            "Conv",
            [conv_in, "w"],
            [conv_out],
            kernel_shape=kernel,
            strides=strides,
            dilations=dilations,
            group=group,
            pads=pads,
        )
    )
    if nd == 2:
        thr = np.sort(rng.integers(-k, k + 1, size=(mh, 3)), axis=1).astype(np.float32)
        inits.append(helper.make_tensor("t_out", TensorProto.FLOAT, thr.shape, thr.flatten()))
        nodes.append(
            helper.make_node(
                "MultiThreshold",
                ["acc", "t_out"],
                ["out"],
                domain="qonnx.custom_op.general",
                out_dtype="UINT2",
            )
        )
    graph = helper.make_graph(
        nodes,
        "bipolar_conv",
        [helper.make_tensor_value_info("inp", TensorProto.FLOAT, ishape)],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, None)],
        initializer=inits,
    )
    model = ModelWrapper(qonnx_make_model(graph, producer_name="bipolar-conv-test"))
    model.set_tensor_datatype("w", DataType["BIPOLAR"])
    if nd == 1:
        model.set_tensor_datatype("inp", DataType["BIPOLAR"])
    model = model.transform(InferShapes())
    return model.transform(InferDataTypes())


def _execute(model: ModelWrapper, x: np.ndarray) -> np.ndarray:
    iname = model.graph.input[0].name
    if model.get_tensor_datatype(iname) == DataType["BINARY"]:
        x = (x + 1) / 2  # the graph input switched to the BINARY encoding
    return oxe.execute_onnx(model, {iname: x})[model.graph.output[0].name]


CASES = [
    # (input, MH, kernel, strides, dilations, group, maxpool)
    ([1, 4, 6, 6], 6, [3, 3], [1, 1], [1, 1], 1, False),
    ([1, 4, 9, 9], 4, [3, 3], [2, 2], [2, 2], 1, False),
    ([1, 6, 6, 5], 4, [3, 2], [1, 1], [1, 1], 2, False),  # grouped
    ([1, 4, 6, 6], 4, [3, 3], [1, 1], [1, 1], 4, False),  # depthwise
    ([1, 4, 10, 10], 4, [3, 3], [1, 1], [1, 1], 1, True),  # MultiThreshold -> MaxPool -> Conv
    ([1, 4, 9], 3, [3], [2], [1], 1, False),  # 1D, BIPOLAR graph input
]


@pytest.mark.transform
@pytest.mark.parametrize("ishape,mh,kernel,strides,dilations,group,maxpool", CASES)
def test_bipolar_conv_to_xnor(
    ishape: list[int],
    mh: int,
    kernel: list[int],
    strides: list[int],
    dilations: list[int],
    group: int,
    maxpool: bool,
) -> None:
    rng = np.random.default_rng(5)
    nd = len(ishape) - 2
    model = _bipolar_conv_model(
        ishape, mh, kernel, strides, dilations, group, [0] * 2 * nd, maxpool, rng
    )
    if nd == 1:
        x = rng.choice([-1.0, 1.0], size=ishape).astype(np.float32)
    else:
        x = rng.uniform(-2, 2, size=ishape).astype(np.float32)
    expected = _execute(model, x)

    model = model.transform(ConvertBipolarToXnorPopcount())
    ops = [n.op_type for n in model.graph.node]
    assert "Conv" not in ops and ops.count("XnorPopcountConv") == 1
    assert ops[ops.index("XnorPopcountConv") + 1 :][:2] == ["Mul", "Add"]
    xnor = model.get_nodes_by_op_type("XnorPopcountConv")[0]
    assert model.get_tensor_datatype(xnor.input[0]) == DataType["BINARY"]
    assert model.get_tensor_datatype(xnor.input[1]) == DataType["BINARY"]
    assert np.array_equal(_execute(model, x), expected)

    model = model.transform(Streamline())
    assert np.array_equal(_execute(model, x), expected)
    if nd == 2:
        # the correction is absorbed into the following MultiThreshold
        ops = [n.op_type for n in model.graph.node]
        assert "Mul" not in ops and "Add" not in ops, ops
        xnor = model.get_nodes_by_op_type("XnorPopcountConv")[0]
        assert model.find_consumer(xnor.output[0]).op_type == "MultiThreshold"


@pytest.mark.transform
def test_bipolar_conv_to_xnor_rejects_padding() -> None:
    rng = np.random.default_rng(6)
    model = _bipolar_conv_model(
        [1, 2, 5, 5], 2, [3, 3], [1, 1], [1, 1], 1, [1, 1, 1, 1], False, rng
    )
    with pytest.raises(ValueError, match="zero-padded"):
        model.transform(ConvertBipolarConvToXnorPopcount())


@pytest.mark.transform
def test_bipolar_conv_to_xnor_cnv_w1a1() -> None:
    """CNV w1a1 with its convolutions kept: the five bipolar convolutions become
    XNOR popcounts whose correction streamlining absorbs; the output is
    unchanged."""
    build_dir = make_build_dir(prefix="test_bipolar_conv_to_xnor_cnv_")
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
    expected = _execute(model, x)

    model = model.transform(ConvertBipolarToXnorPopcount())
    model = model.transform(Streamline())
    assert len(model.get_nodes_by_op_type("Conv")) == 1  # the first layer, 8-bit input
    xnors = model.get_nodes_by_op_type("XnorPopcountConv")
    assert len(xnors) == 5
    assert len(model.get_nodes_by_op_type("XnorPopcountMatMul")) == 3
    for node in xnors:
        consumer = model.find_consumer(node.output[0])
        assert consumer is not None and consumer.op_type == "MultiThreshold"
    # the classifier's float scaling may round differently after streamlining
    assert np.allclose(_execute(model, x), expected, rtol=1e-6)

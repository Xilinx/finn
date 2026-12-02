# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Conversion of bipolar convolutions into XNOR-popcount form, the
convolutional counterpart of qonnx ``ConvertBipolarMatMulToXnorPopcount``."""

import numpy as np
from onnx import NodeProto, TensorProto
from onnx import helper as oh
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.base import Transformation
from qonnx.transformation.bipolar_to_xnor import ConvertBipolarMatMulToXnorPopcount
from qonnx.transformation.infer_datatypes import InferDataTypes
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.util.basic import get_by_name


def _is_bipolar_mt(node: NodeProto) -> bool:
    if node.op_type != "MultiThreshold":
        return False
    return bool(getCustomOp(node).get_nodeattr("out_dtype") == "BIPOLAR")


def _binarize_input(model: ModelWrapper, node: NodeProto, done: set[str]) -> None:
    """Switch the bipolar input of ``node`` to its BINARY encoding: either the
    bipolar MultiThreshold upstream (possibly behind order-preserving ops such
    as MaxPool, as qonnx ``find_upstream`` follows them), or the graph input.
    ``done`` holds the outputs of the MultiThresholds already switched."""
    inp = node.input[0]
    chain = model.find_upstream(inp, lambda x: _is_bipolar_mt(x) or x.output[0] in done)
    if chain and chain[-1].output[0] in done:
        model.set_tensor_datatype(inp, DataType["BINARY"])
        return
    if not chain:
        if inp != model.graph.input[0].name:
            raise ValueError(
                f"{node.name}: bipolar input {inp} is neither produced by a MultiThreshold "
                "nor the graph input"
            )
        model.set_tensor_datatype(inp, DataType["BINARY"])
        return
    mt = getCustomOp(chain[-1])
    if mt.get_nodeattr("out_scale") != 2.0 or mt.get_nodeattr("out_bias") != -1.0:
        raise ValueError(
            f"{chain[-1].name}: unexpected out_scale/out_bias of a BIPOLAR MultiThreshold"
        )
    mt.set_nodeattr("out_dtype", "BINARY")
    mt.set_nodeattr("out_scale", 1.0)
    mt.set_nodeattr("out_bias", 0.0)
    done.add(chain[-1].output[0])
    model.set_tensor_datatype(inp, DataType["BINARY"])


def _is_padded(node: NodeProto) -> bool:
    pads = get_by_name(node.attribute, "pads")
    auto_pad = get_by_name(node.attribute, "auto_pad")
    if auto_pad is not None and auto_pad.s.decode() not in ("NOTSET", "VALID"):
        return True
    return pads is not None and any(pads.ints)


class ConvertBipolarConvToXnorPopcount(Transformation):
    """Convert Conv nodes with BIPOLAR inputs and weights, dense, grouped,
    depthwise, 1D or 2D, into XnorPopcountConv followed by the correction
    Mul(2), Add(-K) to the bipolar result 2P - K, where K = IFM/group * KH * KW
    is the dot product length. As for MatMuls, streamlining absorbs the
    correction into a following MultiThreshold or TopK; without such a
    consumer it stays an explicit Mul and Add. Padded convolutions are
    rejected: a bipolar input has no zero to pad with. Bipolar ConvTranspose
    nodes are left alone: their zero taps make K differ per phase."""

    def apply(self, model: ModelWrapper) -> tuple[ModelWrapper, bool]:
        graph = model.graph
        bp = DataType["BIPOLAR"]
        # collect first: converting one node switches a shared producer to
        # BINARY, which would hide the other consumers' bipolar inputs
        convs = [
            n
            for n in graph.node
            if n.op_type == "Conv"
            and len(n.input) == 2
            and model.get_tensor_datatype(n.input[0]) == bp
            and model.get_tensor_datatype(n.input[1]) == bp
        ]
        done: set[str] = set()
        for n in convs:
            self._convert(model, n, done)
        if convs:
            model = model.transform(InferShapes())
            model = model.transform(InferDataTypes())
        return model, bool(convs)

    @staticmethod
    def _convert(model: ModelWrapper, n: NodeProto, done: set[str]) -> None:
        graph = model.graph
        w = model.get_initializer(n.input[1])
        if w is None:
            raise ValueError(f"{n.name}: bipolar Conv weights must be an initializer")
        if _is_padded(n):
            raise ValueError(f"{n.name}: a BIPOLAR Conv input cannot be zero-padded")

        _binarize_input(model, n, done)
        model.set_initializer(n.input[1], ((w + 1) / 2).astype(np.float32))
        model.set_tensor_datatype(n.input[1], DataType["BINARY"])
        k = int(np.prod(w.shape[1:]))

        out = n.output[0]
        oshape = model.get_tensor_shape(out)
        pc = model.make_new_valueinfo_name()
        graph.value_info.append(oh.make_tensor_value_info(pc, TensorProto.FLOAT, oshape))
        mul_out = model.make_new_valueinfo_name()
        graph.value_info.append(oh.make_tensor_value_info(mul_out, TensorProto.FLOAT, oshape))
        attrs = {
            a.name: oh.get_attribute_value(a)
            for a in n.attribute
            if a.name in ("kernel_shape", "strides", "dilations", "group")
        }
        if "kernel_shape" not in attrs:
            attrs["kernel_shape"] = list(w.shape[2:])
        xnor = oh.make_node(
            "XnorPopcountConv",
            [n.input[0], n.input[1]],
            [pc],
            domain="finn.custom_op.general",
            name=n.name,
            **attrs,
        )
        model.set_tensor_datatype(pc, DataType["UINT32"])
        mul_c = model.make_new_valueinfo_name()
        model.set_initializer(mul_c, np.asarray([2.0], dtype=np.float32))
        add_c = model.make_new_valueinfo_name()
        model.set_initializer(add_c, np.asarray([-k], dtype=np.float32))
        mul = oh.make_node("Mul", [pc, mul_c], [mul_out])
        add = oh.make_node("Add", [mul_out, add_c], [out])
        node_ind = list(graph.node).index(n)
        graph.node.remove(n)
        for i, new in enumerate([xnor, mul, add]):
            graph.node.insert(node_ind + i, new)


class ConvertBipolarToXnorPopcount(Transformation):
    """Convert every bipolar dot product, Conv (ConvertBipolarConvToXnorPopcount)
    and MatMul (qonnx ConvertBipolarMatMulToXnorPopcount), into XNOR-popcount
    form with the correction left in the graph."""

    def apply(self, model: ModelWrapper) -> tuple[ModelWrapper, bool]:
        model = model.transform(ConvertBipolarConvToXnorPopcount())
        model = model.transform(ConvertBipolarMatMulToXnorPopcount())
        return model, False

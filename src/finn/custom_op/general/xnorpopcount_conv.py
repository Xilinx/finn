# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""XNOR-popcount convolution: the convolutional counterpart of the qonnx
``XnorPopcountMatMul``."""

import numpy as np
from onnx import GraphProto, NodeProto, helper
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.base import CustomOp
from typing import Any

from finn.util.dotp_lowering import conv_lowering, execute


class XnorPopcountConv(CustomOp):
    """Unpadded, possibly grouped 1D or 2D convolution of a BINARY NCHW (NCL)
    input with BINARY (OFM, IFM/group, KH, KW) weights, both encoding
    {-1, +1} as {0, 1}. Each output is the number P of matching positions of
    its K = IFM/group * KH * KW products, so that the bipolar convolution
    result is 2P - K. Produced by ConvertBipolarConvToXnorPopcount."""

    def get_nodeattr_types(self) -> dict[str, tuple[Any, ...]]:
        return {
            "kernel_shape": ("ints", True, []),
            "strides": ("ints", False, []),
            "dilations": ("ints", False, []),
            "group": ("i", False, 1),
        }

    def _spatial_attr(self, name: str) -> list[int]:
        value = list(self.get_nodeattr(name))
        return value or [1] * len(self.get_nodeattr("kernel_shape"))

    def make_shape_compatible_op(self, model: ModelWrapper) -> NodeProto:
        node = self.onnx_node
        return helper.make_node(
            "Conv",
            [node.input[0], node.input[1]],
            [node.output[0]],
            kernel_shape=self.get_nodeattr("kernel_shape"),
            strides=self._spatial_attr("strides"),
            dilations=self._spatial_attr("dilations"),
            group=self.get_nodeattr("group"),
        )

    def infer_node_datatype(self, model: ModelWrapper) -> None:
        node = self.onnx_node
        for name in node.input[:2]:
            assert (
                model.get_tensor_datatype(name) == DataType["BINARY"]
            ), f"{node.name}: input {name} of XnorPopcountConv must be BINARY"
        model.set_tensor_datatype(node.output[0], DataType["UINT32"])

    def execute_node(self, context: dict[str, Any], graph: GraphProto) -> None:
        node = self.onnx_node
        x = np.asarray(context[node.input[0]])
        w = np.asarray(context[node.input[1]])
        lw = conv_lowering(
            x.shape,
            w.shape,
            self.get_nodeattr("kernel_shape"),
            self._spatial_attr("strides"),
            self._spatial_attr("dilations"),
            group=self.get_nodeattr("group"),
        )
        # NCHW (NCL) <-> the NHWC frames of the lowering (1D as height 1)
        x_nhwc = np.moveaxis(x, 1, -1).reshape((x.shape[0],) + lw.ishape)
        y = execute(lw, x_nhwc, w, xnor=True)
        y = np.moveaxis(y, -1, 1)
        if x.ndim == 3:
            y = y.reshape(y.shape[0], y.shape[1], -1)
        context[node.output[0]] = y.astype(np.float32)

    # FINN ops report their checks as messages; qonnx's base declares None
    def verify_node(self) -> list[str]:  # type: ignore[override]
        if len(self.onnx_node.input) == 2:
            return ["The number of inputs is correct"]
        return ["XnorPopcountConv needs 2 inputs (data and weights)"]

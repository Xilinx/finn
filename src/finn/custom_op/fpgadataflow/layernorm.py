###################################################################################
# Copyright (C) 2025, Advanced Micro Devices, Inc.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Copyright for portions of this file is held by AMD and Microsoft under
# MIT license as part of project Brainsmith.
# All other copyright is held by AMD and is provided under BSD-3-Clause license.
#
###################################################################################

import numpy as np
import warnings
from onnx import GraphProto, NodeProto
from qonnx.core.datatype import BaseDataType, DataType
from qonnx.core.modelwrapper import ModelWrapper
from typing import Any

from finn.custom_op.fpgadataflow.hwcustomop import HWCustomOp


class LayerNorm(HWCustomOp):
    """Abstraction layer for HW implementation of the LayerNorm layer."""

    def __init__(self, onnx_node: NodeProto, **kwargs: Any) -> None:
        super().__init__(onnx_node, **kwargs)

    def get_nodeattr_types(self) -> dict[str, Any]:
        my_attrs = super().get_nodeattr_types()
        my_attrs.update(
            {
                "SIMD": ("i", True, 0),
                # Newton-Raphson iterations refining the fast inverse square root of
                # the variance in the RTL backend: 1 (max. rel. error 1.75e-3) or
                # 2 (4.7e-6). The HLS backend computes hls::rsqrt and ignores it.
                "numRsqrtRefinements": ("i", False, 1, {1, 2}),
                "ifm_dim": ("ints", True, []),
                "epsilon": ("f", True, 1e-5),
                # FINN DataTypes for inputs, outputs
                "inputDataType": ("s", True, ""),
                "outputDataType": ("s", True, ""),
            }
        )
        return my_attrs

    def execute_node(self, context: dict[str, np.ndarray], graph: GraphProto) -> None:
        node = self.onnx_node
        # Get tensor values
        in_values = context[node.input[0]]
        out_values = context[node.output[0]]
        # Get any shape info that needs reuse
        oshape = out_values.shape
        # Normalize over the last axis; weight and bias have been extracted.
        # Computed in float64, then rounded once to float32.
        x = np.asarray(in_values, dtype=np.float64)
        mean = x.mean(axis=-1, keepdims=True)
        var = np.square(x - mean).mean(axis=-1, keepdims=True)
        out_act = (x - mean) / np.sqrt(var + self.get_nodeattr("epsilon"))
        context[node.output[0]] = out_act.astype(np.float32).reshape(oshape)

    def get_normal_input_shape(self, ind: int = 0) -> tuple[int, ...]:
        return tuple(self.get_nodeattr("ifm_dim"))

    def get_normal_output_shape(self, ind: int = 0) -> tuple[int, ...]:
        return self.get_normal_input_shape()

    def get_folded_input_shape(self, ind: int = 0) -> tuple[int, ...]:
        normal_ishape = list(self.get_normal_input_shape())
        simd = self.get_nodeattr("SIMD")
        assert normal_ishape[-1] % simd == 0, "SIMD must divide into input dimension"
        fold = int(normal_ishape[-1] / simd)
        folded_ishape = normal_ishape[:-1] + [fold, simd]
        return tuple(folded_ishape)

    def get_folded_output_shape(self, ind: int = 0) -> tuple[int, ...]:
        return self.get_folded_input_shape()

    def get_exp_cycles(self) -> int:
        """One beat per cycle, so a frame costs its number of beats."""
        return int(np.prod(self.get_folded_input_shape()[:-1]))

    def get_input_datatype(self, ind: int = 0) -> BaseDataType:
        """Returns FINN DataType of input."""
        if ind == 0:
            return DataType[self.get_nodeattr("inputDataType")]
        else:
            raise Exception("Undefined input ind for this layer type")

    def get_output_datatype(self, ind: int = 0) -> BaseDataType:
        """Returns FINN DataType of output."""
        return DataType[self.get_nodeattr("outputDataType")]

    def infer_node_datatype(self, model: ModelWrapper) -> None:
        node = self.onnx_node
        idt = model.get_tensor_datatype(node.input[0])
        if idt != self.get_input_datatype():
            warn_str = "inputDataType changing for %s: %s -> %s " % (
                node.name,
                str(self.get_input_datatype()),
                str(idt),
            )
            warnings.warn(warn_str)
        self.set_nodeattr("inputDataType", idt.name)
        # set output datatype from property
        odt = self.get_output_datatype()
        model.set_tensor_datatype(node.output[0], odt)

    def get_instream_width(self, ind: int = 0) -> int:
        i_bits = self.get_input_datatype().bitwidth()
        in_width: int = i_bits * self.get_nodeattr("SIMD")
        return in_width

    def get_outstream_width(self, ind: int = 0) -> int:
        o_bits = self.get_output_datatype().bitwidth()
        out_width: int = o_bits * self.get_nodeattr("SIMD")
        return out_width

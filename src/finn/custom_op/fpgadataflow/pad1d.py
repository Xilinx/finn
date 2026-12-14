# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import warnings
from collections.abc import Sequence
from onnx import GraphProto, NodeProto
from qonnx.core.datatype import BaseDataType, DataType
from qonnx.core.modelwrapper import ModelWrapper
from typing import Any, cast

from finn.custom_op.fpgadataflow.hwcustomop import HWCustomOp


class Pad1D(HWCustomOp):
    """One-dimensional padding for token streams.

    The first input is the streamed token sequence with shape
    ``(1, NumTokens, NumChannels)``. Optional second and third inputs provide
    left and right padding data. Each pad input can be a single token
    ``(1, 1, NumChannels)`` to be repeated, or a full pad sequence
    ``(1, PadLeft/PadRight, NumChannels)``.
    """

    def __init__(self, onnx_node: NodeProto, **kwargs: Any) -> None:
        super().__init__(onnx_node, **kwargs)

    def get_nodeattr_types(self) -> dict[str, Any]:
        my_attrs = super().get_nodeattr_types()
        my_attrs.update(
            {
                "NumTokens": ("i", True, 0),
                "NumChannels": ("i", True, 0),
                "PadLeft": ("i", False, 0),
                "PadRight": ("i", False, 0),
                "SIMD": ("i", False, 1),
                "inputDataType": ("s", True, ""),
                "outputDataType": ("s", False, ""),
                "Eager": ("i", False, 1, {0, 1}),
            }
        )
        return my_attrs

    def _get_pad_count(self, ind: int) -> int:
        if ind == 1:
            return cast(int, self.get_nodeattr("PadLeft"))
        elif ind == 2:
            return cast(int, self.get_nodeattr("PadRight"))
        else:
            raise Exception("Pad1D pad inputs are indices 1 and 2")

    def _get_pad_side_name(self, ind: int) -> str:
        if ind == 1:
            return "left"
        elif ind == 2:
            return "right"
        else:
            raise Exception("Pad1D pad inputs are indices 1 and 2")

    def _get_pad_input_shape(self, ind: int) -> tuple[int, ...]:
        num_channels = self.get_nodeattr("NumChannels")
        pad_count = self._get_pad_count(ind)
        return (1, max(1, pad_count), num_channels)

    def _validate_pad_shape(self, shape: Sequence[int], ind: int) -> None:
        pad_count = self._get_pad_count(ind)
        num_channels = self.get_nodeattr("NumChannels")
        valid_shapes = {(1, max(1, pad_count), num_channels)}
        if pad_count > 1:
            valid_shapes.add((1, 1, num_channels))
        assert tuple(shape) in valid_shapes, "Pad1D %s pad shape must be one of %s, got %s" % (
            self._get_pad_side_name(ind),
            sorted(valid_shapes),
            tuple(shape),
        )

    def get_normal_input_shape(self, ind: int = 0) -> tuple[int, ...]:
        num_channels = self.get_nodeattr("NumChannels")
        if ind == 0:
            return (1, self.get_nodeattr("NumTokens"), num_channels)
        elif ind in [1, 2]:
            return self._get_pad_input_shape(ind)
        else:
            raise Exception("Pad1D has at most three inputs")

    def get_folded_input_shape(self, ind: int = 0) -> tuple[int, ...]:
        normal_shape = self.get_normal_input_shape(ind)
        if ind != 0:
            return normal_shape

        simd = self.get_nodeattr("SIMD")
        num_channels = normal_shape[-1]
        assert num_channels % simd == 0, "SIMD must divide NumChannels"
        return normal_shape[:-1] + (num_channels // simd, simd)

    def get_normal_output_shape(self, ind: int = 0) -> tuple[int, ...]:
        num_tokens = self.get_nodeattr("NumTokens")
        num_channels = self.get_nodeattr("NumChannels")
        pad_left = self.get_nodeattr("PadLeft")
        pad_right = self.get_nodeattr("PadRight")
        return (1, num_tokens + pad_left + pad_right, num_channels)

    def get_folded_output_shape(self, ind: int = 0) -> tuple[int, ...]:
        normal_shape = self.get_normal_output_shape(ind)
        simd = self.get_nodeattr("SIMD")
        num_channels = normal_shape[-1]
        assert num_channels % simd == 0, "SIMD must divide NumChannels"
        return normal_shape[:-1] + (num_channels // simd, simd)

    def make_shape_compatible_op(self, model: ModelWrapper) -> NodeProto:
        exp_ishape = self.get_normal_input_shape(0)
        ishape = tuple(model.get_tensor_shape(self.onnx_node.input[0]))
        assert ishape == exp_ishape, "Unexpected input shape for Pad1D tokens."

        for ind in [1, 2]:
            if len(self.onnx_node.input) <= ind:
                assert self._get_pad_count(ind) == 0, "Pad1D %s padding requires input index %d" % (
                    self._get_pad_side_name(ind),
                    ind,
                )
                continue

            pad_name = self.onnx_node.input[ind]
            pad_shape = model.get_tensor_shape(pad_name)
            if pad_shape is None:
                pad_init = model.get_initializer(pad_name)
                if pad_init is not None:
                    pad_shape = pad_init.shape
            if pad_shape is not None:
                self._validate_pad_shape(pad_shape, ind)

        return super().make_const_shape_op(self.get_normal_output_shape())

    def infer_node_datatype(self, model: ModelWrapper) -> None:
        node = self.onnx_node
        attr_idt = None
        if self.get_nodeattr("inputDataType") != "":
            attr_idt = self.get_input_datatype()

        idt = model.get_tensor_datatype(node.input[0])
        if idt is None:
            idt = attr_idt
        if idt is None:
            raise Exception("Pad1D input datatype is not set")

        if attr_idt is not None and attr_idt != idt:
            warnings.warn(
                "inputDataType changing for %s: %s -> %s" % (node.name, str(attr_idt), str(idt))
            )
        self.set_nodeattr("inputDataType", idt.name)

        for pad_input in node.input[1:]:
            pad_dt = model.get_tensor_datatype(pad_input)
            if pad_dt is None:
                model.set_tensor_datatype(pad_input, idt)
            else:
                assert pad_dt == idt, "Pad1D pad datatype must match input datatype."

        self.set_nodeattr("outputDataType", idt.name)
        model.set_tensor_datatype(node.output[0], idt)

    def verify_node(self) -> None:
        assert self.get_nodeattr("NumTokens") > 0, "NumTokens must be positive"
        assert self.get_nodeattr("NumChannels") > 0, "NumChannels must be positive"
        assert self.get_nodeattr("PadLeft") >= 0, "PadLeft cannot be negative"
        assert self.get_nodeattr("PadRight") >= 0, "PadRight cannot be negative"
        assert self.get_nodeattr("SIMD") > 0, "SIMD must be positive"

    def get_input_datatype(self, ind: int = 0) -> BaseDataType:
        return DataType[self.get_nodeattr("inputDataType")]

    def get_output_datatype(self, ind: int = 0) -> BaseDataType:
        odt = self.get_nodeattr("outputDataType")
        if odt == "":
            return self.get_input_datatype(ind)
        return DataType[odt]

    def get_instream_width(self, ind: int = 0) -> int:
        if ind != 0:
            return 0
        return cast(int, self.get_input_datatype().bitwidth() * self.get_nodeattr("SIMD"))

    def get_outstream_width(self, ind: int = 0) -> int:
        return cast(int, self.get_output_datatype().bitwidth() * self.get_nodeattr("SIMD"))

    def get_exp_cycles(self) -> int:
        return int(np.prod(self.get_folded_output_shape()[:-1]))

    def _get_expanded_pad_values(self, context: dict[str, np.ndarray], ind: int) -> np.ndarray:
        pad_count = self._get_pad_count(ind)
        num_channels = self.get_nodeattr("NumChannels")
        if pad_count == 0:
            return np.zeros((1, 0, num_channels), dtype=np.float32)

        if len(self.onnx_node.input) <= ind:
            raise Exception(
                "Pad1D %s padding requires input index %d" % (self._get_pad_side_name(ind), ind)
            )

        pad_values = np.asarray(context[self.onnx_node.input[ind]], dtype=np.float32)
        self._validate_pad_shape(pad_values.shape, ind)
        if pad_values.shape[1] == 1 and pad_count > 1:
            return np.repeat(pad_values, pad_count, axis=1)
        return pad_values

    def execute_node(self, context: dict[str, np.ndarray], graph: GraphProto) -> None:
        node = self.onnx_node
        inp = context[node.input[0]]

        values = [self._get_expanded_pad_values(context, 1), inp]
        values.append(self._get_expanded_pad_values(context, 2))

        result = np.concatenate(values, axis=1)
        oshape = self.get_normal_output_shape()
        context[node.output[0]] = np.asarray(result, dtype=np.float32).reshape(oshape)

    def bram_estimation(self, fpgapart: str) -> int:
        return 0

    def lut_estimation(self, fpgapart: str) -> int:
        pad_tokens = self.get_nodeattr("PadLeft") + self.get_nodeattr("PadRight")
        return int(128 + self.get_nodeattr("NumChannels") * max(1, pad_tokens))

    def get_op_and_param_counts(self) -> dict[str, int]:
        num_channels = self.get_nodeattr("NumChannels")
        pad_tokens = self.get_nodeattr("PadLeft") + self.get_nodeattr("PadRight")
        return {"param_pad_tokens": int(num_channels * pad_tokens)}

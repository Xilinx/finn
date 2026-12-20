############################################################################
# Copyright (C) 2025, Advanced Micro Devices, Inc.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# @author       Shane T. Fleming <shane.fleming@amd.com>
############################################################################
import numpy as np
import warnings
from onnx import GraphProto, NodeProto
from qonnx.core.datatype import BaseDataType, DataType
from qonnx.core.modelwrapper import ModelWrapper
from typing import Any

from finn.custom_op.fpgadataflow.hwcustomop import HWCustomOp
from finn.util import taps
from finn.util.input_gen import input_gen_buffer_depth


class InnerShuffle(HWCustomOp):
    """Abstraction layer for the Parallel 2D transpose."""

    def __init__(self, onnx_node: NodeProto, **kwargs: Any) -> None:
        super().__init__(onnx_node, **kwargs)

    def get_nodeattr_types(self) -> dict[str, Any]:
        my_attrs = {
            "data_type": ("s", True, ""),
            # Physical/normal input shape - matches the actual input tensor.
            "in_shape": ("ints", True, []),
            # Logical shape the transpose acts on (in_shape after any fused
            # reshape). Equals in_shape when no reshape was fused.
            "transpose_in_shape": ("ints", True, []),
            "SIMD": ("i", False, 1),
            "original_node_name": ("s", False, ""),  # Track original shuffle name for SIMD config
            "original_simd": ("i", False, 1),  # Track original shuffle SIMD for config export
        }
        my_attrs.update(super().get_nodeattr_types())
        return my_attrs

    def get_normal_input_shape(self, ind: int = 0) -> tuple[int, ...]:
        return tuple(self.get_nodeattr("in_shape"))

    def get_normal_output_shape(self, ind: int = 0) -> tuple[int, ...]:
        tshape = tuple(self.get_nodeattr("transpose_in_shape"))
        return tshape[:-2] + (tshape[-1], tshape[-2])

    def execute_node(self, context: dict[str, np.ndarray], graph: GraphProto) -> None:
        node = self.onnx_node
        input_data = context[node.input[0]]
        # The tensor arrives in its physical shape; reshape to the logical view
        # the transpose acts on (identical data in row-major order).
        in_shape = self.get_nodeattr("transpose_in_shape")
        input_data = input_data.reshape(in_shape)
        assert len(input_data.shape) >= 2, "InnerShuffle HWCustomOp requires at least 2D input"
        # Transpose only the last two dimensions: (..., a, b) -> (..., b, a)
        axes = list(range(len(input_data.shape)))
        axes[-2], axes[-1] = axes[-1], axes[-2]
        transposed = np.transpose(input_data, axes)
        context[node.output[0]] = transposed

    def get_input_datatype(self, ind: int = 0) -> BaseDataType:
        data_type = DataType[self.get_nodeattr("data_type")]
        return data_type

    def infer_node_datatype(self, model: ModelWrapper) -> None:
        node = self.onnx_node
        dt = model.get_tensor_datatype(node.input[0])
        if dt != self.get_input_datatype():
            warn_str = (
                f"data_type changing for {node.name}: {str(self.get_input_datatype())} -> {str(dt)}"
            )
            warnings.warn(warn_str)
        self.set_nodeattr("data_type", dt.name)
        model.set_tensor_datatype(node.output[0], dt)

    def get_instream_width(self, ind: int = 0) -> int:
        ibits = self.get_input_datatype().bitwidth()
        simd: int = self.get_nodeattr("SIMD")
        return ibits * simd

    def get_outstream_width(self, ind: int = 0) -> int:
        obits = self.get_output_datatype().bitwidth()
        simd: int = self.get_nodeattr("SIMD")
        return obits * simd

    def get_output_datatype(self, ind: int = 0) -> BaseDataType:
        data_type = DataType[self.get_nodeattr("data_type")]
        return data_type

    def get_folded_output_shape(self, ind: int = 0) -> tuple[int, ...]:
        normal_oshape = list(self.get_normal_output_shape())
        simd = self.get_nodeattr("SIMD")
        assert normal_oshape[-1] % simd == 0, "SIMD must divide into the innermost output dimension"
        fold = int(normal_oshape[-1] / simd)
        folded_oshape = normal_oshape[:-1] + [fold, simd]
        return tuple(folded_oshape)

    def get_folded_input_shape(self, ind: int = 0) -> tuple[int, ...]:
        normal_ishape = list(self.get_normal_input_shape())
        simd = self.get_nodeattr("SIMD")
        fold = int(np.prod(normal_ishape) / simd)
        folded_ishape = [fold, simd]
        return tuple(folded_ishape)

    def get_input_gen_spec(self) -> taps.Spec:
        """The transpose of the trailing (I, J) dimensions as an input_gen
        specification: SIMD elements in and out per beat."""
        in_shape = self.get_nodeattr("transpose_in_shape")
        return taps.inner_shuffle_spec(
            int(in_shape[-2]), int(in_shape[-1]), self.get_nodeattr("SIMD")
        )

    def get_input_gen_generics(self) -> dict[str, Any]:
        """Generics of the kernel library's input_gen implementing the transpose:
        its nest and taps, and for SIMD > 1 the bank mapping, phase and
        capacity of finn.util.taps (SIMD = 1 uses a single, self-sized memory)."""
        spec = self.get_input_gen_spec()
        g = {
            "FM_SIZE": spec.fm,
            "DIMS": [n for n, _ in spec.seq],
            "COEFS": [c for _, c in spec.seq],
            "I": spec.i,
            "PDIMS": [m for m, _ in spec.par],
            "PCOEFS": [k for _, k in spec.par],
            "B": spec.b,
        }
        if spec.b == 1:
            g.update(NB=1, K=1, SKEW=0, Q=1, G=1, PHASE=2, ROW_OR=0, ADDR_REG=0, CAP=0)
        else:
            g.update(taps.generics(spec))
        return g

    def get_exp_cycles(self) -> int:
        """Cycles from the first input word to the last output word over the
        frames of the input, by the cycle model of input_gen (finn.util.taps):
        a word leaves once the input word with its last element is in."""
        spec = self.get_input_gen_spec()
        cap, fp_delay, out_latency = self.get_input_gen_timing()
        frames = int(np.prod(self.get_nodeattr("transpose_in_shape"))) // spec.fm
        tau = taps.schedule(spec, cap, max(1, frames), 1, fp_delay)
        return int(tau[-1]) + out_latency

    def get_input_gen_timing(self) -> tuple[int, int, int]:
        """(capacity in atoms, free-pointer delay, output latency) of the
        input_gen for its cycle model (finn.util.taps.schedule)."""
        spec = self.get_input_gen_spec()
        g = self.get_input_gen_generics()
        if spec.b == 1:
            # single memory: capacity of the elaborated buffer, free pointer
            # released a cycle after the read, read latch and output register
            return input_gen_buffer_depth(spec.fm, g["DIMS"], g["COEFS"]), 2, 2
        # banks: bank addresses (ADDR_REG), read latch, memory output register
        # and output register
        return g["CAP"], 1 + g["ADDR_REG"], 3 + g["ADDR_REG"]

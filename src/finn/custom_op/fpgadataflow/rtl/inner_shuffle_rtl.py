############################################################################
# Copyright (C) 2025, Advanced Micro Devices, Inc.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# @author       Shane T. Fleming <shane.fleming@amd.com>
############################################################################
import numpy as np
from onnx import GraphProto, NodeProto
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from typing import Any

from finn.custom_op.fpgadataflow.inner_shuffle import InnerShuffle
from finn.custom_op.fpgadataflow.rtlbackend import RTLBackend
from finn.util.basic import is_versal
from finn.util.resource_models import FifoCost, memory_cost
from finn.util.rtl_wrapper import Stream, WrapperSpec
from finn.util.taps import input_gen_memories


class InnerShuffle_rtl(InnerShuffle, RTLBackend):
    """InnerShuffle on the kernel library's input generator with parallel taps."""

    def __init__(self, onnx_node: NodeProto, **kwargs: Any) -> None:
        super().__init__(onnx_node, **kwargs)

    def get_nodeattr_types(self) -> dict[str, Any]:
        my_attrs = {}
        my_attrs.update(InnerShuffle.get_nodeattr_types(self))
        my_attrs.update(RTLBackend.get_nodeattr_types(self))
        return my_attrs

    def get_wrapper_spec(
        self, model: ModelWrapper, fpgapart: str, clk: float | None = None
    ) -> WrapperSpec:
        dt = DataType[self.get_nodeattr("data_type")]
        g = self.get_input_gen_generics()
        return WrapperSpec(
            "shape/input_gen_axi",
            g | {"DATA_WIDTH": dt.bitwidth(), "D": len(g["DIMS"]), "P": len(g["PDIMS"])},
            [
                Stream("in0_V", "s_axis_input", self.get_instream_width()),
                Stream("out0_V", "m_axis_output", self.get_outstream_width()),
            ],
        )

    def _memory_costs(self, fpgapart: str) -> list[FifoCost]:
        """The memories of the input_gen: one buffer, or the SIMD banks."""
        width = self.get_input_datatype().bitwidth()
        versal = is_versal(fpgapart)
        return [
            memory_cost(d, w, st, versal)
            for d, w, st in input_gen_memories(self.get_input_gen_spec(), width)
        ]

    def bram_estimation(self, fpgapart: str) -> int:
        return sum(c.bram for c in self._memory_costs(fpgapart))

    def uram_estimation(self, fpgapart: str) -> int:
        return sum(c.uram for c in self._memory_costs(fpgapart))

    def lut_estimation(self, fpgapart: str) -> int:
        """LUTs of the input_gen: its memories where they are LUTRAM, the
        rotations between the NB banks and the B = SIMD taps (and input atoms)
        of a beat, about 3/4 LUT per bit and stage of a log2(NB) barrel over the
        SIMD*w bits of a beat, 14 per bank for its address and row offset, and
        80 for the nest counters and the handshake. Fitted to out-of-context
        place and route (Vivado 2024.2, xcvc1902) of transposes with SIMD 1 to
        32, within 30 % (Vivado's own spread between similar geometries)."""
        width = self.get_input_datatype().bitwidth()
        nb = len(input_gen_memories(self.get_input_gen_spec(), width))
        simd: int = self.get_nodeattr("SIMD")
        rotation = (nb - 1).bit_length() * simd * width
        memory = sum(c.lut for c in self._memory_costs(fpgapart))
        return memory + 80 + 3 * rotation // 4 + 14 * nb

    def execute_node(self, context: dict[str, np.ndarray], graph: GraphProto) -> None:
        mode = self.get_nodeattr("exec_mode")
        if mode == "rtlsim":
            RTLBackend.execute_node(self, context, graph)
        else:
            InnerShuffle.execute_node(self, context, graph)

############################################################################
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# @author       Shane T. Fleming <shane.fleming@amd.com>
############################################################################

import numpy as np
from onnx import GraphProto, NodeProto
from qonnx.core.modelwrapper import ModelWrapper
from typing import Any, cast

from finn.custom_op.fpgadataflow.hwsoftmax import HWSoftmax
from finn.custom_op.fpgadataflow.rtlbackend import RTLBackend
from finn.util.basic import is_versal
from finn.util.resource_models import queue_cost
from finn.util.rtl_wrapper import Stream, WrapperSpec


class HWSoftmax_rtl(HWSoftmax, RTLBackend):
    """RTL backend implementation for SoftMax kernel.
    Generates RTL code for hardware synthesis of SoftMax operations
    via the streaming FP32 softmaxf core (with optional integer
    input conversion via int_to_fp32)."""

    def __init__(self, onnx_node: NodeProto, **kwargs: Any) -> None:
        super().__init__(onnx_node, **kwargs)

    def get_nodeattr_types(self) -> dict[str, Any]:
        my_attrs = {}
        my_attrs.update(RTLBackend.get_nodeattr_types(self))
        my_attrs.update(HWSoftmax.get_nodeattr_types(self))
        return my_attrs

    def get_wrapper_spec(
        self, model: ModelWrapper, fpgapart: str, clk: float | None = None
    ) -> WrapperSpec:
        simd = self.get_nodeattr("SIMD")
        n = self.get_normal_input_shape()[-1]
        assert (
            n % simd == 0
        ), """Requirement N (last dim) divisable by SIMD is violated.
            Please set SIMD to a different value"""
        idt = self.get_input_datatype()
        width = idt.bitwidth()
        return WrapperSpec(
            "nonlin/softmaxf_axi",
            {
                "N": int(n),
                "SIMD": simd,
                "NR_ITERS": 2,
                "FP32_PASSTHROUGH": idt.name == "FLOAT32",
                "WIDTH": width,
                "SIGNED": idt.signed(),
            },
            [
                Stream("in0_V", "s_axis_input", simd * width),
                Stream("out0_V", "m_axis_output", simd * 32),
            ],
        )

    def get_exp_cycles(self) -> int:
        # softmaxf is a fully-pipelined 4-stage RTL design with elastic queues
        # between stages. Once the pipeline fills, throughput is 1 beat/cycle.
        # Pipeline fill latency: max-tree + exp-poly + recip-NR + div-mul.
        # The queues (CREDIT_Y, CREDIT_S) absorb inter-stage latency, so
        # steady-state overhead is minimal.
        folded = self.get_folded_input_shape()
        n_beats = int(np.prod(folded[:-1]))
        n = self.get_normal_input_shape()[-1]
        simd = self.get_nodeattr("SIMD")
        beats_per_vec = max(1, n // simd)
        # Pipeline fill: ~50 cycles (tree + poly + recip + div latencies)
        return cast(int, n_beats + beats_per_vec + 50)

    def _queues(self) -> list[tuple[int, int]]:
        """(depth, width) of the fifo.sv queues of softmaxf (two Newton-Raphson
        iterations, a degree-2 exponential): the input replay over a vector,
        the maximum, the exponentials (24-bit fixed point) over a vector and
        the round trip through the reciprocal, the sum, the reciprocal and the
        output."""
        simd: int = self.get_nodeattr("SIMD")
        n = self.get_normal_input_shape()[-1]
        beats = n // simd
        tree = (simd - 1).bit_length()
        sum_latency = 10 + tree
        return [
            (beats + tree + 4, 32 * simd),
            (4, 33),
            (beats + sum_latency + 19 + 3, 24 * simd),
            (sum_latency + 3, n.bit_length() + 23),
            (20, 32),
            (7, 32 * simd),
        ]

    def bram_estimation(self, fpgapart: str) -> int:
        return sum(queue_cost(d, w, is_versal(fpgapart)).bram for d, w in self._queues())

    def uram_estimation(self, fpgapart: str) -> int:
        return sum(queue_cost(d, w, is_versal(fpgapart)).uram for d, w in self._queues())

    def dsp_estimation(self, fpgapart: str) -> int:
        """DSPFP32 slices of softmaxf: per SIMD lane the subtraction of the
        maximum, the two Horner steps of the exponential and the final
        product, and the three of each of the two Newton-Raphson iterations of
        the reciprocal."""
        simd: int = self.get_nodeattr("SIMD")
        return 4 * simd + 6

    def lut_estimation(self, fpgapart: str) -> int:
        """LUTs of the queues by the fifo.sv model and about 330 per SIMD lane
        for the comparisons of the maximum tree, the exponential's segment
        selection and fixed-point conversion, the sum tree and the conversions
        to FP32 (int_to_fp32 of integer inputs included), plus 100 for the
        control. Fitted to out-of-context place and route (Vivado 2024.2,
        xcvc1902) for N from 64 to 1024 and SIMD from 1 to 16, within 15 %."""
        versal = is_versal(fpgapart)
        simd: int = self.get_nodeattr("SIMD")
        queues = sum(queue_cost(d, w, versal).lut for d, w in self._queues())
        return queues + 100 + 330 * simd

    def execute_node(self, context: dict[str, np.ndarray], graph: GraphProto) -> None:
        mode = self.get_nodeattr("exec_mode")
        if mode == "cppsim":
            HWSoftmax.execute_node(self, context, graph)
        elif mode == "rtlsim":
            RTLBackend.execute_node(self, context, graph)

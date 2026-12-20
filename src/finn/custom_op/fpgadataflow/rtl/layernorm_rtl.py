############################################################################
# Copyright (C) 2025, Advanced Micro Devices, Inc.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Copyright for portions of this file is held by AMD and Microsoft under
# MIT license as part of project Brainsmith.
# All other copyright is held by AMD and is provided under BSD-3-Clause license.
#
############################################################################

import math
import numpy as np
from onnx import GraphProto, NodeProto
from qonnx.core.modelwrapper import ModelWrapper
from typing import Any

from finn.custom_op.fpgadataflow.layernorm import LayerNorm
from finn.custom_op.fpgadataflow.rtlbackend import RTLBackend
from finn.util.basic import is_versal
from finn.util.resource_models import queue_cost
from finn.util.rtl_wrapper import Stream, WrapperSpec


class LayerNorm_rtl(LayerNorm, RTLBackend):
    """RTL backend implementation for LayerNorm kernel.
    Generates RTL code for hardware synthesis of LayerNorm operations.
    """

    def __init__(self, onnx_node: NodeProto, **kwargs: Any) -> None:
        super().__init__(onnx_node, **kwargs)

    def get_nodeattr_types(self) -> dict[str, Any]:
        my_attrs = {}
        my_attrs.update(RTLBackend.get_nodeattr_types(self))
        my_attrs.update(LayerNorm.get_nodeattr_types(self))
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
        width = 32 * simd
        return WrapperSpec(
            "nonlin/layernorm_axi",
            {
                "N": int(n),
                "SIMD": int(simd),
                "NUM_RSQRT_REFINEMENTS": self.get_nodeattr("numRsqrtRefinements"),
            },
            [Stream("in0_V", "s_axis_input", width), Stream("out0_V", "m_axis_output", width)],
            sim_generics={"FORCE_BEHAVIORAL": True},
        )

    def execute_node(self, context: dict[str, np.ndarray], graph: GraphProto) -> None:
        mode = self.get_nodeattr("exec_mode")
        if mode == "cppsim":
            LayerNorm.execute_node(self, context, graph)
        elif mode == "rtlsim":
            RTLBackend.execute_node(self, context, graph)

    def _rsqrt_latency(self) -> int:
        """Latency allowance for rsqrtf, mirroring RSQRT_LATENCY of layernorm.sv:
        three 4-cycle DSP passes per Newton-Raphson iteration and, for the
        interleaving structures, 2 cycles of input skid and up to 3 cycles waiting
        for a slot. A single iteration keeps its historic flat 14 cycles."""
        refinements: int = self.get_nodeattr("numRsqrtRefinements")
        if refinements == 1:
            return 14
        nn = self.get_normal_input_shape()[-1] // self.get_nodeattr("SIMD")
        interleaved = 1 < nn < 12 * refinements - 3
        return 12 * refinements + (2 + 3 if interleaved else 0)

    def get_exp_cycles(self) -> int:
        """Mirrors the queue lengths of layernorm.sv, which is the ground truth for
        the latency of the statistics paths of both normalization steps."""
        simd = self.get_nodeattr("SIMD")
        idim = self.get_normal_input_shape()
        n = idim[-1]
        assert (
            n % simd == 0
        ), """Requirement N (last dim) divisable by SIMD is violated.
            Please set SIMD to a different value"""
        rsqrt_latency = self._rsqrt_latency()
        # SIMD adder tree + accumulation + decouple
        mean_latency = math.ceil(math.log2(simd)) * 2 + 4 + 3
        # ... + scaling by 1/N + rsqrt
        var_latency = mean_latency + 3 + rsqrt_latency
        val_queue_len_0 = n // simd + mean_latency
        val_queue_len_1 = n // simd + var_latency
        exp_cycles = val_queue_len_0 + val_queue_len_1 + np.prod(idim) // simd + 5

        return int(exp_cycles)

    def dsp_estimation(self, fpgapart: str) -> int:
        """DSPFP32 slices of the RTL LayerNorm.

        Every SIMD lane takes five: the subtraction of the mean, the square, the
        scaling by the inverse standard deviation and one node in each of the
        two adder trees -- which have SIMD-1 nodes each and are completed to SIMD
        by the two accumulators. The reciprocal square root adds the DSPs of the
        rsqrtf structure selected by the interval N/SIMD: one where its 3 passes
        per Newton-Raphson iteration fit into the interval, a chain of rings of
        ceil(passes / interval) DSPs where they do not, and the two paired DSPs
        of a single iteration at an interval of 2.
        """
        simd: int = self.get_nodeattr("SIMD")
        nn = self.get_normal_input_shape()[-1] // simd
        passes = 3 * self.get_nodeattr("numRsqrtRefinements")
        if nn >= passes:
            rsqrt_dsps = 1
        elif passes == 3 and nn == 2:
            rsqrt_dsps = 2
        else:
            rsqrt_dsps = math.ceil(passes / nn)
        return 5 * simd + rsqrt_dsps

    def _queues(self) -> list[tuple[int, int]]:
        """(depth, width) of the fifo.sv queues of layernorm.sv's two
        normalization steps: the value bypass covering a vector and the latency
        of its statistics, the statistics queue, and the output queue."""
        simd: int = self.get_nodeattr("SIMD")
        nn = self.get_normal_input_shape()[-1] // simd
        queues = []
        for step in range(2):
            latency = (simd - 1).bit_length() * 2 + 7 + step * (3 + self._rsqrt_latency())
            value_queue = nn + latency
            queues += [(value_queue, 32 * simd), (2 + (value_queue - 1) // nn, 32)]
        return queues

    def bram_estimation(self, fpgapart: str) -> int:
        return sum(queue_cost(d, w, is_versal(fpgapart)).bram for d, w in self._queues())

    def uram_estimation(self, fpgapart: str) -> int:
        return sum(queue_cost(d, w, is_versal(fpgapart)).uram for d, w in self._queues())

    def lut_estimation(self, fpgapart: str) -> int:
        """LUTs of the queues: the DSPFP32 slices carry the arithmetic, and the
        control is small against the queues, the value bypasses and statistics
        queues by the fifo.sv model, and the two depth-7 output queues of
        SIMD*32 bits, which pack two SRL16E into a LUT. Within 5 % of
        out-of-context place and route (Vivado 2024.2, xcvc1902) for N from 64
        to 1024 and SIMD from 1 to 16."""
        versal = is_versal(fpgapart)
        queues = sum(queue_cost(d, w, versal).lut for d, w in self._queues())
        simd: int = self.get_nodeattr("SIMD")
        return queues + 2 * 16 * simd

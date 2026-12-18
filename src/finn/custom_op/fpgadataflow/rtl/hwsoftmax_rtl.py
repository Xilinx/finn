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
                Stream("in0_V", "s_axis_input", simd * width, pin_width=simd * width),
                Stream("out0_V", "m_axis_output", simd * 32),
            ],
        )

    def get_wrapper_intf_names(self) -> dict[str, list[Any]]:
        """The input pin is SIMD lanes of the input type, not rounded to whole
        bytes."""
        intf_names = self.get_verilog_top_module_intf_names()
        intf_names["s_axis"] = [("in0_V", self.get_instream_width(0))]
        return intf_names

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

    def execute_node(self, context: dict[str, np.ndarray], graph: GraphProto) -> None:
        mode = self.get_nodeattr("exec_mode")
        if mode == "cppsim":
            HWSoftmax.execute_node(self, context, graph)
        elif mode == "rtlsim":
            RTLBackend.execute_node(self, context, graph)

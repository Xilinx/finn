# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""RTL implementation of StreamingReshape."""

import numpy as np
from onnx import GraphProto
from qonnx.core.modelwrapper import ModelWrapper
from typing import Any

from finn.custom_op.fpgadataflow.rtlbackend import RTLBackend
from finn.custom_op.fpgadataflow.streamingreshape import StreamingReshape
from finn.util.rtl_wrapper import Stream, WrapperSpec


class StreamingReshape_rtl(StreamingReshape, RTLBackend):
    """StreamingReshape as a wire (the library's passthru_axi): no logic, no
    registers, no latency."""

    def get_nodeattr_types(self) -> dict[str, Any]:
        return StreamingReshape.get_nodeattr_types(self) | RTLBackend.get_nodeattr_types(self)

    def get_wrapper_spec(
        self, model: ModelWrapper, fpgapart: str, clk: float | None = None
    ) -> WrapperSpec:
        width = self.get_instream_width_padded()
        return WrapperSpec(
            "infra/passthru_axi",
            {"DATA_WIDTH": width},
            [Stream("in0_V", "s_axis", width), Stream("out0_V", "m_axis", width)],
            clocked=False,
        )

    def execute_node(self, context: dict[str, np.ndarray], graph: GraphProto) -> None:
        mode = self.get_nodeattr("exec_mode")
        if mode == "cppsim":
            StreamingReshape.execute_node(self, context, graph)
        elif mode == "rtlsim":
            RTLBackend.execute_node(self, context, graph)
        else:
            raise ValueError('exec_mode must be either "cppsim" or "rtlsim"')

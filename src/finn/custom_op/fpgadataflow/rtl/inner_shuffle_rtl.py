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
from finn.util.rtl_wrapper import Stream, WrapperSpec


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
                Stream(
                    "in0_V",
                    "s_axis_input",
                    self.get_instream_width(),
                    pin_width=self.get_instream_width(),
                ),
                Stream(
                    "out0_V",
                    "m_axis_output",
                    self.get_outstream_width(),
                    pin_width=self.get_outstream_width(),
                ),
            ],
        )

    def get_wrapper_intf_names(self) -> dict[str, list[Any]]:
        intf = self.get_verilog_top_module_intf_names()
        intf["s_axis"] = [("in0_V", self.get_instream_width())]
        intf["m_axis"] = [("out0_V", self.get_outstream_width())]
        return intf

    def execute_node(self, context: dict[str, np.ndarray], graph: GraphProto) -> None:
        mode = self.get_nodeattr("exec_mode")
        if mode == "rtlsim":
            RTLBackend.execute_node(self, context, graph)
        else:
            InnerShuffle.execute_node(self, context, graph)

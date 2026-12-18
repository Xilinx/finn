# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
from onnx import GraphProto, NodeProto
from qonnx.core.modelwrapper import ModelWrapper
from typing import Any

from finn.custom_op.fpgadataflow.pwpolyf import PWPolyF
from finn.custom_op.fpgadataflow.rtlbackend import RTLBackend
from finn.custom_op.general.pwpolyfunction import _fit_coefficients
from finn.util.rtl_wrapper import Bits, Stream, WrapperSpec


class PWPolyF_rtl(PWPolyF, RTLBackend):
    """RTL variant of PWPolyF, on the kernel library's pwpolyf_axi."""

    def __init__(self, onnx_node: NodeProto, **kwargs: Any) -> None:
        super().__init__(onnx_node, **kwargs)

    def get_nodeattr_types(self) -> dict[str, Any]:
        my_attrs = {}
        my_attrs.update(PWPolyF.get_nodeattr_types(self))
        my_attrs.update(RTLBackend.get_nodeattr_types(self))
        return my_attrs

    def get_wrapper_spec(
        self, model: ModelWrapper, fpgapart: str, clk: float | None = None
    ) -> WrapperSpec:
        pe = self.get_nodeattr("PE")
        K = self.get_nodeattr("K")
        degree = self.get_nodeattr("degree")
        # The coefficient table, as float32 bit patterns: a parameter of the
        # kernel, so that layers of different function, K or degree coexist
        table = _fit_coefficients(self.get_nodeattr("func"), K, degree=degree)
        coeffs = [[Bits(int(w), 32) for w in row] for row in table.view(np.uint32)]
        return WrapperSpec(
            "nonlin/pwpolyf_axi",
            {
                "PE": pe,
                "FUNC": self.get_nodeattr("func"),
                "K": K,
                "DEGREE": degree,
                "COEFFS": coeffs,
            },
            [
                Stream("in0_V", "s_axis_input", pe * 32),
                Stream("out0_V", "m_axis_output", pe * 32),
            ],
        )

    def execute_node(self, context: dict[str, np.ndarray], graph: GraphProto) -> None:
        mode = self.get_nodeattr("exec_mode")
        if mode == "cppsim":
            PWPolyF.execute_node(self, context, graph)
        elif mode == "rtlsim":
            RTLBackend.execute_node(self, context, graph)

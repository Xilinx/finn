############################################################################
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3 Clause
#
############################################################################

import numpy as np
from onnx import GraphProto, NodeProto
from typing import Any

from finn.custom_op.fpgadataflow.hlsbackend import HLSBackend
from finn.custom_op.fpgadataflow.layernorm import LayerNorm
from finn.util.data_packing import hls_datatype_str


class LayerNorm_hls(LayerNorm, HLSBackend):
    """HLS backend of LayerNorm.

    The reciprocal square root is hls::rsqrt rather than the Newton-refined fast
    inverse square root of the RTL backend, so ``numRsqrtRefinements`` does not
    apply and is ignored.
    """

    def __init__(self, onnx_node: NodeProto, **kwargs: Any) -> None:
        super().__init__(onnx_node, **kwargs)

    def get_nodeattr_types(self) -> dict[str, Any]:
        my_attrs = {}
        my_attrs.update(LayerNorm.get_nodeattr_types(self))
        my_attrs.update(HLSBackend.get_nodeattr_types(self))
        return my_attrs

    def global_includes(self) -> None:
        self.code_gen_dict["$GLOBALS$"] = [
            '#include "nonlin/layernorm.hpp"',
        ]

    def defines(self, var: str) -> None:
        simd = self.get_nodeattr("SIMD")
        idtype = self.get_input_datatype()
        n = self.get_nodeattr("ifm_dim")[-1]
        self.code_gen_dict["$DEFINES$"] = [
            f"""
            constexpr unsigned  SIMD = {simd};
            constexpr unsigned  N = {n};
            using  TI = {hls_datatype_str(idtype)};
            using  TO = float;
           """
        ]

    def docompute(self) -> None:
        cls = "finn::LayerNorm<N, TI, TO, SIMD>"
        self.code_gen_dict["$DOCOMPUTE$"] = self.kernel_object(cls, "ln", ["in0_V", "out0_V"])

    def blackboxfunction(self) -> None:
        self.code_gen_dict["$BLACKBOXFUNCTION$"] = [
            f"""
            void {self.onnx_node.name}(
                hls::stream<tensor<TI,SIMD>> &in0_V,
                hls::stream<tensor<TO,SIMD>> &out0_V
                )
            """
        ]

    def pragmas(self) -> None:
        self.code_gen_dict["$PRAGMAS$"] = [
            """
            #pragma HLS interface AXIS port=in0_V
            #pragma HLS interface AXIS port=out0_V
            #pragma HLS aggregate  variable=in0_V compact=bit
            #pragma HLS aggregate  variable=out0_V compact=bit

            #pragma HLS interface ap_ctrl_none port=return
            #pragma HLS dataflow disable_start_propagation
            """
        ]

    def execute_node(self, context: dict[str, np.ndarray], graph: GraphProto) -> None:
        HLSBackend.execute_node(self, context, graph)

    def timeout_value(self) -> None:
        """Set timeout value for HLS functions defined for one clock cycle"""
        timeout_value = max(np.prod(self.get_normal_input_shape()), 100)
        self.code_gen_dict["$TIMEOUT_VALUE$"] = [str(timeout_value)]

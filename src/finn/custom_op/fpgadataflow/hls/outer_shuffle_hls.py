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
from typing import Any

from finn.custom_op.fpgadataflow.hlsbackend import HLSBackend
from finn.custom_op.fpgadataflow.outer_shuffle import OuterShuffle
from finn.util.data_packing import hls_datatype_str


class OuterShuffle_hls(OuterShuffle, HLSBackend):
    def __init__(self, onnx_node: NodeProto, **kwargs: Any) -> None:
        super().__init__(onnx_node, **kwargs)

    def get_nodeattr_types(self) -> dict[str, Any]:
        return OuterShuffle.get_nodeattr_types(self) | HLSBackend.get_nodeattr_types(self)

    def global_includes(self) -> None:
        self.code_gen_dict["$GLOBALS$"] = [
            '#include "input_gen.hpp"',
            "#include <ap_int.h>",
            "#include <hls_stream.h>",
        ]

    def defines(self, var: str) -> None:
        simd = self.get_nodeattr("SIMD")
        dtype = self.get_input_datatype()
        self.code_gen_dict["$DEFINES$"] = [
            f"""
            constexpr unsigned  SIMD = {simd};
            using  TE = {hls_datatype_str(dtype)};
            using  TV = tensor<TE, SIMD>;
            """
        ]

    def docompute(self) -> None:
        simd = self.get_nodeattr("SIMD")
        out_shape = self.get_nodeattr("transpose_out_shape")
        out_shape[-1] = int(out_shape[-1] / simd)
        loop_coeffs = [1 if x == 1 else int(x / simd) for x in self.get_nodeattr("loop_coeffs")]
        interleaved = [int(item) for pair in zip(out_shape, loop_coeffs) for item in pair]
        self.code_gen_dict["$DOCOMPUTE$"] = [
            f"""
            hls::stream<TV>  src0;
            hls::stream<TV>  dst0;
            #pragma HLS stream variable=src0 depth=2
            #pragma HLS stream variable=dst0 depth=2

            move(in0_V, src0);
            input_gen<-1,{np.prod(out_shape)},{','.join(map(str,interleaved))}>(src0, dst0);
            move(dst0, out0_V);

            """
        ]

    def ipgen_extra_directives(self) -> list[str]:
        """Bind the input_gen reorder buffer to the requested memory resource.

        The buffer is a function-local static inside the finn-hlslib template, so
        it is bound from the synthesis script rather than by a source pragma.
        """
        impl = {"block": "bram", "distributed": "lutram", "ultra": "uram"}.get(
            self.get_nodeattr("ram_style")
        )
        if impl is None:
            return []
        return [f'set_directive_bind_storage -type ram_s2p -impl {impl} "input_gen" buf']

    def blackboxfunction(self) -> None:
        self.code_gen_dict["$BLACKBOXFUNCTION$"] = [
            f"""
            void {self.onnx_node.name} (
                hls::stream<TV> &in0_V,
                hls::stream<TV> &out0_V
            )
            """
        ]

    def pragmas(self) -> None:
        self.code_gen_dict["$PRAGMAS$"] = [
            """
            #pragma HLS interface AXIS port=in0_V
            #pragma HLS interface AXIS port=out0_V
            #pragma HLS aggregate variable=in0_V compact=bit
            #pragma HLS aggregate variable=out0_V compact=bit

            #pragma HLS interface ap_ctrl_none port=return
            #pragma HLS dataflow disable_start_propagation
            """
        ]

    def execute_node(self, context: dict[str, np.ndarray], graph: GraphProto) -> None:
        HLSBackend.execute_node(self, context, graph)

    def timeout_value(self) -> None:
        """Set timeout value for HLS functions defined for one clock cycle"""
        self.code_gen_dict["$TIMEOUT_VALUE$"] = [str(np.prod(self.get_normal_input_shape()))]

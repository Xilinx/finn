# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import os
from onnx import GraphProto, NodeProto
from qonnx.core.datatype import BaseDataType
from qonnx.core.modelwrapper import ModelWrapper
from typing import Any, cast

from finn import resources
from finn.custom_op.fpgadataflow.hwcustomop import HWCustomOp
from finn.custom_op.fpgadataflow.rtlbackend import RTLBackend
from finn.util.basic import tcl_list


def _rtlsrc_dir() -> str:
    return resources.join("rtllib", "lastmarker", "hdl")


class TLastMarker_rtl(HWCustomOp, RTLBackend):
    """RTL implementation of TLastMarker using a finn-rtllib counter core.

    Direction="out" inserts TLAST every NumIters beats.
    Direction="in" strips incoming TLAST (pure wire-through).
    """

    def get_nodeattr_types(self) -> dict[str, Any]:
        my_attrs = {
            # number of beats per frame; TLAST=1 is generated on the last one
            "NumIters": ("i", True, 0),
            # direction: whether to insert ("out") or strip ("in") TLAST
            "Direction": ("s", False, "out", {"out", "in"}),
            # width of input-output data streams, in bits
            "StreamWidth": ("i", True, 0),
            # width of individual element in stream, in bits
            "ElemWidth": ("i", True, 0),
        }
        my_attrs.update(HWCustomOp.get_nodeattr_types(self))
        my_attrs.update(RTLBackend.get_nodeattr_types(self))
        return my_attrs

    node_simulation = False

    def execute_node(self, context: dict[str, np.ndarray], graph: GraphProto) -> None:
        # TLAST is not part of the tensor data, so the marker is transparent in
        # node-by-node execution regardless of exec_mode. Its effect is only
        # visible in stitched-IP rtlsim.
        i_name = self.onnx_node.input[0]
        o_name = self.onnx_node.output[0]
        context[o_name] = context[i_name]

    def generate_hdl(self, model: ModelWrapper, fpgapart: str, clk: float) -> None:
        rtlsrc = _rtlsrc_dir()
        with open(os.path.join(rtlsrc, "lastmarker_template.v"), "r") as f:
            template = f.read()

        topname = self.get_verilog_top_module_name()
        self.set_nodeattr("gen_top_module", topname)

        direction = self.get_nodeattr("Direction")
        params = {
            "TOP_MODULE_NAME": topname,
            "DATA_WIDTH": str(self.get_nodeattr("StreamWidth")),
            "DIRECTION_OUT": "1" if direction == "out" else "0",
            "NUM_ITERS": str(self.get_nodeattr("NumIters")),
        }
        for key, value in params.items():
            template = template.replace("$%s$" % key, value)

        code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen")
        with open(os.path.join(code_gen_dir, topname + ".v"), "w") as f:
            f.write(template)
        self.set_nodeattr("ipgen_path", code_gen_dir)
        self.set_nodeattr("ip_path", code_gen_dir)

    def get_rtl_file_list(self, abspath: bool = False) -> list[str]:
        if abspath:
            return [
                os.path.join(_rtlsrc_dir(), "lastmarker_axi.sv"),
                os.path.join(
                    self.get_nodeattr("code_gen_dir_ipgen"),
                    self.get_nodeattr("gen_top_module") + ".v",
                ),
            ]
        return ["lastmarker_axi.sv", self.get_nodeattr("gen_top_module") + ".v"]

    def code_generation_ipi(self) -> list[str]:
        cmd = []
        for f in self.get_rtl_file_list(abspath=True):
            cmd.append("add_files -norecurse %s" % tcl_list(f))
        cmd.append(
            "create_bd_cell -type module -reference %s %s"
            % (self.get_nodeattr("gen_top_module"), self.onnx_node.name)
        )
        return cmd

    def make_shape_compatible_op(self, model: ModelWrapper) -> NodeProto:
        pass

    def infer_node_datatype(self, model: ModelWrapper) -> None:
        pass

    def get_input_datatype(self, ind: int = 0) -> BaseDataType:
        raise Exception("get_input_datatype not implemented for TLastMarker")

    def get_output_datatype(self, ind: int = 0) -> BaseDataType:
        raise Exception("get_output_datatype not implemented for TLastMarker")

    def get_normal_input_shape(self, ind: int = 0) -> tuple[int, ...]:
        raise Exception("get_normal_input_shape not implemented for TLastMarker")

    def get_normal_output_shape(self, ind: int = 0) -> tuple[int, ...]:
        raise Exception("get_normal_output_shape not implemented for TLastMarker")

    def get_number_output_values(self) -> int:
        return cast(int, self.get_nodeattr("NumIters"))

    def get_folded_input_shape(self, ind: int = 0) -> tuple[int, ...]:
        stream_width = self.get_nodeattr("StreamWidth")
        elem_width = self.get_nodeattr("ElemWidth")
        n_packed_elems = stream_width // elem_width
        n_iters = self.get_nodeattr("NumIters")
        return (1, n_iters, n_packed_elems)

    def get_folded_output_shape(self, ind: int = 0) -> tuple[int, ...]:
        return self.get_folded_input_shape()

    def get_instream_width(self, ind: int = 0) -> int:
        return cast(int, self.get_nodeattr("StreamWidth"))

    def get_outstream_width(self, ind: int = 0) -> int:
        return cast(int, self.get_nodeattr("StreamWidth"))

    def get_verilog_top_module_intf_names(self) -> dict[str, list[Any]]:
        intf_names = super().get_verilog_top_module_intf_names()
        stream_width = self.get_nodeattr("StreamWidth")
        intf_names["s_axis"] = [("in0_V", stream_width)]
        intf_names["m_axis"] = [("out0_V", stream_width)]
        return intf_names

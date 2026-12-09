# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import os
from collections.abc import Sequence
from onnx import GraphProto, NodeProto
from qonnx.core.modelwrapper import ModelWrapper
from typing import Any

from finn import resources
from finn.custom_op.fpgadataflow.hwwhere import HWWhere
from finn.custom_op.fpgadataflow.rtlbackend import RTLBackend
from finn.util.basic import tcl_list


def _rtlsrc_dir() -> str:
    return resources.join("rtllib", "where/hdl")


def _input_gen_dir() -> str:
    return resources.join("rtllib", "input_gen/hdl")


class HWWhere_rtl(HWWhere, RTLBackend):
    """RTL implementation of the ONNX Where operator with multidirectional broadcasting."""

    def __init__(self, onnx_node: NodeProto, **kwargs: Any) -> None:
        super().__init__(onnx_node, **kwargs)

    def get_nodeattr_types(self) -> dict[str, Any]:
        my_attrs = {}
        my_attrs.update(HWWhere.get_nodeattr_types(self))
        my_attrs.update(RTLBackend.get_nodeattr_types(self))
        return my_attrs

    def _shape_literal(self, shape: Sequence[int]) -> str:
        rtl_shape = self._rtl_shape(shape)
        return "'{ " + ", ".join(str(int(x)) for x in rtl_shape) + " }"

    def _pad_shape_to_rank(self, shape: Sequence[int], rank: int) -> tuple[int, ...]:
        rtl_shape = self._rtl_shape(shape)
        assert len(rtl_shape) <= rank, "Input rank must not exceed output rank"
        return (1,) * (rank - len(rtl_shape)) + rtl_shape

    def generate_hdl(self, model: ModelWrapper, fpgapart: str, clk: float) -> None:
        pe = self._output_stream_pe()
        out_shape = self.get_normal_output_shape()
        cond_shape = self.get_normal_input_shape(0)
        x_shape = self.get_normal_input_shape(1)
        y_shape = self.get_normal_input_shape(2)
        out_rtl_shape = self._rtl_shape(out_shape)
        ndims = len(out_rtl_shape)
        cond_rtl_shape = self._pad_shape_to_rank(cond_shape, ndims)
        x_rtl_shape = self._pad_shape_to_rank(x_shape, ndims)
        y_rtl_shape = self._pad_shape_to_rank(y_shape, ndims)
        assert out_rtl_shape[-1] % pe == 0, "PE must divide the output innermost dimension"

        rtlsrc = _rtlsrc_dir()
        template_path = rtlsrc + "/where_template.v"
        with open(template_path, "r") as f:
            template = f.read()
        # Shape parameters use SystemVerilog unpacked-array literals. Keep the
        # external AXI wrapper in Verilog and render a separate SystemVerilog
        # core wrapper to pass those literals into the where module.
        core_template_path = rtlsrc + "/where_core_template.sv"
        with open(core_template_path, "r") as f:
            core_template = f.read()

        topname = self.get_verilog_top_module_name()
        self.set_nodeattr("gen_top_module", topname)

        elem_width = self.get_input_datatype(1).bitwidth()
        cond_width = self.get_instream_width(0)
        x_width = self.get_instream_width(1)
        y_width = self.get_instream_width(2)
        out_width = self.get_outstream_width(0)
        code_gen_dict = {
            "TOP_MODULE_NAME": topname,
            "PE": pe,
            "DATA_WIDTH": elem_width,
            "NDIMS": ndims,
            "OUT_SHAPE": self._shape_literal(out_rtl_shape),
            "COND_SHAPE": self._shape_literal(cond_rtl_shape),
            "X_SHAPE": self._shape_literal(x_rtl_shape),
            "Y_SHAPE": self._shape_literal(y_rtl_shape),
            "COND_WIDTH": cond_width,
            "X_WIDTH": x_width,
            "Y_WIDTH": y_width,
            "OUT_WIDTH": out_width,
            "RAM_STYLE": '"{}"'.format(self.get_nodeattr("ram_style")),
        }

        for key, value in code_gen_dict.items():
            template = template.replace("$%s$" % key, str(value))
            core_template = core_template.replace("$%s$" % key, str(value))

        code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen")
        with open(os.path.join(code_gen_dir, topname + ".v"), "w") as f:
            f.write(template)
        with open(os.path.join(code_gen_dir, topname + "_core.sv"), "w") as f:
            f.write(core_template)

        self.set_nodeattr("ipgen_path", code_gen_dir)
        self.set_nodeattr("ip_path", code_gen_dir)

    def get_rtl_file_list(self, abspath: bool = False) -> list[str]:
        if abspath:
            code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen") + "/"
            rtllib_dir = _rtlsrc_dir() + "/"
            input_gen_dir = _input_gen_dir() + "/"
        else:
            code_gen_dir = ""
            rtllib_dir = ""
            input_gen_dir = ""

        return [
            input_gen_dir + "input_gen.sv",
            rtllib_dir + "where.sv",
            code_gen_dir + self.get_nodeattr("gen_top_module") + "_core.sv",
            code_gen_dir + self.get_nodeattr("gen_top_module") + ".v",
        ]

    def code_generation_ipi(self) -> list[str]:
        cmd = []
        for f in self.get_rtl_file_list(abspath=True):
            cmd.append("add_files -norecurse %s" % tcl_list(f))
        cmd.append(
            "create_bd_cell -type module -reference %s %s"
            % (self.get_nodeattr("gen_top_module"), self.onnx_node.name)
        )
        return cmd

    def execute_node(self, context: dict[str, np.ndarray], graph: GraphProto) -> None:
        mode = self.get_nodeattr("exec_mode")
        if mode == "cppsim":
            HWWhere.execute_node(self, context, graph)
        elif mode == "rtlsim":
            RTLBackend.execute_node(self, context, graph)
        else:
            raise Exception(
                """Invalid value for attribute exec_mode! Is currently set to: {}
            has to be set to one of the following values ("cppsim", "rtlsim")""".format(
                    mode
                )
            )

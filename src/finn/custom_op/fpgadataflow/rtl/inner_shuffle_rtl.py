############################################################################
# Copyright (C) 2025, Advanced Micro Devices, Inc.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# @author       Shane T. Fleming <shane.fleming@amd.com>
############################################################################
import os
from qonnx.core.datatype import DataType

from finn import resources
from finn.custom_op.fpgadataflow.inner_shuffle import InnerShuffle
from finn.custom_op.fpgadataflow.rtlbackend import RTLBackend
from finn.util.basic import tcl_list


class InnerShuffle_rtl(InnerShuffle, RTLBackend):
    """InnerShuffle on the finn-rtllib input_gen with parallel taps."""

    def __init__(self, onnx_node, **kwargs):
        super().__init__(onnx_node, **kwargs)

    def get_nodeattr_types(self):
        my_attrs = {}
        my_attrs.update(InnerShuffle.get_nodeattr_types(self))
        my_attrs.update(RTLBackend.get_nodeattr_types(self))
        return my_attrs

    def generate_hdl(self, model, fpgapart, clk):
        """A Verilog top (for module references in block designs) around an
        SystemVerilog core instantiating finn-rtllib's input_gen."""
        rtlsrc = resources.join("rtllib", "inner_shuffle")
        code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen")
        dt = DataType[self.get_nodeattr("data_type")]
        simd = self.get_nodeattr("SIMD")
        g = self.get_input_gen_generics()
        topname = self.get_verilog_top_module_name()
        values = {
            "TOP_MODULE_NAME": topname,
            "WIDTH": dt.bitwidth(),
            "STREAM_BITS": simd * dt.bitwidth(),
            "D": len(g["DIMS"]),
            "P": len(g["PDIMS"]),
        }
        for key, value in g.items():
            values[key] = "'{%s}" % ", ".join(map(str, value)) if isinstance(value, list) else value
        for template, suffix in (
            ("inner_shuffle_template.v", ".v"),
            ("inner_shuffle_core_template.sv", "_core.sv"),
        ):
            with open(f"{rtlsrc}/{template}", "r") as f:
                text = f.read()
            for key, value in values.items():
                text = text.replace(f"${key}$", str(value))
            with open(os.path.join(code_gen_dir, topname + suffix), "w") as f:
                f.write(text)
        self.set_nodeattr("gen_top_module", topname)
        self.set_nodeattr("ipgen_path", code_gen_dir)
        self.set_nodeattr("ip_path", code_gen_dir)

    def get_rtl_file_list(self, abspath=False):
        if abspath:
            code_gen_dir = f"{self.get_nodeattr('code_gen_dir_ipgen')}/"
            rtllib_dir = resources.path("rtllib") + "/"
        else:
            code_gen_dir = ""
            rtllib_dir = ""
        top_module = self.get_nodeattr("gen_top_module")
        return [
            f"{rtllib_dir}input_gen/hdl/input_gen.sv",
            f"{code_gen_dir}{top_module}_core.sv",
            f"{code_gen_dir}{top_module}.v",
        ]

    def code_generation_ipi(self):
        """Constructs and returns the TCL for node instantiation in Vivado IPI."""
        top_module = self.get_nodeattr("gen_top_module")
        cmd = []
        for f in self.get_rtl_file_list(abspath=True):
            cmd.append(f"add_files -norecurse {tcl_list(f)}")
        cmd.append(f"create_bd_cell -type module -reference {top_module} {self.onnx_node.name}")
        return cmd

    def execute_node(self, context, graph):
        mode = self.get_nodeattr("exec_mode")
        if mode == "rtlsim":
            RTLBackend.execute_node(self, context, graph)
        else:
            InnerShuffle.execute_node(self, context, graph)

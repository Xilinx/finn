# Copyright (C) 2024, Advanced Micro Devices, Inc.
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of FINN nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
import numpy as np
import os
from onnx import GraphProto, NodeProto
from qonnx.core.modelwrapper import ModelWrapper
from typing import Any

from finn import resources
from finn.custom_op.fpgadataflow.rtlbackend import RTLBackend
from finn.custom_op.fpgadataflow.streamingfifo import StreamingFIFO
from finn.util import finnlib
from finn.util.basic import fifo_rtl_files, tcl_list


class StreamingFIFO_rtl(StreamingFIFO, RTLBackend):
    def __init__(self, onnx_node: NodeProto, **kwargs: Any) -> None:
        super().__init__(onnx_node, **kwargs)

    def get_nodeattr_types(self) -> dict[str, Any]:
        my_attrs = {}
        my_attrs.update(StreamingFIFO.get_nodeattr_types(self))
        my_attrs.update(RTLBackend.get_nodeattr_types(self))

        return my_attrs

    def get_verilog_top_module_intf_names(self) -> dict[str, list[Any]]:
        ret = super().get_verilog_top_module_intf_names()
        if self.get_nodeattr("depth_monitor") == 1:
            ret["ap_none"] = ["maxcount"]
        return ret

    def generate_hdl(self, model: ModelWrapper, fpgapart: str, clk: float) -> None:
        rtlsrc = resources.join("rtllib", "fifo/hdl")
        template_path = rtlsrc + "/fifo_template.v"

        # save top module name so we can refer to it after this node has been renamed
        # (e.g. by GiveUniqueNodeNames(prefix) during MakeZynqProject)
        topname = self.get_verilog_top_module_name()
        self.set_nodeattr("gen_top_module", topname)

        code_gen_dict = {}
        code_gen_dict["$TOP_MODULE_NAME$"] = topname
        depth = int(self.get_nodeattr("depth"))
        # fifo.sv will not elaborate below DEPTH 2; catch it here rather than in a
        # Vivado elaboration log
        assert depth >= 2, (
            "%s: depth %d cannot be built, fifo.sv requires 2 or above. A FIFO this "
            "shallow should have been removed by RemoveShallowFIFOs." % (self.onnx_node.name, depth)
        )
        # the payload width; the template pads its AXI-Stream ports to whole bytes
        code_gen_dict["$WIDTH$"] = str(self.get_instream_width())
        code_gen_dict["$DEPTH$"] = str(depth)
        ram_style = self.get_nodeattr("ram_style")
        # fifo.sv's RAM_STYLE_EFF ladder still uses the legacy "shift" token for the SRL
        # backing; map the FINN-facing "srl" onto it at the RTL boundary
        code_gen_dict["$RAM_STYLE$"] = "shift" if ram_style == "srl" else ram_style
        code_gen_dict["$DATA_LOGFILE$"] = self.get_nodeattr("debug_log_path")
        code_gen_dict["$LOG_VERBOSE$"] = str(int(self.get_nodeattr("fifo_log_verbose")))
        code_gen_dict["$LOG_FLUSH_CYCLES$"] = str(int(self.get_nodeattr("fifo_log_flush_cycles")))
        # apply code generation to templates
        code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen")
        with open(template_path, "r") as f:
            template = f.read()
        for key_name, value in code_gen_dict.items():
            key = "%s" % key_name
            template = template.replace(key, str(value))
        with open(
            os.path.join(code_gen_dir, self.get_verilog_top_module_name() + ".v"),
            "w",
        ) as f:
            f.write(template)

        # set ipgen_path and ip_path so that HLS-Synth transformation
        # and stich_ip transformation do not complain
        self.set_nodeattr("ipgen_path", code_gen_dir)
        self.set_nodeattr("ip_path", code_gen_dir)

    def code_generation_ipi(self) -> list[str]:
        cmd = [
            "add_files -norecurse %s" % tcl_list(f) for f in self.get_rtl_file_list(abspath=True)
        ]
        cmd += [
            "create_bd_cell -type module -reference %s %s"
            % (self.get_nodeattr("gen_top_module"), self.onnx_node.name)
        ]
        return cmd

    def get_rtl_file_list(self, abspath: bool = False) -> list[str]:
        """The shared FIFO sources plus the per-node wrapper generate_hdl() wrote."""
        code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen") + "/" if abspath else ""
        gauge = finnlib.rtl_files("infra/fifo_gauge")
        gauge = gauge if abspath else [os.path.basename(f) for f in gauge]
        return (
            gauge
            + [code_gen_dir + self.get_nodeattr("gen_top_module") + ".v"]
            + fifo_rtl_files(abspath)
        )

    node_simulation = False

    def execute_node(self, context: dict[str, np.ndarray], graph: GraphProto) -> None:
        # a FIFO only passes data through, so it is never simulated on its own:
        # pin the passthrough ahead of RTLBackend's rtlsim implementation
        StreamingFIFO.execute_node(self, context, graph)

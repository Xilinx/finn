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

from finn.custom_op.fpgadataflow.rtlbackend import RTLBackend
from finn.custom_op.fpgadataflow.streamingfifo import StreamingFIFO
from finn.util import finnlib
from finn.util.rtl_wrapper import Signal, Stream, WrapperSpec, file_names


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

    def get_wrapper_spec(
        self, model: ModelWrapper, fpgapart: str, clk: float | None = None
    ) -> WrapperSpec:
        depth = int(self.get_nodeattr("depth"))
        assert depth >= 2, (
            "%s: depth %d cannot be built, fifo.sv requires 2 or above. A FIFO this "
            "shallow should have been removed by RemoveShallowFIFOs." % (self.onnx_node.name, depth)
        )
        width = self.get_instream_width()
        ram_style = self.get_nodeattr("ram_style")
        return WrapperSpec(
            "infra/fifo_axi",
            {
                "DEPTH": depth,
                "DATA_WIDTH": width,
                "RAM_STYLE": "shift" if ram_style == "srl" else ram_style,
                "GAUGE": False,
                "DATA_LOGFILE": self.get_nodeattr("debug_log_path"),
                "LOG_VERBOSE": int(self.get_nodeattr("fifo_log_verbose")),
                "LOG_FLUSH_CYCLES": int(self.get_nodeattr("fifo_log_flush_cycles")),
            },
            [
                Signal("count", "count", 32, output=True),
                Signal("maxcount", "maxcount", 32, output=True),
                Stream("in0_V", "s_axis_input", width),
                Stream("out0_V", "m_axis_output", width),
            ],
            sim_generics={"GAUGE": True},
        )

    def get_rtl_file_list(self, abspath: bool = False) -> list[str]:
        """The FIFO's library sources and wrapper, without requiring HDL generation."""
        code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen")
        topname = self.get_nodeattr("gen_top_module")
        files = finnlib.rtl_files("infra/fifo_axi") + [
            os.path.join(code_gen_dir, name) for name in file_names(topname)
        ]
        return files if abspath else [os.path.basename(f) for f in files]

    node_simulation = False

    def execute_node(self, context: dict[str, np.ndarray], graph: GraphProto) -> None:
        # a FIFO only passes data through, so it is never simulated on its own:
        # pin the passthrough ahead of RTLBackend's rtlsim implementation
        StreamingFIFO.execute_node(self, context, graph)

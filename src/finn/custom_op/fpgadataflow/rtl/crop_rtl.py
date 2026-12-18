# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import os
from onnx import GraphProto
from qonnx.core.modelwrapper import ModelWrapper
from typing import Any

from finn import resources
from finn.custom_op.fpgadataflow.crop import Crop
from finn.custom_op.fpgadataflow.rtlbackend import RTLBackend
from finn.util.basic import tcl_list


def _rtlsrc_dir() -> str:
    return resources.join("rtllib", "crop", "hdl")


class Crop_rtl(Crop, RTLBackend):
    """RTL implementation of Crop using the finn-rtllib crop core."""

    def get_nodeattr_types(self) -> dict[str, Any]:
        return Crop.get_nodeattr_types(self) | RTLBackend.get_nodeattr_types(self)

    def _get_template_param_dict(self) -> dict[str, int | str]:
        """Return the crop-core template parameters for this node. Subclasses
        that reuse the crop core (e.g. SelectToken_rtl) override this to map
        their own geometry onto the crop parameters."""
        height, width = self.get_nodeattr("ImgDim")
        if height == 0:
            height = 1
        channels = self.get_nodeattr("NumChannels")
        simd = self.get_nodeattr("SIMD")
        assert channels % simd == 0, "SIMD must divide NumChannels"
        return {
            "H": height,
            "W": width,
            "CF": channels // simd,
            "FOLD_WIDTH": self.get_input_datatype().bitwidth() * simd,
            "CROP_N": self.get_nodeattr("CropNorth"),
            "CROP_E": self.get_nodeattr("CropEast"),
            "CROP_S": self.get_nodeattr("CropSouth"),
            "CROP_W": self.get_nodeattr("CropWest"),
        }

    def lut_estimation(self, fpgapart: str = "") -> int:
        """Output register select (two bits per LUT), one LUT per counter bit, handshake."""
        params = self._get_template_param_dict()
        width = int(params["FOLD_WIDTH"])
        counters = sum((int(params[d]) - 1).bit_length() for d in ("H", "W", "CF"))
        return -(-width // 2) + counters + 8

    def generate_hdl(self, model: ModelWrapper, fpgapart: str, clk: float) -> None:
        rtlsrc = _rtlsrc_dir()
        with open(os.path.join(rtlsrc, "crop_template.v"), "r") as f:
            template = f.read()

        topname = self.get_verilog_top_module_name()
        self.set_nodeattr("gen_top_module", topname)
        code_gen_dict = self._get_template_param_dict()
        code_gen_dict["TOP_MODULE_NAME"] = topname
        for key, value in code_gen_dict.items():
            template = template.replace("$%s$" % key, str(value))

        code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen")
        with open(os.path.join(code_gen_dir, topname + ".v"), "w") as f:
            f.write(template)
        self.set_nodeattr("ipgen_path", code_gen_dir)
        self.set_nodeattr("ip_path", code_gen_dir)

    def get_rtl_file_list(self, abspath: bool = False) -> list[str]:
        if abspath:
            return [
                os.path.join(_rtlsrc_dir(), "crop.sv"),
                os.path.join(
                    self.get_nodeattr("code_gen_dir_ipgen"),
                    self.get_nodeattr("gen_top_module") + ".v",
                ),
            ]
        return ["crop.sv", self.get_nodeattr("gen_top_module") + ".v"]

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
            Crop.execute_node(self, context, graph)
        elif mode == "rtlsim":
            RTLBackend.execute_node(self, context, graph)
        else:
            raise ValueError('exec_mode must be either "cppsim" or "rtlsim"')

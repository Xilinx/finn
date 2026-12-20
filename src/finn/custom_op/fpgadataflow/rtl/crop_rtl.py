# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
from onnx import GraphProto
from qonnx.core.modelwrapper import ModelWrapper
from typing import Any

from finn.custom_op.fpgadataflow.crop import Crop
from finn.custom_op.fpgadataflow.rtlbackend import RTLBackend
from finn.util.rtl_wrapper import Stream, WrapperSpec


class Crop_rtl(Crop, RTLBackend):
    """RTL implementation of Crop using the kernel library's crop core."""

    def get_nodeattr_types(self) -> dict[str, Any]:
        return Crop.get_nodeattr_types(self) | RTLBackend.get_nodeattr_types(self)

    def _get_template_param_dict(self) -> dict[str, int | str]:
        """Return the crop core's parameters for this node, its fold as FOLD_WIDTH.
        Subclasses that reuse the crop core (e.g. SelectToken_rtl) override this to
        map their own geometry onto the crop parameters."""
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
        """LUTs of the crop core: the output register's select between its skid
        buffer and its input (two data bits per LUT), one per bit of the channel
        fold, column and row counters, and the handshake."""
        params = self._get_template_param_dict()
        width = int(params["FOLD_WIDTH"])
        counters = sum((int(params[d]) - 1).bit_length() for d in ("H", "W", "CF"))
        return -(-width // 2) + counters + 8

    def get_wrapper_spec(
        self, model: ModelWrapper, fpgapart: str, clk: float | None = None
    ) -> WrapperSpec:
        generics = dict(self._get_template_param_dict())
        width = int(generics.pop("FOLD_WIDTH"))
        return WrapperSpec(
            "shape/crop_axi",
            generics | {"DATA_WIDTH": width},
            [Stream("in0_V", "s_axis_input", width), Stream("out0_V", "m_axis_output", width)],
        )

    def execute_node(self, context: dict[str, np.ndarray], graph: GraphProto) -> None:
        mode = self.get_nodeattr("exec_mode")
        if mode == "cppsim":
            Crop.execute_node(self, context, graph)
        elif mode == "rtlsim":
            RTLBackend.execute_node(self, context, graph)
        else:
            raise ValueError('exec_mode must be either "cppsim" or "rtlsim"')

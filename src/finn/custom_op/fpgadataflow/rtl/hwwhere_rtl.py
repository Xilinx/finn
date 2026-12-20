# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
from collections.abc import Sequence
from onnx import GraphProto, NodeProto
from qonnx.core.modelwrapper import ModelWrapper
from typing import Any

from finn.custom_op.fpgadataflow.hwwhere import HWWhere
from finn.custom_op.fpgadataflow.rtlbackend import RTLBackend
from finn.util.rtl_wrapper import Stream, WrapperSpec


class HWWhere_rtl(HWWhere, RTLBackend):
    """RTL implementation of the ONNX Where operator with multidirectional broadcasting."""

    def __init__(self, onnx_node: NodeProto, **kwargs: Any) -> None:
        super().__init__(onnx_node, **kwargs)

    def get_nodeattr_types(self) -> dict[str, Any]:
        my_attrs = {}
        my_attrs.update(HWWhere.get_nodeattr_types(self))
        my_attrs.update(RTLBackend.get_nodeattr_types(self))
        return my_attrs

    def _pad_shape_to_rank(self, shape: Sequence[int], rank: int) -> tuple[int, ...]:
        rtl_shape = self._rtl_shape(shape)
        assert len(rtl_shape) <= rank, "Input rank must not exceed output rank"
        return (1,) * (rank - len(rtl_shape)) + rtl_shape

    def get_wrapper_spec(
        self, model: ModelWrapper, fpgapart: str, clk: float | None = None
    ) -> WrapperSpec:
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

        return WrapperSpec(
            "shape/where_axi",
            {
                "PE": pe,
                "DATA_WIDTH": self.get_input_datatype(1).bitwidth(),
                "NDIMS": ndims,
                "OUT_SHAPE": out_rtl_shape,
                "COND_SHAPE": cond_rtl_shape,
                "X_SHAPE": x_rtl_shape,
                "Y_SHAPE": y_rtl_shape,
                "RAM_STYLE": self.get_nodeattr("ram_style"),
            },
            [
                Stream("in0_V", "s_axis_cond", self.get_instream_width(0)),
                Stream("in1_V", "s_axis_x", self.get_instream_width(1)),
                Stream("in2_V", "s_axis_y", self.get_instream_width(2)),
                Stream("out0_V", "m_axis_output", self.get_outstream_width(0)),
            ],
        )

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

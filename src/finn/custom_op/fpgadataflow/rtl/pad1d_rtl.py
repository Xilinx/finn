# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import os
from bitstring import BitArray
from onnx import GraphProto, NodeProto
from qonnx.core.datatype import BaseDataType, DataType, FixedPointType
from qonnx.core.modelwrapper import ModelWrapper
from typing import Any

from finn.custom_op.fpgadataflow.pad1d import Pad1D
from finn.custom_op.fpgadataflow.rtlbackend import RTLBackend
from finn.util import finnlib
from finn.util.basic import tcl_list
from finn.util.data_packing import npy_to_rtlsim_input, rtlsim_output_to_npy
from finn.util.pad import pad_hdl


class Pad1D_rtl(Pad1D, RTLBackend):
    """RTL implementation of Pad1D."""

    def __init__(self, onnx_node: NodeProto, **kwargs: Any) -> None:
        super().__init__(onnx_node, **kwargs)

    def get_nodeattr_types(self) -> dict[str, Any]:
        my_attrs = {}
        my_attrs.update(Pad1D.get_nodeattr_types(self))
        my_attrs.update(RTLBackend.get_nodeattr_types(self))
        return my_attrs

    def _pack_value(self, value: float, dtype: BaseDataType) -> int:
        bitwidth = dtype.bitwidth()
        if dtype == DataType["BIPOLAR"]:
            int_value = int((value + 1) // 2)
        elif not dtype.is_integer() and not dtype.is_fixed_point():
            int_value = BitArray(float=float(value), length=bitwidth).uint
        else:
            if isinstance(dtype, FixedPointType):
                value = value / dtype.scale_factor()
            int_value = int(value)
            if int_value < 0:
                int_value += 1 << bitwidth
        return int_value & ((1 << bitwidth) - 1)

    def _get_pad_data_width(self, ind: int) -> int:
        dtype = self.get_input_datatype()
        pad_count = self._get_pad_count(ind)
        num_channels: int = self.get_nodeattr("NumChannels")
        return max(1, pad_count) * num_channels * dtype.bitwidth()

    def _get_pad_values(self, model: ModelWrapper, ind: int) -> np.ndarray:
        pad_count = self._get_pad_count(ind)
        num_channels = self.get_nodeattr("NumChannels")
        if pad_count == 0:
            return np.zeros((1, 1, num_channels), dtype=np.float32)

        if len(self.onnx_node.input) <= ind:
            raise Exception(
                "Pad1D RTL generation requires a constant %s pad input."
                % self._get_pad_side_name(ind)
            )

        pad_values = model.get_initializer(self.onnx_node.input[ind])
        if pad_values is None:
            raise Exception(
                "Pad1D RTL generation requires a constant %s pad input."
                % self._get_pad_side_name(ind)
            )

        pad_values = np.asarray(pad_values, dtype=np.float32)
        self._validate_pad_shape(pad_values.shape, ind)
        if pad_values.shape[1] == 1 and pad_count > 1:
            pad_values = np.repeat(pad_values, pad_count, axis=1)
        return pad_values

    def _pack_pad_data(self, model: ModelWrapper, ind: int) -> str:
        dtype = self.get_input_datatype()
        bitwidth = dtype.bitwidth()
        if self._get_pad_count(ind) == 0:
            data_width = self._get_pad_data_width(ind)
            hex_digits = (data_width + 3) // 4
            return "%d'h%0*x" % (data_width, hex_digits, 0)

        pad_values = self._get_pad_values(model, ind)

        assert np.vectorize(dtype.allowed)(
            pad_values
        ).all(), "Pad1D %s pad values cannot be represented with %s" % (
            self._get_pad_side_name(ind),
            dtype.name,
        )

        packed = 0
        for i, value in enumerate(pad_values.flatten()):
            packed |= self._pack_value(value, dtype) << (i * bitwidth)
        data_width = self._get_pad_data_width(ind)
        hex_digits = (data_width + 3) // 4
        return "%d'h%0*x" % (data_width, hex_digits, packed)

    def generate_hdl(self, model: ModelWrapper, fpgapart: str, clk: float) -> None:
        simd = self.get_nodeattr("SIMD")
        num_channels = self.get_nodeattr("NumChannels")
        assert num_channels % simd == 0, "SIMD must divide NumChannels"

        topname = self.get_verilog_top_module_name()
        self.set_nodeattr("gen_top_module", topname)
        # a single row of PadLeft + NumTokens + PadRight tokens
        hdl = pad_hdl(
            topname,
            c=num_channels,
            pe=simd,
            w=self.get_input_datatype().bitwidth(),
            ih=1,
            iw=self.get_nodeattr("NumTokens"),
            pads=(0, self.get_nodeattr("PadLeft"), 0, self.get_nodeattr("PadRight")),
            eager=self.get_nodeattr("Eager"),
            tokens=(self._pack_pad_data(model, 1), self._pack_pad_data(model, 2)),
        )
        code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen")
        with open(os.path.join(code_gen_dir, topname + ".v"), "w") as f:
            f.write(hdl)
        self.set_nodeattr("ipgen_path", code_gen_dir)
        self.set_nodeattr("ip_path", code_gen_dir)

    def get_rtl_file_list(self, abspath: bool = False) -> list[str]:
        if abspath:
            return [
                *finnlib.rtl_files("shape/pad"),
                os.path.join(
                    self.get_nodeattr("code_gen_dir_ipgen"),
                    self.get_nodeattr("gen_top_module") + ".v",
                ),
            ]
        return ["pad.sv", self.get_nodeattr("gen_top_module") + ".v"]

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
            Pad1D.execute_node(self, context, graph)
        elif mode == "rtlsim":
            node = self.onnx_node
            code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen")

            # Only input 0 is streamed. Pad inputs are embedded as RTL parameters.
            inp = node.input[0]
            exp_ishape = tuple(self.get_normal_input_shape(0))
            folded_ishape = self.get_folded_input_shape(0)
            inp_val = context[inp]
            assert str(inp_val.dtype) == "float32", "Input datatype is not float32"
            assert inp_val.shape == exp_ishape, "Input shape doesn't match expected shape."
            export_idt = self.get_input_datatype(0)

            reshaped_input = inp_val.reshape(folded_ishape)
            input_path = os.path.join(code_gen_dir, "input_0.npy")
            np.save(input_path, reshaped_input)
            rtlsim_inp = npy_to_rtlsim_input(
                input_path,
                export_idt,
                self.get_instream_width(0),
            )
            io_dict: dict[str, dict[str, Any]] = {
                "inputs": {"in0": rtlsim_inp},
                "outputs": {"out0": []},
            }

            sim = self.get_rtlsim()
            self.reset_rtlsim(sim)
            self.rtlsim_multi_io(sim, io_dict)
            self.close_rtlsim(sim)

            odt = self.get_output_datatype(0)
            output_path = os.path.join(code_gen_dir, "output.npy")
            rtlsim_output_to_npy(
                io_dict["outputs"]["out0"],
                output_path,
                odt,
                self.get_folded_output_shape(0),
                self.get_outstream_width(0),
                odt.bitwidth(),
            )
            output = np.load(output_path)
            exp_oshape = tuple(self.get_normal_output_shape(0))
            context[node.output[0]] = np.asarray(output, dtype=np.float32).reshape(exp_oshape)
        else:
            raise Exception(
                """Invalid value for attribute exec_mode! Is currently set to: {}
            has to be set to one of the following values ("cppsim", "rtlsim")""".format(
                    mode
                )
            )

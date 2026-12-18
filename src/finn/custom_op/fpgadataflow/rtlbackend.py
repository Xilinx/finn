# Copyright (C) 2023, Advanced Micro Devices, Inc.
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
from abc import ABC
from onnx import GraphProto
from qonnx.core.modelwrapper import ModelWrapper
from typing import TYPE_CHECKING, Any

from finn import xsi
from finn.util import finnlib
from finn.util.basic import make_build_dir, tcl_list
from finn.util.data_packing import npy_to_rtlsim_input, rtlsim_output_to_npy
from finn.util.rtl_wrapper import Wrapper, WrapperSpec, emit_wrapper, file_names

# loads finn_xsi on first use; raises with xsi.unavailable_reason() if it cannot
finnxsi = xsi

if TYPE_CHECKING:
    # for mypy, the mixin derives from the members of HWCustomOp it uses
    from finn.custom_op.fpgadataflow.hwcustomop import BackendHost
else:
    BackendHost = object


class RTLBackend(ABC, BackendHost):
    """RTLBackend class all custom ops that correspond to a module of the kernel
    library (finnlib) or HDL of their own are using functionality of. Contains
    different functions every RTL custom node should have.

    A node that instantiates a canonical top of the kernel library states its
    kernel, generics and port map as data in get_wrapper_spec; generate_hdl,
    get_rtl_file_list and code_generation_ipi then render, list and instantiate
    its wrapper. A node with HDL of its own overrides those three instead."""

    def get_nodeattr_types(self) -> dict[str, Any]:
        return {
            # attribute to save top module name - not user configurable
            "gen_top_module": ("s", False, ""),
            # the library kernel the generated wrapper instantiates - not user configurable
            "gen_kernel": ("s", False, ""),
        }

    def get_wrapper_spec(
        self, model: ModelWrapper, fpgapart: str, clk: float | None = None
    ) -> WrapperSpec:
        """The node's kernel of the library, its generics and its port map, which
        generate_hdl renders into the node's Verilog top (finn.util.rtl_wrapper).
        ``clk`` is the target clock period in ns, for generics that depend on it;
        None where the caller states none."""
        raise NotImplementedError("%s has no wrapper of a library kernel" % self.onnx_node.op_type)

    def generate_hdl(self, model: ModelWrapper, fpgapart: str, clk: float) -> None:
        """Write the node's Verilog top and its core from get_wrapper_spec."""
        self.generate_wrapper(model, fpgapart, clk)

    def generate_wrapper(
        self, model: ModelWrapper, fpgapart: str, clk: float | None = None
    ) -> Wrapper:
        """Render the wrapper of get_wrapper_spec into code_gen_dir_ipgen, record
        its top and kernel in the node and return what was written."""
        spec = self.get_wrapper_spec(model, fpgapart, clk)
        topname = self.get_verilog_top_module_name()
        wrapper = emit_wrapper(
            topname,
            spec.kernel,
            spec.generics,
            spec.ports,
            spec.sim_generics,
            ifdef_generics=spec.ifdef_generics,
            clocked=spec.clocked,
        )
        self._check_wrapper_streams(wrapper)
        code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen")
        for name, text in wrapper.files.items():
            with open(os.path.join(code_gen_dir, name), "w") as f:
                f.write(text)
        # save top module name so we can refer to it after this node has been renamed
        # (e.g. by GiveUniqueNodeNames(prefix) during MakeZynqProject)
        self.set_nodeattr("gen_top_module", topname)
        self.set_nodeattr("gen_kernel", spec.kernel)
        # set ipgen_path and ip_path so that HLS-Synth transformation
        # and stich_ip transformation do not complain
        self.set_nodeattr("ipgen_path", code_gen_dir)
        self.set_nodeattr("ip_path", code_gen_dir)
        return wrapper

    def get_wrapper_intf_names(self) -> dict[str, list[Any]]:
        """The interfaces the wrapper of get_wrapper_spec must have: the node's,
        unless the node is a hierarchy around it (a core beside its parameter
        memory), whose backend states the wrapper's own here. A stream's width may
        be None where only the spec knows it (from the node's parameters)."""
        return self.get_verilog_top_module_intf_names()

    def _check_wrapper_streams(self, wrapper: Wrapper) -> None:
        """The wrapper's streams are those of get_wrapper_intf_names, at their widths
        where it states them."""
        intf = self.get_wrapper_intf_names()
        declared = {
            (kind, name): width for kind in ("s_axis", "m_axis") for name, width in intf[kind]
        }
        rendered = {
            (p.kind, p.pin): p.pin_width for p in wrapper.ports if p.kind in ("s_axis", "m_axis")
        }
        stated = {k: w for k, w in declared.items() if w is not None}
        if declared.keys() != rendered.keys() or any(rendered[k] != w for k, w in stated.items()):
            raise ValueError(
                "%s: the wrapper's streams %s are not the node's interfaces %s"
                % (self.onnx_node.name, sorted(rendered.items()), sorted(declared.items(), key=str))
            )

    def prepare_rtlsim(self, behav: bool | None = False) -> None:
        """Creates a xsi emulation library for the RTL code generated
        for this node, sets the rtlsim_so attribute to its path."""

        verilog_files = self.get_rtl_file_list(abspath=True)
        single_src_dir = make_build_dir("rtlsim_" + self.onnx_node.name + "_")
        trace_file = self.get_nodeattr("rtlsim_trace")
        debug = not (trace_file is None or trace_file == "")
        ret = finnxsi.compile_sim_obj(
            self.get_verilog_top_module_name(), verilog_files, single_src_dir, debug, behav
        )
        # save generated lib filename in attribute
        self.set_nodeattr("rtlsim_so", ret[0] + "/" + ret[1])

    def get_verilog_paths(self) -> list[str]:
        """Returns path to code gen directory. Can be overwritten to
        return additional paths to relevant verilog files"""
        code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen")
        return [code_gen_dir]

    def get_rtl_file_list(self, abspath: bool = False) -> list[str]:
        """Returns list of rtl files: the library kernel's sources and the
        generated wrapper. A node without a wrapper of a library kernel lists its own."""
        kernel = self.get_nodeattr("gen_kernel")
        topname = self.get_nodeattr("gen_top_module")
        if kernel == "" or topname == "":
            raise RuntimeError("%s: generate_hdl has not run" % self.onnx_node.name)
        code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen")
        files = finnlib.rtl_files(kernel) + [
            os.path.join(code_gen_dir, name) for name in file_names(topname)
        ]
        return files if abspath else [os.path.basename(f) for f in files]

    def code_generation_ipi(self) -> list[str]:
        """Tcl commands that add the node's RTL files and instantiate its top. The
        library's VHDL is VHDL-2019."""
        files = self.get_rtl_file_list(True)
        cmd = ["add_files -norecurse %s" % tcl_list(f) for f in files]
        vhdl = [f for f in files if f.endswith(".vhdl")]
        if vhdl:
            cmd.append("set_property FILE_TYPE {VHDL 2019} [get_files %s]" % tcl_list(*vhdl))
        cmd.append(
            "create_bd_cell -type module -reference %s %s"
            % (self.get_nodeattr("gen_top_module"), self.onnx_node.name)
        )
        return cmd

    def code_generation_ipgen(self, model: ModelWrapper, fpgapart: str, clk: float) -> None:
        self.generate_hdl(model, fpgapart, clk)

    def execute_node(self, context: dict[str, np.ndarray], graph: GraphProto) -> None:
        mode = self.get_nodeattr("exec_mode")
        code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen")

        if mode == "rtlsim":
            node = self.onnx_node
            inputs = {}
            for i, inp in enumerate(node.input):
                exp_ishape = tuple(self.get_normal_input_shape(i))
                folded_ishape = self.get_folded_input_shape(i)
                inp_val = context[inp]
                assert str(inp_val.dtype) in [
                    "float32",
                    "float16",
                ], "Input datatype is not float32 or float16"
                assert inp_val.shape == exp_ishape, "Input shape doesn't match expected shape."
                export_idt = self.get_input_datatype(i)

                reshaped_input = inp_val.reshape(folded_ishape)
                np.save(os.path.join(code_gen_dir, "input_%s.npy" % i), reshaped_input)
                nbits = self.get_instream_width(i)
                rtlsim_inp = npy_to_rtlsim_input(
                    "{}/input_{}.npy".format(code_gen_dir, i), export_idt, nbits
                )
                inputs["in%s" % i] = rtlsim_inp
            outputs: dict[str, list[int]] = {}
            for o, outp in enumerate(node.output):
                outputs["out%s" % o] = []
            # assembled execution context
            io_dict = {"inputs": inputs, "outputs": outputs}

            sim = self.get_rtlsim()
            self.reset_rtlsim(sim)
            self.rtlsim_multi_io(sim, io_dict)
            self.close_rtlsim(sim)
            for o, outp in enumerate(node.output):
                rtlsim_output = io_dict["outputs"]["out%s" % o]
                odt = self.get_output_datatype(o)
                target_bits = odt.bitwidth()
                packed_bits = self.get_outstream_width(o)
                out_npy_path = "{}/output.npy".format(code_gen_dir)
                out_shape = self.get_folded_output_shape(o)
                rtlsim_output_to_npy(
                    rtlsim_output, out_npy_path, odt, out_shape, packed_bits, target_bits
                )
                # load and reshape output
                exp_oshape = tuple(self.get_normal_output_shape(o))
                output = np.load(out_npy_path)
                output = np.asarray([output], dtype=np.float32).reshape(*exp_oshape)
                context[outp] = output

                assert (
                    context[outp].shape == exp_oshape
                ), "Output shape doesn't match expected shape."

        else:
            raise Exception(
                """Invalid value for attribute exec_mode! Is currently set to: {}
            has to be set to one of the following value ("cppsim", "rtlsim")""".format(
                    mode
                )
            )

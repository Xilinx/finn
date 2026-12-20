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

import fcntl
import glob
import numpy as np
import os
import re
import subprocess
import warnings
from abc import ABC, abstractmethod
from collections.abc import Sequence
from onnx import GraphProto
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from typing import TYPE_CHECKING, Any

from finn import resources, xsi
from finn.custom_op.fpgadataflow import templates
from finn.util import finnlib
from finn.util.basic import CppBuilder, make_build_dir, tcl_string
from finn.util.data_packing import (
    hls_datatype_str,
    npy_to_rtlsim_input,
    rtlsim_output_to_npy,
)
from finn.util.hls import CallHLS
from finn.util.launcher import hls_root, run_tool
from finn.util.paths import scratch

# loads finn_xsi on first use; raises with xsi.unavailable_reason() if it cannot
finnxsi = xsi

if TYPE_CHECKING:
    # for mypy, the mixin derives from the members of HWCustomOp it uses
    from finn.custom_op.fpgadataflow.hwcustomop import BackendHost
else:
    BackendHost = object


def hls_include_flags() -> str:
    """The -I flags of every hls-include resource, FINN's and any a project or package
    declares, for the IP generation script's double-quoted -cflags word."""
    # Vitis HLS splits -cflags into compiler arguments, so a path with spaces is quoted
    # as one argument first; then the whole string is escaped for the Tcl word.
    flags = " ".join(_compiler_argument("-I" + p) for p in resources.paths("hls-include"))
    return tcl_string(flags)[1:-1]


def _compiler_argument(argument: str) -> str:
    if re.fullmatch(r"[\w@%+=:,./-]+", argument):
        return argument
    return '"%s"' % re.sub(r'(["\\])', r"\\\1", argument)


def _get_cnpy_object(hls_path: str) -> str:
    """Return the object file of cnpy.cpp, the npy I/O library of the cppsim
    executables, compiled once per FINN_BUILD_DIR and build fingerprint rather
    than once per node.

    Each fingerprint (command line, sources and headers) gets a directory of its
    own, and the object is renamed into place only when complete: processes
    sharing a FINN_BUILD_DIR, e.g. runs from different checkouts or with
    different Vitis HLS releases, never rebuild an object another one links."""
    obj_root = os.path.join(scratch(), "cppsim_cnpy")
    os.makedirs(obj_root, exist_ok=True)
    builder = CppBuilder()
    builder.append_sources(resources.join("qnn-data", "cpp", "cnpy.cpp"))
    builder.append_includes(["-c", "-I", resources.join("qnn-data", "cpp")])
    builder.append_includes(["-I", os.path.join(hls_path, "include")])
    builder.append_includes(["--std=c++17", "-O3", "-fno-builtin", "-fno-inline"])
    # the fingerprint covers the command line: take it with a fixed output name
    builder.set_executable_path("cnpy.o")
    fingerprint = builder.get_fingerprint()
    # without a fingerprint, build afresh in a directory of this process
    key = fingerprint[:16] if fingerprint is not None else "pid%d" % os.getpid()
    obj_dir = os.path.join(obj_root, key)
    obj = os.path.join(obj_dir, "cnpy.o")
    os.makedirs(obj_dir, exist_ok=True)
    # CompileCppSim compiles nodes in parallel processes: build each object once
    with open(os.path.join(obj_dir, "cnpy.lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if fingerprint is None or not os.path.isfile(obj):
            tmp = "%s.%d.tmp" % (obj, os.getpid())
            builder.set_executable_path(tmp)
            builder.build(obj_dir)
            os.replace(tmp, obj)
    return obj


def reset_line(name: str) -> list[str]:
    """The reset of the kernel object ``name`` in a generated top: FINN_RESET of
    the kernel library (hls/utils.hpp), which applies the reset pragma on
    ``name.rst`` for the Vitis HLS releases that ignore the kernel's own reset
    (before 2025.2) and expands to nothing otherwise."""
    return ["FINN_RESET(%s)" % name]


class HLSBackend(ABC, BackendHost):
    """HLSBackend class all custom ops that correspond to an HLS kernel of the
    kernel library (finnlib) are using functionality of. Contains different
    functions every HLS custom node should have. Some as abstract methods, these
    have to be filled when writing a new HLS custom op node."""

    def get_nodeattr_types(self) -> dict[str, Any]:
        return {
            "code_gen_dir_cppsim": ("s", False, ""),
            "executable_path": ("s", False, ""),
            "res_hls": ("s", False, ""),
        }

    def find_subcore_path(self) -> list[str] | None:
        code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen")
        search_pattern = (
            "{}/project_{}/sol1/impl/ip/subcore_prj/subcore_prj.gen/sources_1/ip/{}_*/sim/".format(
                code_gen_dir, self.onnx_node.name, self.onnx_node.name
            )
        )

        matching_paths = glob.glob(search_pattern)
        if matching_paths:
            # Return the first matching path found
            return matching_paths
        else:
            return None

    def get_all_verilog_paths(self) -> list[str]:
        "Return list of all folders containing Verilog code for this node."

        code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen")
        assert (
            code_gen_dir != ""
        ), """Node attribute "code_gen_dir_ipgen" is
        not set. Please run HLSSynthIP first."""
        verilog_path = "{}/project_{}/sol1/impl/verilog/".format(code_gen_dir, self.onnx_node.name)
        subcore_verilog_path = "{}/project_{}/sol1/impl/ip/hdl/ip/".format(
            code_gen_dir, self.onnx_node.name
        )
        subcore_vhdl_path = self.find_subcore_path()

        # default impl only returns the HLS verilog codegen dir and subcore (impl/ip/hdl/ip) dir
        # if it exists
        ret = [verilog_path]
        if os.path.isdir(subcore_verilog_path):
            ret += [subcore_verilog_path]
        if subcore_vhdl_path:
            ret += subcore_vhdl_path
        return ret

    def get_all_verilog_filenames(self, abspath: bool = False) -> list[str]:
        "Return list of all Verilog files used for this node."

        verilog_files = []
        verilog_paths = self.get_all_verilog_paths()
        for verilog_path in verilog_paths:
            for f in os.listdir(verilog_path):
                if f.endswith(".v") or f.endswith(".vhd"):
                    if abspath:
                        verilog_files += [verilog_path + "/" + f]
                    else:
                        verilog_files += [f]
        return verilog_files

    def prepare_rtlsim(self, behav: bool | None = False) -> None:
        """Creates a xsi emulation library for the RTL code generated
        for this node, sets the rtlsim_so attribute to its path."""

        verilog_files = self.get_all_verilog_filenames(abspath=True)
        single_src_dir = make_build_dir("rtlsim_" + self.onnx_node.name + "_")
        trace_file = self.get_nodeattr("rtlsim_trace")
        debug = not (trace_file is None or trace_file == "")
        ret = finnxsi.compile_sim_obj(
            self.get_verilog_top_module_name(), verilog_files, single_src_dir, debug, behav
        )
        # save generated lib filename in attribute
        self.set_nodeattr("rtlsim_so", ret[0] + "/" + ret[1])

    def code_generation_ipgen(self, model: ModelWrapper, fpgapart: str, clk: float) -> None:
        """Generates c++ code and tcl script for ip generation."""
        node = self.onnx_node

        # generate top cpp file for ip generation
        path = self.get_nodeattr("code_gen_dir_ipgen")
        self.code_gen_dict["$AP_INT_MAX_W$"] = [str(self.get_ap_int_max_w())]
        self.generate_params(model, path)
        self.global_includes()
        self.defines("ipgen")
        self.blackboxfunction()
        self.pragmas()
        self.docompute()
        self.code_gen_dict.setdefault("$KERNELOBJECTS$", [])

        template = templates.ipgen_template

        for key in self.code_gen_dict:
            # transform list into long string separated by '\n'
            code_gen_line = "\n".join(self.code_gen_dict[key])
            template = template.replace(key, code_gen_line)
        code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen")
        f = open(os.path.join(code_gen_dir, "top_{}.cpp".format(node.name)), "w")
        f.write(template)
        f.close()
        self.code_gen_dict.clear()

        # generate tcl script for ip generation
        self.code_gen_dict["$PROJECTNAME$"] = ["project_{}".format(node.name)]
        self.code_gen_dict["$HWSRCDIR$"] = [code_gen_dir]
        self.code_gen_dict["$FPGAPART$"] = [fpgapart]
        self.code_gen_dict["$TOPFXN$"] = [node.name]
        self.code_gen_dict["$CLKPERIOD$"] = [str(clk)]
        self.code_gen_dict["$DEFAULT_DIRECTIVES$"] = self.ipgen_default_directives()
        self.code_gen_dict["$EXTRA_DIRECTIVES$"] = self.ipgen_extra_directives()

        template = templates.ipgentcl_template.replace("$HLSLIB$", tcl_string(finnlib.hls_dir()))
        template = template.replace("$HLSINCLUDES$", hls_include_flags())

        for key in self.code_gen_dict:
            # transform list into long string separated by '\n'
            code_gen_line = "\n".join(self.code_gen_dict[key])
            template = template.replace(key, code_gen_line)
        code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen")
        f = open(os.path.join(code_gen_dir, "hls_syn_{}.tcl".format(node.name)), "w")
        f.write(template)
        f.close()
        self.code_gen_dict.clear()

    def ipgen_default_directives(self) -> list[str]:
        """Return list of default HLS synthesis directives"""

        default_directives = [
            "set_param hls.enable_hidden_option_error false",
            "config_compile -disable_unroll_code_size_check -pipeline_style flp",
            "config_interface -m_axi_addr64",
            "config_rtl -module_auto_prefix",
            "config_rtl -deadlock_detection none",
        ]
        return default_directives

    def ipgen_extra_directives(self) -> list[str]:
        "Return a list of extra tcl directives for HLS synthesis."
        return []

    def ipgen_singlenode_code(self, fpgapart: str | None = None) -> None:
        """Builds the bash script for IP generation using the CallHLS utility."""
        node = self.onnx_node
        code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen")
        builder = CallHLS()
        builder.append_tcl(code_gen_dir + "/hls_syn_{}.tcl".format(node.name))
        builder.set_ipgen_path(code_gen_dir + "/project_{}".format(node.name))
        builder.build(code_gen_dir)
        ipgen_path = builder.ipgen_path
        assert os.path.isdir(ipgen_path), "IPGen failed: %s not found" % (ipgen_path)
        self.set_nodeattr("ipgen_path", ipgen_path)
        ip_path = ipgen_path + "/sol1/impl/ip"
        assert os.path.isdir(ip_path), "IPGen failed: %s not found. Check log under %s" % (
            ip_path,
            code_gen_dir,
        )
        self.set_nodeattr("ip_path", ip_path)
        vlnv = "xilinx.com:hls:%s:1.0" % node.name
        self.set_nodeattr("ip_vlnv", vlnv)

    def code_generation_cppsim(self, model: ModelWrapper) -> None:
        """Generates c++ code for simulation (cppsim)."""
        node = self.onnx_node
        path = self.get_nodeattr("code_gen_dir_cppsim")
        self.code_gen_dict["$AP_INT_MAX_W$"] = [str(self.get_ap_int_max_w())]
        self.generate_params(model, path)
        self.global_includes()
        self.defines("cppsim")
        self.read_npy_data()
        self.strm_decl()
        self.pragmas()
        self.docompute()
        self.code_gen_dict.setdefault("$KERNELOBJECTS$", [])
        self.dataoutstrm()
        self.save_as_npy()
        template = self.get_cppsim_template()

        for key in self.code_gen_dict:
            # transform list into long string separated by '\n'
            code_gen_line = "\n".join(self.code_gen_dict[key])
            template = template.replace(key, code_gen_line)
        code_gen_dir = self.get_nodeattr("code_gen_dir_cppsim")
        f = open(os.path.join(code_gen_dir, "execute_{}.cpp".format(node.op_type)), "w")
        f.write(template)
        f.close()
        self.code_gen_dict.clear()

    def get_cppsim_template(self) -> str:
        """The C++ template of the cppsim executable. The default runs the
        free-running layer function until its output stays empty for a timeout,
        and fills the timeout entries of code_gen_dict it needs. Ops whose layer
        function terminates by itself can return the blocking
        templates.docompute_template instead."""
        self.timeout_value()
        self.timeout_condition()
        self.timeout_read_stream()
        return templates.docompute_template_timeout

    def code_generation_ipi(self) -> list[str]:
        """Constructs and returns the TCL for node instantiation in Vivado IPI."""
        vlnv = self.get_nodeattr("ip_vlnv")
        cmd = ["create_bd_cell -type ip -vlnv %s %s" % (vlnv, self.onnx_node.name)]
        return cmd

    def compile_singlenode_code(self) -> None:
        """Compile the cppsim executable, retaining a replay and transcripts.
        An executable built from the same command line, sources and headers is kept."""
        code_gen_dir = self.get_nodeattr("code_gen_dir_cppsim")
        hls_path = hls_root()
        builder = CppBuilder()
        # to enable additional debug features please uncommand the next line
        # builder.append_includes("-DDEBUG")
        builder.append_includes(["-I", resources.join("qnn-data", "cpp")])
        for include in resources.paths("hls-include"):
            builder.append_includes(["-I", include])
        builder.append_includes(["-I", os.path.join(hls_path, "include")])
        builder.append_includes("--std=c++17")
        builder.append_includes("-O3")
        builder.append_sources(code_gen_dir + "/*.cpp")
        builder.append_sources(_get_cnpy_object(hls_path))
        builder.append_includes(["-fno-builtin", "-fno-inline"])
        # RPATH, not RUNPATH: libhlsmc++ finds the floating-point model through it too.
        builder.append_includes("-Wl,--disable-new-dtags")
        builder.append_includes([f"-Wl,-rpath,{hls_path}/lnx64/lib/csim"])
        builder.append_includes(["-L", f"{hls_path}/lnx64/lib/csim", "-lhlsmc++-GCC46"])
        builder.append_includes([f"-Wl,-rpath,{hls_path}/lnx64/tools/fpo_v7_1"])
        builder.append_includes(["-L", f"{hls_path}/lnx64/tools/fpo_v7_1", "-lgmp", "-lmpfr"])
        builder.append_includes("-lIp_floating_point_v7_1_bitacc_cmodel")
        builder.set_executable_path(code_gen_dir + "/node_model")
        builder.build_if_changed(code_gen_dir)
        self.set_nodeattr("executable_path", builder.executable_path)

    def npy_to_dynamic_output(self, context: dict[str, np.ndarray]) -> None:
        """Reads the output from an output.npy file generated from cppsim and
        places its content into the context dictionary."""
        node = self.onnx_node
        code_gen_dir = self.get_nodeattr("code_gen_dir_cppsim")
        for o, outp in enumerate(node.output):
            output = np.load("{}/output_{}.npy".format(code_gen_dir, o))
            exp_shape = self.get_normal_output_shape(o)
            context[outp] = output.reshape(exp_shape)

    def cppsim_timeout(self) -> float:
        """Seconds the cppsim executable may run before it counts as stalled: 10
        minutes plus a millisecond per expected cycle, orders of magnitude above
        a C simulation's speed. A kernel that deadlocks inside its layer
        function never returns to the timeout of the free-running template."""
        return 600.0 + 1e-3 * max(self.get_exp_cycles(), 0)

    def exec_precompiled_singlenode_model(self) -> None:
        """Executes precompiled executable."""
        executable_path = self.get_nodeattr("executable_path")
        if executable_path == "":
            raise Exception(
                """
Found no executable for this node, did you run the codegen and
compilation transformations?
            """
            )
        timeout = self.cppsim_timeout()
        try:
            run_tool(
                [executable_path],
                cwd=os.getcwd(),
                timeout=timeout,
                replay=os.path.join(self.get_nodeattr("code_gen_dir_cppsim"), "execute.sh"),
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"{self.onnx_node.name}: cppsim did not finish within {timeout:.0f} s "
                "(deadlock?), killed"
            ) from exc

    def fold_input_for_npy(self, inp_val: np.ndarray, ind: int) -> np.ndarray:
        """Lay an input tensor out into the folded shape written to the npy that
        feeds cppsim/rtlsim. Overridable seam for ops whose npy layout differs
        from the folded shape."""
        return inp_val.reshape(self.get_folded_input_shape(ind))

    def execute_node(self, context: dict[str, np.ndarray], graph: GraphProto) -> None:
        mode = self.get_nodeattr("exec_mode")
        node = self.onnx_node

        if mode == "cppsim":
            code_gen_dir = self.get_nodeattr("code_gen_dir_cppsim")
        elif mode == "rtlsim":
            code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen")
        else:
            raise Exception(
                """Invalid value for attribute exec_mode! Is currently set to: {}
            has to be set to one of the following value ("cppsim", "rtlsim")""".format(
                    mode
                )
            )
        inputs = {}
        for i, inp in enumerate(node.input):
            exp_ishape = tuple(self.get_normal_input_shape(i))
            inp_val = context[inp]
            # Make sure the input has the right container datatype
            if inp_val.dtype not in [np.float32, np.float16]:
                # Issue a warning to make the user aware of this type-cast
                warnings.warn(
                    f"{node.name}: Changing input container datatype from "
                    f"{inp_val.dtype} to {np.float32}"
                )
                # Convert the input to floating point representation as the
                # container datatype
                inp_val = inp_val.astype(np.float32)
            assert inp_val.shape == exp_ishape, "Input shape doesn't match expected shape."
            export_idt = self.get_input_datatype(i)

            reshaped_input = self.fold_input_for_npy(inp_val, i)
            reshaped_input = reshaped_input.copy()
            np.save(os.path.join(code_gen_dir, "input_%s.npy" % i), reshaped_input)
            nbits = self.get_instream_width(i)
            # if the stream is not exposed, it has 0 width and no npy file will be created
            if nbits == 0:
                continue
            rtlsim_inp = npy_to_rtlsim_input(
                "{}/input_{}.npy".format(code_gen_dir, i), export_idt, nbits
            )
            inputs["in%s" % i] = rtlsim_inp

        if mode == "cppsim":
            # execute the precompiled model
            self.exec_precompiled_singlenode_model()
            # load output npy file
            self.npy_to_dynamic_output(context)
            for o, outp in enumerate(node.output):
                exp_oshape = tuple(self.get_normal_output_shape(o))
                assert (
                    context[outp].shape == exp_oshape
                ), "cppsim did not produce expected output shape"
                # binary -> bipolar if needed
                if self.get_output_datatype(o) == DataType["BIPOLAR"]:
                    out = context[outp]
                    out = 2 * out - 1
                    context[outp] = out
        elif mode == "rtlsim":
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
                out_npy_path = "{}/output_{}.npy".format(code_gen_dir, o)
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

    @abstractmethod
    def global_includes(self) -> None:
        """Function to set the global includes for c++ code that has to be generated
        for cppsim or rtlsim, is member function of HLSBackend class but has to
        be filled by every node."""
        pass

    @abstractmethod
    def defines(self, var: str) -> None:
        """Function to set the define commands for c++ code that has to be generated
        for cppsim or rtlsim, is member function of HLSBackend class but has to
        be filled by every node.

        var: makes it possible to reuse the function for different c++ code generation.
        I.e. if set to "ipgen", a node may add synthesis-only defines."""
        pass

    def read_npy_data(self) -> None:
        """Function to generate the commands for reading data from .npy file in c++,
        might need to be overwritten depending on custom op."""
        code_gen_dir = self.get_nodeattr("code_gen_dir_cppsim")
        self.code_gen_dict["$READNPYDATA$"] = []

        for i, inp in enumerate(self.onnx_node.input):
            # if the stream is not exposed, it has 0 width and no npy file will be created
            if not self.get_instream_width(i):
                continue
            dtype = self.get_input_datatype(i)
            npy_type = "half" if hls_datatype_str(dtype) == "half" else "float"
            npy_in = "%s/input_%s.npy" % (code_gen_dir, i)
            self.code_gen_dict["$READNPYDATA$"].append(
                'npy2tensorstream<%s>("%s", in%s_V);' % (npy_type, npy_in, i)
            )

    def strm_decl(self) -> None:
        """Function to generate the commands for the stream declaration in c++,
        is member function of HLSBackend class but might need to be filled
        by node."""
        node = self.onnx_node
        self.code_gen_dict["$STREAMDECLARATIONS$"] = []
        for i, inp in enumerate(node.input):
            if self.get_instream_width(i):
                dtype = self.get_input_datatype(i)
                elem_hls_type = hls_datatype_str(dtype)
                n_elems = self.get_folded_input_shape(i)[-1]
                self.code_gen_dict["$STREAMDECLARATIONS$"].append(
                    'hls::stream<tensor<{},{}>> in{}_V ("in{}_V");'.format(
                        elem_hls_type, n_elems, i, i
                    )
                )
        for o, outp in enumerate(node.output):
            if self.get_outstream_width(o):
                dtype = self.get_output_datatype(o)
                elem_hls_type = hls_datatype_str(dtype)
                n_elems = self.get_folded_output_shape(o)[-1]
                self.code_gen_dict["$STREAMDECLARATIONS$"].append(
                    'hls::stream<tensor<{},{}>> out{}_V ("out{}_V");'.format(
                        elem_hls_type, n_elems, o, o
                    )
                )
                # buffer stream for freerunning timeout template
                self.code_gen_dict["$STREAMDECLARATIONS$"].append(
                    'hls::stream<tensor<{},{}>> strm{} ("strm{}");'.format(
                        elem_hls_type, n_elems, o, o
                    )
                )

    @abstractmethod
    def docompute(self) -> None:
        """Function to generate the commands for the computational part of the
        c++ code, is member function of HLSBackend class but has to be filled
        by every node."""
        pass

    def dataoutstrm(self) -> None:
        """Function to generate the commands for reading out data from c++ and convert
        into npy format, is member function of HLSBackend class might need to be filled
        by node."""
        code_gen_dir = self.get_nodeattr("code_gen_dir_cppsim")
        self.code_gen_dict["$DATAOUTSTREAM$"] = []

        for o, outp in enumerate(self.onnx_node.output):
            dtype = self.get_output_datatype(o)
            elem_hls_type = hls_datatype_str(dtype)
            npy_type = "half" if elem_hls_type == "half" else "float"
            npy_out = "%s/output_%s.npy" % (code_gen_dir, o)
            oshape = self.get_folded_output_shape(o)
            oshape_cpp_str = str(tuple(int(x) for x in oshape)).replace("(", "{").replace(")", "}")

            self.code_gen_dict["$DATAOUTSTREAM$"].append(
                'tensorstream2npy<%s>(strm%s, %s, "%s");' % (npy_type, o, oshape_cpp_str, npy_out)
            )

    def save_as_npy(self) -> None:
        """Function to generate the commands for saving data in .npy file in c++"""
        self.code_gen_dict["$SAVEASCNPY$"] = []

    @abstractmethod
    def blackboxfunction(self) -> None:
        """Function to generate a blackbock function in c++ from which an IP block
        will be generated, is member function of HLSBackend class but has to be filled
        by every node."""
        pass

    def pragmas(self) -> None:
        """Function to generate the pragma commands in c++,
        might need to be overwritten depending on custom op."""
        self.code_gen_dict["$PRAGMAS$"] = ["#pragma HLS INTERFACE axis port=in0_V"]
        self.code_gen_dict["$PRAGMAS$"].append("#pragma HLS INTERFACE axis port=out0_V")
        self.code_gen_dict["$PRAGMAS$"].append("#pragma HLS INTERFACE ap_ctrl_none port=return")
        self.code_gen_dict["$PRAGMAS$"].append("#pragma HLS DATAFLOW disable_start_propagation")

    def kernel_object(
        self,
        cls: str | None,
        name: str,
        args: Sequence[str],
        pragmas: Sequence[str] = (),
        reset: bool = True,
    ) -> list[str]:
        """The lines of a generated top that run the library's kernel object ``name``
        of the class ``cls`` on the streams ``args``: its reset (see reset_line), the
        ``pragmas`` on the object (e.g. a storage binding of one of its members) and
        the call of its ``execute()``. The object itself is declared at namespace
        scope (code_gen_dict["$KERNELOBJECTS$"]), so that its initialization needs no
        guard. ``cls`` None leaves the object to a definition of its own, which
        precedes the top: a kernel with initial memory contents (finn::Thresholding)
        is defined by its generated parameter header with an aggregate initializer,
        which must be spelled out at the definition for Vitis HLS to keep the
        storage binding of the memories. A kernel without state (``reset`` False:
        finn::Move, finn::Dup, the DMA kernels, ...) has no rst and gets no reset.
        ``name`` must not clash with a namespace-scope name of the generated code or
        of the kernel library."""
        if cls is not None:
            self.code_gen_dict.setdefault("$KERNELOBJECTS$", []).append(
                "static %s  %s;" % (cls, name)
            )
        lines = reset_line(name) if reset else []
        lines += pragmas
        lines.append("%s.execute(%s);" % (name, ", ".join(args)))
        return lines

    def threshold_memory_pragmas(self, tmem: int, ram_style: str = "auto") -> list[str]:
        """Return the pragmas for the embedded threshold memory threshs.m_thresholds.

        The array is TA [PE][TMEM][N_THRES] and is read at a dynamic TMEM index.
        Each PE gets its own ROM (dim 1 partitioned), TMEM deep with all N_THRES
        thresholds of a channel packed into one word (dim 3 reshaped), mirroring
        the embedded weight memory. Do not partition dim 3 completely instead:
        Vitis HLS then expands every dynamically indexed access over all
        PE*N_THRES partitions, so instruction count and front-end memory grow
        with (PE*N_THRES)**2 (issue #1214: >40 GB for PE=80, N_THRES=127).

        ram_style selects the memory implementation: "distributed" (LUTRAM),
        "block" (BRAM), "ultra" (URAM, initialized only on Versal) or "auto". HLS
        left to itself maps the wide reshaped words to BRAM even when TMEM is
        tiny, so "auto" binds LUTRAM up to a depth of 64 (one LUT per bit) and
        leaves deeper memories to HLS. A memory of depth 1 is not bound: HLS
        keeps its single word in registers.
        """
        pragmas = [
            "#pragma HLS array_partition variable=threshs.m_thresholds complete dim=1",
            "#pragma HLS array_reshape variable=threshs.m_thresholds complete dim=3",
        ]
        if tmem <= 1:
            return pragmas
        # ram_style values are restricted by the node attribute definitions
        storage = {
            "distributed": ("rom_1p", "lutram"),
            "block": ("rom_1p", "bram"),
            "ultra": ("ram_s2p", "uram"),
            "auto": ("rom_1p", "lutram") if tmem <= 64 else None,
        }[ram_style]
        if storage is not None:
            pragmas.append(
                "#pragma HLS bind_storage variable=threshs.m_thresholds type=%s impl=%s" % storage
            )
        return pragmas

    def get_ap_int_max_w(self) -> int:
        """Return the maximum width of any ap_int used in this module. Used to set the
        AP_INT_MAX_W definition for HLS."""
        instream = self.get_instream_width()
        outstream = self.get_outstream_width()
        ret = max([instream, outstream])
        assert ret <= 8191, "AP_INT_MAX_W=%d is larger than allowed maximum of 8191" % ret
        return ret

    def timeout_value(self) -> None:
        """Set timeout value for HLS functions defined for one clock cycle"""
        self.code_gen_dict["$TIMEOUT_VALUE$"] = ["1000"]

    def timeout_condition(self) -> None:
        """Set timeout condition for HLS functions defined for one clock cycle"""
        self.code_gen_dict["$TIMEOUT_CONDITION$"] = ["out0_V.empty()"]

    def timeout_read_stream(self) -> None:
        """Set reading output stream procedure for HLS functions defined for one clock cycle"""
        self.code_gen_dict["$TIMEOUT_READ_STREAM$"] = ["strm0 << out0_V.read();"]

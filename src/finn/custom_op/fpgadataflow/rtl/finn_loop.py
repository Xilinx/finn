# Copyright (C) 2025, Advanced Micro Devices, Inc.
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
# * Neither the name of Xilinx nor the names of its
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

import copy
import math
import numpy as np
import numpy.typing as npt
import os
import shutil
from collections.abc import Iterable
from onnx import GraphProto, NodeProto
from pathlib import Path
from qonnx.core.datatype import BaseDataType, DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp, is_custom_op
from qonnx.util.basic import get_by_name, qonnx_make_model
from typing import TYPE_CHECKING, Any, cast

import finn.core.onnx_exec as oxe
from finn import resources, xsi
from finn.analysis.fpgadataflow.dataflow_performance import dataflow_performance
from finn.custom_op.fpgadataflow import templates
from finn.custom_op.fpgadataflow.hwcustomop import HWCustomOp
from finn.custom_op.fpgadataflow.rtlbackend import RTLBackend
from finn.transformation.fpgadataflow.annotate_cycles import AnnotateCycles
from finn.util import finnlib
from finn.util.basic import make_build_dir, tcl_list, verilog_sources
from finn.util.create import adjacency_list
from finn.util.data_packing import npy_to_rtlsim_input, rtlsim_output_to_npy
from finn.util.fpgadataflow import get_hw_custom_op
from finn.util.launcher import run_tool
from finn.util.mlo import DMA_DATA_BITS, N_OUTSTANDING_DMAS, mlo_set_select_bits
from finn.util.rtl_wrapper import (
    AxiLite,
    AxiMaster,
    Bits,
    Signal,
    Stream,
    Tie,
    WrapperSpec,
    emit_wrapper,
    file_names,
    render,
)
from finn.util.rtlsim import dat_file_to_numpy_array, mlo_prehook_func_factory

if TYPE_CHECKING:
    from finn.custom_op.fpgadataflow.dotprod import DotProd
    from finn.custom_op.fpgadataflow.thresholding import Thresholding

# loads finn_xsi on first use; raises with xsi.unavailable_reason() if it cannot
finnxsi = xsi


def collect_ip_dirs(model: ModelWrapper, ipstitch_path: str) -> list[str]:
    # collect list of all IP dirs
    ip_dirs = []
    for node in model.graph.node:
        node_inst = getCustomOp(node)
        ip_dir_value = node_inst.get_nodeattr("ip_path")
        assert os.path.isdir(
            ip_dir_value
        ), """The directory that should
        contain the generated ip blocks doesn't exist."""
        ip_dirs += [ip_dir_value]
    ip_dirs += [ipstitch_path + "/ip"]
    return ip_dirs


class FINNLoop(HWCustomOp, RTLBackend):
    """Class that corresponds to the meta/container node FINN loop
    which is a placeholder for a group of fpgadataflow nodes that have been separated
    out into a FINN-ONNX model of its own and are meant to be executed in a loop."""

    def get_nodeattr_types(self) -> dict[str, Any]:
        my_attrs = {
            "body": ("g", True, ""),
            "iteration": ("i", False, 1),
            # FINN input datatype
            "inputDataType": ("s", True, ""),
            # FINN output datatype
            "outputDataType": ("s", True, ""),
            # Path to save per-iteration execution context (cppsim only).
            # If non-empty, each iteration's full context is saved to this path.
            "iteration_context_path": ("s", False, ""),
            # Memory type used to stream this loop's weights when running MLO.
            # "DDR" enables DDR address offset assignment, any other value skips it.
            # Empty means it is resolved from the target board at build
            "mem_type": ("s", False, ""),
        }
        my_attrs.update(HWCustomOp.get_nodeattr_types(self))
        my_attrs.update(RTLBackend.get_nodeattr_types(self))
        return my_attrs

    def get_nodeattr(self, name: str) -> Any:
        """Get a node attribute by name. Data is stored inside the ONNX node's
        AttributeProto container. Attribute must be part of get_nodeattr_types.
        Default value is returned if attribute is not set."""
        try:
            (dtype, req, def_val, allowed_values) = self.get_nodeattr_def(name)
            attr = get_by_name(self.onnx_node.attribute, name)
            if attr is not None:
                # dtype indicates which ONNX Attribute member to use
                # g : graph
                if dtype == "g":
                    ret = attr.__getattribute__(dtype)
                    ret = ModelWrapper(qonnx_make_model(ret))
                    return ret
                else:
                    return super().get_nodeattr(name)
            else:
                if req:
                    raise Exception(
                        """Required attribute %s unspecified in
                    a %s node"""
                        % (name, self.onnx_node.op_type)
                    )
                else:
                    # not set, return default value
                    return def_val
        except KeyError:
            raise AttributeError("Op has no such attribute: " + name)

    def set_nodeattr(
        self,
        name: str,
        value: int | float | str | bool | npt.NDArray | list[str | int | float] | GraphProto | None,
    ) -> None:
        """Set a node attribute by name. Data is stored inside the ONNX node's
        AttributeProto container. Attribute must be part of get_nodeattr_types."""
        try:
            (dtype, req, def_val, allowed_values) = self.get_nodeattr_def(name)
            attr = get_by_name(self.onnx_node.attribute, name)
            if attr is not None:
                # dtype indicates which ONNX Attribute member to use
                # g : graph
                if dtype == "g":
                    attr.g.CopyFrom(value)
                else:
                    super().set_nodeattr(name, value)
            else:
                super().set_nodeattr(name, value)
        except KeyError:
            raise AttributeError("Op has no such attribute: " + name)

    def get_normal_input_shape(self, ind: int = 0) -> tuple[int, ...]:
        loop_body = self.get_nodeattr("body")
        if ind == 0:
            # get first node in loop body and return
            # normal input shape
            node = loop_body.graph.node[0]
            if is_custom_op(node.domain):
                inst = get_hw_custom_op(node)
                ishape = inst.get_normal_input_shape(0)
            else:
                ishape = loop_body.get_tensor_shape(node.input[0])
        else:
            tensor = loop_body.graph.input[ind].name
            # get consumer, assuming the second input is the parameter input
            param_node = loop_body.find_consumer(tensor)
            if is_custom_op(param_node.domain):
                inst = get_hw_custom_op(param_node)
                ishape = inst.get_normal_input_shape(1)
            else:
                ishape = loop_body.get_tensor_shape(tensor)
        return tuple(ishape)

    def get_normal_output_shape(self, ind: int = 0) -> tuple[int, ...]:
        loop_body = self.get_nodeattr("body")
        # get last node in loop body and return
        # normal output shape
        node = loop_body.graph.node[-1]
        if is_custom_op(node.domain):
            inst = get_hw_custom_op(node)
            oshape = inst.get_normal_output_shape(0)
        else:
            oshape = loop_body.get_tensor_shape(node.output[0])
        return tuple(oshape)

    def get_folded_input_shape(self, ind: int = 0) -> tuple[int, ...]:
        loop_body = self.get_nodeattr("body")
        if ind == 0:
            # get first node in loop body and return
            # normal input shape
            node = loop_body.graph.node[0]
            inst = get_hw_custom_op(node)
            ishape = inst.get_folded_input_shape(0)
        else:
            tensor = loop_body.graph.input[ind].name
            # get consumer, assuming the second input is the parameter input
            param_node = loop_body.find_consumer(tensor)
            inst = get_hw_custom_op(param_node)
            ishape = inst.get_folded_input_shape(1)
        return ishape

    def get_folded_output_shape(self, ind: int = 0) -> tuple[int, ...]:
        loop_body = self.get_nodeattr("body")
        # get last node in loop body and return
        # normal output shape
        node = loop_body.graph.node[-1]
        inst = get_hw_custom_op(node)
        return inst.get_folded_output_shape(0)

    def infer_node_datatype(self, model: ModelWrapper) -> None:
        pass

    def get_input_datatype(self, ind: int = 0) -> BaseDataType:
        """Returns FINN DataType of input."""
        if ind == 0:
            idt = DataType[self.get_nodeattr("inputDataType")]
        else:
            loop_body = self.get_nodeattr("body")
            tensor = loop_body.graph.input[ind].name
            # get consumer, assuming the second input is the parameter input
            param_node = loop_body.find_consumer(tensor)
            if is_custom_op(param_node.domain):
                inst = get_hw_custom_op(param_node)
                idt = inst.get_input_datatype(1)
            else:
                idt = loop_body.get_tensor_datatype(tensor)
        return idt

    def get_output_datatype(self, ind: int = 0) -> BaseDataType:
        odt = DataType[self.get_nodeattr("outputDataType")]
        return odt

    def get_instream_width(self, ind: int = 0) -> int:
        loop_body = self.get_nodeattr("body")
        if ind == 0:
            # get first node in loop body and return
            # normal input shape
            node = loop_body.graph.node[0]
            inst = get_hw_custom_op(node)
            iwidth = inst.get_instream_width(0)
        else:
            tensor = loop_body.graph.input[ind].name
            # get consumer, assuming the second input is the parameter input
            param_node = loop_body.find_consumer(tensor)
            inst = get_hw_custom_op(param_node)
            iwidth = inst.get_instream_width(1)
        return iwidth

    def get_exp_cycles(self) -> int:
        loop_body = self.get_nodeattr("body")
        check_if_cycles_annotated = False

        for node in loop_body.graph.node:
            cnode = getCustomOp(node)
            if cnode.get_nodeattr("cycles_estimate"):
                check_if_cycles_annotated = True
                break
        if not check_if_cycles_annotated:
            loop_body = loop_body.transform(AnnotateCycles())

        iteration: int = self.get_nodeattr("iteration")
        perf = loop_body.analysis(dataflow_performance)
        body_latency = perf["critical_path_cycles"]
        # For a single input the iterations run serially: an intermediate frame
        # can only be read back once it has been fully written. body_latency is
        # an overlap-free sum of node cycles, so this is a conservative estimate.
        overhead_between_iter = 40
        return cast(int, body_latency * iteration + overhead_between_iter * (iteration - 1))

    def get_outstream_width(self, ind: int = 0) -> int:
        loop_body = self.get_nodeattr("body")
        # get last node in loop body and return
        # normal output shape
        node = loop_body.graph.node[-1]
        inst = get_hw_custom_op(node)
        return inst.get_outstream_width(0)

    def get_number_output_values(self) -> int:
        loop_body = self.get_nodeattr("body")
        # get last node in loop body and return
        # normal output values
        node = loop_body.graph.node[-1]
        inst = get_hw_custom_op(node)
        # the loop has a single output stream: that of the body's last node
        return cast(int, inst.get_number_output_values())

    def prepare_rtlsim(self, behav: bool | None = False) -> None:
        """Creates a xsi emulation library for the RTL code generated
        for this node, sets the rtlsim_so attribute to its path."""

        vivado_stitch_proj_dir = self.get_nodeattr("code_gen_dir_ipgen")
        all_verilog_srcs = verilog_sources(vivado_stitch_proj_dir)
        top_module_file_name = os.path.basename(os.path.realpath(self.get_nodeattr("ipgen_path")))
        top_module_name = top_module_file_name.strip(".v")
        single_src_dir = make_build_dir("rtlsim_" + top_module_name + "_")
        trace_file = self.get_nodeattr("rtlsim_trace")
        debug = not (trace_file is None or trace_file == "")
        rtlsim_so = finnxsi.compile_sim_obj(
            top_module_name, all_verilog_srcs, single_src_dir, debug, behav
        )
        # save generated lib filename in attribute
        sim_base, sim_rel = rtlsim_so
        self.set_nodeattr("rtlsim_so", sim_base + "/" + sim_rel)

    def derive_token_access_vectors(self, strategy: str) -> None:
        """Characterize with rtlsim over a single frame, and with the MLO prehook,
        whatever the strategy: the loop has no tree model.

        A streaming layer is driven with five frames and the middle two are
        stored. The loop buffers its intermediate feature maps in DDR
        (``intermediate_frames.sv``, N_OUTSTANDING_DMAS outstanding frames), so when simulated
        in isolation against a testbench that offers input as fast as it is
        taken, it accepts every queued frame up front, computes, and then
        drains. That trace has no periodic steady state to sample: the middle
        two periods contain no input transactions at all, and the first two
        contain the whole batch.

        One frame instead measures one loop invocation -- absorb the input
        frame, iterate, emit the output frame -- which is self-consistent and is
        the schedule the loop presents to its neighbours in a graph that paces
        it.
        """
        self.derive_token_access_vectors_using_rtlsim(
            pre_hook=mlo_prehook_func_factory(self.onnx_node), periods_to_simulate=1
        )

    def execute_node(self, context: dict[str, np.ndarray], graph: GraphProto) -> None:
        node = self.onnx_node
        inp_values = context[node.input[0]]
        if self.get_nodeattr("exec_mode") == "rtlsim":
            # prepare input io_dict
            io_dict: dict[str, dict[str, Any]] = {"inputs": {}, "outputs": {}}
            itensor = inp_values.reshape(self.get_folded_input_shape(0))
            idt = self.get_input_datatype(0)
            iwidth = self.get_instream_width(0)
            # pack input for rtlsim
            packed_input = npy_to_rtlsim_input(itensor, idt, iwidth)
            io_dict["inputs"]["in0"] = packed_input
            io_dict["outputs"]["out0"] = []
            mlo_prehook = mlo_prehook_func_factory(self.onnx_node)
            sim = self.get_rtlsim()
            # reset and call rtlsim, including any pre/post hooks
            self.reset_rtlsim(sim)
            mlo_prehook(sim)
            self.rtlsim_multi_io(
                sim,
                io_dict,
            )
            self.close_rtlsim(sim)
            odt = self.get_output_datatype(0)
            o_folded_shape = self.get_folded_output_shape(0)
            owidth = self.get_outstream_width(0)
            packed_output = io_dict["outputs"]["out0"]
            o_folded_tensor = rtlsim_output_to_npy(
                packed_output, None, odt, o_folded_shape, owidth, odt.bitwidth()
            )
            oshape = self.get_normal_output_shape(0)
            result = o_folded_tensor.reshape(oshape)
        else:
            loop_body = self.get_nodeattr("body")
            # for each iteration run execution
            iteration = self.get_nodeattr("iteration")
            iteration_context_path = self.get_nodeattr("iteration_context_path")
            save_iteration_context = (
                iteration_context_path is not None and iteration_context_path != ""
            )
            all_iteration_contexts = {}
            for i_iter in range(iteration):
                # set the right parameters
                input_dict = {}
                for i, inp in enumerate(node.input):
                    if i == 0:
                        input_dict[loop_body.graph.input[i].name] = inp_values
                    else:
                        params = context[node.input[i]]
                        input_dict[loop_body.graph.input[i].name] = params[i_iter]
                outp_dict = oxe.execute_onnx(loop_body, input_dict, return_full_exec_context=True)
                inp_values = outp_dict[loop_body.graph.output[0].name]
                # Save iteration context if enabled
                if save_iteration_context:
                    for tensor_name, tensor_val in outp_dict.items():
                        # Skip empty tensor name (dummy entry for default values)
                        if tensor_name:
                            key = f"iter_{i_iter}_{tensor_name}"
                            all_iteration_contexts[key] = tensor_val
            result = outp_dict[loop_body.graph.output[0].name]
            # Save all iteration contexts to file
            if save_iteration_context:
                np.savez(iteration_context_path, **all_iteration_contexts)
        context[node.output[0]] = np.asarray(result, dtype=np.float32)

    def generate_hdl(self, model: ModelWrapper, fpgapart: str, clk: float) -> None:
        # Generate params as part of IP preparation
        code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen")
        self.generate_hdl_stream_tap()
        self.generate_params(model, code_gen_dir, fpgapart)
        self.generate_wrapper(model, fpgapart, clk)
        # The loop's IP is its block design, built later by ipgen_singlenode_code.
        self.set_nodeattr("ipgen_path", "")
        self.set_nodeattr("ip_path", "")
        self.set_nodeattr("gen_top_module", "")
        self.set_nodeattr("gen_kernel", "")

    def get_verilog_top_module_name(self) -> str:
        return f"{self.onnx_node.name}_loop_cont_wrapper"

    def get_wrapper_spec(
        self, model: ModelWrapper, fpgapart: str, clk: float | None = None
    ) -> WrapperSpec:
        """The loop controller: the core streams at the body's logical widths,
        byte-padded at the pins as the loop and its body declare them; the
        index streams at the width of the stream taps."""
        ilen = self.get_instream_width(0)
        olen = self.get_outstream_width(0)
        idx = self.get_idx_bits()
        has_base_address = get_by_name(self.onnx_node.attribute, "address_offset") is not None
        return WrapperSpec(
            "infra/loop_control_axi",
            {
                "FM_ELEMS": int(np.prod(self.get_normal_input_shape(0))),
                "N_LAYERS": self.get_nodeattr("iteration"),
                "ELEM_BITS": self.get_input_datatype(0).bitwidth(),
                "ILEN_BITS": ilen,
                "OLEN_BITS": olen,
                "IDX_BITS": idx,
                "DATA_BITS": self.dma_data_bits(),
                "N_OUTSTANDING_DMAS": N_OUTSTANDING_DMAS,
                "ADDRESS_OFFSET": Bits(self.get_nodeattr("address_offset"), 64),
                "HAS_BASE_ADDRESS": has_base_address,
            },
            [
                AxiMaster(
                    "m_axi_intermediate_frame",
                    "m_axi_intermediate_frame",
                    64,
                    self.dma_data_bits(),
                    lowercase=True,
                ),
                Stream("m_axis_core_in", "m_axis_core_in", ilen, lowercase=True),
                Stream("m_axis_core_in_fw_idx", "m_axis_core_in_fw_idx", idx, lowercase=True),
                Stream("s_axis_core_out", "s_axis_core_out", olen, lowercase=True),
                Stream("s_axis_core_out_fw_idx", "s_axis_core_out_fw_idx", idx, lowercase=True),
                Stream("in0_V", "s_axis_input", ilen, lowercase=True),
                Stream("out0_V", "m_axis_output", olen, lowercase=True),
                Signal("base_address", "base_address", 64)
                if has_base_address
                else Tie("base_address", 64),
            ],
        )

    def get_idx_bits(self) -> int:
        """Width of the loop's index streams: the iteration index the controller
        forwards through the stream taps, which select each parameter set."""
        return mlo_set_select_bits(self.get_nodeattr("iteration"))

    def get_wrapper_intf_names(self) -> dict[str, list[Any]]:
        return {
            "s_axis": [
                ("s_axis_core_out", self.get_outstream_width_padded(0)),
                ("s_axis_core_out_fw_idx", self.get_idx_bits()),
                ("in0_V", self.get_instream_width_padded(0)),
            ],
            "m_axis": [
                ("m_axis_core_in", self.get_instream_width_padded(0)),
                ("m_axis_core_in_fw_idx", self.get_idx_bits()),
                ("out0_V", self.get_outstream_width_padded(0)),
            ],
        }

    def generate_params(self, model: ModelWrapper, path: str, fpgapart: str | None = None) -> None:
        if get_by_name(self.onnx_node.attribute, "address_offset") is not None:
            spec = WrapperSpec(
                "infra/address_config_axi",
                {"BASE_ADDR_BITS": 64},
                [AxiLite(3), Signal("base_address", "base_address", 64, output=True)],
            )
            wrapper = emit_wrapper(
                self.onnx_node.name + "_address_config_wrapper",
                spec.kernel,
                spec.generics,
                spec.ports,
            )
            for name, text in wrapper.files.items():
                with open(os.path.join(path, name), "w") as f:
                    f.write(text)

        iteration = self.get_nodeattr("iteration")
        loop_node = self.onnx_node
        loop_body = self.get_nodeattr("body")
        # Nodes with multiple parameter inputs (e.g. Requant: scale+bias) are
        # handled once, across all their param inputs, and skipped on later
        # passes of the per-graph-input loop below.
        handled_nodes = set()
        for i, inp in enumerate(loop_node.input[1:]):
            params = model.get_initializer(inp)
            param_dtype = model.get_tensor_datatype(inp)
            assert params.shape[0] == iteration
            # get node that initializer is attached to
            loop_tensor = loop_body.graph.input[i + 1].name
            param_node = loop_body.find_consumer(loop_tensor)
            if param_node.name in handled_nodes:
                continue
            if param_node.op_type == "Requant_rtl":
                self._generate_params_requant(
                    model, path, loop_node, loop_body, param_node, fpgapart
                )
                handled_nodes.add(param_node.name)
                continue
            for iter in range(iteration):
                loop_body.set_initializer(loop_tensor, params[iter])
                loop_body.set_tensor_datatype(loop_tensor, param_dtype)
                inst = get_hw_custom_op(param_node)
                inst.generate_params(loop_body, path)
                param_file = "{}/memblock.dat".format(path)
                new_param_file = "{}/{}_memblock_{}.dat".format(path, param_node.op_type, iter)
                if param_node.op_type.startswith(("DotProd", "Elementwise")):
                    # rename so it doesn't get overwritten
                    shutil.move(param_file, new_param_file)
                elif param_node.op_type.startswith("Thresholding"):
                    # get all generated Thresholding dat files
                    pe = inst.get_nodeattr("PE")
                    param_files = []
                    for stage in range(cast("Thresholding", inst).get_search_stages()):
                        for pe_value in range(pe):
                            param_files.append(
                                path
                                + "/%s_threshs_%s_%s.dat"
                                % (
                                    param_node.name,
                                    pe_value,
                                    stage,
                                )
                            )
                    for param_file in param_files:
                        param_path = Path(param_file)
                        new_param_path = param_path.with_name(
                            param_path.stem + "_i" + str(iter) + param_path.suffix
                        )
                        shutil.move(param_path, new_param_path)
                else:
                    raise Exception

            if param_node.op_type.startswith("DotProd"):
                # Concatenate the per-iteration weights, padding each layer up to the
                # AXI-bus offset (LAYER_OFFS in fetch_weights.sv) so that the DDR
                # image built from this .dat reads layer i from i*LAYER_OFFS. The
                # rtlsim memory model (util/rtlsim.py) and the driver's DDR upload
                # (make_driver.py) consume this file as-is. Written one hex byte per
                # line.
                param_file = "{}/memblock_{}_id_{}.dat".format(path, param_node.op_type, i + 1)
                layer_bytes, layer_offs = cast(
                    "DotProd", getCustomOp(param_node)
                ).get_weight_mem_bytes()
                padded = np.zeros(iteration * layer_offs, dtype=np.uint8)
                for iter in range(iteration):
                    memblock_file = "{}/{}_memblock_{}.dat".format(path, param_node.op_type, iter)
                    layer = dat_file_to_numpy_array(memblock_file)
                    padded[iter * layer_offs : iter * layer_offs + layer_bytes] = layer
                    os.remove(memblock_file)
                with open(param_file, "w") as outfile:
                    outfile.write("\n".join("%02x" % b for b in padded))
                    outfile.write("\n")
            elif param_node.op_type.startswith("Elementwise"):
                # Concatenate the per-iteration .dat files back-to-back into the
                # single memblock the memstream reads (no DDR padding here, unlike
                # the DotProd path above).
                param_file = "{}/memblock_{}_id_{}.dat".format(path, param_node.op_type, i + 1)
                with open(param_file, "w") as outfile:
                    for iter in range(iteration):
                        memblock_file = "{}/{}_memblock_{}.dat".format(
                            path, param_node.op_type, iter
                        )
                        with open(memblock_file, "r") as infile:
                            for line in infile:
                                outfile.write(line)
                        os.remove(memblock_file)
                # Point the ipgen memstream wrapper at the concatenated .dat file
                # (its INIT_FILE generic, in the wrapper's core).
                # Adapted from transformations.fpgadataflow.replace_verilog_relpaths
                param_customop = getCustomOp(param_node)
                ipgen_path = param_customop.get_nodeattr("code_gen_dir_ipgen")
                if ipgen_path is not None and os.path.isdir(ipgen_path):
                    for dname, dirs, files in os.walk(ipgen_path):
                        for fname in files:
                            if fname.endswith("_memstream_wrapper_core.sv"):
                                fpath = os.path.join(dname, fname)
                                with open(fpath, "r") as f:
                                    s = f.read()
                                old = "%s/memblock.dat" % ipgen_path
                                new = "%s/memblock_%s_id_%s.dat" % (
                                    path,
                                    param_node.op_type,
                                    i + 1,
                                )
                                # Match and replace the complete rendered string literal.
                                s = s.replace(render(old), render(new))
                                with open(fpath, "w") as f:
                                    f.write(s)
            elif param_node.op_type.startswith("Thresholding"):
                # concatinate all .dat files together
                pe = inst.get_nodeattr("PE")
                output_data_type = inst.get_nodeattr("outputDataType")
                o_bitwidth = DataType[output_data_type].bitwidth()
                for stage in range(cast("Thresholding", inst).get_search_stages()):
                    for pe_value in range(pe):
                        param_file = path + "/Thresholding_id_%s_threshs_%s_%s.dat" % (
                            i + 1,
                            pe_value,
                            stage,
                        )
                        with open(param_file, "w") as outfile:
                            for iter in range(iteration):
                                iter_file = "{}/{}_threshs_{}_{}_i{}.dat".format(
                                    path, param_node.name, pe_value, stage, iter
                                )
                                with open(iter_file, "r") as infile:
                                    cnt = 0
                                    for line in infile:
                                        if cnt == 0:
                                            hex_len = len(line.strip())
                                        cnt += 1
                                        outfile.write(line)
                                    # is power of 2?
                                    if (cnt & (cnt - 1)) != 0:
                                        # pad with max value
                                        next_pow2 = 2 ** math.ceil(math.log2(cnt))
                                        pad_val = 2**o_bitwidth - 1
                                        for _ in range(next_pow2 - cnt):
                                            # write out as hex of len hex_len
                                            outfile.write(hex(pad_val)[2:].zfill(hex_len) + "\n")
                                os.remove(iter_file)

                # Replace the path for the dat files in the ipgen files (the
                # THRESHOLDS_PATH generic, in the wrapper's core)
                # Adapted from transformations.fpgadataflow.replace_verilog_relpaths
                param_customop = getCustomOp(param_node)
                ipgen_path = param_customop.get_nodeattr("ipgen_path")
                if ipgen_path is not None and os.path.isdir(ipgen_path):
                    for dname, dirs, files in os.walk(ipgen_path):
                        for fname in files:
                            if fname.endswith((".v", ".sv")):
                                fpath = os.path.join(dname, fname)
                                with open(fpath, "r") as f:
                                    s = f.read()
                                old = "./%s_" % param_node.name
                                new = "%s/Thresholding_id_%s_" % (path, i + 1)
                                # Match and replace the complete rendered string literal.
                                s = s.replace(render(old), render(new))
                                with open(fpath, "w") as f:
                                    f.write(s)

    def _generate_params_requant(
        self,
        model: ModelWrapper,
        path: str,
        loop_node: NodeProto,
        loop_body: ModelWrapper,
        param_node: NodeProto,
        fpgapart: str | None,
    ) -> None:
        """Generate per-iteration memstream init files for a Requant_rtl body node.

        Requant has two parameter inputs (scale=input[1], bias=input[2]) whose
        fixed-point decomposition is *coupled*: the bias alignment depends on
        the scale-derived per-channel tap of the SAME iteration. Therefore both
        initializers must be set together for each iteration before calling
        ``generate_params``.

        Each iteration emits a single ``params_memblock.dat`` (unified struct
        packing scale+tap+bias per PE lane); these are renamed per iteration,
        then concatenated (set i at offset i*DEPTH) into
        ``params_memblock_id_{gid}.dat``. The INIT_FILE path of the single
        memstream wrapper (in its core) is rewritten to the concatenated file.
        """
        iteration = self.get_nodeattr("iteration")
        inst = get_hw_custom_op(param_node)

        # Map the Requant's scale/bias tensors to loop-body graph-input ids.
        graph_input_names = [x.name for x in loop_body.graph.input]
        scale_tensor = param_node.input[1]
        bias_tensor = param_node.input[2]
        scale_gid = graph_input_names.index(scale_tensor)

        # Stacked per-iteration params live on the matching FINNLoop inputs
        # (loop_node.input[k] corresponds positionally to graph.input[k]).
        scale_stack = model.get_initializer(loop_node.input[scale_gid])
        bias_gid = graph_input_names.index(bias_tensor)
        bias_stack = model.get_initializer(loop_node.input[bias_gid])
        scale_dtype = model.get_tensor_datatype(loop_node.input[scale_gid])
        bias_dtype = model.get_tensor_datatype(loop_node.input[bias_gid])
        assert scale_stack.shape[0] == iteration
        assert bias_stack.shape[0] == iteration

        for iter in range(iteration):
            # Set BOTH initializers for this iteration (coupled decomposition).
            loop_body.set_initializer(scale_tensor, scale_stack[iter])
            loop_body.set_tensor_datatype(scale_tensor, scale_dtype)
            loop_body.set_initializer(bias_tensor, bias_stack[iter])
            loop_body.set_tensor_datatype(bias_tensor, bias_dtype)
            inst.generate_params(loop_body, path, fpgapart)
            src = "{}/params_memblock.dat".format(path)
            dst = "{}/params_memblock_{}.dat".format(path, iter)
            shutil.move(src, dst)

        # Concatenate per-iteration files into one memblock for the param stream.
        # Use scale_gid as the canonical graph-input id for the unified stream.
        concat_file = "{}/params_memblock_id_{}.dat".format(path, scale_gid)
        with open(concat_file, "w") as outfile:
            for iter in range(iteration):
                memblock_file = "{}/params_memblock_{}.dat".format(path, iter)
                with open(memblock_file, "r") as infile:
                    for line in infile:
                        outfile.write(line)
                os.remove(memblock_file)

        # Rewrite the INIT_FILE path in the memstream wrapper's core (Elementwise-style).
        ipgen_path = inst.get_nodeattr("code_gen_dir_ipgen")
        if ipgen_path is not None and os.path.isdir(ipgen_path):
            for dname, dirs, files in os.walk(ipgen_path):
                for fname in files:
                    if fname.endswith("_params_memstream_wrapper_core.sv"):
                        fpath = os.path.join(dname, fname)
                        with open(fpath, "r") as f:
                            s = f.read()
                        old = os.path.join(ipgen_path, "params_memblock.dat")
                        # Match and replace the complete rendered string literal.
                        s = s.replace(render(old), render(concat_file))
                        with open(fpath, "w") as f:
                            f.write(s)

    def generate_hdl_stream_tap(self) -> None:
        """Helper function to generate verilog code for stream tap components."""
        code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen")
        loop_body = self.get_nodeattr("body")
        graph_inputs = [x.name for x in loop_body.graph.input]
        data_width = self.get_idx_bits()
        for node in loop_body.graph.node:
            node_inst = get_hw_custom_op(node)
            if node_inst.get_nodeattr("mlo_max_iter"):
                # calculate TAP_REP
                # for Thresholds this value is fm size / pe
                # for all other param nodes it is 1
                tap_rep = 1
                if node.op_type == "Thresholding_rtl":
                    tap_rep = np.prod(node_inst.get_folded_input_shape(0)[:-1])
                elif node.op_type.startswith("Elementwise") and hasattr(
                    node_inst, "calc_wmem_reps"
                ):
                    tap_rep = node_inst.calc_wmem_reps()
                elif node.op_type == "Requant_rtl":
                    # The decoupled Requant core consumes one packed param word
                    # per input beat, cycling through CF stored words (memstream
                    # DEPTH=CF). The set index must be replayed once per spatial
                    # position to re-stream the CF-word block.
                    # folded_input_shape is [*numInputVectors, CF, PE].
                    tap_rep = int(np.prod(node_inst.get_folded_input_shape(0)[:-2]))
                # Emit one stream tap per parameter graph-input of this node.
                # Single-param ops (DotProd/Thresholding/Elementwise) yield one
                # tap. Requant packs scale+bias into a single unified memstream
                # driven by the tap for input[1]; input[2] (bias) is internal
                # to the struct and does not get its own tap.
                param_inputs = node.input[1:]
                if node.op_type == "Requant_rtl":
                    param_inputs = node.input[1:2]
                for pinp in param_inputs:
                    if pinp not in graph_inputs:
                        continue
                    stname = "IN_%s" % graph_inputs.index(pinp)
                    spec = WrapperSpec(
                        "infra/stream_tap_axi",
                        {"DATA_WIDTH": data_width, "TAP_REP": int(tap_rep)},
                        [
                            Stream("s_axis_0", "s_axis_input", data_width),
                            Stream("m_axis_0", "m_axis_output", data_width),
                            Stream("m_axis_1", "m_axis_tap", data_width),
                        ],
                    )
                    wrapper = emit_wrapper(
                        f"{self.onnx_node.name}_{stname}_stream_tap_wrapper",
                        spec.kernel,
                        spec.generics,
                        spec.ports,
                    )
                    for name, text in wrapper.files.items():
                        with open(os.path.join(code_gen_dir, name), "w") as f:
                            f.write(text)

    def ipgen_singlenode_code(self, fpgapart: str | None = None) -> None:
        """Build the FINNLoop IP: loop shell, stream taps and the stitched body."""
        self._ipgen_loop_bd(fpgapart, parallel=False)

    def ipgen_parallel_sim_code(self, fpgapart: str | None = None) -> str:
        """Build the standalone "stream tap + body" IP of the parallel MLO rtlsim
        (finn.util.rtlsim.run_parallel_mlo_rtlsim): no loop shell and no
        intermediate frames; the body is driven directly through in0_V/out0_V,
        the iteration index through idx_V (replayed by the taps) and fw_idx_V.
        Leaves the node attributes untouched.

        Returns:
            Path of the generated Verilog wrapper
        """
        return self._ipgen_loop_bd(fpgapart, parallel=True)

    def _ipgen_loop_bd(self, fpgapart: str | None, parallel: bool) -> str:
        """Block-design generation shared by the loop IP and the parallel
        simulation IP (see ipgen_singlenode_code, ipgen_parallel_sim_code)."""
        assert fpgapart is not None, f"{self.onnx_node.name}: IP generation needs fpgapart"
        prjname = "MakeParallelIP" if parallel else "MakeLoopIP"
        block_name = self.onnx_node.name + ("_parallel" if parallel else "")
        vivado_stitch_proj_dir = self.get_nodeattr("code_gen_dir_ipgen")
        if parallel:
            vivado_stitch_proj_dir = vivado_stitch_proj_dir + "/parallel"
            os.makedirs(vivado_stitch_proj_dir, exist_ok=True)

        cmd = []

        # add all the generated IP dirs to ip_repo_paths
        ip_dirs = ["list"]
        loop_model = self.get_nodeattr("body")
        for node in loop_model.graph.node:
            node_inst = getCustomOp(node)
            ip_dir_value = node_inst.get_nodeattr("ip_path")
            assert os.path.isdir(ip_dir_value), "IP generation directory doesn't exist."
            ip_dirs += [ip_dir_value]
        ip_dirs_str = " ".join(ip_dirs)
        cmd.append("set_property ip_repo_paths [%s] [current_project]" % ip_dirs_str)
        cmd.append("update_ip_catalog")

        # create and instantiate FINNLoop node overarching block design
        cmd.append("create_bd_design %s_bd_design" % block_name)
        cmd.append("create_bd_cell -type hier %s" % block_name)
        node_intf = self.get_verilog_top_module_intf_names()
        clk_name = node_intf["clk"][0]
        rst_name = node_intf["rst"][0]
        clk2x_name = node_intf.get("clk2x", [None])[0]
        # clock and reset
        cmd.append("create_bd_pin -dir I -type clk /%s/%s" % (block_name, clk_name))
        cmd.append("create_bd_pin -dir I -type rst /%s/%s" % (block_name, rst_name))
        if clk2x_name is not None:
            cmd.append("create_bd_pin -dir I -type clk /%s/%s" % (block_name, clk2x_name))
        # interfaces
        if parallel:
            # standalone stream-tap + body IP: a single activation in/out, an
            # iteration-index in (idx_V, replayed by the taps) and the forwarded
            # index out (fw_idx_V), plus the body weight AXI-MM interfaces.
            loop_body_intf_names = eval(
                self.get_nodeattr("body").get_metadata_prop("vivado_stitch_ifnames")
            )
            for pin_name, pin_mode in [
                ("in0_V", "Slave"),
                ("idx_V", "Slave"),
                ("fw_idx_V", "Master"),
                ("out0_V", "Master"),
            ]:
                cmd.append(
                    "create_bd_intf_pin -mode %s "
                    "-vlnv xilinx.com:interface:axis_rtl:1.0 /%s/%s"
                    % (pin_mode, block_name, pin_name)
                )
            for intf in loop_body_intf_names["aximm"]:
                cmd.append(
                    "create_bd_intf_pin -mode Master "
                    "-vlnv xilinx.com:interface:aximm_rtl:1.0 /%s/%s" % (block_name, intf[0])
                )
        else:
            m_axis_intfs = node_intf["m_axis"]
            s_axis_intfs = node_intf["s_axis"]
            mm_intfs = node_intf["aximm"]
            for intf in m_axis_intfs:
                cmd.append(
                    "create_bd_intf_pin -mode Master "
                    "-vlnv xilinx.com:interface:axis_rtl:1.0 /%s/%s" % (block_name, intf[0])
                )
            for intf in s_axis_intfs:
                cmd.append(
                    "create_bd_intf_pin -mode Slave "
                    "-vlnv xilinx.com:interface:axis_rtl:1.0 /%s/%s" % (block_name, intf[0])
                )
            for intf in mm_intfs:
                cmd.append(
                    "create_bd_intf_pin -mode Master "
                    "-vlnv xilinx.com:interface:aximm_rtl:1.0 /%s/%s" % (block_name, intf[0])
                )

        if not parallel:
            # instantiate loop shell
            loop_shell_name = f"{self.onnx_node.name}/{self.onnx_node.name}_loop_cont_wrapper"
            cmd.append(
                f"""create_bd_cell -type module -reference \
                {self.onnx_node.name}_loop_cont_wrapper {loop_shell_name}"""
            )
            # connect loop shell to clk and reset
            cmd.append(
                "connect_bd_net [get_bd_pins %s/%s] [get_bd_pins %s/%s]"
                % (block_name, rst_name, loop_shell_name, rst_name)
            )
            cmd.append(
                "connect_bd_net [get_bd_pins %s/%s] [get_bd_pins %s/%s]"
                % (block_name, clk_name, loop_shell_name, clk_name)
            )
            # "externalize" some of the loop shell signals
            ext_intf_signals = ["in0_V", "out0_V", "m_axi_intermediate_frame"]
            for sig in ext_intf_signals:
                cmd.append(
                    "connect_bd_intf_net [get_bd_intf_pins %s/%s] [get_bd_intf_pins %s/%s]"
                    % (block_name, sig, loop_shell_name, sig)
                )

        # stream tap graph generation
        loop_body = self.get_nodeattr("body")
        code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen")
        # create a hierarchy for this layer, with the same port names
        stg_intf = {}
        stg_intf["clk"] = self.get_verilog_top_module_intf_names()["clk"]
        stg_intf["rst"] = self.get_verilog_top_module_intf_names()["rst"]
        bd_name = f"{block_name}/stream_tap_graph"
        cmd.append("create_bd_cell -type hier %s" % bd_name)
        # clock and reset
        cmd.append("create_bd_pin -dir I -type clk /%s/%s" % (bd_name, clk_name))
        cmd.append("create_bd_pin -dir I -type rst /%s/%s" % (bd_name, rst_name))
        # streams
        cmd.append(
            "create_bd_intf_pin -mode Master "
            "-vlnv xilinx.com:interface:axis_rtl:1.0 /%s/m_axis_0" % bd_name
        )
        if not parallel:
            # forwarded-index master goes to the loop shell
            cmd.append(
                "connect_bd_intf_net [get_bd_intf_pins %s/m_axis_0] "
                "[get_bd_intf_pins %s/s_axis_core_out_fw_idx]" % (bd_name, loop_shell_name)
            )

        cmd.append(
            "create_bd_intf_pin -mode Slave "
            "-vlnv xilinx.com:interface:axis_rtl:1.0 /%s/s_axis_0" % bd_name
        )
        # One tap per parameter graph-input, mirroring generate_hdl_stream_tap():
        # Requant packs scale (input[1]) and bias (input[2]) into one memstream
        # driven by the scale tap, so the bias gets no tap of its own.
        taps = []
        node_to_taps: dict[str, list[int]] = {}
        for gid, inp in enumerate(loop_body.graph.input[1:], start=1):
            consumer = loop_body.find_consumer(inp.name)
            if consumer.op_type == "Requant_rtl" and inp.name in consumer.input[2:]:
                continue
            taps.append((gid, "IN_%d_stream_tap_wrapper" % gid, consumer.name))
            node_to_taps.setdefault(consumer.name, []).append(gid)
        # number the master ports densely, to match the loop body IP's s_axis_1..N
        for pid, _ in enumerate(taps, start=1):
            cmd.append(
                "create_bd_intf_pin -mode Master "
                "-vlnv xilinx.com:interface:axis_rtl:1.0 /%s/m_axis_%d" % (bd_name, pid)
            )
        # Read each generated tap and its core, plus the library's sources.
        file_suffix = "_stream_tap_wrapper.v"
        st_verilog_files = []
        for fname in os.listdir(code_gen_dir):
            if fname.startswith(self.onnx_node.name + "_") and fname.endswith(file_suffix):
                st_verilog_files.extend(
                    [
                        os.path.join(code_gen_dir, fname[:-2] + "_core.sv"),
                        os.path.join(code_gen_dir, fname),
                    ]
                )
        sourcefiles = st_verilog_files + finnlib.rtl_files("infra/stream_tap_axi")
        for f in sourcefiles:
            cmd += ["add_files -norecurse %s" % tcl_list(f)]

        adj_list = adjacency_list(
            loop_body,
            lambda node: (
                node.op_type == "Thresholding_rtl"
                and any(attr.name == "mlo_max_iter" and attr.i > 0 for attr in node.attribute)
            )
            or (
                node.op_type in ("DotProd_rtl",)
                and any(attr.name == "mlo_max_iter" and attr.i > 0 for attr in node.attribute)
            )
            or (
                node.op_type.startswith("Elementwise")
                and any(attr.name == "mlo_max_iter" and attr.i > 0 for attr in node.attribute)
            )
            or (
                node.op_type == "Requant_rtl"
                and any(attr.name == "mlo_max_iter" and attr.i > 0 for attr in node.attribute)
            ),
        )

        def node_entry(node_name: str) -> str:
            # Entry tap (lowest gid) of a node: where the set index enters the
            # node's param taps. A multi-param node chains its taps internally
            # (below), so the index flows in here and out of node_exit.
            return "IN_%d_stream_tap_wrapper" % min(node_to_taps[node_name])

        def node_exit(node_name: str) -> str:
            # Exit tap (highest gid) of a node: forwards the set index onward to
            # the next node in the chain. For a single-param node entry == exit.
            return "IN_%d_stream_tap_wrapper" % max(node_to_taps[node_name])

        def dst_entry_taps(dsts: Iterable[str]) -> list[str]:
            # One entry tap per destination node. Intra-node params (e.g. Requant
            # scale+bias) are chained in series internally, so a multi-param node
            # contributes exactly one sink here -- fork duplication only applies
            # across distinct destination nodes (branching dataflow).
            return [node_entry(d) for d in dsts]

        # instantiate all stream taps and connect their clk and rst
        for pid, (_gid, tap_name, _consumer) in enumerate(taps, start=1):
            cmd.append(
                "create_bd_cell -type hier -reference %s_%s /%s/%s"
                % (self.onnx_node.name, tap_name, bd_name, tap_name)
            )
            # connect
            cmd.append(
                "connect_bd_net [get_bd_pins %s/%s] [get_bd_pins %s/%s/ap_clk]"
                % (bd_name, clk_name, bd_name, tap_name)
            )
            cmd.append(
                "connect_bd_net [get_bd_pins %s/%s] [get_bd_pins %s/%s/ap_rst_n]"
                % (bd_name, rst_name, bd_name, tap_name)
            )
            cmd.append(
                "connect_bd_intf_net [get_bd_intf_pins %s/m_axis_%s] "
                "[get_bd_intf_pins %s/%s/m_axis_1]" % (bd_name, pid, bd_name, tap_name)
            )

        # Chain a multi-param node's taps in series (e.g. Requant scale -> bias):
        # each tap taps off its own m_axis_1 to its memstream and forwards the
        # set index on m_axis_0 to the next param tap. This keeps every tap's
        # forward output consumed (the stream_tap stalls if m_axis_0/ordy is left
        # dangling) while still delivering the same index to all param memstreams.
        for consumer_name, gids in node_to_taps.items():
            ordered = sorted(gids)
            for a, b in zip(ordered[:-1], ordered[1:]):
                cmd.append(
                    "connect_bd_intf_net "
                    "[get_bd_intf_pins %s/IN_%d_stream_tap_wrapper/m_axis_0] "
                    "[get_bd_intf_pins %s/IN_%d_stream_tap_wrapper/s_axis_0]"
                    % (bd_name, a, bd_name, b)
                )

        # prune adj_list to remove join duplicates
        pruned_adj_list = copy.deepcopy(adj_list)

        for key in adj_list:
            if key.startswith("__INPUT") and "INPUT0" not in key:
                del pruned_adj_list[key]
            if "__OUTPUT0__" in adj_list[key] and len(adj_list[key]) > 1:
                pruned_adj_list[key].remove("__OUTPUT0__")

        inverted_adj_list = {
            tuple(v): k for k, v in pruned_adj_list.items()
        }  # exchange keys, values
        pruned_adj_list = {v: list(k) for k, v in inverted_adj_list.items()}

        # look for double edges,
        # e.g. input connected to node_x and intermediate node connected to node_x

        pruned_adj_list_copy = copy.deepcopy(pruned_adj_list)

        for key0, value0 in pruned_adj_list_copy.items():
            for key1, value1 in pruned_adj_list_copy.items():
                for val in value1:
                    if val in value0 and key0 != key1:
                        # check which src is in the topological order last
                        # key0
                        node0 = loop_body.get_node_from_name(key0)
                        id0 = (
                            loop_body.get_node_index(node0)
                            if loop_body.get_node_index(node0) is not None
                            else -1
                        )
                        # key1
                        node1 = loop_body.get_node_from_name(key1)
                        id1 = (
                            loop_body.get_node_index(node1)
                            if loop_body.get_node_index(node1) is not None
                            else -1
                        )
                        # if node0 is earlier in the graph remove val from list
                        if id0 < id1:
                            pruned_adj_list[key0].remove(val)

        # filter pruned_adj_list in case some of the values are now empty lists
        pruned_adj_list = {key: value for key, value in pruned_adj_list.items() if value != []}

        # create stg
        for src, dsts in pruned_adj_list.items():
            if all(x.startswith("__OUTPUT") for x in dsts):
                continue
            if "__INPUT0__" in src:
                src_inst_name = bd_name
                src_intf_name = "s_axis_0"
            else:
                # A multi-param node forwards the set index from its exit (last)
                # tap; its internal params were already chained in series above.
                src_inst_name = bd_name + "/" + node_exit(src)
                src_intf_name = "m_axis_0"

            # One sink per destination node (its entry tap). A multi-param node
            # is a single sink here -- fork duplication is only for branching to
            # distinct downstream nodes.
            sink_taps = dst_entry_taps(dsts)
            dst_intf_name = "s_axis_0"
            if len(sink_taps) == 1:
                dst_inst_name = sink_taps[0]
                cmd.append(
                    "connect_bd_intf_net [get_bd_intf_pins %s/%s] "
                    "[get_bd_intf_pins %s/%s/%s]"
                    % (
                        src_inst_name,
                        src_intf_name,
                        bd_name,
                        dst_inst_name,
                        dst_intf_name,
                    )
                )
            # if node is a fork connect data signals directly
            # and insert AND logic for rdy and vld signals
            elif len(sink_taps) > 1:
                if "__INPUT0__" in src:
                    cmd.append(
                        "create_bd_cell -type ip "
                        "-vlnv xilinx.com:ip:axis_broadcaster:1.1 %s/axi_broadcaster_0"
                        % (src_inst_name)
                    )
                    cmd.append(
                        "set_property CONFIG.NUM_MI {%d} [get_bd_cells %s/axi_broadcaster_0]"
                        % (len(sink_taps), src_inst_name)
                    )
                    # connect component to clk, rst and input
                    cmd.append(
                        "connect_bd_net "
                        "[get_bd_pins %s/axi_broadcaster_0/aresetn] [get_bd_pins %s/%s]"
                        % (src_inst_name, bd_name, rst_name)
                    )
                    cmd.append(
                        "connect_bd_net "
                        "[get_bd_pins %s/axi_broadcaster_0/aclk] [get_bd_pins %s/%s]"
                        % (src_inst_name, bd_name, clk_name)
                    )
                    cmd.append(
                        "connect_bd_intf_net "
                        "[get_bd_intf_pins %s/s_axis_0] "
                        "[get_bd_intf_pins %s/axi_broadcaster_0/S_AXIS]"
                        % (src_inst_name, src_inst_name)
                    )
                    for id, dst_inst_name in enumerate(sink_taps):
                        cmd.append(
                            "connect_bd_intf_net "
                            "[get_bd_intf_pins %s/axi_broadcaster_0/M0%s_AXIS] "
                            "[get_bd_intf_pins %s/%s/%s]"
                            % (src_inst_name, id, src_inst_name, dst_inst_name, dst_intf_name)
                        )
                else:
                    for id, dst_inst_name in enumerate(sink_taps):
                        cmd.append(
                            "connect_bd_net "
                            "[get_bd_pins %s/%s_TDATA] [get_bd_pins %s/%s/%s_TDATA]"
                            % (
                                src_inst_name,
                                src_intf_name,
                                bd_name,
                                dst_inst_name,
                                dst_intf_name,
                            )
                        )
                        cmd.append(
                            "create_bd_cell -type ip "
                            "-vlnv xilinx.com:ip:util_vector_logic:2.0 %s_util_vector_logic_%d"
                            % (src_inst_name, id)
                        )
                        cmd.append(
                            "set_property CONFIG.C_SIZE {1} [get_bd_cells %s_util_vector_logic_%d]"
                            % (src_inst_name, id)
                        )
                        if id == 0:
                            cmd.append(
                                "connect_bd_net "
                                "[get_bd_pins %s/%s_TVALID] "
                                "[get_bd_pins %s_util_vector_logic_%d/Op1]"
                                % (
                                    src_inst_name,
                                    src_intf_name,
                                    src_inst_name,
                                    id,
                                )
                            )
                        elif id < len(sink_taps):
                            cmd.append(
                                "connect_bd_net "
                                "[get_bd_pins %s_util_vector_logic_%d/Res] "
                                "[get_bd_pins %s_util_vector_logic_%d/Op1]"
                                % (src_inst_name, id - 1, src_inst_name, id)
                            )

                        cmd.append(
                            "connect_bd_net "
                            "[get_bd_pins %s/%s/%s_TREADY] "
                            "[get_bd_pins %s_util_vector_logic_%d/Op2]"
                            % (bd_name, dst_inst_name, dst_intf_name, src_inst_name, id)
                        )

                    cmd.append(
                        "connect_bd_net "
                        "[get_bd_pins %s_util_vector_logic_%d/Res] [get_bd_pins %s/%s_TREADY]"
                        % (
                            src_inst_name,
                            len(sink_taps) - 1,
                            src_inst_name,
                            src_intf_name,
                        )
                    )
                    for dst_inst_name in sink_taps:
                        dst_intf_name = "s_axis_0"
                        cmd.append(
                            "connect_bd_net "
                            "[get_bd_pins %s_util_vector_logic_%d/Res] "
                            "[get_bd_pins %s/%s/%s_TVALID]"
                            % (
                                src_inst_name,
                                len(sink_taps) - 1,
                                bd_name,
                                dst_inst_name,
                                dst_intf_name,
                            )
                        )
        # connect output of stream tap graph
        last_nodes = [
            key
            for key, value in adj_list.items()
            if all(x.startswith("__OUTPUT0__") for x in value)
        ]
        cmd.append(
            "connect_bd_intf_net [get_bd_intf_pins %s/m_axis_0] "
            "[get_bd_intf_pins %s/%s/m_axis_0]" % (bd_name, bd_name, node_exit(last_nodes[0]))
        )

        # connect stream tap graph to clk and reset
        cmd.append(
            "connect_bd_net [get_bd_pins %s/%s] [get_bd_pins %s/%s]"
            % (block_name, rst_name, bd_name, rst_name)
        )
        cmd.append(
            "connect_bd_net [get_bd_pins %s/%s] [get_bd_pins %s/%s]"
            % (block_name, clk_name, bd_name, clk_name)
        )

        loop_body_ipstitch_path = loop_body.get_metadata_prop("vivado_stitch_proj")
        loop_body_vlnv = loop_body.get_metadata_prop("vivado_stitch_vlnv")
        loop_body_intf_names = eval(loop_body.get_metadata_prop("vivado_stitch_ifnames"))
        ip_dirs = ["list"]
        ip_dirs += collect_ip_dirs(loop_body, loop_body_ipstitch_path)
        ip_dirs_str = "[%s]" % (" ".join(ip_dirs))
        cmd.append(
            "set_property ip_repo_paths "
            "[concat [get_property ip_repo_paths [current_project]] %s] "
            "[current_project]" % ip_dirs_str
        )
        cmd.append("update_ip_catalog -rebuild -scan_changes")
        finn_ip_name = f"{block_name}/finn_design_mlo"
        cmd.append("create_bd_cell -type ip -vlnv %s %s" % (loop_body_vlnv, finn_ip_name))
        # connect finn ip to clk and reset
        cmd.append(
            "connect_bd_net [get_bd_pins %s/%s] [get_bd_pins %s/%s]"
            % (block_name, rst_name, finn_ip_name, rst_name)
        )
        cmd.append(
            "connect_bd_net [get_bd_pins %s/%s] [get_bd_pins %s/%s]"
            % (block_name, clk_name, finn_ip_name, clk_name)
        )
        if clk2x_name is not None:
            loop_body_clk2x_name = loop_body_intf_names["clk2x"][0]
            cmd.append(
                "connect_bd_net [get_bd_pins %s/%s] [get_bd_pins %s/%s]"
                % (block_name, clk2x_name, finn_ip_name, loop_body_clk2x_name)
            )
        # Expose the loop body's sim_finish control to the top of the FINNLoop IP.
        # The body's stitched IP carries a sim_ctrl (inserted by CreateStitchedIP)
        # whose sim_finish input triggers $finish. Asserting it during rtlsim runs
        # the SystemVerilog final blocks that flush and close the fifo_gauge log
        # files; without this the gauge logs are left unflushed/empty during
        # characterization-based FIFO sizing.
        cmd.append("create_bd_pin -dir I /%s/sim_finish" % block_name)
        cmd.append(
            "connect_bd_net [get_bd_pins %s/sim_finish] [get_bd_pins %s/sim_finish]"
            % (block_name, finn_ip_name)
        )

        if not parallel and get_by_name(self.onnx_node.attribute, "address_offset") is not None:
            ac_module_name = self.onnx_node.name + "_address_config_wrapper"
            ac_inst_name = f"{self.onnx_node.name}/address_config"
            for f in finnlib.rtl_files("infra/address_config_axi") + [
                os.path.join(code_gen_dir, name) for name in file_names(ac_module_name)
            ]:
                cmd.append("add_files -norecurse %s" % tcl_list(f))
            cmd.append(
                "create_bd_cell -type module -reference %s %s" % (ac_module_name, ac_inst_name)
            )
            cmd.append(
                "connect_bd_net [get_bd_pins %s/%s] [get_bd_pins %s/%s]"
                % (self.onnx_node.name, rst_name, ac_inst_name, rst_name)
            )
            cmd.append(
                "connect_bd_net [get_bd_pins %s/%s] [get_bd_pins %s/%s]"
                % (self.onnx_node.name, clk_name, ac_inst_name, clk_name)
            )
            cmd.append(
                "connect_bd_net [get_bd_pins %s/base_address] [get_bd_pins %s/base_address]"
                % (ac_inst_name, finn_ip_name)
            )
            cmd.append(
                "connect_bd_net [get_bd_pins %s/base_address] [get_bd_pins %s/base_address]"
                % (ac_inst_name, loop_shell_name)
            )
            cmd.append(
                "create_bd_intf_pin -mode Slave "
                "-vlnv xilinx.com:interface:aximm_rtl:1.0 /%s/s_axilite" % self.onnx_node.name
            )
            cmd.append(
                "connect_bd_intf_net [get_bd_intf_pins %s/s_axilite] "
                "[get_bd_intf_pins %s/s_axilite]" % (self.onnx_node.name, ac_inst_name)
            )

        # "externalize" some of the loop shell signals
        ext_signals = loop_body_intf_names["aximm"]
        for sig in ext_signals:
            cmd.append(
                "connect_bd_intf_net [get_bd_intf_pins %s/%s] [get_bd_intf_pins %s/%s]"
                % (block_name, sig[0], finn_ip_name, sig[0])
            )
        # connect components with each other
        # stream tap with finn ip
        connect_signals = loop_body_intf_names["s_axis"]
        assert len(taps) == len(connect_signals) - 1, "stream tap / loop body param mismatch"
        for id, sig in enumerate(connect_signals[:-1]):
            cmd.append(
                "connect_bd_intf_net "
                "[get_bd_intf_pins %s/m_axis_%d] [get_bd_intf_pins %s/s_axis_%d]"
                % (bd_name, id + 1, finn_ip_name, id + 1)
            )
        if not parallel:
            # connect stream tap with loop wrapper
            cmd.append(
                "connect_bd_intf_net "
                "[get_bd_intf_pins %s/s_axis_0] [get_bd_intf_pins %s/m_axis_core_in_fw_idx]"
                % (bd_name, loop_shell_name)
            )
            # connect loop wrapper with finn ip
            cmd.append(
                "connect_bd_intf_net "
                "[get_bd_intf_pins %s/m_axis_core_in] [get_bd_intf_pins %s/s_axis_0]"
                % (loop_shell_name, finn_ip_name)
            )
            cmd.append(
                "connect_bd_intf_net "
                "[get_bd_intf_pins %s/m_axis_0] [get_bd_intf_pins %s/s_axis_core_out]"
                % (finn_ip_name, loop_shell_name)
            )
        else:
            # standalone wiring: feed the idx stream into the tap graph, expose the
            # forwarded index, and drive the body directly with the activation in/out
            cmd.append(
                "connect_bd_intf_net "
                "[get_bd_intf_pins %s/idx_V] [get_bd_intf_pins %s/s_axis_0]" % (block_name, bd_name)
            )
            cmd.append(
                "connect_bd_intf_net "
                "[get_bd_intf_pins %s/m_axis_0] [get_bd_intf_pins %s/fw_idx_V]"
                % (bd_name, block_name)
            )
            cmd.append(
                "connect_bd_intf_net "
                "[get_bd_intf_pins %s/in0_V] [get_bd_intf_pins %s/s_axis_0]"
                % (block_name, finn_ip_name)
            )
            cmd.append(
                "connect_bd_intf_net "
                "[get_bd_intf_pins %s/m_axis_0] [get_bd_intf_pins %s/out0_V]"
                % (finn_ip_name, block_name)
            )
        cmd.append("make_bd_pins_external  [get_bd_cells %s]" % block_name)
        cmd.append("make_bd_intf_pins_external  [get_bd_cells %s]" % block_name)
        cmd.append("set_property name in0_V [get_bd_intf_ports in0_V_0]")
        cmd.append("set_property name ap_clk [get_bd_ports ap_clk_0]")
        cmd.append("set_property name ap_rst_n [get_bd_ports ap_rst_n_0]")
        if clk2x_name is not None:
            cmd.append("set_property name %s [get_bd_ports %s_0]" % (clk2x_name, clk2x_name))
        cmd.append("set_property name out0_V [get_bd_intf_ports out0_V_0]")
        cmd.append("set_property name sim_finish [get_bd_ports sim_finish_0]")
        if parallel:
            cmd.append("set_property name idx_V [get_bd_intf_ports idx_V_0]")
            cmd.append("set_property name fw_idx_V [get_bd_intf_ports fw_idx_V_0]")
        else:
            cmd.append(
                "set_property name m_axi_intermediate_frame "
                "[get_bd_intf_ports m_axi_intermediate_frame_0]"
            )
            if get_by_name(self.onnx_node.attribute, "address_offset") is not None:
                cmd.append("set_property name s_axilite [get_bd_intf_ports s_axilite_0]")
        # set property name for aximm interfaces
        ext_signals = loop_body_intf_names["aximm"]
        for sig in ext_signals:
            cmd.append(f"set_property name {sig[0]} [get_bd_intf_ports {sig[0]}_0]")
        cmd.append("save_bd_design")
        # cmd.append("validate_bd_design")
        # cmd.append("save_bd_design")
        # create wrapper hdl (for rtlsim later on)
        bd_base = "%s/%s.srcs/sources_1/bd/%s_bd_design" % (
            vivado_stitch_proj_dir,
            prjname,
            block_name,
        )
        bd_filename = "%s/%s_bd_design.bd" % (bd_base, block_name)
        cmd.append("make_wrapper -files [get_files %s] -top" % bd_filename)
        wrapper_base = "%s/%s.gen/sources_1/bd/%s_bd_design" % (
            vivado_stitch_proj_dir,
            prjname,
            block_name,
        )
        wrapper_filename = "%s/hdl/%s_bd_design_wrapper.v" % (wrapper_base, block_name)
        cmd.append("add_files -norecurse %s" % wrapper_filename)
        cmd.append("set_property top %s_bd_design_wrapper [current_fileset]" % block_name)

        # export block design itself as an IP core
        block_vendor = "xilinx_finn"
        block_library = "finn"
        block_vlnv = "%s:%s:%s_bd_design:1.0" % (block_vendor, block_library, block_name)
        cmd.append(
            (
                "ipx::package_project -root_dir %s/ip -vendor %s "
                "-library %s -taxonomy /UserIP -module %s_bd_design -import_files"
            )
            % (vivado_stitch_proj_dir, block_vendor, block_library, block_name)
        )
        # Allow user to customize clock in deployment of stitched IP
        cmd.append("set_property ipi_drc {ignore_freq_hz true} [ipx::current_core]")
        # in some cases, the IP packager seems to infer an aperture of 64K or 4G,
        # preventing address assignment of the DDR_LOW and/or DDR_HIGH segments
        # the following is a hotfix to remove this aperture during IODMA packaging
        # Also used for MLO in the context of Zynq
        loop_aximm_names = [sig[0] for sig in ext_signals]
        if not parallel:
            loop_aximm_names = ["m_axi_intermediate_frame"] + loop_aximm_names
        for aximm_name in loop_aximm_names:
            cmd.append(
                "ipx::remove_segment -quiet %s:APERTURE_0 "
                "[ipx::get_address_spaces %s -of_objects [ipx::current_core]]"
                % (aximm_name, aximm_name)
            )
        cmd.append("set_property core_revision 2 [ipx::find_open_core %s]" % block_vlnv)
        cmd.append("ipx::create_xgui_files [ipx::find_open_core %s]" % block_vlnv)
        # mark bus interface params as user-resolvable to avoid FREQ_MHZ mismatches
        cmd.append(
            "set_property value_resolve_type user [ipx::get_bus_parameters "
            "-of [ipx::get_bus_interfaces -of [ipx::current_core ]]]"
        )
        example_data_dir = resources.join("qnn-data", "mdd-data")
        shutil.copytree(example_data_dir, vivado_stitch_proj_dir + "/data")

        template = templates.ip_gen_loop_op

        # transform list into long string separated by '\n'
        template = template.replace("@IP_GEN@", "\n".join(cmd))
        template = template.replace("@PRJNAME@", prjname)
        template = template.replace("@PRJFOLDER@", vivado_stitch_proj_dir)
        template = template.replace("@FPGAPART@", fpgapart)
        # the library's sources of the loop controller and the address configuration
        library = finnlib.rtl_files("infra/loop_control_axi", "infra/address_config_axi")
        template = template.replace(
            "@LIBRARY_FILES@", "\n".join("add_files -norecurse %s" % tcl_list(f) for f in library)
        )
        template = template.replace(
            "@TOP_VERILOG_FILES@",
            tcl_list(
                *[
                    os.path.join(code_gen_dir, name)
                    for name in file_names(self.get_verilog_top_module_name())
                ]
            ),
        )
        tcl_file = open(os.path.join(vivado_stitch_proj_dir, "make_loop_ip.tcl"), "w")
        tcl_file.write(template)
        tcl_file.close()

        # call Vivado; make_loop_ip.sh repeats the run by hand
        run_tool(
            ["vivado", "-mode", "batch", "-source", "make_loop_ip.tcl"],
            cwd=vivado_stitch_proj_dir,
            replay=vivado_stitch_proj_dir + "/make_loop_ip.sh",
        )
        assert os.path.isfile(wrapper_filename), "IPGen failed: %s not found" % (wrapper_filename)
        if parallel:
            return wrapper_filename
        self.set_nodeattr("ipgen_path", wrapper_filename)
        self.set_nodeattr("ip_path", vivado_stitch_proj_dir + "/ip")
        self.set_nodeattr("gen_top_module", "%s_bd_design_wrapper" % block_name)
        self.set_nodeattr("ip_vlnv", block_vlnv)
        return wrapper_filename

    def get_verilog_top_module_intf_names(self) -> dict[str, list[Any]]:
        # from wrapper template
        addr_bits = 64

        intf_names: dict[str, list[Any]] = {}
        intf_names["clk"] = ["ap_clk"]
        intf_names["rst"] = ["ap_rst_n"]

        intf_names["s_axis"] = []
        # AXI4S slave interface from outside loop to loop control externalize
        # to block diagram interface port and connect to fetch_start component
        intf_names["s_axis"].append(("in0_V", self.get_instream_width_padded(0)))

        intf_names["m_axis"] = []
        # AXI4S master interface to drive final loop output externalize
        # to block diagram interface port and connect to store_end component
        intf_names["m_axis"].append(("out0_V", self.get_outstream_width_padded(0)))

        intf_names["aximm"] = []
        # AXI4 master interface for intermediate buffering between layers
        intf_names["aximm"].append(["m_axi_intermediate_frame", str(addr_bits)])
        offset_attr = get_by_name(self.onnx_node.attribute, "address_offset") is not None
        intf_names["axilite"] = ["s_axilite"] if offset_attr else []

        intf_names["ap_none"] = []

        loop_body = self.get_nodeattr("body")
        loop_body_intf = eval(loop_body.get_metadata_prop("vivado_stitch_ifnames"))
        if loop_body_intf.get("clk2x"):
            intf_names["clk2x"] = loop_body_intf["clk2x"]
        for intf in loop_body_intf["aximm"]:
            intf_names["aximm"].append(intf)

        return intf_names

    def code_generation_ipi(self) -> list[str]:
        vlnv = self.get_nodeattr("ip_vlnv")
        cmd = []
        # add all the generated IP dirs to ip_repo_paths
        ip_dirs = ["list"]
        # add RTL streamer IP
        loop_body = self.get_nodeattr("body")
        loop_body_ipstitch_path = loop_body.get_metadata_prop("vivado_stitch_proj")
        ip_dirs += collect_ip_dirs(loop_body, loop_body_ipstitch_path)
        ip_dirs_str = " ".join(ip_dirs)
        cmd.append(
            "set_property ip_repo_paths "
            "[concat [get_property ip_repo_paths [current_project]] %s] "
            "[current_project]" % ip_dirs_str
        )
        cmd.append("update_ip_catalog -rebuild -scan_changes")
        cmd.append("create_bd_cell -type ip -vlnv %s %s" % (vlnv, self.onnx_node.name))
        return cmd

    def get_xdc_files(self) -> list[tuple[str, str]]:
        """The module constraints of the loop body's nodes: the IP stitched around
        this node must carry them, as it drops those of the body's IP (subcore)."""
        body = self.get_nodeattr("body")
        return [xdc for node in body.graph.node for xdc in get_hw_custom_op(node).get_xdc_files()]

    def get_rtl_file_list(  # type: ignore[empty-body]  # packaged IP: no RTL file list
        self, abspath: bool = False
    ) -> list[str]:
        pass

    def dma_data_bits(self) -> int:
        """
        AXI data width of this loop's intermediate-frame DMA bus.
        `DMA_DATA_BITS` is the floor, scale using max as needed.
        """
        w = max(DMA_DATA_BITS, self.get_instream_width(0), self.get_outstream_width(0))
        bits = 1 << (w - 1).bit_length()  # round up to next power of two
        assert bits <= 1024, f"DMA width {bits} exceeds the AXI4 maximum of 1024"
        return bits

    def intermediate_frame_bytes(self) -> int:
        """External memory in bytes for all intermediate-frame slots of this loop."""
        data_bits = self.dma_data_bits()
        input_elements = int(np.prod(self.get_normal_input_shape(0)))
        elem_bits = self.get_input_datatype(0).bitwidth()
        dma_pe = data_bits // elem_bits
        dma_beats = (input_elements + dma_pe - 1) // dma_pe
        dma_beat_bytes = data_bits // 8
        slot_bytes = dma_beats * dma_beat_bytes
        return N_OUTSTANDING_DMAS * slot_bytes

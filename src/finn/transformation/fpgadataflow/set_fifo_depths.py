# Copyright (C) 2020, Xilinx, Inc.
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
import warnings
from onnx import TensorProto, helper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.base import Transformation
from qonnx.transformation.general import GiveReadableTensorNames, GiveUniqueNodeNames
from qonnx.util.basic import gen_finn_dt_tensor

from finn.analysis.fpgadataflow.dataflow_performance import dataflow_performance
from finn.core.rtlsim_exec import rtlsim_exec_cppxsi
from finn.transformation.fpgadataflow.annotate_cycles import AnnotateCycles
from finn.transformation.fpgadataflow.create_stitched_ip import CreateStitchedIP
from finn.transformation.fpgadataflow.hlssynth_ip import HLSSynthIP
from finn.transformation.fpgadataflow.insert_dwc import InsertDWC
from finn.transformation.fpgadataflow.insert_fifo import InsertFIFO
from finn.transformation.fpgadataflow.prepare_ip import PrepareIP
from finn.transformation.fpgadataflow.specialize_layers import SpecializeLayers
from finn.util.fpgadataflow import is_hls_node, is_rtl_node


def check_fifo_gauge_overflow(node_name, observed):
    # fifo_gauge.sv exposes a fixed 32-bit occupancy counter and holds maxcount at its
    # maximum value (2^32-1) as a sticky sentinel once the counter has wrapped. A depth
    # sized from a wrapped counter would be unreliable, so flag that value as an overflow
    # marker rather than trusting it as a real fill level.
    count_overflow = 2**32 - 1
    if observed >= count_overflow:
        raise RuntimeError(
            "%s: FIFO sizing gauge overflowed its 32-bit occupancy counter "
            "(maxcount=%d); the sized depth would be unreliable." % (node_name, observed)
        )


def reset_implementation(node):
    node.set_nodeattr("code_gen_dir_ipgen", "")
    node.set_nodeattr("ipgen_path", "")
    node.set_nodeattr("ip_path", "")


def set_fifo_debug_log(node, log_path, verbose, flush_cycles):
    """Make the fifo_gauge of the StreamingFIFO_rtl instance ``node`` log to
    ``log_path``, in the verbose format if ``verbose``, flushing every
    ``flush_cycles`` simulated cycles (0: only at the end). The settings are
    baked into the generated RTL, so they only take effect with code generated
    after this call."""
    node.set_nodeattr("debug_log_path", log_path)
    node.set_nodeattr("fifo_log_verbose", int(verbose))
    node.set_nodeattr("fifo_log_flush_cycles", int(flush_cycles))


def set_signal(sim, keyw, value):
    for i in range(len(sim.inputs)):
        input_name = sim.inputs[i][0]
        if keyw in input_name:
            sim.io[input_name] = value


def get_signal(sim, keyw):
    for i in range(len(sim.outputs)):
        output_name = sim.outputs[i][0]
        if keyw in output_name:
            return sim.io[output_name]


def optimize_depth(depth):
    return max(2, int(depth))


class RemoveShallowFIFOs(Transformation):
    """Remove zero-depth FIFOs The threshold used to be 2 instead of 0, but
    with increasing number of FINN RTL components 2-depth FIFOs are still
    important for decoupling.."""

    # TODO add unit test

    def __init__(self, shallow_threshold=0):
        self.shallow_threshold = shallow_threshold

    def apply(self, model):
        shallow_fifos = []
        for node in model.graph.node:
            if len(node.input) > 0:
                is_first_node = model.find_producer(node.input[0]) is None
            else:
                is_first_node = True
            if (
                node.op_type.startswith("StreamingFIFO")
                and getCustomOp(node).get_nodeattr("depth") <= self.shallow_threshold
                and (not is_first_node or getCustomOp(node).get_nodeattr("mlo_max_iter"))
            ):
                # bypass shallow fifos
                shallow_fifos.append(node)
                consumers = model.find_consumers(node.output[0])
                if consumers == []:
                    producer = model.find_producer(node.input[0])
                    for idx, inp in enumerate(producer.output):
                        if inp == node.input[0]:
                            producer.output[idx] = node.output[0]
                else:
                    assert len(consumers) == 1, "Fanout detected from FIFO output"
                    consumer = consumers[0]
                    # set fifo input tensor as new input tensor of second node
                    for idx, inp in enumerate(consumer.input):
                        if inp == node.output[0]:
                            consumer.input[idx] = node.input[0]
        # now filter out
        for node_to_remove in shallow_fifos:
            model.graph.node.remove(node_to_remove)

        return (model, False)


class CapConvolutionFIFODepths(Transformation):
    """Make the size of FIFOs for convolution layers smaller where possible.
    Will be automatically called from InsertAndSetFIFODepths if the appropriate
    constructor flag is set.

    Assumed input graph properties:

    - all nodes are fpgadataflow nodes
    - FIFOs inserted with InsertAndSetFIFODepths

    Output:

    - graph with smaller-depth FIFOs for convolutions

    Background:
    The simulation-based rtlsim_exec tends to overestimate the required depth
    of FIFOs between the ConvolutionInputGenerator (here called SWG) and the
    MatrixVectorActivation (here called MVAU). As the SWG has an internal buffer of 1
    image row, we use this as a rule of thumb to set FIFO depth to be no larger
    than 1 row.
    """

    # TODO add unit test

    def apply(self, model):
        # TODO move this to own transformation
        for node in model.graph.node:
            # look for following pattern:
            # ConvolutionInputGenerator -> StreamingFIFO -> MatrixVectorActivation
            if node.op_type.startswith("StreamingFIFO"):
                fifo_prod = model.find_producer(node.input[0])
                fifo_cons = model.find_consumer(node.output[0])
                if fifo_prod is None:
                    continue
                if not fifo_prod.op_type.startswith("ConvolutionInputGenerator"):
                    continue
                if fifo_cons is None:
                    continue
                if not fifo_cons.op_type.startswith("MVAU"):
                    continue
                op_inst = getCustomOp(node)
                depth = op_inst.get_nodeattr("depth")
                # SWG has an internal buffer of 1 row, so we use this as a
                # rule of thumb to set FIFO depth to be no larger than 1 row
                (bs, h, w, ifold, simd) = op_inst.get_folded_input_shape()
                new_depth = optimize_depth(w * ifold)
                new_depth = min(new_depth, depth)
                op_inst.set_nodeattr("depth", new_depth)

        return (model, False)


def xsi_fifosim(model, n_inferences, max_iters=None, throttle_cycles=0, behav=True):
    """Create a XSI model of stitched IP and use a simple C++
    driver to drive the input stream. Useful for FIFO sizing, latency
    and throughput measurement. If max_iters is None, use the default
    liveness threshold instead. throttle_cycles can be used for throttling
    the input stream every time a frame is finished.
    If behav=True (default), FINN_SIMULATION is defined and fifo_gauge is used.
    If behav=False, the synthesizable fifo.sv is used instead (no debug logging)."""

    iname = model.get_first_global_in()
    first_node = model.find_consumer(iname)
    oname = model.get_first_global_out()
    last_node = model.find_producer(oname)
    assert (first_node is not None) and (last_node is not None), "Failed to find first/last nodes"
    # define execution context for dummy data mode:
    # only number of transactions, no real data
    ctx = {k.name: n_inferences for k in model.graph.input}
    # run XSI sim
    ret_dict = rtlsim_exec_cppxsi(
        model,
        ctx,
        dummy_data_mode=True,
        timeout_cycles=max_iters,
        throttle_cycles=throttle_cycles,
        behav=behav,
    )

    return ret_dict


class InsertAndSetFIFODepths(Transformation):
    """Insert appropriate-depth StreamingFIFOs through RTLSim that preserve
    throughput in the created accelerator.

    Constructor arguments:

    :parameter clk_ns: clock period (used for IP preparation)
    :parameter max_depth: how deep the "max"-sized FIFOs initially inserted
        will be. If set to None, use the tensor size as the depth
    :parameter swg_exception: call CapConvolutionFIFODepths to make convolution FIFOs
        smaller where appropriate
    :parameter fifosim_input_throttle: use input throttling based on dataflow analysis
        while doing simulation-based FIFO sizing
    :parameter fpgapart: The FPGA to specialize & synthesize the FIFO sizing objects for.
    :parameter cfg_n_inferences: How many inferences to use to determine FIFO sizes.
    :parameter debug_log_dir: Path for FIFO logs for the FIFO sizing sim. None means off.
    :parameter debug_log_prefix: The prefix to use for FIFO log filenames on the
        filesystem.
    :parameter fifo_log_verbose: Whether to enrich FIFO log output.
        False (default): <data_in>. True: <data> <direction> <cycle>
    :parameter fifo_log_flush_cycles: How many simulated cycles to wait before
        flushing the logs to disk. 0 disables periodic flushing.
        Higher = better performance.

    Assumed input graph properties:

    - all nodes are fpgadataflow nodes
    - no FIFOs inserted,
    - (inFIFODepths/outFIFODepths attrs will be ignored)

    Output:

    - graph with appropriate-depth FIFOs inserted

    Background:
    Even with all FINN HLS fpgadatflow layers appropriately parallelized, it is
    necessary to insert FIFOs between them to prevent stalls due to bursty
    behavior. The sizes of those FIFOs are hard to predict analytically, so
    we do the following:

    - insert deep (=tensor size) FIFOs between all fpgadataflow nodes
    - create stitched design
    - run through rtlsim with stream of multiple random input images (to fill pipeline)
    - keep track of observed maximum occupancy for each FIFO during rtlsim
    - when sim finished, update each FIFO depth to maximum observed occupancy
      and set inFIFODepths/outFIFODepths attrs to that depth as well

    """

    def __init__(
        self,
        fpgapart,
        clk_ns=10.0,
        max_depth=None,
        swg_exception=False,
        fifosim_input_throttle=True,
        cfg_n_inferences=2,
        debug_log_dir=None,
        debug_log_prefix="",
        fifo_log_verbose=False,
        fifo_log_flush_cycles=10000,
    ):
        super().__init__()
        self.fpgapart = fpgapart
        self.clk_ns = clk_ns
        self.max_depth = max_depth
        self.swg_exception = swg_exception
        self.fifosim_input_throttle = fifosim_input_throttle
        self.cfg_n_inferences = cfg_n_inferences
        self.mlo_max_iter = 0
        self.ind_map = {}
        self.debug_log_dir = debug_log_dir
        self.debug_log_prefix = debug_log_prefix
        self.fifo_log_verbose = fifo_log_verbose
        self.fifo_log_flush_cycles = fifo_log_flush_cycles

    def apply(self, model):
        model = model.transform(GiveUniqueNodeNames())
        model = model.transform(GiveReadableTensorNames())
        for x in model.graph.node:
            if x.op_type == "FINNLoop":
                reset_implementation(getCustomOp(x))
                return (model, False)

        # these optypes may potentially use external weights
        # but don't have the param input exposed as a graph input
        # we'll temporarily change them to use decoupled mode for FIFO sizing
        extw_optypes = [
            "MVAU_hls",
            "MVAU_rtl",
            "VVAU_hls",
            "VVAU_rtl",
            "DotProd_hls",
            "DotProd_rtl",
        ]
        modified_extw_nodes = []

        # these optypes may potentially be param nodes in an mlo
        # we'll temporarily change them to use external mode for FIFO sizing
        mlo_optypes = [
            "MVAU_hls",
            "MVAU_rtl",
            "DotProd_rtl",
            "Thresholding_rtl",
            "ElementwiseAdd_hls",
            "ElementwiseMul_hls",
            "ElementwiseAdd_rtl",
            "ElementwiseMul_rtl",
            "ElementwiseSub_rtl",
        ]
        modified_mlo_nodes = {}
        for node in model.graph.node:
            # verify assumptions
            assert is_hls_node(node) or is_rtl_node(node), "Found non-fpgadataflow node: " + str(
                node
            )
            op_type = node.op_type
            assert not op_type.startswith("StreamingFIFO"), "Found existing StreamingFIFO node"
            node = getCustomOp(node)
            ifd = node.get_nodeattr("inFIFODepths")
            ofd = node.get_nodeattr("outFIFODepths")
            if self.max_depth is not None:
                ifd = [self.max_depth] * len(ifd)
                ofd = [self.max_depth] * len(ofd)
            else:
                # set each FIFO to its tensor size
                # (except stream width hence the :-1)
                for i in range(len(ifd)):
                    # safe guard that for very small tensors depth is not set to 1
                    tensor_size = np.prod(node.get_folded_input_shape(i)[:-1])
                    ifd[i] = tensor_size if tensor_size > 1 else 2
                for o in range(len(ofd)):
                    # safe guard that for very small tensors depth is not set to 1
                    tensor_size = np.prod(node.get_folded_output_shape(o)[:-1])
                    ofd[o] = tensor_size if tensor_size > 1 else 2
            # set node attribute and ensure that it gets saved as list of integers
            node.set_nodeattr("inFIFODepths", [int(fifo) for fifo in ifd])
            node.set_nodeattr("outFIFODepths", [int(fifo) for fifo in ofd])
            # do necessary temporary settinggs for external weights nodes
            if node.onnx_node.op_type in extw_optypes:
                input_names_set = {inp.name for inp in model.graph.input}
                mmode = node.get_nodeattr("mem_mode")
                if mmode == "external" and node.onnx_node.input[1] not in input_names_set:
                    modified_extw_nodes.append(node.onnx_node.name)
                    node.set_nodeattr("mem_mode", "internal_decoupled")
                    reset_implementation(node)
                    warnings.warn(
                        "Changed mem_mode from external to internal_decoupled for "
                        + node.onnx_node.name
                    )
            # do necessary temporary settings for external_mem nodes
            if node.onnx_node.op_type in mlo_optypes:
                mlo_max_iter = node.get_nodeattr("mlo_max_iter")
                has_mem_mode = "mem_mode" in node.get_nodeattr_types()
                mmode = node.get_nodeattr("mem_mode") if has_mem_mode else None
                if mlo_max_iter or mmode == "external_mem":
                    node_mlo_info = {
                        "orig_mem_mode": mmode,
                        "orig_mlo_max_iter": mlo_max_iter,
                        "saved_initializer": None,
                    }
                    node.set_nodeattr("mlo_max_iter", 0)
                    if node.onnx_node.op_type.startswith(("MVAU", "DotProd")):
                        node.set_nodeattr("mem_mode", "external")
                        # If the weight tensor has an initializer and is not
                        # already a graph input, we must promote it so that
                        # InsertFIFO / CreateStitchedIP treat it as a streaming
                        # input during FIFO sizing simulation.
                        param_input = node.onnx_node.input[1]
                        input_names_set = {inp.name for inp in model.graph.input}
                        if param_input not in input_names_set:
                            # Save and remove initializer
                            node_mlo_info["saved_initializer"] = model.get_initializer(param_input)
                            model.del_initializer(param_input)
                            # Move value_info to graph.input
                            param_vi = model.get_tensor_valueinfo(param_input)
                            if param_vi is not None and param_vi in model.graph.value_info:
                                model.graph.value_info.remove(param_vi)
                            else:
                                param_shape = model.get_tensor_shape(param_input)
                                param_vi = helper.make_tensor_value_info(
                                    param_input, TensorProto.FLOAT, param_shape
                                )
                            model.graph.input.append(param_vi)
                        # Ensure inFIFODepths covers the weight stream (index 1)
                        # since it was computed while mem_mode was external_mem
                        ifd = node.get_nodeattr("inFIFODepths")
                        if len(ifd) <= 1:
                            w_size = np.prod(node.get_folded_input_shape(1)[:-1])
                            ifd.append(int(w_size) if w_size > 1 else 2)
                            node.set_nodeattr("inFIFODepths", ifd)
                    elif (
                        node.onnx_node.op_type == "Thresholding_rtl"
                        or node.onnx_node.op_type.startswith("Elementwise")
                    ):
                        # set thresholding array to a dummy value
                        param_input = node.onnx_node.input[1]
                        # remember index of input
                        inputs = [x.name for x in model.graph.input]
                        ind = inputs.index(param_input)
                        tdt = model.get_tensor_datatype(param_input)
                        tshape = model.get_tensor_shape(param_input)
                        dummy_threshs = gen_finn_dt_tensor(tdt, tuple(tshape))
                        if node.onnx_node.op_type == "Thresholding_rtl":
                            dummy_threshs = np.sort(dummy_threshs, axis=1)
                        model.set_initializer(param_input, dummy_threshs)
                        self.ind_map[node.onnx_node.name] = ind
                        # For elementwise ops, temporarily set rhs_style to const
                        # since we converted the parameter to an initializer
                        if node.onnx_node.op_type.startswith("Elementwise"):
                            node.set_nodeattr("rhs_style", "const")
                    modified_mlo_nodes[node.onnx_node.name] = node_mlo_info
                    self.mlo_max_iter = mlo_max_iter
                    reset_implementation(node)
        # insert stream infrastructure (DWC/FIFO)
        model = model.transform(InsertDWC())
        model = model.transform(InsertFIFO(create_shallow_fifos=True))
        model = model.transform(SpecializeLayers(self.fpgapart))
        model = model.transform(GiveUniqueNodeNames())
        model = model.transform(GiveReadableTensorNames())

        # gather FIFO names, check they are of expected depth
        fifos = {}
        fifo_nodes = model.get_nodes_by_op_type("StreamingFIFO_rtl")
        for node in fifo_nodes:
            fifos[node.name] = 0
            node = getCustomOp(node)
            node.set_nodeattr("depth_monitor", 1)
            # check depths and fix as necessary
            if (self.max_depth is not None) and (node.get_nodeattr("depth") != self.max_depth):
                node.set_nodeattr("depth", self.max_depth)

        if self.debug_log_dir is not None:
            os.makedirs(os.path.abspath(self.debug_log_dir), exist_ok=True)
            for node in model.get_nodes_by_op_type("StreamingFIFO_rtl"):
                log_path = os.path.abspath(
                    os.path.join(self.debug_log_dir, self.debug_log_prefix + node.name + ".log")
                )
                set_fifo_debug_log(
                    getCustomOp(node), log_path, self.fifo_log_verbose, self.fifo_log_flush_cycles
                )

        # insert FIFOs and do all transformations for RTLsim
        model = model.transform(AnnotateCycles())
        perf = model.analysis(dataflow_performance)
        latency = perf["critical_path_cycles"]
        max_cycles = perf["max_cycles"]
        model = model.transform(PrepareIP(self.fpgapart, self.clk_ns))
        model = model.transform(HLSSynthIP())
        model = model.transform(CreateStitchedIP(self.fpgapart, self.clk_ns))
        model.set_metadata_prop("exec_mode", "rtlsim")

        # do rtlsim in C++ for FIFO sizing
        # use the critical_path_cycles estimate to set the timeout limit for FIFO sim
        max_iters = latency * 1.1 + 50

        # set up rate limit for input throttling
        if self.fifosim_input_throttle:
            first_node = getCustomOp(model.graph.node[0])
            inp_fold = np.prod(first_node.get_folded_input_shape()[:-1])
            throttle_cycles = max(0, max_cycles - inp_fold)
        else:
            throttle_cycles = 0

        if self.debug_log_dir is not None:
            intermediate_models_dir = os.path.abspath(
                os.path.join(self.debug_log_dir, "intermediate_models")
            )
            os.makedirs(intermediate_models_dir, exist_ok=True)
            model.save(
                os.path.join(intermediate_models_dir, self.debug_log_prefix + "pre_fifosim.onnx")
            )

        sim = xsi_fifosim(
            model, self.cfg_n_inferences, max_iters=max_iters, throttle_cycles=throttle_cycles
        )

        for ind, node in enumerate(fifo_nodes):
            maxcount_name = "maxcount_%d" % ind
            if ind == 0:
                maxcount_name = "maxcount"
            observed = sim[maxcount_name]
            check_fifo_gauge_overflow(node.name, observed)
            fifos[node.name] = observed

        # Apply depths back into the model;
        # also set in/outFIFODepths to zero for non-FIFO
        # nodes, preventing further FIFO insertion
        weight_fifos_to_remove = []
        for node in model.graph.node:
            # set FIFO depth, reset FIFO implementation,
            # and set implementation/ram styles
            if node.op_type.startswith("StreamingFIFO"):
                assert node.name in fifos, "FIFO node not found in size dictionary"
                # set depth of FIFO
                depth = optimize_depth(fifos[node.name])
                node_inst = getCustomOp(node)
                node_inst.set_nodeattr("depth", depth)
                node_inst.set_nodeattr("depth_monitor", 0)
                # leave every sized FIFO on "auto" so fifo.sv picks a backing for the
                # new depth; folding config or the user can override per FIFO afterwards
                node_inst.set_nodeattr("ram_style", "auto")
                # reset implementation
                reset_implementation(node_inst)
                del fifos[node.name]
            else:
                # (removed setting of node FIFO size attributes to 0 here)
                # for every extw node we changed from external to decoupled,
                # change back and reset implementation
                if node.op_type in extw_optypes:
                    if node.name in modified_extw_nodes:
                        node_inst = getCustomOp(node)
                        node_inst.set_nodeattr("mem_mode", "external")
                        reset_implementation(node_inst)
                        modified_extw_nodes.remove(node.name)
                # do the same resetting for mlo / external_mem nodes
                if node.op_type in mlo_optypes:
                    if node.name in modified_mlo_nodes and node.op_type.startswith(
                        ("MVAU", "DotProd")
                    ):
                        node_inst = getCustomOp(node)
                        node_mlo_info = modified_mlo_nodes[node.name]
                        node_inst.set_nodeattr("mlo_max_iter", node_mlo_info["orig_mlo_max_iter"])
                        node_inst.set_nodeattr("mem_mode", node_mlo_info["orig_mem_mode"])
                        # Remove the weight-stream FIFO that was inserted during
                        # FIFO sizing (input index 1) and restore the original
                        # weight tensor connection.
                        if node_mlo_info["saved_initializer"] is not None:
                            # node.input[1] now points to FIFO output; find the FIFO
                            # param_input = node.input[1]
                            weight_fifo_out = node.input[1]
                            weight_fifo = model.find_producer(weight_fifo_out)
                            if weight_fifo is not None and weight_fifo.op_type.startswith(
                                "StreamingFIFO"
                            ):
                                # The original weight tensor is the FIFO's input
                                orig_weight_name = weight_fifo.input[0]
                                # Reconnect MVAU directly to original weight tensor
                                node.input[1] = orig_weight_name
                                # Defer removal of the FIFO node until after iteration
                                weight_fifos_to_remove.append((weight_fifo, weight_fifo_out))
                            else:
                                orig_weight_name = weight_fifo_out
                            # Restore initializer and demote weight from graph input
                            model.set_initializer(
                                orig_weight_name, node_mlo_info["saved_initializer"]
                            )
                            for gi in list(model.graph.input):
                                if gi.name == orig_weight_name:
                                    model.graph.input.remove(gi)
                                    model.graph.value_info.append(gi)
                                    break
                        reset_implementation(node_inst)
                        del modified_mlo_nodes[node.name]

        # Remove weight-stream FIFOs that were deferred during the loop
        for weight_fifo, weight_fifo_out in weight_fifos_to_remove:
            model.graph.node.remove(weight_fifo)
            for vi in list(model.graph.value_info):
                if vi.name == weight_fifo_out:
                    model.graph.value_info.remove(vi)
                    break
            if weight_fifo.name in fifos:
                del fifos[weight_fifo.name]

        sorted_ind_map = dict(sorted(self.ind_map.items(), key=lambda item: item[1]))
        for k, v in sorted_ind_map.items():
            node = model.get_node_from_name(k)
            node_inst = getCustomOp(node)
            node_mlo_info = modified_mlo_nodes[node.name]
            node_inst.set_nodeattr("mlo_max_iter", node_mlo_info["orig_mlo_max_iter"])
            # remove initializer again
            param_input = node.input[1]
            param_input_vi = model.get_tensor_valueinfo(param_input)
            model.del_initializer(param_input)
            model.graph.input.insert(self.ind_map[node.name], param_input_vi)
            model.graph.value_info.remove(param_input_vi)
            if node.op_type.startswith("Elementwise"):
                # Restore rhs_style to "input" (it must have been "input" for MLO nodes)
                node_inst.set_nodeattr("rhs_style", "input")
            reset_implementation(node_inst)
            del modified_mlo_nodes[node.name]

        assert (
            len(modified_extw_nodes) == 0 and len(fifos.keys()) == 0
        ), "FIFO/FC nodes left untouched after model reconfiguration"
        assert (
            len(modified_mlo_nodes) == 0 and len(fifos.keys()) == 0
        ), "FIFO/FC nodes left untouched after model reconfiguration"

        # handle custom sizing for SWG FIFOs if desired
        if self.swg_exception:
            model = model.transform(CapConvolutionFIFODepths())

        # remove FIFOs from mlo parameter inputs
        for op_type in mlo_optypes:
            nodes = model.get_nodes_by_op_type(op_type)
            for node in nodes:
                node_inst = getCustomOp(node)
                if node_inst.get_nodeattr("mlo_max_iter"):
                    # Check if there is a FIFO inserted at param input
                    fifo_node = model.find_producer(node.input[1])
                    if fifo_node and fifo_node.op_type.startswith("StreamingFIFO"):
                        fifo_inst = getCustomOp(fifo_node)
                        fifo_inst.set_nodeattr("depth", 0)
                        fifo_inst.set_nodeattr("mlo_max_iter", 1)

        # remove shallow FIFOs
        model = model.transform(RemoveShallowFIFOs())

        # clean up references to stitched IP and rtlsim objects
        # (the stitched IP needs to be re-done after FIFO sizing)
        model.set_metadata_prop("exec_mode", "")
        model.set_metadata_prop("rtlsim_trace", "")
        model.set_metadata_prop("rtlsim_so", "")
        model.set_metadata_prop("vivado_stitch_proj", "")
        model.set_metadata_prop("wrapper_filename", "")
        model.set_metadata_prop("vivado_stitch_vlnv", "")
        model.set_metadata_prop("vivado_stitch_ifnames", "")

        # reflect final values in attributes
        for node in model.graph.node:
            if not node.op_type.startswith("StreamingFIFO"):
                node_inst = getCustomOp(node)
                fifodepth_in = []
                for node_inp in node.input:
                    prod = model.find_producer(node_inp)
                    if prod is None:
                        # no producer for this input
                        if node_inp in [x.name for x in model.graph.input]:
                            # top-level input with no FIFO
                            fifodepth_in.append(0)
                        else:
                            # FIFO depth attr applies only to dynamic attributes
                            pass
                    else:
                        # there is a producer for this input
                        if prod.op_type.startswith("StreamingFIFO"):
                            prod_inst = getCustomOp(prod)
                            fifodepth_in.append(prod_inst.get_nodeattr("depth"))
                        else:
                            # explicitly no FIFO on this dynamic input
                            fifodepth_in.append(0)
                fifodepth_out = []
                for node_out in node.output:
                    cons = model.find_consumer(node_out)
                    if cons is None:
                        # no consumer for this output
                        if node_out in [x.name for x in model.graph.output]:
                            # top-level output with no FIFO
                            fifodepth_out.append(0)
                        else:
                            # FIFO depth attr applies only to dynamic attributes
                            pass
                    else:
                        # there is a consumer for this input
                        if cons.op_type.startswith("StreamingFIFO"):
                            cons_inst = getCustomOp(cons)
                            fifodepth_out.append(cons_inst.get_nodeattr("depth"))
                        else:
                            # explicitly no FIFO on this dynamic output
                            fifodepth_out.append(0)
                # set node attribute and ensure that it gets saved as list of integers
                node_inst.set_nodeattr("inFIFODepths", [int(fifo) for fifo in fifodepth_in])
                node_inst.set_nodeattr("outFIFODepths", [int(fifo) for fifo in fifodepth_out])

        return (model, False)

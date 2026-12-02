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

import functools

# Inspect information on Python objects like modules
import inspect
import math
import numpy as np
import warnings
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.base import Transformation
from qonnx.transformation.general import GiveUniqueNodeNames

# Import the elementwise binary operation module to extract names of all
# specializations (which require PE parallelism to be configured)
import finn.custom_op.fpgadataflow.hls.elementwise_binary_hls as elementwise_binary_hls
import finn.custom_op.fpgadataflow.rtl.elementwise_binary_rtl as elementwise_binary_rtl
from finn.analysis.fpgadataflow.dataflow_performance import dataflow_performance
from finn.transformation.fpgadataflow.annotate_cycles import AnnotateCycles
from finn.util.fpgadataflow import is_hls_node, is_rtl_node


def divisors(num):
    for x in range(1, num + 1):
        if (num % x) == 0:
            yield x


def common_divisors(numbers):
    separate_divisors = []
    for num in numbers:
        individual_divisors = list(divisors(num))
        separate_divisors.append(individual_divisors)

    # cast back to Python ints: np.intersect1d yields numpy ints, which
    # set_nodeattr rejects for int attributes
    return [int(x) for x in functools.reduce(np.intersect1d, separate_divisors)]


# Find the op-type names for all HLS and RTL specializations of elementwise
# binary operations
ELEMENTWISE_BINARY_OPS = [
    op_type
    for op_type, cls in inspect.getmembers(elementwise_binary_hls, inspect.isclass)
    if issubclass(cls, elementwise_binary_hls.ElementwiseBinaryOperation_hls)
] + [
    op_type
    for op_type, cls in inspect.getmembers(elementwise_binary_rtl, inspect.isclass)
    if issubclass(cls, elementwise_binary_rtl.ElementwiseBinary_rtl)
]


class SetFolding(Transformation):
    """Attempt to set parallelism attributes in all nodes to meet a specific
    target expressed as cycles per frame target_cycles_per_frame. For each
    HLSCustomOp node type, the attribute may vary but is typically one of {PE, SIMD},
    and has a certain allowed-maximum value and divisibility constraints,
    which SetFolding will take into account. Note that the algorithm implemented
    by SetFolding is very simple and it is often possible to hand-tune the returned
    parallelism configuration for better results.

    In the returned model, each node's
    cycles_estimate attribute will be set to its estimated number of cycles.

    If two_pass_relaxation is enabled,
    SetFolding will internally run a second time if the target cycles from the
    first pass could not be achieved, instead using the achievable target (which
    may be constrained by a single node) to obtain a balanced pipeline.

    Notable exceptions and special behavior:

    When folding dense convolution/FC compute engines ("MVAU"/MatrixVectorActivation),
    which have two attributes (PE and SIMD):

    * first increases SIMD while weight stream width per PE is <= mvau_wwidth_max
      (configurable in the SetFolding initializer, defaults to 36)
    * then increases PE until the target is met or max PE reached

    When folding depthwise convolutions ("VVAU"/VectorVectorActivation):

    * the producer of the node is expected to be a ConvolutionInputGenerator
      with depthwise=1, whose SIMD value will be set equal to the PE value of
      its consumer node
    * the VVAU also supports SIMD ("input window") parallelism next to
      PE ("channels"), but current ConvInpGen limitations require PE to be fully
      unfolded before SIMD is increased

    The consolidated Pool node (Pool_hls) fuses input_gen + pooling internally,
    so it only needs PE folding (like other PE-only ops) — no upstream SWG.

    StreamingReshape is a wire and takes the elements per cycle of its producer,
    reduced to a divisor of the innermost dimensions of both of its shapes.
    """

    def __init__(self, target_cycles_per_frame=1000, mvau_wwidth_max=36, two_pass_relaxation=True):
        super().__init__()
        self.target_cycles_per_frame = target_cycles_per_frame
        self.mvau_wwidth_max = mvau_wwidth_max
        self.two_pass_relaxation = two_pass_relaxation

    def optimize_attribute_val(self, node_inst, max_val, attr_name):
        node_inst.set_nodeattr(attr_name, 1)
        for val in divisors(max_val):
            node_inst.set_nodeattr(attr_name, val)
            cyc = node_inst.get_exp_cycles()
            if cyc < self.target_cycles_per_frame:
                # finish if target met
                break

    def _fold_dotprod(self, node_inst):
        """DotProd: dense layers increase SIMD first, as long as the weights per
        PE stay within mvau_wwidth_max, then PE; depthwise layers increase PE,
        then SIMD, then the pixel lanes of the RTL backend. SIMD beyond the
        channels of a dense convolution (G = 1) and SIMD > 1 of a depthwise
        one take several kernel positions per beat (KH x G columns, the
        window backend). Every step keeps the folding legal."""
        lw = node_inst.get_lowering()
        groups = getattr(lw, "groups", 1)
        node_inst.set_nodeattr("PE", 1)
        node_inst.set_nodeattr("SIMD", 1)
        has_lanes = "Lanes" in node_inst.get_nodeattr_types()
        if has_lanes:
            node_inst.set_nodeattr("Lanes", 1)
        wbits = node_inst.get_input_datatype(1).bitwidth()

        def done():
            return node_inst.get_exp_cycles() < self.target_cycles_per_frame

        def window_simds(channels):
            # KH x G kernel positions of all channels per beat, G dividing KW
            if not hasattr(lw, "kernel"):
                return []
            kh, kw = lw.kernel
            return [channels * kh * g for g in divisors(kw)]

        def raise_simd(candidates):
            # the last legal SIMD within the weight width that is not too fast
            for simd in candidates:
                if done() or simd * wbits > self.mvau_wwidth_max:
                    break
                last = node_inst.get_nodeattr("SIMD")
                node_inst.set_nodeattr("SIMD", simd)
                if node_inst.get_config_errors():
                    node_inst.set_nodeattr("SIMD", last)
                    break

        if not lw.lanes:
            c = lw.ishape[-1] // groups
            simds = list(divisors(c))
            if groups == 1 and lw.kind == "conv":
                simds += [s for s in window_simds(c) if s > c]
            raise_simd(simds)
        for pe in divisors(lw.mh // groups):
            if done():
                break
            node_inst.set_nodeattr("PE", pe)
        if lw.lanes:
            raise_simd([s for s in window_simds(1) if s > 1])
        if lw.lanes and has_lanes:
            for lanes in divisors(lw.oshape[1]):
                if done():
                    break
                node_inst.set_nodeattr("Lanes", lanes)
                if node_inst.get_config_errors():
                    node_inst.set_nodeattr("Lanes", 1)
                    break

    def apply(self, model):
        graph = model.graph
        # these ops use PE parallelism, up to a max value of NumChannels
        pe_ops = [
            "DuplicateStreams_hls",
            "GlobalAccPool_hls",
            "Pool_hls",
            "PWPolyF_rtl",
            "Requant_hls",
            "Requant_rtl",
            "Thresholding_hls",
            "Thresholding_rtl",
            *ELEMENTWISE_BINARY_OPS,
        ]
        # these ops use SIMD parallelism, up to a max value of NumChannels
        # ConvolutionInputGenerator has a special case when depthwise=1
        # ConvolutionInputGenerator_rtl supports additional parallelism by
        # setting parallel_window=1 mode after maxing out SIMD
        simd_ops = [
            "FMPadding_rtl",
            "FMPadding_Pixel_hls",
            "ConvolutionInputGenerator_rtl",
            "StreamingSplit_hls",
            "StreamingConcat_hls",
            "LayerNorm_rtl",
            "HWSoftmax_hls",
            "HWSoftmax_rtl",
            "Shuffle",
        ]
        # these ops are preceded by depthwise SWG and have special behavior,
        # as explained in the SetFolding docstring
        depthwise_op_exceptions = ["VVAU_hls", "VVAU_rtl"]
        for node in graph.node:
            # Shuffle is still a generic layer here (it is decomposed into
            # Inner/OuterShuffle stages by step_transpose_decomposition, which
            # inherit its SIMD), so it has to be folded before specialization
            if not (is_hls_node(node) or is_rtl_node(node) or node.op_type == "Shuffle"):
                continue
            op_type = node.op_type
            node_inst = getCustomOp(node)
            if op_type in ["MVAU_hls", "MVAU_rtl"]:
                max_simd = node_inst.get_nodeattr("MW")
                max_pe = node_inst.get_nodeattr("MH")
                node_inst.set_nodeattr("PE", 1)
                node_inst.set_nodeattr("SIMD", 1)
                # increase SIMD until either we meet
                # the target or weight stream becomes
                # too wide
                for simd_val in divisors(max_simd):
                    prev_simd_val = node_inst.get_nodeattr("SIMD")
                    node_inst.set_nodeattr("SIMD", simd_val)
                    cyc = node_inst.get_exp_cycles()
                    if cyc < self.target_cycles_per_frame:
                        # finish if target met
                        break
                    if (
                        node_inst.get_input_datatype(1).bitwidth() * node_inst.get_nodeattr("SIMD")
                        > self.mvau_wwidth_max
                    ):
                        # revert if we've gone above width threshold
                        node_inst.set_nodeattr("SIMD", prev_simd_val)
                        break
                # increase PE until target met or reached max_pe
                self.optimize_attribute_val(node_inst, max_pe, "PE")
            elif op_type in ["DotProd_hls", "DotProd_rtl"]:
                self._fold_dotprod(node_inst)
            elif op_type in pe_ops:
                # Note: Keep original behavior for all custom-ops defining the
                # NumChannels attribute as it is
                try:
                    max_pe = node_inst.get_nodeattr("NumChannels")
                # Note: Some of the recent additions do not define the
                # NumChannels attribute
                except AttributeError:
                    # We can extract the channels from the normal, i.e., not
                    # folded, shape of the input in these cases
                    max_pe = node_inst.get_normal_input_shape()[-1]
                self.optimize_attribute_val(node_inst, max_pe, "PE")
            elif op_type == "StreamingReshape_rtl":
                # A wire: match the elements per cycle of its producer (folded
                # before it, in graph order) as far as both shapes allow, so it
                # neither throttles the stream nor needs a width converter.
                ishape = node_inst.get_normal_input_shape()
                oshape = node_inst.get_normal_output_shape()
                pe = math.gcd(ishape[-1], oshape[-1])
                producer = model.find_producer(node.input[0])
                if producer is not None and (is_hls_node(producer) or is_rtl_node(producer)):
                    out_ind = list(producer.output).index(node.input[0])
                    pe = math.gcd(pe, getCustomOp(producer).get_folded_output_shape(out_ind)[-1])
                node_inst.set_nodeattr("PE", pe)
            elif op_type == "HWTopK_hls":
                max_pe = node_inst.get_nodeattr("Labels")
                self.optimize_attribute_val(node_inst, max_pe, "PE")
            elif op_type in depthwise_op_exceptions:
                # init/reset SIMD of VVAU
                if op_type in ["VVAU_hls", "VVAU_rtl"]:
                    node_inst.set_nodeattr("SIMD", 1)
                max_pe = node_inst.get_nodeattr("Channels")
                self.optimize_attribute_val(node_inst, max_pe, "PE")
                # increase SIMD for VVAU once PE is exhausted
                pe = node_inst.get_nodeattr("PE")
                cyc = node_inst.get_exp_cycles()
                if (
                    op_type in ["VVAU_hls", "VVAU_rtl"]
                    and pe == max_pe
                    and cyc > self.target_cycles_per_frame
                ):
                    max_simd = np.prod(node_inst.get_nodeattr("Kernel"))
                    self.optimize_attribute_val(node_inst, max_simd, "SIMD")
                # also set the folding of the upsteam DW SWU
                # which must be identical to this node
                swu_node = model.find_producer(node.input[0])
                if swu_node.op_type.startswith("ConvolutionInputGenerator"):
                    swu_node_inst = getCustomOp(swu_node)
                    swu_node_inst.set_nodeattr("SIMD", pe)
                    # The depthwise SWU replays its buffered window once per channel
                    # fold, so it can be slower than the VVAU it feeds (e.g. for a
                    # kernel spanning most of the feature map). Keep raising the
                    # shared parallelism until the SWU meets the target as well.
                    if swu_node_inst.get_exp_cycles() >= self.target_cycles_per_frame:
                        for val in divisors(max_pe):
                            if val <= pe:
                                continue
                            pe = val
                            node_inst.set_nodeattr("PE", pe)
                            swu_node_inst.set_nodeattr("SIMD", pe)
                            if swu_node_inst.get_exp_cycles() < self.target_cycles_per_frame:
                                break
                        else:
                            warnings.warn(
                                "Node %s did not meet the target cycles. SIMD was finalized "
                                "to %d (bound to PE of %s). Estimated: %d (cyc/frame), "
                                "Target: %d (cyc/frame)."
                                % (
                                    swu_node.name,
                                    pe,
                                    node.name,
                                    swu_node_inst.get_exp_cycles(),
                                    self.target_cycles_per_frame,
                                )
                            )
                    # enable parallel_window mode of RTL SWG if needed
                    if swu_node.op_type == "ConvolutionInputGenerator_rtl":
                        if op_type.startswith("VVAU") and node_inst.get_nodeattr("SIMD") > 1:
                            swu_node_inst.set_nodeattr("parallel_window", 1)
                        else:
                            swu_node_inst.set_nodeattr("parallel_window", 0)
                else:
                    ksize = np.prod(node_inst.get_nodeattr("Kernel"))
                    if ksize != 1:  # pointwise vvau lacks a SWU
                        raise Exception("Expected SWU on DW op input, found " + swu_node.op_type)
            elif op_type in simd_ops:
                if op_type.startswith("ConvolutionInputGenerator"):
                    depthwise = node_inst.get_nodeattr("depthwise")
                    if depthwise == 0:
                        max_simd = node_inst.get_nodeattr("IFMChannels")
                        # init/reset parallel_window mode of RTL SWG
                        if op_type == "ConvolutionInputGenerator_rtl":
                            node_inst.set_nodeattr("parallel_window", 0)
                        self.optimize_attribute_val(node_inst, max_simd, "SIMD")
                        # enable parallel_window mode of RTL SWG if needed
                        simd = node_inst.get_nodeattr("SIMD")
                        cyc = node_inst.get_exp_cycles()
                        if (
                            op_type == "ConvolutionInputGenerator_rtl"
                            and simd == max_simd
                            and cyc > self.target_cycles_per_frame
                        ):
                            node_inst.set_nodeattr("parallel_window", 1)
                    else:
                        # depthwise SWGs are handled separately
                        continue
                elif op_type == "StreamingConcat_hls" or op_type == "StreamingSplit_hls":
                    node_inst.set_nodeattr("SIMD", 1)
                    channels_per_stream = node_inst.get_nodeattr("ChannelsPerStream")
                    for simd_val in common_divisors(channels_per_stream):
                        node_inst.set_nodeattr("SIMD", simd_val)
                        cyc = node_inst.get_exp_cycles()
                        if cyc < self.target_cycles_per_frame:
                            break
                elif op_type == "Shuffle":
                    # SIMD must divide the innermost dimension of the input and of the
                    # output and the dimension that every Inner/OuterShuffle stage of
                    # the decomposition folds. Picking from the common divisors of
                    # these means no stage has to round the SIMD up later.
                    node_inst.set_nodeattr("SIMD", 1)
                    for simd_val in common_divisors(node_inst.get_simd_dims()):
                        prev_simd = node_inst.get_nodeattr("SIMD")
                        node_inst.set_nodeattr("SIMD", simd_val)
                        cyc = node_inst.get_exp_cycles()
                        if cyc == 0 and simd_val > 1:
                            node_inst.set_nodeattr("SIMD", prev_simd)
                            continue
                        if cyc < self.target_cycles_per_frame:
                            break
                elif op_type == "LayerNorm_rtl":
                    node_inst.set_nodeattr("SIMD", 1)
                    dim = int(node_inst.get_normal_input_shape()[-1])
                    for simd_val in divisors(dim):
                        if dim // simd_val > 12:
                            node_inst.set_nodeattr("SIMD", simd_val)
                            cyc = node_inst.get_exp_cycles()
                            if cyc < self.target_cycles_per_frame:
                                break
                        else:
                            break
                else:
                    max_simd = node_inst.get_nodeattr("NumChannels")
                    self.optimize_attribute_val(node_inst, max_simd, "SIMD")
            else:
                warnings.warn("SetFolding doesn't know how to handle op_type " + op_type)

        model = model.transform(GiveUniqueNodeNames())
        model = model.transform(AnnotateCycles())
        if self.two_pass_relaxation:
            perf_dict = model.analysis(dataflow_performance)
            if perf_dict["max_cycles"] > self.target_cycles_per_frame:
                # run again, but with lower target (that we managed) -- this
                # may be coming from a single node's constraints, but we want
                # to balance the entire dataflow pipeline instead
                # no two_pass_relaxation this time -- no guarantee we'll
                # converge otherwise
                warnings.warn(
                    "Node %s is bottleneck with %d cycles, running second pass"
                    % (perf_dict["max_cycles_node_name"], perf_dict["max_cycles"])
                )
                model = model.transform(
                    SetFolding(
                        target_cycles_per_frame=perf_dict["max_cycles"],
                        mvau_wwidth_max=self.mvau_wwidth_max,
                        two_pass_relaxation=False,
                    )
                )

        return (model, False)

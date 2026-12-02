# Copyright (c) 2020, Xilinx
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

import math
import numpy as np
from onnx import NodeProto, TensorProto
from onnx import helper as oh
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.base import Transformation
from qonnx.transformation.general import SortGraph
from qonnx.util.basic import get_by_name


class InsertIODMA(Transformation):
    """Insert DMA nodes on inputs and outputs, or as specified by filters in
    the constructor.

    Each graph input must feed exactly one node input and each graph output must
    not be consumed inside the graph, since a stream cannot fan out; insert
    DuplicateStreams first otherwise. Inputs and outputs at any stream index of
    multi-input or multi-output nodes are supported."""

    def __init__(
        self,
        max_intfwidth=32,
        insert_input=True,
        insert_output=True,
        insert_extmemw=True,
    ):
        super().__init__()
        self.insert_input = insert_input
        self.insert_output = insert_output
        self.insert_extmemw = insert_extmemw
        assert 2 ** math.log2(max_intfwidth) == max_intfwidth, "max_intfwidth must be a power of 2"
        self.max_intfwidth = max_intfwidth

    def get_mem_init(self, weights, pe, simd):
        """
        Returns matrix ready for pack_innermost_dim_as_hex_string with
        reverse=False (finn.util.data_packing) to return the memory init file
        little endian packed.
        That is, get_mem_init returns:
        elem(pe,simd)
        addr = 0: [(pe-1,simd-1),(pe-1,simd-2),...(0,1),(0,0)]
        addr = 1: [(pe-1,simd*2-1),.......(0,simd+1),(0,simd)]
        .
        """

        # TODO: refactor this into matrixvectoractivation.py, could go into
        # make_weight_file except it doesn't write a file but returns a npy
        # array instead
        w_shape = weights.shape
        assert len(w_shape) == 2, "weights with incorrect number of dims"
        inp_w, out_w = w_shape

        assert out_w % pe == 0, "Malformed weight matrix"
        assert inp_w % simd == 0, "Malformed weight matrix"
        reshaped_w = np.zeros(inp_w * out_w, dtype=np.float32).reshape(-1, pe * simd)

        addr = 0
        for fr in range(out_w // pe):
            for fc in range(inp_w // simd):
                w0_lower = fc * simd
                w0_upper = (fc + 1) * simd
                w1_lower = fr * pe
                w1_upper = (fr + 1) * pe
                tile = weights[w0_lower:w0_upper, w1_lower:w1_upper]
                for p in range(pe):
                    rw0_lower = p * simd
                    rw0_upper = (p + 1) * simd
                    reshaped_w[addr, rw0_lower:rw0_upper] = tile[:, p].transpose()
                addr += 1
        reshaped_w = np.flip(reshaped_w, axis=-1)
        return reshaped_w

    def _insert_iodma_dwc(self, model, dma_node):
        """Insert a StreamingDataWidthConverter between an IODMA and its
        neighbor when the DMA's AXI-MM interface width (intfWidth) differs
        from the stream-side width (streamWidth).

        DWC insertion is handled here rather than by the generic InsertDWC
        transformation because the DMA operates at byte granularity: I/O DMA
        nodes use UINT8 as their element type regardless of the compute
        nodes' native types (weight DMAs use the actual weight type, but
        intfWidth is still byte-aligned).  AXI-MM interfaces are inherently
        byte-addressed, so the DMA moves raw bytes without interpreting
        element semantics.  The consumer reinterprets the received bit
        pattern according to its own tensor<T, N> layout.

        A standard InsertDWC-produced DWC would inherit this byte-level
        datatype and require outWidth % 8 == 0, which does not hold for
        compute nodes whose stream widths are not byte-aligned (e.g. 7
        binary elements = 7 bits).  InsertDWC therefore still skips IODMA
        edges (see insert_dwc.py:_suitable_node); the IODMA-adjacent DWCs
        are created here instead.

        After this method returns, the IODMA node's streamWidth equals its
        intfWidth, making it a straight-through DMA with no internal width
        conversion.

        Floorplan assigns these DWCs to the partition of their IODMA, so the
        DMA and its DWC end up in the same kernel (as separate IPs: the DWC is
        the free-running RTL converter, the DMA an ap_ctrl_hs HLS function).
        """
        dma_inst = getCustomOp(dma_node)
        intfw = dma_inst.get_nodeattr("intfWidth")
        strmw = dma_inst.get_nodeattr("streamWidth")
        if intfw == strmw:
            return

        direction = dma_inst.get_nodeattr("direction")
        dtype = dma_inst.get_nodeattr("dataType")
        shape = list(dma_inst.get_normal_output_shape())

        if direction == "in":
            # DMA → DWC → consumer: splice DWC on IODMA's output side
            dwc_in_width = intfw
            dwc_out_width = strmw
            # create intermediate tensor for IODMA → DWC edge
            orig_out = dma_node.output[0]
            new_tensor = oh.make_tensor_value_info(
                model.make_new_valueinfo_name(),
                TensorProto.FLOAT,
                shape,
            )
            model.graph.value_info.append(new_tensor)
            dma_node.output[0] = new_tensor.name
            dwc_node = oh.make_node(
                "StreamingDataWidthConverter",
                [new_tensor.name],
                [orig_out],
                domain="finn.custom_op.fpgadataflow",
                backend="fpgadataflow",
                shape=shape,
                inWidth=dwc_in_width,
                outWidth=dwc_out_width,
                dataType=dtype,
            )
            model.graph.node.append(dwc_node)
        else:
            # producer → DWC → DMA: splice DWC on IODMA's input side
            dwc_in_width = strmw
            dwc_out_width = intfw
            # create intermediate tensor for DWC → IODMA edge
            orig_in = dma_node.input[0]
            new_tensor = oh.make_tensor_value_info(
                model.make_new_valueinfo_name(),
                TensorProto.FLOAT,
                shape,
            )
            model.graph.value_info.append(new_tensor)
            dma_node.input[0] = new_tensor.name
            dwc_node = oh.make_node(
                "StreamingDataWidthConverter",
                [orig_in],
                [new_tensor.name],
                domain="finn.custom_op.fpgadataflow",
                backend="fpgadataflow",
                shape=shape,
                inWidth=dwc_in_width,
                outWidth=dwc_out_width,
                dataType=dtype,
            )
            model.graph.node.append(dwc_node)

        # make IODMA straight-through: adjust streamWidth, NumChannels, and
        # numInputVectors so that total_bytes is preserved.
        old_vecs = list(dma_inst.get_nodeattr("numInputVectors"))
        old_nc = dma_inst.get_nodeattr("NumChannels")
        itype_bits = dma_inst.get_input_datatype().bitwidth()
        new_nc = intfw // itype_bits
        total_elems = int(np.prod(old_vecs)) * old_nc
        assert total_elems % new_nc == 0, "Total element count must be divisible by new NumChannels"
        dma_inst.set_nodeattr("streamWidth", intfw)
        dma_inst.set_nodeattr("NumChannels", new_nc)
        dma_inst.set_nodeattr("numInputVectors", [total_elems // new_nc])

    @staticmethod
    def _get_single_consumer(model: ModelWrapper, graph_in_name: str) -> NodeProto:
        """Returns the only consumer of graph input graph_in_name.

        An AXI stream cannot fan out, so a graph input read by several nodes (or
        twice by one node) cannot be served by a single IODMA. Raises ValueError
        for such inputs and for unused ones."""
        consumers = model.find_consumers(graph_in_name)
        if len(consumers) != 1:
            names = [n.name or n.op_type for n in consumers]
            raise ValueError(
                f"InsertIODMA: graph input {graph_in_name} must feed exactly one node input, "
                f"but feeds {names}. Insert DuplicateStreams for a fan-out "
                "(InferDuplicateStreamsLayer) or remove an unused input."
            )
        return consumers[0]

    @staticmethod
    def _get_producer(model: ModelWrapper, graph_out_name: str) -> NodeProto:
        """Returns the producer of graph output graph_out_name.

        Raises ValueError if the output has no producer or is also consumed
        inside the graph, since the stream to the IODMA cannot fan out."""
        producer = model.find_producer(graph_out_name)
        if producer is None:
            raise ValueError(f"InsertIODMA: graph output {graph_out_name} has no producer")
        consumers = model.find_consumers(graph_out_name)
        if consumers:
            names = [n.name or n.op_type for n in consumers]
            producer_name = producer.name or producer.op_type
            raise ValueError(
                f"InsertIODMA: graph output {graph_out_name} of {producer_name} "
                f"is also consumed by {names}. Insert DuplicateStreams for the fan-out "
                "(InferDuplicateStreamsLayer)."
            )
        return producer

    def apply(self, model):
        modified = False
        # only makes sense for a pure fpgadataflow graph -- so we check!
        all_nodes = list(model.graph.node)
        assert all(
            get_by_name(x.attribute, "backend").s.decode("UTF-8") == "fpgadataflow"
            for x in all_nodes
        )
        # insert IODMAs for graph inputs
        if self.insert_input:
            graph_in_names = [x.name for x in model.graph.input]
            for graph_in_name in graph_in_names:
                first_node = self._get_single_consumer(model, graph_in_name)
                if first_node.op_type == "IODMA_hls":
                    # IODMA already inserted for this input
                    continue
                else:
                    in_ind = list(first_node.input).index(graph_in_name)
                    in_shape = model.get_tensor_shape(graph_in_name)
                    in_dtype = model.get_tensor_datatype(graph_in_name)
                    first_node_inst = getCustomOp(first_node)
                    in_folded_shape = first_node_inst.get_folded_input_shape(in_ind)
                    # take advantage of AXI stream width padding for DMA alignment
                    # (AXI streams are always padded to 8 bits)
                    # this is the width of stream output expected from the DMA
                    padded_instream_width = first_node_inst.get_instream_width_padded(in_ind)
                    padded_instream_bytes = padded_instream_width // 8
                    # determine the feasible interface width
                    transfer_bits = padded_instream_width * np.prod(in_folded_shape[:-1])
                    intfwidth = math.gcd(transfer_bits, self.max_intfwidth)
                    assert intfwidth % 8 == 0, "No feasible interface width for transfer size"
                    # make new buffer
                    first_node_in = oh.make_tensor_value_info(
                        model.make_new_valueinfo_name(), TensorProto.FLOAT, in_shape
                    )
                    model.graph.value_info.append(first_node_in)
                    model.set_tensor_datatype(first_node_in.name, in_dtype)
                    # reroute first node input
                    first_node.input[in_ind] = first_node_in.name
                    dma_node = oh.make_node(
                        "IODMA_hls",
                        [graph_in_name],
                        [first_node_in.name],
                        numInputVectors=in_folded_shape[:-1],
                        NumChannels=padded_instream_bytes,
                        dataType="UINT8",
                        intfWidth=intfwidth,
                        streamWidth=padded_instream_width,
                        direction="in",
                        domain="finn.custom_op.fpgadataflow.hls",
                        backend="fpgadataflow",
                    )
                    model.graph.node.insert(0, dma_node)
                    # protobuf copies on insert; use the in-graph node
                    self._insert_iodma_dwc(model, model.graph.node[0])
                    modified = True
        # insert IODMAs for graph outputs
        if self.insert_output:
            graph_out_names = [x.name for x in model.graph.output]
            for graph_out_name in graph_out_names:
                final_node = self._get_producer(model, graph_out_name)
                if final_node.op_type == "IODMA_hls":
                    continue
                else:
                    out_ind = list(final_node.output).index(graph_out_name)
                    out_shape = model.get_tensor_shape(graph_out_name)
                    out_dtype = model.get_tensor_datatype(graph_out_name)
                    final_node_inst = getCustomOp(final_node)
                    out_folded_shape = final_node_inst.get_folded_output_shape(out_ind)
                    # take advantage of AXI stream width padding for DMA alignment
                    # (AXI streams are always padded to 8 bits)
                    # this is the width of stream input to DMA
                    padded_outstream_width = final_node_inst.get_outstream_width_padded(out_ind)
                    padded_outstream_bytes = padded_outstream_width // 8
                    # determine the feasible interface width
                    transfer_bits = padded_outstream_width * np.prod(out_folded_shape[:-1])
                    intfwidth = math.gcd(transfer_bits, self.max_intfwidth)
                    assert intfwidth % 8 == 0, "No feasible interface width for transfer size"
                    # make new buffer
                    final_node_out = oh.make_tensor_value_info(
                        model.make_new_valueinfo_name(), TensorProto.FLOAT, out_shape
                    )
                    model.graph.value_info.append(final_node_out)
                    model.set_tensor_datatype(final_node_out.name, out_dtype)
                    # reroute final node output to final_node_out_name
                    final_node.output[out_ind] = final_node_out.name
                    dma_node = oh.make_node(
                        "IODMA_hls",
                        [final_node_out.name],
                        [graph_out_name],
                        numInputVectors=out_folded_shape[:-1],
                        NumChannels=padded_outstream_bytes,
                        dataType="UINT8",
                        intfWidth=intfwidth,
                        streamWidth=padded_outstream_width,
                        direction="out",
                        domain="finn.custom_op.fpgadataflow.hls",
                        backend="fpgadataflow",
                    )
                    model.graph.node.append(dma_node)
                    # protobuf copies on append; use the in-graph node
                    self._insert_iodma_dwc(model, model.graph.node[-1])
                    modified = True
        if self.insert_extmemw:
            # parse matrixvectoractivation layers looking for external weights with no
            # attached IODMA
            fc_extw_nodes = list(
                filter(
                    lambda x: x.op_type
                    in [
                        "MVAU_hls",
                        "MVAU_rtl",
                        "VVAU_hls",
                        "VVAU_rtl",
                        "DotProd_hls",
                        "DotProd_rtl",
                    ]
                    and getCustomOp(x).get_nodeattr("mem_mode") == "external"
                    and model.find_producer(x.input[1]) is None,
                    all_nodes,
                )
            )
            for fc_node in fc_extw_nodes:
                fc_inst = getCustomOp(fc_node)
                fc_w_name = fc_node.input[1]
                w_shape = model.get_tensor_shape(fc_w_name)
                w_dtype = model.get_tensor_datatype(fc_w_name)
                # determine the feasible interface width
                transfer_bits = np.prod(w_shape) * w_dtype.bitwidth()
                intfwidth = math.gcd(transfer_bits, self.max_intfwidth)
                assert intfwidth % 8 == 0, "No feasible interface width for transfer size"
                # calculate width of stream output from DMA
                pe = get_by_name(fc_node.attribute, "PE").i
                simd = get_by_name(fc_node.attribute, "SIMD").i
                streamWidth = fc_inst.get_instream_width_padded(1)
                # make new buffer
                W = model.get_initializer(fc_w_name)
                if hasattr(fc_inst, "get_iodma_weight_image"):
                    # one pass of the declared weight stream (DotProd)
                    iodma_mem = fc_inst.get_iodma_weight_image(W)
                else:
                    iodma_mem = self.get_mem_init(W, pe, simd)
                model.set_initializer(fc_w_name, iodma_mem)

                fc_node_in = oh.make_tensor_value_info(
                    model.make_new_valueinfo_name(), TensorProto.FLOAT, iodma_mem.shape
                )
                model.graph.value_info.append(fc_node_in)
                model.set_tensor_datatype(fc_node_in.name, w_dtype)
                model.set_initializer(fc_node_in.name, W)
                dma_node = oh.make_node(
                    "IODMA_hls",
                    [fc_w_name],
                    [fc_node_in.name],
                    numInputVectors=[iodma_mem.shape[0]],
                    NumChannels=iodma_mem.shape[-1],
                    dataType=str(w_dtype.name),
                    intfWidth=intfwidth,
                    streamWidth=streamWidth,
                    direction="in",
                    burstMode="wrap",
                    domain="finn.custom_op.fpgadataflow.hls",
                    backend="fpgadataflow",
                )
                fc_node.input[1] = fc_node_in.name
                model.graph.node.insert(0, dma_node)
                # protobuf copies on insert; use the in-graph node
                self._insert_iodma_dwc(model, model.graph.node[0])
                # expand inFIFODepths for new second input of node
                infifo_depth = fc_inst.get_nodeattr("inFIFODepths")
                infifo_depth.append(8)
                fc_inst.set_nodeattr("inFIFODepths", infifo_depth)
                modified = True
        if modified:
            model = model.transform(SortGraph())
        return (model, modified)

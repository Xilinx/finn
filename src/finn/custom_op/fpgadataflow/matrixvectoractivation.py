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
import math
import numpy as np
import os
import qonnx.custom_op.general.xnorpopcount as xp
import textwrap
import warnings
from qonnx.core.datatype import DataType
from qonnx.custom_op.general.multithreshold import multithreshold
from qonnx.util.basic import (
    calculate_matvec_accumulator_range,
    get_by_name,
    interleave_matrix_outer_dim_from_partitions,
    roundup_to_integer_multiple,
)

from finn.custom_op.fpgadataflow.hwcustomop import HWCustomOp
from finn.transformation.fpgadataflow.fifo_sizing.tav import load_tav_npy, save_tav_npy
from finn.util.basic import fifo_rtl_files, is_versal, least_divisor_at_most
from finn.util.data_packing import (
    hls_datatype_str,
    numpy_to_hls_code,
    pack_innermost_dim_as_hex_string,
)
from finn.util.mlo import DMA_DATA_BITS

# ONNX i/o tensor shape assumptions for MatrixVectorActivation:
# input 0 is the input tensor, shape (.., i_size) = (..., MW)
# input 1 is the weight tensor, shape (i_size, o_size) = (MW, MH)
# (optional) input 2 is the thresholds tensor, shape (o_size, n_thres)
# output 0 is the output tensor, shape (.., o_size) = (..., MH)
# the ... here can be any shape (representing groups of vectors)


class MVAU(HWCustomOp):
    """Abstraction layer for HW implementation of MatrixVectorActivation layers."""

    def __init__(self, onnx_node, **kwargs):
        super().__init__(onnx_node, **kwargs)

    def get_nodeattr_types(self):
        my_attrs = {
            "PE": ("i", True, 0),
            "SIMD": ("i", True, 0),
            "MW": ("i", True, 0),
            "MH": ("i", True, 0),
            "resType": ("s", False, "auto", {"auto", "lut", "dsp"}),
            "ActVal": ("i", False, 0),
            # FINN DataTypes for inputs, weights, outputs
            "inputDataType": ("s", True, ""),
            "weightDataType": ("s", True, ""),
            "outputDataType": ("s", True, ""),
            # FINN DataType for accumulator -- auto-computed and updated
            "accDataType": ("s", False, "INT32"),
            # no-activation mode (produce accumulators)
            "noActivation": ("i", False, 0, {0, 1}),
            # number of input vectors, examples:
            # [1] is a single vector (like a FC layer with batch=1)
            # [4] is four vectors (like a FC layer with batch=4)
            # [1, 4, 4] is four * four vectors (like a conv layer with batch=1)
            "numInputVectors": ("ints", False, [1]),
            # memory mode for the FC weights
            # internal_embedded -- embedded weights, long compile/synth times
            # internal_decoupled -- default, streaming weights with streamer packaged inside IP
            # external -- streaming weights with external streamer
            "mem_mode": (
                "s",
                False,
                "internal_decoupled",
                {"internal_embedded", "internal_decoupled", "external", "external_mem", "dynamic"},
            ),
            # FPGA resource type for memories in internal_decoupled mode
            # auto -- let Vivado decide
            # block -- use BRAM
            # distributed -- use LUTRAM
            # ultra -- use UltraRAM (URAM), must have runtime_writeable_weights=1
            # see also https://www.xilinx.com/support/answers/38070.html
            "ram_style": (
                "s",
                False,
                "auto",
                {"auto", "block", "distributed", "ultra"},
            ),
            # FPGA resource type for threshold memories (if noActivation is False)
            # auto -- let Vivado decide
            # block -- use BRAM
            # distributed -- use LUTRAM
            "ram_style_thresholds": (
                "s",
                False,
                "auto",
                {"auto", "block", "distributed"},
            ),
            # (mem_mode = internal_decoupled only) whether weights will be
            # writeable through an AXI-lite interface during runtime
            # 1 for enabled, 0 for disabled.
            # see finn-rtllib/memstream/doc/README for more about the memory
            # address map used for writable weights
            # IMPORTANT: After using AXI lite to either read or write the weights,
            # always "flush" the accelerator by first passing a dummy input
            # vector through the accelerator. This will get rid of any old
            # weight data from the weight FIFOs.
            "runtime_writeable_weights": ("i", False, 0, {0, 1}),
            "pumpedMemory": ("i", False, 0, {0, 1}),
            # tiling height; only relevant for the RTL backend (MVAU_rtl), the
            # HLS backend supports the untiled case (TH=1) only.
            "TH": ("i", False, 1),
        }
        my_attrs.update(super().get_nodeattr_types())
        return my_attrs

    def execute_node(self, context, graph):
        node = self.onnx_node
        in_act = context[node.input[0]]
        # ensure that shape is compatible
        in_act = in_act.reshape(self.get_normal_input_shape())
        mvau_w = context[node.input[1]]
        # Matrix multiplication
        if (
            self.get_nodeattr("inputDataType") == "BIPOLAR"
            and self.get_nodeattr("weightDataType") == "BIPOLAR"
        ):
            # Convert to binary and use xnorpopcountmatmul function
            result = xp.xnorpopcountmatmul((in_act + 1) / 2, (mvau_w + 1) / 2)
        else:
            # Regular matrix multiplication
            result = np.matmul(in_act, mvau_w)
        if self.get_nodeattr("noActivation") == 0:
            mvau_thr = context[node.input[2]]
            odt_is_bipolar = self.get_nodeattr("outputDataType") == "BIPOLAR"
            out_scale = 2 if odt_is_bipolar else 1
            out_bias = -1 if odt_is_bipolar else self.get_nodeattr("ActVal")
            if result.ndim == 4:
                # NHWC to NCHW for multithreshold node
                result = result.transpose((0, 3, 1, 2))
            result = multithreshold(result, mvau_thr, out_scale, out_bias)
            if result.ndim == 4:
                # NCHW to NHWC
                result = result.transpose((0, 2, 3, 1))
        oshape = context[node.output[0]].shape
        context[node.output[0]] = result.reshape(oshape)

    def verify_node(self):
        info_messages = []
        # verify that "backend" is set to "fpgadataflow"
        backend_value = self.get_nodeattr("backend")
        if backend_value == "fpgadataflow":
            info_messages.append("Attribute backend is set correctly")
        else:
            info_messages.append('Attribute backend should be set to "fpgadataflow"')

        # verify that all necessary attributes exist
        # TODO collect automatically from get_nodeattr_types
        try:
            self.get_nodeattr("code_gen_dir_cppsim")
            self.get_nodeattr("executable_path")
            self.get_nodeattr("resType")
            self.get_nodeattr("MW")
            self.get_nodeattr("MH")
            self.get_nodeattr("SIMD")
            self.get_nodeattr("PE")
            self.get_nodeattr("inputDataType")
            self.get_nodeattr("weightDataType")
            self.get_nodeattr("outputDataType")
            info_messages.append("All necessary attributes exist")
        except Exception:
            info_messages.append("""The required MatrixVectorActivation attributes do not exist.""")

        # verify the number of inputs depending on noActivation value
        # check noActivation value to determine the number of inputs
        no_act = self.get_nodeattr("noActivation")

        if no_act == 1:
            if len(self.onnx_node.input) == 2:
                info_messages.append("The number of inputs is correct")
            else:
                info_messages.append(
                    """MatrixVectorActivation needs in no
                            activation mode 2 inputs (data input and weights)"""
                )
        elif no_act == 0:
            if len(self.onnx_node.input) == 3:
                info_messages.append("The number of inputs is correct")
            else:
                info_messages.append(
                    """MatrixVectorActivation needs 3 inputs
                            (data input and weights and threshold values)"""
                )
        else:
            info_messages.append(
                """noActivation attribute contains {} should
                be 0 or 1""".format(
                    no_act
                )
            )
        return info_messages

    def infer_node_datatype(self, model):
        node = self.onnx_node
        idt = model.get_tensor_datatype(node.input[0])
        cur_idt = self.get_input_datatype(0)
        # BIPOLAR values {-1,+1} use the same 1-bit encoding as BINARY {0,1}.
        # When the node expects BIPOLAR (e.g. from XnorPopcountMatMul conversion)
        # but the tensor annotation says BINARY, keep BIPOLAR — the semantic
        # difference (XNOR popcount vs AND) is handled by the HLS Bipolar type.
        if cur_idt == DataType["BIPOLAR"] and idt == DataType["BINARY"]:
            idt = DataType["BIPOLAR"]
        if idt != cur_idt:
            warn_str = "inputDataType changing for %s: %s -> %s " % (
                node.name,
                str(cur_idt),
                str(idt.name),
            )
            warnings.warn(warn_str)
        self.set_nodeattr("inputDataType", idt.name)
        # set output datatype from property
        odt = self.get_output_datatype()
        model.set_tensor_datatype(node.output[0], odt)

    def get_input_datatype(self, ind=0):
        """Returns FINN DataType of input."""
        # when performing FIFO insertion on an FC layer with ext weights, the ind
        # parameter can be > 0 (referring to the weights) so handle that here
        if ind == 0:
            return DataType[self.get_nodeattr("inputDataType")]
        elif ind == 1:
            return DataType[self.get_nodeattr("weightDataType")]
        else:
            raise Exception("Undefined input ind for this layer type")

    def get_accumulator_datatype(self):
        """Returns FINN DataType of accumulator"""
        return DataType[self.get_nodeattr("accDataType")]

    def get_output_datatype(self, ind=0):
        """Returns FINN DataType of output."""
        return DataType[self.get_nodeattr("outputDataType")]

    def get_weight_stream_simd(self):
        """Number of weights per cycle on the MVU weight stream (WSIMD).

        PE*SIMD for TH=1. For TH>1, the smallest divisor of PE*SIMD such that a
        PE x SIMD tile is filled in NW = PE*SIMD/WSIMD <= TH cycles, i.e. within
        the window in which the tiled MVU reuses it for TH input vectors."""
        pe = self.get_nodeattr("PE")
        simd = self.get_nodeattr("SIMD")
        return least_divisor_at_most(pe * simd, self.get_nodeattr("TH"))

    def get_fetch_weights_simd(self):
        """Number of weights per cycle delivered by fetch_weights (IWSIMD).

        SIMD for TH=1 (local_weight_buffer distributes SIMD groups across PE
        lanes), WSIMD for TH>1 (the stream feeds the tiled MVU directly)."""
        if self.get_nodeattr("TH") > 1:
            return self.get_weight_stream_simd()
        return self.get_nodeattr("SIMD")

    def get_instream_width(self, ind=0):
        if ind == 0:
            i_bits = self.get_input_datatype(0).bitwidth()
            width = i_bits * self.get_nodeattr("SIMD")
        elif ind == 1:
            pe = self.get_nodeattr("PE")
            wp = self.get_input_datatype(1).bitwidth()
            mem_mode = self.get_nodeattr("mem_mode")

            match mem_mode:
                case "dynamic":
                    width = pe * wp
                case "external" | "external_mem" | "internal_decoupled":
                    width = self.get_weight_stream_simd() * wp
                case _:
                    width = 0
        elif ind == 2:
            # check if integrated thresholding and return 0
            # because threshold values are always embedded
            # or raise expection if there shouldn't be
            # a third input to the node
            act = not self.get_nodeattr("noActivation")
            if act:
                width = 0
            else:
                raise Exception("Index out of range")
        else:
            raise Exception("Index out of range")
        return width

    def get_outstream_width(self, ind=0):
        o_bits = self.get_output_datatype().bitwidth()
        out_width = o_bits * self.get_nodeattr("PE")
        return out_width

    def get_folded_input_shape(self, ind=0):
        mw = self.get_nodeattr("MW")
        mh = self.get_nodeattr("MH")
        simd = self.get_nodeattr("SIMD")
        pe = self.get_nodeattr("PE")
        mem_mode = self.get_nodeattr("mem_mode")
        sf = mw // simd
        nf = mh // pe
        vecs = list(self.get_nodeattr("numInputVectors"))
        n_vecs = int(np.prod(vecs))

        if ind == 0:
            # calculate shape of input 0
            folded_input_shape = tuple(vecs + [sf, simd])
        elif ind == 1:
            match mem_mode:
                case "dynamic":
                    # one (MW x MH) operand per leading dim except the row dim, e.g.
                    # per (batch, head) for [batch, heads, rows, MW] inputs and per
                    # batch for [batch, rows, MW] inputs
                    folded_input_shape = tuple(vecs[:-1] + [mw] + [nf, pe])
                case "external" | "external_mem" | "internal_decoupled":
                    folded_input_shape = (n_vecs, sf * nf, self.get_weight_stream_simd())
                case _:
                    raise Exception("Undefined input shape for requested input")
        else:
            raise Exception("Undefined input shape for requested input")

        return folded_input_shape

    def get_folded_output_shape(self, ind=0):
        mh = self.get_nodeattr("MH")
        pe = self.get_nodeattr("PE")
        nf = mh // pe
        vecs = list(self.get_nodeattr("numInputVectors"))
        folded_output_shape = tuple(vecs + [nf, pe])
        return folded_output_shape

    def get_normal_input_shape(self, ind=0):
        mw = self.get_nodeattr("MW")
        if ind == 0:
            vecs = list(self.get_nodeattr("numInputVectors"))
            shape = tuple(vecs + [mw])
        elif ind == 1:
            mh = self.get_nodeattr("MH")
            shape = tuple([mw, mh])
        else:
            raise Exception("Undefined input shape for requested input")
        return shape

    def get_normal_output_shape(self, ind=0):
        mh = self.get_nodeattr("MH")
        vecs = list(self.get_nodeattr("numInputVectors"))
        normal_output_shape = tuple(vecs + [mh])
        return normal_output_shape

    def calc_wmem(self):
        """Calculates and returns WMEM."""
        mw = self.get_nodeattr("MW")
        mh = self.get_nodeattr("MH")
        pe = self.get_nodeattr("PE")
        simd = self.get_nodeattr("SIMD")
        assert mh % pe == 0, "Requirement MH divisable by PE is violated."
        assert mw % simd == 0, "Requirement MW divisable by SIMD is violated."
        wmem = mw * mh // (pe * simd)
        return wmem

    def calc_tmem(self):
        """Calculates and returns TMEM."""
        if self.get_nodeattr("noActivation") == 1:
            return 0
        else:
            mh = self.get_nodeattr("MH")
            pe = self.get_nodeattr("PE")
            return mh // pe

    def uram_estimation(self, fpgapart):
        P = self.get_nodeattr("PE")
        Q = self.get_nodeattr("SIMD")
        wdt = self.get_input_datatype(1)
        W = wdt.bitwidth()
        D_in = self.get_nodeattr("MW")
        D_out = self.get_nodeattr("MH")
        omega = (D_in * D_out) / (Q * P)
        mem_width = Q * W * P
        mmode = self.get_nodeattr("mem_mode")
        mstyle = self.get_nodeattr("ram_style")
        if (
            (mmode == "internal_decoupled" and mstyle != "ultra")
            or (mmode == "internal_embedded" and self.calc_wmem() <= 128)
            or (mmode == "external")
            or (mmode == "external_mem")
        ):
            return 0
        width_multiplier = math.ceil(mem_width / 72)
        depth_multiplier = math.ceil(omega / 4096)
        return width_multiplier * depth_multiplier

    def bram_estimation(self, fpgapart):
        """Calculates resource estimation for BRAM based on:
        - FINN-R: An End-to-End Deep-Learning Framework for Fast
        Exploration of Quantized Neural Networks
        - M. Blott, T. B. Preusser, N. J. Fraser, G. Gambardella, K. O'Brien,
        Y. Umuroglu, M. Leeser and K. Vissers
        - 12. Sep 2018
        """
        # TODO add in/out FIFO contributions
        P = self.get_nodeattr("PE")
        Q = self.get_nodeattr("SIMD")
        wdt = self.get_input_datatype(1)
        W = wdt.bitwidth()
        D_in = self.get_nodeattr("MW")
        D_out = self.get_nodeattr("MH")
        omega = (D_in * D_out) / (Q * P)
        mem_width = Q * W * P
        mmode = self.get_nodeattr("mem_mode")
        mstyle = self.get_nodeattr("ram_style")
        if (
            (mmode == "internal_decoupled" and mstyle in ["distributed", "ultra"])
            or (mmode == "internal_embedded" and self.calc_wmem() <= 128)
            or (mmode == "external")
            or (mmode == "external_mem")
        ):
            return 0
        # assuming SDP mode RAMB18s (see UG573 Table 1-10)
        # assuming internal_decoupled (RTL) memory,
        # which is more efficient than internal_embedded (HLS)
        if mem_width == 1:
            return math.ceil(omega / 16384)
        elif mem_width == 2:
            return math.ceil(omega / 8192)
        elif mem_width <= 4:
            return (math.ceil(omega / 4096)) * (math.ceil(mem_width / 4))
        elif mem_width <= 9:
            return (math.ceil(omega / 2048)) * (math.ceil(mem_width / 9))
        elif mem_width <= 18 or omega > 512:
            return (math.ceil(omega / 1024)) * (math.ceil(mem_width / 18))
        else:
            return (math.ceil(omega / 512)) * (math.ceil(mem_width / 36))

    def bram_efficiency_estimation(self, fpgapart):
        wdt = self.get_input_datatype(1)
        W = wdt.bitwidth()
        D_in = self.get_nodeattr("MW")
        D_out = self.get_nodeattr("MH")
        bram16_est = self.bram_estimation(fpgapart)
        if bram16_est == 0:
            return 1
        wbits = W * D_in * D_out
        bram16_est_capacity = bram16_est * 36 * 512
        return wbits / bram16_est_capacity

    def uram_efficiency_estimation(self, fpgapart):
        """Function for URAM efficiency estimation: actual parameter storage
        needed divided by the allocated URAM storage (from estimation)."""
        # TODO: Versal URAM supports flexible bit widths (9/18/36/72) unlike
        # UltraScale+ which only supports 72-bit. This could improve efficiency
        # for narrow data types on Versal devices.
        wdt = self.get_input_datatype(1)
        W = wdt.bitwidth()
        D_in = self.get_nodeattr("MW")
        D_out = self.get_nodeattr("MH")
        uram_est = self.uram_estimation(fpgapart)
        if uram_est == 0:
            return 1
        wbits = W * D_in * D_out
        uram_est_capacity = uram_est * 72 * 4096
        return wbits / uram_est_capacity

    def adapt_for_loop_body(self, input_types):
        """
        Adapt the MVAU for loop body execution.

        When the weight tensor (input[1]) is indexed per iteration (PARAMETER
        type), the weights must be streamed from external memory over the
        AXI-MM interface. That path only exists in the RTL backend
        (MVAU_rtl overrides this method to set mem_mode "external_mem").
        The abstract HW op and the HLS backend cannot stream loop weights, so
        reaching this base implementation with a streamed weight input is an
        error: the node must be specialized to MVAU_rtl before loop rolling.

        LoopRolling flags nodes with a per-iteration indexed weight by setting
        mlo_max_iter (on the consumer of each PARAMETER loop input), so key off
        that per-node signal rather than the positional loop signature.

        NOTE: LoopRolling swallows KeyError/AttributeError from this hook, so
        this deliberately raises a plain Exception to surface loudly.
        """
        if self.get_nodeattr("mlo_max_iter") > 0:
            raise Exception(
                "MLO weight streaming requires the RTL MVAU backend. "
                "Specialize this MVAU to MVAU_rtl before loop rolling; "
                "the HLS/abstract MVAU cannot stream per-iteration weights "
                "over AXI-MM."
            )

    def get_exp_cycles(self):
        # with external_mem, the weight fetch can be slower than the compute;
        # fetch and compute overlap, so the slower of the two sets the rate
        exp_cycles = max(self.get_exp_compute_cycles(), self.get_exp_weight_fetch_cycles())
        return int(exp_cycles)

    def get_exp_compute_cycles(self):
        """Expected cycles per frame of the MVU compute core alone, assuming the
        weight stream never stalls it."""
        pe = self.get_nodeattr("PE")
        simd = self.get_nodeattr("SIMD")
        num_inp_vec = self.get_nodeattr("numInputVectors")
        mh = self.get_nodeattr("MH")
        mw = self.get_nodeattr("MW")
        # since mmv != 1 is not supported yet, we set mmv for now to 1
        mmv = 1
        # TH>1 (tiling) does not change the compute cycles: the tiled MVU still
        # consumes one PE x SIMD weight tile per cycle, but reuses each tile for TH
        # input vectors, so the weight stream only needs WSIMD weights per cycle,
        # the smallest divisor of PE*SIMD with PE*SIMD/WSIMD <= TH
        exp_cycles = (mh / pe) * (mw / simd) * np.prod(num_inp_vec) / mmv
        return int(exp_cycles)

    def get_exp_weight_fetch_cycles(self):
        """Expected cycles per frame for fetch_weights to deliver the weights in
        mem_mode external_mem, 0 for all other mem_modes.

        The weight matrix is fetched from external memory once per frame for TH=1
        (local_weight_buffer replays it numInputVectors times) and
        numInputVectors/TH times per frame for TH>1. Each fetch is limited by the
        slower of two stages that each move one transfer per cycle:
          - the AXI bus: ceil(MH*MW / (DATA_BITS // wbits)) bus words
          - the VPC into the weight buffer: MH*MW / IWSIMD weight groups,
            with IWSIMD = SIMD for TH=1 and WSIMD for TH>1 (the smallest divisor
            of PE*SIMD with PE*SIMD/WSIMD <= TH)
        For TH=1 this is slower than the compute whenever PE > numInputVectors,
        for TH>1 whenever WSIMD*wbits > DATA_BITS.
        This is a best case: one AXI beat per cycle, no memory latency."""
        if self.get_nodeattr("mem_mode") != "external_mem":
            return 0
        th = self.get_nodeattr("TH")
        n_vec = np.prod(self.get_nodeattr("numInputVectors"))
        mh = self.get_nodeattr("MH")
        mw = self.get_nodeattr("MW")
        wbits = self.get_input_datatype(1).bitwidth()
        data_bits = DMA_DATA_BITS
        iwsimd = self.get_fetch_weights_simd()
        fetches_per_frame = n_vec // th if th > 1 else 1
        bus_words = math.ceil(mh * mw / (data_bits // wbits))
        weight_groups = (mh * mw) // iwsimd
        return int(fetches_per_frame * max(bus_words, weight_groups))

    def minimize_accumulator_width(self, model, datatype_only=False):
        """Minimize the accumulator bit width according to the weight values,
        input data types, and size of dot product.

        Parameters
        ----------
        datatype_only : bool
            If True, use worst-case datatype bounds instead of actual weight values.
        """
        weights = model.get_initializer(self.onnx_node.input[1])

        idt = self.get_input_datatype(0)
        wdt = self.get_input_datatype(1)

        # Bipolar x Bipolar: the HLS Bipolar type implements XNOR popcount,
        # producing an unsigned accumulator in [0, MW].
        if idt == DataType["BIPOLAR"] and wdt == DataType["BIPOLAR"]:
            mw = self.get_nodeattr("MW")
            acc_min = 0
            acc_max = mw
        # if datatype_only, runtime-writeable weights, mem_mode=external, or
        # weights are absent (MLO), then we use worst-case values from datatypes.
        elif (
            datatype_only
            or self.get_nodeattr("runtime_writeable_weights")
            or self.get_nodeattr("mem_mode") in ["external", "external_mem", "dynamic"]
            or weights is None
        ):
            mw = self.get_nodeattr("MW")
            mh = self.get_nodeattr("MH")
            lower_worst = wdt.min() * np.ones((mw, mh))
            lower_range = calculate_matvec_accumulator_range(lower_worst, idt)
            upper_worst = wdt.max() * np.ones((mw, mh))
            upper_range = calculate_matvec_accumulator_range(upper_worst, idt)
            acc_min = min(min(lower_range), min(upper_range))
            acc_max = max(max(lower_range), max(upper_range))
        else:
            (acc_min, acc_max) = calculate_matvec_accumulator_range(weights, idt)

        # if the acc_range is always greater than 0, then acc_max <= 2^P - 1
        if acc_min >= 0:
            acc_bit_width = np.log2(acc_max + 1)
            acc_bit_width = math.ceil(acc_bit_width)
            adt = DataType[f"UINT{acc_bit_width}"]
        # if the acc_range is signed, then acc_min >= -2^{P-1} and acc_max <=
        # 2^{P - 1} - 1, which means 2^{P - 1} >= max(-acc_min, 1 + acc_max)
        else:
            _acc_max = max(-acc_min, 1 + acc_max)
            acc_bit_width = np.log2(_acc_max) + 1
            acc_bit_width = math.ceil(acc_bit_width)
            adt = DataType[f"INT{acc_bit_width}"]

        # Note: Thresholds may not fit in the accumulator datatype at this point.
        # They will be clipped to the accumulator range by RoundAndClipThresholds transformation.

        # if no activation, output and accumulator datatypes are the same
        if self.get_nodeattr("noActivation"):
            # if this is the last node in the graph, then ensure the datatype is
            # divisibly by 8 bits
            if model.find_direct_successors(self.onnx_node) is None:
                bw = roundup_to_integer_multiple(adt.bitwidth(), 8)
                new_adt_name = adt.name.replace(str(adt.bitwidth()), str(bw))
                adt = DataType[new_adt_name]
            # for no-activation nodes, output dt = acc dt
            self.set_nodeattr("outputDataType", adt.name)
        self.set_nodeattr("accDataType", adt.name)
        return DataType[self.get_nodeattr("accDataType")]

    def minimize_weight_bit_width(self, model, datatype_only=False):
        """Minimize the bit width based on the values of the weights.

        Parameters
        ----------
        datatype_only : bool
            If True, skip value-based minimization.
        """
        if datatype_only:
            return DataType[self.get_nodeattr("weightDataType")]

        # BIPOLAR weights (from XNOR-popcount) must not be minimized —
        # the XNOR hardware expects BIPOLAR {-1,+1}, not INT2.
        wdt = DataType[self.get_nodeattr("weightDataType")]
        if wdt == DataType["BIPOLAR"]:
            return wdt

        if not (
            self.get_nodeattr("runtime_writeable_weights")
            or self.get_nodeattr("mem_mode") in ["external", "external_mem", "dynamic"]
        ):
            weights = model.get_initializer(self.onnx_node.input[1])
            if weights is None:
                return DataType[self.get_nodeattr("weightDataType")]
            w_min = weights.min()
            w_max = weights.max()
            if w_min < 0:
                if abs(w_min) > w_max:
                    wdt = DataType.get_smallest_possible(w_min)
                else:
                    wdt = DataType.get_smallest_possible(-w_max - 1)
            else:
                wdt = DataType.get_smallest_possible(w_max)
            self.set_nodeattr("weightDataType", wdt.name)

        return DataType[self.get_nodeattr("weightDataType")]

    def get_hw_compatible_threshold_tensor(self, orig_thres_matrix):
        """Convert the original numpy weight matrix orig_weight_matrix into
        a form suitable for passing to the hlslib call:
        * ensure MH % PE == 0
        * for bipolar weights&inputs, ensure thresholds are positive
        * interleave rows between PEs
        * reshape into (PE, TMEM, n_thres_steps) and return
        """
        mh = self.get_nodeattr("MH")
        pe = self.get_nodeattr("PE")
        tmem = mh // pe
        assert mh % pe == 0, "Requirement MH divisable by PE is violated."
        assert (
            orig_thres_matrix.ndim == 2
        ), """Threshold matrix dimension is
        not as expected (2)."""
        n_thres_steps = orig_thres_matrix.shape[1]
        inp_is_bipolar = self.get_input_datatype(0) == DataType["BIPOLAR"]
        wt_is_bipolar = self.get_input_datatype(1) == DataType["BIPOLAR"]
        if inp_is_bipolar and wt_is_bipolar:
            # Bipolar-XNOR nodes accumulate an unsigned popcount, so thresholds
            # reaching HW codegen must be non-negative (a negative threshold means
            # "always fire" and should already have been clipped to 0 by
            # RoundAndClipThresholds). A negative here means the accumulator was
            # minimized as signed (see minimize_accumulator_width) or
            # RoundAndClipThresholds did not run.
            assert (orig_thres_matrix >= 0).all(), (
                "Negative threshold on a bipolar-XNOR node reaching HW codegen; "
                "expected non-negative (unsigned popcount) thresholds. Check that "
                "the accumulator was minimized as unsigned and that "
                "RoundAndClipThresholds ran."
            )
            # ensure all thresholds are integer
            assert (orig_thres_matrix.astype(np.int32) == orig_thres_matrix).all()
        ret = orig_thres_matrix
        # ensure channels = mh , duplicating if necessary
        if ret.shape[0] == 1:
            ret = np.tile(ret, (mh, 1))
        assert ret.shape[0] == mh, "Channels of threshold matrix are not as expected (mh)"
        # distribute rows between PEs
        ret = interleave_matrix_outer_dim_from_partitions(ret, pe)
        assert (
            ret.shape[0] == pe
        ), """First dimension after distribution of the
        rows between PEs is not as expected (pe)"""
        assert (
            ret.shape[1] == tmem
        ), """Second dimension after distribution of the
        rows between PEs is not as expected (tmem)"""
        assert (
            ret.shape[2] == n_thres_steps
        ), """Third dimension after distribution of the
        rows between PEs is not as expected (n_thres_steps)"""
        return ret.reshape(1, pe, tmem, n_thres_steps)

    def get_hw_compatible_weight_tensor(self, orig_weight_matrix):
        """Convert the original numpy weight matrix orig_weight_matrix into
        a form suitable for passing to the hlslib call:
        * ensure MH % PE == 0 and MW % SIMD == 0
        * for bipolar {-1,+1} weights, convert to binary {0, 1}
        * interleave rows between PEs
        * reshape into (1, PE, WMEM, SIMD) and return
        """
        mw = self.get_nodeattr("MW")
        mh = self.get_nodeattr("MH")
        pe = self.get_nodeattr("PE")
        simd = self.get_nodeattr("SIMD")
        wmem = self.calc_wmem()
        assert orig_weight_matrix.shape == (
            mw,
            mh,
        ), """Weights matrix doesn't
        have expected shape (mw, mh)"""
        assert mw % simd == 0, "Requirement MH divisable by SIMD is violated."
        assert mh % pe == 0, "Requirement MH divisable by PE is violated."
        # start by transposing the original weight matrix, since ONNX and
        # finn-hlslib use different assumptions
        # ONNX uses (in_features, out_features) and matmul(x, W)
        # finn-hlslib uses (out_features, in_features) and matmul(W, x)
        ret = orig_weight_matrix.T
        if self.get_input_datatype(1) == DataType["BIPOLAR"]:
            # convert bipolar to binary
            ret = (ret + 1) / 2
        # interleave rows between PEs and reshape
        # distribute rows between PEs
        ret = interleave_matrix_outer_dim_from_partitions(ret, pe)
        # create SIMD as innermost dimension and add a dummy outer dim
        ret = ret.reshape(1, pe, wmem, simd)
        # reverse the SIMD dimension
        ret = np.flip(ret, axis=-1)
        return ret

    def make_weight_file(self, weights, weight_file_mode, weight_file_name):
        """Produce a file containing given weights in appropriate format for this
        layer. This file can be used for either synthesis or run-time reconfig
        of weights.

        Arguments:

        * weights : numpy array with weights to be put into the file
        * weight_file_mode : one of {hls_header, decoupled_verilog_dat,
          decoupled_runtime}
        * weight_file_name : filename for the weight file to be generated

        """
        # convert weights into hlslib/rtllib-compatible format
        weight_tensor = self.get_hw_compatible_weight_tensor(weights)
        export_wdt = self.get_input_datatype(1)
        # get_hw_compatible_weight_tensor encodes bipolar {-1,+1} as {0,1},
        # which is the BINARY domain — use BINARY for value validation in
        # hex packing (.dat) and .npy paths
        if export_wdt == DataType["BIPOLAR"]:
            pack_wdt = DataType["BINARY"]
        else:
            pack_wdt = export_wdt
        if weight_file_mode == "hls_header":
            pe = self.get_nodeattr("PE")
            simd = self.get_nodeattr("SIMD")
            wmem = self.calc_wmem()
            # weight_tensor is (1, PE, WMEM, SIMD) with SIMD flipped (BE convention).
            # Undo the flip to get natural (LE) order, then transpose to (WMEM, PE, SIMD)
            # for aggregate initialization of TW weights[WMEM][PE][SIMD].
            wt = np.flip(weight_tensor, axis=-1)  # undo SIMD flip → natural order
            wt = wt.reshape(pe, wmem, simd)
            wt = np.transpose(wt, (1, 0, 2))  # (WMEM, PE, SIMD)
            weight_hls_code = numpy_to_hls_code(wt, export_wdt, "weights", False, True)
            f_weights = open(weight_file_name, "w")
            f_weights.write(
                "const {} weights[{}][{}][{}] = ".format(
                    hls_datatype_str(export_wdt), wmem, pe, simd
                )
            )
            f_weights.write(weight_hls_code)
            f_weights.close()
        elif "decoupled" in weight_file_mode:
            # create a weight stream for various flavors of internal_decoupled mode:
            # transpose weight tensor from (1, PE, WMEM, SIMD) to (1, WMEM, PE, SIMD)
            weight_tensor_unflipped = np.transpose(weight_tensor, (0, 2, 1, 3))
            # undo SIMD flip for cppsim npy — npy2tensorstream reads in natural
            # LE order, so weights must be in natural SIMD order
            weight_tensor_npy = np.flip(weight_tensor_unflipped, axis=-1)
            # PE flip for saving weights in .dat
            weight_tensor_pe_flipped = np.flip(weight_tensor_unflipped, axis=-2)
            # reshape weight tensor (simd_flipped and pe_flipped) to desired shape
            pe = self.get_nodeattr("PE")
            simd = self.get_nodeattr("SIMD")
            weight_tensor_npy = weight_tensor_npy.reshape(1, -1, pe * simd)
            weight_tensor_npy = weight_tensor_npy.copy()
            # flipped
            weight_tensor_pe_flipped = weight_tensor_pe_flipped.reshape(1, -1, pe * simd)
            weight_tensor_pe_flipped = weight_tensor_pe_flipped.copy()
            # tiling
            tinner = self.get_weight_stream_simd()
            nw = (pe * simd) // tinner  # number of WSIMD-sized sub-tiles per PE*SIMD block
            weight_tensor_npy = weight_tensor_npy.reshape(1, -1, tinner)
            weight_tensor_pe_flipped = weight_tensor_pe_flipped.reshape(1, -1, tinner)
            # The .dat weights are PE-flipped (np.flip axis=-2), which reverses the
            # PE dimension - the same dimension that tiles into sub-tiles. This
            # reverses the order of the NW sub-tiles within each PE group. Undo that
            # by flipping the sub-tile order back (no-op when NW=1).
            weight_tensor_pe_flipped = weight_tensor_pe_flipped.reshape(1, -1, nw, tinner)
            weight_tensor_pe_flipped = np.flip(weight_tensor_pe_flipped, axis=-2)
            weight_tensor_pe_flipped = weight_tensor_pe_flipped.reshape(1, -1, tinner)
            if weight_file_mode == "decoupled_npy":
                # save weight stream into npy for cppsim
                np.save(weight_file_name, weight_tensor_npy)
            elif weight_file_mode == "decoupled_verilog_dat" and (
                self.get_nodeattr("mlo_max_iter") or self.get_nodeattr("mem_mode") == "external_mem"
            ):
                # AXI-MM / fetch_weights path (MLO and external_mem): the external
                # memory image is DMA-word-aligned to match the wrapper VPC, which
                # reads DMA_PE = DATA_BITS // WEIGHT_WIDTH whole elements from the low
                # bits of each DATA_BITS-wide bus word (element 0 at the LSB) and
                # discards the top DATA_BITS % WEIGHT_WIDTH padding bits. Storing one
                # bus word per line (DATA_BITS bits) guarantees no element straddles a
                # bus-word boundary; when WEIGHT_WIDTH divides DATA_BITS this reduces to
                # tight packing (byte-identical to the previous per-group image).
                #
                # IWSIMD is get_fetch_weights_simd(): WSIMD for TH>1, SIMD otherwise.
                # The element order within each IWSIMD group and the per-group
                # ordering depend on how fetch_weights delivers the stream to the MVU:
                #   - TH>1 (tiled MVAU): the stream passes straight through to the tiled
                #     MVU, which expects the PE-flipped, sub-tile-undone ordering.
                #     weight_tensor_pe_flipped is already in IWSIMD-sized chunks
                #     (tinner == WSIMD == IWSIMD).
                #   - TH=1 (standard MVAU): the stream goes through local_weight_buffer,
                #     which distributes consecutive SIMD groups across PE lanes 0..PE-1
                #     (pe-minor) and pairs weight SIMD lane s with activation SIMD lane s.
                #     That reconstruction needs the natural (unflipped) PE/SIMD order.
                # Within a group the VPC's little-endian (element 0 = LSB) consumption
                # reverses the IWSIMD elements, so reverse each group here to build the
                # flat element stream the VPC sees, then pack DMA_PE elements/bus word.
                th = self.get_nodeattr("TH")
                data_bits = DMA_DATA_BITS
                iwsimd = self.get_fetch_weights_simd()
                dma_pe = data_bits // export_wdt.bitwidth()  # whole elements per bus word
                if th > 1:
                    weight_tensor_iwsimd = weight_tensor_pe_flipped
                else:
                    weight_tensor_iwsimd = weight_tensor_unflipped.reshape(1, -1, pe * simd).copy()
                # reverse within each IWSIMD group -> flat VPC little-endian element order
                weight_tensor_iwsimd_groups = weight_tensor_iwsimd.reshape(1, -1, iwsimd)
                flat_elems = weight_tensor_iwsimd_groups[:, :, ::-1].reshape(1, -1)
                # pad the tail up to a whole number of bus words (unused VPC lanes)
                n_elems = flat_elems.shape[1]
                n_words = (n_elems + dma_pe - 1) // dma_pe
                pad_elems = n_words * dma_pe - n_elems
                if pad_elems:
                    flat_elems = np.concatenate(
                        [flat_elems, np.zeros((1, pad_elems), dtype=flat_elems.dtype)], axis=1
                    )
                # one bus word per line: DMA_PE elements packed element-0-at-LSB
                # (reverse_inner=True), top bits zero-padded to DATA_BITS.
                word_groups = flat_elems.reshape(1, n_words, dma_pe)
                word_groups = pack_innermost_dim_as_hex_string(
                    word_groups, pack_wdt, data_bits, reverse_inner=True, prefix=""
                )
                weight_stream = word_groups.flatten().copy()
                with open(weight_file_name, "w") as f:
                    for val in weight_stream:
                        f.write(val + "\n")
            elif weight_file_mode == "decoupled_verilog_dat":
                # convert weight values into hexstring
                weight_width = self.get_instream_width(1)
                if self.get_nodeattr("mem_mode") == "dynamic":
                    weight_width = weight_width * simd
                # pad to nearest 4 bits to get hex strings
                weight_width_padded = roundup_to_integer_multiple(weight_width, 4)
                weight_tensor_pe_flipped = pack_innermost_dim_as_hex_string(
                    weight_tensor_pe_flipped, pack_wdt, weight_width_padded, prefix=""
                )
                # add zeroes to pad out file to 1024 entries
                weight_stream = weight_tensor_pe_flipped.flatten()
                weight_stream = weight_stream.copy()
                if self.get_nodeattr("pumpedMemory"):
                    # if pe = simd = 1, known bug, ask user to increase parallelism
                    if pe == simd == 1:
                        raise Exception(
                            """Pumped memory with pe=simd=1 is not supported.
                            Please increase parallelism."""
                        )
                    split_w_stream = np.zeros([weight_stream.shape[0] * 2], dtype=object)
                    k = 0
                    for i in range(len(weight_stream)):
                        weight = weight_stream[i]
                        split_w_stream[k] = weight[len(weight) // 2 :]
                        split_w_stream[k + 1] = weight[: len(weight) // 2]
                        k += 2
                    weight_stream = split_w_stream
                with open(weight_file_name, "w") as f:
                    for val in weight_stream:
                        f.write(val + "\n")
            elif weight_file_mode == "decoupled_runtime":
                # memstream axi-lite interface will map each mem line to
                # one or multiple 32-bit words
                weight_width = self.get_instream_width(1)
                if self.get_nodeattr("mem_mode") == "dynamic":
                    weight_width = weight_width * simd
                words_per_memwidth = 2 ** math.ceil(math.log2(weight_width / 32))
                if words_per_memwidth < 1:
                    words_per_memwidth = 1
                weight_width_padded = words_per_memwidth * 32
                # first, pack and ensure padding to 32 bits
                weight_tensor_pe_flipped = pack_innermost_dim_as_hex_string(
                    weight_tensor_pe_flipped, pack_wdt, weight_width_padded, prefix=""
                )
                weight_stream = weight_tensor_pe_flipped.flatten()
                weight_stream = weight_stream.copy()
                with open(weight_file_name, "w") as f:
                    for val in weight_stream:
                        # split into groups of 8 hex digits (= 32 bits)
                        words_32b = textwrap.wrap(val, 8)
                        words_32b.reverse()
                        for word_32b in words_32b:
                            f.write(word_32b + "\n")
            else:
                raise Exception("Unknown weight_file_mode")

        else:
            raise Exception("Unknown weight_file_mode")

    def generate_params(self, model, path):
        mem_mode = self.get_nodeattr("mem_mode")
        code_gen_dir = path
        # weights, if not external
        weights = model.get_initializer(self.onnx_node.input[1])
        if weights is not None:
            match mem_mode:
                case "internal_embedded":
                    # save hlslib-compatible weights in params.h
                    weight_filename = "{}/params.h".format(code_gen_dir)
                    self.make_weight_file(weights, "hls_header", weight_filename)
                case "internal_decoupled" | "external" | "external_mem":
                    weight_filename_sim = "{}/input_1.npy".format(code_gen_dir)
                    # save internal_decoupled weights for cppsim
                    self.make_weight_file(weights, "decoupled_npy", weight_filename_sim)
                    # if mem_mode == "internal_decoupled":
                    # also save weights as Verilog .dat file
                    # This file will be ignored when synthesizing UltraScale memory.
                    weight_filename_rtl = "{}/memblock.dat".format(code_gen_dir)
                    self.make_weight_file(weights, "decoupled_verilog_dat", weight_filename_rtl)
        else:
            if mem_mode not in ["external", "dynamic", "external_mem"]:
                raise Exception(
                    """Invalid setting found, weight values not initialized,
                    but neither "external" case nor MLO."""
                )

        # save thresholds in thresh.h
        if len(self.onnx_node.input) > 2:
            thresholds = model.get_initializer(self.onnx_node.input[2])
            if thresholds is not None:
                threshold_tensor = self.get_hw_compatible_threshold_tensor(thresholds)
                # get computed threshold datatype from tensor
                tdt = model.get_tensor_datatype(self.onnx_node.input[2])
                assert np.vectorize(tdt.allowed)(
                    threshold_tensor
                ).all(), "Thresholds in %s can't be expressed with type %s" % (
                    self.onnx_node.name,
                    str(tdt),
                )
                thresholds_hls_code = numpy_to_hls_code(
                    threshold_tensor, tdt, "thresholds", False, True
                )
                # write thresholds into thresh.h
                f_thresh = open("{}/thresh.h".format(code_gen_dir), "w")
                tdt_hls = hls_datatype_str(tdt)
                # use binary to export bipolar activations
                export_odt = self.get_output_datatype()
                if self.get_output_datatype() == DataType["BIPOLAR"]:
                    export_odt = DataType["BINARY"]
                odt_hls = hls_datatype_str(export_odt)
                f_thresh.write(
                    "static ThresholdsActivation<{},{},{},{},{},{},{}> threshs \
                    = ".format(
                        self.calc_tmem(),
                        self.get_nodeattr("PE"),
                        threshold_tensor.shape[-1],
                        tdt_hls,
                        odt_hls,
                        self.get_nodeattr("ActVal"),
                        "comp::less_equal<%s, %s>" % (tdt_hls, tdt_hls),
                    )
                )
                f_thresh.write(thresholds_hls_code)
                f_thresh.close()

    def get_op_and_param_counts(self):
        in_features = self.get_nodeattr("MW")
        out_features = self.get_nodeattr("MH")
        weight_bits = self.get_input_datatype(1).bitwidth()
        inp_bits = self.get_input_datatype(0).bitwidth()
        num_inp_vec = self.get_nodeattr("numInputVectors")
        num_repetitions = int(np.prod(num_inp_vec))
        mac_count = in_features * out_features * num_repetitions
        # cannonicalize op type: highest bitwidth operand first s.t.
        # e.g. mac_8bx4b and mac_4bx8b don't appear as two different op types
        bw1 = min(inp_bits, weight_bits)
        bw2 = max(inp_bits, weight_bits)
        mac_op_type = "op_mac_%dbx%db" % (bw1, bw2)
        weight_param_type = "param_weight_%db" % (weight_bits)
        weight_count = in_features * out_features
        ret_dict = {mac_op_type: mac_count, weight_param_type: weight_count}
        if self.get_nodeattr("noActivation") == 0:
            tdt = DataType[self.get_nodeattr("accDataType")]
            thres_bits = tdt.bitwidth()
            thres_param_type = "param_threshold_%db" % (thres_bits)
            thres_count = out_features
            ret_dict[thres_param_type] = thres_count
        return ret_dict

    def get_verilog_top_module_intf_names(self):
        # intf_names = super().get_verilog_top_module_intf_names()
        intf_names = {}
        intf_names["clk"] = ["ap_clk"]
        intf_names["rst"] = ["ap_rst_n"]
        intf_names["s_axis"] = []
        intf_names["s_axis"].append(("in0_V", self.get_instream_width_padded(0)))
        intf_names["m_axis"] = []
        intf_names["m_axis"].append(("out0_V", self.get_outstream_width_padded(0)))
        intf_names["aximm"] = []
        intf_names["axilite"] = []
        intf_names["ap_none"] = []

        try:
            pumped_compute = self.get_nodeattr("pumpedCompute")
        except AttributeError:
            pumped_compute = 0

        if pumped_compute or self.get_nodeattr("pumpedMemory"):
            intf_names["clk2x"] = ["ap_clk2x"]

        match self.get_nodeattr("mem_mode"):
            case "external_mem":
                intf_names["aximm"].append(("axi_mm", 64))
                if self.get_nodeattr("mlo_max_iter") > 0:
                    intf_names["s_axis"].append(("in_idx0_V", 32))
                    if get_by_name(self.onnx_node.attribute, "address_offset") is not None:
                        intf_names["ap_none"].append("base_address")
            case "dynamic" | "external":
                intf_names["s_axis"].append(("in1_V", self.get_instream_width_padded(1)))
            case "internal_decoupled":
                # only expose axilite interface if attribute is set
                if self.get_nodeattr("runtime_writeable_weights"):
                    intf_names["axilite"] = ["s_axilite"]

        return intf_names

    def generate_infra_hdl(self, fpgapart, clk):
        """Generate the weight-infrastructure HDL (dynamic load / external-memory
        fetch / on-chip memstream) for the streamed weight mem_modes. Shared by
        the HLS and RTL MVAU backends; the compute-core HDL is generated by each
        backend separately (RTLBackend.generate_hdl / HLSBackend codegen)."""
        mem_mode = self.get_nodeattr("mem_mode")
        # Only the on-chip weight memstream has a 2x read port. Elsewhere the
        # exposed ap_clk2x would be left unused, or (with the flat cell of
        # internal_embedded / external) driven twice.
        if self.get_nodeattr("pumpedMemory") and mem_mode != "internal_decoupled":
            raise ValueError(
                "%s: pumpedMemory requires mem_mode internal_decoupled, got '%s'. "
                "There is no on-chip weight memory to clock-pump otherwise."
                % (self.onnx_node.name, mem_mode)
            )

        match mem_mode:
            case "dynamic":
                self.generate_hdl_dynload()
            case "external_mem":
                self.generate_hdl_fetch_weights()
            case "internal_decoupled":
                if self.get_nodeattr("ram_style") == "ultra" and not is_versal(fpgapart):
                    assert (
                        self.get_nodeattr("runtime_writeable_weights") == 1
                    ), """Layer with URAM weights must have runtime_writeable_weights=1
                        if Ultrascale device is targeted."""
                self.generate_hdl_memstream(
                    fpgapart, clk, pumped_memory=self.get_nodeattr("pumpedMemory")
                )

    def generate_hdl_dynload(self):
        """Generate the wrapper of the dynamic weight loader (mem_mode dynamic)."""
        template_path = (
            os.environ["FINN_ROOT"] + "/finn-rtllib/dynload/hdl/dynamic_load_wrapper_template.v"
        )
        mname = self.onnx_node.name
        pe = self.get_nodeattr("PE")
        simd = self.get_nodeattr("SIMD")
        mh = self.get_nodeattr("MH")
        mw = self.get_nodeattr("MW")
        theight = self.get_nodeattr("TH")
        code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen")

        # the tiled core takes WSIMD weights per beat and reuses each tile for TH
        # input vectors, so the loader replays a matrix numInputVectors[-1] / TH
        # times (TH divides it, checked by MVAU_rtl.generate_hdl)
        wsimd = self.get_weight_stream_simd()
        n_inp_vecs = self.get_nodeattr("numInputVectors")[-1]

        code_gen_dict = {
            "$MODULE_NAME$": [mname],
            "$PE$": [str(pe)],
            "$SIMD$": [str(simd)],
            "$MH$": [str(mh)],
            "$MW$": [str(mw)],
            "$WSIMD$": [str(wsimd)],
            "$WEIGHT_WIDTH$": [str(self.get_input_datatype(1).bitwidth())],
            "$N_REPS$": [str(n_inp_vecs // theight)],
        }
        # apply code generation to template
        with open(template_path, "r") as f:
            template_wrapper = f.read()
        for key, value in code_gen_dict.items():
            # transform list into long string separated by '\n'
            code_gen_line = "\n".join(value)
            template_wrapper = template_wrapper.replace(key, code_gen_line)
        with open(
            os.path.join(code_gen_dir, mname + "_dynamic_load_wrapper.v"),
            "w",
        ) as f:
            f.write(template_wrapper)

    def code_generation_ipi(self):
        cmd = []

        #
        # check if additional components are needed
        mem_mode = self.get_nodeattr("mem_mode")
        if mem_mode in ["internal_decoupled", "dynamic", "external_mem"]:
            #
            # Base
            runtime_writeable = self.get_nodeattr("runtime_writeable_weights")
            node_name = self.onnx_node.name
            # create a hierarchy for this layer, with the same port names
            clk_name = self.get_verilog_top_module_intf_names()["clk"][0]
            rst_name = self.get_verilog_top_module_intf_names()["rst"][0]
            dout_name = self.get_verilog_top_module_intf_names()["m_axis"][0][0]
            din_name = self.get_verilog_top_module_intf_names()["s_axis"][0][0]
            cmd.append("create_bd_cell -type hier %s" % node_name)
            # clock and reset
            cmd.append("create_bd_pin -dir I -type clk /%s/%s" % (node_name, clk_name))
            cmd.append("create_bd_pin -dir I -type rst /%s/%s" % (node_name, rst_name))
            # if we need a 2x clock for either compute or memory, instantiate the 2x clk port
            try:
                pumped_compute = self.get_nodeattr("pumpedCompute")
            except AttributeError:
                pumped_compute = 0
            if pumped_compute or self.get_nodeattr("pumpedMemory"):
                clk2x_name = self.get_verilog_top_module_intf_names()["clk2x"][0]
                cmd.append("create_bd_pin -dir I -type clk /%s/%s" % (node_name, clk2x_name))
            else:
                clk2x_name = None
            # streams
            cmd.append(
                "create_bd_intf_pin -mode Master "
                "-vlnv xilinx.com:interface:axis_rtl:1.0 /%s/%s" % (node_name, dout_name)
            )
            cmd.append(
                "create_bd_intf_pin -mode Slave "
                "-vlnv xilinx.com:interface:axis_rtl:1.0 /%s/%s" % (node_name, din_name)
            )

            # Instantiate either the HLS or RTL IP depending on operator
            self.instantiate_ip(cmd)
            code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen")

            match mem_mode:
                #
                # Dynamic loader instantiation
                case "dynamic":
                    # additional dynamic input
                    win_name = self.get_verilog_top_module_intf_names()["s_axis"][1][0]
                    cmd.append(
                        "create_bd_intf_pin -mode Slave "
                        "-vlnv xilinx.com:interface:axis_rtl:1.0 /%s/%s" % (node_name, win_name)
                    )

                    # dynamic loader
                    dyn_rtllib_dir = os.path.join(
                        os.environ["FINN_ROOT"], "finn-rtllib/dynload/hdl/"
                    )
                    file_suffix = "_dynamic_load_wrapper.v"
                    # automatically find memstream verilog component in code generation directory
                    for fname in os.listdir(code_gen_dir):
                        if fname.endswith(file_suffix):
                            strm_tmpl = fname
                    strm_tmpl_name = strm_tmpl[:-2]
                    sourcefiles = [
                        os.path.join(code_gen_dir, strm_tmpl),
                        dyn_rtllib_dir + "dynamic_load.sv",
                    ]
                    if self.get_weight_stream_simd() < self.get_nodeattr("PE") * self.get_nodeattr(
                        "SIMD"
                    ):
                        # the tiled core takes a tile in several beats (genSplit)
                        dwc_rtllib_dir = os.path.join(
                            os.environ["FINN_ROOT"], "finn-rtllib/dwc/hdl/"
                        )
                        sourcefiles += [dwc_rtllib_dir + "vpc.sv", dwc_rtllib_dir + "dwc_axi.sv"]
                    for f in sourcefiles:
                        cmd += ["add_files -norecurse %s" % f]
                    strm_inst = node_name + "_wdynld"
                    strm_out_name = "m_axis_0"

                #
                # Fetch weights instantiation (MLO and tiling)
                case "external_mem":
                    # additional inputs
                    cmd.append(
                        "create_bd_intf_pin -mode Master "
                        "-vlnv xilinx.com:interface:aximm_rtl:1.0 /%s/%s" % (node_name, "axi_mm")
                    )
                    if self.get_nodeattr("mlo_max_iter") > 0:
                        cmd.append(
                            "create_bd_intf_pin -mode Slave "
                            "-vlnv xilinx.com:interface:axis_rtl:1.0 /%s/%s"
                            % (node_name, "in_idx0_V")
                        )

                        if get_by_name(self.onnx_node.attribute, "address_offset") is not None:
                            ba_name = self.get_verilog_top_module_intf_names()["ap_none"][0]
                            cmd.append(
                                "create_bd_pin -dir I -from 63 -to 0 /%s/%s" % (node_name, ba_name)
                            )

                    # instantiate a fetch weights component and connect it to the IP
                    reg_rtllib_dir = os.path.join(os.environ["FINN_ROOT"], "finn-rtllib/skid/")
                    fwg_rtllib_dir = os.path.join(
                        os.environ["FINN_ROOT"], "finn-rtllib/fetch_weights/"
                    )
                    dma_rtllib_dir = os.path.join(os.environ["FINN_ROOT"], "finn-rtllib/cdma/")
                    file_suffix = "_fetch_weights_wrapper.v"
                    # automatically find memstream verilog component in code generation directory
                    for fname in os.listdir(code_gen_dir):
                        if fname.endswith(file_suffix):
                            strm_tmpl = fname
                    strm_tmpl_name = strm_tmpl[:-2]
                    dwc_rtllib_dir = os.path.join(os.environ["FINN_ROOT"], "finn-rtllib/dwc/hdl/")
                    sourcefiles = [
                        os.path.join(code_gen_dir, strm_tmpl),
                        reg_rtllib_dir + "skid.sv",
                        fwg_rtllib_dir + "fetch_weights.sv",
                        fwg_rtllib_dir + "local_weight_buffer.sv",
                        # the wrapper converts the DMA width to the weight width with vpc
                        dwc_rtllib_dir + "vpc.sv",
                    ] + fifo_rtl_files()

                    # add files from cdma dir
                    for file in os.listdir(dma_rtllib_dir):
                        if file.endswith(".sv") or file.endswith(".svh"):
                            sourcefiles.append(os.path.join(dma_rtllib_dir, file))
                    for file in os.listdir(dma_rtllib_dir + "cdma_a/"):
                        if file.endswith(".sv") or file.endswith(".svh"):
                            sourcefiles.append(os.path.join(dma_rtllib_dir + "cdma_a", file))
                    for file in os.listdir(dma_rtllib_dir + "cdma_u/"):
                        if file.endswith(".sv") or file.endswith(".svh"):
                            sourcefiles.append(os.path.join(dma_rtllib_dir + "cdma_u/", file))
                    for file in os.listdir(dma_rtllib_dir + "cdma_x/"):
                        if file.endswith(".sv") or file.endswith(".svh"):
                            sourcefiles.append(os.path.join(dma_rtllib_dir + "cdma_x/", file))
                    for f in sourcefiles:
                        cmd += ["add_files -norecurse %s" % f]
                    strm_inst = node_name + "_fetch_weights"
                    strm_out_name = "out0_V"
                    # update intf dict to remove weights input and replace with index/tap input
                    self.get_verilog_top_module_intf_names()["s_axis"]

                #
                # Memstream instantiation
                case "internal_decoupled":
                    # instantiate a streamer and connect it to the IP
                    axi_dir = os.path.join(os.environ["FINN_ROOT"], "finn-rtllib/axi/hdl/")
                    ms_rtllib_dir = os.path.join(
                        os.environ["FINN_ROOT"], "finn-rtllib/memstream/hdl/"
                    )
                    file_suffix = "_memstream_wrapper.v"
                    # automatically find memstream verilog component in code generation directory
                    for fname in os.listdir(code_gen_dir):
                        if fname.endswith(file_suffix):
                            strm_tmpl = fname
                    strm_tmpl_name = strm_tmpl[:-2]
                    sourcefiles = [
                        os.path.join(code_gen_dir, strm_tmpl),
                        axi_dir + "axilite.sv",
                        ms_rtllib_dir + "memstream_axi.sv",
                        ms_rtllib_dir + "memstream.sv",
                    ]
                    for f in sourcefiles:
                        cmd += ["add_files -norecurse %s" % f]
                    strm_inst = node_name + "_wstrm"
                    strm_out_name = "m_axis_0"

            cmd.append(
                "create_bd_cell -type hier -reference %s /%s/%s"
                % (strm_tmpl_name, node_name, strm_inst)
            )

            #
            # Connect
            match mem_mode:
                case "dynamic":
                    cmd.append(
                        "connect_bd_intf_net [get_bd_intf_pins %s/%s] "
                        "[get_bd_intf_pins %s/%s/s_axis_0]"
                        % (node_name, win_name, node_name, strm_inst)
                    )

                case "external_mem":
                    cmd.append(
                        "connect_bd_intf_net [get_bd_intf_pins %s/%s] "
                        "[get_bd_intf_pins %s/%s/%s]"
                        % (node_name, "axi_mm", node_name, strm_inst, "axi_mm")
                    )
                    if self.get_nodeattr("mlo_max_iter") > 0:
                        cmd.append(
                            "connect_bd_intf_net [get_bd_intf_pins %s/%s] "
                            "[get_bd_intf_pins %s/%s/%s]"
                            % (node_name, "in_idx0_V", node_name, strm_inst, "in_idx0_V")
                        )

                        if get_by_name(self.onnx_node.attribute, "address_offset") is not None:
                            cmd.append(
                                "connect_bd_net [get_bd_pins %s/%s] "
                                "[get_bd_pins %s/%s/%s]"
                                % (node_name, "base_address", node_name, strm_inst, "base_address")
                            )

            cmd.append(
                "connect_bd_intf_net [get_bd_intf_pins %s/%s/%s] "
                "[get_bd_intf_pins %s/%s/in1_V]"
                % (node_name, strm_inst, strm_out_name, node_name, node_name)
            )
            cmd.append(
                "connect_bd_net [get_bd_pins %s/%s] [get_bd_pins %s/%s/ap_rst_n]"
                % (node_name, rst_name, node_name, strm_inst)
            )
            cmd.append(
                "connect_bd_net [get_bd_pins %s/%s] [get_bd_pins %s/%s/ap_clk]"
                % (node_name, clk_name, node_name, strm_inst)
            )

            # if using 2x pumped memory, connect the memstreamer's 2x clk input
            # to the 2x clock port. otherwise connect it to the regular clock port.
            if mem_mode == "internal_decoupled":
                if self.get_nodeattr("pumpedMemory"):
                    cmd.append(
                        "connect_bd_net [get_bd_pins %s/%s] [get_bd_pins %s/%s/ap_clk2x]"
                        % (node_name, clk2x_name, node_name, strm_inst)
                    )
                else:
                    cmd.append(
                        "connect_bd_net [get_bd_pins %s/%s] [get_bd_pins %s/%s/ap_clk2x]"
                        % (node_name, clk_name, node_name, strm_inst)
                    )
                # runtime writeable weights (skip for MLO nodes)
                if runtime_writeable and not self.get_nodeattr("mlo_max_iter"):
                    axilite_name = self.get_verilog_top_module_intf_names()["axilite"][0]
                    cmd.append(
                        "create_bd_intf_pin -mode Slave "
                        "-vlnv xilinx.com:interface:aximm_rtl:1.0 /%s/%s"
                        % (node_name, axilite_name)
                    )
                    cmd.append(
                        "connect_bd_intf_net [get_bd_intf_pins %s/%s] "
                        "[get_bd_intf_pins %s/%s/%s]"
                        % (node_name, axilite_name, node_name, strm_inst, axilite_name)
                    )
                    # TODO calculate and pass in segment size here
                    cmd.append("assign_bd_address")

            cmd.append(
                "connect_bd_net [get_bd_pins %s/%s] [get_bd_pins %s/%s/%s]"
                % (node_name, rst_name, node_name, node_name, rst_name)
            )
            cmd.append(
                "connect_bd_net [get_bd_pins %s/%s] [get_bd_pins %s/%s/%s]"
                % (node_name, clk_name, node_name, node_name, clk_name)
            )
            cmd.append(
                "connect_bd_intf_net [get_bd_intf_pins %s/%s] "
                "[get_bd_intf_pins %s/%s/%s]"
                % (node_name, din_name, node_name, node_name, din_name)
            )
            cmd.append(
                "connect_bd_intf_net [get_bd_intf_pins %s/%s] "
                "[get_bd_intf_pins %s/%s/%s]"
                % (node_name, dout_name, node_name, node_name, dout_name)
            )

            # save bd
            cmd.append("save_bd_design")

        elif mem_mode in ["internal_embedded", "external"]:
            # base class impl sufficient for internal_embedded/external modes
            self.instantiate_ip(cmd)

        else:
            raise Exception("Unrecognized mem_mode for MatrixVectorActivation")

        return cmd

    def get_tav_io_dict(self):
        io_dict = super().get_tav_io_dict()
        # a dynamic node's rtlsim is the bare MVU without its dynamic_load, so
        # its in1 also takes one weight tile per compute cycle
        if self.get_nodeattr("mem_mode") in ["internal_decoupled", "external", "dynamic"]:
            n_weight_inps = self.calc_wmem()
            num_w_reps = int(np.prod(self.get_nodeattr("numInputVectors")))
            io_dict["inputs"]["in1"] = [i for i in range(num_w_reps * n_weight_inps)]
        return io_dict

    def derive_token_access_vectors(self, strategy):
        super().derive_token_access_vectors(strategy)
        if self.get_nodeattr("mem_mode") == "dynamic":
            # Add the TAV row of the streamed second operand. Both
            # characterizations describe only in0 and out0. In hardware, in1 feeds
            # ``dynamic_load``, which buffers one ``MW x MH`` matrix
            # (``MW * MH / PE`` words) in one of two banks and replays it for
            # ``numInputVectors[-1]`` input vectors. So in1 is read as one burst of
            # a matrix, one word per cycle, at the start of the in0 reads of every
            # ``numInputVectors[-1]`` vectors. The row is placed modulo the period,
            # like the tree models, and stored after the in0 row, the order
            # ``stream_curves`` binds rows in.
            rows = np.atleast_2d(load_tav_npy(self.get_nodeattr("io_chrc_in")))
            cum0 = rows[0].astype(np.int64)
            period = cum0.shape[0] // 2
            n_reps = self.get_nodeattr("numInputVectors")[-1]
            n_mats = int(np.prod(self.get_nodeattr("numInputVectors"))) // n_reps
            burst = self.get_nodeattr("MW") * self.get_nodeattr("MH") // self.get_nodeattr("PE")
            sf = self.get_nodeattr("MW") // self.get_nodeattr("SIMD")
            # cycle of the first in0 read of each matrix's vectors in the first period
            first = np.arange(n_mats) * n_reps * sf + 1
            starts = np.searchsorted(cum0[:period], first, side="left")
            rd = np.zeros(period, dtype=np.int64)
            # add rather than set, so the count stays exact even if bursts overlap
            np.add.at(rd, ((starts[:, None] + np.arange(burst)[None, :]) % period).ravel(), 1)
            cum1 = np.cumsum(np.tile(rd, 2))
            save = np.stack([cum0, cum1]).astype(np.int32)
            self.set_nodeattr("io_chrc_in", save_tav_npy(self, "io_chrc_in", save))

    def get_weight_mem_bytes(self):
        """Return (size, offs) in bytes for one layer's weight matrix.
        The DDR image is DMA-word-aligned: each DATA_BITS-wide bus word holds
        DMA_PE = DATA_BITS // WEIGHT_WIDTH whole elements (top bits zero-padded),
        so the per-layer size is ceil(MH*MW / DMA_PE) bus words. That is already
        bus-aligned, so offs == size == LAYER_OFFS in fetch_weights.sv."""
        data_bits = DMA_DATA_BITS
        weight_width = self.get_input_datatype(1).bitwidth()
        dma_pe = data_bits // weight_width  # whole elements per bus word
        n_elems = self.get_nodeattr("MH") * self.get_nodeattr("MW")
        n_words = roundup_to_integer_multiple(n_elems, dma_pe) // dma_pe
        size = n_words * (data_bits // 8)
        offs = size  # already AXI bus-width aligned
        return size, offs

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
from abc import abstractmethod
from qonnx.custom_op.base import CustomOp
from qonnx.util.basic import get_by_name, roundup_to_integer_multiple

from finn import xsi
from finn.transformation.fpgadataflow.fifo_sizing.tav import save_tav_npy
from finn.transformation.fpgadataflow.fifo_sizing.tree_models.base import get_tree_model
from finn.util.basic import get_watchdog_timeout_cycles, is_versal
from finn.util.mlo import DMA_DATA_BITS

# loads finn_xsi on first use; raises with xsi.unavailable_reason() if it cannot
finnxsi = xsi

# Clock period (ns) up to which the on-chip memstream selects its high-performance
# implementation by default, i.e. for target clocks of at least 400 MHz.
MEMSTREAM_HIGH_PERFORMANCE_MAX_CLK_NS = 2.5


class HWCustomOp(CustomOp):
    """HWCustomOp class all custom ops that can be implemented with either
    HLS or RTL backend are based on. Contains different functions every fpgadataflow
    custom node should have. Some as abstract methods, these have to be filled
    when writing a new fpgadataflow custom op node."""

    # Whether execute_node simulates the node in exec_mode cppsim (HLS) and
    # rtlsim. finn.core.onnx_exec.execute_onnx checks that it did. False for
    # ops that are transparent to node-by-node execution, e.g. FIFOs.
    node_simulation: bool = True

    def __init__(self, onnx_node, **kwargs):
        super().__init__(onnx_node, **kwargs)
        self.code_gen_dict = {}

    def get_nodeattr_types(self):
        return {
            "backend": ("s", True, "fpgadataflow"),
            "preferred_impl_style": ("s", False, "", {"", "hls", "rtl"}),
            "code_gen_dir_ipgen": ("s", False, ""),
            "ipgen_path": ("s", False, ""),
            "ip_path": ("s", False, ""),
            "ip_vlnv": ("s", False, ""),
            "exec_mode": ("s", False, "", {"", "rtlsim", "cppsim"}),
            "cycles_rtlsim": ("i", False, 0),
            "cycles_estimate": ("i", False, 0),
            "rtlsim_trace": ("s", False, ""),
            "res_estimate": ("s", False, ""),
            "res_synth": ("s", False, ""),
            "rtlsim_so": ("s", False, ""),
            # partitioning info
            # ID of SLR to which the Op is attached in Vitis builds
            # Set to -1 as 'don't care'
            "slr": ("i", False, -1),
            # Vitis memory port to which any AXI-MM interface
            # of this Op should be attached in Vitis builds
            # E.g.: "DDR[0]", "HBM[0]", "PLRAM[0]"
            "mem_port": ("s", False, ""),
            # Partition to which the Op belongs; all Ops with the
            # same partition_id are stitched together
            # Users should avoid setting this attribute manually
            # and instead use the floorplan transform to set
            # partition IDs from Vitis design rules and SLR IDs
            "partition_id": ("i", False, 0),
            # ID of FPGA device to which this Op is allocated, in
            # a multi-FPGA setting
            "device_id": ("i", False, 0),
            # input and output FIFO depths for multi-I/O nodes
            "inFIFODepths": ("ints", False, [2]),
            "outFIFODepths": ("ints", False, [2]),
            "output_hook": ("s", False, ""),
            # Token access vectors used for analytical FIFO sizing: the
            # accumulated characteristic function over two periods, of shape
            # (n_streams, 2*period). The arrays are offloaded to sidecar .npy.gz
            # files (see save_tav_npy()) because for large periods they would
            # blow the ONNX ModelProto past protobuf's 2GB limit, so these
            # attrs hold a path to the sidecar rather than the array itself.
            "io_chrc_in": ("s", False, ""),
            "io_chrc_out": ("s", False, ""),
            # the period for which the characterization was run
            "io_chrc_period": ("i", False, 0),
            # MLO max iterations
            "mlo_max_iter": ("i", False, 0),
            # Implementation of the on-chip memstream of a decoupled parameter
            # memory: "on" selects the credit-buffered high-performance variant
            # (best Fmax, ~1 LUT per stream bit), "off" the lean one stalling
            # the data within the memory. "auto" decides by the target clock,
            # see get_mem_high_performance().
            "mem_high_performance": ("s", False, "auto", {"auto", "on", "off"}),
            "address_offset": ("i", False, 0),
        }

    def make_shape_compatible_op(self, model):
        oshape = self.get_normal_output_shape()
        # implement tensor with correct shape
        return super().make_const_shape_op(oshape)

    def get_verilog_top_module_name(self):
        "Return the Verilog top module name for this node."

        node = self.onnx_node
        prefixed_top_name = node.name

        return prefixed_top_name

    def get_xdc_files(self) -> list[tuple[str, str]]:
        """Module-specific implementation constraints of the node's hardware, as
        pairs (absolute path of an XDC file, name of the HDL module it applies to).

        CreateStitchedIP adds each file to the stitching project and packages it
        with the stitched IP, scoped to the module (SCOPED_TO_REF) and for
        implementation only (USED_IN implementation): Vivado reads it once for every
        instance of the module, with the instance as current instance, in the
        stitching project (run_pnr) and in every design that integrates the IP.

        Return a file only in configurations whose hardware contains the module and
        the objects its constraints select. The constraints should not use -quiet,
        so that a miss, e.g. after a change of the HDL, shows up as a warning
        rather than going unnoticed. A module gets at most one file."""
        return []

    def get_verilog_top_module_intf_names(self):
        """Return a dict of names of input and output interfaces.
        The keys reflect the protocols each interface implements:
        'clk', 'rst', 'm_axis', 's_axis', 'aximm', 'axilite'.
        Values are lists of tuples (axis, aximm) or names (axilite):
        'axis' tuples correspond to the list of node inputs in order,
        each tuple is (interface_name, interface_width_bits).
        axilite always assumed to be 32 bits and is not tuple (name only).
        Each block must have at most one aximm and one axilite."""
        node = self.onnx_node
        intf_names = {}
        intf_names["clk"] = ["ap_clk"]
        intf_names["rst"] = ["ap_rst_n"]
        intf_names["s_axis"] = []
        for i in range(len(node.input)):
            # not every node input will result in an interface of the produced HW
            # filter out inputs that have no stream width associated with them
            width = self.get_instream_width_padded(i)
            if width != 0:
                intf_names["s_axis"].append(("in%d_V" % (i), self.get_instream_width_padded(i)))
        intf_names["m_axis"] = []
        for i in range(len(node.output)):
            intf_names["m_axis"].append(("out%d_V" % (i), self.get_outstream_width_padded(i)))
        intf_names["aximm"] = []
        intf_names["axilite"] = []
        intf_names["ap_none"] = []
        return intf_names

    def get_rtlsim(self):
        """Return a xsi wrapper for the emulation library
        for this node."""

        rtlsim_so = self.get_nodeattr("rtlsim_so")
        assert os.path.isfile(rtlsim_so), "Cannot find rtlsim library."

        sim_base, sim_rel = rtlsim_so.split("xsim.dir")
        sim_rel = "xsim.dir" + sim_rel
        # pass in correct tracefile from attribute
        tracefile = self.get_nodeattr("rtlsim_trace")
        if tracefile == "default":
            tracefile = self.onnx_node.name + ".wdb"
        sim = finnxsi.load_sim_obj(sim_base, sim_rel, tracefile)

        return sim

    def close_rtlsim(self, sim):
        "Close and free up resources for rtlsim."
        finnxsi.close_rtlsim(sim)

    def node_res_estimation(self, fpgapart):
        """Returns summarized resource estimation of BRAMs and LUTs
        of the node as a dictionary."""
        ret = dict()
        ret["BRAM_18K"] = self.bram_estimation(fpgapart)
        ret["BRAM_efficiency"] = self.bram_efficiency_estimation(fpgapart)
        ret["LUT"] = self.lut_estimation(fpgapart)
        ret["URAM"] = self.uram_estimation(fpgapart)
        ret["URAM_efficiency"] = self.uram_efficiency_estimation(fpgapart)
        ret["DSP"] = self.dsp_estimation(fpgapart)
        return ret

    def bram_efficiency_estimation(self, fpgapart):
        """Function for BRAM efficiency estimation: actual parameter storage
        needed divided by the allocated BRAM storage (from estimation)"""
        return 1

    def uram_efficiency_estimation(self, fpgapart):
        """Function for URAM efficiency estimation: actual parameter storage
        needed divided by the allocated URAM storage (from estimation)."""
        return 1

    def bram_estimation(self, fpgapart):
        """Function for BRAM resource estimation, is member function of
        HWCustomOp class but has to be filled by every node"""
        return 0

    def uram_estimation(self, fpgapart):
        """Function for UltraRAM resource estimation, is member function of
        HWCustomOp class but has to be filled by every node"""
        return 0

    def lut_estimation(self, fpgapart):
        """Function for LUT resource estimation, is member function of
        HWCustomOp class but has to be filled by every node"""
        return 0

    def dsp_estimation(self, fpgapart):
        """Function for DSP resource estimation, is member function of
        HWCustomOp class but has to be filled by every node"""
        return 0

    def get_exp_cycles(self):
        """Function for estimation of expected cycles for set folding,
        is member function of HWCustomOp class but has to be filled
        by every node"""
        return 0

    def get_op_and_param_counts(self):
        """Return a dictionary with number of ops needed per inference for
        this layer as well as parameter count (weights, thresholds, etc.).
        Entries should be in the format:
        {op_<optype> : <count>, param_<paramtype>: <count>}."""
        return {}

    def reset_rtlsim(self, sim):
        """Sets reset input in finnxsi to zero, toggles the clock and set it
        back to one"""
        finnxsi.reset_rtlsim(sim)

    def rtlsim_multi_io(self, sim, io_dict, sname="_V", batch_size=1):
        "Run rtlsim for this node, supports multiple i/o streams."
        num_out_values = self.get_number_output_values()
        # multi-output nodes report a per-stream dict; single-output an int
        if isinstance(num_out_values, dict):
            num_out_values = {k: v * batch_size for k, v in num_out_values.items()}
        else:
            num_out_values = num_out_values * batch_size
        # LIVENESS_THRESHOLD can only increase the expected cycle count.
        exp_cycles = self.get_exp_cycles()
        effective_threshold = get_watchdog_timeout_cycles(exp_cycles)
        total_cycle_count = finnxsi.rtlsim_multi_io(
            sim,
            io_dict,
            num_out_values,
            sname=sname,
            liveness_threshold=effective_threshold,
            liveness_estimate=exp_cycles,
        )

        self.set_nodeattr("cycles_rtlsim", total_cycle_count)

    def verify_node(self):
        """Can be implemented to verify that all attributes the node needs
        are there and that particular attributes are set correctly. Can also
        check if the number of inputs is equal to the expected number."""
        pass

    def generate_params(self, model, path, fpgapart=None):
        """Function to generate parameters (i.e. weights and thresholds),
        is member function of HWCustomOp class but has to be filled
        by every node that needs to generate parameters.

        ``fpgapart`` is optional and only consumed by nodes whose parameter
        layout depends on the target device (e.g. Requant, which resolves the
        DSP version from it). Overrides that don't need it may keep the shorter
        ``(model, path)`` signature."""
        pass

    def get_number_output_values(self):
        """Function to get the number of expected output values,
        is member function of HWCustomOp class but has to be filled
        by every node."""
        return np.prod(self.get_folded_output_shape()[:-1])

    @abstractmethod
    def get_input_datatype(self, ind=0):
        """Returns FINN DataType of input stream ind."""

    @abstractmethod
    def get_output_datatype(self, ind=0):
        """Returns FINN DataType of output stream ind."""

    # Shapes are tuples; ONNX ints attributes and qonnx tensor shapes are lists,
    # so implementations convert them (refs #57).

    @abstractmethod
    def get_normal_input_shape(self, ind: int = 0) -> tuple[int, ...]:
        """Returns normal input shape if implemented."""

    @abstractmethod
    def get_normal_output_shape(self, ind: int = 0) -> tuple[int, ...]:
        """Returns normal output shape if implemented."""

    @abstractmethod
    def get_folded_input_shape(self, ind: int = 0) -> tuple[int, ...]:
        """Returns folded input shape (according to synapse folding), if implemented."""

    @abstractmethod
    def get_folded_output_shape(self, ind: int = 0) -> tuple[int, ...]:
        """Returns folded output shape (according to neuron folding), if implemented."""

    @abstractmethod
    def get_instream_width(self, ind=0):
        """Returns input stream width, if implemented."""

    @abstractmethod
    def get_outstream_width(self, ind=0):
        """Returns output stream width, if implemented."""

    def get_instream_width_padded(self, ind=0):
        """Returns input stream width padded to a multiple of 8. This is required
        by the AXI Stream spec."""
        in_width = self.get_instream_width(ind=ind)
        if in_width != 0:
            return roundup_to_integer_multiple(in_width, 8)
        else:
            return 0

    def get_outstream_width_padded(self, ind=0):
        """Returns output stream width padded to a multiple of 8. This is required
        by the AXI Stream spec."""
        out_width = self.get_outstream_width(ind=ind)
        return roundup_to_integer_multiple(out_width, 8)

    def derive_token_access_vectors(self, strategy):
        """Derive the token access vectors of this node and store them in
        ``io_chrc_in``/``io_chrc_out``.

        With ``strategy="tree_model"`` they come from the node's tree model if
        it has one, otherwise (and with ``strategy="rtlsim"``) from rtlsim of the
        node in isolation, driven with ``get_tav_io_dict``."""
        tree = get_tree_model(self) if strategy == "tree_model" else None
        if tree is not None:
            self.derive_token_access_vectors_using_tree_model(tree)
        else:
            self.derive_token_access_vectors_using_rtlsim()

    def get_tav_io_dict(self):
        """The rtlsim stimulus for one period of characterization, in the
        ``io_dict`` format of ``rtlsim_multi_io``. By default ``in0`` gets one
        folded input frame and ``out0`` is drained. Nodes that need other
        streams fed or drained to keep running override this."""
        n_inps = np.prod(self.get_folded_input_shape()[:-1])
        return {
            "inputs": {"in0": [i for i in range(n_inps)]},
            "outputs": {"out0": []},
        }

    def derive_token_access_vectors_using_tree_model(self, chr_node):
        """Store the token access vectors of the schedule tree ``chr_node``
        (see ``get_tree_model``)."""
        # The schedule is run-length encoded, so both periods come from one
        # np.repeat plus one cumsum rather than a Python loop per cycle -- the
        # difference between milliseconds and a second on a 400k-cycle period.
        #
        # The tree is taken as-is, with no post-hoc shift applied on top of it.
        # Each tree model expresses its own operator's wind-up, so a correction
        # here would double-count it: shifting a read to the head and deducting
        # one from the tail leaves the node delivering one token per period fewer
        # than it consumes, and the sizer's steady-state occupancy accumulates
        # that deficit on every frame. A node whose wind-up is wrong is fixed in
        # its own tree model.
        cum = chr_node.cumulative(periods=2)
        period = cum.shape[0] // 2
        self.set_nodeattr("io_chrc_period", period)
        for name, col in (("io_chrc_in", 0), ("io_chrc_out", 1)):
            arr = np.empty((1, cum.shape[0]), dtype=np.int32)
            arr[0, :] = cum[:, col]
            path = save_tav_npy(self, name, arr)
            self.set_nodeattr(name, path)
        return

    def supports_memstream(self) -> bool:
        """Whether this layer can stream parameters from an on-chip memstream."""
        ops = ["MVAU_hls", "MVAU_rtl", "VVAU_hls", "VVAU_rtl", "Requant_rtl"]
        return self.onnx_node.op_type in ops or self.onnx_node.op_type.startswith("Elementwise")

    def get_mem_high_performance(self, clk_ns: float, pumped_memory: int = 0) -> int:
        """Resolve the mem_high_performance attribute to the HIGH_PERFORMANCE
        parameter (0 or 1) of the memstream. In "auto" mode, the high-performance
        implementation is chosen for memstream clocks of at least 400 MHz. A
        pumped memory runs on the doubled clock."""
        mode = self.get_nodeattr("mem_high_performance")
        if mode == "auto":
            mem_clk_ns = clk_ns / 2 if pumped_memory else clk_ns
            return int(mem_clk_ns <= MEMSTREAM_HIGH_PERFORMANCE_MAX_CLK_NS)
        return int(mode == "on")

    def generate_hdl_memstream(
        self,
        fpgapart,
        clk,
        pumped_memory=0,
        name=None,
        depth=None,
        width=None,
        init_file=None,
        ram_style=None,
    ):
        """Helper function to generate verilog code for memstream component.
        Currently utilized by MVAU, VVAU, Elementwise and RTL
        Requant layers. The target clock period clk (ns) resolves an "auto"
        mem_high_performance attribute.

        By default a single memstream wrapper named after the node is emitted,
        with depth/width/init_file/ram_style derived from the node. Callers that
        need more than one memstreamer (e.g. RTL Requant streams scale and bias
        separately) can pass explicit ``name``, ``depth``, ``width``,
        ``init_file`` and ``ram_style`` to emit a named streamer without relying
        on the op-specific defaults."""
        if self.supports_memstream():
            template_path = (
                os.environ["FINN_ROOT"] + "/finn-rtllib/memstream/hdl/memstream_wrapper_template.v"
            )
            mname = name if name is not None else self.onnx_node.name
            sets = 1
            mlo_max_iter = self.get_nodeattr("mlo_max_iter")
            if mlo_max_iter:
                sets = mlo_max_iter
            code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen")
            if depth is None:
                if self.onnx_node.op_type.startswith("MVAU"):
                    # one memory line per WSIMD-wide weight sub-tile, i.e.
                    # NW = PE*SIMD/WSIMD lines per WMEM entry (NW < TH if TH
                    # does not divide PE*SIMD, NW = 1 for TH = 1)
                    pe_simd = self.get_nodeattr("PE") * self.get_nodeattr("SIMD")
                    depth = self.calc_wmem() * (pe_simd // self.get_weight_stream_simd())
                else:
                    depth = self.calc_wmem()
            if width is None:
                width = self.get_instream_width_padded(1)
            if ram_style is None:
                ram_style = self.get_nodeattr("ram_style")
            if init_file is None:
                init_file = code_gen_dir + "/memblock.dat"
            if ram_style == "ultra" and not is_versal(fpgapart):
                init_file = ""
            code_gen_dict = {
                "$MODULE_NAME$": [mname],
                "$SETS$": [str(sets)],
                "$DEPTH$": [str(depth)],
                "$WIDTH$": [str(width)],
                "$INIT_FILE$": [init_file],
                "$RAM_STYLE$": [ram_style],
                "$PUMPED_MEMORY$": [str(pumped_memory)],
                "$HIGH_PERFORMANCE$": [str(self.get_mem_high_performance(clk, pumped_memory))],
            }
            # apply code generation to template
            with open(template_path, "r") as f:
                template_wrapper = f.read()
            for key, value in code_gen_dict.items():
                # transform list into long string separated by '\n'
                code_gen_line = "\n".join(value)
                template_wrapper = template_wrapper.replace(key, code_gen_line)
            with open(
                os.path.join(code_gen_dir, mname + "_memstream_wrapper.v"),
                "w",
            ) as f:
                f.write(template_wrapper)
        else:
            pass

    def generate_hdl_fetch_weights(self):
        """Helper function to generate verilog code for fetch_weights component.
        Currently utilized by MVAU."""
        ops = ["MVAU_hls", "MVAU_rtl"]
        if self.onnx_node.op_type in ops or self.onnx_node.op_type.startswith("Elementwise"):
            template_path = (
                os.environ["FINN_ROOT"] + "/finn-rtllib/fetch_weights/fetch_weights_wrapper.v"
            )
            mname = self.onnx_node.name
            wdt = self.get_input_datatype(1)
            if self.onnx_node.op_type in ops:
                mw = self.get_nodeattr("MW")
                mh = self.get_nodeattr("MH")
                pe = self.get_nodeattr("PE")
                simd = self.get_nodeattr("SIMD")
                theight = self.get_nodeattr("TH")
                iwsimd = self.get_fetch_weights_simd()
                n_reps = np.prod(self.get_nodeattr("numInputVectors")) // theight
                en_mlo = "EN_MLO" if self.get_nodeattr("mlo_max_iter") else "NO_MLO"
            else:
                # Eltwise layers only have one parallelism parameter
                mw = 1
                mh = self.get_nodeattr("rhs_shape")[-1]
                pe = self.get_nodeattr("PE")
                simd = 1
                # TODO use broadcast rhs shape here
                n_reps = np.prod(self.get_nodeattr("rhs_shape")[:-1])
                theight = 1
                iwsimd = simd
                en_mlo = "EN_MLO" if self.get_nodeattr("mlo_max_iter") else "NO_MLO"
            # upper bound on how many layers can be supported, set to 64 for now
            n_max_layers = 64
            code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen")

            code_gen_dict = {
                "$MODULE_NAME_AXI_WRAPPER$": [mname + "_fetch_weights_wrapper"],
                "$MW$": [str(mw)],
                "$MH$": [str(mh)],
                "$PE$": [str(pe)],
                "$SIMD$": [str(simd)],
                "$N_REPS$": [str(n_reps)],
                "$WEIGHT_WIDTH$": [str(wdt.bitwidth())],
                "$DATA_BITS$": [str(DMA_DATA_BITS)],
                "$N_LAYERS$": [str(n_max_layers)],
                "$TH$": [str(theight)],
                "$WSIMD$": [str(iwsimd)],
                "$EN_MLO$": [en_mlo],
                "$ADDRESS_OFFSET$": [str(self.get_nodeattr("address_offset"))],
            }
            # apply code generation to template
            with open(template_path, "r") as f:
                template_wrapper = f.read()
            for key, value in code_gen_dict.items():
                # transform list into long string separated by '\n'
                code_gen_line = "\n".join(value)
                template_wrapper = template_wrapper.replace(key, code_gen_line)
            # DDR exposes a runtime base_address port; HBM leaves the macro undefined
            # so the port is dropped and the streamer reads from address 0.
            if get_by_name(self.onnx_node.attribute, "address_offset") is not None:
                template_wrapper = "`define HAS_BASE_ADDRESS\n" + template_wrapper
            with open(
                os.path.join(code_gen_dir, mname + "_fetch_weights_wrapper.v"),
                "w",
            ) as f:
                f.write(template_wrapper)
        else:
            pass

    def generate_hdl_dynload(self):
        template_path = (
            os.environ["FINN_ROOT"] + "/finn-rtllib/dynload/hdl/dynamic_load_wrapper_template.v"
        )
        mname = self.onnx_node.name
        pe = self.get_nodeattr("PE")
        simd = self.get_nodeattr("SIMD")
        mh = self.get_nodeattr("MH")
        mw = self.get_nodeattr("MW")
        code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen")

        code_gen_dict = {
            "$MODULE_NAME$": [mname],
            "$PE$": [str(pe)],
            "$SIMD$": [str(simd)],
            "$MH$": [str(mh)],
            "$MW$": [str(mw)],
            "$WEIGHT_WIDTH$": [str(self.get_input_datatype(1).bitwidth())],
            "$N_REPS$": [str(self.get_nodeattr("numInputVectors")[-1])],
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

    def derive_token_access_vectors_using_rtlsim(self, pre_hook=None, periods_to_simulate=5):
        """Derive the token access vectors for this node using rtlsim, driven
        with ``get_tav_io_dict`` repeated for ``periods_to_simulate`` periods.

        Args:
            pre_hook: Optional callable that takes sim as argument, called after
                      reset_rtlsim but before running the simulation. Used by
                      FINNLoop to initialize MLO state.
            periods_to_simulate: how many frames to drive. Five by default, of
                      which the middle two are stored: the first frame carries
                      the node's wind-up (pipeline fill, weight priming) and the
                      last its drain, and neither belongs in a schedule the
                      sizer reads as periodic. One frame stores that frame
                      repeated instead, for an operator with no periodic steady
                      state to find -- see ``FINNLoop``.
        """
        periods_to_store = 2

        # ensure rtlsim is ready
        if self.get_nodeattr("rtlsim_so") == "":
            self.prepare_rtlsim()

        assert self.get_nodeattr("rtlsim_so") != "", "rtlsim not ready for " + self.onnx_node.name

        sim = self.get_rtlsim()
        io_dict = self.get_tav_io_dict()
        for input_key in io_dict["inputs"]:
            io_dict["inputs"][input_key] = io_dict["inputs"][input_key] * periods_to_simulate

        # extra dicts to keep track of cycle-by-cycle transaction behavior
        # note that we restrict key names to filter out weight streams etc
        txns_in = {key: [] for (key, value) in io_dict["inputs"].items() if "in0" in key}
        txns_out = {key: [] for (key, value) in io_dict["outputs"].items() if "out0" in key}
        # signal name, note no underscore at the end (new finnxsi behavior)
        sname = "_V"
        self.reset_rtlsim(sim)
        if pre_hook is not None:
            pre_hook(sim)

        # create stream tracers for all input and output streams
        for k in txns_in.keys():
            txns_in[k] = sim.trace_stream(k + sname)
        for k in txns_out.keys():
            txns_out[k] = sim.trace_stream(k + sname)

        try:
            self.rtlsim_multi_io(sim, io_dict, sname="_V", batch_size=periods_to_simulate)
        finally:
            # Assert sim_finish to trigger $finish so that SystemVerilog final
            # blocks execute, which flush and close the fifo_gauge log files and
            # the waveform. The stream tracers keep their contents afterwards.
            self.close_rtlsim(sim)

        total_cycle_count = self.get_nodeattr("cycles_rtlsim")

        # call str() on stream tracers to get their outputs, and convert
        # to list of ints
        for k, v in txns_in.items():
            txns_in[k] = [int(c) for c in str(v)]
        for k, v in txns_out.items():
            txns_out[k] = [int(c) for c in str(v)]

        period = total_cycle_count // periods_to_simulate
        # one period, as in the tree model path -- the stored vectors hold two
        self.set_nodeattr("io_chrc_period", period)
        #: the stored window is the last two periods before the drain, i.e. the
        #: middle two of the default five. With a single simulated frame it is
        #: period 0, wrapped to fill both stored periods.
        store_from = max(0, periods_to_simulate - 3) * period
        span = period * periods_to_store
        wrap = period * periods_to_simulate

        def accumulate_char_fxn(chrc, start, span, wrap):
            """Cumulative token count over ``span`` cycles from cycle ``start``.

            Indices wrap at ``wrap`` -- the whole simulated window -- so that one
            simulated frame is replicated to fill the two stored periods. With
            the default five frames the window lies inside the trace and nothing
            wraps.
            """
            idx = (start + np.arange(span)) % wrap
            return np.cumsum(np.asarray(chrc)[idx]).astype(np.int32)

        all_txns_in = np.empty((len(txns_in.keys()), period * periods_to_store), dtype=np.int32)
        all_txns_out = np.empty((len(txns_out.keys()), period * periods_to_store), dtype=np.int32)
        for in_idx, in_strm_nm in enumerate(txns_in.keys()):
            txn_in = txns_in[in_strm_nm]
            # the trace must cover every simulated period, since the stored
            # window is indexed modulo that length
            if len(txn_in) < wrap:
                txn_in += [0 for x in range(wrap - len(txn_in))]
            txn_in = accumulate_char_fxn(txn_in, store_from, span, wrap)
            all_txns_in[in_idx, :] = txn_in

        for out_idx, out_strm_nm in enumerate(txns_out.keys()):
            txn_out = txns_out[out_strm_nm]
            if len(txn_out) < wrap:
                txn_out += [0 for x in range(wrap - len(txn_out))]
            txn_out = accumulate_char_fxn(txn_out, store_from, span, wrap)
            all_txns_out[out_idx, :] = txn_out

        tav_path_in = save_tav_npy(self, "io_chrc_in", all_txns_in)
        self.set_nodeattr("io_chrc_in", tav_path_in)

        tav_path_out = save_tav_npy(self, "io_chrc_out", all_txns_out)
        self.set_nodeattr("io_chrc_out", tav_path_out)

    def adapt_for_loop_body(self, input_types):
        """
        Called by LoopRolling transformation to allow operators to adapt their
        attributes when being placed inside a loop body.

        This base implementation does nothing. Operators that need to modify
        their behavior when placed in loops should override this method.

        Args:
            input_types: List of LoopBodyInputType values for each input,
                         indicating whether inputs are ACTIVATION, CONSTANT,
                         PARAMETER, etc.

        Example:
            If an operator has a parameter that becomes a streamed input
            in a loop context (PARAMETER type), it might need to change
            an attribute like `rhs_style` from "const" to "input".
        """
        pass  # Default: no adaptation needed

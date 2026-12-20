# Copyright (c) 2020, Xilinx, Inc.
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

import json
import multiprocessing as mp
import os
import warnings
from onnx import NodeProto
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.transformation.base import Transformation
from qonnx.util.basic import get_num_default_workers
from shutil import copyfile, copytree
from typing import TYPE_CHECKING, Any, cast

from finn import resources
from finn.analysis.fpgadataflow.stream_compatibility import stream_compatibility
from finn.transformation.fpgadataflow.replace_verilog_relpaths import (
    ReplaceVerilogRelPaths,
)
from finn.util import finnlib
from finn.util.basic import make_build_dir, tcl_list, tcl_string
from finn.util.fpgadataflow import (
    check_unique_rtl_modules,
    get_hw_custom_op,
    is_hls_node,
    is_rtl_node,
)
from finn.util.launcher import run_tool

if TYPE_CHECKING:
    from finn.custom_op.fpgadataflow.hlsbackend import HLSBackend
    from finn.custom_op.fpgadataflow.rtlbackend import RTLBackend


# Every block in hierarchical utilization reports, also those below Vivado's default
# of 10 primitives: -hierarchical_min_primitive_count exists from Vivado 2025.1 on, so
# the Tcl adds it only there (earlier releases reject it as an unknown option).
_HIER_ALL_BLOCKS = (
    "{*}[expr {[version -short] >= 2025.1 ? {-hierarchical_min_primitive_count 0} : {}}] "
)


def is_external_input(model: ModelWrapper, node: NodeProto, i: int) -> bool:
    # indicate whether input i of node should be made external
    # True only if input is unconnected and has no initializer
    # Only esception is second input of FC layers when mem_mode is external
    node_inst = get_hw_custom_op(node)
    op_type = node.op_type
    producer = model.find_producer(node.input[i])
    if producer is None:
        if model.get_initializer(node.input[i]) is None:
            return True
        else:
            if op_type.startswith("DotProd"):
                if node_inst.get_nodeattr("mem_mode") == "external":
                    return True
    return False


def is_external_output(model: ModelWrapper, node: NodeProto, i: int) -> bool:
    # indicate whether output i of node should be made external
    # True only if output is unconnected
    consumers = model.find_consumers(node.output[i])
    if consumers == []:
        # TODO should ideally check if tensor is in top-level
        # outputs
        return True
    return False


def collect_xdc_files(model: ModelWrapper) -> dict[str, str]:
    """The module-specific implementation constraints of the nodes of model (see
    HWCustomOp.get_xdc_files) as a dict from module name to XDC file. Several
    nodes may name the same file for a module; different files for one module
    raise a ValueError."""
    xdc_files: dict[str, str] = {}
    for node in model.graph.node:
        for xdc, module in get_hw_custom_op(node).get_xdc_files():
            add_xdc_file(xdc_files, xdc, module, node.name)
    return xdc_files


def add_xdc_file(xdc_files: dict[str, str], xdc: str, module: str, origin: str) -> None:
    """Add the XDC file xdc for the module to xdc_files (see collect_xdc_files),
    origin naming its source for the error message."""
    xdc = os.path.realpath(xdc)
    if not os.path.isfile(xdc):
        raise ValueError(f"{origin}: XDC file {xdc} for module {module} not found")
    if xdc_files.setdefault(module, xdc) != xdc:
        raise ValueError(
            f"{origin}: XDC file {xdc} for module {module}, which already has "
            f"{xdc_files[module]}: one file per module"
        )


class CreateStitchedIP(Transformation):
    """Create a Vivado IP Block Design project from all the generated IPs of a
    graph. All nodes in the graph must have the fpgadataflow backend attribute,
    and the PrepareIP transformation must have been previously run on
    the graph. The resulting block design is also packaged as IP. The
    transformation gets the fpgapart as a string.

    Outcome if successful: sets the vivado_stitch_proj attribute in the ONNX
    ModelProto's metadata_props field, with the created project dir as the
    value. A make_project.tcl script is also placed under the same folder,
    which is called to instantiate the per-layer IPs and stitch them together.
    The packaged block design IP can be found under the ip subdirectory.

    The module-specific implementation constraints of the nodes (see
    HWCustomOp.get_xdc_files) and of the clock generator (see below) are copied
    to constrs/<module>.xdc. The IP carries them in its implementation file group,
    scoped to their module (SCOPED_TO_REF) and for implementation only (USED_IN
    implementation), and run_pnr reads them likewise (read_xdc -ref). The
    vivado_stitch_xdc metadata property lists them as JSON pairs [file, module].

    Nodes with a "clk2x" interface (double-pumped nodes) need the phase-aligned
    double-speed clock ap_clk2x. By default, the stitched IP gets an ap_clk2x
    input for it, which the integrating system must drive. With clk2x_gen, the
    stitched IP derives ap_clk2x from ap_clk itself by a clock generator (MMCM,
    see infra/clk2x_gen of the kernel library) configured for an ap_clk
    of 1000/clk_ns MHz and exposes no ap_clk2x input. Its design logic then runs on the generator's
    phase-aligned 1x clock and leaves reset after the generator has locked.
    Meanwhile, the handshakes of all external AXI interfaces are blocked. Use
    clk2x_gen for the outermost IP, which becomes a shell kernel or is
    delivered, but not for inner IPs (FINNLoop bodies, IPs stitched for FIFO
    sizing or simulation), which get their ap_clk2x from the enclosing IP.
    """

    # cells of the clock generator (clk2x_gen)
    CLK2X_GEN = "clk2x_gen"
    CLK2X_DOMAIN = "clk2x_domain"

    def __init__(
        self,
        fpgapart: str,
        clk_ns: float,
        ip_name: str = "finn_design",
        run_synth: bool = False,
        run_pnr: bool = False,
        signature: list[int] | None = [],
        clk2x_gen: bool = False,
    ) -> None:
        super().__init__()
        self.fpgapart = fpgapart
        self.clk_ns = clk_ns
        self.ip_name = ip_name
        self.is_mlo = False
        self.run_synth = run_synth
        self.run_pnr = run_pnr
        # run_pnr requires synthesis
        if self.run_pnr and not self.run_synth:
            self.run_synth = True
        self.signature = signature
        self.clk2x_gen = clk2x_gen
        # whether this IP has a clock generator: clk2x_gen and some node needs ap_clk2x
        self.clk2x_gen_active = False
        self.has_aximm = False
        self.aximm_weight_files: dict[str, str] = {}
        self.aximm_idx = 0
        self.has_m_axis = False
        self.m_axis_idx = 0
        self.has_s_axis = False
        self.s_axis_idx = 0
        self.clock_reset_are_external = False
        self.clock2x_is_external = False
        self.has_base_address = False
        self.create_cmds: list[str] = []
        self.connect_cmds: list[str] = []
        # keep track of top-level interface names
        self.intf_names: dict[str, list[Any]] = {
            "clk": [],
            "rst": [],
            "s_axis": [],
            "m_axis": [],
            "aximm": [],
            "axilite": [],
            "ap_none": [],
        }

    def is_double_pumped(self, node: NodeProto) -> bool:
        """Whether the node's IP has a double-speed clock input ap_clk2x to drive.

        The criterion is the node's interface, not its op type: any IP that lists a
        "clk2x" entry gets the stitched IP's ap_clk2x port. This covers pumped
        DotProd layers as well as composite IPs (FINNLoop) whose inner stitched IP exposes
        a 2x clock."""
        return bool(get_hw_custom_op(node).get_verilog_top_module_intf_names().get("clk2x"))

    def clk_src(self) -> str:
        "The block design object driving the (1x) clock of the design logic."
        if self.clk2x_gen_active:
            return "[get_bd_pins %s/clk]" % self.CLK2X_DOMAIN
        return "[get_bd_ports ap_clk]"

    def rst_src(self) -> str:
        "The block design object driving the (active-low) reset of the design logic."
        if self.clk2x_gen_active:
            return "[get_bd_pins %s/rst_n]" % self.CLK2X_DOMAIN
        return "[get_bd_ports ap_rst_n]"

    def create_clk2x_gen(self) -> None:
        """Instantiate the clock generator: the ports ap_clk and ap_rst_n and
        clk2x_domain, whose MMCM primitive derives the 1x and 2x clocks from
        ap_clk and which provides them and the design reset (see
        the library's clk2x_gen.tcl, beside infra/clk2x_domain)."""
        # the domain's source, and the Tcl generator the library keeps beside it
        domain = finnlib.rtl_files("infra/clk2x_domain")
        generator = os.path.join(finnlib.kernel_dir("infra/clk2x_domain"), "clk2x_gen.tcl")
        self.create_cmds += [
            "add_files -norecurse %s" % tcl_list(*domain),
            "source %s" % tcl_string(generator),
            "clk2x_gen_create %r %s/clk2x_gen.json" % (1000.0 / self.clk_ns, self.proj_dir),
        ]
        self.clock_reset_are_external = True
        self.intf_names["clk"] = ["ap_clk"]
        self.intf_names["rst"] = ["ap_rst_n"]

    def make_intf_external(self, inst_name: str, intf_name: str, port_name: str) -> None:
        """Make the interface pin intf_name of a cell external as port_name.

        With the clock generator, the interface passes a gate that blocks its
        handshakes while the design is in reset (see clk2x_gate in
        the library's clk2x_gen.tcl, beside infra/clk2x_domain)."""
        if self.clk2x_gen_active:
            self.connect_cmds.append(
                "clk2x_gate [get_bd_intf_pins %s/%s] %s %s"
                % (inst_name, intf_name, port_name, self.proj_dir)
            )
            return
        self.connect_cmds.append(
            "make_bd_intf_pins_external [get_bd_intf_pins %s/%s]" % (inst_name, intf_name)
        )
        # the external port is auto-named <pin>_0
        if port_name != intf_name + "_0":
            self.connect_cmds.append(
                "set_property name %s [get_bd_intf_ports %s_0]" % (port_name, intf_name)
            )

    def connect_clk_rst(self, node: NodeProto) -> None:
        inst_name = node.name
        node_inst = get_hw_custom_op(node)
        clock_intf_name = node_inst.get_verilog_top_module_intf_names()["clk"][0]
        reset_intf_name = node_inst.get_verilog_top_module_intf_names()["rst"][0]
        if self.clk2x_gen_active:
            self.connect_cmds.append(
                "connect_bd_net %s [get_bd_pins %s/%s]"
                % (self.clk_src(), inst_name, clock_intf_name)
            )
            self.connect_cmds.append(
                "connect_bd_net %s [get_bd_pins %s/%s]"
                % (self.rst_src(), inst_name, reset_intf_name)
            )
            if self.is_double_pumped(node):
                self.connect_cmds.append(
                    "connect_bd_net [get_bd_pins %s/clk2x] [get_bd_pins %s/%s]"
                    % (
                        self.CLK2X_DOMAIN,
                        inst_name,
                        node_inst.get_verilog_top_module_intf_names()["clk2x"][0],
                    )
                )
            return
        # make clock and reset external, if they aren't already
        if not self.clock_reset_are_external:
            self.connect_cmds.append(
                "make_bd_pins_external [get_bd_pins %s/%s]" % (inst_name, clock_intf_name)
            )
            self.connect_cmds.append("set_property name ap_clk [get_bd_ports ap_clk_0]")
            self.connect_cmds.append(
                "make_bd_pins_external [get_bd_pins %s/%s]" % (inst_name, reset_intf_name)
            )
            self.connect_cmds.append("set_property name ap_rst_n [get_bd_ports ap_rst_n_0]")
            self.clock_reset_are_external = True
            self.intf_names["clk"] = ["ap_clk"]
            self.intf_names["rst"] = ["ap_rst_n"]
        # otherwise connect clock and reset
        else:
            self.connect_cmds.append(
                "connect_bd_net [get_bd_ports ap_rst_n] [get_bd_pins %s/%s]"
                % (inst_name, reset_intf_name)
            )
            self.connect_cmds.append(
                "connect_bd_net [get_bd_ports ap_clk] [get_bd_pins %s/%s]"
                % (inst_name, clock_intf_name)
            )
        # make clk2x external, if it isn't already and connect clk2x
        if self.is_double_pumped(node):
            clock2x_intf_name = node_inst.get_verilog_top_module_intf_names()["clk2x"][0]
            if not self.clock2x_is_external:
                self.connect_cmds.append(
                    "make_bd_pins_external [get_bd_pins %s/%s]" % (inst_name, clock2x_intf_name)
                )
                self.connect_cmds.append("set_property name ap_clk2x [get_bd_ports ap_clk2x_0]")
                self.clock2x_is_external = True
                self.intf_names["clk2x"] = ["ap_clk2x"]
            # otherwise connect clk2x
            else:
                self.connect_cmds.append(
                    "connect_bd_net [get_bd_ports ap_clk2x] [get_bd_pins %s/%s]"
                    % (inst_name, clock2x_intf_name)
                )

    def connect_axi(self, node: NodeProto, model: ModelWrapper) -> None:
        inst_name = node.name
        node_inst = get_hw_custom_op(node)
        inputs = [inp.name for inp in model.graph.input]
        axilite_intf_name = node_inst.get_verilog_top_module_intf_names()["axilite"]
        aximm_intf_name = node_inst.get_verilog_top_module_intf_names()["aximm"]
        if len(axilite_intf_name) != 0:
            # the name Vivado gives the external port of the n-th pin of this name
            ext_if_name = "%s_%d" % (
                axilite_intf_name[0],
                len(self.intf_names["axilite"]),
            )
            if self.clk2x_gen_active:
                self.make_intf_external(inst_name, axilite_intf_name[0], ext_if_name)
            else:
                self.connect_cmds.append(
                    "make_bd_intf_pins_external "
                    "[get_bd_intf_pins %s/%s]" % (inst_name, axilite_intf_name[0])
                )
            self.intf_names["axilite"].append(ext_if_name)

        for mm_intf_name in aximm_intf_name:
            # Address range for the external segment; overridden per interface below.
            addr_range = "256M"

            # Determine external interface name and address segment path
            if node.op_type == "FINNLoop":
                ext_if_name = mm_intf_name[0]
                seg_name = "%s/%s/SEG_%s_Reg" % (inst_name, ext_if_name, ext_if_name)
            elif mm_intf_name[0] == "axi_mm":
                # DotProd with external weights: the per-node fetch_weights unit
                # streams weights over AXI-MM. Derive a unique name from the
                # weight graph-input index when available, otherwise from the
                # instance name.
                if len(node.input) > 1 and node.input[1] in inputs:
                    idx = inputs.index(node.input[1])
                    ext_if_name = f"m_axi_weights_id_{idx}"
                else:
                    ext_if_name = f"m_axi_{inst_name}_{self.aximm_idx}"
                seg_name = "%s/%s_fetch_weights/axi_mm/SEG_%s_Reg" % (
                    inst_name,
                    inst_name,
                    ext_if_name,
                )
                # Track weight data files for AXI-MM simulation. Use the byte-aligned,
                # per-SIMD packed memblock.dat (the layout fetch_weights expects in
                # external memory, e.g. DDR/HBM) rather than input_1.npy, which is
                # one-value-per-element.
                code_gen_dir = node_inst.get_nodeattr("code_gen_dir_ipgen")
                dat_path = os.path.join(code_gen_dir, "memblock.dat")
                if os.path.isfile(dat_path):
                    self.aximm_weight_files[ext_if_name] = dat_path
            else:
                # Generic AXI-MM master accessing global memory (e.g. IODMA, Lookup).
                ext_if_name = "m_axi_gmem%d" % (self.aximm_idx)
                seg_name = "%s/Data_m_axi_gmem/SEG_%s_Reg" % (inst_name, ext_if_name)
                addr_range = "4G"

            self.make_intf_external(inst_name, mm_intf_name[0], ext_if_name)
            if self.clk2x_gen_active:
                # the gate ends the address path: the external segment is the gate's
                seg_name = "clk2x_gate_%s/outer/SEG_%s_Reg" % (ext_if_name, ext_if_name)

            self.connect_cmds.append("assign_bd_address")
            self.connect_cmds.append("set_property offset 0 [get_bd_addr_segs {%s}]" % (seg_name))
            # TODO should propagate this information from the node instead of a fixed range
            # (currently: 256M for FINNLoop and DotProd external weights, 4G for generic
            # AXI-MM masters like IODMA/Lookup).
            self.connect_cmds.append(
                "set_property range %s [get_bd_addr_segs {%s}]" % (addr_range, seg_name)
            )
            self.intf_names["aximm"].append((ext_if_name, mm_intf_name[1]))
            self.has_aximm = True
            self.aximm_idx += 1

    def connect_m_axis_external(self, node: NodeProto, idx: int | None = None) -> None:
        inst_name = node.name
        node_inst = get_hw_custom_op(node)
        output_intf_names = node_inst.get_verilog_top_module_intf_names()["m_axis"]
        # make output axis external
        for i in range(len(output_intf_names)):
            if idx is not None and idx != i:
                if node.op_type != "FINNLoop":
                    continue
            output_intf_name = output_intf_names[i][0]
            self.make_intf_external(inst_name, output_intf_name, "m_axis_%d" % self.m_axis_idx)
            self.has_m_axis = True
            self.intf_names["m_axis"].append(
                ("m_axis_%d" % self.m_axis_idx, output_intf_names[i][1])
            )
            self.m_axis_idx += 1

    def connect_s_axis_external(self, node: NodeProto, idx: int | None = None) -> None:
        inst_name = node.name
        node_inst = get_hw_custom_op(node)
        input_intf_names = node_inst.get_verilog_top_module_intf_names()["s_axis"]

        # make input axis external
        for i in range(len(input_intf_names)):
            if idx is not None and idx != i:
                if node.op_type != "FINNLoop":
                    continue
            input_intf_name = input_intf_names[i][0]
            self.make_intf_external(inst_name, input_intf_name, "s_axis_%d" % self.s_axis_idx)
            self.has_s_axis = True
            self.intf_names["s_axis"].append(
                ("s_axis_%d" % self.s_axis_idx, input_intf_names[i][1])
            )
            self.s_axis_idx += 1

    def connect_ap_none_external(self, node: NodeProto) -> None:
        inst_name = node.name
        node_inst = get_hw_custom_op(node)
        input_intf_names = node_inst.get_verilog_top_module_intf_names()["ap_none"]
        # make external
        for i in range(len(input_intf_names)):
            input_intf_name = input_intf_names[i]
            # base_address is handled in connect_base_address
            if input_intf_name == "base_address":
                continue
            self.connect_cmds.append(
                "make_bd_pins_external [get_bd_pins %s/%s]" % (inst_name, input_intf_name)
            )
            self.connect_cmds.append(
                "set_property name %s [get_bd_ports %s_0]" % (input_intf_name, input_intf_name)
            )

    def connect_base_address(self, node: NodeProto) -> None:
        inst_name = node.name
        node_inst = get_hw_custom_op(node)
        input_intf_names = node_inst.get_verilog_top_module_intf_names()["ap_none"]
        if "base_address" not in input_intf_names:
            return
        if self.has_base_address is True:
            self.connect_cmds.append(
                "connect_bd_net [get_bd_ports base_address] "
                "[get_bd_pins %s/base_address]" % inst_name
            )
            return
        self.has_base_address = True
        self.intf_names["ap_none"].append("base_address")
        self.connect_cmds.append("make_bd_pins_external [get_bd_pins %s/base_address]" % inst_name)
        self.connect_cmds.append("set_property name base_address [get_bd_ports base_address_0]")

    def insert_signature(self, checksum_count: int) -> None:
        signature_vlnv = "AMD:user:axi_info_top:1.0"
        signature_name = "axi_info_top0"
        assert self.signature is not None, "insert_signature needs a signature"
        self.create_cmds.append(
            "create_bd_cell -type ip -vlnv %s %s" % (signature_vlnv, signature_name)
        )
        self.create_cmds.append(
            "set_property -dict [list "
            "CONFIG.SIG_CUSTOMER {%s} "
            "CONFIG.SIG_APPLICATION {%s} "
            "CONFIG.VERSION {%s} "
            "CONFIG.CHECKSUM_COUNT {%s} "
            "] [get_bd_cells %s]"
            % (
                self.signature[0],
                self.signature[1],
                self.signature[2],
                checksum_count,
                signature_name,
            )
        )
        # set clk and reset
        self.connect_cmds.append(
            "connect_bd_net %s [get_bd_pins %s/ap_clk]" % (self.clk_src(), signature_name)
        )
        self.connect_cmds.append(
            "connect_bd_net %s [get_bd_pins %s/ap_rst_n]" % (self.rst_src(), signature_name)
        )
        fclk_mhz = 1 / (self.clk_ns * 0.001)
        fclk_hz = fclk_mhz * 1000000
        self.connect_cmds.append(
            "set_property -dict [list "
            "CONFIG.FREQ_HZ {%f} "
            "CONFIG.CLK_DOMAIN {ap_clk} "
            "] [get_bd_intf_pins %s/s_axi]"
            % (
                fclk_hz,
                signature_name,
            )
        )
        # make axilite interface external
        self.make_intf_external(signature_name, "s_axi", "s_axilite_info")
        self.connect_cmds.append("assign_bd_address")

    def insert_sim_ctrl(self) -> None:
        sim_ctrl_src = tcl_list(*finnlib.rtl_files("infra/sim_ctrl"))
        sim_ctrl_name = "sim_ctrl_0"
        self.create_cmds.append("add_files -norecurse %s" % sim_ctrl_src)
        self.create_cmds.append(
            "create_bd_cell -type module -reference sim_ctrl %s" % sim_ctrl_name
        )
        self.connect_cmds.append(
            "connect_bd_net %s [get_bd_pins %s/ap_clk]" % (self.clk_src(), sim_ctrl_name)
        )
        self.connect_cmds.append(
            "make_bd_pins_external [get_bd_pins %s/sim_finish]" % sim_ctrl_name
        )
        self.connect_cmds.append("set_property name sim_finish [get_bd_ports sim_finish_0]")

    def apply(self, model: ModelWrapper) -> tuple[ModelWrapper, bool]:
        # each node's module name has to be unique in the design (loop bodies
        # included), or a simulator or synthesis keeps one node's module for both
        check_unique_rtl_modules(model)
        # Vivado connects streams of different widths with a critical warning at most,
        # and the design silently truncates or pads the data
        mismatches = model.analysis(stream_compatibility)["mismatches"]
        if mismatches:
            raise ValueError(
                "CreateStitchedIP: incompatible stream widths or datatypes between "
                "connected nodes:\n  " + "\n  ".join(mismatches)
            )
        # ensure non-relative readmemh .dat files
        model = model.transform(ReplaceVerilogRelPaths())
        ip_dirs = ["list"]
        # add RTL streamer IP
        ip_dirs.append(tcl_string(finnlib.kernel_dir("infra/memstream_axi")))
        if self.signature:
            # the library's packaged IP axi_info, beside its top's configuration
            axi_info = os.path.join(finnlib.kernel_dir("infra/axi_info_top"), "axi_info")
            ip_dirs.append(tcl_string(axi_info))
        # DMA partitions may start with the DWC attached to an output IODMA
        has_iodma = any(n.op_type == "IODMA_hls" for n in model.graph.node)
        if model.graph.node[0].op_type != "StreamingFIFO_rtl" and not has_iodma:
            warnings.warn(
                """First node is not StreamingFIFO or IODMA.
                You may experience incorrect stitched-IP rtlsim or hardware
                behavior. It is strongly recommended to insert FIFOs prior to
                calling CreateStitchedIP."""
            )
        # create a temporary folder for the project
        prjname = "finn_vivado_stitch_proj"
        vivado_stitch_proj_dir = make_build_dir(prefix="vivado_stitch_proj_")
        self.proj_dir = vivado_stitch_proj_dir
        model.set_metadata_prop("vivado_stitch_proj", vivado_stitch_proj_dir)
        self.is_mlo = any(
            get_hw_custom_op(node).get_nodeattr("mlo_max_iter") for node in model.graph.node
        )
        block_name = self.ip_name + "_mlo" if self.is_mlo else self.ip_name
        self.clk2x_gen_active = self.clk2x_gen and any(
            self.is_double_pumped(node) for node in model.graph.node
        )
        if self.clk2x_gen_active:
            self.create_clk2x_gen()
        # module constraints, copied into the project to package them from there
        xdc_files = collect_xdc_files(model)
        if self.clk2x_gen_active:
            for clk2x_xdc in finnlib.xdc_files("infra/clk2x_domain"):
                add_xdc_file(xdc_files, clk2x_xdc, self.CLK2X_DOMAIN, "clk2x_gen")
        xdc_copies = []
        if xdc_files:
            os.makedirs(vivado_stitch_proj_dir + "/constrs")
        for module, xdc in sorted(xdc_files.items()):
            xdc_copy = "%s/constrs/%s.xdc" % (vivado_stitch_proj_dir, module)
            copyfile(xdc, xdc_copy)
            xdc_copies.append((xdc_copy, module))
        model.set_metadata_prop("vivado_stitch_xdc", json.dumps(xdc_copies))
        for node in model.graph.node:
            # ensure that all nodes are fpgadataflow, and that IPs are generated
            assert is_hls_node(node) or is_rtl_node(
                node
            ), "All nodes must be FINN fpgadataflow nodes."
            node_inst = get_hw_custom_op(node)
            ip_dir_value = node_inst.get_nodeattr("ip_path")
            assert os.path.isdir(ip_dir_value), "IP generation directory doesn't exist."
            ip_dirs += [ip_dir_value]
            self.create_cmds += cast("HLSBackend | RTLBackend", node_inst).code_generation_ipi()
            self.connect_clk_rst(node)
            self.connect_ap_none_external(node)
            self.connect_base_address(node)
            self.connect_axi(node, model)
            for i in range(len(node.input)):
                if not is_external_input(model, node, i):
                    producer = model.find_producer(node.input[i])
                    if producer is None:
                        continue
                    j = list(producer.output).index(node.input[i])
                    src_intf_name = get_hw_custom_op(producer).get_verilog_top_module_intf_names()[
                        "m_axis"
                    ][j][0]
                    dst_intf_name = node_inst.get_verilog_top_module_intf_names()["s_axis"][i][0]
                    self.connect_cmds.append(
                        "connect_bd_intf_net [get_bd_intf_pins %s/%s] "
                        "[get_bd_intf_pins %s/%s]"
                        % (producer.name, src_intf_name, node.name, dst_intf_name)
                    )

        # process external inputs and outputs in top-level graph input order
        for input in model.graph.input:
            inp_name = input.name
            inp_cons = model.find_consumers(inp_name)
            assert inp_cons != [], "No consumer for input " + inp_name
            assert len(inp_cons) == 1, "Multiple consumers for input " + inp_name
            node = inp_cons[0]
            node_inst = get_hw_custom_op(node)
            for i in range(len(node.input)):
                if node.input[i] == inp_name:
                    self.connect_s_axis_external(node, idx=i)
        for output in model.graph.output:
            out_name = output.name
            node = model.find_producer(out_name)
            assert node is not None, "No producer for output " + out_name
            node_inst = get_hw_custom_op(node)
            for i in range(len(node.output)):
                if node.output[i] == out_name:
                    self.connect_m_axis_external(node, idx=i)

        if self.signature:
            # extract number of checksum layer from graph
            checksum_layers = model.get_nodes_by_op_type("CheckSum_hls")
            self.insert_signature(len(checksum_layers))

        self.insert_sim_ctrl()

        # start building the tcl script
        tcl = []
        # create vivado project
        tcl.append(
            "create_project %s %s -part %s" % (prjname, vivado_stitch_proj_dir, self.fpgapart)
        )
        # no warnings on long module names
        tcl.append("set_msg_config -id {[BD 41-1753]} -suppress")
        # add all the generated IP dirs to ip_repo_paths
        ip_dirs_str = " ".join(ip_dirs)
        tcl.append("set_property ip_repo_paths [%s] [current_project]" % ip_dirs_str)
        tcl.append("update_ip_catalog")
        # create block design and instantiate all layers
        tcl.append('create_bd_design "%s"' % block_name)
        tcl.extend(self.create_cmds)
        tcl.extend(self.connect_cmds)
        fclk_mhz = 1 / (self.clk_ns * 0.001)
        fclk_hz = fclk_mhz * 1000000
        tcl.append("set_property CONFIG.FREQ_HZ %d [get_bd_ports /ap_clk]" % round(fclk_hz))
        if self.clk2x_gen_active:
            # The external interfaces are clocked by the generator's 1x clock, which
            # reproduces ap_clk (same frequency and phase): associate them with ap_clk.
            tcl.append(
                "foreach p [get_bd_intf_ports] { set_property CONFIG.FREQ_HZ %d $p }"
                % round(fclk_hz)
            )
            tcl.append(
                "set_property CONFIG.ASSOCIATED_BUSIF [join [get_property NAME "
                "[get_bd_intf_ports]] :] [get_bd_ports /ap_clk]"
            )
            tcl.append("set_property CONFIG.ASSOCIATED_RESET ap_rst_n [get_bd_ports /ap_clk]")
        if self.clock2x_is_external:
            tcl.append(
                "set_property CONFIG.FREQ_HZ %d [get_bd_ports /ap_clk2x]" % round(2 * fclk_hz)
            )
        tcl.append("save_bd_design")
        tcl.append("validate_bd_design")
        tcl.append("save_bd_design")
        # create wrapper hdl (for rtlsim later on)
        bd_base = "%s/%s.srcs/sources_1/bd/%s" % (
            vivado_stitch_proj_dir,
            prjname,
            block_name,
        )
        bd_filename = "%s/%s.bd" % (bd_base, block_name)
        tcl.append("make_wrapper -files [get_files %s] -top" % bd_filename)
        wrapper_filename = "%s/hdl/%s_wrapper.v" % (bd_base, block_name)
        tcl.append("add_files -norecurse %s" % wrapper_filename)
        model.set_metadata_prop("wrapper_filename", wrapper_filename)
        tcl.append("set_property top %s_wrapper [current_fileset]" % block_name)
        # synthesize to DCP and export stub, DCP and constraints
        if self.run_synth:
            tcl.append(
                "set_property SYNTH_CHECKPOINT_MODE Hierarchical [ get_files %s ]" % bd_filename
            )
            tcl.append(
                "set_property -name {STEPS.SYNTH_DESIGN.ARGS.MORE OPTIONS} "
                "-value {-mode out_of_context} -objects [get_runs synth_1]"
            )
            num_workers = get_num_default_workers()
            assert num_workers >= 0, "Number of workers must be nonnegative."
            if num_workers == 0:
                num_workers = mp.cpu_count()
            tcl.append("launch_runs synth_1 -jobs %s" % str(num_workers))
            tcl.append("wait_on_run [get_runs synth_1]")
            tcl.append("open_run synth_1 -name synth_1")
            tcl.append("write_verilog -force -mode synth_stub %s.v" % block_name)
            tcl.append("write_checkpoint %s.dcp" % block_name)
            # every block, also those below Vivado's default of 10 primitives
            tcl.append(
                "report_utilization -hierarchical -hierarchical_depth 5 "
                "%s-file %s_partition_util.rpt" % (_HIER_ALL_BLOCKS, block_name)
            )
        # optionally run place & route and extract OOC metrics
        if self.run_pnr:
            tcl.append("")
            tcl.append("# --- Place and Route for OOC Metrics ---")
            tcl.append("create_clock -period %f [get_ports ap_clk]" % self.clk_ns)
            # The module constraints, scoped as in the IP. They are not in constrs_1:
            # the packager carries those scoped to a module reference of the block
            # design (clk2x_domain) into the IP on its own, unscoped for use and, with
            # run_synth, from sources that are deleted.
            for xdc, module in xdc_copies:
                tcl.append("read_xdc -ref %s %s" % (module, xdc))
            if self.clock2x_is_external:
                # a phase-aligned 2x clock: both clocks rise at t=0, so Vivado times
                # the ap_clk <-> ap_clk2x crossings as synchronous paths
                tcl.append("create_clock -period %f [get_ports ap_clk2x]" % (self.clk_ns / 2))
            tcl.append("opt_design")
            tcl.append("place_design")
            tcl.append("route_design")
            tcl.append("")
            tcl.append("# Write reports to files for Python-side parsing")
            util_rpt_file = "%s/ooc_utilization.rpt" % vivado_stitch_proj_dir
            timing_rpt_file = "%s/ooc_timing.rpt" % vivado_stitch_proj_dir
            power_rpt_file = "%s/ooc_power.rpt" % vivado_stitch_proj_dir
            tcl.append('report_utilization -file "%s"' % util_rpt_file)
            tcl.append(
                "report_utilization -hierarchical -hierarchical_depth 5 "
                '%s-file "%s/ooc_utilization_hier.rpt"' % (_HIER_ALL_BLOCKS, vivado_stitch_proj_dir)
            )
            tcl.append('report_timing_summary -file "%s"' % timing_rpt_file)
            tcl.append('report_power -file "%s"' % power_rpt_file)
            tcl.append("")
            tcl.append("# Write metadata (clock period, Vivado version) to a simple file")
            meta_file = "%s/ooc_metadata.txt" % vivado_stitch_proj_dir
            tcl.append('set fp [open "%s" w]' % meta_file)
            tcl.append('puts $fp "clk_period_ns=%f"' % self.clk_ns)
            tcl.append('puts $fp "vivado_version=[version -short]"')
            tcl.append("close $fp")
            tcl.append("")
            tcl.append("# Save routed checkpoint")
            tcl.append("write_checkpoint %s/%s_routed.dcp" % (vivado_stitch_proj_dir, block_name))
        # export block design itself as an IP core
        block_vendor = "xilinx_finn"
        block_library = "finn"
        block_vlnv = "%s:%s:%s:1.0" % (block_vendor, block_library, block_name)
        model.set_metadata_prop("vivado_stitch_vlnv", block_vlnv)
        model.set_metadata_prop("vivado_stitch_ifnames", json.dumps(self.intf_names))
        if self.clk2x_gen_active:
            # the ap_clk frequency the clock generator is configured for
            model.set_metadata_prop("clk2x_gen_freq_mhz", repr(1000.0 / self.clk_ns))
        if self.aximm_weight_files:
            model.set_metadata_prop(
                "vivado_stitch_aximm_weights", json.dumps(self.aximm_weight_files)
            )
        tcl.append(
            (
                "ipx::package_project -root_dir %s/ip -vendor %s "
                "-library %s -taxonomy /UserIP -module %s -import_files"
            )
            % (vivado_stitch_proj_dir, block_vendor, block_library, block_name)
        )
        # Allow user to customize clock in deployment of stitched IP
        tcl.append("set_property ipi_drc {ignore_freq_hz true} [ipx::current_core]")
        if self.clock2x_is_external:
            # ap_rst_n belongs to ap_clk only: shell automation (e.g. the Vitis linker)
            # would otherwise drive it once per associated clock. The packager may
            # prefix the interface name (CLK.AP_CLK2X).
            tcl.append(
                "foreach b [ipx::get_bus_interfaces -of_objects [ipx::current_core]] "
                "{ if {[string match -nocase {*ap_clk2x} [get_property NAME $b]]} "
                "{ ipx::remove_bus_parameter -quiet ASSOCIATED_RESET $b } }"
            )
        # in some cases, the IP packager seems to infer an aperture of 64K or 4G,
        # preventing address assignment of the DDR_LOW and/or DDR_HIGH segments
        # the following is a hotfix to remove this aperture during IODMA packaging
        for aximm_name, _ in self.intf_names["aximm"]:
            tcl.append(
                "ipx::remove_segment -quiet %s:APERTURE_0 "
                "[ipx::get_address_spaces %s -of_objects [ipx::current_core]]"
                % (aximm_name, aximm_name)
            )
        tcl.append("set_property core_revision 2 [ipx::find_open_core %s]" % block_vlnv)
        tcl.append("ipx::create_xgui_files [ipx::find_open_core %s]" % block_vlnv)
        # mark bus interface params as user-resolvable to avoid FREQ_MHZ mismatches
        tcl.append(
            "set_property value_resolve_type user [ipx::get_bus_parameters "
            "-of [ipx::get_bus_interfaces -of [ipx::current_core ]]]"
        )
        # if targeting Vitis, add some properties to the IP
        if self.run_synth:
            # replace source code with dcp
            tcl.append("set_property sdx_kernel true [ipx::find_open_core %s]" % block_vlnv)
            tcl.append("set_property sdx_kernel_type rtl [ipx::find_open_core %s]" % block_vlnv)
            tcl.append("set_property supported_families { } [ipx::find_open_core %s]" % block_vlnv)
            tcl.append(
                "set_property xpm_libraries {XPM_CDC XPM_MEMORY XPM_FIFO} "
                "[ipx::find_open_core %s]" % block_vlnv
            )
            tcl.append(
                "set_property auto_family_support_level level_2 "
                "[ipx::find_open_core %s]" % block_vlnv
            )
            # remove all files from synthesis and sim groups
            # we'll replace with DCP and stub
            tcl.append(
                "ipx::remove_all_file "
                "[ipx::get_file_groups xilinx_anylanguagebehavioralsimulation]"
            )
            tcl.append("ipx::remove_all_file " "[ipx::get_file_groups xilinx_anylanguagesynthesis]")
            tcl.append(
                "ipx::remove_file_group "
                "xilinx_anylanguagebehavioralsimulation [ipx::current_core]"
            )
            tcl.append("ipx::remove_file_group " "xilinx_anylanguagesynthesis [ipx::current_core]")
            # remove sim and src folders
            tcl.append("file delete -force %s/ip/sim" % vivado_stitch_proj_dir)
            tcl.append("file delete -force %s/ip/src" % vivado_stitch_proj_dir)
            # copy and add DCP and stub. The constraints of the synthesized design
            # are not exported (write_xdc) for the IP: Vivado scopes an IP's XDC
            # without SCOPED_TO_REF to the cell "inst" in the IP instance, which an
            # IP delivered as checkpoint lacks ("[Designutils 20-1275] Could not find
            # cell 'inst'"), and it ignores the constraints in the checkpoint. The
            # module constraints, scoped to their modules, apply instead (below).
            tcl.append("file mkdir %s/ip/dcp" % vivado_stitch_proj_dir)
            tcl.append("file copy -force %s.dcp %s/ip/dcp" % (block_name, vivado_stitch_proj_dir))
            tcl.append("ipx::add_file_group " "xilinx_synthesischeckpoint [ipx::current_core]")
            tcl.append(
                "ipx::add_file dcp/%s.dcp "
                "[ipx::get_file_groups xilinx_synthesischeckpoint]" % block_name
            )
            tcl.append("ipx::add_file_group xilinx_simulationcheckpoint [ipx::current_core]")
            tcl.append(
                "ipx::add_file dcp/%s.dcp "
                "[ipx::get_file_groups xilinx_simulationcheckpoint]" % block_name
            )
        # package the module constraints for implementation, scoped to their modules
        if xdc_copies:
            tcl.append("file mkdir ip/constrs")
            tcl.append(
                "set xdc_group [ipx::get_file_groups -quiet xilinx_implementation "
                "-of_objects [ipx::current_core]]"
            )
            tcl.append(
                'if {$xdc_group eq ""} '
                "{ set xdc_group [ipx::add_file_group xilinx_implementation [ipx::current_core]] }"
            )
        for xdc, module in xdc_copies:
            tcl.append("file copy -force %s ip/constrs/%s.xdc" % (xdc, module))
            tcl.append("set f [ipx::add_file constrs/%s.xdc $xdc_group]" % module)
            tcl.append("set_property type xdc $f")
            tcl.append("set_property SCOPED_TO_REF %s $f" % module)
            tcl.append("set_property USED_IN implementation $f")
        # add a rudimentary driver mdd to get correct ranges in xparameters.h later on
        example_data_dir = resources.join("qnn-data", "mdd-data")
        copytree(example_data_dir, vivado_stitch_proj_dir + "/data")

        #####
        # Core Cleanup Operations
        tcl.append(
            """
set core [ipx::current_core]

# Add rudimentary driver
file copy -force data ip/
set file_group [ipx::add_file_group -type software_driver {} $core]
set_property type mdd       [ipx::add_file data/finn_design.mdd $file_group]
set_property type tclSource [ipx::add_file data/finn_design.tcl $file_group]

# Remove all XCI references to subcores
set impl_files [ipx::get_file_groups xilinx_implementation -of $core]
foreach xci [ipx::get_files -of $impl_files {*.xci}] {
    ipx::remove_file [get_property NAME $xci] $impl_files
}

# Construct a single flat memory map for each AXI-lite interface port
foreach port [get_bd_intf_ports -filter {CONFIG.PROTOCOL==AXI4LITE}] {
    set pin $port
    set awidth ""
    while { $awidth == "" } {
        set pins [get_bd_intf_pins -of [get_bd_intf_nets -boundary_type lower -of $pin]]
        set kill [lsearch $pins $pin]
        if { $kill >= 0 } { set pins [lreplace $pins $kill $kill] }
        if { [llength $pins] != 1 } { break }
        set pin [lindex $pins 0]
        set awidth [get_property CONFIG.ADDR_WIDTH $pin]
    }
    if { $awidth == "" } {
       puts "CRITICAL WARNING: Unable to construct address map for $port."
    } {
       set range [expr 2**$awidth]
       set range [expr $range < 4096 ? 4096 : $range]
       puts "INFO: Building address map for $port: 0+:$range"
       set name [get_property NAME $port]
       set addr_block [ipx::add_address_block Reg0 [ipx::add_memory_map $name $core]]
       set_property range $range $addr_block
       set_property slave_memory_map_ref $name [ipx::get_bus_interfaces $name -of $core]
    }
}

# Finalize and Save
ipx::update_checksums $core
ipx::save_core $core

# Remove stale subcore references from component.xml
file rename -force ip/component.xml ip/component.bak
set ifile [open ip/component.bak r]
set ofile [open ip/component.xml w]
set buf [list]
set kill 0
while { [eof $ifile] != 1 } {
    gets $ifile line
    if { [string match {*<spirit:fileSet>*} $line] == 1 } {
        foreach l $buf { puts $ofile $l }
        set buf [list $line]
    } elseif { [llength $buf] > 0 } {
        lappend buf $line

        if { [string match {*</spirit:fileSet>*} $line] == 1 } {
            if { $kill == 0 } { foreach l $buf { puts $ofile $l } }
            set buf [list]
            set kill 0
        } elseif { [string match {*<xilinx:subCoreRef>*} $line] == 1 } {
            set kill 1
        }
    } else {
        puts $ofile $line
    }
}
close $ifile
close $ofile
"""
        )

        # export list of used Verilog files (for rtlsim later on)
        tcl.append(
            "set all_v_files [get_files -filter {USED_IN_SYNTHESIS == 1 "
            + "&& (FILE_TYPE == Verilog || FILE_TYPE == SystemVerilog "
            + '|| FILE_TYPE == "Verilog Header" || FILE_TYPE == VHDL '
            + '|| FILE_TYPE == "VHDL 2008" || FILE_TYPE == "VHDL 2019" '
            + "|| FILE_TYPE == XCI)}]"
        )
        # read during elaboration: the compressor schedule cache, the only
        # memory initialization files rtlsim takes (finn_xsi DATA_SUFFIXES)
        tcl.append(
            "set all_v_files [concat $all_v_files [get_files -quiet -filter "
            + '{FILE_TYPE == "Memory Initialization Files" '
            + '&& (NAME =~ "*.idx" || NAME =~ "*.hex")}]]'
        )
        v_file_list = "%s/all_verilog_srcs.txt" % vivado_stitch_proj_dir
        tcl.append("set fp [open %s w]" % v_file_list)
        # write each verilog filename to all_verilog_srcs.txt
        tcl.append("foreach vf $all_v_files {puts $fp $vf}")
        tcl.append("close $fp")
        # write the project creator tcl script
        tcl_text = "\n".join(tcl) + "\n"
        with open(vivado_stitch_proj_dir + "/make_project.tcl", "w") as f:
            f.write(tcl_text)
        # call Vivado; make_project.sh repeats the run by hand
        run_tool(
            ["vivado", "-mode", "batch", "-source", "make_project.tcl"],
            cwd=vivado_stitch_proj_dir,
            replay=vivado_stitch_proj_dir + "/make_project.sh",
        )
        # wrapper may be created in different location depending on Vivado version
        if not os.path.isfile(wrapper_filename):
            # check in alternative location (.gen instead of .srcs)
            wrapper_filename_alt = wrapper_filename.replace(".srcs", ".gen")
            if os.path.isfile(wrapper_filename_alt):
                model.set_metadata_prop("wrapper_filename", wrapper_filename_alt)
            else:
                raise Exception(
                    """CreateStitchedIP failed, no wrapper HDL found under %s or %s.
                    Please check logs under the parent directory."""
                    % (wrapper_filename, wrapper_filename_alt)
                )

        # reset all class variables
        self.is_mlo = False
        self.has_aximm = False
        self.aximm_idx = 0
        self.has_m_axis = False
        self.m_axis_idx = 0
        self.has_s_axis = False
        self.s_axis_idx = 0
        self.clock_reset_are_external = False
        self.clock2x_is_external = False
        self.clk2x_gen_active = False
        self.create_cmds = []
        self.connect_cmds = []
        self.intf_names = {
            "clk": [],
            "rst": [],
            "s_axis": [],
            "m_axis": [],
            "aximm": [],
            "axilite": [],
        }

        return (model, False)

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

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from enum import Enum
from pathlib import Path
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.base import Transformation
from qonnx.transformation.general import (
    GiveReadableTensorNames,
    GiveUniqueNodeNames,
    RemoveUnusedTensors,
)

from finn.transformation.fpgadataflow.create_dataflow_partition import (
    CreateDataflowPartition,
)
from finn.transformation.fpgadataflow.create_stitched_ip import CreateStitchedIP
from finn.transformation.fpgadataflow.floorplan import Floorplan
from finn.transformation.fpgadataflow.hlssynth_ip import HLSSynthIP
from finn.transformation.fpgadataflow.insert_dwc import InsertDWC
from finn.transformation.fpgadataflow.insert_fifo import InsertFIFO
from finn.transformation.fpgadataflow.insert_iodma import InsertIODMA
from finn.transformation.fpgadataflow.prepare_ip import PrepareIP
from finn.transformation.fpgadataflow.specialize_layers import SpecializeLayers
from finn.util.basic import make_build_dir
from finn.util.fpgadataflow import find_clk2x_nodes
from finn.util.launcher import amd_path, run_tool

from . import templates


def _check_vitis_envvars() -> None:
    assert amd_path("XILINX_VITIS"), "XILINX_VITIS must be set for Vitis: source its settings64.sh"
    assert "PLATFORM_REPO_PATHS" in os.environ, "PLATFORM_REPO_PATHS must be set for Vitis"
    assert (
        "XILINX_XRT" in os.environ
    ), "XILINX_XRT must be set for Vitis, ensure the XRT env is sourced"


def check_no_clk2x(model: ModelWrapper, flow: str) -> None:
    """Reject double-pumped designs for a link flow that does not support them
    (SLASH).

    A kernel's ap_clk2x must be phase-aligned with its ap_clk. The SLASH
    platform offers no such clock pair. The internal clock generator of the
    stitched IP (CreateStitchedIP clk2x_gen) is the intended path, but has not
    been verified with this flow.
    """
    clk2x_nodes = find_clk2x_nodes(model)
    if clk2x_nodes:
        raise Exception(
            "The %s flow does not support double-pumped kernels yet (a kernel-internal "
            "ap_clk2x generator is the intended path, but unverified), but these "
            "nodes need ap_clk2x (pumpedCompute/pumpedMemory): %s. Disable clock "
            "pumping for this flow." % (flow, ", ".join(clk2x_nodes))
        )


_SLASH_ALLOWED_AXILITE_STEMS = {"s_axi_control"}


def _check_slash_axilite_compat(kernel_model: ModelWrapper, node_name: str) -> None:
    """Raise if a kernel exposes AXI-lite slaves that SLASH cannot use.

    SLASH only supports at most one AXI-lite slave per kernel, and it must be
    wired to an HLS control register block (ap_start/ap_done + scalar args).
    Memstream-backed weight interfaces (e.g. from DotProd
    runtime_writeable_weights=1) and additional control interfaces are
    rejected.
    """
    raw = kernel_model.get_metadata_prop("vivado_stitch_ifnames")
    if raw is None:
        return
    axilite = json.loads(raw).get("axilite", [])
    if len(axilite) > 1:
        raise Exception(
            f"Kernel '{node_name}' exposes {len(axilite)} AXI-lite interfaces "
            f"{axilite}, but SLASH supports at most one control AXI-lite slave "
            "per kernel."
        )
    bad = [name for name in axilite if name.rsplit("_", 1)[0] not in _SLASH_ALLOWED_AXILITE_STEMS]
    if bad:
        raise Exception(
            f"Kernel '{node_name}' exposes AXI-lite interfaces {bad} that "
            "SLASH does not support. SLASH only accepts AXI-lite slaves wired "
            "to a kernel control register block (e.g. 's_axi_control'). The "
            "most common cause is a DotProd/Thresholding node with "
            "runtime_writeable_weights=1 -- disable it for SLASH builds."
        )


class VitisOptStrategy(Enum):
    "Values applicable to VitisBuild optimization strategy."

    DEFAULT = "0"
    POWER = "1"
    PERFORMANCE = "2"
    PERFORMANCE_BEST = "3"
    SIZE = "s"
    BUILD_SPEED = "quick"


class CreateVitisXO(Transformation):
    """Create a Vitis object file from a stitched FINN ip.

    Outcome if successful: sets the vitis_xo attribute in the ONNX
    ModelProto's metadata_props field with the name of the object file as value.
    The object file can be found under the ip subdirectory.
    """

    def __init__(self, ip_name: str = "finn_design") -> None:
        super().__init__()
        self.ip_name = ip_name

    def apply(self, model: ModelWrapper) -> tuple[ModelWrapper, bool]:
        _check_vitis_envvars()
        vivado_proj_dir = model.get_metadata_prop("vivado_stitch_proj")
        stitched_ip_dir = vivado_proj_dir + "/ip"
        interfaces = json.loads(model.get_metadata_prop("vivado_stitch_ifnames"))
        args_string = []
        arg_id = 0
        # NOTE: this assumes the graph is Vitis-compatible: max one axi lite interface
        # developed from instructions in UG1393 (v2019.2) and package_xo documentation
        # package_xo is responsible for generating the kernel xml
        assert len(interfaces["axilite"]) <= 1, "CreateVitisXO supports max 1 AXI lite interface"
        axilite_intf_name = None
        if len(interfaces["axilite"]) == 1:
            axilite_intf_name = interfaces["axilite"][0]
            if len(interfaces["aximm"]) > 0:
                args_string.append(
                    "{addr:1:%s:%s:0x8:0x10:ap_uint&lt;%s>*:0}"
                    % (
                        str(arg_id),
                        interfaces["aximm"][0][0],
                        str(interfaces["aximm"][0][1]),
                    )
                )
                arg_id += 1
                args_string.append(
                    "{numReps:0:%s:%s:0x4:0x1C:uint:0}" % (str(arg_id), axilite_intf_name)
                )
                arg_id += 1
            else:
                args_string.append(
                    "{numReps:0:%s:%s:0x4:0x10:uint:0}" % (str(arg_id), axilite_intf_name)
                )
                arg_id += 1
        for intf in interfaces["s_axis"] + interfaces["m_axis"]:
            stream_width = intf[1]
            stream_name = intf[0]
            args_string.append(
                "{%s:4:%s:%s:0x0:0x0:ap_uint&lt;%s>:0}"
                % (stream_name, str(arg_id), stream_name, str(stream_width))
            )
            arg_id += 1

        # save kernel xml then run package_xo
        xo_name = self.ip_name + ".xo"
        xo_path = vivado_proj_dir + "/" + xo_name
        model.set_metadata_prop("vitis_xo", xo_path)

        # generate the package_xo command in a tcl script
        package_xo_string = "package_xo -force -xo_path %s -kernel_name %s -ip_directory %s" % (
            xo_path,
            self.ip_name,
            stitched_ip_dir,
        )
        for arg in args_string:
            package_xo_string += " -kernel_xml_args " + arg
        with open(vivado_proj_dir + "/gen_xo.tcl", "w") as f:
            f.write(package_xo_string)

        package_xo_sh = vivado_proj_dir + "/gen_xo.sh"
        run_tool(
            ["vivado", "-mode", "batch", "-source", "gen_xo.tcl"],
            cwd=vivado_proj_dir,
            replay=package_xo_sh,
        )
        assert os.path.isfile(xo_path), (
            "Vitis .xo file not created, check logs under %s" % vivado_proj_dir
        )
        return (model, False)


class PrepareForLinking(Transformation):
    """Prepare the model for linking with Vitis or SLASH.
    This is done by inserting I/O DMAs, partitioning the model into streaming dataflow partitions,
    and stitching the individual partitions into singular IP cores.

    :parameter fpga_part: string identifying the target FPGA
    :parameter period_ns: target clock period
    :parameter platform: Target platform toolchain, either "vitis-xrt" or "slash-vrt"
    :parameter floorplan_file: path to a JSON containing a dictionary with
        SLR assignments for each node in the ONNX graph.
        Must be parse-able by the ApplyConfig transform.
    :parameter clk2x_gen: whether kernels with double-pumped nodes derive their
        ap_clk2x from ap_clk by an internal clock generator (see CreateStitchedIP).
        Otherwise, such kernels have an ap_clk2x input, which VitisLink maps to a
        platform clock (clk2x_clock_ids). SLASH supports no double-pumped kernels.
    """

    def __init__(
        self,
        fpga_part: str,
        period_ns: float,
        platform: str,
        floorplan_file: str | None = None,
        partition_model_dir: str | None = None,
        clk2x_gen: bool = True,
    ) -> None:
        super().__init__()
        self.fpga_part = fpga_part
        self.period_ns = period_ns
        self.platform = platform
        self.floorplan_file = floorplan_file
        self.partition_model_dir = partition_model_dir
        self.clk2x_gen = clk2x_gen

    def apply(self, model: ModelWrapper) -> tuple[ModelWrapper, bool]:
        if self.platform not in ["vitis-xrt", "slash-vrt"]:
            raise Exception(f"Unknown platform {self.platform}")
        if self.platform == "slash-vrt":
            check_no_clk2x(model, self.platform)

        # prepare at global level, then break up into kernels
        prep_transforms = [InsertIODMA(512), InsertDWC(), SpecializeLayers(self.fpga_part)]
        for trn in prep_transforms:
            model = model.transform(trn)
            model = model.transform(GiveUniqueNodeNames())
            model = model.transform(GiveReadableTensorNames())

        model = model.transform(Floorplan(floorplan=self.floorplan_file))

        model = model.transform(
            CreateDataflowPartition(partition_model_dir=self.partition_model_dir)
        )
        model = model.transform(GiveUniqueNodeNames())
        model = model.transform(GiveReadableTensorNames())

        # Build each kernel individually
        sdp_nodes = model.get_nodes_by_op_type("StreamingDataflowPartition")
        for sdp_node in sdp_nodes:
            prefix = sdp_node.name + "_"
            sdp_node = getCustomOp(sdp_node)
            dataflow_model_filename = sdp_node.get_nodeattr("model")
            kernel_model = ModelWrapper(dataflow_model_filename)
            kernel_model = kernel_model.transform(InsertFIFO())
            kernel_model = kernel_model.transform(SpecializeLayers(self.fpga_part))
            kernel_model = kernel_model.transform(RemoveUnusedTensors())
            kernel_model = kernel_model.transform(GiveUniqueNodeNames(prefix))
            kernel_model.save(dataflow_model_filename)
            kernel_model = kernel_model.transform(PrepareIP(self.fpga_part, self.period_ns))
            kernel_model = kernel_model.transform(HLSSynthIP())
            kernel_model = kernel_model.transform(
                CreateStitchedIP(
                    self.fpga_part,
                    self.period_ns,
                    sdp_node.onnx_node.name,
                    run_synth=True,
                    clk2x_gen=self.clk2x_gen,
                )
            )
            if self.platform == "vitis-xrt":
                kernel_model = kernel_model.transform(CreateVitisXO(sdp_node.onnx_node.name))
            kernel_model.set_metadata_prop("platform", self.platform)
            kernel_model.save(dataflow_model_filename)
        model.set_metadata_prop("platform", self.platform)

        return (model, False)


class VitisLink(Transformation):
    """Create an XCLBIN with Vitis.

    All kernels run on kernel clock 0 at round(1000 / period_ns) MHz. Kernels with
    an internal clock generator (CreateStitchedIP clk2x_gen) must have been stitched
    for this frequency. Kernels with an ap_clk2x input need clk2x_clock_ids: the ids
    of two phase-aligned platform clocks for ap_clk and ap_clk2x, which then replace
    kernel clock 0 for all kernels.

    Outcome if successful: sets the "bitfile" and "vivado_synth_rpt" attribute in the ONNX
    ModelProto's metadata_props field with the XCLBIN's and Vivado synthesis report's
    full path as value.
    """

    def __init__(
        self,
        vitis_platform: str,
        period_ns: float,
        strategy: VitisOptStrategy = VitisOptStrategy.PERFORMANCE,
        enable_debug: bool | None = False,
        clk2x_clock_ids: Sequence[int] | None = None,
    ) -> None:
        super().__init__()
        self.vitis_platform = vitis_platform
        self.f_mhz = round(1000 / period_ns)
        self.strategy = strategy
        self.enable_debug = enable_debug
        self.clk2x_clock_ids = clk2x_clock_ids

    def check_kernel_clocks(self, model: ModelWrapper) -> bool:
        """Check, before the (hours-long) link, that the kernels' clocks can be
        provided. Returns whether some kernel has an internal clock generator."""
        has_clkgen = False
        for node in model.graph.node:
            kernel = ModelWrapper(getCustomOp(node).get_nodeattr("model"))
            ifnames = json.loads(kernel.get_metadata_prop("vivado_stitch_ifnames") or "{}")
            if ifnames.get("clk2x") and self.clk2x_clock_ids is None:
                raise Exception(
                    "Kernel %s has an ap_clk2x input, which needs a phase-aligned pair of "
                    "platform clocks (clk2x_clock_ids). Otherwise, stitch it with the "
                    "internal clock generator (clk2x_gen)." % node.name
                )
            f_gen = kernel.get_metadata_prop("clk2x_gen_freq_mhz")
            if f_gen is not None:
                has_clkgen = True
                # v++ takes the kernel frequency in integer MHz
                if abs(float(f_gen) - self.f_mhz) > 0.01:
                    raise Exception(
                        "Kernel %s derives ap_clk2x from an ap_clk of %s MHz, but the "
                        "link targets %d MHz: choose a clock period with an integer "
                        "frequency in MHz." % (node.name, f_gen, self.f_mhz)
                    )
        if has_clkgen and self.clk2x_clock_ids is not None:
            raise Exception(
                "Kernels with an internal clock generator run on kernel clock 0, "
                "not on the platform clocks clk2x_clock_ids."
            )
        return has_clkgen

    def apply(self, model: ModelWrapper) -> tuple[ModelWrapper, bool]:
        _check_vitis_envvars()
        has_clkgen = self.check_kernel_clocks(model)
        # create a config file and empty list of xo files
        config = ["[connectivity]"]
        clock_config = []
        object_files = []
        idma_idx = 0
        odma_idx = 0
        mem_idx = 0
        instance_names = {}
        for node in model.graph.node:
            assert node.op_type == "StreamingDataflowPartition", "Invalid link graph"
            sdp_node = getCustomOp(node)
            dataflow_model_filename = sdp_node.get_nodeattr("model")
            kernel_model = ModelWrapper(dataflow_model_filename)
            kernel_xo = kernel_model.get_metadata_prop("vitis_xo")
            object_files.append(kernel_xo)
            # gather info on connectivity
            # assume each node connected to outputs/inputs is DMA:
            # has axis, aximm and axilite
            # everything else is axis-only
            # assume only one connection from each ip to the next
            if len(node.input) == 0:
                producer = None
            else:
                producer = model.find_producer(node.input[0])
            consumer = model.find_consumers(node.output[0])
            # define kernel instances
            # name kernels connected to graph inputs as idmaxx
            # name kernels connected to graph inputs as odmaxx
            # TODO not a good way of checking for external in/out
            # check top-level in/out list instead
            if producer is None:
                instance_names[node.name] = "idma" + str(idma_idx)
                config.append("nk=%s:1:%s" % (node.name, instance_names[node.name]))
                idma_idx += 1
            elif consumer == []:
                instance_names[node.name] = "odma" + str(odma_idx)
                config.append("nk=%s:1:%s" % (node.name, instance_names[node.name]))
                odma_idx += 1
            else:
                instance_names[node.name] = node.name
                config.append("nk=%s:1:%s" % (node.name, instance_names[node.name]))
            sdp_node.set_nodeattr("instance_name", instance_names[node.name])
            if self.clk2x_clock_ids is not None:
                ifnames = json.loads(kernel_model.get_metadata_prop("vivado_stitch_ifnames"))
                clk_id, clk2x_id = self.clk2x_clock_ids
                clock_config.append("id=%d:%s.ap_clk" % (clk_id, instance_names[node.name]))
                if ifnames.get("clk2x"):
                    clock_config.append("id=%d:%s.ap_clk2x" % (clk2x_id, instance_names[node.name]))
            # explicitly assign SLRs if the slr attribute is not -1
            node_slr = sdp_node.get_nodeattr("slr")
            if node_slr != -1:
                config.append("slr=%s:SLR%d" % (instance_names[node.name], node_slr))
            # assign memory banks
            if producer is None or consumer is None or consumer == []:
                node_mem_port = sdp_node.get_nodeattr("mem_port")
                if node_mem_port == "":
                    # configure good defaults based on board
                    if "u50" in self.vitis_platform or "u55c" in self.vitis_platform:
                        # Use HBM where available (also U50 does not have DDR)
                        mem_type = "HBM"
                        node_mem_port = "%s[%d]" % (mem_type, mem_idx)
                        # mem_idx += 1
                    elif "u200" in self.vitis_platform:
                        # Use DDR controller in static region of U200
                        mem_type = "DDR"
                        mem_idx = 1
                        node_mem_port = "%s[%d]" % (mem_type, mem_idx)
                    elif "u250" in self.vitis_platform:
                        # Use DDR controller on the node's SLR if set, otherwise 0
                        mem_type = "DDR"
                        if node_slr == -1:
                            mem_idx = 0
                        else:
                            mem_idx = node_slr
                        node_mem_port = "%s[%d]" % (mem_type, mem_idx)
                    else:
                        mem_type = "DDR"
                        mem_idx = 1
                        node_mem_port = "%s[%d]" % (mem_type, mem_idx)
                config.append("sp=%s.m_axi_gmem0:%s" % (instance_names[node.name], node_mem_port))
            # connect streams
            if producer is not None:
                for i in range(len(node.input)):
                    producer = model.find_producer(node.input[i])
                    if producer is not None:
                        j = list(producer.output).index(node.input[i])
                        config.append(
                            "stream_connect=%s.m_axis_%d:%s.s_axis_%d"
                            % (
                                instance_names[producer.name],
                                j,
                                instance_names[node.name],
                                i,
                            )
                        )

        # create a temporary folder for the project
        link_dir = make_build_dir(prefix="vitis_link_proj_")
        model.set_metadata_prop("vitis_link_proj", link_dir)

        if clock_config:
            config += ["[clock]"] + clock_config

        vivado_props = []
        if self.clk2x_clock_ids is None:
            # Release note alveo-kernel-clock: Vitis fails to derive the constraint of the
            # kernel clock on (non-Versal) Alveo platforms: its clock wizard helper
            # gets the project instead of the part ("[Ip 78-110] Invalid part string
            # Project") and the kernel clock is constrained to the 100 MHz reference
            # of its MMCM. Re-constrain it to f_mhz before opt_design.
            clk_hook = link_dir + "/finn_kernel_clk.tcl"
            with open(clk_hook, "w") as f:
                f.write(templates.vitis_kernel_clk_tcl.replace("@F_MHZ@", str(self.f_mhz)))
            vivado_props.append("run.impl_1.STEPS.OPT_DESIGN.TCL.PRE=%s" % clk_hook)
        # add Vivado physopt directives if desired
        if self.strategy == VitisOptStrategy.PERFORMANCE_BEST:
            vivado_props += [
                "run.impl_1.STEPS.OPT_DESIGN.ARGS.DIRECTIVE=ExploreWithRemap",
                "run.impl_1.STEPS.PLACE_DESIGN.ARGS.DIRECTIVE=Explore",
                "run.impl_1.STEPS.PHYS_OPT_DESIGN.IS_ENABLED=true",
                "run.impl_1.STEPS.PHYS_OPT_DESIGN.ARGS.DIRECTIVE=Explore",
                "run.impl_1.STEPS.ROUTE_DESIGN.ARGS.DIRECTIVE=Explore",
            ]
        if vivado_props:
            config += ["[vivado]"] + ["prop=" + prop for prop in vivado_props]
        if has_clkgen:
            # the clock generators are configured for f_mhz: let v++ fail rather
            # than lower the kernel clock if timing fails
            config.append("[advanced]")
            config.append("param=compiler.enableAutoFrequencyScaling=false")

        with open(link_dir + "/config.txt", "w") as f:
            f.write("\n".join(config) + "\n")

        # create tcl script to generate resource report in XML format
        gen_rep_xml = templates.vitis_gen_xml_report_tcl_template
        gen_rep_xml = gen_rep_xml.replace("$VITIS_PROJ_PATH$", link_dir)
        with open(link_dir + "/gen_report_xml.tcl", "w") as f:
            f.write(gen_rep_xml)

        debug_commands = []
        if self.enable_debug:
            for inst in list(instance_names.values()):
                debug_commands.extend(["--dk", "chipscope:%s" % inst])

        script = link_dir + "/run_vitis_link.sh"
        command = ["v++", "-t", "hw", "--platform", self.vitis_platform, "--link"]
        command.extend(object_files)
        if self.clk2x_clock_ids is None:
            command.extend(["--kernel_frequency", str(self.f_mhz)])
        command.extend(
            [
                "--config",
                "config.txt",
                "--optimize",
                str(self.strategy.value),
                "--save-temps",
                "-R2",
            ]
        )
        command.extend(debug_commands)
        run_tool(command, cwd=link_dir, replay=script)
        # TODO rename xclbin appropriately here?
        xclbin = link_dir + "/a.xclbin"
        assert os.path.isfile(xclbin), (
            "Vitis .xclbin file not created, check logs under %s" % link_dir
        )
        model.set_metadata_prop("bitfile", xclbin)

        # run Vivado to gen xml report
        gen_rep_xml_sh = link_dir + "/gen_report_xml.sh"
        run_tool(
            ["vivado", "-mode", "batch", "-source", "gen_report_xml.tcl"],
            cwd=link_dir,
            replay=gen_rep_xml_sh,
        )
        # filename for the synth utilization report
        synth_report_filename = link_dir + "/synth_report.xml"
        assert os.path.isfile(synth_report_filename), (
            "Vivado synthesis report not created, check logs under %s" % link_dir
        )
        model.set_metadata_prop("vivado_synth_rpt", synth_report_filename)
        return (model, False)


def _slash_link_command(
    tool: str,
    config_path: str | Path,
    vbin_path: str | Path,
    component_xml_paths: Sequence[str | Path],
    build_hardware: bool,
) -> list[str]:
    """Build the argv for a single SLASH linker "link" invocation.

    :parameter tool: command used to invoke the SLASH linker.
    :parameter config_path: path to the generated connectivity config.
    :parameter vbin_path: path the linker should write the VBIN to.
    :parameter component_xml_paths: IP-XACT component.xml files, one per kernel.
    :parameter build_hardware: if True, link a hardware image, otherwise a simulation image.
    :return: argv list for a single linker subprocess invocation.
    """
    return [
        tool,
        "link",
        "--config",
        str(config_path),
        "--platform",
        "hw" if build_hardware else "sim",
        "--out",
        str(vbin_path),
        "--kernels",
    ] + [str(path) for path in component_xml_paths]


def _slash_link_argv(
    config_path: str | Path,
    vbin_path: str | Path,
    component_xml_paths: Sequence[str | Path],
    build_hardware: bool,
) -> list[str]:
    return _slash_link_command(
        "slashkit", config_path, vbin_path, component_xml_paths, build_hardware
    )


class SlashLink(Transformation):
    """Create a VBIN file with SLASH.

    Outcome if successful: sets the "bitfile" and "slash_report" attribute in the ONNX
    ModelProto's metadata_props field with the VBIN's and synthesis report's
    full path as value.

    Args:
        build_hardware: If True, SlashLink will build a hardware programming image.
            Otherwise, it will create a simulation image.
    """

    def __init__(self, build_hardware: bool = True) -> None:
        super().__init__()
        self.build_hardware = build_hardware

    def apply(self, model: ModelWrapper) -> tuple[ModelWrapper, bool]:
        check_no_clk2x(model, "slash-vrt")
        # create a temporary folder for the project and check out SLASH
        link_dir = Path(make_build_dir(prefix="slash_link_proj_"))
        model.set_metadata_prop("slash_link_proj", str(link_dir))

        # generate config file for SLASH
        config = ["[connectivity]\n"]
        component_xml_paths = []
        idma_idx = 0
        odma_idx = 0
        mem_idx = 0
        instance_names = {}
        for node in model.graph.node:
            assert node.op_type == "StreamingDataflowPartition", "Invalid link graph"
            sdp_node = getCustomOp(node)
            dataflow_model_filename = sdp_node.get_nodeattr("model")
            kernel_model = ModelWrapper(dataflow_model_filename)
            _check_slash_axilite_compat(kernel_model, node.name)

            vivado_proj_dir = Path(kernel_model.get_metadata_prop("vivado_stitch_proj"))
            component_xml_path = vivado_proj_dir / "ip" / "component.xml"
            assert component_xml_path.is_file(), f"Missing component.xml for {node.name}"
            component_xml_paths.append(component_xml_path)

            # gather info on connectivity
            # assume each node connected to outputs/inputs is DMA:
            # has axis, aximm and axilite
            # everything else is axis-only
            # assume only one connection from each ip to the next
            if len(node.input) == 0:
                producer = None
            else:
                producer = model.find_producer(node.input[0])
            consumer = model.find_consumers(node.output[0])

            # define kernel instances
            # name kernels connected to graph inputs as idmaxx
            # name kernels connected to graph inputs as odmaxx
            # TODO not a good way of checking for external in/out
            # check top-level in/out list instead
            if producer is None:
                instance_name = "idma" + str(idma_idx)
                idma_idx += 1
            elif consumer == []:
                instance_name = "odma" + str(odma_idx)
                odma_idx += 1
            else:
                instance_name = node.name
            instance_names[node.name] = instance_name
            config.append("nk=%s:1:%s\n" % (node.name, instance_name))
            sdp_node.set_nodeattr("instance_name", instance_name)

            if producer is None or consumer is None or consumer == []:
                node_mem_port = sdp_node.get_nodeattr("mem_port")
                if node_mem_port == "":
                    node_mem_port = f"HBM{mem_idx}"
                    mem_idx += 1
                config.append(f"sp={instance_name}.m_axi_gmem0:{node_mem_port}\n")

            # connect streams
            if producer is not None:
                for i in range(len(node.input)):
                    producer = model.find_producer(node.input[i])
                    if producer is None:
                        continue

                    j = list(producer.output).index(node.input[i])
                    config.append(
                        "stream_connect=%s.m_axis_%d:%s.s_axis_%d\n"
                        % (
                            instance_names[producer.name],
                            j,
                            instance_names[node.name],
                            i,
                        )
                    )

        # Write the configuration
        config_path = link_dir / "config.cfg"
        with open(config_path, "w") as f:
            f.writelines(config)

        # Construct the linker invocation
        vbin_path = link_dir / "finn.vbin"
        command = _slash_link_argv(config_path, vbin_path, component_xml_paths, self.build_hardware)

        run_tool(command, cwd=link_dir, replay=link_dir / "run_slash_link.sh")
        log_path = link_dir / "run_slash_link.stdout.log"

        assert (
            vbin_path.is_file()
        ), f"SLASH linking failed, no bitfile generated. Check {log_path} for details."
        model.set_metadata_prop("bitfile", str(vbin_path))

        if self.build_hardware:
            report_path = link_dir / "finn.vbin.prj" / "report_utilization_finn.xml"
            assert (
                report_path.is_file()
            ), f"SLASH linking failed, no report generated. Check {log_path} for details."
            model.set_metadata_prop("slash_report", str(report_path))

        return (model, False)

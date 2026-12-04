#############################################################################
# Copyright (C) 2025, Advanced Micro Devices, Inc.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# @brief	rtlsim_multi_io interface adapter for FINN XSI
# @author	Yaman Umuroglu <yaman.umuroglu@amd.com>
#############################################################################

import errno
import os
import os.path
import shutil
import xsi
from finn_xsi.sim_engine import SimEngine
from finn_xsi.srcutil import order_pkg_first
from typing import Optional

from finn.util.basic import get_rtlsim_timeout_error_message
from finn.util.launcher import ToolUnavailable, run_tool


def locate_glbl() -> Optional[str]:
    """
    Tries to determine the glbl.v file path from environment variables.
    Returns None if it cannot be found.
    """
    # Get GLBL from the Vitis environment variable
    vivado_path = os.environ.get("XILINX_VIVADO")
    if vivado_path:
        glbl_path = os.path.join(vivado_path, "data", "verilog", "src", "glbl.v")
        if os.path.isfile(glbl_path):
            return glbl_path
    return None


#: Files that HDL elaboration reads (e.g. the compressor schedule cache read
#: by VHDL textio): copied into the simulation directory, xelab's working
#: directory, so that the HDL finds them by plain name.
DATA_SUFFIXES = (".idx", ".hex")


def compile_sim_obj(top_module_name, source_list, sim_out_dir, debug=False, behav=False):
    for src in source_list:
        if src.endswith(DATA_SUFFIXES):
            shutil.copy(src, sim_out_dir)
    # create a .prj file with the source files
    with open(sim_out_dir + "/rtlsim.prj", "w") as f:
        glbl = locate_glbl()
        if glbl is not None:
            f.write(f"verilog work {glbl}\n")

        # extract (unique, by using a set) verilog headers for inclusion
        verilog_headers = {
            os.path.dirname(x) for x in source_list if x.endswith(".vh") or x.endswith(".svh")
        }
        verilog_header_incl_str = " ".join(["--include " + x for x in verilog_headers])

        # packages must come before the modules that import them
        srcs_list = order_pkg_first(source_list)
        for src_line in srcs_list:
            if src_line.endswith(".v"):
                f.write(f"verilog work {verilog_header_incl_str} {src_line}\n")
            elif src_line.endswith(".vhd"):
                # note that Verilog header incls are not added for VHDL
                f.write(f"vhdl2008 work {src_line}\n")
            elif src_line.endswith(".vhdl"):
                # finn-rtllib's VHDL sources are VHDL-2019
                f.write(f"vhdl2019 work {src_line}\n")
            elif src_line.endswith(".sv"):
                f.write(f"sv work {verilog_header_incl_str} {src_line}\n")
            elif src_line.endswith(DATA_SUFFIXES):
                continue
            elif src_line.endswith(".vh") or src_line.endswith(".svh"):
                # skip adding Verilog headers directly (see verilog_header_incl_str)
                continue
            else:
                raise Exception(f"Unknown extension for .prj file sources: {src_line}")

    # now call xelab to generate the .so for the design to be simulated
    # list of libs for xelab retrieved from Vitis HLS cosim cmdline
    # the particular lib version used depends on the Vivado/Vitis version being used
    # but putting in multiple (nonpresent) versions seems to pose no problem as long
    # as the correct one is also in there. at least this is how Vitis HLS cosim is
    # handling it.
    # TODO make this an optional param instead of hardcoding
    xelab_libs = [
        "smartconnect_v1_0",
        "axi_protocol_checker_v1_1_12",
        "axi_protocol_checker_v1_1_13",
        "axis_protocol_checker_v1_1_11",
        "axis_protocol_checker_v1_1_12",
        "xil_defaultlib",
        "unisims_ver",
        "xpm",
        "floating_point_v7_1_16",
        "floating_point_v7_0_21",
        "floating_point_v7_1_18",
        "floating_point_v7_1_15",
        "floating_point_v7_1_19",
        "floating_point_v7_1_21",
        "floating_point_v7_0_26",
    ]

    cmd_xelab = [
        "xelab",
        "work." + top_module_name,
        "-relax",
        "-prj",
        "rtlsim.prj",
        "-dll",
        "-s",
        top_module_name,
    ]
    # Xelab defaults to "auto" threading, which can expand to hundreds of
    # workers on shared servers. Large stitched FINNLoop designs have shown
    # intermittent elaborator SIGABRTs in that mode, so keep the default
    # bounded while still allowing explicit override.
    xelab_mt = os.environ.get("FINN_XELAB_MT", os.environ.get("NUM_DEFAULT_WORKERS", "8"))
    if xelab_mt == "1":
        xelab_mt = "off"
    cmd_xelab.extend(["--mt", xelab_mt])
    if debug:
        cmd_xelab.append("-debug")
        cmd_xelab.append("all")
    if behav:
        cmd_xelab.append("-define")
        cmd_xelab.append("FINN_SIMULATION")
    for lib in xelab_libs:
        cmd_xelab.append("-L")
        cmd_xelab.append(lib)

    if locate_glbl() is not None:
        cmd_xelab.insert(1, "work.glbl")

    run_tool(
        cmd_xelab,
        cwd=sim_out_dir,
        replay=os.path.join(sim_out_dir, "compile_xelab.sh"),
        log_output=True,
    )
    out_so_relative_path = "xsim.dir/%s/xsimk.so" % top_module_name
    out_so_full_path = sim_out_dir + "/" + out_so_relative_path

    if not os.path.isfile(out_so_full_path):
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), out_so_full_path)

    return (sim_out_dir, out_so_relative_path)


def get_simkernel_so():
    """Return the file name of the XSI simulation kernel library of the Vivado
    installation in XILINX_VIVADO. Vivado 2024.2 renamed it from
    librdi_simulator_kernel.so to libxv_simulator_kernel.so."""
    vivado_path = os.environ.get("XILINX_VIVADO")
    if not vivado_path:
        raise ToolUnavailable("vivado", "XILINX_VIVADO is not set")
    lib_dir = os.path.join(vivado_path, "lib", "lnx64.o")
    for simkernel_so in ("libxv_simulator_kernel.so", "librdi_simulator_kernel.so"):
        if os.path.isfile(os.path.join(lib_dir, simkernel_so)):
            return simkernel_so
    raise ToolUnavailable("vivado", f"no XSI simulation kernel library in {lib_dir}")


def load_sim_obj(sim_out_dir, out_so_relative_path, tracefile=None, simkernel_so=None):
    if simkernel_so is None:
        simkernel_so = get_simkernel_so()
    # The xsim kernel opens some snapshot files lazily during simulation, e.g.
    # xsim.dir/<top>/xsim.svtype on the first executed $readmemh (XPM memories with
    # a MEMORY_INIT_FILE do so at #10). With a relative design path, these lookups
    # use the process CWD at that later time and abort the process (exit(1)) if it
    # is no longer sim_out_dir. Hence, load by absolute paths and pass the snapshot
    # directory as xsimDir, which does not change the CWD at all.
    sim_out_dir = os.path.abspath(sim_out_dir)
    transcript = os.path.join(sim_out_dir, "rtlsim.log")
    if tracefile:
        # relative trace files land in sim_out_dir
        tracefile = os.path.join(sim_out_dir, tracefile)
    if xsi.has_xsim_dir:
        sim = SimEngine(
            simkernel_so,
            os.path.join(sim_out_dir, out_so_relative_path),
            tracefile,
            os.path.join(sim_out_dir, "xsim.dir"),
            transcript,
        )
    else:
        # XSI < 2023.1 lacks xsimDir: fall back to a temporary chdir around the
        # design load. Only covers lazy file accesses during the load itself (e.g.
        # $readmemh at t=0), not ones after the first time advance.
        oldcwd = os.getcwd()
        os.chdir(sim_out_dir)
        try:
            sim = SimEngine(simkernel_so, out_so_relative_path, tracefile, transcript=transcript)
        finally:
            os.chdir(oldcwd)
    if tracefile:
        sim.top.trace_all()
    # messages from the design load, incl. t=0 initial blocks
    sim.drain_messages()
    return sim


def reset_rtlsim(
    sim, rst_name="ap_rst_n", active_low=True, clk_name="ap_clk", clk2x_name="ap_clk2x", n_cycles=16
):
    sim.do_reset()
    sim.run()


def close_rtlsim(sim):
    try:
        sim_finish = sim.top.getPort("sim_finish")
        if sim_finish is not None:
            sim_finish.set(1).write_back()
            sim.cycle({})
        # messages since the last run(), incl. final-block output
        sim.drain_messages()
    finally:
        # Explicitly finalize the design (calls xsi_close -> flushes+closes the
        # .wdb) instead of relying on GC of sim.top. Port back-refs and the pybind
        # use_map can keep the Design alive past `del sim`, so without this the
        # waveform can be left unflushed on a timeout/pdb exit, corrupting its
        # trace tail.
        close = getattr(sim.top, "close", None)
        if close is not None:
            close()
    del sim


def rtlsim_multi_io(
    sim,
    io_dict,
    num_out_values,
    sname="_V_V",
    liveness_threshold=10000,
    liveness_estimate=None,
    output_frame_sizes=None,
):
    if len(io_dict["outputs"]) > 1:
        assert isinstance(
            num_out_values, dict
        ), "num_out_values must be dict for multiple output streams"
    else:
        # num_out_values is provided as integer (indicating the expected
        # outputs from the single output stream) - make into dict
        oname = list(io_dict["outputs"].keys())[0]
        num_out_values = {oname: num_out_values}

    if output_frame_sizes is not None and not isinstance(output_frame_sizes, dict):
        assert (
            len(io_dict["outputs"]) == 1
        ), "Output frame sizes must be a dict for multiple outputs"
        oname = list(io_dict["outputs"].keys())[0]
        output_frame_sizes = {oname: output_frame_sizes}

    # FINN XSI expects hex strings, while rtlsim_multi_io uses
    # lists of arbitrary-precision integers, so need to convert
    # inputs and outputs to appropriate format
    # TODO: refactor components&data packing to directly generate and consume
    # hex strings instead of arb-prec Python integers
    for inp in io_dict["inputs"]:
        arbprec_int_input = io_dict["inputs"][inp]
        hexstring_input = map(lambda var: f"{var:0x}", arbprec_int_input)
        stream_name = inp + sname
        sim.stream_input(stream_name, hexstring_input)

    hex_output_streams = {}
    watchdogs = []
    for out in io_dict["outputs"]:
        stream_name = out + sname
        watchdog = sim.create_watchdog(f"{stream_name} timeout", liveness_threshold)
        watchdogs.append(watchdog)
        hex_output_streams[out] = sim.collect_output(
            stream_name,
            num_out_values[out],
            watchdog=watchdog,
            frame_size=None if output_frame_sizes is None else output_frame_sizes[out],
        )

    start_ticks = sim.ticks
    try:
        ret = sim.run()
        if len(ret) > 0:
            assert False, (
                get_rtlsim_timeout_error_message(liveness_threshold, liveness_estimate)
                + f" Triggered watchdogs: {str(ret)}. Check rtlsim_trace if any."
            )
        end_ticks = sim.ticks
        for out in io_dict["outputs"]:
            io_dict["outputs"][out] = list(
                map(lambda var: int(var, base=16), hex_output_streams[out])
            )
    finally:
        # Remove the per-output watchdogs so they do not outlive this data pass.
        # sim.watchdogs is persistent; a leftover (already-exhausted) watchdog
        # would keep ticking and prematurely abort any later sim.run(), e.g. a
        # post-hook AXI-Lite weight read-back (see test_fpgadataflow_dotprod_stitched).
        for watchdog in watchdogs:
            if watchdog in sim.watchdogs:
                sim.remove_watchdog(watchdog)

    if output_frame_sizes is not None:
        # cycles (relative to the start of this pass) at which each output
        # stream completed a frame
        completion_cycles = {
            out: [int(tick - start_ticks) for tick in collector.completion_ticks]
            for out, collector in hex_output_streams.items()
        }
        return end_ticks - start_ticks, completion_cycles

    return end_ticks - start_ticks

# Copyright (c) 2020-2022 Xilinx, Inc.
# Copyright (C) 2022-2025, Advanced Micro Devices, Inc.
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

import pytest

import glob
import json
import numpy as np
import os
import re
from qonnx.core.modelwrapper import ModelWrapper
from shutil import copytree

from finn import resources
from finn.builder.build_dataflow import build_dataflow_directory
from finn.util.basic import make_build_dir


@pytest.mark.slow
@pytest.mark.vivado
@pytest.mark.end2end
def test_end2end_build_dataflow_directory():
    test_dir = make_build_dir("test_build_dataflow_directory_")
    target_dir = test_dir + "/build_dataflow"
    example_data_dir = resources.join("qnn-data", "build_dataflow")
    copytree(example_data_dir, target_dir)
    # disable pdb postmortem on the copy only, the shipped example keeps the default
    cfg_file = target_dir + "/dataflow_build_config.json"
    with open(cfg_file) as f:
        cfg_json = json.load(f)
    cfg_json["enable_build_pdb_debug"] = False
    with open(cfg_file, "w") as f:
        json.dump(cfg_json, f, indent=2)
    build_dataflow_directory(target_dir)
    # check the generated files
    output_dir = target_dir + "/output_tfc_w1a1_AUP-ZU3_8GB"
    assert os.path.isfile(output_dir + "/build_dataflow.log")
    assert os.path.isfile(output_dir + "/time_per_step.json")
    assert os.path.isfile(output_dir + "/auto_folding_config.json")
    assert os.path.isfile(output_dir + "/final_hw_config.json")
    assert os.path.isfile(output_dir + "/template_specialize_layers_config.json")
    assert os.path.isfile(output_dir + "/stitched_ip/ip/component.xml")
    # Portable RTL export checks
    assert os.path.isdir(output_dir + "/portable_rtl")
    assert os.path.isdir(output_dir + "/portable_rtl/rtl")
    assert os.path.isdir(output_dir + "/portable_rtl/data")
    assert os.path.isfile(output_dir + "/portable_rtl/filelist.f")
    assert os.path.isfile(output_dir + "/portable_rtl/sources.tcl")
    assert os.path.isfile(output_dir + "/portable_rtl/README.md")
    # every decoupled layer reads its own weights: the INIT_FILEs of the memstream
    # wrappers' cores (all memblock.dat originally) must be distinct, exported files
    src_dir = output_dir + "/portable_rtl/rtl/src"
    init_files = []
    for core in glob.glob(src_dir + "/*_memstream_wrapper_core.sv"):
        with open(core) as f:
            init_files.append(re.search(r'\.INIT_FILE\("([^"]+)"\)', f.read()).group(1))
    assert len(init_files) >= 2
    assert len(set(init_files)) == len(init_files)
    for init_file in init_files:
        assert os.path.isfile(os.path.join(src_dir, init_file))
    assert os.path.isfile(output_dir + "/driver/driver.py")
    assert os.path.isfile(output_dir + "/report/estimate_layer_cycles.json")
    assert os.path.isfile(output_dir + "/report/estimate_layer_resources.json")
    assert os.path.isfile(output_dir + "/report/rtlsim_perf_batch_2.wdb")
    assert os.path.isfile(output_dir + "/report/fifosim_trace.wdb")
    assert os.path.isfile(output_dir + "/report/estimate_layer_config_alternatives.json")
    assert os.path.isfile(output_dir + "/report/estimate_network_performance.json")
    assert os.path.isfile(output_dir + "/report/ooc_synth_and_timing.json")
    assert os.path.isfile(output_dir + "/report/rtlsim_performance.json")

    # Exercise the complete multi-frame XSI path. These assertions use raw
    # harness statistics so that first/last completion accounting regressions
    # cannot be hidden by downstream throughput arithmetic.
    with open(output_dir + "/report/rtlsim_performance.json") as f:
        rtlsim_perf = json.load(f)
    assert rtlsim_perf["TIMEOUT"] == 0
    assert rtlsim_perf["UNFINISHED_INS"] == 0
    assert rtlsim_perf["UNFINISHED_OUTS"] == 0
    assert rtlsim_perf["completed_output_frames"] == 2
    assert rtlsim_perf["latency_cycles"] > 0
    assert rtlsim_perf["latency_cycles"] < rtlsim_perf["cycles"]
    assert rtlsim_perf["interval_valid"] == 1
    assert rtlsim_perf["interval_cycles"] > 0
    assert rtlsim_perf["steady_state_frames"] == 1
    assert rtlsim_perf["steady_state_cycles"] == rtlsim_perf["interval_cycles"]
    assert (
        rtlsim_perf["latency_cycles"] + rtlsim_perf["steady_state_cycles"] <= rtlsim_perf["cycles"]
    )
    assert rtlsim_perf["stable_throughput_valid"] is True
    expected_stable_throughput = 1.0e9 / (10.0 * rtlsim_perf["steady_state_cycles"])
    assert rtlsim_perf["stable_throughput[images/s]"] == pytest.approx(expected_stable_throughput)

    # Verify OOC P&R flow results are present in report directory
    assert os.path.isfile(
        output_dir + "/report/ooc_synth_and_timing.json"
    ), "OOC P&R results not found in report directory"

    # Also verify the raw Vivado reports are in stitched_ip
    assert os.path.isfile(
        output_dir + "/stitched_ip/ooc_utilization.rpt"
    ), "OOC utilization report not found in stitched_ip directory"
    assert os.path.isfile(output_dir + "/bitfile/finn-accel.bit")
    assert os.path.isfile(output_dir + "/bitfile/finn-accel.hwh")
    assert os.path.isfile(output_dir + "/report/post_synth_resources.xml")
    assert os.path.isfile(output_dir + "/report/post_route_timing.rpt")
    assert os.path.isfile(output_dir + "/report/post_synth_resources.json")
    # verification outputs
    verif_batchsize = np.load(target_dir + "/input.npy").shape[0]
    # Load model to get node names for waveform verification
    intermediate_models_dir = output_dir + "/intermediate_models"
    model = ModelWrapper(intermediate_models_dir + "/step_hw_ipgen.onnx")

    for i in range(verif_batchsize):
        verify_out_dir = output_dir + "/verification_output"
        assert os.path.isfile(verify_out_dir + f"/verify_initial_python_{i}_SUCCESS.npy")
        assert os.path.isfile(verify_out_dir + f"/verify_streamlined_python_{i}_SUCCESS.npy")
        assert os.path.isfile(verify_out_dir + f"/verify_folded_hls_cppsim_{i}_SUCCESS.npy")
        assert os.path.isfile(verify_out_dir + f"/verify_node_by_node_rtlsim_{i}_SUCCESS.npy")
        assert os.path.isfile(verify_out_dir + f"/verify_stitched_ip_rtlsim_{i}_SUCCESS.npy")

        # Check stitched IP rtlsim waveform in its subfolder
        stitched_waveform_dir = verify_out_dir + "/stitched_ip_rtlsim_waveforms"
        assert os.path.isfile(stitched_waveform_dir + f"/verify_rtlsim_{i}.wdb")

        # Check that node-by-node rtlsim waveforms were created for each node
        # Skip FIFO nodes as they use pass-through execution (no RTL simulation)
        node_waveform_dir = verify_out_dir + "/node_by_node_rtlsim_waveforms"
        for node in model.graph.node:
            if node.op_type.startswith("StreamingFIFO"):
                continue
            assert os.path.isfile(
                node_waveform_dir + f"/{node.name}_rtlsim_{i}.wdb"
            ), f"Missing waveform for node {node.name} in batch {i}"

    # Check debug_fifo log files were created (enabled in dataflow_build_config.json)
    fifo_log_base = output_dir + "/debug/fifo_logs"
    assert os.path.isdir(fifo_log_base), "FIFO debug log directory not created"

    # Check that fifo_sizing phase logs were created
    fifo_sizing_dir = fifo_log_base + "/fifo_sizing/main"
    assert os.path.isdir(fifo_sizing_dir), "FIFO sizing log directory not created"
    fifo_sizing_logs = [f for f in os.listdir(fifo_sizing_dir) if f.endswith(".log")]
    assert len(fifo_sizing_logs) > 0, "No FIFO debug logs created during fifo_sizing phase"

    # Check that the pre-FIFO-sim model snapshot was created alongside the logs
    assert os.path.isfile(
        fifo_sizing_dir + "/intermediate_models/pre_fifosim.onnx"
    ), "No pre-FIFO-sim model snapshot created during fifo_sizing phase"

    # Check that stitched_ip_rtlsim phase logs were created
    stitched_rtlsim_dir = fifo_log_base + "/stitched_ip_rtlsim/main"
    assert os.path.isdir(stitched_rtlsim_dir), "Stitched IP rtlsim log directory not created"
    stitched_logs = [f for f in os.listdir(stitched_rtlsim_dir) if f.endswith(".log")]
    assert len(stitched_logs) > 0, "No FIFO debug logs created during stitched_ip_rtlsim phase"

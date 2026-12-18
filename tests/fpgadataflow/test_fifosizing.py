# Copyright (c) 2022 Xilinx, Inc.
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


import pytest

import json
import numpy as np
import os
import re
import torch
from brevitas.export import export_qonnx
from onnx import TensorProto, helper
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.general import GiveUniqueNodeNames
from qonnx.transformation.infer_datatypes import InferDataTypes
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.util.basic import gen_finn_dt_tensor, qonnx_make_model

import finn.builder.build_dataflow as build
import finn.builder.build_dataflow_config as build_cfg
from finn.analysis.fpgadataflow.fifo_transaction_counts import fifo_transaction_counts
from finn.transformation.fpgadataflow.set_fifo_depths import (
    InsertAndSetFIFODepths,
    check_fifo_gauge_overflow,
)
from finn.transformation.fpgadataflow.specialize_layers import SpecializeLayers
from finn.util import finnlib
from finn.util.basic import make_build_dir, robust_rmtree
from finn.util.rtlsim import (
    check_fifo_log_consistency,
    parse_fifo_log,
    read_fifo_log_snapshot,
)
from finn.util.test import get_trained_network_and_ishape

FPGAPART = "xc7z020clg400-1"


def fetch_test_model(topology, wbits=2, abits=2):
    tmp_output_dir = make_build_dir("build_fifosizing_%s_" % topology)
    (model, ishape) = get_trained_network_and_ishape(topology, wbits, abits)
    chkpt_name = tmp_output_dir + "/model.onnx"
    export_qonnx(model, torch.randn(ishape), chkpt_name, dynamo=False)
    return tmp_output_dir


@pytest.mark.slow
@pytest.mark.vivado
@pytest.mark.fpgadataflow
@pytest.mark.parametrize(
    "method",
    [
        "heuristic_analytical",
        "heuristic_rtlsim",
        "largefifo_rtlsim",
    ],
)
@pytest.mark.parametrize(
    "topology",
    [
        "tfc",
        "cnv",
    ],
)
def test_fifosizing_linear(method, topology):
    tmp_output_dir = fetch_test_model(topology)
    # ``method`` is the auto_fifo_strategy value itself
    auto_fifo_strategy = method

    cfg = build_cfg.DataflowBuildConfig(
        output_dir=tmp_output_dir,
        enable_build_pdb_debug=False,
        auto_fifo_depths=True,
        auto_fifo_strategy=auto_fifo_strategy,
        target_fps=10000 if topology == "tfc" else 1000,
        synth_clk_period_ns=10.0,
        board="AUP-ZU3_8GB",
        rtlsim_batch_size=100 if topology == "tfc" else 2,
        generate_outputs=[
            build_cfg.DataflowOutputType.ESTIMATE_REPORTS,
            build_cfg.DataflowOutputType.STITCHED_IP,
            build_cfg.DataflowOutputType.RTLSIM_PERFORMANCE,
        ],
    )
    build.build_dataflow_cfg(tmp_output_dir + "/model.onnx", cfg)
    with open(tmp_output_dir + "/report/estimate_network_performance.json") as f:
        est_data = json.load(f)
    with open(tmp_output_dir + "/report/rtlsim_performance.json") as f:
        sim_data = json.load(f)
    assert sim_data["completed_output_frames"] == cfg.rtlsim_batch_size
    assert sim_data["interval_valid"] == 1
    assert sim_data["interval_is_steady_state"] is True
    assert sim_data["steady_state_frames"] == cfg.rtlsim_batch_size - 1
    assert sim_data["steady_state_cycles"] > 0
    assert sim_data["stable_throughput_valid"] is True
    expected_stable_throughput = (
        sim_data["steady_state_frames"]
        * 1.0e9
        / (cfg.synth_clk_period_ns * sim_data["steady_state_cycles"])
    )
    assert sim_data["stable_throughput[images/s]"] == pytest.approx(expected_stable_throughput)
    assert (
        float(sim_data["stable_throughput[images/s]"]) / float(est_data["estimated_throughput_fps"])
        > 0.9
    )
    # now run the same build using the generated folding and FIFO config
    tmp_output_dir_cmp = fetch_test_model(topology)
    cfg_cmp = cfg
    cfg_cmp.output_dir = tmp_output_dir_cmp
    cfg_cmp.auto_fifo_depths = False
    cfg_cmp.target_fps = None
    cfg_cmp.generate_outputs = [build_cfg.DataflowOutputType.STITCHED_IP]
    cfg_cmp.folding_config_file = tmp_output_dir + "/final_hw_config.json"
    build.build_dataflow_cfg(tmp_output_dir_cmp + "/model.onnx", cfg_cmp)

    model0 = ModelWrapper(tmp_output_dir + "/intermediate_models/step_create_stitched_ip.onnx")
    model1 = ModelWrapper(tmp_output_dir_cmp + "/intermediate_models/step_create_stitched_ip.onnx")
    assert len(model0.graph.node) == len(model1.graph.node)
    for i in range(len(model0.graph.node)):
        node0 = model0.graph.node[i]
        node1 = model1.graph.node[i]
        assert node0.op_type == node1.op_type
        if node0.op_type == "StreamingFIFO":
            node0_inst = getCustomOp(node0)
            node1_inst = getCustomOp(node1)
            assert node0_inst.get_nodeattr("depth") == node1_inst.get_nodeattr("depth")

    robust_rmtree(tmp_output_dir)
    robust_rmtree(tmp_output_dir_cmp)


@pytest.mark.slow
@pytest.mark.vivado
@pytest.mark.fpgadataflow
def test_fifosizing_multi_io():
    # construct small onnx graph with addstreams, followed by duplicate streams
    # to have test model with multiple inputs and multiple outputs
    model = make_multi_io_modelwrapper(2, 2, DataType["INT4"])
    model = model.transform(SpecializeLayers("xc7z020clg400-1"))
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(InsertAndSetFIFODepths("xc7z020clg400-1", 5))
    fifos = model.get_nodes_by_op_type("StreamingFIFO_rtl")
    assert len(fifos) > 1, "No FIFOs inserted"


def make_multi_io_modelwrapper(ch, pe, idt):
    in0 = helper.make_tensor_value_info("in0", TensorProto.FLOAT, [1, ch])
    in1 = helper.make_tensor_value_info("in1", TensorProto.FLOAT, [1, ch])
    mid = helper.make_tensor_value_info("mid", TensorProto.FLOAT, [1, ch])
    out0 = helper.make_tensor_value_info("out0", TensorProto.FLOAT, [1, ch])
    out1 = helper.make_tensor_value_info("out1", TensorProto.FLOAT, [1, ch])

    addstreams_node = helper.make_node(
        "ElementwiseAdd",
        ["in0", "in1"],
        ["mid"],
        domain="finn.custom_op.fpgadataflow",
        backend="fpgadataflow",
        lhs_shape=[1, ch],
        rhs_shape=[1, ch],
        out_shape=[1, ch],
        lhs_dtype=idt.name,
        rhs_dtype=idt.name,
        out_dtype=idt.name,
        lhs_style="input",
        rhs_style="input",
        PE=pe,
        inFIFODepths=[2, 2],
    )
    duplicate_node = helper.make_node(
        "DuplicateStreams",
        ["mid"],
        ["out0", "out1"],
        domain="finn.custom_op.fpgadataflow",
        backend="fpgadataflow",
        NumChannels=ch,
        NumOutputStreams=2,
        PE=pe,
        inputDataType=idt.name,
        numInputVectors=[1],
        outFIFODepths=[2, 2],
    )
    graph = helper.make_graph(
        nodes=[addstreams_node, duplicate_node],
        name="graph",
        inputs=[in0, in1],
        outputs=[out0, out1],
        value_info=[mid],
    )

    model = qonnx_make_model(graph, producer_name="multi-io-model")
    model = ModelWrapper(model)

    model.set_tensor_datatype("in0", idt)
    model.set_tensor_datatype("in1", idt)

    model = model.transform(InferShapes())
    model = model.transform(InferDataTypes())

    return model


def make_residual_modelwrapper():
    """Fork -> (short branch | long branch with buffers) -> join."""
    idt = DataType["INT4"]
    ch = 8
    pe = 8
    nvec = [1, 8, 8]  # folded tensor size, the natural insertion depth
    shape = nvec + [ch]
    full_w = ch * idt.bitwidth()
    narrow_w = idt.bitwidth()
    npair = 2  # width-converter pairs delaying the long branch

    nodes = []
    vi = []
    inp = helper.make_tensor_value_info("inp", TensorProto.FLOAT, shape)
    outp = helper.make_tensor_value_info("outp", TensorProto.FLOAT, shape)

    nodes.append(
        helper.make_node(
            "DuplicateStreams",
            ["inp"],
            ["short", "long0"],
            domain="finn.custom_op.fpgadataflow",
            backend="fpgadataflow",
            NumChannels=ch,
            NumOutputStreams=2,
            PE=pe,
            inputDataType=idt.name,
            numInputVectors=nvec,
            outFIFODepths=[2, 2],
        )
    )
    vi += [helper.make_tensor_value_info(n, TensorProto.FLOAT, shape) for n in ("short", "long0")]

    # Narrow leg drains slowly, backing up short branch
    cur = "long0"
    for i in range(npair):
        narrow, wide = "lnarrow%d" % i, "long%d" % (i + 1)
        nodes.append(
            helper.make_node(
                "StreamingDataWidthConverter",
                [cur],
                [narrow],
                domain="finn.custom_op.fpgadataflow",
                backend="fpgadataflow",
                shape=shape,
                inWidth=full_w,
                outWidth=narrow_w,
                dataType=idt.name,
            )
        )
        nodes.append(
            helper.make_node(
                "StreamingDataWidthConverter",
                [narrow],
                [wide],
                domain="finn.custom_op.fpgadataflow",
                backend="fpgadataflow",
                shape=shape,
                inWidth=narrow_w,
                outWidth=full_w,
                dataType=idt.name,
            )
        )
        vi += [helper.make_tensor_value_info(n, TensorProto.FLOAT, shape) for n in (narrow, wide)]
        cur = wide

    nodes.append(
        helper.make_node(
            "ElementwiseAdd",
            ["short", cur],
            ["outp"],
            domain="finn.custom_op.fpgadataflow",
            backend="fpgadataflow",
            lhs_shape=shape,
            rhs_shape=shape,
            out_shape=shape,
            lhs_dtype=idt.name,
            rhs_dtype=idt.name,
            out_dtype=idt.name,
            lhs_style="input",
            rhs_style="input",
            PE=pe,
            inFIFODepths=[2, 2],
        )
    )

    graph = helper.make_graph(nodes, "residual", [inp], [outp], value_info=vi)
    model = ModelWrapper(qonnx_make_model(graph, producer_name="residual-maxcount"))
    for tname in ["inp", "outp"] + [x.name for x in vi]:
        model.set_tensor_datatype(tname, idt)
    model = model.transform(InferShapes())
    return model.transform(InferDataTypes())


def gauge_maxfill_per_fifo(log_dir):
    """Reads the peak MaxCount from each gauge log."""
    return {name: log["maxfill"] for name, log in read_fifo_log_snapshot(log_dir).items()}


def write_fifo_log(tmp_path, name, lines):
    """Write one gauge log verbatim and return its path."""
    path = tmp_path / (name + ".log")
    path.write_text("\n".join(lines) + "\n")
    return str(path)


@pytest.mark.fpgadataflow
def test_parse_fifo_log(tmp_path):
    """Covers the gauge log parser on plain, verbose and malformed logs."""
    # the two log formats fifo_gauge.sv writes, and the direction column of a
    # verbose body line (0 = input, 1 = output)
    format_dict = {
        "plain_header": "# data",
        "verbose_header": "# data dir cycle",
        "dir_in": 0,
        "dir_out": 1,
        "gauge_summary": "# [tb.dut.fifo @100] Cycles: 10; MaxFill: 1; Transactions: in=1 out=1",
    }

    verbose = parse_fifo_log(
        write_fifo_log(
            tmp_path,
            "verbose",
            [format_dict["verbose_header"], "ff 0 3", "ff 1 5", format_dict["gauge_summary"]],
        )
    )
    assert verbose["verbose"] is True
    assert verbose["name"] == "tb.dut.fifo"
    assert verbose["txns"] == [(255, format_dict["dir_in"], 3), (255, format_dict["dir_out"], 5)]
    assert (verbose["in"], verbose["out"]) == (1, 1)
    assert (verbose["cycles"], verbose["maxfill"]) == (10, 1)
    check_fifo_log_consistency(verbose)

    # a plain log records inputs only, so the direction and cycle columns are absent
    plain = parse_fifo_log(
        write_fifo_log(
            tmp_path,
            "plain",
            [format_dict["plain_header"], "ff", format_dict["gauge_summary"]],
        )
    )
    assert plain["verbose"] is False
    assert plain["txns"] == [(255, None, None)]
    check_fifo_log_consistency(plain)

    # a word the simulation logged as undriven parses, but without a value
    xz = parse_fifo_log(
        write_fifo_log(
            tmp_path,
            "xz",
            [format_dict["plain_header"], "xx", format_dict["gauge_summary"]],
        )
    )
    assert xz["txns"] == [(None, None, None)]

    # a snapshot reads every log in the directory, keyed by file name
    snapshot = read_fifo_log_snapshot(str(tmp_path))
    assert set(snapshot) == {"verbose", "plain", "xz"}
    assert snapshot["verbose"]["txns"] == verbose["txns"]

    # even a FIFO that never saw a transaction writes a header and a summary, so an
    # empty log means the simulation never finished it and must not be skipped
    (tmp_path / "empty.log").write_text("")
    with pytest.raises(ValueError):
        read_fifo_log_snapshot(str(tmp_path))

    malformed = {
        # an unrecognized header is a parse error, not a silently mis-parsed log
        "bad_header": ["# data cycle", "ff 3", format_dict["gauge_summary"]],
        # the simulation died before the gauge wrote its final block
        "truncated": [format_dict["verbose_header"], "ff 0 3"],
        # a verbose body line in a log that declares itself plain
        "wrong_columns": [format_dict["plain_header"], "ff 0 3", format_dict["gauge_summary"]],
        # a header with no summary line after it
        "header_only": [format_dict["plain_header"]],
    }
    for name, lines in malformed.items():
        with pytest.raises(ValueError):
            parse_fifo_log(write_fifo_log(tmp_path, name, lines))

    # these parse, but their bodies disagree with their own summary counters
    inconsistent = {
        # two input lines against in=1
        "extra_input": [format_dict["plain_header"], "ff", "ee", format_dict["gauge_summary"]],
        # an output word that is not the input word that preceded it
        "reordered": [
            format_dict["verbose_header"],
            "ff 0 3",
            "ee 1 5",
            format_dict["gauge_summary"],
        ],
        # an output logged before the input it carries
        "out_before_in": [
            format_dict["verbose_header"],
            "ff 0 5",
            "ff 1 5",
            format_dict["gauge_summary"],
        ],
        # more words out than went in
        "out_exceeds_in": [
            format_dict["verbose_header"],
            "ff 0 3",
            "ff 1 5",
            "ff 1 6",
            "# [tb.dut.fifo @100] Cycles: 10; MaxFill: 1; Transactions: in=1 out=2",
        ],
        # an undriven input word that comes out as a driven one
        "x_reordered": [
            format_dict["verbose_header"],
            "xx 0 3",
            "ff 1 5",
            format_dict["gauge_summary"],
        ],
    }
    for name, lines in inconsistent.items():
        log = parse_fifo_log(write_fifo_log(tmp_path, name, lines))
        with pytest.raises(ValueError):
            check_fifo_log_consistency(log)


@pytest.mark.fpgadataflow
def test_fifo_gauge_overflow_sentinel_matches_rtl():
    """Ties the RTL gauge counter, the wrapper carrier and the Python sentinel together.

    The gauge counter width, the depth reader's overflow check and the wrapper port
    width are three separate definitions that must stay consistent; a silent mismatch
    is exactly the class of bug this guard exists to catch. This parses the two HDL
    sources so any drift trips the test instead of passing quietly.
    """
    (gauge_sv,) = finnlib.rtl_files("infra/fifo_gauge")
    with open(gauge_sv) as f:
        gauge = f.read()
    # the library's FIFO top, which carries the gauge reading out
    (wrapper_sv,) = (f for f in finnlib.rtl_files("infra/fifo_axi") if f.endswith("/fifo_axi.sv"))
    with open(wrapper_sv) as f:
        wrapper = f.read()

    # fifo_gauge.sv reports occupancy on a fixed-width counter and flags overflow when
    # it wraps from the all-ones value ('1). "int unsigned" is 32-bit by definition, so
    # the sentinel the gauge holds on overflow is 2^32-1.
    assert re.search(r"\bint\s+unsigned\s+MaxCount\b", gauge), (
        "fifo_gauge.sv no longer declares MaxCount as int unsigned; "
        "check_fifo_gauge_overflow assumes a 32-bit counter"
    )
    assert re.search(r"Count\s*!=\s*'1", gauge), (
        "fifo_gauge.sv no longer flags overflow at the all-ones sentinel; "
        "revisit check_fifo_gauge_overflow"
    )
    gauge_bits = 32  # SystemVerilog int unsigned
    sentinel = 2**gauge_bits - 1

    # The depth reader must reject exactly that sentinel and nothing below it
    check_fifo_gauge_overflow("fifo_ok", sentinel - 1)
    with pytest.raises(RuntimeError, match="overflowed"):
        check_fifo_gauge_overflow("fifo_bad", sentinel)

    # The wrapper only carries the gauge reading out to sizing, so its port width must
    # not be narrower than the gauge counter, else maxcount truncates on readout
    match = re.search(r"(?:parameter|int\s+unsigned)\s+COUNT_WIDTH\s*=\s*(\d+)", wrapper)
    assert match, "fifo_axi.sv no longer defines a COUNT_WIDTH parameter"
    assert int(match.group(1)) >= gauge_bits, (
        "fifo_axi.sv COUNT_WIDTH (%s) is narrower than the gauge's %d-bit counter; "
        "maxcount would truncate on readout" % (match.group(1), gauge_bits)
    )

    count_width = int(match.group(1))
    for depth in (16, 512):
        node = helper.make_node(
            "StreamingFIFO_rtl",
            ["inp"],
            ["outp"],
            name="fifo",
            domain="finn.custom_op.fpgadataflow.rtl",
            backend="fpgadataflow",
            depth=depth,
            folded_shape=[1, 4, 2],
            normal_shape=[1, 8],
            dataType="INT8",
            depth_monitor=1,
        )
        graph = helper.make_graph(
            [node],
            "fifo_readout",
            [helper.make_tensor_value_info("inp", TensorProto.FLOAT, [1, 8])],
            [helper.make_tensor_value_info("outp", TensorProto.FLOAT, [1, 8])],
        )
        model = ModelWrapper(qonnx_make_model(graph))
        spec = getCustomOp(model.graph.node[0]).get_wrapper_spec(model, FPGAPART)
        readout = {p.pin: p.width for p in spec.ports if p.pin in ("count", "maxcount")}
        assert readout == {
            "count": count_width,
            "maxcount": count_width,
        }, "the node's FIFO readout must carry COUNT_WIDTH bits from the top"
        assert all(
            width >= gauge_bits for width in readout.values()
        ), "the node's FIFO readout would truncate the gauge's counter"


@pytest.mark.slow
@pytest.mark.vivado
@pytest.mark.fpgadataflow
def test_fifosizing_residual_matches_gauge_maxfill():
    """Checks the sized depth equals the peak occupancy the gauge measured (the FIFO
    adds its own headroom slot for its registered irdy)."""
    # Tiny insertion depth so the residual skew backs FIFOs up well beyond it
    max_depth = 4
    # Peak fill the model must produce for the sizing comparison to be meaningful
    min_peak_fill = 8
    log_dir = make_build_dir("test_maxcount_sizing_logs_")
    model = make_residual_modelwrapper()
    model = model.transform(SpecializeLayers(FPGAPART))
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(
        InsertAndSetFIFODepths(FPGAPART, max_depth=max_depth, debug_log_dir=log_dir)
    )

    pre_fifosim_onnx = os.path.join(log_dir, "intermediate_models", "pre_fifosim.onnx")
    assert os.path.isfile(pre_fifosim_onnx), (
        "Expected pre-FIFO-sim model snapshot was not saved to %s" % pre_fifosim_onnx
    )

    observed = gauge_maxfill_per_fifo(log_dir)
    assert observed, "No gauge logs were produced, so nothing was actually measured"

    # Guard against passing for the wrong reason
    peak = max(observed.values())
    assert peak >= min_peak_fill, (
        "Residual skew was too small to stress the sizing path: peak observed "
        "fill %d, need >= %d." % (peak, min_peak_fill)
    )

    sized = {}
    for node in model.get_nodes_by_op_type("StreamingFIFO_rtl"):
        sized[node.name] = getCustomOp(node).get_nodeattr("depth")

    mismatches = []
    for name, fill in observed.items():
        if name not in sized:
            continue
        expected = max(2, fill)
        if sized[name] != expected:
            mismatches.append(
                "%s: gauge observed %d, FIFO sized to %d, expected %d"
                % (name, fill, sized[name], expected)
            )

    assert (
        not mismatches
    ), "FIFO depth does not match the occupancy the gauge measured:\n  " + "\n  ".join(mismatches)


@pytest.mark.slow
@pytest.mark.vivado
@pytest.mark.fpgadataflow
@pytest.mark.parametrize("fifo_log_verbose", [False, True])
def test_fifo_log_build(fifo_log_verbose):
    """Checks a debug_fifo build's logs against the graph they were produced from.

    Both log formats are built, since fifo_log_verbose decides what the gauge
    writes per transaction. fifo_log_flush_cycles is not swept: it only controls
    how often the gauge flushes its buffer, so the finished log is identical for
    every value.
    """
    output_dir = make_build_dir("test_fifo_log_verbose%s_" % fifo_log_verbose)
    model = make_residual_modelwrapper()
    model_file = output_dir + "/model.onnx"
    model.save(model_file)

    idt = model.get_tensor_datatype("inp")
    inp = gen_finn_dt_tensor(idt, model.get_tensor_shape("inp"))
    np.save(output_dir + "/input.npy", inp)
    # the residual graph forks its input and adds the two branches back together
    np.save(output_dir + "/expected_output.npy", 2 * inp)

    cfg = build_cfg.DataflowBuildConfig(
        output_dir=output_dir,
        enable_build_pdb_debug=False,
        synth_clk_period_ns=10.0,
        fpga_part=FPGAPART,
        # the model is already built from hw ops, so the import/streamline phases
        # have nothing to do
        steps=[
            "phase_convert_to_hardware",
            "phase_optimize_hardware",
            "phase_build_hardware",
            "phase_generate_outputs",
        ],
        auto_fifo_depths=True,
        auto_fifo_strategy=build_cfg.AutoFIFOSizingMethod.LARGEFIFO_RTLSIM,
        debug_fifo=True,
        fifo_log_verbose=fifo_log_verbose,
        # the folding is pinned by the PE attributes the graph is built with, so
        # the folding_missing check is a false positive here and target_fps would
        # override that deliberate folding
        mute_config_assertions=True,
        verify_steps=[build_cfg.VerificationStepType.STITCHED_IP_RTLSIM],
        verify_input_npy=output_dir + "/input.npy",
        verify_expected_output_npy=output_dir + "/expected_output.npy",
        generate_outputs=[build_cfg.DataflowOutputType.STITCHED_IP],
    )
    assert build.build_dataflow_cfg(model_file, cfg) == 0, "build failed, see build_dataflow.log"
    assert os.path.isfile(
        output_dir + "/verification_output/verify_stitched_ip_rtlsim_0_SUCCESS.npy"
    ), "stitched-ip rtlsim did not reproduce the expected output"

    # every sizing log has to name a FIFO in the model it was simulated with
    sizing_dir = output_dir + "/debug/fifo_logs/fifo_sizing/main"
    pre_fifosim = ModelWrapper(sizing_dir + "/intermediate_models/pre_fifosim.onnx")
    sim_fifos = {n.name for n in pre_fifosim.get_nodes_by_op_type("StreamingFIFO_rtl")}
    sizing_logs = set(read_fifo_log_snapshot(sizing_dir))
    assert sizing_logs == sim_fifos, "%s: logs %s do not match the simulated FIFOs %s" % (
        sizing_dir,
        sorted(sizing_logs),
        sorted(sim_fifos),
    )

    log_dir = output_dir + "/debug/fifo_logs/stitched_ip_rtlsim/main"
    logs = read_fifo_log_snapshot(log_dir)
    assert logs, "debug_fifo was on but no FIFO log in " + log_dir

    # read_fifo_log_snapshot() detects the format per log; this build asked for
    # one specific format
    wrong_format = {
        n: log["verbose"] for n, log in logs.items() if log["verbose"] != fifo_log_verbose
    }
    assert wrong_format == {}, "built with fifo_log_verbose=%s but these logs say otherwise: %s" % (
        fifo_log_verbose,
        wrong_format,
    )

    final_model = ModelWrapper(output_dir + "/intermediate_models/step_create_stitched_ip.onnx")
    expected_counts = final_model.analysis(fifo_transaction_counts)
    assert len(expected_counts) >= 4, "expected at least one FIFO per fork/join branch"

    # exactly one log per FIFO in the final graph -- no gaps, no strays
    missing = sorted(set(expected_counts) - set(logs))
    extra = sorted(set(logs) - set(expected_counts))
    assert not missing, "%s: no log written for FIFO(s) %s" % (log_dir, missing)
    assert not extra, "%s: log(s) %s do not correspond to a FIFO in this graph" % (log_dir, extra)

    for name, log in logs.items():
        # the body has to agree with the gauge's own end-of-run counters
        check_fifo_log_consistency(log)
        # ...and those counters have to agree with the graph the FIFO sits in
        assert log["in"] == expected_counts[name], "%s: logged in=%d, expected %d" % (
            log["path"],
            log["in"],
            expected_counts[name],
        )
        n_in, n_lines = log["in"], len(log["txns"])
        if fifo_log_verbose:
            # a verbose log records both directions, and the sim ran to completion
            # so everything that went in came back out
            assert log["out"] == n_in, "%s: %d words in but %d out" % (
                log["path"],
                n_in,
                log["out"],
            )
            assert n_lines == 2 * n_in, "%s: %d body lines, expected 2*%d" % (
                log["path"],
                n_lines,
                n_in,
            )
        else:
            assert n_lines == n_in, "%s: %d body lines, expected %d" % (log["path"], n_lines, n_in)

    robust_rmtree(output_dir)

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The stream widths FINN declares for an RTL node are the widths of the pins
of its generated Verilog tops: the block design connects interfaces by the
widths in get_verilog_top_module_intf_names, the stitched IP records them, and
an AXI-Stream carries whole bytes."""
import pytest

import os
import re
from onnx import TensorProto, helper
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.general import GiveUniqueNodeNames
from qonnx.util.basic import qonnx_make_model
from test_fpgadataflow_dotprod_stitched import fold, prepare
from test_rtl_file_lists import (
    HELPER_CASES,
    PART,
    STREAM_CASES,
    helper_model,
    stream_model,
)

from finn.transformation.fpgadataflow.prepare_ip import PrepareIP
from finn.util.mlo import mlo_set_select_bits

CLK_NS = 5.0
LOOP = "finn.custom_op.fpgadataflow.rtl"

# Logical widths that are no whole bytes: the pins are padded.
SUBBYTE_CASES = [
    (
        "InnerShuffle_rtl",
        dict(in_shape=[1, 4, 4], transpose_in_shape=[1, 4, 4], SIMD=1, data_type="INT4"),
    ),
    (
        "InnerShuffle_rtl",
        dict(in_shape=[1, 4, 4], transpose_in_shape=[1, 4, 4], SIMD=2, data_type="UINT3"),
    ),
    ("HWSoftmax_rtl", dict(ifm_dim=[1, 4], SIMD=1, input_data_type="INT4", NumChannels=4)),
    ("HWSoftmax_rtl", dict(ifm_dim=[1, 4], SIMD=2, input_data_type="UINT3", NumChannels=4)),
] + [
    (
        "ElementwiseAdd_rtl",
        dict(
            lhs_dtype="INT4",
            rhs_dtype="INT4",
            out_dtype="INT5",
            lhs_shape=[1, 4],
            rhs_shape=[4],
            out_shape=[1, 4],
            PE=pe,
            rhs_style="const",
            mem_mode="internal_decoupled",
        )
        | mlo,
    )
    for pe in (1, 2)
    # in a FINNLoop body, in1_V is the set selection of the node's memstream
    for mlo in ({}, dict(rhs_style="input", mlo_max_iter=3))
]

# DotProd's weight fetcher, in a FINNLoop body with its layer index stream in_idx0_V
FETCH_CASES = [("fc", 3), ("fc_subbyte", 300)]


def _top_pins(path):
    """The TDATA widths of the Verilog top at path, by interface."""
    with open(path) as f:
        text = f.read()
    pins = {}
    for m in re.finditer(r"\b(?:input|output)\s+(?:\[(\d+):0\]\s+)?(\w+)_(?:TDATA|tdata)\b", text):
        pins[m.group(2)] = int(m.group(1) or 0) + 1
    return pins


def _ipi_streams(inst):
    """Every stream connection of the node's block design: each end as (its width
    at a pin of a generated Verilog top, or as the node declares it at its
    hierarchy) and the node's declared interfaces with the width at the pin they
    reach."""
    name = inst.onnx_node.name
    code_gen_dir = inst.get_nodeattr("code_gen_dir_ipgen")
    intf = inst.get_verilog_top_module_intf_names()
    declared = {n: w for kind in ("s_axis", "m_axis") for n, w in intf[kind]}
    aximm = {i[0] for i in intf["aximm"]}
    cmd = inst.code_generation_ipi()
    cells = {}
    hierarchy = False
    for line in cmd:
        m = re.fullmatch(r"create_bd_cell -type (?:module|hier) -reference (\S+) /?(\S+)", line)
        if m:
            cells[m.group(2)] = _top_pins(os.path.join(code_gen_dir, m.group(1) + ".v"))
        elif re.fullmatch(r"create_bd_cell -type hier /?%s" % re.escape(name), line):
            hierarchy = True

    def width(end):
        cell, _, pin = end.rpartition("/")
        if hierarchy and cell == name:
            return ("declared", pin, declared.get(pin))
        return (cell, pin, cells[cell].get(pin))

    edges = []
    for line in cmd:
        m = re.fullmatch(
            r"connect_bd_intf_net \[get_bd_intf_pins /?(\S+)\] \[get_bd_intf_pins /?(\S+)\]", line
        )
        if m:
            edges.append((width(m.group(1)), width(m.group(2))))
    if not hierarchy:
        # the node is its Verilog top
        edges += [(("declared", n, w), (name, n, cells[name].get(n))) for n, w in declared.items()]
    reached = {e[1] for edge in edges for e in edge if e[0] == "declared"} - aximm
    return edges, declared, reached


def _check_node(inst):
    edges, declared, reached = _ipi_streams(inst)
    assert edges, "%s: no stream connections" % inst.onnx_node.name
    assert reached == set(declared), "declared %s, connected %s" % (declared, reached)
    for a, b in edges:
        if a[2] is None and b[2] is None:
            continue  # an AXI-MM interface
        assert a[2] == b[2], "%s: %s is %s bits, %s is %s bits" % (
            inst.onnx_node.name,
            a[:2],
            a[2],
            b[:2],
            b[2],
        )
    for n, w in declared.items():
        assert w % 8 == 0, "%s declares %s at %d bits, no whole bytes" % (inst.onnx_node.name, n, w)


@pytest.mark.fpgadataflow
@pytest.mark.parametrize(
    "case",
    STREAM_CASES + HELPER_CASES + SUBBYTE_CASES,
    ids=[f"{k}-{i}" for i, (k, _) in enumerate(STREAM_CASES + HELPER_CASES + SUBBYTE_CASES)],
)
def test_declared_stream_widths_are_the_pins(case):
    model = stream_model(case) if case in STREAM_CASES else helper_model(case)
    model = model.transform(PrepareIP(PART, CLK_NS))
    _check_node(getCustomOp(model.graph.node[0]))


@pytest.mark.fpgadataflow
@pytest.mark.parametrize("layer, iterations", FETCH_CASES)
def test_weight_fetcher_index_is_the_loop_index_stream(layer, iterations):
    model = fold(prepare(layer), layer, "rtl", "external_mem", PART)
    inst = getCustomOp(model.graph.node[0])
    inst.set_nodeattr("mlo_max_iter", iterations)
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(PrepareIP(PART, CLK_NS))
    inst = getCustomOp(model.graph.node[0])
    _check_node(inst)
    assert dict(inst.get_verilog_top_module_intf_names()["s_axis"])[
        "in_idx0_V"
    ] == mlo_set_select_bits(iterations)


def _loop(name, iteration, inp, outp, idt="INT4"):
    """A FINNLoop around a DotProd whose weights the loop's index selects."""
    dotp = helper.make_node(
        "DotProd_rtl",
        ["data", "weights"],
        ["result"],
        name=name + "_dotp",
        domain=LOOP,
        backend="fpgadataflow",
        Kind="fc",
        IFMChannels=16,
        OFMChannels=16,
        PE=1,
        SIMD=1,
        inputDataType=idt,
        weightDataType="INT4",
        outputDataType=idt,
        mem_mode="external_mem",
        mlo_max_iter=iteration,
    )
    body = helper.make_graph(
        [dotp],
        "body",
        [
            helper.make_tensor_value_info("data", TensorProto.FLOAT, [1, 16]),
            helper.make_tensor_value_info("weights", TensorProto.FLOAT, [16, 16]),
        ],
        [helper.make_tensor_value_info("result", TensorProto.FLOAT, [1, 16])],
    )
    return helper.make_node(
        "FINNLoop",
        [inp],
        [outp],
        name=name,
        body=body,
        iteration=iteration,
        inputDataType=idt,
        outputDataType=idt,
        address_offset=0,
        domain=LOOP,
        backend="fpgadataflow",
    )


@pytest.mark.fpgadataflow
@pytest.mark.parametrize("iteration", [3, 300])
def test_loop_streams_are_declared_at_their_pins(iteration):
    loops = [_loop("loop_a", iteration, "x", "y"), _loop("loop_b", iteration, "y", "z")]
    graph = helper.make_graph(
        loops,
        "loops",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 16])],
        [helper.make_tensor_value_info("z", TensorProto.FLOAT, [1, 16])],
    )
    model = ModelWrapper(qonnx_make_model(graph))
    model = model.transform(PrepareIP(PART, CLK_NS))
    tap_modules = []
    for node in model.graph.node:
        inst = getCustomOp(node)
        inst.generate_hdl_stream_tap()
        code_gen_dir = inst.get_nodeattr("code_gen_dir_ipgen")
        shell = _top_pins(os.path.join(code_gen_dir, inst.get_verilog_top_module_name() + ".v"))
        # the loop's own interfaces (as get_verilog_top_module_intf_names declares
        # them, which needs the stitched body) are the controller's
        assert shell["in0_V"] == inst.get_instream_width_padded(0) == 8
        assert shell["out0_V"] == inst.get_outstream_width_padded(0) == 8
        # the controller drives the body as the body's first and last node declare it
        body = inst.get_nodeattr("body")
        first = getCustomOp(body.graph.node[0]).get_verilog_top_module_intf_names()
        last = getCustomOp(body.graph.node[-1]).get_verilog_top_module_intf_names()
        assert shell["m_axis_core_in"] == dict(first["s_axis"])["in0_V"]
        assert shell["s_axis_core_out"] == dict(last["m_axis"])["out0_V"]
        # one index width from the controller through the taps to the fetcher
        taps = sorted(f for f in os.listdir(code_gen_dir) if f.endswith("_stream_tap_wrapper.v"))
        assert taps == [node.name + "_IN_1_stream_tap_wrapper.v"]
        tap = _top_pins(os.path.join(code_gen_dir, taps[0]))
        index = dict(first["s_axis"])["in_idx0_V"]
        assert index == mlo_set_select_bits(iteration)
        assert shell["m_axis_core_in_fw_idx"] == shell["s_axis_core_out_fw_idx"] == index
        assert tap == {"s_axis_0": index, "m_axis_0": index, "m_axis_1": index}
        tap_modules += [t[: -len(".v")] for t in taps]
    # each loop is an IP of its own: its taps are modules of their own
    assert len(set(tap_modules)) == len(tap_modules) == 2


# loop iterations around the byte boundaries of the index stream: the index
# runs from 0 to iterations - 1
SET_SELECT_ITERATIONS = [2, 255, 256, 257, 65536]


def _set_select_case(kind, iterations):
    if kind == "Elementwise":
        return (
            "ElementwiseAdd_rtl",
            dict(
                lhs_dtype="INT4",
                rhs_dtype="INT4",
                out_dtype="INT5",
                lhs_shape=[1, 4],
                rhs_shape=[4],
                out_shape=[1, 4],
                PE=1,
                rhs_style="input",
                mem_mode="internal_decoupled",
                mlo_max_iter=iterations,
            ),
        )
    if kind == "Requant":
        return (
            "Requant_rtl",
            dict(
                NumChannels=4,
                PE=1,
                inputDataType="INT8",
                outputDataType="UINT8",
                numInputVectors=[1],
                mem_mode="internal_decoupled",
                mlo_max_iter=iterations,
            ),
        )
    return (
        "Thresholding_rtl",
        dict(
            NumChannels=4,
            PE=1,
            numSteps=3,
            inputDataType="INT8",
            weightDataType="INT8",
            outputDataType="UINT2",
            numInputVectors=[1],
            mlo_max_iter=iterations,
        ),
    )


@pytest.mark.fpgadataflow
@pytest.mark.parametrize("kind", ["Elementwise", "Requant", "Thresholding"])
@pytest.mark.parametrize("iterations", SET_SELECT_ITERATIONS)
def test_set_select_is_the_loop_index_stream(kind, iterations):
    """The set selection in1_V of a layer in a FINNLoop body is as wide as the
    loop's index stream, and as the set-select pin it reaches: the byte-padded
    width of the largest index, iterations - 1."""
    model = helper_model(_set_select_case(kind, iterations))
    model = model.transform(PrepareIP(PART, CLK_NS))
    inst = getCustomOp(model.graph.node[0])
    _check_node(inst)
    width = dict(inst.get_verilog_top_module_intf_names()["s_axis"])["in1_V"]
    assert width == mlo_set_select_bits(iterations)
    assert width == -(-max((iterations - 1).bit_length(), 1) // 8) * 8

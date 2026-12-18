# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""CPU HDL generation checks the flat namespace used for RTL IP stitching."""
import pytest

import ast
import inspect
import numpy as np
import os
import re
import shlex
import textwrap
from onnx import TensorProto, helper
from pathlib import Path
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.general import GiveUniqueNodeNames
from qonnx.util.basic import qonnx_make_model
from test_fpgadataflow_dotprod_stitched import (
    CASES,
    DYNAMIC,
    PUMPED,
    dynamic_fc,
    fold,
    prepare,
    to_graph_input,
)

from finn import resources
from finn.custom_op.fpgadataflow import templates
from finn.custom_op.fpgadataflow.rtl.finn_loop import FINNLoop
from finn.transformation.fpgadataflow.insert_dwc import InsertDWC
from finn.transformation.fpgadataflow.insert_fifo import InsertFIFO
from finn.transformation.fpgadataflow.prepare_ip import PrepareIP
from finn.transformation.fpgadataflow.specialize_layers import SpecializeLayers
from finn.util import finnlib

PART = "xczu7ev-ffvc1156-2-e"
STREAM_CASES = [
    (
        "SelectToken_rtl",
        dict(NumTokens=4, NumChannels=4, TokenIndex=2, SIMD=1, inputDataType="INT6"),
    ),
    (
        "SelectToken_rtl",
        dict(NumTokens=4, NumChannels=4, TokenIndex=-1, SIMD=2, inputDataType="UINT4"),
    ),
    (
        "Pad1D_rtl",
        dict(
            NumTokens=3, NumChannels=4, SIMD=1, PadLeft=1, PadRight=0, inputDataType="INT6", Eager=1
        ),
    ),
    (
        "Pad1D_rtl",
        dict(
            NumTokens=3,
            NumChannels=4,
            SIMD=2,
            PadLeft=2,
            PadRight=1,
            inputDataType="FLOAT32",
            Eager=0,
        ),
    ),
    (
        "StreamingDataWidthConverter_rtl",
        dict(shape=[1, 4], inWidth=2, outWidth=4, dataType="BIPOLAR"),
    ),
    (
        "StreamingDataWidthConverter_rtl",
        dict(shape=[1, 24], inWidth=24, outWidth=16, dataType="INT4"),
    ),
    (
        "StreamingFIFO_rtl",
        dict(
            depth=16,
            folded_shape=[1, 4, 3],
            normal_shape=[1, 12],
            dataType="INT2",
            ram_style="srl",
            depth_monitor=1,
        ),
    ),
    (
        "StreamingFIFO_rtl",
        dict(
            depth=512,
            folded_shape=[1, 4, 8],
            normal_shape=[1, 32],
            dataType="UINT4",
            ram_style="block",
            depth_monitor=0,
        ),
    ),
    ("TLastMarker_rtl", dict(NumIters=5, StreamWidth=12, ElemWidth=12, Direction="out")),
    ("TLastMarker_rtl", dict(NumIters=1, StreamWidth=64, ElemWidth=64, Direction="in")),
    ("StreamingReshape_rtl", dict(in_shape=[1, 3, 4], out_shape=[1, 12], PE=1, DataType="UINT7")),
    ("StreamingReshape_rtl", dict(in_shape=[1, 3, 4], out_shape=[1, 12], PE=4, DataType="INT4")),
]


def stream_model(case):
    kind, attrs = case
    inputs = ["inp", "left", "right"] if kind == "Pad1D_rtl" else ["inp"]
    node = helper.make_node(
        kind,
        inputs,
        ["out"],
        name="dut",
        domain="finn.custom_op.fpgadataflow.rtl",
        backend="fpgadataflow",
        **attrs,
    )
    model = ModelWrapper(
        qonnx_make_model(
            helper.make_graph(
                [node],
                "stream",
                [helper.make_tensor_value_info("inp", TensorProto.FLOAT, [1, 3, 4])],
                [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 3, 4])],
            )
        )
    )
    if kind == "Pad1D_rtl":
        model.set_initializer("left", np.array([[[-1, -2, -3, -4]]], dtype=np.float32))
        model.set_initializer("right", np.array([[[0.5, 1, 2, 3]]], dtype=np.float32))
    return model


# Shape, arithmetic and nonlinear configurations exercise the shared helpers even
# before their wrappers are converted to the canonical tops.
HELPER_CASES = []
for pe in (1, 2):
    HELPER_CASES += [
        (
            "HWWhere_rtl",
            dict(
                Shape=[1, 4],
                CondShape=[1, 4],
                XShape=[1, 4],
                YShape=[1, 4],
                PE=pe,
                inputDataType="INT8",
                outputDataType="INT8",
            ),
        ),
        (
            "InnerShuffle_rtl",
            dict(in_shape=[1, 4, 4], transpose_in_shape=[1, 4, 4], SIMD=pe, data_type="INT8"),
        ),
        ("HWSoftmax_rtl", dict(ifm_dim=[1, 4], SIMD=pe, input_data_type="INT8", NumChannels=4)),
        (
            "PWPolyF_rtl",
            dict(
                func="silu",
                K=8,
                degree=2,
                NumChannels=4,
                PE=pe,
                inputDataType="FLOAT32",
                outputDataType="FLOAT32",
                numInputVectors=[1],
            ),
        ),
        (
            "Thresholding_rtl",
            dict(
                NumChannels=4,
                PE=pe,
                numSteps=3,
                inputDataType="INT8",
                weightDataType="INT8",
                outputDataType="UINT2",
                numInputVectors=[1],
            ),
        ),
    ]
    for dtype in ("INT8", "FLOAT32"):
        for mode in ("internal_embedded", "internal_decoupled"):
            HELPER_CASES.append(
                (
                    "Requant_rtl",
                    dict(
                        NumChannels=4,
                        PE=pe,
                        inputDataType=dtype,
                        outputDataType="UINT8",
                        numInputVectors=[1],
                        mem_mode=mode,
                    ),
                )
            )
    for kind in ("ElementwiseAdd_rtl", "ElementwiseMul_rtl"):
        HELPER_CASES.append(
            (
                kind,
                dict(
                    lhs_dtype="FLOAT32",
                    rhs_dtype="FLOAT32",
                    out_dtype="FLOAT32",
                    lhs_shape=[1, 4],
                    rhs_shape=[4],
                    out_shape=[1, 4],
                    PE=pe,
                    rhs_style="const",
                    mem_mode="internal_decoupled",
                ),
            )
        )


def helper_model(case):
    kind, attrs = case
    inputs = ["inp"]
    if kind == "HWWhere_rtl":
        inputs += ["x", "y"]
    elif kind == "Requant_rtl":
        inputs += ["scale", "bias"]
    elif kind == "Thresholding_rtl":
        inputs += ["thresholds"]
    elif kind.startswith("Elementwise"):
        inputs += ["rhs"]
    node = helper.make_node(
        kind,
        inputs,
        ["out"],
        name="dut",
        domain="finn.custom_op.fpgadataflow.rtl",
        backend="fpgadataflow",
        **attrs,
    )
    graph = helper.make_graph(
        [node],
        "helpers",
        [helper.make_tensor_value_info(i, TensorProto.FLOAT, [1, 4]) for i in inputs],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4])],
    )
    model = ModelWrapper(qonnx_make_model(graph))
    for name in inputs + ["out"]:
        model.set_tensor_datatype(name, DataType["FLOAT32"])
    if kind == "Requant_rtl":
        model.set_initializer("scale", np.full((4,), 0.5, dtype=np.float32))
        model.set_initializer("bias", np.zeros((4,), dtype=np.float32))
    elif kind == "Thresholding_rtl":
        model.set_initializer("thresholds", np.tile(np.array([-1, 0, 1], dtype=np.float32), (4, 1)))
    elif kind.startswith("Elementwise"):
        model.set_initializer("rhs", np.ones((4,), dtype=np.float32))
    return model


def _modules(files):
    declarations = {}
    for path in sorted({Path(f).resolve() for f in files}):
        if path.suffix not in (".v", ".sv", ".vhdl", ".vhd"):
            continue
        text = re.sub(r"/\*.*?\*/|//[^\n]*|--[^\n]*", "", path.read_text(), flags=re.S)
        for name in re.findall(r"\bmodule\s+(?:automatic\s+)?(\w+)|\bentity\s+(\w+)\s+is", text):
            module = name[0] or name[1].lower()
            assert (
                module not in declarations
            ), f"module {module} is defined by two files: {declarations.get(module)} and {path}"
            declarations[module] = path
    assert declarations, "the file list did not contain any module declarations"


def _files(inst):
    files = inst.get_rtl_file_list(abspath=True)
    # A hierarchical node lists its servers and other inner modules in its IPI Tcl.
    for line in inst.code_generation_ipi():
        if line.startswith("add_files -norecurse "):
            match = re.fullmatch(r'add_files -norecurse \[list "(.*)"\]', line)
            if match:
                files.append(match.group(1))
            else:
                paths = shlex.split(line[len("add_files -norecurse ") :])
                assert paths and all(Path(p).is_absolute() for p in paths), line
                files += paths
    return files


def _loop_sources(iteration, output):
    # The loop is a packaged IP, with no node file list. Read the actual source
    # expressions of its packaging method and the explicit template file list.
    dotp = helper.make_node(
        "DotProd_rtl",
        ["data", "weights"],
        ["result"],
        name="dotp",
        domain="finn.custom_op.fpgadataflow.rtl",
        backend="fpgadataflow",
        Kind="fc",
        IFMChannels=16,
        OFMChannels=16,
        PE=2,
        SIMD=2,
        inputDataType="INT8",
        weightDataType="INT8",
        outputDataType="INT8",
    )
    body = helper.make_graph(
        [dotp],
        "body",
        [helper.make_tensor_value_info("data", TensorProto.FLOAT, [1, 16])],
        [helper.make_tensor_value_info("result", TensorProto.FLOAT, [1, 16])],
    )
    loop = helper.make_node(
        "FINNLoop",
        ["data"],
        ["result"],
        name="loop",
        body=body,
        iteration=iteration,
        inputDataType="INT8",
        outputDataType="INT8",
        address_offset=0,
        domain="finn.custom_op.fpgadataflow.rtl",
        backend="fpgadataflow",
    )
    model = ModelWrapper(qonnx_make_model(helper.make_graph([loop], "loop", [], [])))
    model = model.transform(PrepareIP(PART, 5.0))
    inst = getCustomOp(model.graph.node[0])
    directory = Path(inst.get_nodeattr("code_gen_dir_ipgen"))
    dotp.input.append("tap_weights")
    getCustomOp(dotp).set_nodeattr("mlo_max_iter", iteration)
    body.input.append(helper.make_tensor_value_info("tap_weights", TensorProto.FLOAT, [1]))
    inst.set_nodeattr("body", body)
    inst.generate_hdl_stream_tap()
    generated = [str(p) for p in directory.iterdir() if p.suffix in (".v", ".sv")]
    values = dict(
        finnlib=finnlib,
        resources=resources,
        os=__import__("os"),
        st_verilog_files=[str(p) for p in directory.glob("*_stream_tap_wrapper*")],
    )
    tree = ast.parse(textwrap.dedent(inspect.getsource(FINNLoop._ipgen_loop_bd)))
    names = {"stream_tap_dir", "skid_file", "dwc_rtllib_dir", "sourcefiles", "shared"}
    for node in tree.body[0].body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in names:
                values[name] = eval(
                    compile(ast.Expression(node.value), "packaging sources", "eval"), values
                )
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            if node.target.id in names:
                values[node.target.id] += eval(
                    compile(ast.Expression(node.value), "packaging sources", "eval"), values
                )
    explicit = []
    for variable, path in re.findall(
        r'\$(finn_rtllib|finnlib_rtl)/([^"\n]+)', templates.ip_gen_loop_op
    ):
        root = resources.path("rtllib") if variable == "finn_rtllib" else finnlib.rtl_root()
        explicit.append(str(Path(root, path)))
    files = explicit + values["sourcefiles"] + values.get("shared", [])
    if "get_wrapper_spec" in FINNLoop.__dict__:
        files += finnlib.rtl_files("infra/loop_control_axi")
    if "infra/address_config_axi" in inspect.getsource(FINNLoop.generate_params):
        files += finnlib.rtl_files("infra/address_config_axi")
    _modules(files)  # parallel simulation's list has no generated controller
    return files + generated


# These are the RTL stitched designs of the DotProd scenario tests, stopped before
# synthesis. Their FIFOs share an elaboration namespace with the weight servers.
DOTPROD_CASES = [c for c in CASES if c[1] == "rtl"]
PUMPED_CASES = [c for c in PUMPED if c[1] == "rtl"]
DYNAMIC_CASES = [c for c in DYNAMIC if c[0] == "rtl"]


@pytest.mark.fpgadataflow
@pytest.mark.parametrize(
    "case",
    STREAM_CASES
    + HELPER_CASES
    + DOTPROD_CASES
    + PUMPED_CASES
    + DYNAMIC_CASES
    + [("loop", 3), ("loop", 300)],
    ids=[f"{kind}-{i}" for i, (kind, _) in enumerate(STREAM_CASES + HELPER_CASES)]
    + ["-".join(c[:3]) for c in DOTPROD_CASES]
    + [f"pumped-{c[0]}-{i}" for i, c in enumerate(PUMPED_CASES)]
    + [f"dynamic-pe{c[2]}" for c in DYNAMIC_CASES]
    + ["loop-3", "loop-300"],
)
def test_rtl_file_lists_have_unique_modules(case, tmp_path):
    if case[0] == "loop":
        _modules(_loop_sources(case[1], tmp_path))
        return
    if len(case) == 2:
        model, part = (stream_model(case) if case in STREAM_CASES else helper_model(case)), PART
    elif len(case) == 3:
        impl, part, pe = case
        model, _ = dynamic_fc([2, 2, 3], 8, 6)
        inst = getCustomOp(model.graph.node[0])
        inst.set_nodeattr("SIMD", 4)
        inst.set_nodeattr("PE", pe)
        inst.set_nodeattr("preferred_impl_style", impl)
    else:
        if isinstance(case[-1], dict):
            name, impl, part, attrs = case
            attrs = dict(attrs)
            mem_mode = attrs.pop("mem_mode", "internal_decoupled")
        else:
            name, impl, mem_mode, part = case
            attrs = {}
        model = fold(prepare(name), name, impl, mem_mode, part)
        inst = getCustomOp(model.graph.node[0])
        for key, value in attrs.items():
            inst.set_nodeattr(key, value)
        if mem_mode == "external":
            node = model.graph.node[0]
            to_graph_input(model, node.input[1], getCustomOp(node).get_folded_input_shape(1))
    if len(case) != 2:
        model = model.transform(InsertDWC())
        model = model.transform(InsertFIFO(create_shallow_fifos=True))
        model = model.transform(SpecializeLayers(part))
        model = model.transform(GiveUniqueNodeNames())
    model = model.transform(PrepareIP(part, 5.0))
    stitched = []
    for node in model.graph.node:
        files = _files(getCustomOp(node))
        _modules(files)
        stitched += files
    _modules(stitched)


def test_a_pwpolyf_and_a_fifo_in_one_design_define_each_module_once():
    """PWPolyF's closure includes the library's FIFO, which a FIFO node lists too:
    in one stitched design both reach it as one file, and every module of the
    design's sources is defined once."""
    common = dict(domain="finn.custom_op.fpgadataflow.rtl", backend="fpgadataflow")
    pwpolyf = helper.make_node(
        "PWPolyF_rtl",
        ["inp"],
        ["mid"],
        name="PWPolyF_rtl_0",
        func="gelu",
        K=3,
        degree=2,
        NumChannels=4,
        PE=2,
        inputDataType="FLOAT32",
        outputDataType="FLOAT32",
        numInputVectors=[1],
        **common,
    )
    fifo = helper.make_node(
        "StreamingFIFO_rtl",
        ["mid"],
        ["out"],
        name="StreamingFIFO_rtl_0",
        depth=16,
        folded_shape=[1, 2, 2],
        normal_shape=[1, 4],
        dataType="FLOAT32",
        **common,
    )
    graph = helper.make_graph(
        [pwpolyf, fifo],
        "pair",
        [helper.make_tensor_value_info("inp", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4])],
    )
    model = ModelWrapper(qonnx_make_model(graph))
    model = model.transform(PrepareIP(PART, 5.0))
    lists = [_files(getCustomOp(node)) for node in model.graph.node]
    (library_fifo,) = (Path(f).resolve() for f in finnlib.rtl_files("infra/fifo"))
    for files in lists:
        assert library_fifo in {Path(f).resolve() for f in files}
        _modules(files)
    _modules(lists[0] + lists[1])


# ----------------------------------------------------------------------------
# The library's part of a file list is the closure its reader gives for the
# kernels the operator instantiates; the rest are the files the operator writes.

CLOSURE_PART = "xcvc1902-vsva2197-2MP-e-S"
CLOSURE_CLK_NS = 5.0
RTL = "finn.custom_op.fpgadataflow.rtl"


def _node_model(op_type, shape, idt, odt, **attrs):
    inp = helper.make_tensor_value_info("inp", TensorProto.FLOAT, list(shape["in"]))
    outp = helper.make_tensor_value_info("outp", TensorProto.FLOAT, list(shape["out"]))
    node = helper.make_node(
        op_type, ["inp"], ["outp"], domain=RTL, backend="fpgadataflow", name=op_type + "_0", **attrs
    )
    graph = helper.make_graph([node], op_type.lower(), [inp], [outp])
    model = ModelWrapper(qonnx_make_model(graph, producer_name="rtl-file-lists"))
    model.set_tensor_datatype("inp", idt)
    model.set_tensor_datatype("outp", odt)
    return model


def _inner_shuffle():
    return _node_model(
        "InnerShuffle_rtl",
        {"in": (1, 4, 4), "out": (1, 4, 4)},
        DataType["UINT8"],
        DataType["UINT8"],
        data_type="UINT8",
        in_shape=[1, 4, 4],
        transpose_in_shape=[1, 4, 4],
        SIMD=2,
    )


def _softmax():
    return _node_model(
        "HWSoftmax_rtl",
        {"in": (1, 3, 3, 12), "out": (1, 3, 3, 12)},
        DataType["INT8"],
        DataType["FLOAT32"],
        ifm_dim=[1, 3, 3, 12],
        SIMD=1,
        input_data_type="INT8",
        NumChannels=12,
    )


def _pwpolyf():
    return _node_model(
        "PWPolyF_rtl",
        {"in": (1, 4), "out": (1, 4)},
        DataType["FLOAT32"],
        DataType["FLOAT32"],
        func="gelu",
        K=3,
        degree=2,
        NumChannels=4,
        PE=1,
        inputDataType="FLOAT32",
        outputDataType="FLOAT32",
        numInputVectors=[1],
    )


# each operator, the library kernels it instantiates, and the files of its own it writes
CLOSURE_CASES = {
    "InnerShuffle_rtl": (_inner_shuffle, ["shape/input_gen_axi"], ["_core.sv", ".v"]),
    "HWSoftmax_rtl": (_softmax, ["nonlin/softmaxf_axi"], ["_core.sv", ".v"]),
    "PWPolyF_rtl": (_pwpolyf, ["nonlin/pwpolyf_axi"], ["_core.sv", ".v"]),
}


@pytest.mark.fpgadataflow
@pytest.mark.parametrize("op_type", sorted(CLOSURE_CASES))
def test_rtl_file_list_is_the_library_closure_and_the_generated_files(op_type):
    make, kernels, generated = CLOSURE_CASES[op_type]
    model = make().transform(PrepareIP(CLOSURE_PART, CLOSURE_CLK_NS))
    inst = getCustomOp(model.get_nodes_by_op_type(op_type)[0])
    files = inst.get_rtl_file_list(abspath=True)

    assert [f for f in files if not os.path.isfile(f)] == []
    rtl = os.path.realpath(finnlib.rtl_root())
    library = [f for f in files if os.path.commonpath([f, rtl]) == rtl]
    assert library == finnlib.rtl_files(*kernels)
    code_gen_dir = inst.get_nodeattr("code_gen_dir_ipgen")
    own = [os.path.relpath(f, code_gen_dir) for f in files if f not in library]
    top = inst.get_nodeattr("gen_top_module")
    assert sorted(own) == sorted(
        name if name.endswith("_pkg.sv") else top + name for name in generated
    )

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Loop memory images referenced by emitted RTL, without running FPGA tools."""

import pytest

import codecs
import numpy as np
import re
from onnx import TensorProto, helper
from pathlib import Path
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.util.basic import qonnx_make_model

from finn.transformation.fpgadataflow.replace_verilog_relpaths import (
    ReplaceVerilogRelPaths,
)

pytestmark = pytest.mark.util


@pytest.fixture
def emitted_memory(tmp_path):
    generated = tmp_path / "ip"
    generated.mkdir()
    node = helper.make_node(
        "Crop_rtl",
        ["x"],
        ["y"],
        name="crop",
        domain="finn.custom_op.fpgadataflow.rtl",
        backend="fpgadataflow",
        ipgen_path=str(generated),
    )
    model = ModelWrapper(qonnx_make_model(helper.make_graph([node], "model", [], [])))
    return model, generated / "memory.sv"


def test_relative_path_rewrite_changes_only_the_matched_occurrence(emitted_memory):
    model, source = emitted_memory
    source.write_text(
        'parameter LABEL = ".weights.dat";\n' 'initial $readmemh(".weights.dat", mem);\n'
    )
    model.transform(ReplaceVerilogRelPaths())
    text = source.read_text()
    assert 'parameter LABEL = ".weights.dat";' in text
    assert f'$readmemh("{source.parent}weights.dat", mem);' in text


def test_relative_path_rewrite_keeps_the_remainder_after_one_dot_slash(emitted_memory):
    model, source = emitted_memory
    source.write_text('parameter INIT_FILE = ".//a.dat";\n')
    model.transform(ReplaceVerilogRelPaths())
    assert source.read_text() == f'parameter INIT_FILE = "{source.parent}//a.dat";\n'


def test_relative_path_rewrite_preserves_quoted_comments(emitted_memory):
    model, source = emitted_memory
    original = (
        '// a 3" wide bus\nparameter LINE = "./line.dat";\n'
        '/* a 3" wide bus */\nparameter BLOCK = "./block.dat";\n'
    )
    source.write_text(original)
    model.transform(ReplaceVerilogRelPaths())
    expected = (
        '// a 3" wide bus\n'
        f'parameter LINE = "{source.parent}/line.dat";\n'
        '/* a 3" wide bus */\n'
        f'parameter BLOCK = "{source.parent}/block.dat";\n'
    )
    assert source.read_text() == expected


@pytest.mark.parametrize("directory", ["café", "build space"])
def test_requant_loop_references_each_iterations_memory(tmp_path, directory):
    root = tmp_path / directory
    generated = root / "ip"
    images = root / "loop"
    generated.mkdir(parents=True)
    images.mkdir()
    part = "xcvc1902-vsva2197-2MP-e-S"
    common = dict(
        domain="finn.custom_op.fpgadataflow.rtl",
        backend="fpgadataflow",
        inputDataType="FLOAT32",
        outputDataType="UINT4",
    )

    def tensor(name, shape):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)

    requant = helper.make_node(
        "Requant_rtl",
        ["x", "scale", "bias"],
        ["y"],
        name="requant",
        NumChannels=4,
        PE=2,
        mlo_max_iter=2,
        numInputVectors=[1],
        mem_mode="internal_decoupled",
        code_gen_dir_ipgen=str(generated),
        **common,
    )
    body = ModelWrapper(
        qonnx_make_model(
            helper.make_graph(
                [requant],
                "body",
                [tensor("x", [1, 4]), tensor("scale", [4]), tensor("bias", [4])],
                [tensor("y", [1, 4])],
            )
        )
    )
    getCustomOp(body.graph.node[0]).generate_hdl(body, part, 5.0)
    loop = helper.make_node(
        "FINNLoop", ["X", "S", "B"], ["Y"], name="loop", body=body.graph, iteration=2, **common
    )
    model = ModelWrapper(
        qonnx_make_model(
            helper.make_graph([loop], "model", [tensor("X", [1, 4])], [tensor("Y", [1, 4])])
        )
    )
    model.set_initializer("S", np.array([[1.0] * 4, [0.5] * 4], dtype=np.float32))
    model.set_initializer("B", np.zeros((2, 4), dtype=np.float32))
    getCustomOp(model.graph.node[0]).generate_params(model, str(images), part)

    core = generated / "requant_params_memstream_wrapper_core.sv"
    literal = re.search(r'\.INIT_FILE\("((?:\\.|[^"\\])*)"\)', core.read_text())
    assert literal is not None
    # Decode the HDL literal independently of the wrapper's string renderer.
    referenced = Path(codecs.escape_decode(literal.group(1).encode("utf-8"))[0].decode("utf-8"))
    assert referenced == images / "params_memblock_id_1.dat"
    words = referenced.read_text().splitlines()
    assert len(words) == 4 and words[:2] != words[2:]


@pytest.mark.parametrize("directory", ["café", "build space", 'build "quoted"'])
def test_thresholding_loop_references_each_iterations_memory(tmp_path, directory):
    generated = tmp_path / directory / "ip"
    images = tmp_path / directory / "loop"
    generated.mkdir(parents=True)
    images.mkdir()

    def tensor(name, shape):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)

    thresholds = np.tile(np.array([-1, 0, 1], dtype=np.float32), (4, 1))
    node = helper.make_node(
        "Thresholding_rtl",
        ["x", "thresholds"],
        ["y"],
        name="thresholding",
        domain="finn.custom_op.fpgadataflow.rtl",
        backend="fpgadataflow",
        NumChannels=4,
        PE=2,
        numSteps=3,
        inputDataType="INT8",
        weightDataType="INT8",
        outputDataType="UINT2",
        numInputVectors=[1],
        mlo_max_iter=2,
        code_gen_dir_ipgen=str(generated),
    )
    body = ModelWrapper(
        qonnx_make_model(
            helper.make_graph(
                [node],
                "body",
                [tensor("x", [1, 4]), tensor("thresholds", [4, 3])],
                [tensor("y", [1, 4])],
            )
        )
    )
    body.set_initializer("thresholds", thresholds)
    body.set_tensor_datatype("thresholds", DataType["INT8"])
    part = "xcvc1902-vsva2197-2MP-e-S"
    getCustomOp(body.graph.node[0]).generate_hdl(body, part, 5.0)
    loop = helper.make_node(
        "FINNLoop",
        ["X", "T"],
        ["Y"],
        name="loop",
        body=body.graph,
        iteration=2,
        domain="finn.custom_op.fpgadataflow.rtl",
        backend="fpgadataflow",
        inputDataType="INT8",
        outputDataType="UINT2",
    )
    model = ModelWrapper(
        qonnx_make_model(
            helper.make_graph([loop], "model", [tensor("X", [1, 4])], [tensor("Y", [1, 4])])
        )
    )
    model.set_initializer("T", np.stack([thresholds, thresholds + 1]))
    model.set_tensor_datatype("T", DataType["INT8"])
    getCustomOp(model.graph.node[0]).generate_params(model, str(images), part)
    text = (generated / "thresholding_core.sv").read_text()
    literal = re.search(r'\.THRESHOLDS_PATH\("((?:\\.|[^"\\])*)"\)', text)
    assert literal is not None
    referenced = Path(codecs.escape_decode(literal.group(1).encode("utf-8"))[0].decode("utf-8"))
    assert referenced == images / "Thresholding_id_1_"
    assert literal.group(1).isascii(), "Non-ASCII path bytes must be escaped in the HDL literal"
    assert list(images.glob(referenced.name + "threshs_*.dat"))


@pytest.mark.parametrize("directory", ["café", "build space", 'build "quoted"'])
@pytest.mark.parametrize("extension", [".v", ".sv"])
def test_relative_memory_paths_are_rendered_after_absolutizing(tmp_path, directory, extension):
    generated = tmp_path / directory
    generated.mkdir()
    source = generated / ("memory" + extension)
    source.write_text(
        'module memory;\nparameter INIT_FILE = "./weights.dat";\n'
        'initial $readmemh("./weights.dat", memory);\n'
        + r'parameter LABEL = "\x";'
        + "\nendmodule\n"
    )
    node = helper.make_node(
        "Crop_rtl",
        ["x"],
        ["y"],
        name="crop",
        domain="finn.custom_op.fpgadataflow.rtl",
        backend="fpgadataflow",
        ipgen_path=str(generated),
    )
    model = ModelWrapper(qonnx_make_model(helper.make_graph([node], "model", [], [])))
    model.transform(ReplaceVerilogRelPaths())
    literals = re.findall(r'"((?:\\.|[^"\\])*)"', source.read_text())
    assert len(literals) == 3
    assert literals[2] == r"\x"
    for literal in literals[:2]:
        referenced = Path(codecs.escape_decode(literal.encode("utf-8"))[0].decode("utf-8"))
        assert referenced == generated / "weights.dat"
        assert literal.isascii(), "Non-ASCII path bytes must be escaped in the HDL literal"


@pytest.mark.parametrize("directory", ["café", "build space"])
def test_elementwise_loop_references_each_iterations_memory(tmp_path, directory):
    generated = tmp_path / directory / "ip"
    images = tmp_path / directory / "loop"
    generated.mkdir(parents=True)
    images.mkdir()

    def tensor(name, shape):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)

    elementwise = helper.make_node(
        "ElementwiseAdd_rtl",
        ["x", "weights"],
        ["y"],
        name="elementwise",
        domain="finn.custom_op.fpgadataflow.rtl",
        backend="fpgadataflow",
        lhs_dtype="INT8",
        rhs_dtype="INT8",
        out_dtype="INT9",
        lhs_shape=[1, 4],
        rhs_shape=[4],
        out_shape=[1, 4],
        PE=2,
        mlo_max_iter=2,
        mem_mode="internal_decoupled",
        code_gen_dir_ipgen=str(generated),
    )
    body = ModelWrapper(
        qonnx_make_model(
            helper.make_graph(
                [elementwise],
                "body",
                [tensor("x", [1, 4]), tensor("weights", [4])],
                [tensor("y", [1, 4])],
            )
        )
    )
    part = "xcvc1902-vsva2197-2MP-e-S"
    getCustomOp(body.graph.node[0]).generate_hdl(body, part, 5.0)
    loop = helper.make_node(
        "FINNLoop",
        ["X", "W"],
        ["Y"],
        name="loop",
        body=body.graph,
        iteration=2,
        domain="finn.custom_op.fpgadataflow.rtl",
        backend="fpgadataflow",
        inputDataType="INT8",
        outputDataType="INT9",
    )
    model = ModelWrapper(
        qonnx_make_model(
            helper.make_graph([loop], "model", [tensor("X", [1, 4])], [tensor("Y", [1, 4])])
        )
    )
    model.set_initializer("W", np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.float32))
    getCustomOp(model.graph.node[0]).generate_params(model, str(images), part)
    core = generated / "elementwise_memstream_wrapper_core.sv"
    literal = re.search(r'\.INIT_FILE\("((?:\\.|[^"\\])*)"\)', core.read_text())
    assert literal is not None
    referenced = Path(codecs.escape_decode(literal.group(1).encode("utf-8"))[0].decode("utf-8"))
    assert referenced == images / "memblock_ElementwiseAdd_rtl_id_1.dat"
    words = referenced.read_text().splitlines()
    assert len(words) == 4 and words[:2] != words[2:]

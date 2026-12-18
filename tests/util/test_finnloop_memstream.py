# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Loop memory images referenced by emitted RTL, without running FPGA tools."""

import pytest

import codecs
import numpy as np
import re
from onnx import TensorProto, helper
from pathlib import Path
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.util.basic import qonnx_make_model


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

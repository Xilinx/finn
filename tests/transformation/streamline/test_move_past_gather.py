# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

import pytest

import numpy as np
from onnx import TensorProto, helper, numpy_helper
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.transformation.infer_datatypes import InferDataTypes
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.util.basic import gen_finn_dt_tensor, qonnx_make_model

import finn.core.onnx_exec as oxe
from finn.transformation.streamline.reorder import (
    MoveScalarLinearPastInvariants,
    MoveTransposePastGather,
)


def make_model(first, first_inputs, first_attrs, ishape, axis, params=None, outputs=("outp",)):
    """first (Transpose or Mul) -> Gather of indices 1 to 4 on axis, one per output."""
    inp = helper.make_tensor_value_info("inp", TensorProto.FLOAT, ishape)
    outps = [helper.make_tensor_value_info(name, TensorProto.FLOAT, None) for name in outputs]
    nodes = [helper.make_node(first, ["inp"] + first_inputs, ["mid"], **first_attrs)]
    for name in outputs:
        nodes.append(helper.make_node("Gather", ["mid", "indices"], [name], axis=axis))
    indices = numpy_helper.from_array(np.arange(1, 5, dtype=np.int64), name="indices")
    graph = helper.make_graph(nodes, "past_gather", [inp], outps, [indices])
    model = ModelWrapper(qonnx_make_model(graph), fix_missing_initializer_valueinfo=True)
    model.set_tensor_datatype("inp", DataType["INT8"])
    for name, value in (params or {}).items():
        model.set_initializer(name, value)
    model = model.transform(InferShapes())
    return model.transform(InferDataTypes())


@pytest.mark.streamline
@pytest.mark.parametrize("axis", [1, 2, -2])
def test_move_transpose_past_gather(axis):
    ishape = [1, 8, 6, 5]
    model = make_model("Transpose", [], {"perm": [0, 2, 3, 1]}, ishape, axis)
    x = gen_finn_dt_tensor(DataType["INT8"], ishape)
    y = oxe.execute_onnx(model, {"inp": x})["outp"]
    model = model.transform(MoveTransposePastGather())
    assert [n.op_type for n in model.graph.node] == ["Gather", "Transpose"]
    assert np.array_equal(oxe.execute_onnx(model, {"inp": x})["outp"], y)


@pytest.mark.streamline
def test_move_transpose_past_gather_skips_fork():
    model = make_model("Transpose", [], {"perm": [0, 2, 3, 1]}, [1, 8, 6, 5], 1, None, ("a", "b"))
    model = model.transform(MoveTransposePastGather())
    assert [n.op_type for n in model.graph.node] == ["Transpose", "Gather", "Gather"]


@pytest.mark.streamline
def test_move_scalar_mul_past_gather():
    ishape = [1, 6, 5, 8]
    params = {"scale": np.array(0.25, dtype=np.float32)}
    model = make_model("Mul", ["scale"], {}, ishape, 1, params)
    x = gen_finn_dt_tensor(DataType["INT8"], ishape)
    y = oxe.execute_onnx(model, {"inp": x})["outp"]
    model = model.transform(MoveScalarLinearPastInvariants())
    assert [n.op_type for n in model.graph.node] == ["Gather", "Mul"]
    assert np.array_equal(oxe.execute_onnx(model, {"inp": x})["outp"], y)

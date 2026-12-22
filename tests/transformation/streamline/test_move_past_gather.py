# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

import pytest

import brevitas.nn as qnn
import numpy as np
import os
import torch
from brevitas.export import export_qonnx
from onnx import TensorProto, helper, numpy_helper
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.transformation.infer_datatypes import InferDataTypes
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.util.basic import gen_finn_dt_tensor, qonnx_make_model
from qonnx.util.cleanup import cleanup_model

import finn.core.onnx_exec as oxe
from finn.builder.build_dataflow_config import DataflowBuildConfig, DataflowOutputType
from finn.builder.build_dataflow_steps import (
    step_convert_to_hw,
    step_create_dataflow_partition,
    step_qonnx_to_finn,
    step_streamline,
    step_tidy_up,
)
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


class CroppedPoolNet(torch.nn.Module):
    """Conv, a crop of rows and columns 1 to 4 exported as two Gathers, max pool, conv."""

    def __init__(self) -> None:
        super().__init__()
        self.inp = qnn.QuantIdentity(bit_width=8, return_quant_tensor=True)
        self.conv = qnn.QuantConv2d(3, 8, 3, weight_bit_width=4, bias=False)
        self.relu = qnn.QuantReLU(bit_width=4)
        self.register_buffer("idx", torch.arange(1, 5))
        self.pool = torch.nn.MaxPool2d(2)
        self.out = qnn.QuantIdentity(bit_width=8)
        self.fc = qnn.QuantConv2d(8, 10, 2, weight_bit_width=4, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.conv(self.inp(x)))
        x = torch.index_select(torch.index_select(x, 2, self.idx), 3, self.idx)
        return torch.flatten(self.fc(self.out(self.pool(x))), 1)


@pytest.mark.streamline
def test_streamline_crop_gather_to_hw(tmp_path):
    """A crop exported as Gathers between NCHW layers streamlines to NHWC and
    becomes one Crop layer in the one dataflow partition."""
    torch.manual_seed(0)
    x = torch.rand(1, 3, 8, 8)
    onnx_path = str(tmp_path / "cropped_pool.onnx")
    export_qonnx(CroppedPoolNet().eval(), x, onnx_path)
    model = cleanup_model(ModelWrapper(onnx_path))
    iname, oname = model.graph.input[0].name, model.graph.output[0].name
    assert [n.op_type for n in model.graph.node].count("Gather") == 2
    ref = oxe.execute_onnx(model, {iname: x.numpy()})[oname]
    os.makedirs(tmp_path / "intermediate_models")
    cfg = DataflowBuildConfig(
        output_dir=str(tmp_path),
        synth_clk_period_ns=5.0,
        generate_outputs=[DataflowOutputType.ESTIMATE_REPORTS],
        fpga_part="xczu7ev-ffvc1156-2-e",
    )
    for step in (step_qonnx_to_finn, step_tidy_up, step_streamline):
        model = step(model, cfg)
    assert np.allclose(oxe.execute_onnx(model, {iname: x.numpy()})[oname], ref, atol=1e-5)
    model = step_create_dataflow_partition(step_convert_to_hw(model, cfg), cfg)
    op_types = [n.op_type for n in model.graph.node]
    assert op_types.count("Crop") == 1, op_types
    assert "Transpose" not in op_types and "Gather" not in op_types, op_types

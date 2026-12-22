# Copyright (C) 2025, Advanced Micro Devices, Inc.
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

import json
import logging
import numpy as np
import os
from onnx import TensorProto
from onnx import helper as oh
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.general import GiveUniqueNodeNames
from qonnx.transformation.infer_datatypes import InferDataTypes
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.util.basic import gen_finn_dt_tensor, qonnx_make_model

from finn.builder.build_dataflow_config import DataflowBuildConfig
from finn.builder.build_dataflow_steps import (
    step_convert_to_hw,
    step_create_dataflow_partition,
)
from finn.core.onnx_exec import execute_onnx
from finn.transformation.fpgadataflow.compile_cppsim import CompileCppSim
from finn.transformation.fpgadataflow.convert_to_hw_layers import (
    InferElementwiseBinaryOperation,
)
from finn.transformation.fpgadataflow.create_stitched_ip import CreateStitchedIP
from finn.transformation.fpgadataflow.hlssynth_ip import HLSSynthIP
from finn.transformation.fpgadataflow.minimize_accumulator_width import (
    MinimizeAccumulatorWidth,
)
from finn.transformation.fpgadataflow.minimize_weight_bit_width import (
    MinimizeWeightBitWidth,
)
from finn.transformation.fpgadataflow.prepare_cppsim import PrepareCppSim
from finn.transformation.fpgadataflow.prepare_ip import PrepareIP
from finn.transformation.fpgadataflow.prepare_rtlsim import PrepareRTLSim
from finn.transformation.fpgadataflow.set_exec_mode import SetExecMode
from finn.transformation.fpgadataflow.set_fifo_depths import InsertAndSetFIFODepths
from finn.transformation.fpgadataflow.specialize_layers import SpecializeLayers
from finn.util import releases
from finn.util.basic import get_vivado_version, make_build_dir, robust_rmtree
from finn.util.mlo import mlo_set_select_bits
from finn_test_helpers import tree_model_test

# Mapping of ElementwiseBinaryOperation specializations to numpy reference
# implementation functions
NUMPY_REFERENCES = {
    "ElementwiseAdd": np.add,
    "ElementwiseSub": np.subtract,
    "ElementwiseMul": np.multiply,
    # TODO: "ElementwiseDiv": np.divide, Cannot guarantee non-zero test input
    # TODO: "ElementwiseMod": np.mode / np.fmod
    "ElementwiseAnd": np.logical_and,
    "ElementwiseOr": np.logical_or,
    "ElementwiseXor": np.logical_xor,
    "ElementwiseEqual": np.equal,
    "ElementwiseLess": np.less,
    "ElementwiseLessOrEqual": np.less_equal,
    "ElementwiseGreater": np.greater,
    "ElementwiseGreaterOrEqual": np.greater_equal,
    "ElementwiseBitwiseAnd": np.bitwise_and,
    "ElementwiseBitwiseOr": np.bitwise_or,
    "ElementwiseBitwiseXor": np.bitwise_xor,
    "ElementwiseMax": np.maximum,
    # TODO: "ElementwiseBitShift": np.left_shift / np.right_shift
    # TODO: "ElementwisePow": np.power
}


# Creates a model executing a binary elementwise operation
def create_elementwise_binary_operation_onnx(
    op_type, lhs_dtype, rhs_dtype, out_dtype, lhs_shape, rhs_shape
):
    # Remove "Elementwise" from op_type string which is the onnx ops op_type
    onnx_op_type = op_type[11:]
    # Automatically derive the output shape by broadcasting the inputs
    out_shape = np.broadcast_shapes(lhs_shape, rhs_shape)
    # Create a node representing the binary elementwise operation
    node = oh.make_node(
        op_type=onnx_op_type,
        inputs=["in_x", "in_y"],
        outputs=["out"],
    )
    if lhs_dtype == "FLOAT16":
        lhs = oh.make_tensor_value_info("in_x", TensorProto.FLOAT16, lhs_shape)
    else:
        lhs = oh.make_tensor_value_info("in_x", TensorProto.FLOAT, lhs_shape)
    if rhs_dtype == "FLOAT16":
        rhs = oh.make_tensor_value_info("in_y", TensorProto.FLOAT16, rhs_shape)
    else:
        rhs = oh.make_tensor_value_info("in_y", TensorProto.FLOAT, rhs_shape)
    if out_dtype == "FLOAT16":
        out = oh.make_tensor_value_info("out", TensorProto.FLOAT16, out_shape)
    else:
        out = oh.make_tensor_value_info("out", TensorProto.FLOAT, out_shape)
    # Create a graph connecting the node to the inputs and outputs
    graph = oh.make_graph([node], inputs=[lhs, rhs], outputs=[out], name="elementwise-binary")
    model = ModelWrapper(qonnx_make_model(graph, producer_name="elementwise-binary"))

    # Add datatype annotation to the value info of input tensors
    model.set_tensor_datatype("in_x", DataType[lhs_dtype])
    model.set_tensor_datatype("in_y", DataType[rhs_dtype])
    model.set_tensor_datatype("out", DataType[out_dtype])

    return model


# Operator type to be tested
@pytest.mark.parametrize(
    "op_type",
    [
        # Test all Numpy references specified above
        *NUMPY_REFERENCES.keys()
    ],
)
# Data type of the left-hand-side and right-hand-side input elements
@pytest.mark.parametrize(
    "lhs_dtype_rhs_dtype",
    [
        ("INT8", "INT8"),
        ("INT8", "FLOAT32"),
        ("FLOAT32", "FLOAT32"),
        ("FLOAT16", "FLOAT16"),
        ("FIXED<8,4>", "FIXED<10,5>"),
    ],
)
# Shape of the left-hand-side input
@pytest.mark.parametrize("lhs_shape", [[3, 1, 7, 1], [1]])
# Shape of the right-hand-side input
@pytest.mark.parametrize(
    "rhs_shape",
    [
        [3, 32, 1, 16],
    ],
)
# Which inputs to set as initializers
@pytest.mark.parametrize("initializers", [[], ["in_x"], ["in_y"]])
# Number of elements to process in parallel
@pytest.mark.parametrize("pe", [1, 2, 4])
# Exec mode
@pytest.mark.parametrize("exec_mode", ["cppsim", "rtlsim"])
@pytest.mark.fpgadataflow
@pytest.mark.slow
@pytest.mark.vivado
def test_elementwise_binary_operation(
    op_type, lhs_dtype_rhs_dtype, lhs_shape, rhs_shape, pe, initializers, exec_mode
):
    lhs_dtype, rhs_dtype = lhs_dtype_rhs_dtype
    if "Bitwise" in op_type and not ("INT" in lhs_dtype and "INT" in rhs_dtype):
        pytest.skip(
            "Non-integer datatypes are not meaningful for bitwise ops, skipping those tests."
        )
    if op_type in ["ElementwiseAnd", "ElementwiseOr", "ElementwiseXor"] and not (
        "INT" in lhs_dtype and "INT" in rhs_dtype
    ):
        pytest.skip(
            "Non-integer datatypes are not meaningful for logical ops, skipping those tests."
        )
    out_dtype = "FLOAT16" if lhs_dtype == "FLOAT16" and rhs_dtype == "FLOAT16" else "FLOAT32"
    # Make dummy model for testing
    model = create_elementwise_binary_operation_onnx(
        op_type, lhs_dtype, rhs_dtype, out_dtype, lhs_shape, rhs_shape
    )
    # Prepare the execution context
    context = {
        "in_x": gen_finn_dt_tensor(DataType[lhs_dtype], lhs_shape),
        "in_y": gen_finn_dt_tensor(DataType[rhs_dtype], rhs_shape),
    }

    # Turn selected inputs into initializers
    for name in initializers:
        model.set_initializer(name, context[name])

    # Get the numpy reference implementation for this operation
    numpy_reference = NUMPY_REFERENCES[op_type]

    # Test running shape and data type inference on the model graph
    model = model.transform(InferDataTypes())
    model = model.transform(InferShapes())

    # Specializes all nodes to be implemented as HLS backend
    model = model.transform(InferElementwiseBinaryOperation())

    assert len(model.graph.node) == 1
    assert model.graph.node[0].op_type == f"{op_type}"

    # Test running shape and data type inference on the model graph
    model = model.transform(InferDataTypes())
    model = model.transform(InferShapes())

    # Specializes all nodes to be implemented as HLS backend
    model = model.transform(SpecializeLayers("xczu7ev-ffvc1156-2-e"))

    assert len(model.graph.node) == 1
    assert model.graph.node[0].op_type == f"{op_type}_hls"

    getCustomOp(model.graph.node[0]).set_nodeattr("PE", pe)

    # Try to minimize the bit-widths of all data types involved
    model = model.transform(MinimizeWeightBitWidth())
    model = model.transform(MinimizeAccumulatorWidth())

    model = model.transform(SetExecMode(exec_mode))
    model = model.transform(GiveUniqueNodeNames())
    if exec_mode == "cppsim":
        model = model.transform(PrepareCppSim())
        model = model.transform(CompileCppSim())
    else:
        model = model.transform(PrepareIP("xczu7ev-ffvc1156-2-e", 10))
        model = model.transform(HLSSynthIP())
        model = model.transform(PrepareRTLSim())

    # Compute ground-truth output in software
    lhs = context["in_x"]
    rhs = context["in_y"]
    # convert container dtype to ensure execution of e.g., bitwise ops
    if "Bitwise" in op_type:
        lhs = lhs.astype(np.int64) if lhs_dtype.startswith("INT") else lhs
        rhs = rhs.astype(np.int64) if rhs_dtype.startswith("INT") else rhs

    o_expected = numpy_reference(lhs, rhs)
    # Execute the onnx model to collect the result
    o_produced = execute_onnx(model, context)["out"]

    if out_dtype == "FLOAT16":
        if op_type in ["ElementwiseAdd", "ElementwiseSub", "ElementwiseMul"]:
            # Equivalence checking is more relaxed for arithmetic operations
            # numpy casts fp16 to fp32, computes in fp32, casts result to fp16
            assert np.allclose(o_expected, o_produced, rtol=1e-3, atol=2**-13)
        else:
            assert np.all(o_expected == o_produced)
    else:
        # Compare the expected to the produced for exact equality
        assert np.all(o_produced == o_expected)


# Operator type to be tested
@pytest.mark.parametrize(
    "op_type",
    ["ElementwiseAdd", "ElementwiseMul"],
)
# Data type of the left-hand-side and right-hand-side input elements
@pytest.mark.parametrize(
    "lhs_dtype_rhs_dtype",
    [
        ("INT8", "INT8"),
        ("INT8", "FLOAT32"),
        ("FLOAT32", "FLOAT32"),
        ("FLOAT16", "FLOAT16"),
        ("FIXED<8,4>", "FIXED<10,5>"),
    ],
)
# Shape of the left-hand-side input
@pytest.mark.parametrize("lhs_shape", [[3, 1, 7, 1]])
# Shape of the right-hand-side input
@pytest.mark.parametrize("rhs_shape", [[3, 32, 1, 16]])
# Which inputs to set as initializers
@pytest.mark.parametrize("initializers", [[], ["in_x"], ["in_y"]])
# Number of elements to process in parallel
@pytest.mark.parametrize("pe", [2])
# mem_mode
@pytest.mark.parametrize("mem_mode", ["internal_embedded", "internal_decoupled"])
# ram_style and fpga_part combinations
@pytest.mark.parametrize(
    "ram_style, part",
    [
        ("auto", "xczu7ev-ffvc1156-2-e"),
        ("block", "xczu7ev-ffvc1156-2-e"),
        ("distributed", "xczu7ev-ffvc1156-2-e"),
        ("ultra", "xcvc1902-vsva2197-2MP-e-S"),  # URAM requires Versal
    ],
)
@pytest.mark.fpgadataflow
@pytest.mark.slow
@pytest.mark.vivado
def test_elementwise_binary_operation_stitched_ip(
    op_type, lhs_dtype_rhs_dtype, lhs_shape, rhs_shape, pe, initializers, mem_mode, ram_style, part
):
    # Skip URAM tests based on device and Vitis HLS version
    if ram_style == "ultra":
        if mem_mode == "internal_embedded":
            if releases.affects("uram-init", get_vivado_version()):
                minimum = releases.minimum("uram-init")
                pytest.skip(f"URAM with internal_embedded requires Vitis HLS {minimum}+")

    lhs_dtype, rhs_dtype = lhs_dtype_rhs_dtype
    out_dtype = "FLOAT16" if lhs_dtype == "FLOAT16" and rhs_dtype == "FLOAT16" else "FLOAT32"
    # Make dummy model for testing
    model = create_elementwise_binary_operation_onnx(
        op_type, lhs_dtype, rhs_dtype, out_dtype, lhs_shape, rhs_shape
    )
    # Prepare the execution context
    context = {
        "in_x": gen_finn_dt_tensor(DataType[lhs_dtype], lhs_shape),
        "in_y": gen_finn_dt_tensor(DataType[rhs_dtype], rhs_shape),
    }

    # Turn selected inputs into initializers
    for name in initializers:
        model.set_initializer(name, context[name])

    # Get the numpy reference implementation for this operation
    numpy_reference = NUMPY_REFERENCES[op_type]

    # Test running shape and data type inference on the model graph
    model = model.transform(InferDataTypes())
    model = model.transform(InferShapes())

    # Specializes all nodes to be implemented as HLS backend
    model = model.transform(InferElementwiseBinaryOperation())

    assert len(model.graph.node) == 1
    assert model.graph.node[0].op_type == f"{op_type}"

    getCustomOp(model.graph.node[0]).set_nodeattr("PE", pe)
    getCustomOp(model.graph.node[0]).set_nodeattr("mem_mode", mem_mode)
    getCustomOp(model.graph.node[0]).set_nodeattr("ram_style", ram_style)

    # Test running shape and data type inference on the model graph
    model = model.transform(InferDataTypes())
    model = model.transform(InferShapes())

    # Specializes all nodes to be implemented as HLS backend
    model = model.transform(SpecializeLayers(part))

    assert len(model.graph.node) == 1
    assert model.graph.node[0].op_type == f"{op_type}_hls"

    # Try to minimize the bit-widths of all data types involved
    model = model.transform(MinimizeWeightBitWidth())
    model = model.transform(MinimizeAccumulatorWidth())

    model = model.transform(SetExecMode("rtlsim"))
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(PrepareIP(part, 10))
    model = model.transform(HLSSynthIP())

    model = model.transform(PrepareRTLSim())

    # Compute ground-truth output in software
    lhs = context["in_x"]
    rhs = context["in_y"]

    o_expected = numpy_reference(lhs, rhs)

    # node-by-node rtlsim
    o_produced = execute_onnx(model, context)[model.get_first_global_out()]

    if out_dtype == "FLOAT16":
        # Equivalence checking is more relaxed for arithmetic operations in fp16
        # numpy casts fp16 to fp32, computes in fp32, casts result to fp16
        assert np.allclose(o_expected, o_produced, rtol=1e-3, atol=2**-13)
    else:
        # Compare the expected to the produced for exact equality
        assert np.all(o_produced == o_expected)

    # prepare for stitched ip rtlsim
    model = model.transform(InsertAndSetFIFODepths(part, 10))
    model = model.transform(PrepareIP(part, 10))
    model = model.transform(HLSSynthIP())
    model = model.transform(
        CreateStitchedIP(
            part,
            10,
            run_synth=False,
        )
    )

    # Tensor names might have changed during the test, so assembling an updated context dict
    io_dict = {}
    if not initializers:
        io_dict[model.get_first_global_in()] = lhs
        io_dict[model.graph.input[1].name] = rhs
    elif len(initializers) == 1:
        if initializers[0] == "in_x":
            io_dict[model.get_first_global_in()] = rhs
        elif initializers[0] == "in_y":
            io_dict[model.get_first_global_in()] = lhs
    # stitched-ip rtlsim
    model.set_metadata_prop("exec_mode", "rtlsim")
    o_produced = execute_onnx(model, io_dict)[model.get_first_global_out()]

    if out_dtype == "FLOAT16":
        # Equivalence checking is more relaxed for arithmetic operations in fp16
        # numpy casts fp16 to fp32, computes in fp32, casts result to fp16
        assert np.allclose(o_expected, o_produced, rtol=1e-3, atol=2**-13)
    else:
        # Compare the expected to the produced for exact equality
        assert np.all(o_produced == o_expected)


@pytest.mark.parametrize("op_type", ["ElementwiseAdd", "ElementwiseMul", "ElementwiseGreater"])
# Both broadcast directions on the last axis, plus a non-broadcast control
@pytest.mark.parametrize(
    "lhs_shape, rhs_shape",
    [
        ([3, 1, 7, 1], [3, 32, 1, 16]),  # lhs last axis broadcast
        ([3, 32, 1, 16], [3, 1, 7, 1]),  # rhs last axis broadcast
        ([3, 1, 7, 16], [3, 32, 1, 16]),  # no broadcast on last axis (control)
    ],
)
# Number of elements to process in parallel
@pytest.mark.parametrize("pe", [1, 2, 4])
@pytest.mark.fpgadataflow
@pytest.mark.slow
@pytest.mark.vivado
def test_elementwise_binary_cppsim_broadcast_last_axis(op_type, lhs_shape, rhs_shape, pe):
    lhs_dtype = rhs_dtype = "INT8"
    out_dtype = "FLOAT32"
    # Make dummy model with both inputs left as runtime streams
    model = create_elementwise_binary_operation_onnx(
        op_type, lhs_dtype, rhs_dtype, out_dtype, lhs_shape, rhs_shape
    )
    context = {
        "in_x": gen_finn_dt_tensor(DataType[lhs_dtype], lhs_shape),
        "in_y": gen_finn_dt_tensor(DataType[rhs_dtype], rhs_shape),
    }

    model = model.transform(InferDataTypes())
    model = model.transform(InferShapes())
    model = model.transform(InferElementwiseBinaryOperation())
    model = model.transform(InferDataTypes())
    model = model.transform(InferShapes())
    model = model.transform(SpecializeLayers("xczu7ev-ffvc1156-2-e"))

    getCustomOp(model.graph.node[0]).set_nodeattr("PE", pe)

    model = model.transform(MinimizeWeightBitWidth())
    model = model.transform(MinimizeAccumulatorWidth())
    model = model.transform(SetExecMode("cppsim"))
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(PrepareCppSim())
    model = model.transform(CompileCppSim())

    o_expected = NUMPY_REFERENCES[op_type](context["in_x"], context["in_y"])
    o_produced = execute_onnx(model, context)["out"]

    assert np.all(o_produced == o_expected)


def _specialized_broadcast_node(lhs_shape, rhs_shape, pe):
    model = create_elementwise_binary_operation_onnx(
        "ElementwiseAdd", "INT8", "INT8", "INT9", lhs_shape, rhs_shape
    )
    model = model.transform(InferShapes())
    model = model.transform(InferElementwiseBinaryOperation())
    model = model.transform(InferShapes())
    model = model.transform(SpecializeLayers("xczu7ev-ffvc1156-2-e"))
    inst = getCustomOp(model.graph.node[0])
    inst.set_nodeattr("PE", pe)
    return inst


# Both broadcast directions on the last axis
@pytest.mark.parametrize(
    "lhs_shape, rhs_shape", [([3, 1, 7, 1], [3, 32, 1, 16]), ([3, 32, 1, 16], [3, 1, 7, 1])]
)
@pytest.mark.parametrize("pe", [2, 4])
@pytest.mark.fpgadataflow
def test_elementwise_binary_hls_broadcast_stream_width(lhs_shape, rhs_shape, pe):
    # A runtime operand with a broadcast last axis streams one element per beat:
    # its stream width, its folded shape (which its producer follows) and its
    # declared port agree, so the stream check before stitching passes.
    inst = _specialized_broadcast_node(lhs_shape, rhs_shape, pe)
    ports = dict(inst.get_verilog_top_module_intf_names()["s_axis"])
    for ind, port in enumerate(["in0_V", "in1_V"]):
        *_, elems = inst.get_folded_input_shape(ind)
        assert inst.get_instream_width(ind) == elems * 8
        assert ports[port] == inst.get_instream_width_padded(ind)


@pytest.mark.fpgadataflow
def test_elementwise_binary_hls_mlo_set_select_port():
    # In a loop body, the per-iteration rhs comes from the memstream inside the
    # node: in1_V is the set-select stream of the FINNLoop stream tap, while the
    # rhs data stream from the memstream keeps its PE-wide words.
    inst = _specialized_broadcast_node([3, 32, 1, 16], [3, 1, 7, 1], 4)
    inst.set_nodeattr("mlo_max_iter", 5)
    ports = dict(inst.get_verilog_top_module_intf_names()["s_axis"])
    assert ports["in1_V"] == mlo_set_select_bits(5)
    assert inst.get_instream_width(1) == 4 * 8


# A broadcast const operand is npy-fed in internal_decoupled but baked into params
# in internal_embedded, so the two modes exercise the two sides of the fold guard
@pytest.mark.parametrize("mem_mode", ["internal_embedded", "internal_decoupled"])
@pytest.mark.parametrize("pe", [2, 4])
@pytest.mark.fpgadataflow
@pytest.mark.slow
@pytest.mark.vivado
def test_elementwise_binary_cppsim_broadcast_const(mem_mode, pe):
    # Streamed lhs (last axis 16), broadcast const rhs (last axis 1)
    lhs_shape, rhs_shape = [3, 32, 1, 16], [3, 1, 7, 1]
    model = create_elementwise_binary_operation_onnx(
        "ElementwiseMul", "INT8", "INT8", "FLOAT32", lhs_shape, rhs_shape
    )
    context = {
        "in_x": gen_finn_dt_tensor(DataType["INT8"], lhs_shape),
        "in_y": gen_finn_dt_tensor(DataType["INT8"], rhs_shape),
    }
    model.set_initializer("in_y", context["in_y"])

    model = model.transform(InferDataTypes())
    model = model.transform(InferShapes())
    model = model.transform(InferElementwiseBinaryOperation())
    model = model.transform(InferDataTypes())
    model = model.transform(InferShapes())
    model = model.transform(SpecializeLayers("xczu7ev-ffvc1156-2-e"))

    op = getCustomOp(model.graph.node[0])
    op.set_nodeattr("PE", pe)
    op.set_nodeattr("mem_mode", mem_mode)

    model = model.transform(MinimizeWeightBitWidth())
    model = model.transform(MinimizeAccumulatorWidth())
    model = model.transform(SetExecMode("cppsim"))
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(PrepareCppSim())
    model = model.transform(CompileCppSim())

    o_expected = np.multiply(context["in_x"], context["in_y"])
    o_produced = execute_onnx(model, context)["out"]

    assert np.all(o_produced == o_expected)


# Every elementwise binary op shares one tree model on the base class, so the
# arithmetic-, product- and comparison-shaped ops are covered once each rather
# than crossed with the folding. What does change the schedule is the folding,
# the frame shape, and whether the constant right-hand side is broadcast over
# the last axis or given per channel.
@pytest.mark.parametrize(
    "op_type,lhs_shape,rhs_broadcast,pe",
    [
        ("ElementwiseAdd", [1, 3, 3, 16], False, 1),
        ("ElementwiseAdd", [1, 3, 3, 16], False, 2),
        ("ElementwiseAdd", [1, 3, 3, 16], False, 4),
        ("ElementwiseAdd", [1, 3, 3, 16], True, 1),
        ("ElementwiseAdd", [1, 3, 3, 16], True, 4),
        ("ElementwiseAdd", [1, 4, 4, 32], False, 4),
        ("ElementwiseMul", [1, 3, 3, 16], False, 1),
        ("ElementwiseMul", [1, 3, 3, 16], True, 4),
        ("ElementwiseMul", [1, 4, 4, 32], False, 2),
        ("ElementwiseGreater", [1, 3, 3, 16], False, 1),
        ("ElementwiseGreater", [1, 3, 3, 16], True, 2),
        ("ElementwiseGreater", [1, 4, 4, 32], False, 4),
    ],
)
@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
@pytest.mark.node_tree_modeling
def test_fpgadataflow_analytical_characterization_elementwise_binary(
    op_type, lhs_shape, rhs_broadcast, pe
):
    np.random.seed(0)
    lhs_dtype = rhs_dtype = "INT8"
    out_dtype = "FLOAT32"
    rhs_shape = [1] if rhs_broadcast else [lhs_shape[-1]]

    model = create_elementwise_binary_operation_onnx(
        op_type, lhs_dtype, rhs_dtype, out_dtype, lhs_shape, rhs_shape
    )
    # Bake the right-hand side in as a constant so the operator has exactly one
    # streamed input. A two-stream join cannot be characterized by rtlsim here:
    # derive_token_access_vectors_using_rtlsim drives "in0" only, so the second
    # stream would never be fed and there would be no ground truth to compare to.
    model.set_initializer("in_y", gen_finn_dt_tensor(DataType[rhs_dtype], rhs_shape))

    model = model.transform(InferDataTypes())
    model = model.transform(InferShapes())
    model = model.transform(InferElementwiseBinaryOperation())
    model = model.transform(InferDataTypes())
    model = model.transform(InferShapes())

    assert len(model.graph.node) == 1
    getCustomOp(model.graph.node[0]).set_nodeattr("PE", pe)

    node_details = ("ElementwiseBinary", op_type, str(lhs_shape), str(rhs_shape), pe)
    part = "xczu7ev-ffvc1156-2-e"
    target_clk_ns = 4
    # An elementwise operation is II=1 with no wind-up, so the tree model is the
    # operator's definition rather than an approximation of it; the only expected
    # disagreement is rtlsim's own pipeline drain at the end of the window.
    # TAV tolerances are fractions -- of the tokens moved and of the frame
    # length -- with a constant for the fixed part of the error (wind-up,
    # pipeline depth, the cycle rtlsim's period rounds away). An elementwise
    # operation is II=1 with no wind-up, so this is the tightest budget of any
    # node: the constants are what the flat budget used to be.
    max_allowed_volume_frac = 0.02
    volume_const = 5
    max_allowed_length_frac = 0.05
    length_const = 20

    assert tree_model_test(
        model,
        node_details,
        part,
        target_clk_ns,
        max_allowed_volume_frac,
        max_allowed_length_frac,
        volume_const,
        length_const,
    ), "characterized TAV does not match RTLsim'd one!"


# The RTL backend shares the base-class tree model with HLS. It is Versal-only
# and takes a float operand; the constant one is streamed from a memstream
# (internal_decoupled).
@pytest.mark.parametrize(
    "op_type,lhs_shape,rhs_broadcast,pe",
    [
        ("ElementwiseAdd", [1, 3, 3, 16], False, 1),
        ("ElementwiseAdd", [1, 3, 3, 16], False, 4),
        ("ElementwiseAdd", [1, 3, 3, 16], True, 2),
        ("ElementwiseSub", [1, 4, 4, 32], False, 2),
        ("ElementwiseMul", [1, 3, 3, 16], False, 1),
        ("ElementwiseMul", [1, 4, 4, 32], True, 4),
    ],
)
@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
@pytest.mark.node_tree_modeling
def test_fpgadataflow_analytical_characterization_elementwise_binary_rtl(
    op_type, lhs_shape, rhs_broadcast, pe
):
    np.random.seed(0)
    lhs_dtype = rhs_dtype = out_dtype = "FLOAT32"
    rhs_shape = [1] if rhs_broadcast else [lhs_shape[-1]]

    model = create_elementwise_binary_operation_onnx(
        op_type, lhs_dtype, rhs_dtype, out_dtype, lhs_shape, rhs_shape
    )
    model.set_initializer("in_y", gen_finn_dt_tensor(DataType[rhs_dtype], rhs_shape))

    model = model.transform(InferDataTypes())
    model = model.transform(InferShapes())
    model = model.transform(InferElementwiseBinaryOperation())
    model = model.transform(InferDataTypes())
    model = model.transform(InferShapes())

    assert len(model.graph.node) == 1
    inst = getCustomOp(model.graph.node[0])
    inst.set_nodeattr("PE", pe)
    inst.set_nodeattr("mem_mode", "internal_decoupled")
    inst.set_nodeattr("preferred_impl_style", "rtl")

    part = "xcvc1902-vsva2197-2MP-e-S"
    model = model.transform(SpecializeLayers(part))
    assert model.graph.node[0].op_type == op_type + "_rtl"

    node_details = ("ElementwiseBinary_rtl", op_type, str(lhs_shape), str(rhs_shape), pe)
    target_clk_ns = 4
    # same budget as the HLS test above
    max_allowed_volume_frac = 0.02
    volume_const = 5
    max_allowed_length_frac = 0.05
    length_const = 20

    assert tree_model_test(
        model,
        node_details,
        part,
        target_clk_ns,
        max_allowed_volume_frac,
        max_allowed_length_frac,
        volume_const,
        length_const,
    ), "characterized TAV does not match RTLsim'd one!"


@pytest.mark.fpgadataflow
def test_convert_to_hw_keeps_output_dequant_off_chip(caplog):
    """The float Mul that dequantizes the network output stays an ONNX node on the
    host, and partitioning tells the user so: a warning and report/host_nodes.json
    name it as the tail after the accelerator."""
    shape = [1, 4, 4, 8]
    inp = oh.make_tensor_value_info("inp", TensorProto.FLOAT, shape)
    outp = oh.make_tensor_value_info("outp", TensorProto.FLOAT, shape)
    nodes = [
        oh.make_node("Add", ["inp", "bias"], ["add_out"]),
        oh.make_node("Mul", ["add_out", "scale"], ["outp"]),
    ]
    graph = oh.make_graph(nodes, "dequant", [inp], [outp])
    model = ModelWrapper(qonnx_make_model(graph))
    model.set_tensor_datatype("inp", DataType["INT8"])
    model.set_initializer("bias", gen_finn_dt_tensor(DataType["INT4"], [shape[-1]]))
    model.set_tensor_datatype("bias", DataType["INT4"])
    model.set_initializer("scale", np.full([1], 0.0123, dtype=np.float32))
    model = model.transform(InferShapes())
    model = model.transform(InferDataTypes())

    out_dir = make_build_dir("test_output_dequant_")
    os.makedirs(out_dir + "/intermediate_models", exist_ok=True)
    cfg = DataflowBuildConfig(output_dir=out_dir, synth_clk_period_ns=5, generate_outputs=[])
    model = step_convert_to_hw(model, cfg)
    op_types = [n.op_type for n in model.graph.node]
    assert "ElementwiseAdd" in op_types
    assert op_types[-1] == "Mul"

    with caplog.at_level(logging.WARNING, logger="finn.builder.build_dataflow_steps"):
        step_create_dataflow_partition(model, cfg)
    with open(out_dir + "/report/host_nodes.json") as f:
        host = json.load(f)
    mul = model.graph.node[-1].name
    assert host == {"head": [], "tail": [{"name": mul, "op_type": "Mul"}]}
    assert "%s (Mul)" % mul in caplog.text and "after it" in caplog.text
    robust_rmtree(out_dir)

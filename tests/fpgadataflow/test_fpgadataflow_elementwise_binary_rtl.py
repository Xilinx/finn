# Copyright (C) 2025, Advanced Micro Devices, Inc.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import pytest

import numpy as np
from onnx import TensorProto
from onnx import helper as oh
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.general import GiveUniqueNodeNames
from qonnx.transformation.infer_datatypes import InferDataTypes
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.util.basic import gen_finn_dt_tensor, qonnx_make_model

from finn.core.onnx_exec import execute_onnx
from finn.transformation.fpgadataflow.convert_to_hw_layers import (
    InferElementwiseBinaryOperation,
)
from finn.transformation.fpgadataflow.create_stitched_ip import CreateStitchedIP
from finn.transformation.fpgadataflow.hlssynth_ip import HLSSynthIP
from finn.transformation.fpgadataflow.minimize_accumulator_width import (
    MinimizeAccumulatorWidth,
)
from finn.transformation.fpgadataflow.prepare_ip import PrepareIP
from finn.transformation.fpgadataflow.prepare_rtlsim import PrepareRTLSim
from finn.transformation.fpgadataflow.set_exec_mode import SetExecMode
from finn.transformation.fpgadataflow.set_fifo_depths import InsertAndSetFIFODepths
from finn.transformation.fpgadataflow.specialize_layers import SpecializeLayers
from finn.util.vivado import parse_ooc_synth_results
from finn_test_helpers import tree_model_test

# Versal part for RTL elementwise support
VERSAL_PART = "xcvc1902-vsva2197-2MP-e-S"

# RTL operations and their numpy references
NUMPY_REFERENCES = {
    "ElementwiseAdd": np.add,
    "ElementwiseMul": np.multiply,
}


def create_elementwise_model(op_type, lhs_dtype, rhs_dtype, lhs_shape, rhs_shape, out_dtype=None):
    """Create an ONNX model with a single elementwise binary operation.

    If out_dtype is not specified, FLOAT32 is used as placeholder and
    MinimizeAccumulatorWidth should be used to derive the correct output dtype.
    """
    onnx_op_type = op_type[11:]  # Remove "Elementwise" prefix
    out_shape = np.broadcast_shapes(lhs_shape, rhs_shape)
    if out_dtype is None:
        out_dtype = "FLOAT32"

    node = oh.make_node(
        op_type=onnx_op_type,
        inputs=["in_x", "in_y"],
        outputs=["out"],
    )

    lhs = oh.make_tensor_value_info("in_x", TensorProto.FLOAT, lhs_shape)
    rhs = oh.make_tensor_value_info("in_y", TensorProto.FLOAT, rhs_shape)
    out = oh.make_tensor_value_info("out", TensorProto.FLOAT, out_shape)

    graph = oh.make_graph([node], inputs=[lhs, rhs], outputs=[out], name="elementwise-binary")
    model = ModelWrapper(qonnx_make_model(graph, producer_name="elementwise-binary"))

    model.set_tensor_datatype("in_x", DataType[lhs_dtype])
    model.set_tensor_datatype("in_y", DataType[rhs_dtype])
    model.set_tensor_datatype("out", DataType[out_dtype])

    return model


# =============================================================================
# Main RTL Simulation Test
# =============================================================================


@pytest.mark.parametrize("op_type", ["ElementwiseAdd", "ElementwiseMul"])
@pytest.mark.parametrize(
    "lhs_dtype,rhs_dtype",
    [
        ("FLOAT32", "FLOAT32"),
        ("INT8", "FLOAT32"),
    ],
)
@pytest.mark.parametrize(
    "lhs_shape,rhs_shape,rhs_is_const,pe",
    [
        # Simple shapes with const rhs
        ([1, 4], [1, 4], True, 1),
        ([1, 4], [1, 4], True, 2),
        # Simple shapes with both dynamic inputs
        ([1, 4], [1, 4], False, 1),
        ([1, 4], [1, 4], False, 2),
        # Broadcast constant - PE=1,4,8
        ([128, 384], [384], True, 1),
        ([128, 384], [384], True, 4),
        ([128, 384], [384], True, 8),
    ],
)
@pytest.mark.fpgadataflow
@pytest.mark.slow
@pytest.mark.vivado
def test_elementwise_rtl(op_type, lhs_dtype, rhs_dtype, lhs_shape, rhs_shape, rhs_is_const, pe):
    """Test RTL elementwise operations across various configurations."""

    # Check PE divides last dimension
    if lhs_shape[-1] % pe != 0:
        pytest.skip(f"PE ({pe}) must divide last dimension ({lhs_shape[-1]})")

    # Skip input/input mode for broadcast shapes (not supported)
    if not rhs_is_const and lhs_shape != rhs_shape:
        pytest.skip("input/input mode requires matching shapes")

    # Skip input/input for non-float (would need matching dtypes check in RTL)
    if not rhs_is_const and lhs_dtype != rhs_dtype:
        pytest.skip("input/input mode requires matching dtypes")

    model = create_elementwise_model(op_type, lhs_dtype, rhs_dtype, lhs_shape, rhs_shape)

    lhs_data = gen_finn_dt_tensor(DataType[lhs_dtype], lhs_shape)
    rhs_data = gen_finn_dt_tensor(DataType[rhs_dtype], rhs_shape)

    if rhs_is_const:
        model.set_initializer("in_y", rhs_data)
        context = {"in_x": lhs_data}
    else:
        context = {"in_x": lhs_data, "in_y": rhs_data}

    # Transform pipeline
    model = model.transform(InferDataTypes())
    model = model.transform(InferShapes())
    model = model.transform(InferElementwiseBinaryOperation())

    node_inst = getCustomOp(model.graph.node[0])
    node_inst.set_nodeattr("PE", pe)

    model = model.transform(InferDataTypes())
    model = model.transform(InferShapes())
    model = model.transform(SpecializeLayers(VERSAL_PART))

    # Derive output dtype
    model = model.transform(MinimizeAccumulatorWidth())

    # Verify RTL backend was selected
    assert len(model.graph.node) == 1
    assert model.graph.node[0].op_type == f"{op_type}_rtl"

    # Run RTL simulation
    model = model.transform(SetExecMode("rtlsim"))
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(PrepareIP(VERSAL_PART, 10))
    model = model.transform(HLSSynthIP())
    model = model.transform(PrepareRTLSim(behav=True))

    o_produced = execute_onnx(model, context)["out"]

    # Compute expected output
    lhs_ref = (
        lhs_data.astype(np.float32)
        if lhs_dtype.startswith("INT") and rhs_dtype == "FLOAT32"
        else lhs_data
    )
    o_expected = NUMPY_REFERENCES[op_type](lhs_ref, rhs_data)

    # Compare results
    out_dtype = model.get_tensor_datatype("out")
    if out_dtype == DataType["FLOAT32"]:
        assert np.allclose(o_produced, o_expected, rtol=1e-5, atol=1e-6)
    else:
        assert np.all(o_produced == o_expected)


# =============================================================================
# Stitched IP RTL Simulation Test (tests memstream wrapper)
# =============================================================================


@pytest.mark.parametrize("op_type", ["ElementwiseAdd", "ElementwiseMul"])
@pytest.mark.parametrize("pe", [1, 8, 64])  # min, middle, max
@pytest.mark.fpgadataflow
@pytest.mark.slow
@pytest.mark.vivado
def test_elementwise_rtl_stitched_ip(op_type, pe):
    """Test RTL elementwise with stitched IP to verify memstream wrapper.

    The memstream wrapper is only inserted during CreateStitchedIP, so this test
    verifies that broadcast constants work correctly with the full stitched flow.
    """
    lhs_dtype = "FLOAT32"
    rhs_dtype = "FLOAT32"
    lhs_shape = [32, 64]
    rhs_shape = [64]  # Broadcast constant

    model = create_elementwise_model(op_type, lhs_dtype, rhs_dtype, lhs_shape, rhs_shape)

    lhs_data = gen_finn_dt_tensor(DataType[lhs_dtype], lhs_shape)
    rhs_data = gen_finn_dt_tensor(DataType[rhs_dtype], rhs_shape)

    model.set_initializer("in_y", rhs_data)

    # Transform pipeline
    model = model.transform(InferDataTypes())
    model = model.transform(InferShapes())
    model = model.transform(InferElementwiseBinaryOperation())

    node_inst = getCustomOp(model.graph.node[0])
    node_inst.set_nodeattr("PE", pe)

    model = model.transform(InferDataTypes())
    model = model.transform(InferShapes())
    model = model.transform(SpecializeLayers(VERSAL_PART))
    model = model.transform(MinimizeAccumulatorWidth())

    assert model.graph.node[0].op_type == f"{op_type}_rtl"

    # Prepare for stitched IP rtlsim
    model = model.transform(InsertAndSetFIFODepths(VERSAL_PART, 10))
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(PrepareIP(VERSAL_PART, 10))
    model = model.transform(HLSSynthIP())
    model = model.transform(CreateStitchedIP(VERSAL_PART, 10, run_synth=False))

    # Run stitched IP rtlsim
    model.set_metadata_prop("exec_mode", "rtlsim")
    o_produced = execute_onnx(model, {model.graph.input[0].name: lhs_data})[
        model.graph.output[0].name
    ]

    o_expected = NUMPY_REFERENCES[op_type](lhs_data, rhs_data)

    assert np.allclose(o_produced, o_expected, rtol=1e-5, atol=1e-6)


# =============================================================================
# Constant Broadcast over Inner Axes (replay loop nest of the eltwise core)
# =============================================================================


@pytest.mark.parametrize(
    "rhs_shape,pe,dims,coefs,reps",
    [
        ([1, 4, 1, 1], 1, [4, 3, 8], [1, 0, 0], 2),  # per channel: every word is held
        ([1, 4, 1, 8], 2, [4, 3, 4], [4, 0, 1], 2),  # broadcast in between: rows are replayed
        ([1, 4, 1, 8], 8, [4, 3, 1], [1, 0, 1], 2),  # ... a row is a single word: held
        ([3, 8], 2, [], [], 8),  # covers the trailing axes: no nest, cycling const memory
    ],
)
@pytest.mark.fpgadataflow
@pytest.mark.slow
@pytest.mark.vivado
def test_elementwise_rtl_const_broadcast(rhs_shape, pe, dims, coefs, reps):
    """A const that broadcasts over inner axes of the data is replayed by a loop nest in the
    eltwise core, all of it reps times by the cycling const memory. Checked for the node alone,
    stitched with its const memory, and for FIFO sizing (rtlsim against the tree model)."""
    lhs_shape = [2, 4, 3, 8]
    lhs_data = gen_finn_dt_tensor(DataType["INT8"], lhs_shape)
    rhs_data = gen_finn_dt_tensor(DataType["FLOAT32"], rhs_shape)
    o_expected = lhs_data.astype(np.float32) * rhs_data

    model = create_elementwise_model("ElementwiseMul", "INT8", "FLOAT32", lhs_shape, rhs_shape)
    model.set_initializer("in_y", rhs_data)
    model = model.transform(InferDataTypes())
    model = model.transform(InferShapes())
    model = model.transform(InferElementwiseBinaryOperation())
    getCustomOp(model.graph.node[0]).set_nodeattr("PE", pe)
    model = model.transform(SpecializeLayers(VERSAL_PART))
    model = model.transform(MinimizeAccumulatorWidth())
    model = model.transform(GiveUniqueNodeNames())

    node_inst = getCustomOp(model.graph.node[0])
    assert model.graph.node[0].op_type == "ElementwiseMul_rtl"
    assert node_inst._const_stream_nest() == (dims, coefs, reps)
    model = model.transform(PrepareIP(VERSAL_PART, 10))
    node_model = model.transform(PrepareRTLSim(behav=True)).transform(SetExecMode("rtlsim"))
    stitched_model = model.transform(CreateStitchedIP(VERSAL_PART, 10, run_synth=False))
    stitched_model.set_metadata_prop("exec_mode", "rtlsim")
    for sim_model in (node_model, stitched_model):
        o_produced = execute_onnx(sim_model, {"in_x": lhs_data})["out"]
        assert np.allclose(o_produced, o_expected, rtol=1e-5, atol=1e-6)

    assert tree_model_test(model, (rhs_shape, pe), VERSAL_PART, 10, 0.02, 0.05, 5, 20)


# =============================================================================
# Fallback to HLS Tests (no Vivado required)
# =============================================================================


@pytest.mark.parametrize(
    "scenario,op_type,lhs_dtype,rhs_dtype,out_dtype,expected_backend",
    [
        # Int/int scenarios always use HLS (RTL only for float scenarios)
        ("int_int_uses_hls", "ElementwiseAdd", "INT8", "INT8", "INT9", "hls"),
        ("int_int_mul_uses_hls", "ElementwiseMul", "INT8", "INT8", "INT16", "hls"),
        # Float/float uses RTL
        ("float_float_uses_rtl", "ElementwiseAdd", "FLOAT32", "FLOAT32", "FLOAT32", "rtl"),
        # Int/float uses RTL
        ("int_float_uses_rtl", "ElementwiseAdd", "INT8", "FLOAT32", "FLOAT32", "rtl"),
    ],
)
@pytest.mark.fpgadataflow
def test_elementwise_rtl_backend_selection(
    scenario, op_type, lhs_dtype, rhs_dtype, out_dtype, expected_backend
):
    """Test that SpecializeLayers correctly routes operations to RTL or HLS."""
    lhs_shape = [1, 4]
    rhs_shape = [1, 4]

    model = create_elementwise_model(
        op_type, lhs_dtype, rhs_dtype, lhs_shape, rhs_shape, out_dtype=out_dtype
    )

    rhs_data = gen_finn_dt_tensor(DataType[rhs_dtype], rhs_shape)
    model.set_initializer("in_y", rhs_data)

    model = model.transform(InferDataTypes())
    model = model.transform(InferShapes())
    model = model.transform(InferElementwiseBinaryOperation())

    node_inst = getCustomOp(model.graph.node[0])
    node_inst.set_nodeattr("out_dtype", out_dtype)

    model = model.transform(InferDataTypes())
    model = model.transform(InferShapes())
    model = model.transform(SpecializeLayers(VERSAL_PART))

    assert len(model.graph.node) == 1
    assert (
        model.graph.node[0].op_type == f"{op_type}_{expected_backend}"
    ), f"Scenario '{scenario}': expected {expected_backend}, got {model.graph.node[0].op_type}"


def make_elementwise_rtl_modelwrapper(op_type, lhs_dtype, rhs_dtype, lhs_shape, rhs_shape, pe):
    """A graph holding one ElementwiseBinary_rtl node; an rhs of another shape
    than lhs is a constant, broadcast to it."""
    model = create_elementwise_model(op_type, lhs_dtype, rhs_dtype, lhs_shape, rhs_shape)
    if lhs_shape != rhs_shape:
        model.set_initializer("in_y", gen_finn_dt_tensor(DataType[rhs_dtype], rhs_shape))
    model = model.transform(InferElementwiseBinaryOperation())
    model = model.transform(MinimizeAccumulatorWidth())
    getCustomOp(model.graph.node[0]).set_nodeattr("PE", pe)
    model = model.transform(SpecializeLayers(VERSAL_PART))
    assert model.graph.node[0].op_type == op_type + "_rtl"
    return model.transform(GiveUniqueNodeNames())


@pytest.mark.fpgadataflow
def test_elementwise_rtl_res_estimate():
    """ElementwiseBinary_rtl estimates a DSP and LUTs per PE (HWCustomOp's
    defaults are 0), and its constant in LUTRAM where Vivado leaves it there."""
    est = []
    for pe in (2, 8):
        model = make_elementwise_rtl_modelwrapper(
            "ElementwiseAdd", "FLOAT32", "FLOAT32", [16, 64], [64], pe
        )
        inst = getCustomOp(model.graph.node[0])
        est.append((inst.dsp_estimation(VERSAL_PART), inst.lut_estimation(VERSAL_PART)))
        assert inst.bram_estimation(VERSAL_PART) == 0
    assert [dsp for dsp, _ in est] == [2, 8]
    assert 0 < est[0][1] < est[1][1]


#: operation, lhs and rhs type, lhs and rhs shape (a constant rhs where they
#: differ), PE; the LUT constants were fitted on the first thirteen, the last
#: five are unseen
ELEMENTWISE_RTL_RES_CASES = {
    "add_ff_const_pe4": ("ElementwiseAdd", "FLOAT32", "FLOAT32", [128, 384], [384], 4),
    "mul_if_const_pe8": ("ElementwiseMul", "INT8", "FLOAT32", [128, 384], [384], 8),
    "add_ff_pe2": ("ElementwiseAdd", "FLOAT32", "FLOAT32", [16, 64], [16, 64], 2),
    "mul_ff_pe16": ("ElementwiseMul", "FLOAT32", "FLOAT32", [16, 64], [16, 64], 16),
    "sub_if_const_pe1": ("ElementwiseSub", "INT16", "FLOAT32", [64, 32], [1, 32], 1),
    "mul_ff_const_pe8": ("ElementwiseMul", "FLOAT32", "FLOAT32", [64, 1024], [1024], 8),
    "add_if_pe4": ("ElementwiseAdd", "INT4", "FLOAT32", [32, 64], [32, 64], 4),
    "sub_ff_replay_pe4": ("ElementwiseSub", "FLOAT32", "FLOAT32", [8, 16, 64], [8, 1, 64], 4),
    "add_ff_const_pe32": ("ElementwiseAdd", "FLOAT32", "FLOAT32", [64, 256], [256], 32),
    "mul_if_const_pe2": ("ElementwiseMul", "INT16", "FLOAT32", [32, 128], [128], 2),
    "add_ff_const_pe2": ("ElementwiseAdd", "FLOAT32", "FLOAT32", [16, 512], [512], 2),
    "sub_if_pe8": ("ElementwiseSub", "INT6", "FLOAT32", [16, 64], [16, 64], 8),
    "add_ff_replay_pe2": ("ElementwiseAdd", "FLOAT32", "FLOAT32", [4, 8, 32], [4, 1, 32], 2),
    "mul_if_const_pe4": ("ElementwiseMul", "INT12", "FLOAT32", [32, 256], [256], 4),
    "add_if_pe2": ("ElementwiseAdd", "UINT5", "FLOAT32", [8, 32], [8, 32], 2),
    "sub_ff_const_pe16": ("ElementwiseSub", "FLOAT32", "FLOAT32", [32, 512], [512], 16),
    "mul_ff_replay_pe8": ("ElementwiseMul", "FLOAT32", "FLOAT32", [4, 16, 64], [4, 1, 64], 8),
    "add_if_pe1": ("ElementwiseAdd", "INT8", "FLOAT32", [16, 32], [16, 32], 1),
}


@pytest.mark.parametrize("name", ELEMENTWISE_RTL_RES_CASES)
@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
def test_elementwise_rtl_res_estimate_against_synthesis(name):
    """The estimates against out-of-context place and route of the layer alone:
    DSPs exact, BRAM within one block or 10 %, URAM exact, LUTs within 30 %, the
    tolerances test_dotprod_res_estimate applies to DotProd."""
    model = make_elementwise_rtl_modelwrapper(*ELEMENTWISE_RTL_RES_CASES[name])
    inst = getCustomOp(model.graph.node[0])
    est = {
        "DSP": inst.dsp_estimation(VERSAL_PART),
        "BRAM_18K": inst.bram_estimation(VERSAL_PART),
        "URAM": inst.uram_estimation(VERSAL_PART),
        "LUT": inst.lut_estimation(VERSAL_PART),
    }
    model = model.transform(PrepareIP(VERSAL_PART, 5))
    model = model.transform(CreateStitchedIP(VERSAL_PART, 5, run_pnr=True))
    ret = parse_ooc_synth_results(model.get_metadata_prop("vivado_stitch_proj"))
    syn = {
        "DSP": ret.get("DSP", 0),
        "BRAM_18K": ret.get("BRAM_18K", 0) + 2 * ret.get("BRAM_36K", 0),
        "URAM": ret.get("URAM", 0),
        "LUT": ret["LUT"],
    }
    assert est["DSP"] == syn["DSP"], (est, syn)
    assert abs(est["BRAM_18K"] - syn["BRAM_18K"]) <= max(1, 0.1 * syn["BRAM_18K"]), (est, syn)
    assert est["URAM"] == syn["URAM"], (est, syn)
    assert abs(est["LUT"] - syn["LUT"]) <= 0.3 * syn["LUT"], (est, syn)

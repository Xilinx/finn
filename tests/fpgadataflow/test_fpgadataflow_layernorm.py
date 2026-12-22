###################################################################################
# Copyright (C) 2025, Advanced Micro Devices, Inc.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Copyright for portions of this file is held by AMD and Microsoft under
# MIT license as part of project Brainsmith.
# All other copyright is held by AMD and is provided under BSD-3-Clause license.
#
###################################################################################

import pytest

import json
import numpy as np
import os
import torch
import torch.nn.functional as F
from onnx import TensorProto, helper
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.general import GiveUniqueNodeNames
from qonnx.transformation.infer_datatypes import InferDataTypes
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.transformation.merge_onnx_models import MergeONNXModels
from qonnx.util.basic import gen_finn_dt_tensor, qonnx_make_model

import finn.builder.build_dataflow as build
import finn.builder.build_dataflow_config as build_cfg
import finn.core.onnx_exec as oxe
import finn.transformation.fpgadataflow.convert_to_hw_layers as to_hw
from finn.analysis.fpgadataflow.exp_cycles_per_layer import exp_cycles_per_layer
from finn.transformation.fpgadataflow.compile_cppsim import CompileCppSim
from finn.transformation.fpgadataflow.create_stitched_ip import CreateStitchedIP
from finn.transformation.fpgadataflow.hlssynth_ip import HLSSynthIP
from finn.transformation.fpgadataflow.minimize_weight_bit_width import (
    MinimizeWeightBitWidth,
)
from finn.transformation.fpgadataflow.prepare_cppsim import PrepareCppSim
from finn.transformation.fpgadataflow.prepare_ip import PrepareIP
from finn.transformation.fpgadataflow.prepare_rtlsim import PrepareRTLSim
from finn.transformation.fpgadataflow.set_exec_mode import SetExecMode
from finn.transformation.fpgadataflow.set_fifo_depths import InsertAndSetFIFODepths
from finn.transformation.fpgadataflow.specialize_layers import SpecializeLayers
from finn.transformation.streamline.extract_norm_scale_bias import ExtractNormScaleBias
from finn.util.basic import make_build_dir
from finn.util.vivado import parse_ooc_synth_results
from finn_test_helpers import assert_midstream_reset, tree_model_test

test_fpga_part = "xcvc1902-vsva2197-2MP-e-S"
target_clk_ns = 5

tree_model_clk_ns = 5.0


def create_layernorm_model(idt, ishape, has_scale, has_bias, epsilon):
    scale_bias_shape = [ishape[-1]]
    inp = helper.make_tensor_value_info("inp", TensorProto.FLOAT, ishape)
    outp = helper.make_tensor_value_info("outp", TensorProto.FLOAT, ishape)
    scale = helper.make_tensor_value_info("scale", TensorProto.FLOAT, scale_bias_shape)
    if has_bias:
        bias = helper.make_tensor_value_info("bias", TensorProto.FLOAT, scale_bias_shape)

    ln_node = helper.make_node(
        "LayerNormalization",
        inputs=["inp", "scale", "bias"] if has_bias else ["inp", "scale"],
        outputs=["outp"],
        name="Layernorm_0",
        epsilon=epsilon,
        axis=-1,
        stash_type=1,
    )

    # Create model
    graph = helper.make_graph(
        nodes=[ln_node],
        name="LayerNorm_graph",
        inputs=[inp, scale, bias] if has_bias else [inp, scale],
        outputs=[outp],
    )
    model = qonnx_make_model(graph, producer_name="LayerNorm_graph")
    model = ModelWrapper(model)

    # Tensor initializers
    if has_scale:
        scale = gen_finn_dt_tensor(DataType["FLOAT32"], scale_bias_shape)
    else:
        scale = np.ones(scale_bias_shape, dtype=np.float32)
    model.set_initializer("scale", scale)

    if has_bias:
        bias = gen_finn_dt_tensor(DataType["FLOAT32"], scale_bias_shape)
        model.set_initializer("bias", bias)

    # Tensor data types
    model.set_tensor_datatype("inp", idt)

    return model


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
@pytest.mark.parametrize("idt", [DataType["FLOAT32"]])
@pytest.mark.parametrize("ishape", [[1, 16, 48], [1, 32]])
@pytest.mark.parametrize("simd", [1, 2])
@pytest.mark.parametrize(
    "sim_style",
    ["node_by_node", "stitched_ip"],
)
def test_fpgadataflow_rtl_layernorm(idt, ishape, simd, sim_style):
    """Test RTL LayerNorm with N/SIMD > 12 (original regime)."""
    model = create_layernorm_model(
        idt, ishape, has_scale=True, has_bias=True, epsilon=9.999999960041972e-13
    )

    # reference calculation
    input = gen_finn_dt_tensor(idt, ishape)
    input_t = {model.graph.input[0].name: input}

    y_ref = oxe.execute_onnx(model, input_t)[model.graph.output[0].name]

    model = model.transform(InferShapes())
    model = model.transform(InferDataTypes())

    model = model.transform(ExtractNormScaleBias())

    model = model.transform(to_hw.InferLayerNorm())
    model = model.transform(to_hw.InferElementwiseBinaryOperation())
    input_t = {model.graph.input[0].name: input}

    y_hw = oxe.execute_onnx(model, input_t)[model.graph.output[0].name]
    assert np.allclose(y_ref, y_hw, rtol=1e-3, atol=2**-4)

    model = model.transform(MinimizeWeightBitWidth())
    model = model.transform(SpecializeLayers(test_fpga_part))
    model = model.transform(GiveUniqueNodeNames())

    assert model.graph.node[0].op_type == "LayerNorm_rtl", "LayerNorm wasn't converted to RTL Layer"

    getCustomOp(model.graph.node[0]).set_nodeattr("SIMD", simd)

    # Execute
    if sim_style == "node_by_node":
        model = model.transform(SetExecMode("rtlsim"))
        model = model.transform(PrepareIP(test_fpga_part, target_clk_ns))
        model = model.transform(HLSSynthIP())
        model = model.transform(PrepareRTLSim())

    elif sim_style == "stitched_ip":
        # Set debug waveform for stitched IP
        model = model.transform(InsertAndSetFIFODepths(test_fpga_part, target_clk_ns))
        model = model.transform(PrepareIP(test_fpga_part, target_clk_ns))
        model = model.transform(HLSSynthIP())
        model = model.transform(CreateStitchedIP(test_fpga_part, target_clk_ns))
        model.set_metadata_prop("exec_mode", "rtlsim")

    input_t = {model.graph.input[0].name: input}

    y_rtl = oxe.execute_onnx(model, input_t)[model.graph.output[0].name]

    assert np.allclose(y_ref, y_rtl, rtol=1e-3, atol=2**-4)

    if sim_style == "node_by_node":
        cycles_rtlsim = getCustomOp(model.graph.node[0]).get_nodeattr("cycles_rtlsim")
        exp_cycles_dict = model.analysis(exp_cycles_per_layer)
        exp_cycles = exp_cycles_dict[model.graph.node[0].name]
        assert np.isclose(exp_cycles, cycles_rtlsim, atol=10)
        assert exp_cycles != 0


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
@pytest.mark.parametrize("idt", [DataType["FLOAT32"]])
@pytest.mark.parametrize(
    "ishape,simd",
    [
        ([1, 4], 4),  # NN=1  -> rsqrt genII1 (3 DSPs)
        ([1, 10], 5),  # NN=2  -> rsqrt genII2 (2 DSPs)
        ([1, 18], 6),  # NN=3  -> rsqrt genInterleave
        ([1, 42], 7),  # NN=6  -> rsqrt genInterleave
        ([1, 64], 8),  # NN=8  -> rsqrt genInterleave
        ([1, 81], 9),  # NN=9  -> rsqrt genOverlapped
        ([1, 100], 10),  # NN=10 -> rsqrt genOverlapped
        ([1, 44], 4),  # NN=11 -> rsqrt genOverlapped
    ],
)
def test_fpgadataflow_rtl_layernorm_low_simd_ratio(idt, ishape, simd):
    """Test RTL LayerNorm with N/SIMD <= 12, exercising the new rsqrt strategies."""
    model = create_layernorm_model(
        idt, ishape, has_scale=True, has_bias=True, epsilon=9.999999960041972e-13
    )

    # reference calculation
    input = gen_finn_dt_tensor(idt, ishape)
    input_t = {model.graph.input[0].name: input}

    y_ref = oxe.execute_onnx(model, input_t)[model.graph.output[0].name]

    model = model.transform(InferShapes())
    model = model.transform(InferDataTypes())

    model = model.transform(ExtractNormScaleBias())

    model = model.transform(to_hw.InferLayerNorm())
    model = model.transform(to_hw.InferElementwiseBinaryOperation())
    input_t = {model.graph.input[0].name: input}

    y_hw = oxe.execute_onnx(model, input_t)[model.graph.output[0].name]
    assert np.allclose(y_ref, y_hw, rtol=1e-3, atol=2**-4)

    model = model.transform(SpecializeLayers(test_fpga_part))
    model = model.transform(GiveUniqueNodeNames())

    assert model.graph.node[0].op_type == "LayerNorm_rtl", "LayerNorm wasn't converted to RTL Layer"

    getCustomOp(model.graph.node[0]).set_nodeattr("SIMD", simd)

    # Execute node-by-node RTL simulation
    model = model.transform(SetExecMode("rtlsim"))
    model = model.transform(PrepareIP(test_fpga_part, target_clk_ns))
    model = model.transform(HLSSynthIP())
    model = model.transform(PrepareRTLSim())

    input_t = {model.graph.input[0].name: input}

    y_rtl = oxe.execute_onnx(model, input_t)[model.graph.output[0].name]

    assert np.allclose(y_ref, y_rtl, rtol=1e-3, atol=2**-4)


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
@pytest.mark.parametrize("idt", [DataType["FLOAT32"], DataType["INT8"]])
@pytest.mark.parametrize("ishape", [[1, 16, 48], [1, 32]])
@pytest.mark.parametrize("simd", [1, 2])
@pytest.mark.parametrize(
    "sim_style",
    ["cppsim", "node_by_node", "stitched_ip"],
)
def test_fpgadataflow_hls_layernorm(idt, ishape, simd, sim_style):
    model = create_layernorm_model(
        idt, ishape, has_scale=True, has_bias=True, epsilon=9.999999960041972e-13
    )

    # reference calculation
    input = gen_finn_dt_tensor(idt, ishape)
    input_t = {model.graph.input[0].name: input}

    y_ref = oxe.execute_onnx(model, input_t)[model.graph.output[0].name]

    model = model.transform(InferShapes())
    model = model.transform(InferDataTypes())

    model = model.transform(ExtractNormScaleBias())

    model = model.transform(to_hw.InferLayerNorm())
    model = model.transform(to_hw.InferElementwiseBinaryOperation())
    input_t = {model.graph.input[0].name: input}

    y_hw = oxe.execute_onnx(model, input_t)[model.graph.output[0].name]
    assert np.allclose(y_ref, y_hw, rtol=1e-3, atol=2**-4)

    getCustomOp(model.graph.node[0]).set_nodeattr("preferred_impl_style", "hls")
    model = model.transform(MinimizeWeightBitWidth())
    model = model.transform(SpecializeLayers(test_fpga_part))
    model = model.transform(GiveUniqueNodeNames())

    assert model.graph.node[0].op_type == "LayerNorm_hls", "LayerNorm wasn't converted to HLS Layer"

    getCustomOp(model.graph.node[0]).set_nodeattr("SIMD", simd)

    # Execute
    if sim_style == "cppsim":
        model = model.transform(SetExecMode("cppsim"))
        model = model.transform(PrepareCppSim())
        model = model.transform(CompileCppSim())
    elif sim_style == "node_by_node":
        model = model.transform(SetExecMode("rtlsim"))
        model = model.transform(PrepareIP(test_fpga_part, target_clk_ns))
        model = model.transform(HLSSynthIP())
        model = model.transform(PrepareRTLSim())
    elif sim_style == "stitched_ip":
        model = model.transform(InsertAndSetFIFODepths(test_fpga_part, target_clk_ns))
        model = model.transform(PrepareIP(test_fpga_part, target_clk_ns))
        model = model.transform(HLSSynthIP())
        model = model.transform(CreateStitchedIP(test_fpga_part, target_clk_ns))
        model.set_metadata_prop("exec_mode", "rtlsim")

    input_t = {model.graph.input[0].name: input}

    y_rtl = oxe.execute_onnx(model, input_t)[model.graph.output[0].name]

    assert np.allclose(y_ref, y_rtl, rtol=1e-3, atol=2**-4)
    if sim_style == "node_by_node":
        assert_midstream_reset(model, "LayerNorm_hls", input_t, y_rtl)


@pytest.mark.transform
@pytest.mark.parametrize("idt", [DataType["FLOAT32"]])
@pytest.mark.parametrize("ishape", [[1, 16, 48], [1, 32]])
@pytest.mark.parametrize("has_scale", [True, False])
@pytest.mark.parametrize("has_bias", [True, False])
def test_extract_norm_scale_bias(idt, ishape, has_scale, has_bias):
    epsilon = 9.999999960041972e-13
    model1 = create_layernorm_model(idt, ishape, has_scale, has_bias, epsilon)
    model2 = create_layernorm_model(idt, ishape, has_scale, has_bias, epsilon)
    model3 = create_layernorm_model(idt, ishape, has_scale, has_bias, epsilon)

    model = model1.transform(MergeONNXModels(model2))
    model = model.transform(MergeONNXModels(model3))

    assert len(model.get_nodes_by_op_type("LayerNormalization")) == 3

    # reference calculation
    input = gen_finn_dt_tensor(DataType["FLOAT32"], ishape)
    input_t = {model.graph.input[0].name: input}

    y_ref = oxe.execute_onnx(model, input_t)[model.graph.output[0].name]

    model = model.transform(InferShapes())
    model = model.transform(InferDataTypes())

    model = model.transform(ExtractNormScaleBias())

    assert len(model.get_nodes_by_op_type("LayerNormalization")) == 3
    if has_bias:
        assert len(model.get_nodes_by_op_type("Add")) == 3
    if has_scale:
        assert len(model.get_nodes_by_op_type("Mul")) == 3

    input_t = {model.graph.input[0].name: input}

    y_out = oxe.execute_onnx(model, input_t)[model.graph.output[0].name]
    # Scale and bias inside LayerNormalization round differently from a separate Mul
    # and Add (onnxruntime 1.30 and later), so the results agree to float32 precision.
    assert np.allclose(y_ref, y_out, rtol=1e-6, atol=1e-6)


def create_mul_layernorm_model(idt, ishape, mul_param_shape):
    """
    Create a model: INT8 input -> Mul (FLOAT32 param) -> LayerNorm (scale, bias).

    This model triggers the HLS+RTL DSP conflict when specialized:
    - Mul with INT8 input and FLOAT32 param -> ElementwiseMul_hls (uses DSP for multiplication)
    - LayerNorm with FLOAT32 -> LayerNorm_rtl (uses DSPFP32)
    """
    inp = helper.make_tensor_value_info("inp", TensorProto.FLOAT, ishape)
    outp = helper.make_tensor_value_info("outp", TensorProto.FLOAT, ishape)
    mul_param = helper.make_tensor_value_info("mul_param", TensorProto.FLOAT, mul_param_shape)
    scale = helper.make_tensor_value_info("scale", TensorProto.FLOAT, [ishape[-1]])
    bias = helper.make_tensor_value_info("bias", TensorProto.FLOAT, [ishape[-1]])

    # Mul node: INT8 input * FLOAT32 param -> FLOAT32 output
    mul_node = helper.make_node(
        "Mul",
        inputs=["inp", "mul_param"],
        outputs=["mul_out"],
        name="Mul_0",
    )

    # LayerNorm node with scale and bias
    ln_node = helper.make_node(
        "LayerNormalization",
        inputs=["mul_out", "scale", "bias"],
        outputs=["outp"],
        name="LayerNorm_0",
        epsilon=1e-5,
        axis=-1,
        stash_type=1,
    )

    # Intermediate value info
    mul_out_vi = helper.make_tensor_value_info("mul_out", TensorProto.FLOAT, ishape)

    graph = helper.make_graph(
        nodes=[mul_node, ln_node],
        name="mul_layernorm_graph",
        inputs=[inp, mul_param, scale, bias],
        outputs=[outp],
        value_info=[mul_out_vi],
    )
    model = qonnx_make_model(graph, producer_name="mul_layernorm_test")
    model = ModelWrapper(model)

    # Set initializers
    mul_param_data = gen_finn_dt_tensor(DataType["FLOAT32"], mul_param_shape)
    scale_data = gen_finn_dt_tensor(DataType["FLOAT32"], [ishape[-1]])
    bias_data = gen_finn_dt_tensor(DataType["FLOAT32"], [ishape[-1]])

    model.set_initializer("mul_param", mul_param_data)
    model.set_initializer("scale", scale_data)
    model.set_initializer("bias", bias_data)

    # Set tensor datatypes
    model.set_tensor_datatype("inp", idt)
    model.set_tensor_datatype("mul_param", DataType["FLOAT32"])
    model.set_tensor_datatype("mul_out", DataType["FLOAT32"])
    model.set_tensor_datatype("scale", DataType["FLOAT32"])
    model.set_tensor_datatype("bias", DataType["FLOAT32"])
    model.set_tensor_datatype("outp", DataType["FLOAT32"])

    return model


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
def test_hls_rtl_dsp_conflict_detection():
    """
    Test that HLS+RTL DSP conflict is detected and verification is skipped.

    This test creates a model with:
    - INT8 input -> Mul (FLOAT32 param) -> ElementwiseMul_hls (uses DSP)
    - LayerNorm with scale/bias -> LayerNorm_rtl (uses DSPFP32)

    When running stitched_ip_rtlsim verification, the DSP conflict should be
    detected and verification skipped with a warning. The hardware is correct,
    only xsim simulation produces incorrect results due to DSP initialization
    conflicts.
    """
    ishape = [1, 32]
    mul_param_shape = [ishape[-1]]
    idt = DataType["INT8"]

    # Create model and prepare for build
    model = create_mul_layernorm_model(idt, ishape, mul_param_shape)

    # Generate reference input/output
    input_data = gen_finn_dt_tensor(idt, ishape)
    input_t = {"inp": input_data}
    y_ref = oxe.execute_onnx(model, input_t)["outp"]

    # Apply minimal transformations - build flow handles the rest
    model = model.transform(InferShapes())
    model = model.transform(InferDataTypes())
    model = model.transform(ExtractNormScaleBias())

    # Setup build directory
    tmp_output_dir = make_build_dir("build_dsp_conflict_test_")

    np.save(tmp_output_dir + "/input.npy", input_data)
    np.save(tmp_output_dir + "/expected_output.npy", y_ref)
    model.save(tmp_output_dir + "/model.onnx")

    # Create specialize_layers config to force the first Mul to use HLS implementation.
    # This future-proofs the test for when RTL gets int+float->float support.
    specialize_config = {
        "Defaults": {},
        "ElementwiseMul_0": {"preferred_impl_style": "hls"},
    }
    specialize_config_file = tmp_output_dir + "/specialize_layers_config.json"
    with open(specialize_config_file, "w") as f:
        json.dump(specialize_config, f)

    # Build steps using phases
    steps = [
        "phase_convert_to_hardware",  # Includes convert_to_hw, partition, specialize, loop_rolling
        "phase_optimize_hardware",  # Includes target_fps, folding, bit_width, reports
        "phase_build_hardware",  # Includes codegen, ipgen, FIFO depths
        "step_create_stitched_ip",  # Fine-grained (just stitched IP)
    ]

    # Request verification steps that will trigger DSP conflict detection
    verif_steps = [
        "folded_hls_cppsim",
        "node_by_node_rtlsim",
        "stitched_ip_rtlsim",
    ]

    cfg = build_cfg.DataflowBuildConfig(
        output_dir=tmp_output_dir,
        enable_build_pdb_debug=False,
        steps=steps,
        target_fps=1000,
        synth_clk_period_ns=target_clk_ns,
        board="VCK190",
        specialize_layers_config_file=specialize_config_file,
        verify_steps=verif_steps,
        verify_input_npy=tmp_output_dir + "/input.npy",
        verify_expected_output_npy=tmp_output_dir + "/expected_output.npy",
        generate_outputs=[
            build_cfg.DataflowOutputType.ESTIMATE_REPORTS,
            build_cfg.DataflowOutputType.STITCHED_IP,
        ],
    )

    build.build_dataflow_cfg(tmp_output_dir + "/model.onnx", cfg)

    # Check that DSP conflict warning was issued. The build routes Python
    # warnings into its log (finn.util.build_log), so a warnings recorder
    # around the build would never see them.
    assert "HLS+RTL DSP CONFLICT DETECTED" in build_log_text(
        tmp_output_dir
    ), "Expected DSP conflict warning in build_dataflow.log"

    # Verify cppsim still passed (not affected by DSP conflict)
    verif_dir = tmp_output_dir + "/verification_output"

    # Check that the warning log file was created in the verification folder
    stitched_conflict_file = os.path.join(verif_dir, "stitched_ip_rtlsim_SKIPPED_DSP_CONFLICT.txt")
    assert os.path.isfile(
        stitched_conflict_file
    ), f"Expected DSP conflict log file at {stitched_conflict_file}"
    cppsim_success = os.path.join(verif_dir, "verify_folded_hls_cppsim_0_SUCCESS.npy")
    assert os.path.isfile(
        cppsim_success
    ), f"cppsim verification should have passed - check {verif_dir}"

    # Verify node_by_node_rtlsim passed (not affected by DSP conflict for non-MLO)
    rtlsim_success = os.path.join(verif_dir, "verify_node_by_node_rtlsim_0_SUCCESS.npy")
    assert os.path.isfile(
        rtlsim_success
    ), f"node_by_node_rtlsim verification should have passed - check {verif_dir}"

    # Verify that stitched_ip_rtlsim was skipped (no SUCCESS file)
    stitched_success = os.path.join(verif_dir, "verify_stitched_ip_rtlsim_0_SUCCESS.npy")
    assert not os.path.isfile(
        stitched_success
    ), "stitched_ip_rtlsim should have been skipped due to DSP conflict"


def build_log_text(output_dir):
    """The build's log, where build_dataflow_cfg routes Python warnings."""
    with open(os.path.join(output_dir, "build_dataflow.log")) as f:
        return f.read()


def create_layernorm_threshold_mul_model(ishape):
    """
    Create a model: LayerNorm -> MultiThreshold -> Mul (INT param).

    This model has both RTL DSP ops (LayerNorm_rtl) and HLS Elementwise ops,
    but the HLS Elementwise uses integer datatypes (after quantization via
    MultiThreshold), so it should NOT trigger the DSP conflict detection.
    """
    num_channels = ishape[-1]

    inp = helper.make_tensor_value_info("inp", TensorProto.FLOAT, ishape)
    outp = helper.make_tensor_value_info("outp", TensorProto.FLOAT, ishape)
    scale = helper.make_tensor_value_info("scale", TensorProto.FLOAT, [num_channels])
    bias = helper.make_tensor_value_info("bias", TensorProto.FLOAT, [num_channels])
    thresh = helper.make_tensor_value_info("thresh", TensorProto.FLOAT, [num_channels, 255])
    mul_param = helper.make_tensor_value_info("mul_param", TensorProto.FLOAT, [num_channels])

    # LayerNorm (will become LayerNorm_rtl)
    ln_node = helper.make_node(
        "LayerNormalization",
        inputs=["inp", "scale", "bias"],
        outputs=["ln_out"],
        name="LayerNorm_0",
        epsilon=1e-5,
        axis=-1,
        stash_type=1,
    )

    # MultiThreshold to quantize to INT8
    mt_node = helper.make_node(
        "MultiThreshold",
        inputs=["ln_out", "thresh"],
        outputs=["mt_out"],
        domain="qonnx.custom_op.general",
        out_dtype="INT8",
        out_bias=-128.0,
        out_scale=1.0,
        data_layout="NC",
    )

    # Mul with integer parameter (INT8 * INT8 -> INT16)
    # After MultiThreshold, input is INT8, param will be INT8
    mul_node = helper.make_node(
        "Mul",
        inputs=["mt_out", "mul_param"],
        outputs=["outp"],
        name="Mul_int",
    )

    # Intermediate value infos
    ln_out_vi = helper.make_tensor_value_info("ln_out", TensorProto.FLOAT, ishape)
    mt_out_vi = helper.make_tensor_value_info("mt_out", TensorProto.FLOAT, ishape)

    graph = helper.make_graph(
        nodes=[ln_node, mt_node, mul_node],
        name="ln_thresh_mul_graph",
        inputs=[inp, scale, bias, thresh, mul_param],
        outputs=[outp],
        value_info=[ln_out_vi, mt_out_vi],
    )
    model = qonnx_make_model(graph, producer_name="ln_thresh_mul_test")
    model = ModelWrapper(model)

    # Set initializers
    scale_data = np.ones(num_channels, dtype=np.float32)
    bias_data = np.zeros(num_channels, dtype=np.float32)
    # Create thresholds for 256 levels (INT8 range)
    thresh_data = np.zeros((num_channels, 255), dtype=np.float32)
    for ch in range(num_channels):
        thresh_data[ch, :] = np.linspace(-10.0, 10.0, 255)
    # Integer mul param (small integers)
    mul_param_data = np.ones(num_channels, dtype=np.float32) * 2.0

    model.set_initializer("scale", scale_data)
    model.set_initializer("bias", bias_data)
    model.set_initializer("thresh", thresh_data)
    model.set_initializer("mul_param", mul_param_data)

    # Set tensor datatypes
    model.set_tensor_datatype("inp", DataType["FLOAT32"])
    model.set_tensor_datatype("ln_out", DataType["FLOAT32"])
    model.set_tensor_datatype("mt_out", DataType["INT8"])
    model.set_tensor_datatype("mul_param", DataType["INT8"])
    model.set_tensor_datatype("outp", DataType["INT16"])
    model.set_tensor_datatype("scale", DataType["FLOAT32"])
    model.set_tensor_datatype("bias", DataType["FLOAT32"])
    model.set_tensor_datatype("thresh", DataType["FLOAT32"])

    return model


@pytest.mark.slow
@pytest.mark.vivado
@pytest.mark.fpgadataflow
def test_integer_hls_elementwise_no_dsp_conflict():
    """
    Test that integer-only HLS Elementwise ops do NOT trigger DSP conflict detection.

    This test creates a model with:
    - LayerNorm -> LayerNorm_rtl (uses DSPFP32)
    - MultiThreshold -> quantizes to INT8
    - Mul (INT8 * INT8) -> ElementwiseMul_hls (integer, no DSP conflict)

    The model has HLS Elementwise ops AND RTL DSP ops, but since the HLS
    Elementwise uses integer datatypes (not floating-point), NO DSP conflict
    should be detected and stitched_ip_rtlsim should run successfully.
    """
    ishape = [1, 32]

    # Create model and prepare for build
    model = create_layernorm_threshold_mul_model(ishape)

    # Generate reference input/output
    input_data = gen_finn_dt_tensor(DataType["FLOAT32"], ishape)
    input_t = {"inp": input_data}
    y_ref = oxe.execute_onnx(model, input_t)["outp"]

    # Apply minimal transformations - build flow handles the rest
    model = model.transform(InferShapes())
    model = model.transform(InferDataTypes())
    model = model.transform(ExtractNormScaleBias())

    # Setup build directory
    tmp_output_dir = make_build_dir("build_int_elementwise_test_")

    np.save(tmp_output_dir + "/input.npy", input_data)
    np.save(tmp_output_dir + "/expected_output.npy", y_ref)
    model.save(tmp_output_dir + "/model.onnx")

    # Create specialize_layers_config to force HLS for ElementwiseMul
    # This ensures we test HLS elementwise + RTL DSP coexistence
    specialize_config = {
        "Defaults": {},
        "ElementwiseMul_0": {"preferred_impl_style": "hls"},
    }
    specialize_config_path = tmp_output_dir + "/specialize_layers_config.json"
    with open(specialize_config_path, "w") as f:
        json.dump(specialize_config, f)

    # Build steps - includes conversion to HW layers and specialization
    steps = [
        "phase_convert_to_hardware",  # Includes convert_to_hw, partition, specialize, loop_rolling
        "phase_optimize_hardware",  # Includes target_fps, folding, bit_width, reports
        "phase_build_hardware",  # Includes codegen, ipgen, FIFO depths
        "step_create_stitched_ip",  # Fine-grained (just stitched IP)
    ]

    # Request verification steps - stitched_ip_rtlsim should NOT be skipped
    verif_steps = [
        "folded_hls_cppsim",
        "stitched_ip_rtlsim",
    ]

    cfg = build_cfg.DataflowBuildConfig(
        output_dir=tmp_output_dir,
        enable_build_pdb_debug=False,
        steps=steps,
        target_fps=1000,
        synth_clk_period_ns=target_clk_ns,
        board="VCK190",
        specialize_layers_config_file=specialize_config_path,
        verify_steps=verif_steps,
        verify_input_npy=tmp_output_dir + "/input.npy",
        verify_expected_output_npy=tmp_output_dir + "/expected_output.npy",
        generate_outputs=[
            build_cfg.DataflowOutputType.ESTIMATE_REPORTS,
            build_cfg.DataflowOutputType.STITCHED_IP,
        ],
    )

    build.build_dataflow_cfg(tmp_output_dir + "/model.onnx", cfg)

    # Check that layers were specialized as expected:
    intermediate_model_path = tmp_output_dir + "/intermediate_models/step_specialize_layers.onnx"
    assert os.path.isfile(
        intermediate_model_path
    ), f"Intermediate model not found at {intermediate_model_path}"
    specialized_model = ModelWrapper(intermediate_model_path)
    op_types = [n.op_type for n in specialized_model.graph.node]

    # Check LayerNorm is RTL
    ln_rtl_nodes = specialized_model.get_nodes_by_op_type("LayerNorm_rtl")
    assert (
        len(ln_rtl_nodes) == 1
    ), f"Expected exactly 1 LayerNorm_rtl, found {len(ln_rtl_nodes)}. Op types: {op_types}"

    # Check Thresholding is RTL
    thr_rtl_nodes = specialized_model.get_nodes_by_op_type("Thresholding_rtl")
    assert (
        len(thr_rtl_nodes) == 1
    ), f"Expected exactly 1 Thresholding_rtl, found {len(thr_rtl_nodes)}. Op types: {op_types}"

    # Check ElementwiseMul is HLS
    mul_hls_nodes = specialized_model.get_nodes_by_op_type("ElementwiseMul_hls")
    assert (
        len(mul_hls_nodes) == 1
    ), f"Expected exactly 1 ElementwiseMul_hls, found {len(mul_hls_nodes)}. Op types: {op_types}"

    # Check that NO DSP conflict warning was issued (see build_log_text)
    assert "HLS+RTL DSP CONFLICT DETECTED" not in build_log_text(
        tmp_output_dir
    ), "No DSP conflict warning should be issued for integer HLS Elementwise."

    # Verify that stitched_ip_rtlsim ran successfully (was NOT skipped)
    verif_dir = tmp_output_dir + "/verification_output"
    stitched_success = os.path.join(verif_dir, "verify_stitched_ip_rtlsim_0_SUCCESS.npy")
    assert os.path.isfile(
        stitched_success
    ), f"stitched_ip_rtlsim should have run (not skipped) and passed - check {verif_dir}"

    # Verify no conflict log file was created
    stitched_conflict_file = os.path.join(verif_dir, "stitched_ip_rtlsim_SKIPPED_DSP_CONFLICT.txt")
    assert not os.path.isfile(
        stitched_conflict_file
    ), f"No DSP conflict log file should exist at {stitched_conflict_file}"


def make_layernorm_modelwrapper(
    ishape, simd, idt, impl_style, epsilon=9.999999960041972e-13, rsqrt_refinements=1
):
    """A graph holding one LayerNorm node, scale and bias already extracted."""
    inp = helper.make_tensor_value_info("inp", TensorProto.FLOAT, list(ishape))
    outp = helper.make_tensor_value_info("outp", TensorProto.FLOAT, list(ishape))
    node = helper.make_node(
        "LayerNorm",
        ["inp"],
        ["outp"],
        domain="finn.custom_op.fpgadataflow",
        backend="fpgadataflow",
        SIMD=simd,
        ifm_dim=list(ishape),
        epsilon=epsilon,
        numRsqrtRefinements=rsqrt_refinements,
        inputDataType=idt.name,
        outputDataType="FLOAT32",
        preferred_impl_style=impl_style,
    )
    graph = helper.make_graph(nodes=[node], name="layernorm_graph", inputs=[inp], outputs=[outp])
    model = ModelWrapper(qonnx_make_model(graph, producer_name="layernorm-model"))
    model.set_tensor_datatype("inp", idt)
    model.set_tensor_datatype("outp", DataType["FLOAT32"])
    return model


@pytest.mark.parametrize(
    "config",
    [
        # HLS, integer input, one vector at least as long as the rsqrt path
        ([1, 16, 64], 1, "INT8", "hls", "xczu7ev-ffvc1156-2-e", 1),
        ([1, 16, 96], 2, "INT8", "hls", "xczu7ev-ffvc1156-2-e", 1),
        ([1, 16, 40], 1, "INT8", "hls", "xczu7ev-ffvc1156-2-e", 1),
        # RTL, which is II=1 by construction at any folding and rsqrt refinement
        ([1, 16, 64], 1, "FLOAT32", "rtl", "xcvc1902-vsva2197-2MP-e-S", 1),
        ([1, 16, 48], 2, "FLOAT32", "rtl", "xcvc1902-vsva2197-2MP-e-S", 1),
        ([1, 16, 64], 8, "FLOAT32", "rtl", "xcvc1902-vsva2197-2MP-e-S", 1),
        ([1, 16, 64], 1, "FLOAT32", "rtl", "xcvc1902-vsva2197-2MP-e-S", 2),
        ([1, 16, 48], 2, "FLOAT32", "rtl", "xcvc1902-vsva2197-2MP-e-S", 2),
        ([1, 16, 64], 8, "FLOAT32", "rtl", "xcvc1902-vsva2197-2MP-e-S", 2),
    ],
)
@pytest.mark.fpgadataflow
@pytest.mark.slow
@pytest.mark.vivado
@pytest.mark.node_tree_modeling
def test_fpgadataflow_analytical_characterization_layernorm(config):
    ishape, simd, idt, impl_style, part, rsqrt_refinements = config

    model = make_layernorm_modelwrapper(
        ishape, simd, DataType[idt], impl_style, rsqrt_refinements=rsqrt_refinements
    )
    model = model.transform(SpecializeLayers(part))
    model = model.transform(GiveUniqueNodeNames())
    assert model.graph.node[0].op_type == "LayerNorm_" + impl_style

    node_details = ("LayerNorm", config)

    # Both rows are one solid run at one beat per cycle, so nothing can drift and
    # the volume budget is a floor rather than a fraction. The length budget
    # covers the pipeline fill, which the period leaves out on purpose: it is a
    # one-off cost the reference's period carries a share of, and folding it in
    # would put a hole in a row that has none. A second rsqrt refinement lengthens
    # that fill by the 12 cycles of its DSP passes.
    max_allowed_volume_frac = 0.0
    volume_const = 2
    max_allowed_length_frac = 0.04
    length_const = 20 + 12 * (rsqrt_refinements - 1)

    assert tree_model_test(
        model,
        node_details,
        part,
        tree_model_clk_ns,
        max_allowed_volume_frac,
        max_allowed_length_frac,
        volume_const,
        length_const,
    ), "characterized TAV does not match RTLsim'd one!"


def gen_layernorm_rows(ishape, offset):
    """FLOAT32 rows of normal samples, each scaled by its own power of ten from
    1e-15 to 1e15 and shifted by up to ``offset`` standard deviations: a wide
    dynamic range of variances, down to 1e-30."""
    rng = np.random.default_rng(42)
    rows = int(np.prod(ishape[:-1]))
    scale = 10.0 ** rng.uniform(-15, 15, size=(rows, 1))
    shift = offset * rng.uniform(-1, 1, size=(rows, 1))
    x = (rng.standard_normal((rows, ishape[-1])) + shift) * scale
    return x.astype(np.float32).reshape(ishape)


# rsqrt refinements
@pytest.mark.parametrize("rsqrt_refinements", [1, 2])
# N/SIMD, the interval of the rsqrt computation selecting its structure
@pytest.mark.parametrize("nn", [1, 2, 3, 5, 6, 8, 9, 12, 20, 21, 24])
# SIMD
@pytest.mark.parametrize("simd", [2, 4])
@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
def test_fpgadataflow_rtl_layernorm_rsqrt_refinements(rsqrt_refinements, nn, simd):
    """Accuracy and cycles of the RTL LayerNorm by rsqrt refinements.

    N/SIMD covers every rsqrtf structure of both settings: the unrolled DSP chain
    (1), chained rings (2; 3-5 with two refinements), the single ring (3-8; 6-20),
    the overlapped (9-11; 21-23) and the exclusive single DSP (12; 24).

    The error is measured against the exact LayerNorm and relative to
    ``max(|y|, 1)``: relative where the output is at least the unit standard
    deviation of the normalized row, absolute below. A plain relative error is not
    bounded by the rsqrt for outputs close to zero as an fp32 ``x - mean`` is off
    by up to an ulp of ``x``. With rows shifted by at most 3 standard deviations,
    the other fp32 operations contribute less than 1e-6 to this error (float32
    emulation of the datapath). The rsqrt alone has a maximum relative error of
    1.75e-3 with one and of 4.7e-6 with two refinements. The RTL LayerNorm does
    not add epsilon, which is thus 0 in the reference for rows of low variance.
    """
    ishape = [1, 64, nn * simd]
    model = make_layernorm_modelwrapper(
        ishape, simd, DataType["FLOAT32"], "rtl", epsilon=0.0, rsqrt_refinements=rsqrt_refinements
    )
    x = gen_layernorm_rows(ishape, offset=3.0)
    input_dict = {"inp": x}
    # The RTL LayerNorm deliberately omits epsilon: its approximate rsqrt has no
    # division by zero to guard against. The reference therefore uses eps=0.
    y_expected = F.layer_norm(torch.from_numpy(x.astype(np.float64)), [ishape[-1]], eps=0.0)
    y_expected = y_expected.numpy()

    model = model.transform(SpecializeLayers(test_fpga_part))
    model = model.transform(GiveUniqueNodeNames())
    assert model.graph.node[0].op_type == "LayerNorm_rtl"
    model = model.transform(SetExecMode("rtlsim"))
    model = model.transform(PrepareIP(test_fpga_part, target_clk_ns))
    model = model.transform(HLSSynthIP())
    model = model.transform(PrepareRTLSim())
    y_produced = oxe.execute_onnx(model, input_dict)["outp"]

    err = np.abs(y_produced - y_expected) / np.maximum(np.abs(y_expected), 1.0)
    bound = {1: 2e-3, 2: 1e-5}[rsqrt_refinements]
    big = np.abs(y_expected) >= 1.0
    gain = np.mean(y_produced[big] / y_expected[big] - 1.0)
    print(f"max error {err.max():.3e}, mean gain error {gain:.3e}")
    assert err.max() <= bound, f"max error {err.max():.3e} exceeds {bound:.0e}"

    node = model.graph.node[0]
    cycles_rtlsim = getCustomOp(node).get_nodeattr("cycles_rtlsim")
    exp_cycles = model.analysis(exp_cycles_per_layer)[node.name]
    assert np.isclose(exp_cycles, cycles_rtlsim, atol=10)


# configuration (N/SIMD selecting the rsqrtf structure, SIMD, rsqrt refinements) with
# the DSPFP32 count of its out-of-context synthesis for xcvc1902-vsva2197-2MP-e-S,
# one table rather than an axis per parameter as every row pins a measured count
@pytest.mark.parametrize(
    "nn,simd,rsqrt_refinements,dsps",
    [
        (1, 4, 1, 23),
        (1, 4, 2, 26),
        (2, 5, 1, 27),
        (2, 5, 2, 28),
        (3, 6, 1, 31),
        (3, 6, 2, 32),
        (5, 8, 2, 42),
        (6, 7, 1, 36),
        (6, 7, 2, 36),
        (21, 4, 2, 21),
        (24, 4, 1, 21),
        (24, 4, 2, 21),
        (48, 1, 2, 6),
        (32, 2, 2, 11),
    ],
)
@pytest.mark.fpgadataflow
def test_fpgadataflow_rtl_layernorm_dsp_estimation(nn, simd, rsqrt_refinements, dsps):
    """The DSP estimate of LayerNorm_rtl matches synthesis."""
    ishape = [1, 4, nn * simd]
    model = make_layernorm_modelwrapper(
        ishape, simd, DataType["FLOAT32"], "rtl", rsqrt_refinements=rsqrt_refinements
    )
    model = model.transform(SpecializeLayers(test_fpga_part))
    assert getCustomOp(model.graph.node[0]).dsp_estimation(test_fpga_part) == dsps


@pytest.mark.fpgadataflow
def test_fpgadataflow_rtl_layernorm_lut_estimate():
    """LayerNorm_rtl estimates the LUTs of its queues, more for a higher SIMD,
    and BRAM once its value bypasses are deep (HWCustomOp's defaults are 0)."""
    est = []
    for n, simd in [(64, 1), (64, 4), (1024, 1)]:
        model = make_layernorm_modelwrapper([1, 4, n], simd, DataType["FLOAT32"], "rtl")
        inst = getCustomOp(model.transform(SpecializeLayers(test_fpga_part)).graph.node[0])
        est.append((inst.lut_estimation(test_fpga_part), inst.bram_estimation(test_fpga_part)))
    assert 0 < est[0][0] < est[1][0]
    assert est[0][1] == 0 < est[2][1]


#: N, SIMD, rsqrt refinements; the estimate was checked on the first six (it
#: has no fitted constant beyond the output queues' SRL packing), the last four
#: are unseen
LAYERNORM_RES_CASES = {
    "64_1_1": (64, 1, 1),
    "64_4_1": (64, 4, 1),
    "384_8_1": (384, 8, 1),
    "128_2_2": (128, 2, 2),
    "768_16_2": (768, 16, 2),
    "1024_1_1": (1024, 1, 1),
    "256_4_1": (256, 4, 1),
    "512_8_2": (512, 8, 2),
    "96_3_1": (96, 3, 1),
    "2048_2_1": (2048, 2, 1),
}


@pytest.mark.parametrize("name", LAYERNORM_RES_CASES)
@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
def test_fpgadataflow_rtl_layernorm_res_estimate_against_synthesis(name):
    """The estimates against out-of-context place and route of the layer alone:
    DSPs exact, BRAM within one block or 10 %, URAM exact, LUTs within 30 %, the
    tolerances test_dotprod_res_estimate applies to DotProd."""
    n, simd, refinements = LAYERNORM_RES_CASES[name]
    model = make_layernorm_modelwrapper(
        [1, 4, n], simd, DataType["FLOAT32"], "rtl", rsqrt_refinements=refinements
    )
    model = model.transform(SpecializeLayers(test_fpga_part))
    model = model.transform(GiveUniqueNodeNames())
    inst = getCustomOp(model.graph.node[0])
    est = {
        "DSP": inst.dsp_estimation(test_fpga_part),
        "BRAM_18K": inst.bram_estimation(test_fpga_part),
        "URAM": inst.uram_estimation(test_fpga_part),
        "LUT": inst.lut_estimation(test_fpga_part),
    }
    model = model.transform(PrepareIP(test_fpga_part, target_clk_ns))
    model = model.transform(CreateStitchedIP(test_fpga_part, target_clk_ns, run_pnr=True))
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

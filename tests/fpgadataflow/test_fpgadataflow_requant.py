# Copyright (C) 2026, Advanced Micro Devices, Inc.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Test cases for InferRequantLayer transformation which converts MultiThreshold
or Quant nodes to Requant nodes.

The requant operation computes output as:
    clip(round(x * scale + bias), min, max)
instead of comparing against multiple thresholds.
"""

import pytest

import numpy as np
import onnx.parser as oprs
import os
import shutil
import subprocess
import torch
from brevitas.core.scaling import ScalingImplType
from brevitas.export import export_qonnx
from brevitas.nn import QuantIdentity, QuantReLU
from onnx import TensorProto, helper
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.extract_quant_scale_zeropt import ExtractQuantScaleZeroPt
from qonnx.transformation.general import (
    ConvertDivToMul,
    ConvertSubToAdd,
    GiveUniqueNodeNames,
)
from qonnx.transformation.infer_data_layouts import InferDataLayouts
from qonnx.transformation.infer_datatypes import InferDataTypes
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.util.basic import gen_finn_dt_tensor, qonnx_make_model
from qonnx.util.cleanup import cleanup as qonnx_cleanup

import finn.core.onnx_exec as oxe
import finn.transformation.fpgadataflow.convert_to_hw_layers as to_hw
from finn.analysis.fpgadataflow.exp_cycles_per_layer import exp_cycles_per_layer
from finn.transformation.fpgadataflow.absorb_into_requant import (
    AbsorbElementwiseOpsIntoRequant,
)
from finn.transformation.fpgadataflow.compile_cppsim import CompileCppSim
from finn.transformation.fpgadataflow.convert_to_hw_layers import InferRequantLayer
from finn.transformation.fpgadataflow.create_stitched_ip import CreateStitchedIP
from finn.transformation.fpgadataflow.hlssynth_ip import HLSSynthIP
from finn.transformation.fpgadataflow.prepare_cppsim import PrepareCppSim
from finn.transformation.fpgadataflow.prepare_ip import PrepareIP
from finn.transformation.fpgadataflow.prepare_rtlsim import PrepareRTLSim
from finn.transformation.fpgadataflow.set_exec_mode import SetExecMode
from finn.transformation.fpgadataflow.set_fifo_depths import InsertAndSetFIFODepths
from finn.transformation.fpgadataflow.specialize_layers import SpecializeLayers
from finn.transformation.fpgadataflow.transpose_decomposition import (
    InferInnerOuterShuffles,
    ShuffleDecomposition,
)
from finn.transformation.qonnx.convert_qonnx_to_finn import ConvertQONNXtoFINN
from finn.transformation.qonnx.quant_act_to_multithreshold import (
    default_filter_function_generator,
)
from finn.transformation.streamline.absorb import AbsorbScalarBiasIntoMultiThreshold
from finn.util import finnlib, memstream
from finn.util.basic import get_dsp_block, make_build_dir, pynq_part_map
from finn.util.rtl_wrapper import file_names
from finn.util.vivado import parse_ooc_synth_results
from finn_test_helpers import assert_midstream_reset, tree_model_test

test_pynq_board = "ZCU104"
test_fpga_part = pynq_part_map[test_pynq_board]
target_clk_ns = 10

tree_model_fpga_part = "xczu7ev-ffvc1156-2-e"
tree_model_clk_ns = 5.0


def create_requant_model(abits, max_val, ishape, per_channel):
    """Create a model with QuantReLU that will be converted to Requant."""
    num_channels = ishape[1]

    if per_channel:
        b_act = QuantReLU(
            bit_width=abits,
            max_val=max_val,
            scaling_impl_type=ScalingImplType.CONST,
            scaling_per_output_channel=True,
            per_channel_broadcastable_shape=(1, num_channels) + (1,) * (len(ishape) - 2),
        )
    else:
        b_act = QuantReLU(
            bit_width=abits,
            max_val=max_val,
            scaling_impl_type=ScalingImplType.CONST,
        )

    # Export to QONNX
    build_dir = make_build_dir(prefix="test_requant_")
    m_path = os.path.join(build_dir, "model.onnx")
    export_qonnx(b_act, torch.randn(ishape), m_path, dynamo=False)
    qonnx_cleanup(m_path, out_file=m_path)

    # Convert to FINN format (creates MultiThreshold)
    # Use filter function to allow higher bit widths (default is 8)
    model = ModelWrapper(m_path)
    model = model.transform(
        ConvertQONNXtoFINN(
            filter_function=default_filter_function_generator(max_multithreshold_bit_width=abits)
        )
    )
    model = model.transform(InferShapes())
    model = model.transform(InferDataTypes())
    model = model.transform(InferDataLayouts())

    return model


def create_signed_requant_model(abits, max_val, ishape, per_channel):
    """Create a model with QuantIdentity (signed output) that will be converted to Requant."""
    num_channels = ishape[1]

    if per_channel:
        b_act = QuantIdentity(
            bit_width=abits,
            max_val=max_val,
            min_val=-max_val,
            scaling_impl_type=ScalingImplType.CONST,
            scaling_per_output_channel=True,
            per_channel_broadcastable_shape=(1, num_channels) + (1,) * (len(ishape) - 2),
        )
    else:
        b_act = QuantIdentity(
            bit_width=abits,
            max_val=max_val,
            min_val=-max_val,
            scaling_impl_type=ScalingImplType.CONST,
        )

    # Export to QONNX
    build_dir = make_build_dir(prefix="test_requant_signed_")
    m_path = os.path.join(build_dir, "model.onnx")
    export_qonnx(b_act, torch.randn(ishape), m_path, dynamo=False)
    qonnx_cleanup(m_path, out_file=m_path)

    # Convert to FINN format (creates MultiThreshold)
    # Use filter function to allow higher bit widths (default is 8)
    model = ModelWrapper(m_path)
    model = model.transform(
        ConvertQONNXtoFINN(
            filter_function=default_filter_function_generator(max_multithreshold_bit_width=abits)
        )
    )
    model = model.transform(InferShapes())
    model = model.transform(InferDataTypes())
    model = model.transform(InferDataLayouts())

    return model


# =============================================================================
# RTL Backend Test - tests different devices/DSP variants
# =============================================================================


@pytest.mark.parametrize("abits", [8, 16])
@pytest.mark.parametrize("ishape", [(1, 16), (1, 32, 1, 1)])
@pytest.mark.parametrize("per_channel", [False, True])
@pytest.mark.parametrize(
    "part", ["xcvc1902-vsva2197-2MP-e-S", "xczu7ev-ffvc1156-2-e", "xc7z020clg400-1"]
)
@pytest.mark.parametrize("pe", [1, 16])
@pytest.mark.parametrize("sim_style", ["cppsim", "node_by_node", "stitched_ip"])
@pytest.mark.parametrize("mem_mode", ["internal_embedded", "internal_decoupled"])
@pytest.mark.parametrize("signed_out", [False, True])
@pytest.mark.parametrize("input_dtype", ["INT8", "UINT8"])
@pytest.mark.fpgadataflow
@pytest.mark.slow
@pytest.mark.vivado
def test_requant_rtl(
    abits, ishape, per_channel, part, pe, sim_style, mem_mode, signed_out, input_dtype
):
    """Test Requant RTL backend with different devices (DSP variants).

    Tests signed and unsigned integer input which use the RTL backend (unsigned
    inputs are zero-extended by one bit for the signed core).
    Different FPGA parts test different DSP versions:
    - Versal (xcvc1902): DSP58
    - Ultrascale+ (xczu7ev): DSP48E2
    - 7-series (xc7z020): DSP48E1
    """
    num_channels = ishape[1]
    max_val = 1.0

    # Skip if PE doesn't divide evenly into num_channels
    if num_channels % pe != 0:
        pytest.skip(f"PE={pe} does not divide num_channels={num_channels}")

    # Use QuantIdentity (signed) or QuantReLU (unsigned) based on signed_out parameter
    if signed_out:
        model = create_signed_requant_model(abits, max_val, ishape, per_channel)
    else:
        model = create_requant_model(abits, max_val, ishape, per_channel)

    # Set integer input datatype for RTL backend
    model.set_tensor_datatype(model.graph.input[0].name, DataType[input_dtype])
    model = model.transform(InferDataTypes())

    # Get golden output before conversion
    inp = gen_finn_dt_tensor(DataType[input_dtype], ishape)
    input_dict = {model.graph.input[0].name: inp}
    y_golden = oxe.execute_onnx(model, input_dict)[model.graph.output[0].name]

    # Absorb Add into MultiThreshold before InferRequantLayer
    # This is needed for signed outputs where the Add contains the signed offset
    model = model.transform(AbsorbScalarBiasIntoMultiThreshold())

    # Apply InferRequantLayer
    model = model.transform(InferRequantLayer())
    model = model.transform(InferShapes())
    model = model.transform(InferDataTypes())

    # Verify MultiThreshold was converted to Requant
    assert len(model.get_nodes_by_op_type("MultiThreshold")) == 0
    assert len(model.get_nodes_by_op_type("Requant")) == 1

    # Verify functional correctness before specialization
    quant_step = max_val / (2**abits - 1)
    y_requant = oxe.execute_onnx(model, input_dict)[model.graph.output[0].name]
    assert np.allclose(y_golden, y_requant, atol=quant_step)

    # Specialize layers for target device
    model = model.transform(SpecializeLayers(part))
    model = model.transform(GiveUniqueNodeNames())

    # Verify RTL backend was selected
    requant_rtl_nodes = model.get_nodes_by_op_type("Requant_rtl")
    assert len(requant_rtl_nodes) == 1, f"Expected Requant_rtl for {input_dtype} input"
    getCustomOp(requant_rtl_nodes[0]).set_nodeattr("PE", pe)
    getCustomOp(requant_rtl_nodes[0]).set_nodeattr("mem_mode", mem_mode)

    # Prepare and run simulation
    #  - cppsim / node_by_node feed the decomposed scale/bias words directly into
    #    the core, so they exercise the datapath + param decomposition/packing.
    #  - stitched_ip instantiates the two memstreams and free-runs them from the
    #    generated .dat files, which is the only path that exercises the
    #    memstreamers (and their fold-address cycling when CF > 1).
    if sim_style == "cppsim":
        model = model.transform(SetExecMode("cppsim"))
        model = model.transform(PrepareCppSim())
        model = model.transform(CompileCppSim())
    elif sim_style == "node_by_node":
        model = model.transform(SetExecMode("rtlsim"))
        model = model.transform(PrepareIP(part, target_clk_ns))
        model = model.transform(HLSSynthIP())
        model = model.transform(PrepareRTLSim())
    elif sim_style == "stitched_ip":
        # Convert any remaining Mul nodes to HW for stitched IP
        model = model.transform(to_hw.InferElementwiseBinaryOperation())
        # 4D inputs carry a layout Transpose (NCHW<->NHWC) with no HW op yet.
        # Only when such a Transpose is present, convert it to a HW Shuffle and
        # decompose it into inner/outer shuffles so the whole graph becomes
        # fpgadataflow. _filter=lambda *_: True also converts a leading input
        # transpose (the default filter skips graph.node[0]).
        if len(model.get_nodes_by_op_type("Transpose")) > 0:
            model = model.transform(to_hw.InferShuffle(_filter=lambda *_: True))
            model = model.transform(SpecializeLayers(part))
            model = model.transform(ShuffleDecomposition())
            model = model.transform(InferInnerOuterShuffles())
        model = model.transform(SpecializeLayers(part))
        model = model.transform(GiveUniqueNodeNames())
        model = model.transform(InsertAndSetFIFODepths(part, target_clk_ns))
        model = model.transform(PrepareIP(part, target_clk_ns))
        model = model.transform(HLSSynthIP())
        model = model.transform(CreateStitchedIP(part, target_clk_ns))
        model.set_metadata_prop("exec_mode", "rtlsim")

    y_sim = oxe.execute_onnx(model, input_dict)[model.graph.output[0].name]
    assert np.allclose(
        y_golden, y_sim, atol=quant_step
    ), f"{sim_style} mismatch: max diff = {np.max(np.abs(y_golden - y_sim))}"

    # Verify cycle estimation (node-by-node rtlsim only)
    if sim_style == "node_by_node":
        node = model.get_nodes_by_op_type("Requant_rtl")[0]
        inst = getCustomOp(node)
        cycles_rtlsim = inst.get_nodeattr("cycles_rtlsim")
        exp_cycles_dict = model.analysis(exp_cycles_per_layer)
        exp_cycles = exp_cycles_dict[node.name]
        assert np.isclose(exp_cycles, cycles_rtlsim, atol=15)
        assert exp_cycles != 0


# =============================================================================
# RTL Backend Test - FLOAT32 input (requantf DSPFP32 core, Versal only)
# =============================================================================


@pytest.mark.parametrize("abits", [8, 16])
@pytest.mark.parametrize("ishape", [(1, 16), (1, 32, 1, 1)])
@pytest.mark.parametrize("per_channel", [False, True])
@pytest.mark.parametrize("pe", [1, 16])
@pytest.mark.parametrize("sim_style", ["cppsim", "node_by_node", "stitched_ip"])
@pytest.mark.parametrize("mem_mode", ["internal_embedded", "internal_decoupled"])
@pytest.mark.parametrize("signed_out", [False, True])
@pytest.mark.fpgadataflow
@pytest.mark.slow
@pytest.mark.vivado
def test_requant_rtl_float(abits, ishape, per_channel, pe, sim_style, mem_mode, signed_out):
    """Test Requant RTL backend with FLOAT32 input (requantf core).

    A float-input Requant specializes to Requant_rtl on a Versal part and
    generates the requantf DSPFP32 core (embedded or decoupled param stream),
    computing clip(round(x*scale+bias)). The requantf core uses DSPFP32, so a
    Versal part is pinned; a non-Versal float Requant would fall back to
    Requant_hls (covered by test_requant_hls).
    """
    # requantf needs DSPFP32 -> Versal only
    part = "xcvc1902-vsva2197-2MP-e-S"
    num_channels = ishape[1]
    max_val = 1.0
    input_dtype = "FLOAT32"

    # Skip if PE doesn't divide evenly into num_channels
    if num_channels % pe != 0:
        pytest.skip(f"PE={pe} does not divide num_channels={num_channels}")

    # Use QuantIdentity (signed) or QuantReLU (unsigned) based on signed_out parameter
    if signed_out:
        model = create_signed_requant_model(abits, max_val, ishape, per_channel)
    else:
        model = create_requant_model(abits, max_val, ishape, per_channel)

    # Set input datatype to FLOAT32 (float2int requantization)
    model.set_tensor_datatype(model.graph.input[0].name, DataType[input_dtype])
    model = model.transform(InferDataTypes())

    # Get golden output before conversion
    inp = gen_finn_dt_tensor(DataType[input_dtype], ishape)
    input_dict = {model.graph.input[0].name: inp}
    y_golden = oxe.execute_onnx(model, input_dict)[model.graph.output[0].name]

    # Absorb Add into MultiThreshold before InferRequantLayer
    # This is needed for signed outputs where the Add contains the signed offset
    model = model.transform(AbsorbScalarBiasIntoMultiThreshold())

    # Apply InferRequantLayer
    model = model.transform(InferRequantLayer())
    model = model.transform(InferShapes())
    model = model.transform(InferDataTypes())

    # Verify MultiThreshold was converted to Requant
    assert len(model.get_nodes_by_op_type("MultiThreshold")) == 0
    assert len(model.get_nodes_by_op_type("Requant")) == 1

    # Verify functional correctness before specialization
    quant_step = max_val / (2**abits - 1)
    y_requant = oxe.execute_onnx(model, input_dict)[model.graph.output[0].name]
    assert np.allclose(y_golden, y_requant, atol=quant_step)

    # Specialize layers for the Versal part
    model = model.transform(SpecializeLayers(part))
    model = model.transform(GiveUniqueNodeNames())

    # Verify the RTL (requantf) backend was selected, not HLS
    requant_rtl_nodes = model.get_nodes_by_op_type("Requant_rtl")
    assert len(requant_rtl_nodes) == 1, "Expected Requant_rtl for FLOAT32 input on Versal"
    assert (
        len(model.get_nodes_by_op_type("Requant_hls")) == 0
    ), "FLOAT32 Requant on Versal must not fall back to HLS"
    getCustomOp(requant_rtl_nodes[0]).set_nodeattr("PE", pe)
    getCustomOp(requant_rtl_nodes[0]).set_nodeattr("mem_mode", mem_mode)

    # Prepare and run simulation
    #  - cppsim / node_by_node feed the packed scale/bias words directly into the
    #    core, exercising the datapath + FP32 param packing.
    #  - stitched_ip instantiates the memstream and free-runs it from the
    #    generated .dat file (decoupled), exercising the memstreamer.
    if sim_style == "cppsim":
        model = model.transform(SetExecMode("cppsim"))
        model = model.transform(PrepareCppSim())
        model = model.transform(CompileCppSim())
    elif sim_style == "node_by_node":
        model = model.transform(SetExecMode("rtlsim"))
        model = model.transform(PrepareIP(part, target_clk_ns))
        model = model.transform(HLSSynthIP())
        model = model.transform(PrepareRTLSim())
    elif sim_style == "stitched_ip":
        # Convert any remaining Mul nodes to HW for stitched IP
        model = model.transform(to_hw.InferElementwiseBinaryOperation())
        # 4D inputs carry a layout Transpose (NCHW<->NHWC) with no HW op yet;
        # convert it to a HW Shuffle and decompose so the graph is fpgadataflow.
        if len(model.get_nodes_by_op_type("Transpose")) > 0:
            model = model.transform(to_hw.InferShuffle(_filter=lambda *_: True))
            model = model.transform(SpecializeLayers(part))
            model = model.transform(ShuffleDecomposition())
            model = model.transform(InferInnerOuterShuffles())
        model = model.transform(SpecializeLayers(part))
        model = model.transform(GiveUniqueNodeNames())
        model = model.transform(InsertAndSetFIFODepths(part, target_clk_ns))
        model = model.transform(PrepareIP(part, target_clk_ns))
        model = model.transform(HLSSynthIP())
        model = model.transform(CreateStitchedIP(part, target_clk_ns))
        model.set_metadata_prop("exec_mode", "rtlsim")

    y_sim = oxe.execute_onnx(model, input_dict)[model.graph.output[0].name]
    assert np.allclose(
        y_golden, y_sim, atol=quant_step
    ), f"{sim_style} mismatch: max diff = {np.max(np.abs(y_golden - y_sim))}"

    # Verify cycle estimation (node-by-node rtlsim only)
    if sim_style == "node_by_node":
        node = model.get_nodes_by_op_type("Requant_rtl")[0]
        inst = getCustomOp(node)
        cycles_rtlsim = inst.get_nodeattr("cycles_rtlsim")
        exp_cycles_dict = model.analysis(exp_cycles_per_layer)
        exp_cycles = exp_cycles_dict[node.name]
        assert np.isclose(exp_cycles, cycles_rtlsim, atol=15)
        assert exp_cycles != 0


# =============================================================================
# HLS Backend Test - tests float input and forced HLS for integer input
# =============================================================================


@pytest.mark.parametrize("abits", [8, 16])
@pytest.mark.parametrize("ishape", [(1, 16), (1, 32, 1, 1)])
@pytest.mark.parametrize("per_channel", [False, True])
@pytest.mark.parametrize("input_dtype", ["FLOAT32", "INT8"])
@pytest.mark.parametrize("pe", [1, 16])
@pytest.mark.parametrize("exec_mode", ["cppsim", "rtlsim"])
@pytest.mark.parametrize("signed_out", [False, True])
@pytest.mark.fpgadataflow
@pytest.mark.slow
@pytest.mark.vivado
def test_requant_hls(abits, ishape, per_channel, input_dtype, pe, exec_mode, signed_out):
    """Test Requant HLS backend.

    Tests float input (naturally uses HLS) and integer input with forced HLS.
    Tests both unsigned output (QuantReLU) and signed output (QuantIdentity).
    """
    num_channels = ishape[1]
    max_val = 1.0

    # Skip if PE doesn't divide evenly into num_channels
    if num_channels % pe != 0:
        pytest.skip(f"PE={pe} does not divide num_channels={num_channels}")

    # Use QuantIdentity (signed) or QuantReLU (unsigned) based on signed_out parameter
    if signed_out:
        model = create_signed_requant_model(abits, max_val, ishape, per_channel)
    else:
        model = create_requant_model(abits, max_val, ishape, per_channel)

    # Set input datatype
    model.set_tensor_datatype(model.graph.input[0].name, DataType[input_dtype])
    model = model.transform(InferDataTypes())

    # Get golden output before conversion
    inp = gen_finn_dt_tensor(DataType[input_dtype], ishape)
    input_dict = {model.graph.input[0].name: inp}
    y_golden = oxe.execute_onnx(model, input_dict)[model.graph.output[0].name]

    # Absorb Add into MultiThreshold before InferRequantLayer
    # This is needed for signed outputs where the Add contains the signed offset
    model = model.transform(AbsorbScalarBiasIntoMultiThreshold())

    # Apply InferRequantLayer
    model = model.transform(InferRequantLayer())
    model = model.transform(InferShapes())
    model = model.transform(InferDataTypes())

    # Verify MultiThreshold was converted to Requant
    assert len(model.get_nodes_by_op_type("MultiThreshold")) == 0
    assert len(model.get_nodes_by_op_type("Requant")) == 1

    # Force HLS implementation style for this test
    requant_node = model.get_nodes_by_op_type("Requant")[0]
    getCustomOp(requant_node).set_nodeattr("preferred_impl_style", "hls")

    # Verify functional correctness before specialization
    quant_step = max_val / (2**abits - 1)
    y_requant = oxe.execute_onnx(model, input_dict)[model.graph.output[0].name]
    assert np.allclose(y_golden, y_requant, atol=quant_step)

    # Specialize layers
    model = model.transform(SpecializeLayers(test_fpga_part))
    model = model.transform(GiveUniqueNodeNames())

    # Verify HLS backend was selected
    requant_hls_nodes = model.get_nodes_by_op_type("Requant_hls")
    assert len(requant_hls_nodes) == 1, "Expected Requant_hls with forced impl_style"
    getCustomOp(requant_hls_nodes[0]).set_nodeattr("PE", pe)

    # Prepare and run simulation
    model = model.transform(SetExecMode(exec_mode))

    if exec_mode == "cppsim":
        model = model.transform(PrepareCppSim())
        model = model.transform(CompileCppSim())
        y_sim = oxe.execute_onnx(model, input_dict)[model.graph.output[0].name]
        assert np.allclose(
            y_golden, y_sim, atol=quant_step
        ), f"cppsim mismatch: max diff = {np.max(np.abs(y_golden - y_sim))}"
    else:
        # Node-by-node rtlsim
        model = model.transform(PrepareIP(test_fpga_part, target_clk_ns))
        model = model.transform(HLSSynthIP())
        model = model.transform(PrepareRTLSim())

        y_sim = oxe.execute_onnx(model, input_dict)[model.graph.output[0].name]
        assert np.allclose(
            y_golden, y_sim, atol=quant_step
        ), f"rtlsim mismatch: max diff = {np.max(np.abs(y_golden - y_sim))}"

        # Verify cycle estimation
        node = model.get_nodes_by_op_type("Requant_hls")[0]
        inst = getCustomOp(node)
        cycles_rtlsim = inst.get_nodeattr("cycles_rtlsim")
        exp_cycles_dict = model.analysis(exp_cycles_per_layer)
        exp_cycles = exp_cycles_dict[node.name]
        assert np.isclose(exp_cycles, cycles_rtlsim, atol=15)
        assert_midstream_reset(model, "Requant_hls", input_dict, y_sim)
        assert exp_cycles != 0

        # Stitched IP rtlsim - only for one specific config to save time
        if (
            abits == 8
            and ishape == (1, 16)
            and not per_channel
            and pe == 16
            and input_dtype == "FLOAT32"
        ):
            # Convert any remaining Mul nodes to HW for stitched IP
            model = model.transform(to_hw.InferElementwiseBinaryOperation())
            model = model.transform(SpecializeLayers(test_fpga_part))
            model = model.transform(GiveUniqueNodeNames())
            model = model.transform(InsertAndSetFIFODepths(test_fpga_part, target_clk_ns))
            model = model.transform(PrepareIP(test_fpga_part, target_clk_ns))
            model = model.transform(HLSSynthIP())
            model = model.transform(CreateStitchedIP(test_fpga_part, target_clk_ns))

            model.set_metadata_prop("exec_mode", "rtlsim")
            y_stitched = oxe.execute_onnx(model, input_dict)[model.graph.output[0].name]
            assert np.allclose(
                y_golden, y_stitched, atol=quant_step
            ), f"stitched rtlsim mismatch: max diff = {np.max(np.abs(y_golden - y_stitched))}"


# =============================================================================
# Quant to Requant Test (from Float2Int replacement)
# =============================================================================


def make_quant_test_model(
    ishp, channelwise, bitwidth, need_extraction_scale, need_extraction_zeropt
):
    """Create a test model with a Quant node."""
    ishp_str = str(list(ishp))
    if channelwise:
        q_attr_shp = ishp
    else:
        q_attr_shp = (1,)
    attrshp_str = str(list(q_attr_shp))
    if need_extraction_scale:
        scale = np.random.rand(*q_attr_shp).astype(np.float32)
    else:
        scale = np.ones(q_attr_shp, dtype=np.float32)
    if need_extraction_zeropt:
        zeropt = np.random.rand(*q_attr_shp).astype(np.float32)
    else:
        zeropt = np.zeros(q_attr_shp, dtype=np.float32)
    signed = 0  # unsigned output for RTL backend compatibility
    narrow = 0  # full range for RTL backend compatibility
    rounding_mode = "ROUND"

    input = f"""
    <
        ir_version: 7,
        opset_import: ["" : 9]
    >
    agraph (float{ishp_str} in0) => (float{ishp_str} out0)
    <
        float{attrshp_str} scale_param,
        float{attrshp_str} zeropt_param,
        float bitwidth_param
    >
    {{
        out0 = qonnx.custom_op.general.Quant<
            signed={str(signed)},
            narrow={str(narrow)},
            rounding_mode="{rounding_mode}"
        >(in0, scale_param, zeropt_param, bitwidth_param)
    }}
    """
    model = oprs.parse_model(input)
    model = ModelWrapper(model)
    model.set_initializer("scale_param", scale)
    model.set_initializer("zeropt_param", zeropt)
    model.set_initializer("bitwidth_param", bitwidth)
    return model


@pytest.mark.parametrize("channelwise", [True, False])
@pytest.mark.parametrize("pe", [5])
@pytest.mark.parametrize(
    "need_extraction_scale,need_extraction_zeropt",
    [(True, True), (True, False), (False, True)],
)
@pytest.mark.fpgadataflow
@pytest.mark.slow
@pytest.mark.vivado
def test_infer_requant_from_quant(channelwise, pe, need_extraction_scale, need_extraction_zeropt):
    """Test InferRequantLayer converts Quant node to Requant.

    This test is adapted from test_fpgadataflow_float2int but uses
    InferRequantLayer instead of InferQuantAsFloat2Int.

    Also tests AbsorbElementwiseOpsIntoRequant with different patterns:
    - need_extraction_scale=True, need_extraction_zeropt=True: Mul -> Add -> Requant
    - need_extraction_scale=True, need_extraction_zeropt=False: Mul -> Requant
    - need_extraction_scale=False, need_extraction_zeropt=True: Add -> Requant
    """
    ishp = (1, 10)
    bitwidth = np.asarray(4.0, dtype=np.float32)
    model = make_quant_test_model(
        ishp, channelwise, bitwidth, need_extraction_scale, need_extraction_zeropt
    )
    ishp = model.get_tensor_shape("in0")
    # Use rand (uniform [0,1)) like original Float2Int test, not randn (normal distribution)
    inp = np.random.rand(*ishp).astype(np.float32)
    y_golden = oxe.execute_onnx(model, {"in0": inp})["out0"]

    # Extract scale and zeropt to separate Mul/Add nodes
    model = model.transform(ExtractQuantScaleZeroPt())
    y_ret = oxe.execute_onnx(model, {"in0": inp})["out0"]
    assert np.allclose(y_golden, y_ret)

    # Verify extraction worked
    qnt_node = model.get_nodes_by_op_type("Quant")[0]
    new_scale = model.get_initializer(qnt_node.input[1])
    assert (new_scale == 1).all()
    new_zeropt = model.get_initializer(qnt_node.input[2])
    assert (new_zeropt == 0).all()

    # Count expected nodes based on extraction parameters
    expected_mul = 1 if need_extraction_scale else 0
    expected_div = 1 if need_extraction_scale else 0
    expected_add = 1 if need_extraction_zeropt else 0
    expected_sub = 1 if need_extraction_zeropt else 0

    assert len(model.get_nodes_by_op_type("Mul")) == expected_mul
    assert len(model.get_nodes_by_op_type("Div")) == expected_div
    assert len(model.get_nodes_by_op_type("Add")) == expected_add
    assert len(model.get_nodes_by_op_type("Sub")) == expected_sub

    model = model.transform(ConvertSubToAdd())
    model = model.transform(ConvertDivToMul())

    # Convert Quant to Requant HW node
    model = model.transform(InferRequantLayer())
    model = model.transform(to_hw.InferElementwiseBinaryOperation())

    # After conversion: 2x Mul nodes if scale extraction, 2x Add nodes if zeropt extraction
    expected_elemwise_mul = 2 if need_extraction_scale else 0
    expected_elemwise_add = 2 if need_extraction_zeropt else 0

    # Verify conversion
    assert len(model.get_nodes_by_op_type("Quant")) == 0, "Quant should be converted"
    assert len(model.get_nodes_by_op_type("Requant")) == 1, "Expected one Requant node"
    assert len(model.get_nodes_by_op_type("ElementwiseMul")) == expected_elemwise_mul
    assert len(model.get_nodes_by_op_type("ElementwiseAdd")) == expected_elemwise_add

    y_hw = oxe.execute_onnx(model, {model.graph.input[0].name: inp})[model.graph.output[0].name]
    assert np.allclose(y_golden, y_hw)

    # Absorb ElementwiseMul/Add into Requant
    # Pattern depends on extraction parameters:
    # - scale+zeropt: Mul -> Add -> Requant -> Mul -> Add
    # - scale only: Mul -> Requant -> Mul
    # - zeropt only: Add -> Requant -> Add
    # The ops before Requant get absorbed, the ones after Requant remain
    model = model.transform(AbsorbElementwiseOpsIntoRequant())

    # After absorption: only the ops after Requant remain (1 of each type if extracted)
    expected_mul_after = 1 if need_extraction_scale else 0
    expected_add_after = 1 if need_extraction_zeropt else 0

    assert len(model.get_nodes_by_op_type("Requant")) == 1, "Requant should remain"
    assert (
        len(model.get_nodes_by_op_type("ElementwiseMul")) == expected_mul_after
    ), "Only ElementwiseMul after Requant should remain"
    assert (
        len(model.get_nodes_by_op_type("ElementwiseAdd")) == expected_add_after
    ), "Only ElementwiseAdd after Requant should remain"

    # Verify inputDataType was updated to match the new input
    requant_node = model.get_nodes_by_op_type("Requant")[0]
    requant_inst = getCustomOp(requant_node)
    requant_input_dtype = requant_inst.get_nodeattr("inputDataType")
    actual_input_dtype = model.get_tensor_datatype(requant_node.input[0])
    assert requant_input_dtype == actual_input_dtype.name, (
        f"Requant inputDataType should match new input: expected {actual_input_dtype.name}, "
        f"got {requant_input_dtype}"
    )

    # Specialize Layers
    model = model.transform(SpecializeLayers(test_fpga_part))

    # Set PE for Requant node
    requant_nodes = model.get_nodes_by_op_type("Requant_hls") + model.get_nodes_by_op_type(
        "Requant_rtl"
    )
    assert len(requant_nodes) == 1, "Expected one specialized Requant node"
    getCustomOp(requant_nodes[0]).set_nodeattr("PE", pe)

    model = model.transform(InferShapes())
    model = model.transform(InferDataTypes())
    model = model.transform(GiveUniqueNodeNames())

    # cppsim
    model = model.transform(SetExecMode("cppsim"))
    model = model.transform(PrepareCppSim())
    model = model.transform(CompileCppSim())
    y_cppsim = oxe.execute_onnx(model, {model.graph.input[0].name: inp})[model.graph.output[0].name]
    assert np.allclose(y_golden, y_cppsim)

    # node-by-node rtlsim
    model = model.transform(SetExecMode("rtlsim"))
    model = model.transform(PrepareIP(test_fpga_part, target_clk_ns))
    model = model.transform(HLSSynthIP())
    model = model.transform(PrepareRTLSim())
    y_rtlsim = oxe.execute_onnx(model, {model.graph.input[0].name: inp})[model.graph.output[0].name]
    assert np.allclose(y_golden, y_rtlsim)


# =============================================================================
# Tree Model Test - the analytical token access vector against rtlsim
# =============================================================================


def make_requant_modelwrapper(ishape, num_channels, pe, idt, odt, impl_style):
    """A graph holding one Requant node, with scale and bias as initializers."""
    inp = helper.make_tensor_value_info("inp", TensorProto.FLOAT, list(ishape))
    outp = helper.make_tensor_value_info("outp", TensorProto.FLOAT, list(ishape))
    node = helper.make_node(
        "Requant",
        ["inp", "scale", "bias"],
        ["outp"],
        domain="finn.custom_op.fpgadataflow",
        backend="fpgadataflow",
        NumChannels=num_channels,
        PE=pe,
        inputDataType=idt.name,
        outputDataType=odt.name,
        numInputVectors=list(ishape[:-1]),
        preferred_impl_style=impl_style,
    )
    graph = helper.make_graph(nodes=[node], name="requant_graph", inputs=[inp], outputs=[outp])
    model = ModelWrapper(qonnx_make_model(graph, producer_name="requant-model"))
    model.set_tensor_datatype("inp", idt)
    model.set_tensor_datatype("outp", odt)
    model.set_initializer("scale", np.full((num_channels,), 0.5, dtype=np.float32))
    model.set_initializer("bias", np.zeros((num_channels,), dtype=np.float32))
    return model


@pytest.mark.parametrize(
    "config",
    [
        ((1, 16, 64), 64, 1, "hls"),
        ((1, 16, 64), 64, 8, "hls"),
        ((1, 16, 64), 64, 16, "hls"),
        ((1, 16, 64), 64, 1, "rtl"),
        ((1, 16, 64), 64, 4, "rtl"),
    ],
)
@pytest.mark.fpgadataflow
@pytest.mark.slow
@pytest.mark.vivado
@pytest.mark.node_tree_modeling
def test_fpgadataflow_analytical_characterization_requant(config):
    ishape, num_channels, pe, impl_style = config

    model = make_requant_modelwrapper(
        ishape, num_channels, pe, DataType["INT8"], DataType["UINT8"], impl_style
    )
    model = model.transform(SpecializeLayers(tree_model_fpga_part))
    model = model.transform(GiveUniqueNodeNames())
    assert model.graph.node[0].op_type == "Requant_" + impl_style

    node_details = ("Requant", config)

    # Both rows are one solid run at one token per cycle, so nothing can drift
    # and the volume budget is a floor, not a fraction. The length budget covers
    # the pipeline fill, which the period deliberately leaves out: it is a fixed
    # cost the reference's period carries a share of, and folding it into the
    # period would put a hole in a row that has none.
    max_allowed_volume_frac = 0.0
    volume_const = 2
    max_allowed_length_frac = 0.04
    length_const = 20

    assert tree_model_test(
        model,
        node_details,
        tree_model_fpga_part,
        tree_model_clk_ns,
        max_allowed_volume_frac,
        max_allowed_length_frac,
        volume_const,
        length_const,
    ), "characterized TAV does not match RTLsim'd one!"


# backend, part: the embedded RTL core for FLOAT32 input needs DSPFP32 (Versal)
@pytest.mark.parametrize(
    "impl_style,part",
    [("rtl", "xcvc1902-vsva2197-2MP-e-S"), ("hls", "xczu7ev-ffvc1156-2-e")],
)
@pytest.mark.fpgadataflow
@pytest.mark.slow
@pytest.mark.vivado
def test_requant_small_scales_are_exact(impl_style, part):
    """Scales and biases reach the generated code exactly as float32.

    Scales around 1e-7 have no more than one significant digit left in a
    fixed-point literal with six decimals, which the embedded RTL core used to
    receive. Inputs of up to 3e8 turn such a rounding into errors of several
    output steps.
    """
    ishape, num_channels, pe = (1, 4, 8), 8, 2
    idt, odt = DataType["FLOAT32"], DataType["INT8"]
    model = make_requant_modelwrapper(ishape, num_channels, pe, idt, odt, impl_style)
    rng = np.random.default_rng(0)
    model.set_initializer("scale", rng.uniform(1e-7, 4e-7, num_channels).astype(np.float32))
    model.set_initializer("bias", rng.uniform(-0.5, 0.5, num_channels).astype(np.float32))
    inp = rng.uniform(-3e8, 3e8, ishape).astype(np.float32)
    y_expected = oxe.execute_onnx(model, {"inp": inp})["outp"]

    model = model.transform(SpecializeLayers(part))
    model = model.transform(GiveUniqueNodeNames())
    assert model.graph.node[0].op_type == "Requant_" + impl_style
    if impl_style == "rtl":
        getCustomOp(model.graph.node[0]).set_nodeattr("mem_mode", "internal_embedded")
    model = model.transform(SetExecMode("rtlsim"))
    model = model.transform(PrepareIP(part, 5))
    model = model.transform(HLSSynthIP())
    model = model.transform(PrepareRTLSim())
    y_rtlsim = oxe.execute_onnx(model, {"inp": inp})["outp"]
    # a fused multiply-add may round a product sitting on a .5 boundary differently
    assert np.abs(y_rtlsim - y_expected).max() <= 1


# float input on a non-Versal part specializes to HLS, an integer input to RTL
@pytest.mark.parametrize(
    "idt,impl_style", [("FLOAT32", "hls"), ("INT8", "rtl")], ids=["hls", "rtl"]
)
@pytest.mark.fpgadataflow
def test_requant_adapt_for_loop_body(idt, impl_style):
    """Per-iteration Requant parameters in an MLO loop body: the RTL backend
    streams them, any other backend must refuse instead of keeping constants."""
    model = make_requant_modelwrapper((1, 4, 8), 8, 2, DataType[idt], DataType["INT8"], impl_style)
    model = model.transform(SpecializeLayers("xczu7ev-ffvc1156-2-e"))
    node = model.graph.node[0]
    assert node.op_type == "Requant_" + impl_style
    inst = getCustomOp(node)

    # parameters constant across iterations: nothing to adapt
    inst.adapt_for_loop_body([])
    # LoopRolling flags per-iteration parameters by setting mlo_max_iter
    inst.set_nodeattr("mlo_max_iter", 3)
    if impl_style == "rtl":
        inst.adapt_for_loop_body([])
        assert inst.get_nodeattr("mem_mode") == "internal_decoupled"
    else:
        with pytest.raises(Exception, match="RTL Requant"):
            inst.adapt_for_loop_body([])


# part: one DSP generation each (DSP58, DSP48E2, DSP48E1)
# idt: the widest input per part is 2 bits wider than its multiplier input (27 or
# 25 bits), so the core drops low input bits
# mem_mode: embedded parameters for all inputs, the decoupled memstream for the widest
@pytest.mark.parametrize(
    "part,idt,mem_mode",
    [
        (part, idt, mem_mode)
        for part, widest in [
            ("xcvc1902-vsva2197-2MP-e-S", "INT29"),
            ("xczu7ev-ffvc1156-2-e", "INT29"),
            ("xc7z020clg400-1", "INT27"),
        ]
        for idt, mem_mode in [
            ("INT8", "internal_embedded"),
            ("UINT20", "internal_embedded"),
            (widest, "internal_embedded"),
            (widest, "internal_decoupled"),
        ]
    ],
)
@pytest.mark.fpgadataflow
@pytest.mark.slow
@pytest.mark.vivado
def test_requant_rtl_python_model_is_exact(part, idt, mem_mode):
    """The Python execution of Requant_rtl matches its rtlsim bit for bit.

    The core computes x * scale + bias exactly in fixed point. A float32 model
    rounds twice and can land on the other side of a .5 boundary, so the inputs
    include, per channel, the ones whose exact result is closest to a boundary.
    """
    ishape, num_channels, pe = (1, 256, 8), 8, 2
    idt, odt = DataType[idt], DataType["INT8"]
    model = make_requant_modelwrapper(ishape, num_channels, pe, idt, odt, "rtl")
    rng = np.random.default_rng(0)
    scale = (rng.uniform(0.5, 1.0, num_channels) * 127 / 2 ** (idt.bitwidth() - 1)).astype(
        np.float32
    )
    bias = rng.uniform(-0.5, 0.5, num_channels).astype(np.float32)
    model.set_initializer("scale", scale)
    model.set_initializer("bias", bias)
    # per channel: half random inputs, half the ones closest to a rounding boundary,
    # within +-2^24 so that the float32 input tensor holds them exactly
    lo, hi = max(idt.min(), -(1 << 24)), min(idt.max(), 1 << 24)
    cand = rng.integers(lo, hi, size=(1 << 16, num_channels), endpoint=True)
    exact = cand * scale.astype(np.float64) + bias.astype(np.float64)
    dist = np.abs(exact - np.floor(exact) - 0.5)
    nearest = np.take_along_axis(cand, np.argsort(dist, axis=0)[: ishape[1] // 2], axis=0)
    inp = np.concatenate([cand[: ishape[1] // 2], nearest]).reshape(ishape).astype(np.float32)

    model = model.transform(SpecializeLayers(part))
    model = model.transform(GiveUniqueNodeNames())
    assert model.graph.node[0].op_type == "Requant_rtl"
    inst = getCustomOp(model.graph.node[0])
    inst.set_nodeattr("mem_mode", mem_mode)
    # SpecializeLayers records the DSP generation the Python model needs
    assert inst.get_nodeattr("dsp_block") == get_dsp_block(part)
    model = model.transform(SetExecMode("rtlsim"))
    model = model.transform(PrepareIP(part, 5))
    model = model.transform(PrepareRTLSim())
    y_rtlsim = oxe.execute_onnx(model, {"inp": inp})["outp"]
    # an empty exec_mode selects the Python model (SetExecMode only accepts sim modes)
    getCustomOp(model.graph.node[0]).set_nodeattr("exec_mode", "")
    y_python = oxe.execute_onnx(model, {"inp": inp})["outp"]
    assert np.array_equal(y_python, y_rtlsim)


@pytest.mark.fpgadataflow
def test_requant_rtl_dsp_block_must_match_the_part():
    """Code generation for another DSP generation than the node was specialized
    for is refused: its Python model would no longer describe the hardware."""
    idt, odt = DataType["INT8"], DataType["INT8"]
    model = make_requant_modelwrapper((1, 4, 8), 8, 2, idt, odt, "rtl")
    model = model.transform(SpecializeLayers("xczu7ev-ffvc1156-2-e"))
    inst = getCustomOp(model.graph.node[0])
    assert inst.get_nodeattr("dsp_block") == "DSP48E2"
    assert inst._dsp_version() == 2
    with pytest.raises(ValueError, match="specialized for DSP48E2"):
        inst._dsp_version("xcvc1902-vsva2197-2MP-e-S")


# Vivado reads each file argument of add_files as a Tcl list of files.
VIVADO_ADD_FILES = """proc add_files {args} {
    foreach arg $args {
        if {[string match -* $arg]} continue
        foreach file $arg {puts $file}
    }
}
"""


# the integer core on a DSP48E2 part, the float core on Versal
@pytest.mark.skipif(not shutil.which("tclsh"), reason="tclsh is not installed")
@pytest.mark.parametrize(
    "idt,part",
    [("INT8", "xczu7ev-ffvc1156-2-e"), ("FLOAT32", "xcvc1902-vsva2197-2MP-e-S")],
    ids=["integer", "float"],
)
@pytest.mark.fpgadataflow
def test_requant_decoupled_ipi_reads_its_sources_from_the_library(idt, part, tmp_path, monkeypatch):
    """The block design of a decoupled Requant reads its core's sources and its
    parameter memory streamer's, each the kernel library's reader list followed by
    the wrapper the node generates for it, in that order and nothing else."""
    monkeypatch.setenv("FINN_BUILD_DIR", str(tmp_path / "build"))
    model = make_requant_modelwrapper((1, 4, 8), 8, 2, DataType[idt], DataType["INT8"], "rtl")
    model = model.transform(SpecializeLayers(part))
    model = model.transform(GiveUniqueNodeNames())
    getCustomOp(model.graph.node[0]).set_nodeattr("mem_mode", "internal_decoupled")
    model = model.transform(PrepareIP(part, 5))
    inst = getCustomOp(model.graph.node[0])
    commands = [c for c in inst.code_generation_ipi() if c.startswith("add_files")]
    (tmp_path / "ipi.tcl").write_text(VIVADO_ADD_FILES + "\n".join(commands) + "\n")
    result = subprocess.run(["tclsh", str(tmp_path / "ipi.tcl")], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    files = result.stdout.splitlines()
    assert len(files) == len(commands) == len(set(files))
    assert all(os.path.isfile(f) for f in files)

    generated = inst.get_nodeattr("code_gen_dir_ipgen")
    core = finnlib.rtl_files(inst.get_nodeattr("gen_kernel"))
    streamer = finnlib.rtl_files(memstream.KERNEL)
    top = inst.get_nodeattr("gen_top_module")
    streamer_top = inst.onnx_node.name + "_params" + memstream.SUFFIX
    # the library's files: the core's reader list, then the streamer's, nothing else
    assert [f for f in files if os.path.dirname(f) != generated] == core + streamer
    # the generated files: the core's wrapper and top, then the streamer's, nothing else
    names = [os.path.basename(f) for f in files if os.path.dirname(f) == generated]
    assert names == file_names(top) + file_names(streamer_top)
    # in the order Vivado reads them: each kernel's sources before its wrapper
    assert files == (
        core
        + [os.path.join(generated, f) for f in file_names(top)]
        + streamer
        + [os.path.join(generated, f) for f in file_names(streamer_top)]
    )
    root = os.path.realpath(finnlib.rtl_root())
    assert all(os.path.realpath(f).startswith(root + os.sep) for f in core + streamer)


@pytest.mark.fpgadataflow
def test_check_uniform_thresholds():
    """Uniform thresholds are recognised through their float32 noise, others are not.

    The first gap carries the rounding of two thresholds, so a step taken from it
    drifts over 255 steps. The least-squares step stays within float32 noise.
    """
    rng = np.random.default_rng(0)
    num_channels, num_thresholds = 4, 255
    step = rng.uniform(1000, 2000, num_channels)
    first = rng.uniform(1e5, 2e5, num_channels)
    idx = np.arange(num_thresholds)
    # computed in float32, as streamlining does
    first32, step32 = first.astype(np.float32), step.astype(np.float32)
    thresholds = first32[:, None] + idx.astype(np.float32) * step32[:, None]

    is_uniform, step_sizes, first_thresholds = to_hw._check_uniform_thresholds(thresholds)
    assert is_uniform
    assert np.allclose(step_sizes, step32, rtol=1e-6)
    assert np.allclose(first_thresholds, first32, rtol=1e-6)

    # rounded to integers with a non-integer step: not uniform (InferRequantLayer
    # sees the float thresholds, it runs before RoundAndClipThresholds)
    assert not to_hw._check_uniform_thresholds(np.ceil(thresholds))[0]
    # one gap 0.5 % wider: not uniform
    uneven = thresholds.copy()
    uneven[:, 128:] += np.float32(0.005) * step32[:, None]
    assert not to_hw._check_uniform_thresholds(uneven)[0]
    # a single threshold is trivially uniform
    assert to_hw._check_uniform_thresholds(thresholds[:, :1])[0]
    # equal thresholds have no step to derive a scale from, also as the only such
    # channel next to uniform ones; np.polyfit returns a tiny step of either sign
    for ch in range(num_channels):
        dead = thresholds.copy()
        dead[ch] = first32[ch]
        assert not to_hw._check_uniform_thresholds(dead)[0]
        assert not to_hw._check_uniform_thresholds(dead[ch : ch + 1])[0]


@pytest.mark.fpgadataflow
def test_infer_requant_warns_on_non_uniform_thresholds():
    """Non-uniform thresholds warn and stay, a larger ulp_tol converts them."""
    ishape = [1, 4]
    inp = helper.make_tensor_value_info("inp", TensorProto.FLOAT, ishape)
    outp = helper.make_tensor_value_info("outp", TensorProto.FLOAT, ishape)
    node = helper.make_node(
        "MultiThreshold",
        ["inp", "thresh"],
        ["outp"],
        domain="qonnx.custom_op.general",
        out_dtype="UINT2",
    )
    graph = helper.make_graph([node], "mt", [inp], [outp])

    def make_model():
        model = ModelWrapper(qonnx_make_model(graph))
        model.set_tensor_datatype("inp", DataType["INT8"])
        model.set_tensor_datatype("outp", DataType["UINT2"])
        # steps of 4 and 5
        thresholds = np.tile(np.array([0.0, 4.0, 9.0], dtype=np.float32), (4, 1))
        model.set_initializer("thresh", thresholds)
        return model

    with pytest.warns(UserWarning, match="not uniform"):
        model = make_model().transform(InferRequantLayer())
    assert model.graph.node[0].op_type == "MultiThreshold"
    model = make_model().transform(InferRequantLayer(ulp_tol=1 << 20))
    assert model.graph.node[0].op_type == "Requant"


@pytest.mark.fpgadataflow
def test_requant_rtl_dsp_estimate():
    """Requant_rtl estimates a DSP slice per PE (HWCustomOp's default is 0)."""
    model = make_requant_modelwrapper(
        (1, 16, 64), 64, 4, DataType["INT16"], DataType["UINT8"], "rtl"
    )
    model = model.transform(SpecializeLayers(test_fpga_part))
    assert model.graph.node[0].op_type == "Requant_rtl"
    assert getCustomOp(model.graph.node[0]).dsp_estimation(test_fpga_part) == 4


#: channels, PE, input and output type, per-channel parameters, part, mem_mode;
#: the estimate is structural, not fitted: the first four were measured while
#: writing it, the last three are unseen
REQUANT_RES_CASES = {
    "int16_pe4": (64, 4, "INT16", "UINT8", True, test_fpga_part, "internal_embedded"),
    "int8_pe16": (64, 16, "INT8", "UINT4", True, test_fpga_part, "internal_embedded"),
    "int24_pe8": (256, 8, "INT24", "UINT8", True, test_fpga_part, "internal_embedded"),
    "float_pe4": (
        64,
        4,
        "FLOAT32",
        "UINT8",
        True,
        "xcvc1902-vsva2197-2MP-e-S",
        "internal_embedded",
    ),
    "int12_pe2_signed": (32, 2, "INT12", "INT6", True, test_fpga_part, "internal_embedded"),
    "int16_pe8_decoupled": (
        128,
        8,
        "INT16",
        "UINT8",
        True,
        test_fpga_part,
        "internal_decoupled",
    ),
    "float_pe2_per_tensor": (
        32,
        2,
        "FLOAT32",
        "INT4",
        False,
        "xcvc1902-vsva2197-2MP-e-S",
        "internal_embedded",
    ),
}


@pytest.mark.parametrize("name", REQUANT_RES_CASES)
@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
def test_requant_rtl_dsp_estimate_against_synthesis(name):
    """The DSP estimate exact against out-of-context place and route of the
    layer alone, with scales that are no powers of two."""
    c, pe, idt, odt, per_channel, part, mem_mode = REQUANT_RES_CASES[name]
    idt, odt = DataType[idt], DataType[odt]
    model = make_requant_modelwrapper((1, 16, c), c, pe, idt, odt, "rtl")
    rng = np.random.default_rng(c + pe)
    num = c if per_channel else 1
    k = 8 if idt == DataType["FLOAT32"] else idt.bitwidth()
    scale = 2.0 ** (odt.bitwidth() - k) * rng.uniform(0.5, 1.5, num)
    model.set_initializer("scale", scale.astype(np.float32))
    model.set_initializer("bias", rng.uniform(-4, 4, num).astype(np.float32))
    model = model.transform(SpecializeLayers(part))
    model = model.transform(GiveUniqueNodeNames())
    assert model.graph.node[0].op_type == "Requant_rtl"
    inst = getCustomOp(model.graph.node[0])
    inst.set_nodeattr("mem_mode", mem_mode)
    est = inst.dsp_estimation(part)
    model = model.transform(PrepareIP(part, target_clk_ns))
    model = model.transform(CreateStitchedIP(part, target_clk_ns, run_pnr=True))
    syn = parse_ooc_synth_results(model.get_metadata_prop("vivado_stitch_proj"))
    assert est == syn["DSP"], (est, syn["DSP"])

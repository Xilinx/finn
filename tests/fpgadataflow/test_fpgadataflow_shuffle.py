############################################################################
# Copyright (C) 2025, Advanced Micro Devices, Inc.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# @author       Shane T. Fleming <shane.fleming@amd.com>
############################################################################

import pytest

import json
import numpy as np
import os
import tempfile
import torch
import torch.onnx
import warnings
from brevitas.export import export_qonnx
from onnx import TensorProto, helper
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.base import Transformation
from qonnx.transformation.general import GiveReadableTensorNames, GiveUniqueNodeNames
from qonnx.transformation.infer_datatypes import InferDataTypes
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.util.basic import gen_finn_dt_tensor, qonnx_make_model
from qonnx.util.cleanup import cleanup as qonnx_cleanup
from torch import nn

import finn.core.onnx_exec as oxe
from finn import xsi as finnxsi
from finn.analysis.fpgadataflow.exp_cycles_per_layer import exp_cycles_per_layer
from finn.transformation.fpgadataflow.compile_cppsim import CompileCppSim
from finn.transformation.fpgadataflow.convert_to_hw_layers import InferShuffle
from finn.transformation.fpgadataflow.create_stitched_ip import CreateStitchedIP
from finn.transformation.fpgadataflow.fifo_sizing.tree_models.base import get_tree_model
from finn.transformation.fpgadataflow.hlssynth_ip import HLSSynthIP
from finn.transformation.fpgadataflow.prepare_cppsim import PrepareCppSim
from finn.transformation.fpgadataflow.prepare_ip import PrepareIP
from finn.transformation.fpgadataflow.prepare_rtlsim import PrepareRTLSim
from finn.transformation.fpgadataflow.set_exec_mode import SetExecMode
from finn.transformation.fpgadataflow.set_folding import SetFolding
from finn.transformation.fpgadataflow.specialize_layers import SpecializeLayers
from finn.transformation.fpgadataflow.transpose_decomposition import (
    InferInnerOuterShuffles,
    ShuffleDecomposition,
)
from finn.transformation.general import ApplyConfig
from finn.util.basic import get_watchdog_timeout_cycles, make_build_dir, robust_rmtree
from finn.util.config import extract_model_config_consolidate_shuffles
from finn.util.data_packing import npy_to_rtlsim_input, rtlsim_output_to_npy
from finn.util.vivado import parse_ooc_synth_results
from finn_test_helpers import (
    assert_hls_ii,
    assert_midstream_reset,
    tree_model_test_up_to_rotation,
)

test_fpga_part: str = "xcvc1902-vsva2197-2MP-e-S"
test_synth_clk_period_ns: int = 10


class PytorchShuffle(nn.Module):
    """From pytorch create a reshape and transpose combination
    that can be used for testing"""

    def __init__(
        self,
        transpose_perm: tuple[int],
        reshape1_shape: tuple[int] = None,
        reshape2_shape: tuple[int] = None,
    ) -> None:
        super(PytorchShuffle, self).__init__()
        self.transpose_perm = transpose_perm
        self.reshape1_shape = reshape1_shape
        self.reshape2_shape = reshape2_shape

    def forward(self, x):
        if self.reshape1_shape is not None:
            x = x.reshape(*self.reshape1_shape)
        x = x.permute(*self.transpose_perm)
        if self.reshape2_shape is not None:
            x = x.reshape(*self.reshape2_shape)
        return x


def construct_onnx_model(
    input_shape: tuple[int],
    transpose_perm: tuple[int],
    reshape1_shape: tuple[int],
    reshape2_shape: tuple[int],
    dt: DataType,
) -> ModelWrapper:
    """Creates an ONNX model that can be used for testing
    the shuffle operation compiler integration. Uses the
    pytorch methods in PytorchShuffle to generate the model."""

    model = PytorchShuffle(
        transpose_perm=transpose_perm, reshape1_shape=reshape1_shape, reshape2_shape=reshape2_shape
    )

    with tempfile.NamedTemporaryFile(delete=False, suffix=".onnx") as temp_file:
        model_input = torch.rand(input_shape)
        export_qonnx(model, model_input, temp_file.name, opset_version=17, dynamo=False)
        qonnx_cleanup(temp_file.name, out_file=temp_file.name)

        new_model = ModelWrapper(temp_file.name)
        new_model.set_tensor_datatype(new_model.get_first_global_in(), dt)
        new_model.set_tensor_datatype(new_model.get_first_global_out(), dt)
        new_model.transform(InferShapes())
        new_model.transform(InferDataTypes())
        return new_model
    raise RuntimeError("Error unable to export the ONNX file to the temporary location")


class SetShuffleSIMD(Transformation):
    """Set SIMD parameter and enable waveform generation for all Inner and Outer shuffle nodes."""

    def __init__(self, simd_value, enable_waveforms=False):
        super().__init__()
        self.simd_value = simd_value
        self.enable_waveforms = enable_waveforms

    def apply(self, model):
        for node in model.graph.node:
            if node.op_type in ["Shuffle"] and "finn.custom_op.fpgadataflow" in node.domain:
                inst = getCustomOp(node)
                inst.set_nodeattr("SIMD", self.simd_value)

                # Enable waveform generation for debugging
                if self.enable_waveforms:
                    inst.set_nodeattr("rtlsim_trace", "debug.wdb")
        return model, False


@pytest.mark.parametrize(
    "cpp_shuffle_param",
    [
        {
            "in_shape": (1, 128, 384),  # Shuffle A
            "transpose_in_shape": (1, 128, 12, 32),
            "out_shape": (1, 12, 128, 32),
            "transpose_out_shape": None,
            "perm": (0, 2, 1, 3),
        },
        {
            "in_shape": (1, 128, 384),  # Shuffle B
            "transpose_in_shape": (1, 128, 12, 32),
            "out_shape": (1, 12, 32, 128),
            "transpose_out_shape": None,
            "perm": (0, 2, 3, 1),
        },
        {
            "in_shape": (4, 8, 4),  # Brute Force cannot be simplified into 2D case
            "transpose_in_shape": None,
            "out_shape": (4, 8, 4),
            "transpose_out_shape": None,
            "perm": (2, 1, 0),
        },
        {
            "in_shape": (2, 4, 3),  # Brute Force cannot be simplified into 2D case
            "transpose_in_shape": None,
            "out_shape": (2, 3, 4),
            "transpose_out_shape": None,
            "perm": (0, 2, 1),
        },
        {
            "in_shape": (1, 12, 128, 32),  # Shuffle C
            "transpose_in_shape": None,
            "out_shape": (1, 128, 12, 32),
            "transpose_out_shape": (1, 128, 384),
            "perm": (0, 2, 1, 3),
        },
    ],
)
@pytest.mark.parametrize("datatype", ["INT8", "INT4"])
@pytest.mark.parametrize("simd", ["simd1", "simd2", "simd4"])
@pytest.mark.fpgadataflow
@pytest.mark.vivado
def test_cppsim_shuffle_layer(cpp_shuffle_param, datatype, simd):
    """Checks cppsim of the shuffle_hls layer"""
    dt = DataType[datatype]
    simd = int(simd[-1])
    in_shape = cpp_shuffle_param["in_shape"]

    model = construct_onnx_model(
        input_shape=in_shape,
        transpose_perm=cpp_shuffle_param["perm"],
        reshape1_shape=cpp_shuffle_param["transpose_in_shape"],
        reshape2_shape=cpp_shuffle_param["transpose_out_shape"],
        dt=dt,
    )

    input = gen_finn_dt_tensor(dt, in_shape)
    in_name = model.get_first_global_in()
    out_name = model.get_first_global_out()
    input_t = {in_name: input}

    # Get a reference for the shuffle
    y_ref = oxe.execute_onnx(model, input_t)[out_name]

    # Attempt to build the HLS for this
    model = model.transform(InferShuffle(_filter=lambda *_: True))
    model = model.transform(SpecializeLayers(test_fpga_part))

    model = model.transform(SetShuffleSIMD(simd))
    model = model.transform(ShuffleDecomposition())
    model = model.transform(InferInnerOuterShuffles())
    model = model.transform(SpecializeLayers(test_fpga_part))

    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(GiveReadableTensorNames())

    model = model.transform(SetExecMode("cppsim"))
    model = model.transform(PrepareCppSim())
    model = model.transform(CompileCppSim())

    y_hw = oxe.execute_onnx(model, input_t)[out_name]
    assert np.allclose(y_ref, y_hw), "Model output does not match expected output"


@pytest.mark.parametrize(
    "reshape_transpose_param",
    [
        {
            "in_shape": (1, 768, 14, 14),  # exact SigLIP head dims
            "transpose_in_shape": (1, 768, 196),
            "out_shape": (1, 196, 768),
            "transpose_out_shape": None,
            "perm": (0, 2, 1),
        },
    ],
    ids=["siglip_1x768x14x14"],
)
@pytest.mark.parametrize("datatype", ["INT8"])
@pytest.mark.parametrize("simd", ["simd1"])
@pytest.mark.parametrize("exec_mode", ["cppsim", "rtlsim"])
@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
def test_fused_reshape_inner_transpose(
    reshape_transpose_param, datatype, simd, exec_mode, monkeypatch
):
    """cppsim/rtlsim of a single Reshape+Transpose that fuses into one Shuffle and
    must decompose to a single InnerShuffle operating on the flattened view.

    Guards against the regression where the InnerShuffle was built from the
    physical in_shape (dropping the fused reshape) instead of transpose_in_shape.
    """
    monkeypatch.setenv("LIVENESS_THRESHOLD", "10000000")
    dt = DataType[datatype]
    simd = int(simd[-1])
    in_shape = reshape_transpose_param["in_shape"]
    transpose_in_shape = reshape_transpose_param["transpose_in_shape"]

    model = construct_onnx_model(
        input_shape=in_shape,
        transpose_perm=reshape_transpose_param["perm"],
        reshape1_shape=transpose_in_shape,
        reshape2_shape=reshape_transpose_param["transpose_out_shape"],
        dt=dt,
    )

    input = gen_finn_dt_tensor(dt, in_shape)
    in_name = model.get_first_global_in()
    out_name = model.get_first_global_out()
    input_t = {in_name: input}

    # Reference: the plain Reshape+Transpose ONNX
    y_ref = oxe.execute_onnx(model, input_t)[out_name]

    # Fuse Reshape+Transpose into one Shuffle and confirm the reshape was captured
    # (physical in_shape differs from the shape the transpose acts on).
    model = model.transform(InferShuffle(_filter=lambda *_: True))
    model = model.transform(SpecializeLayers(test_fpga_part))
    shuffle_nodes = [
        n
        for n in model.graph.node
        if n.op_type == "Shuffle" and "finn.custom_op.fpgadataflow" in n.domain
    ]
    assert len(shuffle_nodes) == 1, "expected a single fused Shuffle node"
    shuffle_inst = getCustomOp(shuffle_nodes[0])
    assert list(shuffle_inst.get_nodeattr("in_shape")) == list(in_shape)
    assert list(shuffle_inst.get_nodeattr("transpose_in_shape")) == list(transpose_in_shape)
    assert list(shuffle_inst.get_nodeattr("in_shape")) != list(
        transpose_in_shape
    ), "this test must exercise a FUSED reshape (in_shape != transpose_in_shape)"

    model = model.transform(SetShuffleSIMD(simd))
    model = model.transform(ShuffleDecomposition())
    model = model.transform(InferInnerOuterShuffles())
    model = model.transform(SpecializeLayers(test_fpga_part))

    # A swap-last-two transpose must map to exactly one InnerShuffle (no
    # OuterShuffle), and that InnerShuffle must operate on the flattened
    # transpose_in_shape rather than the physical in_shape.
    inner = [n for n in model.graph.node if n.op_type == "InnerShuffle_rtl"]
    outer = [n for n in model.graph.node if n.op_type == "OuterShuffle_hls"]
    assert len(inner) == 1, "fused reshape + swap-last-two must yield one InnerShuffle"
    assert len(outer) == 0, "no OuterShuffle expected for a pure inner transpose"
    inner_inst = getCustomOp(inner[0])
    # in_shape matches the physical input tensor; the flattened view the
    # transpose acts on is carried separately in transpose_in_shape.
    assert list(inner_inst.get_nodeattr("in_shape")) == list(
        in_shape
    ), "InnerShuffle in_shape must match the physical input tensor"
    assert list(inner_inst.get_nodeattr("transpose_in_shape")) == list(
        transpose_in_shape
    ), "InnerShuffle must carry the flattened transpose_in_shape"
    assert list(inner_inst.get_normal_output_shape()) == list(reshape_transpose_param["out_shape"])

    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(GiveReadableTensorNames())

    model = model.transform(SetExecMode(exec_mode))
    if exec_mode == "cppsim":
        model = model.transform(PrepareCppSim())
        model = model.transform(CompileCppSim())
    elif exec_mode == "rtlsim":
        model = model.transform(PrepareIP(test_fpga_part, test_synth_clk_period_ns))
        model = model.transform(HLSSynthIP())
        model = model.transform(PrepareRTLSim())
    else:
        raise ValueError(f"unknown exec_mode {exec_mode}")

    y_hw = oxe.execute_onnx(model, input_t)[out_name]
    assert np.allclose(y_ref, y_hw), "Model output does not match expected output"


@pytest.mark.parametrize(
    "shuffle_param",
    [
        {
            "in_shape": (1, 128, 384),  # Shuffle A
            "transpose_in_shape": (1, 128, 12, 32),
            "out_shape": (1, 12, 128, 32),
            "transpose_out_shape": None,
            "perm": (0, 2, 1, 3),
        },
        {
            "in_shape": (1, 12, 128, 32),  # Shuffle C
            "transpose_in_shape": None,
            "out_shape": (1, 128, 12, 32),
            "transpose_out_shape": (1, 128, 384),
            "perm": (0, 2, 1, 3),
        },
        {
            "in_shape": (128, 384),  # pTranspose Test
            "transpose_in_shape": None,
            "out_shape": (384, 128),
            "transpose_out_shape": None,
            "perm": (1, 0),
        },
        {
            "in_shape": (32, 16, 8, 12),  # Mixed Transpose test
            "transpose_in_shape": None,
            "out_shape": (8, 12, 32, 16),
            "transpose_out_shape": None,
            "perm": (2, 3, 0, 1),
        },
        {
            "in_shape": (2, 2, 12, 8),
            "transpose_in_shape": None,
            "out_shape": (2, 2, 8, 12),
            "transpose_out_shape": None,
            "perm": (0, 1, 3, 2),
        },
        {
            "in_shape": (32, 16, 12, 8),  # Mixed Transpose test
            "transpose_in_shape": None,
            "out_shape": (8, 12, 16, 32),
            "transpose_out_shape": None,
            "perm": (3, 2, 1, 0),
        },
        {
            "in_shape": (64, 256),
            "transpose_in_shape": None,
            "out_shape": (256, 64),
            "transpose_out_shape": None,
            "perm": (1, 0),
        },
        {
            "in_shape": (512, 128),
            "transpose_in_shape": None,
            "out_shape": (128, 512),
            "transpose_out_shape": None,
            "perm": (1, 0),
        },
        {
            "in_shape": (256, 512),
            "transpose_in_shape": None,
            "out_shape": (512, 256),
            "transpose_out_shape": None,
            "perm": (1, 0),
        },
        {
            "in_shape": (8, 16, 32),
            "transpose_in_shape": None,
            "out_shape": (32, 16, 8),
            "transpose_out_shape": None,
            "perm": (2, 1, 0),
        },
        {
            "in_shape": (4, 64, 128),
            "transpose_in_shape": None,
            "out_shape": (64, 4, 128),
            "transpose_out_shape": None,
            "perm": (1, 0, 2),
        },
        {
            "in_shape": (16, 8, 64),
            "transpose_in_shape": None,
            "out_shape": (64, 16, 8),
            "transpose_out_shape": None,
            "perm": (2, 0, 1),
        },
        {
            "in_shape": (8, 8, 8, 8),
            "transpose_in_shape": None,
            "out_shape": (8, 8, 8, 8),
            "transpose_out_shape": None,
            "perm": (3, 1, 0, 2),
        },
        {
            "in_shape": (4, 8, 16, 32),
            "transpose_in_shape": None,
            "out_shape": (16, 32, 4, 8),
            "transpose_out_shape": None,
            "perm": (2, 3, 0, 1),
        },
        {
            "in_shape": (1, 256, 192),
            "transpose_in_shape": (1, 256, 6, 32),
            "out_shape": (1, 6, 256, 32),
            "transpose_out_shape": (1, 6, 8192),
            "perm": (0, 2, 1, 3),
        },
        {
            "in_shape": (1, 64, 512),
            "transpose_in_shape": (1, 64, 16, 32),
            "out_shape": (1, 16, 64, 32),
            "transpose_out_shape": None,
            "perm": (0, 2, 1, 3),
        },
        {
            "in_shape": (2, 32, 128),
            "transpose_in_shape": (2, 32, 4, 32),
            "out_shape": (2, 4, 32, 32),
            "transpose_out_shape": (2, 4, 1024),
            "perm": (0, 2, 1, 3),
        },
        {
            "in_shape": (4, 4),
            "transpose_in_shape": None,
            "out_shape": (4, 4),
            "transpose_out_shape": None,
            "perm": (1, 0),
        },
        {
            "in_shape": (1, 8, 8),
            "transpose_in_shape": None,
            "out_shape": (8, 1, 8),
            "transpose_out_shape": None,
            "perm": (1, 0, 2),
        },
        {
            "in_shape": (8, 128, 256),
            "transpose_in_shape": None,
            "out_shape": (256, 128, 8),
            "transpose_out_shape": None,
            "perm": (2, 1, 0),
        },
        {
            "in_shape": (6, 12, 18, 24),
            "transpose_in_shape": None,
            "out_shape": (18, 6, 24, 12),
            "transpose_out_shape": None,
            "perm": (2, 0, 3, 1),
        },
        {
            "in_shape": (7, 12, 16),
            "transpose_in_shape": None,
            "out_shape": (16, 7, 12),
            "transpose_out_shape": None,
            "perm": (2, 0, 1),
        },
        {
            "in_shape": (5, 10, 15, 20),
            "transpose_in_shape": None,
            "out_shape": (15, 20, 5, 10),
            "transpose_out_shape": None,
            "perm": (2, 3, 0, 1),
        },
        {
            "in_shape": (256, 128),
            "transpose_in_shape": None,
            "out_shape": (128, 256),
            "transpose_out_shape": None,
            "perm": (1, 0),
        },
        {
            "in_shape": (64, 96),
            "transpose_in_shape": None,
            "out_shape": (96, 64),
            "transpose_out_shape": None,
            "perm": (1, 0),
        },
        {
            "in_shape": (1, 96, 128),
            "transpose_in_shape": (1, 96, 4, 32),
            "out_shape": (1, 4, 96, 32),
            "transpose_out_shape": (1, 4, 3072),
            "perm": (0, 2, 1, 3),
        },
        {
            "in_shape": (4, 48, 64),
            "transpose_in_shape": (4, 48, 4, 16),
            "out_shape": (4, 4, 48, 16),
            "transpose_out_shape": (4, 4, 768),
            "perm": (0, 2, 1, 3),
        },
        {
            "in_shape": (8, 32, 64, 16),
            "transpose_in_shape": None,
            "out_shape": (64, 8, 16, 32),
            "transpose_out_shape": None,
            "perm": (2, 0, 3, 1),
        },
        {
            "in_shape": (3, 6, 9, 12),
            "transpose_in_shape": None,
            "out_shape": (9, 12, 3, 6),
            "transpose_out_shape": None,
            "perm": (2, 3, 0, 1),
        },
    ],
)
@pytest.mark.parametrize("datatype", ["INT8"])
@pytest.mark.parametrize("simd", ["simd2", "simd4"])
@pytest.mark.fpgadataflow
@pytest.mark.slow
@pytest.mark.vivado
def test_rtlsim_shuffle_layer(shuffle_param, datatype, simd, monkeypatch):
    """Checks rtlsim of the shuffle_hls layer"""
    monkeypatch.setenv("LIVENESS_THRESHOLD", "10000000")
    dt = DataType[datatype]
    simd = int(simd[-1])
    in_shape = shuffle_param["in_shape"]

    model = construct_onnx_model(
        input_shape=in_shape,
        transpose_perm=shuffle_param["perm"],
        reshape1_shape=shuffle_param["transpose_in_shape"],
        reshape2_shape=shuffle_param["transpose_out_shape"],
        dt=dt,
    )

    input = gen_finn_dt_tensor(dt, in_shape)
    in_name = model.get_first_global_in()
    out_name = model.get_first_global_out()
    input_t = {in_name: input}

    # Get a reference for the shuffle
    y_ref = oxe.execute_onnx(model, input_t)[out_name]

    # Attempt to build the HLS/RTL for this
    model = model.transform(InferShuffle(_filter=lambda *_: True))
    model = model.transform(SpecializeLayers(test_fpga_part))
    model = model.transform(SetShuffleSIMD(simd, enable_waveforms=True))

    model = model.transform(ShuffleDecomposition())
    model = model.transform(InferInnerOuterShuffles())
    model = model.transform(SpecializeLayers(test_fpga_part))

    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(GiveReadableTensorNames())

    model = model.transform(SetExecMode("rtlsim"))
    model = model.transform(PrepareIP(test_fpga_part, test_synth_clk_period_ns))
    model = model.transform(HLSSynthIP())
    model = model.transform(PrepareRTLSim())

    y_hw = oxe.execute_onnx(model, input_t)[out_name]
    assert np.allclose(y_ref, y_hw), "Model output does not match expected output"

    for node in model.graph.node:
        inst = getCustomOp(node)
        cycles_rtlsim = inst.get_nodeattr("cycles_rtlsim")
        exp_cycles_dict = model.analysis(exp_cycles_per_layer)
        exp_cycles = exp_cycles_dict[node.name]
        assert np.isclose(exp_cycles, cycles_rtlsim, atol=10)
        assert exp_cycles != 0
        if node.op_type == "OuterShuffle_hls":
            assert_hls_ii(inst)


@pytest.mark.parametrize("ram_style", ["ultra", "block"])
@pytest.mark.fpgadataflow
@pytest.mark.slow
@pytest.mark.vivado
def test_rtlsim_outer_shuffle_ram_style(ram_style, monkeypatch):
    """rtlsim of an OuterShuffle whose reorder buffer is bound to URAM or BRAM.

    A (1, 64, 24, 32) transpose needs a 65536-word buffer: deep enough for an
    explicit URAM binding to occupy several URAMs, yet well below the 262144
    words beyond which the memory cascade lowers the II. It replaces a
    (1, 1024, 24, 32) case whose 1M-word buffer HLS put into URAM at II=9.
    """
    monkeypatch.setenv("LIVENESS_THRESHOLD", "10000000")
    dt = DataType["INT8"]
    in_shape = (1, 64, 768)
    model = construct_onnx_model(
        input_shape=in_shape,
        transpose_perm=(0, 2, 1, 3),
        reshape1_shape=(1, 64, 24, 32),
        reshape2_shape=None,
        dt=dt,
    )
    input_t = {model.get_first_global_in(): gen_finn_dt_tensor(dt, in_shape)}
    out_name = model.get_first_global_out()
    y_ref = oxe.execute_onnx(model, input_t)[out_name]

    model = model.transform(InferShuffle(_filter=lambda *_: True))
    model = model.transform(SpecializeLayers(test_fpga_part))
    model = model.transform(SetShuffleSIMD(2))
    model = model.transform(ShuffleDecomposition())
    model = model.transform(InferInnerOuterShuffles())
    model = model.transform(SpecializeLayers(test_fpga_part))
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(GiveReadableTensorNames())

    outer = [n for n in model.graph.node if n.op_type == "OuterShuffle_hls"]
    assert len(outer) == 1, "expected exactly one OuterShuffle_hls node"
    op = getCustomOp(outer[0])
    op.set_nodeattr("ram_style", ram_style)
    assert op.get_buffer_depth() == 65536
    assert op.get_input_gen_ii() == 1

    model = model.transform(SetExecMode("rtlsim"))
    model = model.transform(PrepareIP(test_fpga_part, test_synth_clk_period_ns))
    model = model.transform(HLSSynthIP())
    model = model.transform(PrepareRTLSim())

    # the buffer landed in the requested memory resource (the transformations
    # copy the model, so look the node up again)
    outer_name = outer[0].name
    op = getCustomOp(model.get_node_from_name(outer_name))
    report_dir = os.path.join(
        op.get_nodeattr("code_gen_dir_ipgen"), f"project_{outer_name}/sol1/syn/report"
    )
    rows = []
    for rpt in os.listdir(report_dir):
        with open(os.path.join(report_dir, rpt)) as f:
            rows += [line.split("|") for line in f if line.strip().startswith("|reorder_gen_buf_U")]
    assert len(rows) > 0, "no buffer memory found in the HLS reports"
    bram, uram = int(rows[0][3]), int(rows[0][6])
    if ram_style == "ultra":
        assert uram > 0 and bram == 0, f"expected URAM only, got BRAM={bram} URAM={uram}"
    else:
        assert bram > 0 and uram == 0, f"expected BRAM only, got BRAM={bram} URAM={uram}"

    y_hw = oxe.execute_onnx(model, input_t)[out_name]
    assert np.allclose(y_ref, y_hw), "Model output does not match expected output"

    exp_cycles_dict = model.analysis(exp_cycles_per_layer)
    for node in model.graph.node:
        cycles_rtlsim = getCustomOp(node).get_nodeattr("cycles_rtlsim")
        assert np.isclose(exp_cycles_dict[node.name], cycles_rtlsim, atol=10)
        if node.op_type == "OuterShuffle_hls":
            assert_hls_ii(getCustomOp(node))


@pytest.mark.fpgadataflow
@pytest.mark.slow
@pytest.mark.vivado
def test_rtlsim_outer_shuffle_deep_buffer(monkeypatch):
    """rtlsim of an OuterShuffle whose reorder buffer HLS maps to a URAM cascade.

    A (1, 512, 24, 32) transpose at SIMD=2 needs 524288 words, beyond the
    262144 at which HLS builds a latency-pipelined memory cascade by itself.
    input_gen reads such buffers ahead (finn-hlslib 5f0aec0), so the node must
    still run at II=1 -- formerly it dropped to II=5.
    """
    monkeypatch.setenv("LIVENESS_THRESHOLD", "10000000")
    dt = DataType["INT8"]
    in_shape = (1, 512, 768)
    model = construct_onnx_model(
        input_shape=in_shape,
        transpose_perm=(0, 2, 1, 3),
        reshape1_shape=(1, 512, 24, 32),
        reshape2_shape=None,
        dt=dt,
    )
    input_t = {model.get_first_global_in(): gen_finn_dt_tensor(dt, in_shape)}
    out_name = model.get_first_global_out()
    y_ref = oxe.execute_onnx(model, input_t)[out_name]

    model = model.transform(InferShuffle(_filter=lambda *_: True))
    model = model.transform(SpecializeLayers(test_fpga_part))
    model = model.transform(SetShuffleSIMD(2))
    model = model.transform(ShuffleDecomposition())
    model = model.transform(InferInnerOuterShuffles())
    model = model.transform(SpecializeLayers(test_fpga_part))
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(GiveReadableTensorNames())

    outer = [n for n in model.graph.node if n.op_type == "OuterShuffle_hls"]
    assert len(outer) == 1, "expected exactly one OuterShuffle_hls node"
    outer_name = outer[0].name
    op = getCustomOp(outer[0])
    assert op.get_nodeattr("ram_style") == "auto"
    assert op.get_buffer_depth() == 524288

    model = model.transform(SetExecMode("rtlsim"))
    model = model.transform(PrepareIP(test_fpga_part, test_synth_clk_period_ns))
    model = model.transform(HLSSynthIP())
    model = model.transform(PrepareRTLSim())

    # HLS put the buffer into URAM by itself
    op = getCustomOp(model.get_node_from_name(outer_name))
    report_dir = os.path.join(
        op.get_nodeattr("code_gen_dir_ipgen"), f"project_{outer_name}/sol1/syn/report"
    )
    rows = []
    for rpt in os.listdir(report_dir):
        with open(os.path.join(report_dir, rpt)) as f:
            rows += [line.split("|") for line in f if line.strip().startswith("|reorder_gen_buf_U")]
    assert len(rows) > 0, "no buffer memory found in the HLS reports"
    assert int(rows[0][6]) > 0, "expected the deep buffer in URAM"

    y_hw = oxe.execute_onnx(model, input_t)[out_name]
    assert np.allclose(y_ref, y_hw), "Model output does not match expected output"

    exp_cycles_dict = model.analysis(exp_cycles_per_layer)
    for node in model.graph.node:
        cycles_rtlsim = getCustomOp(node).get_nodeattr("cycles_rtlsim")
        assert np.isclose(
            exp_cycles_dict[node.name], cycles_rtlsim, atol=10
        ), f"{node.name}: expected {exp_cycles_dict[node.name]}, rtlsim {cycles_rtlsim}"
        if node.op_type == "OuterShuffle_hls":
            assert_hls_ii(getCustomOp(node))


@pytest.mark.parametrize(
    "shuffle_sip_param",
    [
        {
            "in_shape": (1, 128, 384),  # Shuffle A
            "transpose_in_shape": (1, 128, 12, 32),
            "out_shape": (1, 12, 128, 32),
            "transpose_out_shape": None,
            "perm": (0, 2, 1, 3),
        },
        {
            "in_shape": (1, 12, 128, 32),  # Shuffle C
            "transpose_in_shape": None,
            "out_shape": (1, 128, 12, 32),
            "transpose_out_shape": (1, 128, 384),
            "perm": (0, 2, 1, 3),
        },
        {
            "in_shape": (128, 384),  # pTranspose Test
            "transpose_in_shape": None,
            "out_shape": (384, 128),
            "transpose_out_shape": None,
            "perm": (1, 0),
        },
        {
            "in_shape": (32, 16, 8, 12),  # Mixed Transpose test
            "transpose_in_shape": None,
            "out_shape": (8, 12, 32, 16),
            "transpose_out_shape": None,
            "perm": (2, 3, 0, 1),
        },
        {
            "in_shape": (2, 2, 12, 8),
            "transpose_in_shape": None,
            "out_shape": (2, 2, 8, 12),
            "transpose_out_shape": None,
            "perm": (0, 1, 3, 2),
        },
        {
            "in_shape": (32, 16, 12, 8),  # Mixed Transpose test
            "transpose_in_shape": None,
            "out_shape": (8, 12, 16, 32),
            "transpose_out_shape": None,
            "perm": (3, 2, 1, 0),
        },
    ],
)
@pytest.mark.parametrize("datatype", ["INT8"])
@pytest.mark.parametrize("simd", ["simd2", "simd4"])
@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
def test_stitched_ip_shuffle_layer(shuffle_sip_param, datatype, simd, monkeypatch):
    """Build stitched IP for shuffle layer tests and save results for buffer analysis"""
    monkeypatch.setenv("LIVENESS_THRESHOLD", "10000000")
    dt = DataType[datatype]
    simd = int(simd[-1])
    in_shape = shuffle_sip_param["in_shape"]

    model = construct_onnx_model(
        input_shape=in_shape,
        transpose_perm=shuffle_sip_param["perm"],
        reshape1_shape=shuffle_sip_param["transpose_in_shape"],
        reshape2_shape=shuffle_sip_param["transpose_out_shape"],
        dt=dt,
    )

    input = gen_finn_dt_tensor(dt, in_shape)
    in_name = model.get_first_global_in()
    out_name = model.get_first_global_out()
    input_t = {in_name: input}

    # Get a reference for the shuffle
    y_ref = oxe.execute_onnx(model, input_t)[out_name]

    model = model.transform(InferShuffle(_filter=lambda *_: True))
    model = model.transform(SpecializeLayers(test_fpga_part))
    model = model.transform(SetShuffleSIMD(simd))

    model = model.transform(ShuffleDecomposition())
    model = model.transform(InferInnerOuterShuffles())
    model = model.transform(SpecializeLayers(test_fpga_part))

    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(GiveReadableTensorNames())

    model = model.transform(PrepareIP(test_fpga_part, test_synth_clk_period_ns))
    model = model.transform(HLSSynthIP())

    model = model.transform(CreateStitchedIP(test_fpga_part, test_synth_clk_period_ns))

    model.set_metadata_prop("exec_mode", "rtlsim")
    y_hw = oxe.execute_onnx(model, input_t)[out_name]

    assert np.allclose(y_ref, y_hw), "Model output does not match expected output"


# SIMD set manually or by SetFolding (the Shuffle is still a generic layer there)
@pytest.mark.parametrize("fold_with", ["manual", "set_folding"])
# decomposed Shuffle in the top-level graph, or inside a subgraph like a FINNLoop body
@pytest.mark.parametrize("nesting", ["top", "subgraph"])
@pytest.mark.fpgadataflow
def test_shuffle_config_consolidation(fold_with, nesting):
    dt = DataType["INT8"]
    model = construct_onnx_model(
        input_shape=(32, 16, 8, 12),
        transpose_perm=(2, 3, 0, 1),
        reshape1_shape=None,
        reshape2_shape=None,
        dt=dt,
    )

    model = model.transform(InferShuffle(_filter=lambda *_: True))
    model = model.transform(SpecializeLayers(test_fpga_part))

    if fold_with == "manual":
        model = model.transform(SetShuffleSIMD(4))
        expected_simd = 4
    else:
        # target below the SIMD=1 cycle count, so SetFolding has to raise the SIMD
        shuffle = getCustomOp(model.get_nodes_by_op_type("Shuffle")[0])
        target_cycles = shuffle.get_exp_cycles() // 3
        model = model.transform(
            SetFolding(target_cycles_per_frame=target_cycles, two_pass_relaxation=False)
        )
        shuffle = getCustomOp(model.get_nodes_by_op_type("Shuffle")[0])
        expected_simd = shuffle.get_nodeattr("SIMD")
        # SIMD must divide the innermost input (12) and output (16) dimension
        assert expected_simd > 1 and 12 % expected_simd == 0 and 16 % expected_simd == 0
        assert shuffle.get_exp_cycles() < target_cycles

    original_shuffle_name = None
    for node in model.graph.node:
        if node.op_type == "Shuffle" and "finn.custom_op.fpgadataflow" in node.domain:
            original_shuffle_name = node.name
            break

    model = model.transform(ShuffleDecomposition())
    model = model.transform(InferInnerOuterShuffles())
    model = model.transform(SpecializeLayers(test_fpga_part))
    model = model.transform(GiveUniqueNodeNames())

    decomposed_nodes = []
    for node in model.graph.node:
        if node.op_type in ["InnerShuffle_rtl", "OuterShuffle_hls"]:
            decomposed_nodes.append(node.name)
            orig_name = getCustomOp(node).get_nodeattr("original_node_name")
            assert orig_name == original_shuffle_name

    assert len(decomposed_nodes) > 0

    prefix = ""
    if nesting == "subgraph":
        # Wrap the decomposed graph as a graph attribute, as a FINNLoop holds its
        # body. Config keys inside are prefixed <node>_<attr>_ (ApplyConfig's
        # hierarchical convention).
        cond = helper.make_tensor_value_info("cond", TensorProto.BOOL, [])
        out = model.graph.output[0]
        wrapper = helper.make_node(
            "If",
            ["cond"],
            [out.name],
            name="Wrapper_0",
            then_branch=model.graph,
            else_branch=model.graph,
        )
        graph = helper.make_graph([wrapper], "wrapper", [cond], [out])
        model = ModelWrapper(qonnx_make_model(graph))
        prefix = "Wrapper_0_then_branch_"

    test_dir = make_build_dir("test_shuffle_config_")
    consolidated_file = os.path.join(test_dir, "consolidated.json")
    extract_model_config_consolidate_shuffles(
        model, consolidated_file, ["SIMD"], apply_to_subgraphs=True
    )

    with open(consolidated_file, "r") as f:
        consolidated_config = json.load(f)

    assert prefix + original_shuffle_name in consolidated_config
    assert consolidated_config[prefix + original_shuffle_name]["SIMD"] == expected_simd
    for decomposed_name in decomposed_nodes:
        assert prefix + decomposed_name not in consolidated_config
    robust_rmtree(test_dir)


@pytest.mark.fpgadataflow
def test_outer_shuffle_exp_cycles_without_vivado(monkeypatch):
    """get_exp_cycles must work for estimate-only builds with no Vivado configured.

    The estimate does not depend on the Vivado version: input_gen reads even
    buffers deeper than 262144 words (memory cascades) at II=1. So it is the same
    without Vivado, and needs no warning.
    """
    dt = DataType["INT8"]

    def outer_shuffles(in_shape, reshape1_shape):
        model = construct_onnx_model(
            input_shape=in_shape,
            transpose_perm=(0, 2, 1, 3),
            reshape1_shape=reshape1_shape,
            reshape2_shape=None,
            dt=dt,
        )
        model = model.transform(InferShuffle(_filter=lambda *_: True))
        model = model.transform(SpecializeLayers(test_fpga_part))
        model = model.transform(ShuffleDecomposition())
        model = model.transform(InferInnerOuterShuffles())
        model = model.transform(SpecializeLayers(test_fpga_part))
        model = model.transform(GiveUniqueNodeNames())
        nodes = [getCustomOp(n) for n in model.graph.node if n.op_type == "OuterShuffle_hls"]
        assert len(nodes) > 0, "expected at least one OuterShuffle_hls node"
        return nodes

    shallow = outer_shuffles((1, 128, 384), (1, 128, 12, 32))
    monkeypatch.setenv("XILINX_VIVADO", "/tools/Xilinx/Vivado/2024.2")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        expected_cycles = [op.get_exp_cycles() for op in shallow]

    monkeypatch.delenv("XILINX_VIVADO", raising=False)
    for op, expected in zip(shallow, expected_cycles):
        assert op.get_buffer_depth() <= 262144
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cycles = op.get_exp_cycles()
        assert isinstance(cycles, int)
        assert cycles > 0
        assert cycles == expected

    # A 524288-word buffer, read ahead by input_gen: II=1 (no cycle simulation)
    deep = outer_shuffles((1, 512, 768), (1, 512, 24, 32))[0]
    deep.set_nodeattr("SIMD", 2)
    assert deep.get_buffer_depth() == 524288
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert deep.get_input_gen_ii() == 1


@pytest.mark.fpgadataflow
@pytest.mark.slow
@pytest.mark.vivado
def test_outer_shuffle_hls_midstream_reset(monkeypatch):
    """OuterShuffle_hls restarts cleanly from a reset in the middle of a frame."""
    monkeypatch.setenv("LIVENESS_THRESHOLD", "10000000")
    dt = DataType["INT8"]
    in_shape = (1, 8, 48)
    model = construct_onnx_model(
        input_shape=in_shape,
        transpose_perm=(0, 2, 1, 3),
        reshape1_shape=(1, 8, 6, 8),
        reshape2_shape=None,
        dt=dt,
    )
    input_t = {model.get_first_global_in(): gen_finn_dt_tensor(dt, in_shape)}
    out_name = model.get_first_global_out()
    y_ref = oxe.execute_onnx(model, input_t)[out_name]

    model = model.transform(InferShuffle(_filter=lambda *_: True))
    model = model.transform(SpecializeLayers(test_fpga_part))
    model = model.transform(SetShuffleSIMD(2))
    model = model.transform(ShuffleDecomposition())
    model = model.transform(InferInnerOuterShuffles())
    model = model.transform(SpecializeLayers(test_fpga_part))
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(GiveReadableTensorNames())
    assert len(model.get_nodes_by_op_type("OuterShuffle_hls")) == 1
    model = model.transform(SetExecMode("rtlsim"))
    model = model.transform(PrepareIP(test_fpga_part, test_synth_clk_period_ns))
    model = model.transform(HLSSynthIP())
    model = model.transform(PrepareRTLSim())

    y_hw = oxe.execute_onnx(model, input_t)[out_name]
    assert np.array_equal(y_hw, y_ref), "Model output does not match expected output"
    assert_midstream_reset(model, "OuterShuffle_hls", input_t, y_ref)


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
def test_inner_shuffle_rtlsim_withheld_final_word(monkeypatch):
    """With the final input word withheld, exactly the output words that do not
    need it leave; the rest follow once it arrives."""
    monkeypatch.setenv("LIVENESS_THRESHOLD", "10000000")
    if not finnxsi.is_available():
        pytest.skip("finn_xsi (XSI rtlsim) not available")

    simd = 2
    dt = DataType["UINT8"]
    in_shape = (1, 4, 4)
    model = construct_onnx_model(
        input_shape=in_shape,
        transpose_perm=(0, 2, 1),
        reshape1_shape=None,
        reshape2_shape=None,
        dt=dt,
    )
    model = model.transform(InferShuffle(_filter=lambda *_: True))
    model = model.transform(SpecializeLayers(test_fpga_part))
    model = model.transform(SetShuffleSIMD(simd))
    model = model.transform(ShuffleDecomposition())
    model = model.transform(InferInnerOuterShuffles())
    model = model.transform(SpecializeLayers(test_fpga_part))
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(GiveReadableTensorNames())
    model = model.transform(SetExecMode("rtlsim"))
    model = model.transform(PrepareIP(test_fpga_part, test_synth_clk_period_ns))
    model = model.transform(HLSSynthIP())
    model = model.transform(PrepareRTLSim())

    inst = getCustomOp(model.get_nodes_by_op_type("InnerShuffle_rtl")[0])
    in_folded = inst.get_folded_input_shape(0)
    frame = np.arange(16, dtype=np.float32).reshape(in_folded)
    packed_frame = npy_to_rtlsim_input(
        frame,
        inst.get_input_datatype(0),
        inst.get_instream_width(0),
    )

    out_folded = inst.get_folded_output_shape(0)
    expected = npy_to_rtlsim_input(
        frame.reshape(in_shape).transpose(0, 2, 1).reshape(out_folded),
        inst.get_output_datatype(0),
        inst.get_outstream_width(0),
    )
    spec = inst.get_input_gen_spec()
    need = spec.reads(1).max(axis=1) // spec.i
    ready = int(np.argmax(need == len(packed_frame) - 1))
    assert 0 < ready < len(expected)

    sim = inst.get_rtlsim()
    try:
        inst.reset_rtlsim(sim)
        sim.stream_input("in0_V", (f"{value:x}" for value in packed_frame[:-1]))
        out_buf = sim.collect_output("out0_V", len(expected))
        assert sim.run(64), "output completed without the final input word"
        got = [int(v, base=16) for v in out_buf]
        assert got == list(expected[:ready])

        sim.stream_input("in0_V", iter([f"{packed_frame[-1]:x}"]))
        assert not sim.run(64), "output incomplete after the final input word"
        got = [int(v, base=16) for v in out_buf]
        assert got == list(expected)
    finally:
        inst.close_rtlsim(sim)


@pytest.mark.parametrize("throttle", [(float("inf"), 0), (1, 15)], ids=["backtoback", "bursty"])
@pytest.mark.fpgadataflow
@pytest.mark.vivado
def test_inner_shuffle_rtl_bursty(throttle, monkeypatch):
    monkeypatch.setenv("LIVENESS_THRESHOLD", "10000000")
    if not finnxsi.is_available():
        pytest.skip("finn_xsi (XSI rtlsim) not available")

    SIMD = 4
    dt = DataType["INT8"]
    in_shape = (4, 8, 8)  # (N frames, rows, cols); transpose swaps rows/cols

    model = construct_onnx_model(
        input_shape=in_shape,
        transpose_perm=(0, 2, 1),
        reshape1_shape=None,
        reshape2_shape=None,
        dt=dt,
    )

    x = gen_finn_dt_tensor(dt, in_shape)
    in_name = model.get_first_global_in()
    out_name = model.get_first_global_out()
    y_ref = oxe.execute_onnx(model, {in_name: x})[out_name]

    model = model.transform(InferShuffle(_filter=lambda *_: True))
    model = model.transform(SpecializeLayers(test_fpga_part))
    model = model.transform(SetShuffleSIMD(SIMD))
    model = model.transform(ShuffleDecomposition())
    model = model.transform(InferInnerOuterShuffles())
    model = model.transform(SpecializeLayers(test_fpga_part))
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(GiveReadableTensorNames())

    model = model.transform(SetExecMode("rtlsim"))
    model = model.transform(PrepareIP(test_fpga_part, test_synth_clk_period_ns))
    model = model.transform(HLSSynthIP())
    model = model.transform(PrepareRTLSim())

    inst = getCustomOp(model.get_nodes_by_op_type("InnerShuffle_rtl")[0])

    in_dt, in_w, in_folded = (
        inst.get_input_datatype(0),
        inst.get_instream_width(0),
        inst.get_folded_input_shape(0),
    )
    out_dt, out_w, out_folded = (
        inst.get_output_datatype(0),
        inst.get_outstream_width(0),
        inst.get_folded_output_shape(0),
    )
    out_normal = tuple(inst.get_normal_output_shape(0))
    num_out = inst.get_number_output_values()

    packed_in = npy_to_rtlsim_input(np.asarray(x, dtype=np.float32).reshape(in_folded), in_dt, in_w)
    hex_in = map(lambda v: f"{v:0x}", packed_in)

    sim = inst.get_rtlsim()
    liveness = get_watchdog_timeout_cycles(inst.get_exp_cycles())
    try:
        inst.reset_rtlsim(sim)
        sim.stream_input("in0_V", hex_in, throttle=throttle)
        out_buf = sim.collect_output(
            "out0_V", num_out, watchdog=sim.create_watchdog("out0_V timeout", liveness)
        )
        assert not sim.run(), "rtlsim watchdog timed out"
        packed_out = [int(v, base=16) for v in out_buf]
    finally:
        inst.close_rtlsim(sim)

    got = rtlsim_output_to_npy(packed_out, None, out_dt, out_folded, out_w, out_dt.bitwidth())
    got = np.asarray(got, dtype=np.float32).reshape(out_normal)

    assert got.shape == y_ref.shape, "shape %s != ref %s" % (got.shape, y_ref.shape)
    assert np.allclose(got, y_ref), (
        "InnerShuffle_rtl output does not match reference transpose (throttle=%s): "
        "a read overtook its write on the ping-pong page" % (throttle,)
    )


@pytest.mark.parametrize(
    "tav_param",
    [
        {  # a 2D transpose: one InnerShuffle
            "in_shape": (2, 2, 12, 8),
            "transpose_in_shape": None,
            "transpose_out_shape": None,
            "perm": (0, 1, 3, 2),
        },
        {  # an outer permutation: one OuterShuffle
            "in_shape": (1, 128, 384),
            "transpose_in_shape": (1, 128, 12, 32),
            "transpose_out_shape": None,
            "perm": (0, 2, 1, 3),
        },
        {  # a plain 2D transpose, where the whole frame is one page
            "in_shape": (128, 384),
            "transpose_in_shape": None,
            "transpose_out_shape": None,
            "perm": (1, 0),
        },
        {  # an OuterShuffle whose buffer is exactly one frame
            "in_shape": (8, 32, 16),
            "transpose_in_shape": None,
            "transpose_out_shape": None,
            "perm": (1, 0, 2),
        },
        {  # an OuterShuffle small enough that one turn of each phase carries
            # the whole surplus
            "in_shape": (1, 4, 8, 4),
            "transpose_in_shape": None,
            "transpose_out_shape": None,
            "perm": (0, 2, 1, 3),
        },
    ],
)
@pytest.mark.parametrize("simd", [2, 4])
@pytest.mark.fpgadataflow
@pytest.mark.slow
@pytest.mark.vivado
@pytest.mark.node_tree_modeling
def test_shuffle_tree_model(tav_param, simd, monkeypatch):
    """The shuffle tree models against their rtlsim token access vectors.

    Compared up to a shared rotation: neither schedule models the phase the
    recorded window opens at, only the transactions and their spacing.
    """
    monkeypatch.setenv("LIVENESS_THRESHOLD", "10000000")
    model = construct_onnx_model(
        input_shape=tav_param["in_shape"],
        transpose_perm=tav_param["perm"],
        reshape1_shape=tav_param["transpose_in_shape"],
        reshape2_shape=tav_param["transpose_out_shape"],
        dt=DataType["INT8"],
    )
    model = model.transform(InferShuffle(_filter=lambda *_: True))
    model = model.transform(SpecializeLayers(test_fpga_part))
    model = model.transform(SetShuffleSIMD(simd))
    model = model.transform(ShuffleDecomposition())
    model = model.transform(InferInnerOuterShuffles())
    model = model.transform(SpecializeLayers(test_fpga_part))
    model = model.transform(GiveUniqueNodeNames())

    if len(model.graph.node) != 1:
        pytest.skip("tree model test characterizes a single node")

    node_details = ("Shuffle", model.graph.node[0].op_type, tuple(tav_param["in_shape"]), simd)
    # The token counts are what FIFO sizing integrates, so the volume budget is
    # tight. The length one is not: rtlsim's period carries a share of the
    # one-time page fill, which is a whole frame when the frame is a single page.
    max_allowed_volume_frac = 0.01
    volume_const = 4
    max_allowed_length_frac = 0.10
    if node_details[1].startswith(("OuterShuffle", "InnerShuffle_rtl")):
        # Their stall-free buffers (input_gen sizing) keep the steady-state
        # period at exactly one frame, while rtlsim's period, a fifth of 5
        # frames' cycles, also carries a fifth of the wind-up: the transpose
        # latency, which stays below one frame. So rtlsim runs long by up to a
        # fifth of the model's period, i.e. 1/6 of its own length.
        max_allowed_length_frac = 0.17
    length_const = 16

    assert tree_model_test_up_to_rotation(
        model,
        node_details,
        test_fpga_part,
        test_synth_clk_period_ns,
        max_allowed_volume_frac,
        max_allowed_length_frac,
        volume_const,
        length_const,
    ), "shuffle characterized TAV does not match RTLsim'd one!"


@pytest.mark.parametrize(
    "declining_param",
    [
        # a 64-word buffer for a 96-word frame (the library's stall-free sizing)
        {"in_shape": (4, 6, 2, 4), "perm": (0, 2, 1, 3)},
        {"in_shape": (8, 16, 12, 32), "perm": (0, 2, 1, 3)},
    ],
)
@pytest.mark.fpgadataflow
def test_outer_shuffle_tree_model_declines_small_buffer(declining_param):
    """A reorder buffer under one frame is a regime the schedule does not cover.

    There the writer waits on the free pointer of its own frame rather than the
    previous one, several times over, so a period stops being one wait of each
    kind. the tree model must decline and let the node fall back to rtlsim
    instead of handing out the three-phase shape. No Vivado: this only asks what
    the tree model returns.
    """
    model = construct_onnx_model(
        input_shape=declining_param["in_shape"],
        transpose_perm=declining_param["perm"],
        reshape1_shape=None,
        reshape2_shape=None,
        dt=DataType["INT8"],
    )
    model = model.transform(InferShuffle(_filter=lambda *_: True))
    model = model.transform(SpecializeLayers(test_fpga_part))
    model = model.transform(SetShuffleSIMD(2))
    model = model.transform(ShuffleDecomposition())
    model = model.transform(InferInnerOuterShuffles())
    model = model.transform(SpecializeLayers(test_fpga_part))
    model = model.transform(GiveUniqueNodeNames())

    outer = [n for n in model.graph.node if n.op_type.startswith("OuterShuffle")]
    assert len(outer) == 1, "expected exactly one OuterShuffle to characterize"
    assert get_tree_model(getCustomOp(outer[0])) is None


@pytest.mark.fpgadataflow
def test_shuffle_decomposition_simd_not_dividing():
    """How a hand configured SIMD reaches the InnerShuffle / OuterShuffle stages.

    A SIMD that does not divide the dimension a stage folds is rounded up to the next
    divisor by InferInnerOuterShuffles, with a warning, and nowhere else: the stage
    constructors keep any SIMD. The configured value survives in original_simd.
    """
    # decomposes into InnerShuffle (folds the 6), OuterShuffle (folds the 6) and
    # InnerShuffle (folds the 4), the innermost input and output axes are 8 and 4
    model = construct_onnx_model(
        input_shape=(1, 4, 6, 8),
        transpose_perm=(0, 3, 2, 1),
        reshape1_shape=None,
        reshape2_shape=None,
        dt=DataType["INT8"],
    )
    model = model.transform(InferShuffle(_filter=lambda *_: True))
    model = model.transform(SetShuffleSIMD(4))
    shuffle_node = model.get_nodes_by_op_type("Shuffle")[0]
    exp_cycles = getCustomOp(shuffle_node).get_exp_cycles()
    model = model.transform(ShuffleDecomposition())
    with pytest.warns(UserWarning, match=r"SIMD=4 does not divide 6.*Using SIMD=6") as record:
        model = model.transform(InferInnerOuterShuffles())
    assert sum("does not divide" in str(w.message) for w in record) == 2
    model = model.transform(SpecializeLayers(test_fpga_part))
    model = model.transform(InferShapes())
    model = model.transform(InferDataTypes())
    model = model.transform(GiveUniqueNodeNames())
    stages = [getCustomOp(n) for n in model.graph.node]
    assert [s.onnx_node.op_type for s in stages] == [
        "InnerShuffle_rtl",
        "OuterShuffle_hls",
        "InnerShuffle_rtl",
    ]
    assert [s.get_nodeattr("SIMD") for s in stages] == [6, 6, 4]
    assert exp_cycles == max(s.get_exp_cycles() for s in stages)
    assert all(s.get_nodeattr("original_simd") == 4 for s in stages)


@pytest.mark.fpgadataflow
def test_shuffle_folding_config_simd_not_dividing():
    """A non-dividing SIMD from a folding config: only InferInnerOuterShuffles rounds
    the stages, with a warning, and the configured value reaches the config export.
    Constructing a stage op does not change its SIMD either."""
    model = construct_onnx_model(
        input_shape=(1, 4, 6, 8),
        transpose_perm=(0, 3, 2, 1),
        reshape1_shape=None,
        reshape2_shape=None,
        dt=DataType["INT8"],
    )
    model = model.transform(InferShuffle(_filter=lambda *_: True))
    model = model.transform(GiveUniqueNodeNames())
    shuffle_name = model.get_nodes_by_op_type("Shuffle")[0].name
    model = model.transform(ApplyConfig({"Defaults": {}, shuffle_name: {"SIMD": 4}}))

    model = model.transform(ShuffleDecomposition())
    with pytest.warns(UserWarning, match=r"SIMD=4 does not divide 6.*Using SIMD=6"):
        model = model.transform(InferInnerOuterShuffles())
    model = model.transform(SpecializeLayers(test_fpga_part))
    model = model.transform(GiveUniqueNodeNames())
    assert [getCustomOp(n).get_nodeattr("SIMD") for n in model.graph.node] == [6, 6, 4]

    test_dir = make_build_dir("test_shuffle_config_")
    config_file = os.path.join(test_dir, "config.json")
    extract_model_config_consolidate_shuffles(model, config_file, ["SIMD"])
    with open(config_file, "r") as f:
        assert json.load(f)[shuffle_name]["SIMD"] == 4
    robust_rmtree(test_dir)

    # the InnerShuffle stage folds the 6: a SIMD of 4 is invalid for it, but
    # instantiating the op must leave the configured value alone
    stage_name = model.graph.node[0].name
    model = model.transform(ApplyConfig({"Defaults": {}, stage_name: {"SIMD": 4}}))
    assert getCustomOp(model.graph.node[0]).get_nodeattr("SIMD") == 4


@pytest.mark.fpgadataflow
def test_shuffle_set_folding_simd():
    """SetFolding only picks a SIMD that every stage of the decomposition can use as is,
    so the stages need no rounding and no warning is raised."""
    model = construct_onnx_model(
        input_shape=(1, 4, 6, 8),
        transpose_perm=(0, 3, 2, 1),
        reshape1_shape=None,
        reshape2_shape=None,
        dt=DataType["INT8"],
    )
    model = model.transform(InferShuffle(_filter=lambda *_: True))
    model = model.transform(SetFolding(target_cycles_per_frame=1, two_pass_relaxation=False))
    shuffle_node = model.get_nodes_by_op_type("Shuffle")[0]
    assert getCustomOp(shuffle_node).get_nodeattr("SIMD") == 2
    exp_cycles = getCustomOp(shuffle_node).get_exp_cycles()

    model = model.transform(ShuffleDecomposition())
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        model = model.transform(InferInnerOuterShuffles())
    assert not [w for w in record if "does not divide" in str(w.message)]
    model = model.transform(SpecializeLayers(test_fpga_part))
    model = model.transform(InferShapes())
    model = model.transform(InferDataTypes())
    stages = [getCustomOp(n) for n in model.graph.node]
    assert [s.get_nodeattr("SIMD") for s in stages] == [2, 2, 2]
    assert exp_cycles == max(s.get_exp_cycles() for s in stages)


def make_inner_shuffle_rtl_modelwrapper(rows: int, cols: int, simd: int, dt: str) -> ModelWrapper:
    """A graph holding one InnerShuffle_rtl node transposing [1, rows, cols]."""
    node = helper.make_node(
        "InnerShuffle_rtl",
        ["inp"],
        ["outp"],
        domain="finn.custom_op.fpgadataflow.rtl",
        backend="fpgadataflow",
        data_type=dt,
        in_shape=[1, rows, cols],
        transpose_in_shape=[1, rows, cols],
        SIMD=simd,
    )
    graph = helper.make_graph(
        [node],
        "inner_shuffle_graph",
        [helper.make_tensor_value_info("inp", TensorProto.FLOAT, [1, rows, cols])],
        [helper.make_tensor_value_info("outp", TensorProto.FLOAT, [1, cols, rows])],
    )
    model = ModelWrapper(qonnx_make_model(graph, producer_name="inner-shuffle-model"))
    model.set_tensor_datatype("inp", DataType[dt])
    model.set_tensor_datatype("outp", DataType[dt])
    return model.transform(GiveUniqueNodeNames())


@pytest.mark.fpgadataflow
def test_inner_shuffle_rtl_res_estimate():
    """InnerShuffle_rtl estimates its buffer (one memory, or a bank per SIMD
    lane) and LUTs growing with SIMD (HWCustomOp's defaults are 0)."""
    est = []
    for simd in (1, 4, 16):
        inst = getCustomOp(make_inner_shuffle_rtl_modelwrapper(64, 64, simd, "INT8").graph.node[0])
        est.append((inst.lut_estimation(test_fpga_part), inst.bram_estimation(test_fpga_part)))
    assert all(bram > 0 for _, bram in est)
    assert 0 < est[0][0] < est[1][0] < est[2][0]


#: rows, cols, SIMD, data type, part; the estimate's LUT constants were fitted
#: on the first nine, the last four are unseen
INNER_SHUFFLE_RES_CASES = {
    "64x64_simd4": (64, 64, 4, "INT8", test_fpga_part),
    "32x128_simd1": (32, 128, 1, "INT8", test_fpga_part),
    "128x128_simd8": (128, 128, 8, "INT8", test_fpga_part),
    "16x384_simd16": (16, 384, 16, "INT4", test_fpga_part),
    "64x256_simd32": (64, 256, 32, "INT8", test_fpga_part),
    "48x96_simd4": (48, 96, 4, "INT8", test_fpga_part),
    "256x32_simd8": (256, 32, 8, "INT4", test_fpga_part),
    "32x64_simd16": (32, 64, 16, "INT8", test_fpga_part),
    "64x64_simd4_zynqmp": (64, 64, 4, "INT8", "xczu7ev-ffvc1156-2-e"),
    "64x32_simd2": (64, 32, 2, "INT8", test_fpga_part),
    "128x64_simd4": (128, 64, 4, "INT4", test_fpga_part),
    "64x64_simd8": (64, 64, 8, "INT16", test_fpga_part),
    "128x32_simd16_zynqmp": (128, 32, 16, "INT8", "xczu7ev-ffvc1156-2-e"),
}


@pytest.mark.parametrize("name", INNER_SHUFFLE_RES_CASES)
@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
def test_inner_shuffle_rtl_res_estimate_against_synthesis(name):
    """The estimates against out-of-context place and route of the layer alone:
    BRAM within one block or 10 %, URAM exact, LUTs within 30 %, the tolerances
    test_dotprod_res_estimate applies to DotProd."""
    rows, cols, simd, dt, part = INNER_SHUFFLE_RES_CASES[name]
    model = make_inner_shuffle_rtl_modelwrapper(rows, cols, simd, dt)
    inst = getCustomOp(model.graph.node[0])
    est = {
        "LUT": inst.lut_estimation(part),
        "BRAM_18K": inst.bram_estimation(part),
        "URAM": inst.uram_estimation(part),
    }
    model = model.transform(PrepareIP(part, test_synth_clk_period_ns))
    model = model.transform(CreateStitchedIP(part, test_synth_clk_period_ns, run_pnr=True))
    ret = parse_ooc_synth_results(model.get_metadata_prop("vivado_stitch_proj"))
    syn = {
        "LUT": ret["LUT"],
        "BRAM_18K": ret.get("BRAM_18K", 0) + 2 * ret.get("BRAM_36K", 0),
        "URAM": ret.get("URAM", 0),
    }
    assert abs(est["BRAM_18K"] - syn["BRAM_18K"]) <= max(1, 0.1 * syn["BRAM_18K"]), (est, syn)
    assert est["URAM"] == syn["URAM"], (est, syn)
    assert abs(est["LUT"] - syn["LUT"]) <= 0.3 * syn["LUT"], (est, syn)

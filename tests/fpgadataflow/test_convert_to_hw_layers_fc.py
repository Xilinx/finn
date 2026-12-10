# Copyright (C) 2020, Xilinx, Inc.
# Copyright (C) 2024, Advanced Micro Devices, Inc.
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

import numpy as np
import onnx
import onnx.numpy_helper as nph
import torch
from brevitas.export import export_qonnx
from pkgutil import get_data
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.bipolar_to_xnor import ConvertBipolarMatMulToXnorPopcount
from qonnx.transformation.fold_constants import FoldConstants
from qonnx.transformation.general import (
    GiveReadableTensorNames,
    GiveUniqueNodeNames,
    GiveUniqueParameterTensors,
)
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.util.cleanup import cleanup as qonnx_cleanup

import finn.core.onnx_exec as oxe
import finn.transformation.fpgadataflow.convert_to_hw_layers as to_hw
import finn.transformation.streamline.absorb as absorb
from finn.transformation.fpgadataflow.compile_cppsim import CompileCppSim
from finn.transformation.fpgadataflow.prepare_cppsim import PrepareCppSim
from finn.transformation.fpgadataflow.prepare_ip import PrepareIP
from finn.transformation.fpgadataflow.prepare_rtlsim import PrepareRTLSim
from finn.transformation.fpgadataflow.set_exec_mode import SetExecMode
from finn.transformation.fpgadataflow.specialize_layers import SpecializeLayers
from finn.transformation.qonnx.convert_qonnx_to_finn import ConvertQONNXtoFINN
from finn.transformation.streamline import Streamline
from finn.transformation.streamline.round_thresholds import RoundAndClipThresholds
from finn.util.basic import make_build_dir, robust_rmtree
from finn.util.test import get_test_model_trained


def _convert_and_fold(model, fabric=False):
    """The four FC layers as DotProd layers and the activations as standalone
    Thresholding layers, specialized and folded: HLS layers in cppsim, or the
    automatic choice, fabric dot products (XNOR popcounts on DotProd_rtl)."""
    model = model.transform(to_hw.InferThresholdingLayer())
    model = model.transform(to_hw.InferDotProd())
    model = model.transform(SpecializeLayers("xc7z020clg400-1", 16 if fabric else 0))
    # the input quantizer and the three hidden activations
    assert len(model.get_nodes_by_op_type("Thresholding_rtl")) == 4
    fcs = model.get_nodes_by_op_type("DotProd_rtl" if fabric else "DotProd_hls")
    assert len(fcs) == 4
    if fabric:
        assert all(getCustomOp(n).get_nodeattr("dotpImpl") == "fabric" for n in fcs)
    shapes = [(784, 64), (64, 64), (64, 64), (64, 10)]
    # (PE, SIMD): the weight stream of the first layer within AP_INT_MAX_W
    folds = [(16, 49), (16, 16), (16, 16), (10, 16)]
    for fc, (mw, mh), (pe, simd) in zip(fcs, shapes, folds):
        assert model.get_tensor_shape(fc.input[0]) == [1, mw]
        assert model.get_tensor_shape(fc.input[1]) == [mw, mh]
        inst = getCustomOp(fc)
        assert inst.get_nodeattr("Kind") == "fc"
        inst.set_nodeattr("PE", pe)
        inst.set_nodeattr("SIMD", simd)
        assert inst.get_config_errors() == []
    return model


@pytest.mark.fpgadataflow
@pytest.mark.vivado
def test_convert_to_hw_layers_tfc_w1a1():
    build_dir = make_build_dir(prefix="test_convert_to_hw_layers_tfc_w1a1_")
    try:
        _test_convert_to_hw_layers_tfc_w1a1(build_dir)
    finally:
        robust_rmtree(build_dir)


def _test_convert_to_hw_layers_tfc_w1a1(build_dir, fabric=False):
    export_onnx_path = f"{build_dir}/test_convert_to_hw_layers_fc.onnx"
    tfc = get_test_model_trained("TFC", 1, 1)
    export_qonnx(tfc, torch.randn(1, 1, 28, 28), export_onnx_path, dynamo=False)
    qonnx_cleanup(export_onnx_path, out_file=export_onnx_path)
    model = ModelWrapper(export_onnx_path)
    model = model.transform(ConvertQONNXtoFINN())
    model = model.transform(InferShapes())
    model = model.transform(FoldConstants())
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(GiveUniqueParameterTensors())
    model = model.transform(GiveReadableTensorNames())
    model = model.transform(Streamline())
    model = model.transform(ConvertBipolarMatMulToXnorPopcount())
    model = model.transform(absorb.AbsorbAddIntoMultiThreshold())
    model = model.transform(absorb.AbsorbMulIntoMultiThreshold())
    model = model.transform(RoundAndClipThresholds())
    model = _convert_and_fold(model, fabric)

    if fabric:
        model = model.transform(GiveUniqueNodeNames())
        model = model.transform(PrepareIP("xc7z020clg400-1", 10))
        model = model.transform(PrepareRTLSim())
        model = model.transform(SetExecMode("rtlsim"))
    else:
        model = model.transform(PrepareCppSim())
        model = model.transform(CompileCppSim())
        model = model.transform(SetExecMode("cppsim"))

    raw_i = get_data("qonnx.data", "onnx/mnist-conv/test_data_set_0/input_0.pb")
    input_tensor = onnx.load_tensor_from_string(raw_i)
    # run using FINN-based execution
    input_dict = {"global_in": nph.to_array(input_tensor)}
    output_dict = oxe.execute_onnx(model, input_dict)
    produced = output_dict[list(output_dict.keys())[0]]
    # run using PyTorch/Brevitas
    input_tensor = torch.from_numpy(nph.to_array(input_tensor)).float()
    assert input_tensor.shape == (1, 1, 28, 28)
    # do forward pass in PyTorch/Brevitas
    expected = tfc.forward(input_tensor).detach().numpy()
    assert np.isclose(produced, expected, atol=1e-3).all()


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
def test_convert_to_hw_layers_tfc_w1a1_fabric():
    """TFC-w1a1 as specialized automatically: XNOR popcounts on the fabric dot
    products, in node rtlsim against Brevitas."""
    build_dir = make_build_dir(prefix="test_convert_to_hw_layers_tfc_w1a1_fabric_")
    try:
        _test_convert_to_hw_layers_tfc_w1a1(build_dir, fabric=True)
    finally:
        robust_rmtree(build_dir)


@pytest.mark.fpgadataflow
@pytest.mark.vivado
def test_convert_to_hw_layers_tfc_w1a2():
    build_dir = make_build_dir(prefix="test_convert_to_hw_layers_tfc_w1a2_")
    try:
        _test_convert_to_hw_layers_tfc_w1a2(build_dir)
    finally:
        robust_rmtree(build_dir)


def _test_convert_to_hw_layers_tfc_w1a2(build_dir):
    export_onnx_path = f"{build_dir}/test_convert_to_hw_layers_fc.onnx"
    tfc = get_test_model_trained("TFC", 1, 2)
    export_qonnx(tfc, torch.randn(1, 1, 28, 28), export_onnx_path, dynamo=False)
    qonnx_cleanup(export_onnx_path, out_file=export_onnx_path)
    model = ModelWrapper(export_onnx_path)
    model = model.transform(ConvertQONNXtoFINN())
    model.save(export_onnx_path)
    model = model.transform(InferShapes())
    model = model.transform(FoldConstants())
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(GiveUniqueParameterTensors())
    model = model.transform(GiveReadableTensorNames())
    model = model.transform(Streamline())
    model = _convert_and_fold(model)
    model = model.transform(PrepareCppSim())
    model = model.transform(CompileCppSim())
    model = model.transform(SetExecMode("cppsim"))
    raw_i = get_data("qonnx.data", "onnx/mnist-conv/test_data_set_0/input_0.pb")
    input_tensor = onnx.load_tensor_from_string(raw_i)
    # run using FINN-based execution
    input_dict = {"global_in": nph.to_array(input_tensor)}
    output_dict = oxe.execute_onnx(model, input_dict, True)
    produced = output_dict[model.get_first_global_out()]
    model = ModelWrapper(export_onnx_path)
    model = model.transform(InferShapes())
    model = model.transform(FoldConstants())
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(GiveReadableTensorNames())
    model = model.transform(Streamline())
    golden_output_dict = oxe.execute_onnx(model, input_dict, True)
    expected = golden_output_dict[model.get_first_global_out()]
    assert np.isclose(produced, expected, atol=1e-3).all()

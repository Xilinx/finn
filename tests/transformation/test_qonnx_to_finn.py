# Copyright (c) 2021, Xilinx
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
from importlib import resources
from onnx import TensorProto, helper
from pkgutil import get_data
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.transformation.infer_datatypes import InferDataTypes
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.util.cleanup import cleanup
from tempfile import TemporaryDirectory

import finn.core.onnx_exec as oxe
from finn.builder.build_dataflow_config import DataflowBuildConfig
from finn.builder.build_dataflow_steps import step_qonnx_to_finn
from finn.transformation.fpgadataflow.convert_to_hw_layers import InferRequantLayer
from finn.transformation.fpgadataflow.specialize_layers import SpecializeLayers
from finn.transformation.qonnx.convert_qonnx_to_finn import (
    QONNX_QUANT_OP_TYPES,
    ConvertQONNXtoFINN,
)
from finn.transformation.streamline import Streamline
from finn.transformation.streamline.round_thresholds import RoundAndClipThresholds
from finn.util.test import get_test_model_trained


def get_brev_model_and_sample_inputs(model_name, wbits, abits):
    if "FC" in model_name:
        in_shape = (1, 1, 28, 28)
        raw_i = get_data("qonnx.data", "onnx/mnist-conv/test_data_set_0/input_0.pb")
        input_tensor = onnx.load_tensor_from_string(raw_i)
        input_tensor = nph.to_array(input_tensor)
        brev_model = get_test_model_trained(model_name, wbits, abits)
    elif model_name == "CNV":
        in_shape = (1, 3, 32, 32)
        ref = resources.files("finn.qnn-data") / "cifar10/cifar10-test-data-class3.npz"
        with resources.as_file(ref) as fn:
            input_tensor = np.load(fn)["arr_0"].astype(np.float32)
        input_tensor = input_tensor / 255
        brev_model = get_test_model_trained(model_name, wbits, abits)
    elif model_name == "mobilenet":
        in_shape = (1, 3, 224, 224)
        input_tensor = np.random.normal(size=in_shape).astype(dtype=np.float32)
        brev_model = get_test_model_trained(model_name, 4, 4)
    else:
        raise RuntimeError(f"The model with the name {model_name} is not supported.")

    return brev_model, in_shape, input_tensor


def analysis_testing_for_no_quant_nodes(model):
    # Test that all Quant nodes have been converted to MultiThreshold nodes
    # or folded into tensor initializers.

    for op_type in QONNX_QUANT_OP_TYPES:
        q_count = len(model.get_nodes_by_op_type(op_type))
        if q_count > 0:
            raise ValueError(f"There should be no {op_type} nodes left in the graph.")

    return dict()


@pytest.mark.transform
# This test currently takes about 4 min and 20 seconds
@pytest.mark.parametrize("abits", [1, 2])
@pytest.mark.parametrize("wbits", [1, 2])
@pytest.mark.parametrize("model_name", ["TFC", "SFC", "LFC", "CNV", "mobilenet"])
def test_QONNX_to_FINN(model_name, wbits, abits):
    if model_name == "mobilenet":
        pytest.xfail("MobileNet test is temporarily excluded from QONNX testing.")
    if wbits > abits:
        pytest.skip("No wbits > abits cases at the moment")
    if model_name == "LFC" and wbits == 2 and abits == 2:
        pytest.skip("No LFC-w2a2 present at the moment")
    if model_name == "mobilenet" and (wbits != 2 or abits != 2):
        pytest.skip("Mobilenet only runs at W2A2, though it's technically W4A4.")

    # Get test config and model
    ATOL = 1e-6
    brev_model, in_shape, input_tensor = get_brev_model_and_sample_inputs(model_name, wbits, abits)
    temp_dir = TemporaryDirectory()
    qonnx_base_path = temp_dir.name + "/qonnx_{}.onnx"

    # Get Brevitas output
    torch_input_tensor = torch.from_numpy(input_tensor).float()
    brev_output = brev_model.forward(torch_input_tensor).detach().numpy()

    # Get QONNX model
    _ = export_qonnx(brev_model, torch.randn(in_shape), qonnx_base_path.format("raw"), dynamo=False)
    cleanup(qonnx_base_path.format("raw"), out_file=qonnx_base_path.format("clean"))

    # Compare output
    model = ModelWrapper(qonnx_base_path.format("clean"))
    input_dict = {model.get_first_global_in(): input_tensor}
    output_dict = oxe.execute_onnx(model, input_dict, False)
    qonnx_export_output = output_dict[model.get_first_global_out()]
    assert np.isclose(
        brev_output, qonnx_export_output, atol=ATOL
    ).all(), "The output of the Brevitas model and the QONNX model should match."

    # Run QONNX to FINN conversion
    model = ModelWrapper(qonnx_base_path.format("clean"))
    model = model.transform(ConvertQONNXtoFINN())
    model.save(qonnx_base_path.format("whole_trafo"))

    # Compare output
    model = ModelWrapper(qonnx_base_path.format("whole_trafo"))
    input_dict = {model.get_first_global_in(): input_tensor}
    output_dict = oxe.execute_onnx(model, input_dict, False)
    test_output = output_dict[model.get_first_global_out()]
    assert np.isclose(test_output, qonnx_export_output, atol=ATOL).all(), (
        "The output of the FINN model " "and the QONNX -> FINN converted model should match."
    )

    # Run analysis passes on the converted model
    model = ModelWrapper(qonnx_base_path.format("whole_trafo"))
    _ = model.analysis(analysis_testing_for_no_quant_nodes)

    temp_dir.cleanup()


def _make_single_quant_model(x, scale, zeropt, bitwidth, signed, narrow, rounding):
    """Minimal graph: global_in -> Quant -> global_out, params as initializers."""
    ish = list(x.shape)
    gi = helper.make_tensor_value_info("global_in", TensorProto.FLOAT, ish)
    go = helper.make_tensor_value_info("global_out", TensorProto.FLOAT, ish)

    def _init(name, arr):
        return nph.from_array(np.asarray(arr, dtype=np.float32), name)

    inits = [_init("scale", scale), _init("zeropt", zeropt), _init("bitwidth", bitwidth)]
    quant = helper.make_node(
        "Quant",
        ["global_in", "scale", "zeropt", "bitwidth"],
        ["global_out"],
        domain="qonnx.custom_op.general",
        signed=int(signed),
        narrow=int(narrow),
        rounding_mode=str(rounding),
    )
    graph = helper.make_graph([quant], "single_quant", [gi], [go], initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.opset_import.append(helper.make_opsetid("qonnx.custom_op.general", 1))
    m = ModelWrapper(model)
    return m.transform(InferShapes()).transform(InferDataTypes())


@pytest.mark.transform
def test_QONNX_to_FINN_threshold_precision():
    """Regression test for a float32 accumulation error in MultiThreshold
    threshold derivation (QuantActBaseHandler._calculate_thresholds).

    Each threshold used to be accumulated as ``min_threshold + step * t`` in
    float32. Because ``min_threshold`` grows to ~-step*(num_thresholds/2), that
    accumulation carried ~1 ulp of error at the base's magnitude, which could
    place a boundary slightly below an input that Quant legitimately rounds down.
    MultiThreshold's exact ``>=`` compare then stepped up where Quant did not,
    giving a one-step mismatch.

    The input below sits just under the ideal 1->2 boundary (1.5*scale), inside
    the sliver the float32 error opened up: x/scale = 1.4999988 rounds to level 1
    under Quant, so the converted graph must agree.
    """
    x = np.array([[[0.39990925788879395]]], dtype=np.float32)
    scale = np.array([0.2666063904762268], dtype=np.float32)
    zeropt = np.array([0.0], dtype=np.float32)
    bitwidth = np.array([6.0], dtype=np.float32)

    ref_m = _make_single_quant_model(x, scale, zeropt, bitwidth, 1, 0, "ROUND")
    conv_m = ref_m.transform(ConvertQONNXtoFINN())

    ref = oxe.execute_onnx(ref_m, {"global_in": x.copy()})["global_out"]
    conv = oxe.execute_onnx(conv_m, {"global_in": x.copy()})["global_out"]

    assert np.allclose(ref, conv, atol=1e-6), (
        "Quant and ConvertQONNXtoFINN disagree on a boundary input: "
        f"Quant={ref.ravel()[0]!r} vs MultiThreshold={conv.ravel()[0]!r} "
        "(threshold derivation precision regression)"
    )


@pytest.mark.transform
def test_QONNX_to_FINN_unsupported_channel_axis():
    """A per-channel scale whose channel axis is neither axis 1 nor the last axis
    cannot be represented by MultiThreshold, so conversion must raise rather than
    silently emit a wrong data layout.
    """
    ishape = (1, 2, 3, 2)
    # channel on axis 2 (a middle spatial axis) -> unsupported by MultiThreshold
    scale = np.linspace(0.1, 0.5, 3, dtype=np.float32).reshape((1, 1, 3, 1))
    zeropt = np.array(0.0, dtype=np.float32)
    bitwidth = np.array(4.0, dtype=np.float32)
    x = np.zeros(ishape, dtype=np.float32)

    model = _make_single_quant_model(x, scale, zeropt, bitwidth, 1, 0, "ROUND")
    with pytest.raises(ValueError):
        model.transform(ConvertQONNXtoFINN())


#: rounding mode -> position of the MultiThreshold thresholds within a step
THRESHOLD_OFFSET = {"FLOOR": 1.0, "CEIL": 0.0, "ROUND": 0.5, "HALF_UP": 0.5}


@pytest.mark.parametrize("signed", [0, 1])
@pytest.mark.parametrize("rounding", ["FLOOR", "CEIL", "ROUND", "HALF_UP"])
@pytest.mark.transform
def test_QONNX_to_FINN_rounding_mode(rounding, signed):
    """FLOOR converts exactly, CEIL differs only on exact steps, ROUND and
    HALF_UP only on ties."""
    scale, offset = 0.25, THRESHOLD_OFFSET[rounding]
    z = np.arange(-24, 25) / 4  # exact steps, ties and the quarters between
    x = (z * scale).astype(np.float32).reshape(1, 1, -1)
    model = _make_single_quant_model(x, [scale], [0.0], [4.0], signed, 0, rounding)
    ref = oxe.execute_onnx(model, {"global_in": x})["global_out"].flatten()
    model = model.transform(ConvertQONNXtoFINN())
    assert [n.op_type for n in model.graph.node][0] == "MultiThreshold"
    conv = oxe.execute_onnx(model, {"global_in": x})["global_out"].flatten()
    lo, hi = (-8, 7) if signed else (0, 15)
    assert np.array_equal(conv, np.clip(np.floor(z - offset + 1), lo, hi) * scale)
    special = {"FLOOR": z != z, "CEIL": z == np.round(z)}.get(rounding, z - np.floor(z) == 0.5)
    assert np.array_equal(conv[~special], ref[~special])


# scale unit, input and output scale in units: commensurate, with ratios not powers of two
@pytest.mark.parametrize("unit,a,b", [(0.7, 1, 1), (1 / 3, 1, 2), (0.1, 1, 3), (0.3, 1, 5)])
@pytest.mark.parametrize("rounding", ["FLOOR", "ROUND"])
@pytest.mark.transform
def test_QONNX_to_FINN_rounding_mode_streamlined(rounding, unit, a, b):
    """With commensurate scales, FLOOR's thresholds and ROUND's ties sit on integer
    inputs. Absorbing the input scale leaves them a few ulps off the integers, which
    RoundAndClipThresholds must not round up a whole step."""
    x = np.arange(-128, 128, dtype=np.float32).reshape(1, 1, -1)
    s_in, s_out = np.float32(unit * a), np.float32(unit * b)
    model = _make_single_quant_model(x, [s_out], [0.0], [4.0], 1, 0, rounding)
    mul = helper.make_node("Mul", ["global_in", "s_in"], ["scaled_in"])
    model.graph.node[0].input[0] = "scaled_in"
    model.graph.node.insert(0, mul)
    model.set_initializer("s_in", np.asarray(s_in))
    model = model.transform(InferShapes())
    model.set_tensor_datatype("global_in", DataType["INT8"])
    model = model.transform(ConvertQONNXtoFINN()).transform(Streamline())
    model = model.transform(RoundAndClipThresholds())
    assert model.graph.node[0].op_type == "MultiThreshold"
    y = oxe.execute_onnx(model, {"global_in": x})["global_out"].flatten()
    num = x.flatten().astype(np.int64) * a
    level = num // b if rounding == "FLOOR" else (2 * num + b) // (2 * b)  # ties up
    assert np.allclose(y, np.clip(level, -8, 7) * s_out, rtol=0, atol=1e-6)


@pytest.mark.parametrize("rounding", ["FLOOR", "CEIL", "ROUND"])
@pytest.mark.fpgadataflow
def test_QONNX_to_FINN_rounding_mode_requant(rounding):
    """The thresholds of every rounding mode stay uniform, so the layer becomes a
    Requant that computes as the MultiThreshold, and as the Quant for FLOOR."""
    x = np.arange(-128, 128, dtype=np.float32).reshape(1, 1, -1)
    model = _make_single_quant_model(x, [16.0], [0.0], [4.0], 1, 0, rounding)
    model.set_tensor_datatype("global_in", DataType["INT8"])
    ref = oxe.execute_onnx(model, {"global_in": x})["global_out"]
    model = model.transform(ConvertQONNXtoFINN())
    conv = oxe.execute_onnx(model, {"global_in": x})["global_out"]
    model = model.transform(InferRequantLayer()).transform(InferDataTypes())
    model = model.transform(SpecializeLayers("xczu7ev-ffvc1156-2-e"))
    assert "Requant_rtl" in [n.op_type for n in model.graph.node]
    hw = oxe.execute_onnx(model, {"global_in": x})["global_out"]
    assert np.array_equal(hw, conv)
    if rounding == "FLOOR":
        assert np.array_equal(hw, ref)


@pytest.mark.transform
def test_step_qonnx_to_finn_unset_max_multithreshold_bit_width(tmp_path):
    """An unset max_multithreshold_bit_width (None) takes its documented default
    of 16 instead of failing in the Quant filter's bit-width comparison."""
    x = np.array([[[0.3, -0.7]]], dtype=np.float32)
    model = _make_single_quant_model(x, [0.25], [0.0], [4.0], 1, 0, "ROUND")
    cfg = DataflowBuildConfig(
        output_dir=str(tmp_path),
        synth_clk_period_ns=10.0,
        generate_outputs=[],
        max_multithreshold_bit_width=None,
    )
    model = step_qonnx_to_finn(model, cfg)
    assert [n.op_type for n in model.graph.node].count("MultiThreshold") == 1

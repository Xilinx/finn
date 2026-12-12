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

import math
import numpy as np
from onnx import TensorProto, helper
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.general import GiveUniqueNodeNames
from qonnx.transformation.infer_data_layouts import InferDataLayouts
from qonnx.transformation.infer_datatypes import InferDataTypes
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.util.basic import gen_finn_dt_tensor

import finn.core.onnx_exec as oxe
from finn.analysis.fpgadataflow.exp_cycles_per_layer import exp_cycles_per_layer
from finn.analysis.fpgadataflow.hls_synth_res_estimation import hls_synth_res_estimation
from finn.core.rtlsim_exec import rtlsim_exec
from finn.transformation.fpgadataflow.compile_cppsim import CompileCppSim
from finn.transformation.fpgadataflow.convert_to_hw_layers import InferThresholdingLayer
from finn.transformation.fpgadataflow.create_stitched_ip import CreateStitchedIP
from finn.transformation.fpgadataflow.hlssynth_ip import HLSSynthIP
from finn.transformation.fpgadataflow.insert_fifo import InsertFIFO
from finn.transformation.fpgadataflow.minimize_weight_bit_width import (
    MinimizeWeightBitWidth,
)
from finn.transformation.fpgadataflow.prepare_cppsim import PrepareCppSim
from finn.transformation.fpgadataflow.prepare_ip import PrepareIP
from finn.transformation.fpgadataflow.prepare_rtlsim import PrepareRTLSim
from finn.transformation.fpgadataflow.set_exec_mode import SetExecMode
from finn.transformation.fpgadataflow.set_fifo_depths import InsertAndSetFIFODepths
from finn.transformation.fpgadataflow.specialize_layers import SpecializeLayers
from finn.transformation.streamline.round_thresholds import RoundAndClipThresholds
from finn.util.basic import make_build_dir
from finn.util.create import hw_mlp_maker
from finn_test_helpers import (
    assert_midstream_reset,
    make_runtime_weight_stream,
    tree_model_test,
)

test_fpga_part = "xczu3eg-sbva484-1-e"
target_clk_ns = 5


def generate_edge_threshold_values(
    data_type, num_input_channels, num_steps, narrow=False, per_tensor=False
):
    """Generate threshold values that include edge cases (min/max of datatype range)."""
    if per_tensor:
        num_input_channels = 1
    if narrow:
        num_steps -= 1

    # Use gen_finn_dt_tensor to generate valid values for the datatype
    thresholds = gen_finn_dt_tensor(data_type, (num_input_channels, num_steps))

    # Get min and max for this datatype
    dt_min = data_type.min()
    dt_max = data_type.max()

    # Replace first and last threshold per channel with min and max
    # if num_steps >=2
    if num_steps >= 2:
        for ch in range(num_input_channels):
            thresholds[ch, 0] = dt_min
            thresholds[ch, -1] = dt_max

    # For FLOAT16, preserve the dtype; otherwise convert to float32
    if data_type == DataType["FLOAT16"]:
        return thresholds.astype(np.float16)
    else:
        return thresholds.astype(np.float32)


def generate_edge_input_tensor(data_type, shape):
    """Generate input tensor that includes edge cases (min/max of datatype range)."""
    # Use gen_finn_dt_tensor to generate valid values for the datatype
    values = gen_finn_dt_tensor(data_type, shape)

    # Flatten to easily replace some values
    flat_values = values.flatten()
    total_elements = len(flat_values)

    # Get min and max for this datatype
    dt_min = data_type.min()
    dt_max = data_type.max()

    # Replace some values with min and max
    num_edge_values = max(1, min(total_elements // 4, 10))

    # Set first few elements to min
    flat_values[:num_edge_values] = dt_min
    # Set next few elements to max
    flat_values[num_edge_values : 2 * num_edge_values] = dt_max

    # Shuffle to distribute edge cases throughout
    np.random.shuffle(flat_values)

    reshaped = flat_values.reshape(shape)
    # For FLOAT16, ensure the array is actually float16
    if data_type == DataType["FLOAT16"]:
        return reshaped.astype(np.float16)
    else:
        return reshaped


def sort_thresholds_increasing(thresholds):
    return np.sort(thresholds, axis=1)


def thresholds_all_constant(thresholds, input_data_type):
    """Whether every threshold is always or never met by inputs of the given
    integer or fixed-point type, after rounding up to its grid."""
    if not (input_data_type.is_integer() or input_data_type.is_fixed_point()):
        return False
    step = 1 if input_data_type.is_integer() else input_data_type.scale_factor()
    rounded = np.ceil(np.asarray(thresholds, dtype=np.float64) / step) * step
    return bool(np.all((rounded <= input_data_type.min()) | (rounded > input_data_type.max())))


def make_single_multithresholding_modelwrapper(
    thresholds,
    input_data_type,
    threshold_data_type,
    output_data_type,
    activation_bias,
    num_input_vecs,
    num_channels,
):
    if input_data_type == DataType["FLOAT16"]:
        inp = helper.make_tensor_value_info(
            "inp", TensorProto.FLOAT16, num_input_vecs + [num_channels]
        )
    else:
        inp = helper.make_tensor_value_info(
            "inp", TensorProto.FLOAT, num_input_vecs + [num_channels]
        )
    if threshold_data_type == DataType["FLOAT16"]:
        thresh = helper.make_tensor_value_info("thresh", TensorProto.FLOAT16, thresholds.shape)
    else:
        thresh = helper.make_tensor_value_info("thresh", TensorProto.FLOAT, thresholds.shape)
    outp = helper.make_tensor_value_info("outp", TensorProto.FLOAT, num_input_vecs + [num_channels])

    node_inp_list = ["inp", "thresh"]

    # The generated tensors are always channels-last, but qonnx's MultiThreshold
    # reference now locates the channel axis from the data_layout annotation
    # (data_layout.index("C")). A fixed "NHWC" only matches rank-4 inputs and
    # misplaces the channel axis for other ranks, so label the layout to match
    # the actual tensor rank with C on the last axis.
    rank = len(num_input_vecs) + 1
    channels_last_layout = {2: "NC", 3: "NWC", 4: "NHWC", 5: "NDHWC"}
    data_layout = channels_last_layout.get(rank, "N" + "S" * (rank - 2) + "C")

    Multithresholding_node = helper.make_node(
        "MultiThreshold",
        node_inp_list,
        ["outp"],
        domain="qonnx.custom_op.general",
        out_dtype=output_data_type.name,
        out_bias=float(activation_bias),
        out_scale=1.0,
        data_layout=data_layout,
    )

    graph = helper.make_graph(
        nodes=[Multithresholding_node],
        name="multithresholding_graph",
        inputs=[inp],
        outputs=[outp],
        value_info=[thresh],
    )

    model = helper.make_model(graph, producer_name="multithresholding-model")
    model = ModelWrapper(model)
    model = model.transform(InferShapes())
    model = model.transform(InferDataTypes())
    model = model.transform(GiveUniqueNodeNames())

    model.set_tensor_datatype("inp", input_data_type)
    model.set_tensor_datatype("outp", output_data_type)

    model.set_tensor_datatype("thresh", threshold_data_type)
    model.set_initializer("thresh", thresholds)
    return model


@pytest.mark.fpgadataflow
def test_infer_thresholding_shared_thresholds_after_noncanonical_transpose():
    """A default NCHW output annotation must not add a one-sided transpose."""

    inp = helper.make_tensor_value_info("inp", TensorProto.FLOAT, [1, 3, 2, 4])
    transposed = helper.make_tensor_value_info("transposed", TensorProto.FLOAT, [1, 2, 3, 4])
    outp = helper.make_tensor_value_info("outp", TensorProto.FLOAT, [1, 2, 3, 4])
    transpose = helper.make_node(
        "Transpose", ["inp"], ["transposed"], perm=[0, 2, 1, 3], name="transpose"
    )
    threshold = helper.make_node(
        "MultiThreshold",
        ["transposed", "thresholds"],
        ["outp"],
        domain="qonnx.custom_op.general",
        out_dtype="INT2",
        out_bias=-2.0,
        name="threshold",
    )
    graph = helper.make_graph(
        [transpose, threshold],
        "threshold_after_transpose",
        [inp],
        [outp],
        value_info=[transposed],
    )
    model = ModelWrapper(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]))
    model.set_initializer("thresholds", np.asarray([[-1.0, 0.0, 1.0]], dtype=np.float32))
    model.set_tensor_datatype("inp", DataType["FLOAT32"])
    model.set_tensor_layout("inp", ["N", "H", "W", "C"])
    model = model.transform(InferShapes())
    model = model.transform(InferDataTypes())
    model = model.transform(InferDataLayouts())

    assert model.get_tensor_layout("transposed") == ["N", "W", "H", "C"]
    # qonnx defaults MultiThreshold.data_layout to "", so InferDataLayouts leaves
    # the output unset; force the stale NCHW annotation this test guards against
    # so the transform must ignore it rather than add a one-sided transpose.
    assert model.get_tensor_layout("outp") == []
    model.set_tensor_layout("outp", ["N", "C", "H", "W"])
    x = (np.arange(24, dtype=np.float32) % 5 - 2).reshape(1, 3, 2, 4)
    input_dict = {"inp": x}
    expected = oxe.execute_onnx(model, input_dict)["outp"]

    model = model.transform(InferThresholdingLayer())

    assert len(model.get_nodes_by_op_type("Transpose")) == 1
    threshold_node = model.get_nodes_by_op_type("Thresholding")[0]
    threshold_inst = getCustomOp(threshold_node)
    assert threshold_inst.get_nodeattr("NumChannels") == 4
    assert threshold_inst.get_nodeattr("numInputVectors") == [1, 2, 3]
    produced = oxe.execute_onnx(model, input_dict)["outp"]
    np.testing.assert_array_equal(produced, expected)


@pytest.mark.fpgadataflow
def test_infer_thresholding_per_channel_nchw_input_unset_data_layout():
    """Per-channel thresholds on an NCHW input whose data_layout attr and output
    layout are both unset must still be converted to NHWC (transpose inserted)."""

    inp = helper.make_tensor_value_info("inp", TensorProto.FLOAT, [1, 3, 2, 4])
    outp = helper.make_tensor_value_info("outp", TensorProto.FLOAT, [1, 3, 2, 4])
    threshold = helper.make_node(
        "MultiThreshold",
        ["inp", "thresholds"],
        ["outp"],
        domain="qonnx.custom_op.general",
        out_dtype="INT2",
        out_bias=-2.0,
        name="threshold",
    )
    graph = helper.make_graph([threshold], "per_channel_nchw", [inp], [outp])
    model = ModelWrapper(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]))
    # one threshold row per channel (C=3) -> per-channel, not shared
    model.set_initializer(
        "thresholds",
        np.asarray([[-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]], dtype=np.float32),
    )
    model.set_tensor_datatype("inp", DataType["FLOAT32"])
    model.set_tensor_layout("inp", ["N", "C", "H", "W"])
    model = model.transform(InferShapes())
    model = model.transform(InferDataTypes())
    model = model.transform(InferDataLayouts())

    # the scenario: data_layout attr unset ("") and output layout left unset ([])
    assert getCustomOp(model.graph.node[0]).get_nodeattr("data_layout") == ""
    assert model.get_tensor_layout("outp") == []

    x = (np.arange(24, dtype=np.float32) % 5 - 2).reshape(1, 3, 2, 4)
    input_dict = {"inp": x}
    expected = oxe.execute_onnx(model, input_dict)["outp"]

    model = model.transform(InferThresholdingLayer())

    # NCHW input -> input+output transposes wrap the NHWC thresholding op
    assert len(model.get_nodes_by_op_type("Transpose")) == 2
    threshold_node = model.get_nodes_by_op_type("Thresholding")[0]
    threshold_inst = getCustomOp(threshold_node)
    assert threshold_inst.get_nodeattr("NumChannels") == 3
    assert threshold_inst.get_nodeattr("numInputVectors") == [1, 2, 4]
    produced = oxe.execute_onnx(model, input_dict)["outp"]
    np.testing.assert_array_equal(produced, expected)


@pytest.mark.parametrize("num_input_channels", [6, 16])
@pytest.mark.parametrize(
    "num_input_vecs",
    [
        [1],
        [1, 2, 2],
    ],
)
@pytest.mark.parametrize("activation", [DataType["UINT4"], DataType["INT4"], DataType["BIPOLAR"]])
@pytest.mark.parametrize(
    "idt_tdt_cfg",
    [
        (DataType["INT8"], DataType["INT25"]),
        (DataType["UINT5"], DataType["UINT8"]),
        (DataType["INT8"], DataType["INT7"]),
        (DataType["FLOAT32"], DataType["FLOAT32"]),
        (DataType["FLOAT16"], DataType["FLOAT16"]),
        (DataType["FIXED<6,2>"], DataType["FIXED<8,4>"]),
    ],
)
@pytest.mark.parametrize("fold", [-1, 1, 2])
@pytest.mark.parametrize("narrow", [True, False])
@pytest.mark.parametrize("per_tensor", [True, False])
@pytest.mark.parametrize("impl_style", ["hls", "rtl"])
@pytest.mark.parametrize("exec_mode", ["cppsim", "rtlsim"])
@pytest.mark.parametrize("round_thresh", [True, False])
@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
def test_fpgadataflow_thresholding(
    num_input_channels,
    num_input_vecs,
    activation,
    idt_tdt_cfg,
    fold,
    narrow,
    per_tensor,
    impl_style,
    exec_mode,
    round_thresh,
):
    if narrow and activation == DataType["BIPOLAR"]:
        pytest.skip("Narrow needs to be false with biploar activation.")
    input_data_type, threshold_data_type = idt_tdt_cfg
    num_steps = activation.get_num_possible_values() - 1
    if input_data_type in ["FLOAT32", "FLOAT16"] and round_thresh:
        pytest.skip(
            "Thresholds will not be rounded when inputs are floating-point. "
            "Test case is identical with floating-point input and round_thresh=False."
        )
    if input_data_type.is_fixed_point() and not threshold_data_type.is_fixed_point():
        pytest.skip("Fixed-point inputs and non-fixed-point thresholds are not supported.")

    if fold == -1:
        fold = num_input_channels
    pe = num_input_channels // fold
    if num_input_channels % pe != 0:
        pytest.skip("Invalid folding configuration. Skipping test.")

    output_data_type = activation
    if activation == DataType["BIPOLAR"]:
        activation_bias = 0
    else:
        activation_bias = activation.min()
        if narrow and activation.signed():
            activation_bias += 1

    # Generate thresholds with edge cases (min/max) and sort in ascending order
    thresholds = generate_edge_threshold_values(
        threshold_data_type, num_input_channels, num_steps, narrow, per_tensor
    )

    # provide non-decreasing/ascending thresholds
    thresholds = sort_thresholds_increasing(thresholds)

    # Make a Multithreshold graph and convert to thresholding binary search node
    model = make_single_multithresholding_modelwrapper(
        thresholds,
        input_data_type,
        threshold_data_type,
        output_data_type,
        activation_bias,
        num_input_vecs,
        num_input_channels,
    )

    # calculate reference output with edge case inputs (min/max values)
    x = generate_edge_input_tensor(input_data_type, tuple(num_input_vecs + [num_input_channels]))

    input_dict = {model.get_first_global_in(): x}
    y_expected = oxe.execute_onnx(model, input_dict)[model.get_first_global_out()]

    if output_data_type == DataType["BIPOLAR"]:
        # binary to bipolar
        y_expected = 2 * y_expected - 1

    model = model.transform(InferThresholdingLayer())

    # Perform functional validation of the InferThresholdingLayer transform
    y_produced = oxe.execute_onnx(model, input_dict)[model.get_first_global_out()]
    assert (y_produced.astype(np.float32) == y_expected.astype(np.float32)).all()

    # Transform to the specified implementation style, either the
    # RTL or HLS according to test parameters
    node = model.get_nodes_by_op_type(model.graph.node[0].op_type)[0]
    inst = getCustomOp(node)
    inst.set_nodeattr("preferred_impl_style", impl_style)
    model = model.transform(SpecializeLayers(test_fpga_part))
    model = model.transform(InferShapes())
    assert model.graph.node[0].op_type == "Thresholding_" + str(impl_style)

    node = model.get_nodes_by_op_type(model.graph.node[0].op_type)[0]
    inst = getCustomOp(node)
    inst.set_nodeattr("PE", pe)
    if round_thresh is True:
        if thresholds_all_constant(thresholds, input_data_type):
            # the output would not depend on the input: rejected
            with pytest.raises(ValueError, match="output is constant"):
                model.transform(RoundAndClipThresholds())
            return
        model = model.transform(RoundAndClipThresholds())
    model = model.transform(MinimizeWeightBitWidth())
    model = model.transform(GiveUniqueNodeNames())

    if exec_mode == "cppsim":
        model = model.transform(PrepareCppSim())
        model = model.transform(CompileCppSim())
        model = model.transform(SetExecMode("cppsim"))
    elif exec_mode == "rtlsim":
        model = model.transform(PrepareIP(test_fpga_part, target_clk_ns))
        model = model.transform(SetExecMode("rtlsim"))
        model = model.transform(HLSSynthIP())
        model = model.transform(PrepareRTLSim())

    y_produced = oxe.execute_onnx(model, input_dict)[model.get_first_global_out()]
    assert (y_produced.astype(np.float32) == y_expected.astype(np.float32)).all()

    if exec_mode == "rtlsim":
        if impl_style == "hls":
            hls_synt_res_est = model.analysis(hls_synth_res_estimation)
            assert model.graph.node[0].name in hls_synt_res_est
        node = model.get_nodes_by_op_type(model.graph.node[0].op_type)[0]
        inst = getCustomOp(node)
        cycles_rtlsim = inst.get_nodeattr("cycles_rtlsim")
        exp_cycles_dict = model.analysis(exp_cycles_per_layer)
        exp_cycles = exp_cycles_dict[node.name]
        assert np.isclose(exp_cycles, cycles_rtlsim, atol=15)
        assert exp_cycles != 0
        if impl_style == "hls":
            assert_midstream_reset(model, "Thresholding_hls", input_dict, y_produced)


@pytest.mark.parametrize("num_input_channels", [6])
@pytest.mark.parametrize(
    "num_input_vecs",
    [
        [1, 2, 2],
    ],
)
@pytest.mark.parametrize("activation", [DataType["INT4"]])
@pytest.mark.parametrize(
    "idt_tdt_cfg",
    [
        (DataType["INT8"], DataType["INT25"]),
    ],
)
@pytest.mark.parametrize("fold", [-1, 1, 2])
# 0: tool's choice, 1: all stage memories in BRAM, 512: default (LUTRAM here)
@pytest.mark.parametrize("depth_trigger_bram", [0, 1, 512])
@pytest.mark.parametrize("part", ["xcvc1902-vsva2197-2MP-e-S", "xczu7ev-ffvc1156-2-e"])
@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
def test_fpgadataflow_thresholding_stitched_ip(
    num_input_channels, num_input_vecs, activation, idt_tdt_cfg, fold, depth_trigger_bram, part
):
    input_data_type, threshold_data_type = idt_tdt_cfg
    num_steps = activation.get_num_possible_values() - 1

    if fold == -1:
        fold = num_input_channels
    pe = num_input_channels // fold

    output_data_type = activation
    activation_bias = activation.min()

    # Generate thresholds with edge cases (min/max) and sort in ascending order
    thresholds = generate_edge_threshold_values(
        threshold_data_type, num_input_channels, num_steps, False, False
    )

    # provide non-decreasing/ascending thresholds
    thresholds = sort_thresholds_increasing(thresholds)

    # Make a Multithreshold graph and convert to thresholding binary search node
    model = make_single_multithresholding_modelwrapper(
        thresholds,
        input_data_type,
        threshold_data_type,
        output_data_type,
        activation_bias,
        num_input_vecs,
        num_input_channels,
    )

    # calculate reference output with edge case inputs (min/max values)
    x = generate_edge_input_tensor(input_data_type, tuple(num_input_vecs + [num_input_channels]))

    input_dict = {model.get_first_global_in(): x}
    y_expected = oxe.execute_onnx(model, input_dict)[model.get_first_global_out()]

    model = model.transform(InferThresholdingLayer())

    # Transform to the specified implementation style, either the
    # RTL or HLS according to test parameters
    node = model.get_nodes_by_op_type(model.graph.node[0].op_type)[0]
    inst = getCustomOp(node)
    inst.set_nodeattr("preferred_impl_style", "hls")
    model = model.transform(SpecializeLayers(part))
    model = model.transform(InferShapes())
    assert model.graph.node[0].op_type == "Thresholding_hls"

    node = model.get_nodes_by_op_type(model.graph.node[0].op_type)[0]
    inst = getCustomOp(node)
    inst.set_nodeattr("PE", pe)
    inst.set_nodeattr("depth_trigger_bram", depth_trigger_bram)

    model = model.transform(MinimizeWeightBitWidth())
    model = model.transform(GiveUniqueNodeNames())
    # Run stitched-ip RTLsim to have the IP packaging in the test loop
    model = model.transform(InsertAndSetFIFODepths(part, target_clk_ns))
    model = model.transform(PrepareIP(part, target_clk_ns))
    model = model.transform(HLSSynthIP())
    model = model.transform(CreateStitchedIP(part, target_clk_ns))
    model.set_metadata_prop("exec_mode", "rtlsim")

    exec_ctx_dict = {"global_in": x}

    y_produced = oxe.execute_onnx(model, exec_ctx_dict)["global_out"]

    assert (
        y_expected == y_produced
    ).all(), "Output of ONNX model not matching output of stitched-IP RTL model!"


# One entry per run: the schedule depends on the folding and the backend, so
# those are covered across the entries rather than crossed. BIPOLAR and UINT4
# differ in the depth of the threshold search.
@pytest.mark.parametrize(
    "num_input_channels,num_input_vecs,fold,activation,impl_style",
    [
        (6, [1], -1, DataType["BIPOLAR"], "rtl"),
        (6, [1], 1, DataType["BIPOLAR"], "rtl"),
        (6, [1], 2, DataType["BIPOLAR"], "rtl"),
        (6, [1, 2, 2], -1, DataType["UINT4"], "rtl"),
        (16, [1], -1, DataType["UINT4"], "rtl"),
        (16, [1, 2, 2], 2, DataType["UINT4"], "rtl"),
        (6, [1], -1, DataType["BIPOLAR"], "hls"),
        (6, [1], 2, DataType["UINT4"], "hls"),
        (16, [1, 2, 2], 2, DataType["BIPOLAR"], "hls"),
        (6, [1], -1, DataType["UINT4"], "hls"),
        (6, [1], 2, DataType["BIPOLAR"], "hls"),
        (16, [1, 2, 2], 1, DataType["UINT4"], "hls"),
    ],
)
@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
@pytest.mark.node_tree_modeling
def test_fpgadataflow_analytical_characterization_thresholding(
    num_input_channels, num_input_vecs, fold, activation, impl_style
):
    input_data_type = threshold_data_type = DataType["INT8"]
    narrow = False  # BIPOLAR requires it
    per_tensor = False
    num_steps = activation.get_num_possible_values() - 1

    if fold == -1:
        fold = num_input_channels
    pe = num_input_channels // fold

    output_data_type = activation
    activation_bias = 0 if activation == DataType["BIPOLAR"] else activation.min()

    # Generate thresholds and sort in ascending order
    thresholds = generate_edge_threshold_values(
        threshold_data_type, num_input_channels, num_steps, narrow, per_tensor
    )

    # provide non-decreasing/ascending thresholds
    thresholds = sort_thresholds_increasing(thresholds)

    # Make a Multithreshold graph and convert to thresholding binary search node
    model = make_single_multithresholding_modelwrapper(
        thresholds,
        input_data_type,
        threshold_data_type,
        output_data_type,
        activation_bias,
        num_input_vecs,
        num_input_channels,
    )

    model = model.transform(InferThresholdingLayer())

    # Transform to the specified implementation style, either the
    # RTL or HLS according to test parameters
    node = model.get_nodes_by_op_type(model.graph.node[0].op_type)[0]
    inst = getCustomOp(node)
    inst.set_nodeattr("preferred_impl_style", impl_style)
    model = model.transform(SpecializeLayers(test_fpga_part))
    model = model.transform(InferShapes())
    assert model.graph.node[0].op_type == "Thresholding_" + str(impl_style)

    node = model.get_nodes_by_op_type(model.graph.node[0].op_type)[0]
    inst = getCustomOp(node)
    inst.set_nodeattr("PE", pe)

    node_details = (
        "Thr",
        input_data_type,
        threshold_data_type,
        output_data_type,
        activation_bias,
        num_input_vecs,
        num_input_channels,
        pe,
        narrow,
        per_tensor,
        activation,
        impl_style,
    )

    # TAV tolerances are fractions -- of the tokens moved and of the frame
    # length -- with a floor for the fixed part of the error (wind-up, adder
    # tree depth, the cycle rtlsim's period rounds away). The floors are the
    # flat budgets this test used before the split, so nothing that passed
    # then fails now; the fractions are what govern once the frame is long
    # enough to exceed them.
    max_allowed_volume_frac = 0.02
    volume_const = 8
    max_allowed_length_frac = 0.02
    length_const = 6

    assert tree_model_test(
        model,
        node_details,
        test_fpga_part,
        target_clk_ns,
        max_allowed_volume_frac,
        max_allowed_length_frac,
        volume_const,
        length_const,
    ), "characterized TAV does not match RTLsim'd one!"


@pytest.mark.parametrize("num_input_channels", [6, 16])
@pytest.mark.parametrize("activation", [DataType["UINT4"], DataType["INT4"]])
@pytest.mark.parametrize(
    "idt_tdt_cfg",
    [
        (DataType["INT8"], DataType["INT8"]),
        (DataType["UINT8"], DataType["UINT8"]),
    ],
)
@pytest.mark.parametrize("fold", [-1, 2])
# 0: tool's choice, 1: all stage memories in BRAM, 4: LUTRAM for the first stages
@pytest.mark.parametrize("depth_trigger_bram", [0, 1, 4])
@pytest.mark.parametrize("exec_mode", ["cppsim", "rtlsim"])
@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
def test_fpgadataflow_thresholding_hls_depth_trigger(
    num_input_channels,
    activation,
    idt_tdt_cfg,
    fold,
    depth_trigger_bram,
    exec_mode,
):
    """Test HLS Thresholding with stage memories in LUTRAM, BRAM or of the tool's choice."""
    part = "xczu3eg-sbva484-1-e"
    num_input_vecs = [1]
    input_data_type, threshold_data_type = idt_tdt_cfg
    num_steps = activation.get_num_possible_values() - 1

    if fold == -1:
        fold = num_input_channels
    pe = num_input_channels // fold
    if num_input_channels % pe != 0:
        pytest.skip("Invalid folding configuration. Skipping test.")

    output_data_type = activation
    activation_bias = activation.min()

    # Generate thresholds with edge cases and sort in ascending order
    thresholds = generate_edge_threshold_values(
        threshold_data_type, num_input_channels, num_steps, False, False
    )
    thresholds = sort_thresholds_increasing(thresholds)

    model = make_single_multithresholding_modelwrapper(
        thresholds,
        input_data_type,
        threshold_data_type,
        output_data_type,
        activation_bias,
        num_input_vecs,
        num_input_channels,
    )

    # Calculate reference output
    x = generate_edge_input_tensor(input_data_type, tuple(num_input_vecs + [num_input_channels]))
    input_dict = {model.get_first_global_in(): x}
    y_expected = oxe.execute_onnx(model, input_dict)[model.get_first_global_out()]

    model = model.transform(InferThresholdingLayer())

    # Transform to HLS implementation
    node = model.get_nodes_by_op_type(model.graph.node[0].op_type)[0]
    inst = getCustomOp(node)
    inst.set_nodeattr("preferred_impl_style", "hls")
    model = model.transform(SpecializeLayers(part))
    model = model.transform(InferShapes())
    assert model.graph.node[0].op_type == "Thresholding_hls"

    node = model.get_nodes_by_op_type(model.graph.node[0].op_type)[0]
    inst = getCustomOp(node)
    inst.set_nodeattr("PE", pe)
    inst.set_nodeattr("depth_trigger_bram", depth_trigger_bram)

    model = model.transform(RoundAndClipThresholds())
    model = model.transform(MinimizeWeightBitWidth())
    model = model.transform(GiveUniqueNodeNames())

    if exec_mode == "cppsim":
        model = model.transform(PrepareCppSim())
        model = model.transform(CompileCppSim())
        model = model.transform(SetExecMode("cppsim"))
    elif exec_mode == "rtlsim":
        model = model.transform(PrepareIP(part, target_clk_ns))
        model = model.transform(SetExecMode("rtlsim"))
        model = model.transform(HLSSynthIP())
        model = model.transform(PrepareRTLSim())

    y_produced = oxe.execute_onnx(model, input_dict)[model.get_first_global_out()]
    assert (y_produced.astype(np.float32) == y_expected.astype(np.float32)).all()

    if exec_mode == "rtlsim":
        hls_synt_res_est = model.analysis(hls_synth_res_estimation)
        assert model.graph.node[0].name in hls_synt_res_est
        node = model.get_nodes_by_op_type(model.graph.node[0].op_type)[0]
        inst = getCustomOp(node)
        cycles_rtlsim = inst.get_nodeattr("cycles_rtlsim")
        exp_cycles_dict = model.analysis(exp_cycles_per_layer)
        exp_cycles = exp_cycles_dict[node.name]
        assert np.isclose(exp_cycles, cycles_rtlsim, atol=15)
        assert exp_cycles != 0


@pytest.mark.fpgadataflow
def test_rtl_thresholding_unsorted_assertion():
    """Test that RTL thresholding raises an assertion error for unsorted thresholds.

    RTL thresholding uses binary search, which requires thresholds to be sorted
    in ascending order. This test verifies that an AssertionError is raised
    when attempting to generate parameters with unsorted thresholds.
    """
    num_input_channels = 4
    num_steps = 3
    input_data_type = DataType["INT8"]
    threshold_data_type = DataType["INT8"]
    output_data_type = DataType["UINT2"]
    activation_bias = 0
    num_input_vecs = [1, 4, 4]
    pe = 2

    # Generate thresholds but do NOT sort them - intentionally unsorted
    thresholds = gen_finn_dt_tensor(threshold_data_type, (num_input_channels, num_steps))
    # Reverse to ensure they're definitely not sorted
    thresholds = thresholds[:, ::-1].copy()

    model = make_single_multithresholding_modelwrapper(
        thresholds,
        input_data_type,
        threshold_data_type,
        output_data_type,
        activation_bias,
        num_input_vecs,
        num_input_channels,
    )

    model = model.transform(InferThresholdingLayer())
    # inference sorts the thresholds, so unsort them again behind its back
    model.set_initializer(model.graph.node[0].input[1], thresholds)

    # Set preferred_impl_style to RTL
    node = model.graph.node[0]
    inst = getCustomOp(node)
    inst.set_nodeattr("preferred_impl_style", "rtl")

    # Specialize to RTL variant
    model = model.transform(SpecializeLayers("xcvc1902-vsva2197-2MP-e-S"))
    assert model.graph.node[0].op_type == "Thresholding_rtl"

    node = model.graph.node[0]
    inst = getCustomOp(node)
    inst.set_nodeattr("PE", pe)

    # Try to generate params - should raise AssertionError due to unsorted thresholds
    build_dir = make_build_dir("test_unsorted_thresh_")
    with pytest.raises(AssertionError, match="sorted in ascending order"):
        inst.generate_params(model, build_dir)


# 2D (NC), 3D (NWC), 4D (NHWC), plus a higher rank for rank-agnostic behavior.
@pytest.mark.parametrize(
    "num_input_vecs",
    [
        pytest.param([1], id="nc"),
        pytest.param([1, 4], id="nwc"),
        pytest.param([1, 2, 2], id="nhwc"),
        pytest.param([1, 2, 2, 2], id="rank5"),
    ],
)
@pytest.mark.parametrize("num_input_channels", [6, 16])
@pytest.mark.fpgadataflow
def test_fpgadataflow_thresholding_data_layout(num_input_vecs, num_input_channels):
    """Check that the HW Thresholding execute_node thresholds the channels-last
    axis regardless of tensor rank, matching the MultiThreshold reference."""
    input_data_type = DataType["INT8"]
    threshold_data_type = DataType["INT8"]
    activation = DataType["INT4"]
    num_steps = activation.get_num_possible_values() - 1

    thresholds = generate_edge_threshold_values(threshold_data_type, num_input_channels, num_steps)
    thresholds = sort_thresholds_increasing(thresholds)

    model = make_single_multithresholding_modelwrapper(
        thresholds,
        input_data_type,
        threshold_data_type,
        activation,
        activation.min(),
        num_input_vecs,
        num_input_channels,
    )

    x = generate_edge_input_tensor(input_data_type, tuple(num_input_vecs + [num_input_channels]))
    input_dict = {model.get_first_global_in(): x}
    # Golden reference from the MultiThreshold node before conversion
    y_expected = oxe.execute_onnx(model, input_dict)[model.get_first_global_out()]

    # Converting to the HW Thresholding node and re-running exercises the
    # execute_node layout handling under test
    model = model.transform(InferThresholdingLayer())
    y_produced = oxe.execute_onnx(model, input_dict)[model.get_first_global_out()]

    assert (y_produced.astype(np.float32) == y_expected.astype(np.float32)).all()


# Output datatypes wider than the $clog2(numSteps+1) bits the binary search needs:
# the RTL stage count and threshold layout must follow numSteps, and the output
# must carry the biased result in the declared width.
@pytest.mark.parametrize(
    "num_steps,activation_bias,output_data_type",
    [
        pytest.param(7, -4, DataType["INT4"], id="n7_bias-4_int4"),
        pytest.param(15, -8, DataType["INT8"], id="n15_bias-8_int8"),
        pytest.param(7, 0, DataType["UINT8"], id="n7_bias0_uint8"),
        pytest.param(3, 4, DataType["UINT3"], id="n3_bias4_uint3"),
    ],
)
@pytest.mark.parametrize("pe", [1, 2])
@pytest.mark.parametrize("runtime_writeable", [0, 1])
@pytest.mark.fpgadataflow
@pytest.mark.vivado
def test_fpgadataflow_thresholding_rtl_wide_output(
    num_steps, activation_bias, output_data_type, pe, runtime_writeable
):
    num_input_channels = 4
    num_input_vecs = [1, 2, 2]
    input_data_type = DataType["INT8"]

    # distinct thresholds, so that only the output width is under test here
    values = np.arange(input_data_type.min(), input_data_type.max() + 1)
    thresholds = np.stack(
        [
            np.sort(np.random.choice(values, num_steps, replace=False))
            for _ in range(num_input_channels)
        ]
    ).astype(np.float32)
    model = make_single_multithresholding_modelwrapper(
        thresholds,
        input_data_type,
        input_data_type,
        output_data_type,
        activation_bias,
        num_input_vecs,
        num_input_channels,
    )
    x = generate_edge_input_tensor(input_data_type, tuple(num_input_vecs + [num_input_channels]))
    input_dict = {model.get_first_global_in(): x}
    y_expected = oxe.execute_onnx(model, input_dict)[model.get_first_global_out()]

    model = model.transform(InferThresholdingLayer())
    getCustomOp(model.graph.node[0]).set_nodeattr("preferred_impl_style", "rtl")
    model = model.transform(SpecializeLayers(test_fpga_part))
    assert model.graph.node[0].op_type == "Thresholding_rtl"
    inst = getCustomOp(model.graph.node[0])
    inst.set_nodeattr("PE", pe)
    inst.set_nodeattr("runtime_writeable_weights", runtime_writeable)
    model = model.transform(GiveUniqueNodeNames())

    if runtime_writeable:
        # the AXI-lite interface only exists in the stitched IP; read back the
        # embedded initial thresholds through it as well
        weight_stream = make_runtime_weight_stream(inst, thresholds)
        model = model.transform(InsertFIFO(True))
        model = model.transform(SpecializeLayers(test_fpga_part))
        model = model.transform(GiveUniqueNodeNames())
        model = model.transform(PrepareIP(test_fpga_part, target_clk_ns))
        model = model.transform(HLSSynthIP())
        model = model.transform(CreateStitchedIP(test_fpga_part, target_clk_ns))
        model = model.transform(PrepareRTLSim())
        model.set_metadata_prop("exec_mode", "rtlsim")
        read_back = []

        def read_weights(sim):
            addresses = [4 * i for i in range(len(weight_stream))]
            handle = sim.read_axilite("s_axilite_0", iter(addresses))
            sim.run()
            read_back.extend(int(handle[a], 16) for a in addresses)

        ctx = dict(input_dict)
        rtlsim_exec(model, ctx, pre_hook=read_weights)
        y_produced = ctx[model.get_first_global_out()]
        assert read_back == weight_stream
    else:
        model = model.transform(PrepareIP(test_fpga_part, target_clk_ns))
        model = model.transform(SetExecMode("rtlsim"))
        model = model.transform(HLSSynthIP())
        model = model.transform(PrepareRTLSim())
        y_produced = oxe.execute_onnx(model, input_dict)[model.get_first_global_out()]

    np.testing.assert_array_equal(y_produced, y_expected)


def make_threshold_pattern(pattern, num_channels, num_steps, dt):
    """Thresholds per channel: shuffled distinct values, sorted with duplicates,
    shuffled with duplicates, or all equal."""
    values = np.arange(dt.min(), dt.max() + 1)
    rows = []
    for _ in range(num_channels):
        if pattern == "constant":
            row = np.full(num_steps, np.random.choice(values))
        else:
            row = np.random.choice(values, num_steps, replace=(pattern != "shuffled"))
            row = np.random.permutation(row) if "shuffled" in pattern else np.sort(row)
        rows.append(row)
    return np.stack(rows).astype(np.float32)


@pytest.mark.parametrize("pattern", ["shuffled", "duplicates", "shuffled_duplicates", "constant"])
@pytest.mark.fpgadataflow
def test_infer_thresholding_sorts_thresholds(pattern):
    """InferThresholdingLayer sorts thresholds per channel without changing the result."""
    num_channels, num_steps = 4, 15
    idt = DataType["INT4"]
    thresholds = make_threshold_pattern(pattern, num_channels, num_steps, idt)
    model = make_single_multithresholding_modelwrapper(
        thresholds, idt, idt, DataType["UINT4"], 0, [1, 4, 4], num_channels
    )
    x = gen_finn_dt_tensor(idt, (1, 4, 4, num_channels))
    input_dict = {model.get_first_global_in(): x}
    y_expected = oxe.execute_onnx(model, input_dict)[model.get_first_global_out()]

    model = model.transform(InferThresholdingLayer())
    node = model.get_nodes_by_op_type("Thresholding")[0]
    np.testing.assert_array_equal(
        model.get_initializer(node.input[1]), np.sort(thresholds, axis=-1)
    )
    y_produced = oxe.execute_onnx(model, input_dict)[model.get_first_global_out()]
    np.testing.assert_array_equal(y_produced, y_expected)


@pytest.mark.fpgadataflow
def test_thresholding_rtl_runtime_weight_file_sorts():
    """The runtime weight file is sorted whatever order the thresholds come in."""
    num_channels, num_steps = 4, 15
    idt = DataType["INT8"]
    thresholds = make_threshold_pattern("shuffled_duplicates", num_channels, num_steps, idt)
    model = make_single_multithresholding_modelwrapper(
        np.sort(thresholds, axis=-1), idt, idt, DataType["UINT4"], 0, [1], num_channels
    )
    model = model.transform(InferThresholdingLayer())
    getCustomOp(model.graph.node[0]).set_nodeattr("preferred_impl_style", "rtl")
    model = model.transform(SpecializeLayers(test_fpga_part))
    inst = getCustomOp(model.graph.node[0])
    inst.set_nodeattr("PE", 2)
    assert make_runtime_weight_stream(inst, thresholds) == make_runtime_weight_stream(
        inst, np.sort(thresholds, axis=-1)
    )


# The binary search must count thresholds <= x correctly for non-decreasing
# thresholds with duplicates; unsorted ones are sorted by inference.
@pytest.mark.parametrize("pattern", ["shuffled", "duplicates", "shuffled_duplicates", "constant"])
@pytest.mark.parametrize("pe", [1, 2])
@pytest.mark.fpgadataflow
@pytest.mark.vivado
def test_fpgadataflow_thresholding_rtl_unsorted_duplicates(pattern, pe):
    num_channels, num_steps = 4, 15
    num_input_vecs = [1, 4, 4]
    idt = DataType["INT4"]
    thresholds = make_threshold_pattern(pattern, num_channels, num_steps, idt)
    model = make_single_multithresholding_modelwrapper(
        thresholds, idt, idt, DataType["UINT4"], 0, num_input_vecs, num_channels
    )
    x = generate_edge_input_tensor(idt, tuple(num_input_vecs + [num_channels]))
    input_dict = {model.get_first_global_in(): x}
    y_expected = oxe.execute_onnx(model, input_dict)[model.get_first_global_out()]

    model = model.transform(InferThresholdingLayer())
    getCustomOp(model.graph.node[0]).set_nodeattr("preferred_impl_style", "rtl")
    model = model.transform(SpecializeLayers(test_fpga_part))
    assert model.graph.node[0].op_type == "Thresholding_rtl"
    getCustomOp(model.graph.node[0]).set_nodeattr("PE", pe)
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(PrepareIP(test_fpga_part, target_clk_ns))
    model = model.transform(SetExecMode("rtlsim"))
    model = model.transform(HLSSynthIP())
    model = model.transform(PrepareRTLSim())
    y_produced = oxe.execute_onnx(model, input_dict)[model.get_first_global_out()]
    np.testing.assert_array_equal(y_produced, y_expected)


@pytest.mark.parametrize("impl_style", ["", "hls", "rtl"])
@pytest.mark.fpgadataflow
def test_specialize_thresholding_mlo_rtl_only(impl_style):
    """MLO threshold sets (in1_V) exist in RTL only, so an MLO Thresholding node
    becomes Thresholding_rtl, with a warning if HLS was preferred."""
    num_channels, num_steps = 4, 15
    idt = DataType["INT8"]
    thresholds = make_threshold_pattern("duplicates", num_channels, num_steps, idt)
    model = make_single_multithresholding_modelwrapper(
        thresholds, idt, idt, DataType["UINT4"], 0, [1], num_channels
    )
    model = model.transform(InferThresholdingLayer())
    inst = getCustomOp(model.graph.node[0])
    inst.set_nodeattr("preferred_impl_style", impl_style)
    inst.set_nodeattr("mlo_max_iter", 2)
    if impl_style == "hls":
        with pytest.warns(UserWarning, match="does not support MLO"):
            model = model.transform(SpecializeLayers(test_fpga_part))
    else:
        model = model.transform(SpecializeLayers(test_fpga_part))
    assert model.graph.node[0].op_type == "Thresholding_rtl"


# (numSteps, PE, NumChannels, threshold bits) of the out-of-context study and the
# BRAM36 and LUT counts measured post-route on xczu7ev with the default depth
# triggers; LUTs are compared for the large configurations only, as Vivado packs
# tiny constant memories into fewer LUTs
@pytest.mark.parametrize(
    "cfg,bram36,luts",
    [
        ((3, 16, 64, 8), 0, None),
        ((15, 1, 64, 8), 0.5, None),
        ((15, 4, 64, 8), 0, None),
        ((15, 16, 512, 16), 0, 2507),
        ((255, 4, 64, 16), 8, 826),
        ((255, 16, 512, 16), 64, 3056),
    ],
)
@pytest.mark.fpgadataflow
def test_thresholding_rtl_memory_estimate(cfg, bram36, luts):
    """Default depth triggers and the memory estimate follow the RTL's RAM_STYLE
    selection: stage memories of 512 entries or more in BRAM, the others in LUTs."""
    num_steps, pe, num_channels, wbits = cfg
    dt = DataType["INT%d" % wbits]
    thresholds = make_threshold_pattern("duplicates", num_channels, num_steps, dt)
    model = make_single_multithresholding_modelwrapper(
        thresholds,
        dt,
        dt,
        DataType["UINT%d" % math.ceil(math.log2(num_steps + 1))],
        0,
        [1],
        num_channels,
    )
    model = model.transform(InferThresholdingLayer())
    getCustomOp(model.graph.node[0]).set_nodeattr("preferred_impl_style", "rtl")
    model = model.transform(SpecializeLayers(test_fpga_part))
    inst = getCustomOp(model.graph.node[0])
    inst.set_nodeattr("PE", pe)

    assert inst.bram_estimation(test_fpga_part) == 2 * bram36  # in BRAM18
    assert inst.uram_estimation(test_fpga_part) == 0
    if luts is not None:
        assert abs(inst.lut_estimation(test_fpga_part) - luts) <= 0.1 * luts
    # a BRAM trigger alone must not move memories into URAM
    inst.set_nodeattr("depth_trigger_bram", 64)
    assert inst.uram_estimation(test_fpga_part) == 0


@pytest.mark.parametrize("impl_style", ["rtl", "hls"])
@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
def test_fpgadataflow_thresholding_threshold_at_type_minimum(impl_style):
    """A threshold equal to the minimum of the threshold type, which is narrower
    than the input type, must not count for inputs below that minimum.

    The thresholds {-8, 3, 5} fit INT4 exactly, so MinimizeWeightBitWidth picks
    INT4 for an INT8 input. An RTL saturating its input into the threshold type
    maps x = -100 to -8 and counts -8 <= -8.
    """
    num_channels, pe = 2, 1
    input_data_type, output_data_type = DataType["INT8"], DataType["UINT2"]
    thresholds = np.array([[-8, 3, 5], [-8, 3, 5]], dtype=np.float32)
    model = make_single_multithresholding_modelwrapper(
        thresholds, input_data_type, DataType["INT8"], output_data_type, 0, [1], num_channels
    )
    x = np.array([[-100, -9]], dtype=np.float32)
    y_expected = oxe.execute_onnx(model, {"inp": x})["outp"]
    assert (y_expected == 0).all()

    model = model.transform(InferThresholdingLayer())
    getCustomOp(model.graph.node[0]).set_nodeattr("preferred_impl_style", impl_style)
    model = model.transform(SpecializeLayers(test_fpga_part))
    getCustomOp(model.graph.node[0]).set_nodeattr("PE", pe)
    model = model.transform(RoundAndClipThresholds())
    model = model.transform(MinimizeWeightBitWidth())
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(PrepareIP(test_fpga_part, target_clk_ns))
    model = model.transform(HLSSynthIP())
    model = model.transform(SetExecMode("rtlsim"))
    model = model.transform(PrepareRTLSim())

    y_produced = oxe.execute_onnx(model, {"inp": x})["outp"]
    assert (y_produced == y_expected).all()


def _minimize_round_and_execute(model, x):
    """MinimizeWeightBitWidth before RoundAndClipThresholds, as in
    step_minimize_bit_width, then the Python execution of the result."""
    model = model.transform(MinimizeWeightBitWidth())
    model = model.transform(InferDataTypes())
    model = model.transform(RoundAndClipThresholds())
    model = model.transform(InferDataTypes())
    model = model.transform(MinimizeWeightBitWidth())
    return (
        model,
        oxe.execute_onnx(model, {model.graph.input[0].name: x})[model.graph.output[0].name],
    )


@pytest.mark.fpgadataflow
def test_thresholding_minimize_negative_thresholds_unsigned_input():
    """Thresholds below the range of an unsigned input (always met) must not
    stop MinimizeWeightBitWidth, which runs before RoundAndClipThresholds
    clips them: the datatype covers the thresholds clipped to the input
    range, and the result is unchanged."""
    idt, odt = DataType["UINT8"], DataType["UINT2"]
    thresholds = np.array([[-30, -5, 7], [2, 100, 300]], dtype=np.float32)
    model = make_single_multithresholding_modelwrapper(
        thresholds, idt, DataType["INT32"], odt, 0, [16], 2
    )
    x = gen_finn_dt_tensor(idt, (16, 2))
    y_expected = oxe.execute_onnx(model, {"inp": x})["outp"]
    model = model.transform(InferThresholdingLayer())
    model, y = _minimize_round_and_execute(model, x)
    assert (y == y_expected).all()
    assert not model.get_tensor_datatype(model.graph.node[0].input[1]).signed()


@pytest.mark.fpgadataflow
def test_thresholding_minimize_after_xnor_dotprod():
    """A stand-alone Thresholding after an XNOR-popcount DotProd: the popcount
    is unsigned, and always-on channels carry negative thresholds (the
    streamlined bipolar corrections), formerly fused into the dot-product layer."""
    mw, mh = 16, 4
    bipolar = DataType["BIPOLAR"]
    w = gen_finn_dt_tensor(bipolar, (mw, mh))
    t = np.array([[-40], [-3], [5], [9]], dtype=np.float32)
    spec = {
        "W": w, "T": t, "pe": 2, "simd": 4, "idt": bipolar, "wdt": bipolar,
        "tdt": DataType["INT32"], "odt": bipolar,
    }  # fmt: skip
    model = hw_mlp_maker([spec]).transform(InferShapes())
    x = gen_finn_dt_tensor(bipolar, (1, mw))
    y_expected = oxe.execute_onnx(model, {"act_0": x})["act_1"]
    for node in model.get_nodes_by_op_type("DotProd"):
        getCustomOp(node).minimize_accumulator_width(model)
    model = model.transform(InferDataTypes())
    assert not model.get_tensor_datatype("acc_0").signed()
    model, y = _minimize_round_and_execute(model, x)
    assert (y == y_expected).all()

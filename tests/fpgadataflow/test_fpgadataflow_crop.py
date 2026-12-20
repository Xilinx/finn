############################################################################
# Copyright (C) 2025, Advanced Micro Devices, Inc.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Copyright for portions of this file is held by AMD and Microsoft under
# MIT license as part of project Brainsmith.
# All other copyright is held by AMD and is provided under BSD-3-Clause license.
#
# Note: This test was originally written by Josh Monson and was adjusted.
#
############################################################################

import pytest

import numpy as np
from onnx import TensorProto, helper, numpy_helper
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.general import GiveUniqueNodeNames
from qonnx.transformation.infer_datatypes import InferDataTypes
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.util.basic import gen_finn_dt_tensor, qonnx_make_model

import finn.core.onnx_exec as oxe
from finn.analysis.fpgadataflow.exp_cycles_per_layer import exp_cycles_per_layer
from finn.transformation.fpgadataflow.compile_cppsim import CompileCppSim
from finn.transformation.fpgadataflow.convert_to_hw_layers import (
    InferCrop,
    InferSelectTokenLayer,
    MergeConsecutiveCrops,
)
from finn.transformation.fpgadataflow.create_stitched_ip import CreateStitchedIP
from finn.transformation.fpgadataflow.fifo_sizing.tree_models.base import get_tree_model
from finn.transformation.fpgadataflow.hlssynth_ip import HLSSynthIP
from finn.transformation.fpgadataflow.insert_fifo import InsertFIFO
from finn.transformation.fpgadataflow.prepare_cppsim import PrepareCppSim
from finn.transformation.fpgadataflow.prepare_ip import PrepareIP
from finn.transformation.fpgadataflow.prepare_rtlsim import PrepareRTLSim
from finn.transformation.fpgadataflow.set_exec_mode import SetExecMode
from finn.transformation.fpgadataflow.specialize_layers import SpecializeLayers
from finn.util.vivado import parse_ooc_synth_results
from finn_test_helpers import assert_midstream_reset, tree_model_test

FPGA_PART = "xc7z020clg400-1"
CLK_NS = 10


def make_crop_modelwrapper(ishape, axis, indices, idt):
    indices = np.asarray(indices, dtype=np.int64)
    inp = helper.make_tensor_value_info("inp", TensorProto.FLOAT, ishape)
    outp = helper.make_tensor_value_info("outp", TensorProto.FLOAT, None)
    gather = helper.make_node("Gather", ["inp", "indices"], ["outp"], axis=axis)
    graph = helper.make_graph(
        [gather],
        "crop-model",
        [inp],
        [outp],
        [numpy_helper.from_array(indices, name="indices")],
    )
    model = ModelWrapper(
        qonnx_make_model(graph, producer_name="crop-model"),
        fix_missing_initializer_valueinfo=True,
    )
    model = model.transform(InferShapes())
    model.set_tensor_datatype("inp", idt)
    model.set_tensor_datatype("outp", idt)
    return model


def make_gathers_modelwrapper(ishape, gathers, idt=DataType["INT8"]):
    """Gathers in a chain, one (axis, indices) each, as an export writes a crop."""
    inp = helper.make_tensor_value_info("inp", TensorProto.FLOAT, ishape)
    outp = helper.make_tensor_value_info("outp", TensorProto.FLOAT, None)
    nodes, inits, src = [], [], "inp"
    for i, (axis, indices) in enumerate(gathers):
        dst = "outp" if i == len(gathers) - 1 else f"g{i}"
        nodes.append(helper.make_node("Gather", [src, f"idx{i}"], [dst], axis=axis))
        inits.append(numpy_helper.from_array(np.asarray(indices, dtype=np.int64), f"idx{i}"))
        src = dst
    graph = helper.make_graph(nodes, "gathers", [inp], [outp], inits)
    model = ModelWrapper(qonnx_make_model(graph), fix_missing_initializer_valueinfo=True)
    model = model.transform(InferShapes())
    model.set_tensor_datatype("inp", idt)
    return model.transform(InferDataTypes())


# Gathers InferCrop leaves: the channel axis, the batch axis, gaps, a scalar index
@pytest.mark.parametrize(
    "ishape,axis,indices",
    [
        pytest.param([1, 6, 7, 3], 3, [0, 1], id="channels"),
        pytest.param([2, 6, 7, 3], 0, [1], id="batch"),
        pytest.param([1, 6, 7, 3], 1, [1, 3], id="gap"),
        pytest.param([1, 6, 7, 3], 2, 4, id="scalar"),
    ],
)
@pytest.mark.fpgadataflow
def test_infer_crop_leaves_other_gathers(ishape, axis, indices):
    model = make_gathers_modelwrapper(ishape, [(axis, indices)])
    model = model.transform(InferCrop())
    assert [n.op_type for n in model.graph.node] == ["Gather"]


# Input shape and the (axis, indices) of the two Gathers: height then width,
# width twice, the width of a WC tensor twice
@pytest.mark.parametrize(
    "ishape,gathers,box",
    [
        pytest.param([1, 6, 7, 3], [(1, [1, 2, 3, 4]), (2, [2, 3, 4, 5])], [1, 1, 2, 1], id="hw"),
        pytest.param([6, 7, 3], [(1, [1, 2, 3, 4, 5]), (-2, [1, 2])], [0, 0, 2, 3], id="ww"),
        pytest.param([7, 3], [(0, [0, 1, 2, 3, 4, 5]), (0, [3, 4])], [0, 0, 3, 2], id="2d"),
    ],
)
@pytest.mark.fpgadataflow
def test_merge_consecutive_crops(ishape, gathers, box):
    x = gen_finn_dt_tensor(DataType["INT8"], ishape)
    y = x
    for axis, indices in gathers:
        y = np.take(y, indices, axis=axis)
    model = make_gathers_modelwrapper(ishape, gathers)
    model = model.transform(InferCrop())
    assert [n.op_type for n in model.graph.node] == ["Crop", "Crop"]
    model = model.transform(MergeConsecutiveCrops())
    assert [n.op_type for n in model.graph.node] == ["Crop"]
    crop = getCustomOp(model.graph.node[0])
    sides = ["CropNorth", "CropSouth", "CropWest", "CropEast"]
    assert [crop.get_nodeattr(side) for side in sides] == box
    assert np.array_equal(oxe.execute_onnx(model, {"inp": x})["outp"], y)


@pytest.mark.fpgadataflow
def test_merge_consecutive_crops_skips_fork():
    model = make_gathers_modelwrapper([1, 6, 7, 3], [(1, [1, 2, 3, 4]), (2, [2, 3])])
    model = model.transform(InferCrop())
    fork = helper.make_tensor_value_info("fork", TensorProto.FLOAT, None)
    model.graph.node.append(helper.make_node("Identity", [model.graph.node[0].output[0]], ["fork"]))
    model.graph.output.append(fork)
    model = model.transform(MergeConsecutiveCrops())
    assert [n.op_type for n in model.graph.node] == ["Crop", "Crop", "Identity"]


def prepare_crop_stitched_ip_model(model):
    model = model.transform(InsertFIFO(create_shallow_fifos=True))
    model = model.transform(SpecializeLayers(FPGA_PART))
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(PrepareIP(FPGA_PART, CLK_NS))
    model = model.transform(HLSSynthIP())
    return model.transform(CreateStitchedIP(FPGA_PART, CLK_NS))


# Input shape, Gather axis/indices, and SIMD are coupled to cover both spatial
# axes, all channel-folding extremes, and the special 2D/4D representations.
@pytest.mark.parametrize(
    "config",
    [
        pytest.param(([3, 4, 4], 0, [1, 2], 1), id="3d-height-simd1"),
        pytest.param(([3, 4, 4], 1, [1, 2], 2), id="3d-width-simd2"),
        pytest.param(([4, 4], 0, [0, 1, 2], 4), id="2d-width-simd4"),
        pytest.param(([1, 3, 4, 4], 2, [1, 2], 4), id="4d-width-simd4"),
    ],
)
@pytest.mark.parametrize(
    "impl_style,idt,exec_mode",
    [
        pytest.param("hls", DataType["INT8"], "cppsim", id="hls-INT8-cppsim"),
        pytest.param("hls", DataType["INT8"], "rtlsim", id="hls-INT8-rtlsim"),
        pytest.param("hls", DataType["FLOAT32"], "cppsim", id="hls-FLOAT32-cppsim"),
        pytest.param("hls", DataType["FLOAT32"], "rtlsim", id="hls-FLOAT32-rtlsim"),
        pytest.param("rtl", DataType["INT8"], "rtlsim", id="rtl-INT8-rtlsim"),
        pytest.param("rtl", DataType["INT8"], "stitched_rtlsim", id="rtl-INT8-stitched-rtlsim"),
        pytest.param("rtl", DataType["UINT4"], "rtlsim", id="rtl-UINT4-rtlsim"),
        pytest.param("rtl", DataType["UINT4"], "stitched_rtlsim", id="rtl-UINT4-stitched-rtlsim"),
        pytest.param("rtl", DataType["INT6"], "rtlsim", id="rtl-INT6-rtlsim"),
        pytest.param("rtl", DataType["INT6"], "stitched_rtlsim", id="rtl-INT6-stitched-rtlsim"),
    ],
)
@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
def test_fpgadataflow_crop(config, idt, impl_style, exec_mode):
    ishape, axis, indices, simd = config
    # Stitched execution reserves the leading dimension for batch size. Promote
    # unbatched Crop inputs while preserving the spatial axis under test.
    if exec_mode == "stitched_rtlsim" and len(ishape) < 4:
        ishape = [1] + ishape
        axis += 1
    input_tensor = gen_finn_dt_tensor(idt, ishape)
    input_dict = {"inp": input_tensor}
    y_expected = np.take(input_tensor, indices, axis=axis)
    model = make_crop_modelwrapper(ishape, axis, indices, idt)

    # Golden reference from the original Gather graph.
    y_produced = oxe.execute_onnx(model, input_dict)["outp"]
    assert np.array_equal(y_produced, y_expected), "Execution of Gather model failed"

    model = model.transform(InferCrop())
    crop_nodes = model.get_nodes_by_op_type("Crop")
    assert len(crop_nodes) == 1
    crop = getCustomOp(crop_nodes[0])
    crop.set_nodeattr("preferred_impl_style", impl_style)
    crop.set_nodeattr("SIMD", simd)

    # Check the inferred hardware-independent node before specialization.
    y_produced = oxe.execute_onnx(model, input_dict)["outp"]
    assert np.array_equal(y_produced, y_expected), "Execution of inferred Crop failed"

    model = model.transform(SpecializeLayers(FPGA_PART))
    expected_op_type = f"Crop_{impl_style}"
    assert len(model.get_nodes_by_op_type(expected_op_type)) == 1

    if exec_mode == "cppsim":
        model = model.transform(GiveUniqueNodeNames())
        model = model.transform(PrepareCppSim())
        model = model.transform(CompileCppSim())
        model = model.transform(SetExecMode("cppsim"))
    elif exec_mode == "rtlsim":
        model = model.transform(GiveUniqueNodeNames())
        model = model.transform(SetExecMode("rtlsim"))
        model = model.transform(PrepareIP(FPGA_PART, CLK_NS))
        if impl_style == "hls":
            model = model.transform(HLSSynthIP())
        model = model.transform(PrepareRTLSim())
    elif exec_mode == "stitched_rtlsim":
        model = prepare_crop_stitched_ip_model(model)
        model.set_metadata_prop("exec_mode", "rtlsim")
    else:
        raise ValueError("Unknown exec_mode")

    y_produced = oxe.execute_onnx(model, input_dict)["outp"].reshape(y_expected.shape)
    assert np.array_equal(y_produced, y_expected), exec_mode + " failed"
    if exec_mode == "rtlsim" and impl_style == "hls":
        assert_midstream_reset(model, expected_op_type, input_dict, y_expected)

    if exec_mode == "rtlsim":
        node = model.get_nodes_by_op_type(expected_op_type)[0]
        cycles_rtlsim = getCustomOp(node).get_nodeattr("cycles_rtlsim")
        exp_cycles = model.analysis(exp_cycles_per_layer)[node.name]
        assert np.isclose(exp_cycles, cycles_rtlsim, atol=15)
        assert exp_cycles != 0


@pytest.mark.parametrize(
    "config",
    [
        ([1, 8, 16], 1, [0, 1, 2, 3], 1, "INT8"),
        ([1, 16, 48], 1, [4, 5, 6], 8, "INT8"),
        ([1, 16, 48, 16], 2, list(range(8, 40)), 16, "INT8"),
        ([1, 10, 20, 32], 1, [1, 2, 3], 8, "INT8"),
        ([32, 48], 0, [15], 16, "INT8"),
        ([1, 16, 48], 1, [4, 5, 6], 1, "FLOAT32"),
    ],
)
@pytest.mark.fpgadataflow
@pytest.mark.slow
@pytest.mark.vivado
@pytest.mark.node_tree_modeling
def test_fpgadataflow_analytical_characterization_crop(config):
    ishape, axis, indices, simd, idt = config
    # the part and clock the schedule was validated at, and the HLS backend it
    # models: SpecializeLayers otherwise prefers Crop_rtl
    part = "xczu7ev-ffvc1156-2-e"
    target_clk_ns = 5

    model = make_crop_modelwrapper(ishape, axis, indices, DataType[idt])
    model = model.transform(InferCrop())
    getCustomOp(model.graph.node[0]).set_nodeattr("preferred_impl_style", "hls")
    model = model.transform(SpecializeLayers(part))
    getCustomOp(model.graph.node[0]).set_nodeattr("SIMD", simd)
    model = model.transform(GiveUniqueNodeNames())

    node_details = ("Crop", config)

    # The schedule is exact: the raster is read one word per cycle whatever the
    # crop keeps, and the write row is the same raster masked and delayed by the
    # pipeline. Neither row can drift, so the budgets are floors for a synthesis
    # that places the pipeline a cycle or two differently, not room for the
    # model to be wrong.
    max_allowed_volume_frac = 0.0
    volume_const = 3
    max_allowed_length_frac = 0.0
    length_const = 3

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


# (ishape, axis, indices, simd, idt, (CropWest, CropEast) laid over a height crop
# or None). The first six are the HLS test's; the rest are where the RTL core's
# counters degenerate or its selection is at its narrowest.
CROP_RTL_TREE_MODEL_CONFIGS = [
    pytest.param(([1, 8, 16], 1, [0, 1, 2, 3], 1, "INT8", None), id="h1-west-simd1"),
    pytest.param(([1, 16, 48], 1, [4, 5, 6], 8, "INT8", None), id="h1-mid-simd8"),
    pytest.param(([1, 16, 48, 16], 2, list(range(8, 40)), 16, "INT8", None), id="4d-mid-simd16"),
    pytest.param(([1, 10, 20, 32], 1, [1, 2, 3], 8, "INT8", None), id="4d-height-simd8"),
    pytest.param(([32, 48], 0, [15], 16, "INT8", None), id="2d-one-column"),
    pytest.param(([1, 16, 48], 1, [4, 5, 6], 1, "FLOAT32", None), id="h1-FLOAT32"),
    pytest.param(([4, 1, 8], 0, [1, 2], 2, "INT8", None), id="w1-height"),
    pytest.param(([1, 8, 16], 1, [7], 16, "INT8", None), id="cf1-last-fold"),
    pytest.param(([1, 8, 4], 1, [3], 4, "INT8", None), id="single-fold"),
    pytest.param(([2, 4, 4, 4], 2, [1, 2], 2, "INT8", None), id="batch2"),
    pytest.param(([6, 7, 8], 0, [1, 2, 3], 8, "UINT4", (2, 1)), id="every-side-cf1"),
    pytest.param(([5, 6, 8], 0, [2], 8, "INT8", (3, 2)), id="every-side-single-fold"),
]


def make_crop_rtl_tree_model(config, part):
    """The single-node Crop_rtl model for ``config``, specialized and folded."""
    ishape, axis, indices, simd, idt, lateral = config
    model = make_crop_modelwrapper(ishape, axis, indices, DataType[idt])
    model = model.transform(InferCrop())
    crop = getCustomOp(model.graph.node[0])
    if lateral is not None:
        # Gather crops one axis only, so the lateral crop goes on by hand
        west, east = lateral
        crop.set_nodeattr("CropWest", west)
        crop.set_nodeattr("CropEast", east)
        model.set_tensor_shape("outp", list(crop.get_normal_output_shape()))
    crop.set_nodeattr("preferred_impl_style", "rtl")
    model = model.transform(SpecializeLayers(part))
    assert model.graph.node[0].op_type == "Crop_rtl"
    getCustomOp(model.graph.node[0]).set_nodeattr("SIMD", simd)
    return model.transform(GiveUniqueNodeNames())


@pytest.mark.parametrize("config", CROP_RTL_TREE_MODEL_CONFIGS)
@pytest.mark.fpgadataflow
@pytest.mark.slow
@pytest.mark.vivado
@pytest.mark.node_tree_modeling
def test_fpgadataflow_analytical_characterization_crop_rtl(config):
    part = "xczu7ev-ffvc1156-2-e"
    target_clk_ns = 5
    model = make_crop_rtl_tree_model(config, part)
    node_details = ("Crop_rtl", config)

    # The schedule is exact, cycle for cycle: the reads are a solid raster and
    # every kept fold is written a fixed two cycles into rtlsim's window after
    # its read, whatever the geometry, and every delta measured is zero. The
    # floor of one is for the reference, not the model: rtlsim's window is cut
    # at cycles_rtlsim // 5, which lands on the frame only while the
    # simulator's reset and drain overhead (two or three cycles here) stays
    # under five cycles.
    max_allowed_volume_frac = 0.0
    volume_const = 1
    max_allowed_length_frac = 0.0
    length_const = 1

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
def test_crop_rtl_tree_model_token_counts():
    """One period of the Crop_rtl schedule moves exactly one frame.

    Needs no reference: a period that reads other than the input folds, or
    writes other than the kept ones, leaves the sizer's steady-state occupancy
    drifting by the difference on every frame.
    """
    part = "xczu7ev-ffvc1156-2-e"
    for param in CROP_RTL_TREE_MODEL_CONFIGS:
        config = param.values[0]
        model = make_crop_rtl_tree_model(config, part)
        crop = getCustomOp(model.graph.node[0])
        tree = get_tree_model(crop)
        assert tree is not None, config
        cum = tree.cumulative(periods=1)
        n_in = int(np.prod(crop.get_folded_input_shape()[:-1]))
        n_out = int(np.prod(crop.get_folded_output_shape()[:-1]))
        assert cum.shape[0] == crop.get_exp_cycles(), f"{config}: period {cum.shape[0]}"
        assert cum[-1, 0] == n_in, f"{config}: reads {cum[-1, 0]} != {n_in}"
        assert cum[-1, 1] == n_out, f"{config}: writes {cum[-1, 1]} != {n_out}"

    # the backend-agnostic node is no circuit and so has no schedule
    model = make_crop_modelwrapper([1, 8, 16], 1, [0, 1, 2, 3], DataType["INT8"])
    model = model.transform(InferCrop())
    assert get_tree_model(getCustomOp(model.graph.node[0])) is None


@pytest.mark.fpgadataflow
def test_crop_rtl_lut_estimate():
    """Crop_rtl estimates LUTs, more for a wider fold (HWCustomOp's default is 0)."""
    model = make_crop_modelwrapper([1, 8, 8, 16], 1, list(range(1, 7)), DataType["INT8"])
    model = model.transform(InferCrop())
    model = model.transform(SpecializeLayers(FPGA_PART))
    assert model.graph.node[0].op_type == "Crop_rtl"
    inst = getCustomOp(model.graph.node[0])
    luts = inst.lut_estimation(FPGA_PART)
    assert luts > 0
    inst.set_nodeattr("SIMD", 16)
    assert inst.lut_estimation(FPGA_PART) > luts


#: ishape, axis, indices, idt, SIMD, west and east crop added to a row crop; the
#: estimate's constants were fitted on the first four, the last two are unseen:
#: a crop of rows and columns in one layer, and a SelectToken (scalar index)
CROP_RES_CASES = {
    "rows_simd1": ([1, 8, 8, 16], 1, list(range(1, 7)), "INT8", 1, (0, 0)),
    "rows_simd16": ([1, 8, 8, 16], 1, list(range(1, 7)), "INT8", 16, (0, 0)),
    "cols_simd8": ([1, 32, 32, 64], 2, list(range(4, 28)), "INT4", 8, (0, 0)),
    "cols_simd32": ([1, 16, 16, 32], 2, list(range(2, 14)), "INT8", 32, (0, 0)),
    "rows_cols_simd4": ([1, 16, 16, 32], 1, list(range(2, 14)), "INT8", 4, (3, 1)),
    "selecttoken_simd8": ([1, 16, 32], 1, 5, "INT8", 8, (0, 0)),
}


@pytest.mark.parametrize("name", CROP_RES_CASES)
@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
def test_crop_rtl_lut_estimate_against_synthesis(name):
    """The LUT estimate of Crop_rtl (and SelectToken_rtl, which shares its core)
    within 30 % of out-of-context place and route of the layer alone, the
    tolerance test_dotprod_res_estimate applies to DotProd."""
    ishape, axis, indices, idt, simd, (west, east) = CROP_RES_CASES[name]
    model = make_crop_modelwrapper(ishape, axis, indices, DataType[idt])
    if np.ndim(indices) == 0:
        model = model.transform(InferSelectTokenLayer())
    else:
        model = model.transform(InferCrop())
    model = model.transform(SpecializeLayers(FPGA_PART))
    model = model.transform(GiveUniqueNodeNames())
    assert model.graph.node[0].op_type in ("Crop_rtl", "SelectToken_rtl")
    inst = getCustomOp(model.graph.node[0])
    inst.set_nodeattr("SIMD", simd)
    if west or east:
        inst.set_nodeattr("CropWest", west)
        inst.set_nodeattr("CropEast", east)
        oshape = list(model.get_tensor_shape(model.graph.output[0].name))
        oshape[2] -= west + east
        model.set_tensor_shape(model.graph.output[0].name, oshape)
    est = inst.lut_estimation(FPGA_PART)
    model = model.transform(PrepareIP(FPGA_PART, CLK_NS))
    model = model.transform(CreateStitchedIP(FPGA_PART, CLK_NS, run_pnr=True))
    syn = parse_ooc_synth_results(model.get_metadata_prop("vivado_stitch_proj"))["LUT"]
    assert abs(est - syn) <= 0.3 * syn, (est, syn)

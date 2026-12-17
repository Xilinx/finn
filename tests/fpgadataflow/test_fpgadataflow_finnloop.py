import pytest

import glob
import json
import numpy as np
import os
import re
from dataclasses import replace
from finn_ci.config import BOARDS
from functools import partial
from onnx import TensorProto, helper
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.base import Transformation
from qonnx.transformation.general import GiveUniqueNodeNames, RemoveUnusedTensors
from qonnx.transformation.infer_datatypes import InferDataTypes
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.transformation.merge_onnx_models import MergeONNXModels
from qonnx.util.basic import gen_finn_dt_tensor, qonnx_make_model

import finn.builder.build_dataflow as build
import finn.builder.build_dataflow_config as build_cfg
import finn.core.onnx_exec as oxe
import finn.transformation.fpgadataflow.set_fifo_depths as set_fifo_depths
from finn.analysis.fpgadataflow.fifo_transaction_counts import fifo_transaction_counts
from finn.builder.build_dataflow_phases import _apply_to_loop_bodies
from finn.builder.build_dataflow_steps import step_loop_body_set_fifo_depths
from finn.transformation.fpgadataflow.compile_cppsim import CompileCppSim
from finn.transformation.fpgadataflow.create_stitched_ip import CreateStitchedIP
from finn.transformation.fpgadataflow.minimize_accumulator_width import (
    MinimizeAccumulatorWidth,
)
from finn.transformation.fpgadataflow.minimize_weight_bit_width import (
    MinimizeWeightBitWidth,
)
from finn.transformation.fpgadataflow.prepare_cppsim import PrepareCppSim
from finn.transformation.fpgadataflow.prepare_ip import PrepareIP
from finn.transformation.fpgadataflow.set_exec_mode import SetExecMode
from finn.util.basic import (
    get_dsp_block,
    get_pynq_golden_dir,
    get_vivado_version,
    make_build_dir,
    pynq_golden_files,
    pynq_part_map,
    robust_rmtree,
)
from finn.util.fpgadataflow import check_unique_rtl_modules, generated_rtl_modules
from finn.util.rtlsim import check_fifo_log_consistency, read_fifo_log_snapshot
from finn_test_helpers import stage_hw_deployment

verif_steps = [
    "folded_hls_cppsim",
    "node_by_node_rtlsim",
    "stitched_ip_rtlsim",
]

fpga_part = "xcvc1902-vsva2197-2MP-e-S"
clk_ns = 5


def generate_random_threshold_values(data_type, num_input_channels, num_steps):
    if data_type.is_integer():
        return np.random.randint(
            data_type.min(),
            data_type.max() + 1,
            (num_input_channels, num_steps),
        ).astype(np.float32)
    else:
        return (np.random.randn(num_input_channels, num_steps) * 1000).astype(
            data_type.to_numpy_dt()
        )


def narrow_like_the_flow(model):
    """The datatype-only bit-width minimization the builder applies before
    specialization (step_minimize_bit_width_datatype_only). References are computed
    on the narrowed graph: the bit-exact Requant_rtl model depends on the declared
    input width (a 32-bit input loses low bits in the core), and the flow builds
    the narrowed design."""
    model = model.transform(MinimizeWeightBitWidth(datatype_only=True), apply_to_subgraphs=True)
    model = model.transform(MinimizeAccumulatorWidth(datatype_only=True), apply_to_subgraphs=True)
    return model.transform(InferDataTypes(), apply_to_subgraphs=True)


def create_tensor_info(name, shape, proto=TensorProto.FLOAT):
    return helper.make_tensor_value_info(name, proto, shape)


def create_threshold(name, shape):
    return create_tensor_info(name, shape)


def create_node(node_type, inputs, outputs, name, extra_params={}):
    base_params = {
        "domain": "finn.custom_op.fpgadataflow.rtl"
        if "rtl" in node_type
        else "finn.custom_op.fpgadataflow.hls",
        "backend": "fpgadataflow",
        "numInputVectors": list((1, 3, 3)),
        "name": name,
    }
    return helper.make_node(node_type, inputs, outputs, **{**base_params, **extra_params})


def make_loop_modelwrapper(
    mw,
    mh,
    dtype=DataType["INT8"],
    elemwise_optype="ElementwiseMul_hls",
    rhs_shape=[1],
    eltw_param_dtype="INT8",
    name_suffix="",
    dotp_pe=2,
    dotp_simd=2,
    dotp_th=1,
    helper_pe=2,
    weight_bitwidth=None,
    pumped_compute=False,
    fpgapart=fpga_part,
    dotp_impl="dsp",
):
    is_float = eltw_param_dtype == "FLOAT32"

    # Output dtype of adding two `dtype` values needs one extra bit
    add_out_dtype = DataType[f"INT{dtype.bitwidth() + 1}"]

    # weights default to the activation dtype, but can use a separate (e.g. wider)
    # width to exercise the fetch-weights DDR path independently of the data path
    wdtype = DataType[f"INT{weight_bitwidth}"] if weight_bitwidth is not None else dtype

    # Determine elementwise output dtype
    # HLS elementwise outputs FLOAT32 if parameter is FLOAT32, otherwise INT32
    if is_float:
        elemwise_output_dtype = DataType["FLOAT32"]
        thresholding_input_dtype = DataType["FLOAT32"]
    else:
        elemwise_output_dtype = DataType["INT32"]
        thresholding_input_dtype = DataType["INT32"]

    W0 = gen_finn_dt_tensor(wdtype, (mw, mh))
    W1 = gen_finn_dt_tensor(wdtype, (mw, mh))
    W2 = gen_finn_dt_tensor(wdtype, (mh, mh))
    T0 = np.sort(
        generate_random_threshold_values(dtype, 1, dtype.get_num_possible_values() - 1), axis=1
    )
    T1 = np.sort(
        generate_random_threshold_values(dtype, 1, dtype.get_num_possible_values() - 1), axis=1
    )
    T2 = np.sort(
        generate_random_threshold_values(dtype, 1, dtype.get_num_possible_values() - 1), axis=1
    )
    # Requant scale/bias (per-tensor, magnitudes in safe range)
    # Scale must be >= ~0.125 (exponent >= -3) for INT8 output due to fixed-point constraints
    requant_scale = np.random.uniform(0.5, 2.0, [1]).astype(np.float32)
    requant_bias = np.random.uniform(-4.0, 4.0, [1]).astype(np.float32)
    # RTL elementwise requires matching bitwidths for int/int path
    actual_eltw_param_dtype = (
        add_out_dtype.name
        if (eltw_param_dtype != "FLOAT32" and "rtl" in elemwise_optype)
        else eltw_param_dtype
    )
    EltwParam = gen_finn_dt_tensor(DataType[actual_eltw_param_dtype], rhs_shape)

    tensor_shapes = {
        f"ifm{name_suffix}": [1, 3, 3, mw],
        f"weights{name_suffix}": [mw, mh],
        f"weights2{name_suffix}": [mh, mh],
    }
    output_shapes = {f"mm{name_suffix}": [1, 3, 3, mh], f"ofm{name_suffix}": (1, 3, 3, mh)}

    tensor_infos = {k: create_tensor_info(k, v) for k, v in tensor_shapes.items()}
    # Both paths use a final Requant_rtl: 3 thresholds + scale/bias
    thresholds = [
        create_threshold(f"thresh{i}{name_suffix}", (1, dtype.get_num_possible_values() - 1))
        for i in range(3)
    ]
    requant_inputs = [
        helper.make_tensor_value_info(f"scale{name_suffix}", TensorProto.FLOAT, [1]),
        helper.make_tensor_value_info(f"bias{name_suffix}", TensorProto.FLOAT, [1]),
    ]

    def mm_node(inputs, outputs, name):
        """A matrix-vector product of the loop body, its activation a separate
        Thresholding layer."""
        attrs = {
            "Kind": "fc",
            "IFMChannels": mw,
            "OFMChannels": mh,
            "SIMD": dotp_simd,
            "PE": dotp_pe,
            "TH": dotp_th,
            "inputDataType": dtype.name,
            "weightDataType": wdtype.name,
            "outputDataType": "INT32",
            "pumpedCompute": int(pumped_compute),
            "dotpImpl": dotp_impl,
            # built as an RTL node directly, so record the DSP generation
            # SpecializeLayers would: the fabric dot products derive their
            # compressor schedule (and the latency the tree model uses) from it
            "dsp_block": get_dsp_block(fpgapart),
        }
        return create_node("DotProd_rtl", inputs, outputs, name, attrs)

    nodes = [
        create_node(
            "DuplicateStreams_hls",
            [f"ifm{name_suffix}"],
            [f"ifm_1{name_suffix}", f"ifm_2{name_suffix}"],
            f"DuplicateStreams_hls_0{name_suffix}",
            {
                "NumChannels": mh,
                "NumOutputStreams": 2,
                "PE": helper_pe,
                "inputDataType": dtype.name,
                "outFIFODepths": [2, 2],
            },
        ),
        mm_node(
            [f"ifm_1{name_suffix}", f"weights0{name_suffix}"],
            [f"mm0_out{name_suffix}"],
            f"DotProd_rtl_0{name_suffix}",
        ),
        create_node(
            "Thresholding_rtl",
            [f"mm0_out{name_suffix}", f"thresh0{name_suffix}"],
            [f"mt0_out{name_suffix}"],
            f"Thresholding_rtl_0{name_suffix}",
            {
                "NumChannels": mh,
                "PE": helper_pe,
                "inputDataType": "INT32",
                "weightDataType": "INT33",
                "outputDataType": dtype.name,
                "ActVal": int(dtype.min()),
                "numSteps": dtype.get_num_possible_values() - 1,
            },
        ),
        mm_node(
            [f"mt0_out{name_suffix}", f"weights1{name_suffix}"],
            [f"mm1_out{name_suffix}"],
            f"DotProd_rtl_1{name_suffix}",
        ),
        create_node(
            "Thresholding_rtl",
            [f"mm1_out{name_suffix}", f"thresh1{name_suffix}"],
            [f"mt1_out{name_suffix}"],
            f"Thresholding_rtl_1{name_suffix}",
            {
                "NumChannels": mh,
                "PE": helper_pe,
                "inputDataType": "INT32",
                "weightDataType": "INT33",
                "outputDataType": dtype.name,
                "ActVal": int(dtype.min()),
                "numSteps": dtype.get_num_possible_values() - 1,
            },
        ),
        mm_node(
            [f"ifm_2{name_suffix}", f"weights2{name_suffix}"],
            [f"mm2_out{name_suffix}"],
            f"DotProd_rtl_2{name_suffix}",
        ),
        create_node(
            "Thresholding_rtl",
            [f"mm2_out{name_suffix}", f"thresh2{name_suffix}"],
            [f"mt2_out{name_suffix}"],
            f"Thresholding_rtl_2{name_suffix}",
            {
                "NumChannels": mh,
                "PE": helper_pe,
                "inputDataType": "INT32",
                "weightDataType": "INT33",
                "outputDataType": dtype.name,
                "ActVal": int(dtype.min()),
                "numSteps": dtype.get_num_possible_values() - 1,
            },
        ),
        create_node(
            "ElementwiseAdd_hls",
            [f"mt2_out{name_suffix}", f"mt1_out{name_suffix}"],
            [f"ofm{name_suffix}"],
            f"ElementwiseAdd_hls_0{name_suffix}",
            {
                "lhs_shape": [1, 3, 3, mh],
                "rhs_shape": [1, 3, 3, mh],
                "out_shape": [1, 3, 3, mh],
                "lhs_dtype": dtype.name,
                "rhs_dtype": dtype.name,
                "out_dtype": add_out_dtype.name,
                "lhs_style": "input",
                "rhs_style": "input",
                "PE": helper_pe,
            },
        ),
        create_node(
            elemwise_optype,
            [f"ofm{name_suffix}", f"mul_param{name_suffix}"],
            [f"ofm_ew{name_suffix}"],
            f"ElementwiseOp{'_rtl' if 'rtl' in elemwise_optype else '_hls'}_0{name_suffix}",
            {
                "lhs_shape": [1, 3, 3, mh],
                "rhs_shape": rhs_shape,
                "out_shape": [1, 3, 3, mh],
                "lhs_dtype": add_out_dtype.name,
                # RTL elementwise requires matching bitwidths for int/int path
                "rhs_dtype": add_out_dtype.name
                if (eltw_param_dtype != "FLOAT32" and "rtl" in elemwise_optype)
                else eltw_param_dtype,
                "out_dtype": elemwise_output_dtype.name,
            },
        ),
    ]

    # Add RTL elementwise node after HLS elementwise when parameter is FLOAT32
    if is_float:
        # Use the same operation type as HLS but with _rtl suffix
        rtl_optype = elemwise_optype.replace("_hls", "_rtl")
        nodes.append(
            create_node(
                rtl_optype,
                [f"ofm_ew{name_suffix}", f"mul_param_rtl{name_suffix}"],
                [f"ofm_ew_rtl{name_suffix}"],
                f"ElementwiseOp_rtl_1{name_suffix}",
                {
                    "lhs_shape": [1, 3, 3, mh],
                    "rhs_shape": rhs_shape,
                    "out_shape": [1, 3, 3, mh],
                    "lhs_dtype": "FLOAT32",
                    "rhs_dtype": "FLOAT32",
                    "out_dtype": "FLOAT32",
                },
            )
        )
        thresholding_input_tensor = f"ofm_ew_rtl{name_suffix}"
    else:
        thresholding_input_tensor = f"ofm_ew{name_suffix}"

    # Final layer is Requant_rtl for both paths. On the float path the input is
    # FLOAT32 (requantf.sv / Versal); on the int path it is INT32.
    nodes.append(
        create_node(
            "Requant_rtl",
            [thresholding_input_tensor, f"scale{name_suffix}", f"bias{name_suffix}"],
            [f"ofm_final{name_suffix}"],
            f"Requant_rtl_0{name_suffix}",
            {
                "NumChannels": mh,
                "PE": helper_pe,
                "inputDataType": thresholding_input_dtype.name,
                "outputDataType": dtype.name,
                "narrow": 0,
                "numInputVectors": [1, 3, 3],
                # built as an RTL node directly, so record the DSP generation
                # SpecializeLayers would (its integer model depends on it)
                "dsp_block": get_dsp_block(fpgapart),
            },
        ),
    )

    # Build value_info list
    value_info_list = [
        create_tensor_info(name, output_shapes[f"mm{name_suffix}"])
        for name in [
            f"mm0_out{name_suffix}",
            f"mm1_out{name_suffix}",
            f"mm2_out{name_suffix}",
            f"ifm_1{name_suffix}",
            f"ifm_2{name_suffix}",
        ]
    ] + [
        create_tensor_info(name, output_shapes[f"ofm{name_suffix}"])
        for name in [
            f"mt0_out{name_suffix}",
            f"mt1_out{name_suffix}",
            f"mt2_out{name_suffix}",
            f"ofm{name_suffix}",
            f"ofm_ew{name_suffix}",
        ]
    ]

    # Add RTL elementwise output tensor to value_info if FLOAT32
    if is_float:
        value_info_list.append(
            create_tensor_info(f"ofm_ew_rtl{name_suffix}", output_shapes[f"ofm{name_suffix}"])
        )

    loop_body = helper.make_graph(
        nodes=nodes,
        name=f"matmul_graph{name_suffix}",
        inputs=[tensor_infos[f"ifm{name_suffix}"]] + thresholds + requant_inputs,
        outputs=[create_tensor_info(f"ofm_final{name_suffix}", output_shapes[f"ofm{name_suffix}"])],
        value_info=value_info_list,
    )

    loop_body_model = qonnx_make_model(loop_body, producer_name=f"loop-body-model{name_suffix}")
    loop_body_model = ModelWrapper(loop_body_model)

    # Set initializers using generated values
    loop_body_model.set_initializer(f"weights0{name_suffix}", W0)
    loop_body_model.set_initializer(f"weights1{name_suffix}", W1)
    loop_body_model.set_initializer(f"weights2{name_suffix}", W2)
    loop_body_model.set_initializer(f"thresh0{name_suffix}", T0)
    loop_body_model.set_initializer(f"thresh1{name_suffix}", T1)
    loop_body_model.set_initializer(f"thresh2{name_suffix}", T2)
    loop_body_model.set_initializer(f"mul_param{name_suffix}", EltwParam)

    # Final Requant scale/bias (both paths)
    loop_body_model.set_initializer(f"scale{name_suffix}", requant_scale)
    loop_body_model.set_initializer(f"bias{name_suffix}", requant_bias)
    # Float path also has an extra RTL elementwise mul before the Requant
    if is_float:
        EltwParamRtl = gen_finn_dt_tensor(DataType["FLOAT32"], rhs_shape)
        loop_body_model.set_initializer(f"mul_param_rtl{name_suffix}", EltwParamRtl)

    # Set tensor datatypes
    tensors = [
        f"weights0{name_suffix}",
        f"weights1{name_suffix}",
        f"weights2{name_suffix}",
        f"thresh0{name_suffix}",
        f"thresh1{name_suffix}",
        f"thresh2{name_suffix}",
        f"ifm{name_suffix}",
        f"ofm_final{name_suffix}",
    ]
    for tensor in tensors:
        loop_body_model.set_tensor_datatype(tensor, dtype)

    # weights may use a different (wider) datatype than the activations
    for w in (f"weights0{name_suffix}", f"weights1{name_suffix}", f"weights2{name_suffix}"):
        loop_body_model.set_tensor_datatype(w, wdtype)

    loop_body_model.set_tensor_datatype(
        f"mul_param{name_suffix}", DataType[actual_eltw_param_dtype]
    )

    # Final Requant scale/bias datatypes (both paths)
    loop_body_model.set_tensor_datatype(f"scale{name_suffix}", DataType["FLOAT32"])
    loop_body_model.set_tensor_datatype(f"bias{name_suffix}", DataType["FLOAT32"])
    if is_float:
        loop_body_model.set_tensor_datatype(f"mul_param_rtl{name_suffix}", DataType["FLOAT32"])

    return loop_body_model


def create_chained_loop_bodies(
    mw,
    mh,
    num_copies,
    elemwise_optype="ElementwiseMul_hls",
    rhs_shape=[1],
    eltw_param_dtype="INT8",
    dtype=DataType["INT8"],
    dotp_pe=2,
    dotp_simd=2,
    dotp_th=1,
    helper_pe=2,
    weight_bitwidth=None,
    pumped_compute=False,
    fpgapart=fpga_part,
    dotp_impl="dsp",
):
    loop_body_models = []

    # Create multiple instances of the loop body with unique name_suffix
    for i in range(num_copies):
        name_suffix = f"_{i}"
        loop_body_model = make_loop_modelwrapper(
            mw=mw,
            mh=mh,
            dtype=dtype,
            elemwise_optype=elemwise_optype,
            rhs_shape=rhs_shape,
            eltw_param_dtype=eltw_param_dtype,
            name_suffix=name_suffix,
            dotp_pe=dotp_pe,
            dotp_simd=dotp_simd,
            dotp_th=dotp_th,
            helper_pe=helper_pe,
            weight_bitwidth=weight_bitwidth,
            pumped_compute=pumped_compute,
            fpgapart=fpgapart,
            dotp_impl=dotp_impl,
        )
        loop_body_models.append(loop_body_model)

    return loop_body_models


def assert_stitched_clk2x(build_dir, clk2x_gen):
    """The pumped loop body exposes ap_clk2x, and so does the FINNLoop IP. The
    top-level stitched IP derives it from ap_clk by its internal clock generator
    if `clk2x_gen` (clk2x_source GENERATOR), else exposes an ap_clk2x input (the
    default for the delivered stitched IP). The wiring itself is verified by
    stitched-IP rtlsim."""
    model = ModelWrapper(build_dir + "/intermediate_models/step_create_stitched_ip.onnx")
    ifnames = json.loads(model.get_metadata_prop("vivado_stitch_ifnames"))
    if clk2x_gen:
        assert "clk2x" not in ifnames
        assert model.get_metadata_prop("clk2x_gen_freq_mhz") is not None
    else:
        assert ifnames["clk2x"] == ["ap_clk2x"]
        assert model.get_metadata_prop("clk2x_gen_freq_mhz") is None
    for loop_node in model.get_nodes_by_op_type("FINNLoop"):
        loop = getCustomOp(loop_node)
        assert loop.get_verilog_top_module_intf_names()["clk2x"] == ["ap_clk2x"]
        body = loop.get_nodeattr("body")
        assert json.loads(body.get_metadata_prop("vivado_stitch_ifnames"))["clk2x"] == ["ap_clk2x"]


def assert_finnloop_cycle_estimate(build_dir, x, max_ratio=3):
    """Compare FINNLoop.get_exp_cycles() against the measured rtlsim cycle count.

    Reuses the loop-body IP already built by an MLO end-to-end build (no extra
    synthesis): loads the node-by-node rtlsim child model saved by the build,
    re-runs rtlsim on the single FINNLoop node (which populates its
    ``cycles_rtlsim`` nodeattr, see HWCustomOp.rtlsim_multi_io) and asserts the
    estimate is an upper bound that is at most max_ratio times the measured value.
    """
    child_fn = build_dir + "/intermediate_models/verify_node_by_node_rtlsim.onnx"
    assert os.path.isfile(child_fn), f"missing node-by-node rtlsim model {child_fn}"
    # child was saved by the build with exec_mode=rtlsim and rtlsim prepared; the
    # loop params are baked as initializers, so only the activation input is needed
    child = ModelWrapper(child_fn)
    loop_nodes = child.get_nodes_by_op_type("FINNLoop")
    assert len(loop_nodes) == 1, f"expected exactly one FINNLoop, got {len(loop_nodes)}"
    inst = getCustomOp(loop_nodes[0])
    in_name = child.graph.input[0].name
    ishape = tuple(child.get_tensor_shape(in_name))
    x_single = x.reshape((1,) + ishape[1:])
    oxe.execute_onnx(child, {in_name: x_single})
    cycles_rtlsim = inst.get_nodeattr("cycles_rtlsim")
    exp_cycles = inst.get_exp_cycles()
    assert exp_cycles != 0
    # The FINNLoop estimate is conservative: it assumes serial iterations, each
    # taking the overlap-free body latency, so it over-counts. It must never
    # under-count, since it sets the FIFO sizing period.
    assert cycles_rtlsim <= exp_cycles <= max_ratio * cycles_rtlsim, (
        f"FINNLoop cycle estimate {exp_cycles} is not between rtlsim {cycles_rtlsim} "
        f"and {max_ratio}x rtlsim"
    )


def _read_fifo_log_dir(log_dir, expect_verbose=True):
    """Parse one debug_fifo snapshot directory, checking its format and consistency."""
    assert os.path.isdir(log_dir), f"missing fifo debug dir {log_dir}"
    logs = read_fifo_log_snapshot(log_dir)
    assert logs, f"no per-FIFO debug logs in {log_dir}"
    wrong_format = {
        n: log["verbose"] for n, log in logs.items() if log["verbose"] != expect_verbose
    }
    assert wrong_format == {}, (
        f"built with fifo_log_verbose={expect_verbose} but these logs say "
        f"otherwise: {wrong_format}"
    )
    for log in logs.values():
        check_fifo_log_consistency(log)
    return logs


def assert_mlo_fifo_logs(build_dir, loop_name):
    """Check the debug_fifo snapshots of an MLO build against its final graph."""
    log_root = build_dir + "/debug/fifo_logs"
    body_prefix = loop_name + "_"

    sizing_logs = _read_fifo_log_dir(f"{log_root}/fifo_sizing/{loop_name}")
    stitched_body_logs = _read_fifo_log_dir(f"{log_root}/stitched_ip_rtlsim/{loop_name}")

    # every sizing log has to name a FIFO in the loop body it was simulated with;
    # the body's nodes carry the loop prefix already, as do the log names
    body_pre_fifosim = ModelWrapper(
        f"{log_root}/fifo_sizing/{loop_name}/intermediate_models/{body_prefix}pre_fifosim.onnx"
    )
    sim_fifos = {n.name for n in body_pre_fifosim.get_nodes_by_op_type("StreamingFIFO_rtl")}
    assert set(sizing_logs) == sim_fifos, (
        f"fifo_sizing/{loop_name}: logs {sorted(sizing_logs)} do not match the "
        f"simulated FIFOs {sorted(sim_fifos)}"
    )
    for scope, logs in [("fifo_sizing", sizing_logs), ("stitched_ip_rtlsim", stitched_body_logs)]:
        untagged = sorted(n for n in logs if not n.startswith(body_prefix))
        assert not untagged, (
            f"{scope}/{loop_name}: log(s) {untagged} are in the loop snapshot but "
            f"are not tagged with that loop context"
        )

    final_model = ModelWrapper(build_dir + "/intermediate_models/step_create_stitched_ip.onnx")
    all_counts = final_model.analysis(partial(fifo_transaction_counts, apply_to_subgraphs=True))
    body_counts = {k: v for k, v in all_counts.items() if k.startswith(body_prefix)}
    main_counts = {k: v for k, v in all_counts.items() if not k.startswith(body_prefix)}
    assert body_counts, "expected FIFOs inside the loop body"
    # the non_mlo_nodes head/tail layers are what put FIFOs in the main graph
    assert main_counts, "expected top-level FIFOs around the FINNLoop"

    # The stitched-ip rtlsim runs the whole design once, so every FIFO in the final
    # graph must have reported, in the scope it belongs to and only there. Logs are
    # matched by file name, which has to be the FIFO's final node name.
    _assert_logs_cover_fifos(stitched_body_logs, body_counts, f"stitched_ip_rtlsim/{loop_name}")
    main_logs = _read_fifo_log_dir(f"{log_root}/stitched_ip_rtlsim/main")
    _assert_logs_cover_fifos(main_logs, main_counts, "stitched_ip_rtlsim/main")
    body_in_main = sorted(n for n in main_logs if n.startswith(body_prefix))
    assert not body_in_main, (
        f"stitched_ip_rtlsim/main: loop-body log(s) {body_in_main} leaked into the "
        f"top-level snapshot"
    )

    assert len(sizing_logs) >= len(body_counts), (
        f"fifo_sizing/{loop_name}: {len(sizing_logs)} log(s) for a body that ends "
        f"up with {len(body_counts)} FIFO(s)"
    )

    for name, log in stitched_body_logs.items():
        assert log["in"] == body_counts[name], "%s: logged in=%d, expected %d" % (
            log["path"],
            log["in"],
            body_counts[name],
        )
    for name, log in main_logs.items():
        assert log["in"] == main_counts[name], "%s: logged in=%d, expected %d" % (
            log["path"],
            log["in"],
            main_counts[name],
        )


def _assert_logs_cover_fifos(logs, expected_counts, scope):
    """Assert a snapshot holds exactly one log per expected FIFO -- no gaps, no strays."""
    missing = sorted(set(expected_counts) - set(logs))
    extra = sorted(set(logs) - set(expected_counts))
    assert not missing, f"{scope}: no log written for FIFO(s) {missing}"
    assert not extra, f"{scope}: log(s) {extra} do not correspond to a FIFO in this scope"


# DotProd folding as a jointly-valid tuple (dim, dotp_pe, dotp_simd, dotp_th, helper_pe).
# TH=1 selects the standard core; TH>1 the tiled core (Versal DSP58).
# The dimensions must satisfy the tiling constraints: MW % SIMD == 0, MH % PE == 0
# and TH must divide the number of input vectors, so pe/simd/th cannot be stacked
# independently. TH need not divide PE*SIMD: the weight stream then carries WSIMD,
# the smallest divisor of PE*SIMD with NW = PE*SIMD/WSIMD <= TH.
# An optional sixth entry "pumpedCompute" double-pumps the DSPs of the loop body's
# DotProd layers: their weights come from external memory via fetch_weights (pumpedMemory
# has no on-chip weight memory to pump there and is rejected), so this verifies
# fetch-weights + pumpedCompute DotProd layers inside a FINNLoop and the ap_clk2x path
# through the loop IP to the top-level stitched IP.
@pytest.mark.parametrize(
    "dotp_cfg",
    [
        # dim, dotp_pe, dotp_simd, dotp_th, helper_pe
        (16, 2, 2, 1, 2),
        (12, 6, 3, 3, 6),
        (12, 4, 4, 3, 4),  # PE*SIMD=16, TH=3: WSIMD=8, NW=2 < TH
        (12, 2, 2, 9, 2),  # TH > PE*SIMD=4: WSIMD=1, NW=4 < TH
        (16, 2, 2, 1, 2, "pumpedCompute"),
        (64, 8, 8, 1, 64),
    ],
)
# iteration count, number of models chained together
@pytest.mark.parametrize("iteration", [3])
# elementwise operation
@pytest.mark.parametrize("elemwise_optype", ["ElementwiseMul_hls", "ElementwiseAdd_rtl"])
# elementwise shape
@pytest.mark.parametrize("rhs_shape", [[1], [16]])
# eltwise param dtype
@pytest.mark.parametrize("eltw_param_dtype", ["INT8", "FLOAT32"])
# insert non-MLO head/tail nodes (and a non-HW parent node) around the FINNLoop
@pytest.mark.parametrize("non_mlo_nodes", [False, True])
@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
def test_finnloop_end2end_mlo(
    dotp_cfg, iteration, elemwise_optype, rhs_shape, eltw_param_dtype, non_mlo_nodes
):
    dim, dotp_pe, dotp_simd, dotp_th, helper_pe = dotp_cfg[:5]
    pumped_compute = "pumpedCompute" in dotp_cfg[5:]
    # The pumped config runs on the canonical elementwise config only, with and
    # without the outer nodes (i.e. with both heuristic FIFO sizing strategies).
    if pumped_compute and not (
        elemwise_optype == "ElementwiseMul_hls" and rhs_shape == [1] and eltw_param_dtype == "INT8"
    ):
        pytest.skip("Pumped DotProd layers only exercised on the canonical elementwise config")
    # The tiled DotProd (TH>1) is only exercised on selected elementwise configs to
    # avoid a combinatorial explosion of long Vivado builds. rhs_shape is pinned to
    # [1] since [16] is incompatible with the tiled config's dim. Within that, we
    # cover INT8/no-extra-nodes (canonical), FLOAT32/no-extra-nodes (float path) and
    # INT8/extra-nodes (head/tail/parent integration), skipping the redundant
    # FLOAT32+extra-nodes combination.
    if dotp_th > 1 and not (
        elemwise_optype == "ElementwiseMul_hls"
        and rhs_shape == [1]
        and not (eltw_param_dtype == "FLOAT32" and non_mlo_nodes)
    ):
        pytest.skip("Tiled DotProd only exercised on selected elementwise configs")

    # Wide-bus config test will be satisfied by one eltwise node, no need to complicate.
    if helper_pe > 32 and not (
        elemwise_optype == "ElementwiseMul_hls"
        and rhs_shape == [1]
        and eltw_param_dtype == "INT8"
        and not non_mlo_nodes
    ):
        pytest.skip("Wide-bus loop boundary only exercised on the canonical elementwise config")
    vivado_version = get_vivado_version()
    if vivado_version is None or vivado_version < (2024, 2):
        pytest.skip("At least Vivado version 2024.2 needed for MLO.")
    loop_body_models = create_chained_loop_bodies(
        dim,
        dim,
        iteration,
        elemwise_optype,
        rhs_shape,
        eltw_param_dtype,
        dotp_pe=dotp_pe,
        dotp_simd=dotp_simd,
        dotp_th=dotp_th,
        helper_pe=helper_pe,
        pumped_compute=pumped_compute,
    )
    nodes_per_body = len(loop_body_models[0].graph.node)
    model = loop_body_models[0]
    for m in loop_body_models[1:]:
        model = model.transform(MergeONNXModels(m))

    if non_mlo_nodes:
        # tail node on the output side
        tail_outp = create_tensor_info("tail_outp", [1, 3, 3, dim])
        tr_node = create_node(
            "ElementwiseAdd_hls",
            [model.graph.output[0].name, "tail_add"],
            ["tail_outp"],
            "Add_tail",
            {
                "lhs_shape": [1, 3, 3, dim],
                "rhs_shape": [1],
                "out_shape": [1, 3, 3, dim],
                "lhs_dtype": "INT8",
                "rhs_dtype": "INT8",
                "out_dtype": "INT9",
            },
        )
        model.graph.node.insert(len(model.graph.node), tr_node)
        model.graph.value_info.append(model.graph.output[0])
        model.graph.output.pop(0)
        model.graph.output.append(tail_outp)
        AddtailParam = gen_finn_dt_tensor(DataType["INT8"], [1])
        model.set_initializer("tail_add", AddtailParam)
        model.set_tensor_datatype("tail_add", DataType["INT8"])

        # head node on the input side, symmetric with the tail node, kept inside the
        # partition ahead of the FINNLoop. A zero-crop preserves shape and datatype so
        # the loop-carried datatype (loop input dtype == loop output dtype) is intact.
        loop_in_name = model.graph.input[0].name
        first_body_node = model.find_consumer(loop_in_name)
        head_node = create_node(
            "Crop_hls",
            [loop_in_name],
            ["head_out"],
            "Crop_head",
            {
                "DataType": "INT8",
                "ImgDim": [3, 3],
                "NumChannels": dim,
                "CropNorth": 0,
                "CropSouth": 0,
                "CropWest": 0,
                "CropEast": 0,
                "SIMD": 1,
                "numInputVectors": [1],
            },
        )
        for i, inp in enumerate(first_body_node.input):
            if inp == loop_in_name:
                first_body_node.input[i] = "head_out"
        model.graph.node.insert(0, head_node)
        model.graph.value_info.append(create_tensor_info("head_out", [1, 3, 3, dim]))
        model.set_tensor_datatype("head_out", DataType["INT8"])

    # A non-HW parent node (single config): prepended ahead of the head node so it
    # lands in dataflow_parent.onnx, outside the SDP, exercising parent-routed
    # stitched-IP verification. Shape-preserving Transpose over the two size-3 axes
    # keeps (1, 3, 3, dim) but permutes values, so the hardware must reproduce it.
    insert_parent_node = (
        non_mlo_nodes
        and dotp_cfg[:5] == (16, 2, 2, 1, 2)
        and elemwise_optype == "ElementwiseMul_hls"
        and rhs_shape == [1]
        and eltw_param_dtype == "INT8"
    )
    if insert_parent_node:
        parent_in = model.graph.input[0].name
        parent_consumer = model.find_consumer(parent_in)
        parent_tr = helper.make_node(
            "Transpose",
            [parent_in],
            ["parent_transpose_out"],
            name="Parent_Transpose",
            perm=[0, 2, 1, 3],
        )
        for i, inp in enumerate(parent_consumer.input):
            if inp == parent_in:
                parent_consumer.input[i] = "parent_transpose_out"
        model.graph.node.insert(0, parent_tr)
        model.graph.value_info.append(create_tensor_info("parent_transpose_out", [1, 3, 3, dim]))
        model.set_tensor_datatype("parent_transpose_out", DataType["INT8"])

    # number of nodes prepended ahead of the first loop body (head + parent node)
    n_prepended = int(non_mlo_nodes) + int(insert_parent_node)

    # cleanup
    model = model.transform(RemoveUnusedTensors())
    model = model.transform(InferShapes())
    model = model.transform(InferDataTypes())

    # Generate reference output
    input_dtype = DataType["INT8"]
    x = gen_finn_dt_tensor(input_dtype, (1, 3, 3, dim))
    model = narrow_like_the_flow(model)
    model_ref = model.transform(PrepareCppSim())
    model_ref = model_ref.transform(CompileCppSim())
    model_ref = model_ref.transform(SetExecMode("cppsim"))
    io_dict = {model_ref.graph.input[0].name: x}
    y_dict = oxe.execute_onnx(model_ref, io_dict)
    y_ref = y_dict[model_ref.graph.output[0].name]

    tmp_output_dir = make_build_dir("build_mlo")

    np.save(tmp_output_dir + "/input.npy", x)
    np.save(tmp_output_dir + "/expected_output.npy", y_ref)

    model.save(tmp_output_dir + "/mlo_model.onnx")

    # Use phase-based pipeline. phase_convert_to_hardware already partitions
    # internally, so step_create_dataflow_partition must not be listed separately:
    # a second partition would re-derive dataflow_parent.onnx off the child and
    # drop the non-HW parent nodes.
    steps = [
        "phase_convert_to_hardware",  # Phase (includes partition + loop rolling)
        "phase_optimize_hardware",  # Phase (includes folding, bit-width, reports)
        "phase_build_hardware",  # Phase (includes codegen, ipgen, FIFOs)
        "phase_generate_outputs",  # Phase (only stitched IP requested, so no full synth)
    ]

    # The single canonical parameter combination, used to gate the two expensive
    # extra checks below so they each run exactly once per non_mlo_nodes value
    # (and once more with the pumped DotProd layers, whose simulations need ap_clk2x).
    canonical_cfg = (
        dotp_cfg[:5] == (16, 2, 2, 1, 2)
        and elemwise_optype == "ElementwiseMul_hls"
        and rhs_shape == [1]
        and eltw_param_dtype == "INT8"
    )

    run_fifo_debug = canonical_cfg and non_mlo_nodes

    # Cycle-count verification stays on the plain FINNLoop, where the measured
    # rtlsim cycles are the loop's alone and not inflated by head/tail nodes.
    run_cycle_check = canonical_cfg and not non_mlo_nodes

    # Composed MLO performance measurement (loop body + outer regions), once with
    # and once without outer regions.
    run_rtlsim_performance = canonical_cfg
    generate_outputs = [
        build_cfg.DataflowOutputType.ESTIMATE_REPORTS,
        build_cfg.DataflowOutputType.STITCHED_IP,
    ]
    if run_rtlsim_performance:
        generate_outputs.append(build_cfg.DataflowOutputType.RTLSIM_PERFORMANCE)

    cfg = build_cfg.DataflowBuildConfig(
        output_dir=tmp_output_dir,
        enable_build_pdb_debug=False,
        steps=steps,
        synth_clk_period_ns=10.0,
        board="V80",
        mlo=True,
        loop_body_hierarchy=[["", "layers.0"]],
        loop_body_range=(
            model.graph.node[n_prepended],
            model.graph.node[n_prepended + nodes_per_body - 1],
        ),
        verify_steps=verif_steps,
        verify_input_npy=tmp_output_dir + "/input.npy",
        verify_expected_output_npy=tmp_output_dir + "/expected_output.npy",
        verify_save_full_context=True,  # Enable per-iteration context saving
        debug_fifo=run_fifo_debug,  # snapshot per-FIFO sizing logs (tagged per loop body)
        fifo_log_verbose=True,
        # both heuristic strategies, one per non_mlo_nodes value: with the outer
        # nodes, heuristic_analytical takes their schedules from the tree models
        # and characterizes only the FINNLoop with rtlsim
        auto_fifo_strategy="heuristic_analytical" if non_mlo_nodes else "heuristic_rtlsim",
        # MLO pins folding via dotp_pe/dotp_simd on the nodes at creation time, so the
        # folding_missing check (which assumes creation-time PE=1/SIMD=1) is a false
        # positive here; target_fps would instead override the deliberate folding.
        mute_config_assertions=True,
        generate_outputs=generate_outputs,
        # the stitched IP derives ap_clk2x by the internal clock generator, also
        # covering its AXI-MM gating; the parallel MLO test keeps the default input
        clk2x_source=build_cfg.Clk2xSource.GENERATOR,
    )
    build.build_dataflow_cfg(tmp_output_dir + "/mlo_model.onnx", cfg)

    if insert_parent_node:
        # The prepended non-HW node must stay outside the StreamingDataflowPartition,
        # i.e. it lands in dataflow_parent.onnx. This ensures stitched_ip_rtlsim
        # verification actually routes the input through the parent graph.
        parent_model = ModelWrapper(tmp_output_dir + "/intermediate_models/dataflow_parent.onnx")
        non_sdp_nodes = [
            n for n in parent_model.graph.node if n.op_type != "StreamingDataflowPartition"
        ]
        assert len(non_sdp_nodes) > 0, "Parent model has no non-SDP node to run"

    if pumped_compute:
        assert_stitched_clk2x(tmp_output_dir, clk2x_gen=True)

    # check if expected files are there
    assert os.path.isfile(tmp_output_dir + "/loop-body-template.onnx")
    report_dir = tmp_output_dir + "/report"
    assert os.path.isfile(report_dir + "/estimate_layer_config_alternatives_FINNLoop_0.json")
    assert os.path.isfile(report_dir + "/estimate_layer_config_alternatives.json")
    assert os.path.isfile(report_dir + "/estimate_layer_cycles_FINNLoop_0.json")
    assert os.path.isfile(report_dir + "/estimate_layer_cycles.json")
    assert os.path.isfile(report_dir + "/estimate_layer_resources_FINNLoop_0.json")
    assert os.path.isfile(report_dir + "/estimate_layer_resources.json")
    assert os.path.isfile(report_dir + "/op_and_param_counts_FINNLoop_0.json")
    assert os.path.isfile(report_dir + "/op_and_param_counts.json")
    assert os.path.isfile(tmp_output_dir + "/stitched_ip/ip/component.xml")
    # analytical estimate: the loop takes L * body max_cycles per frame
    with open(report_dir + "/estimate_network_performance.json") as f:
        est_perf = json.load(f)
    est_loop = est_perf["loops"]["FINNLoop_0"]
    assert est_loop["iterations"] == iteration
    assert est_loop["loop_cycles"] == iteration * est_loop["body_max_cycles"]
    assert est_perf["max_cycles"] >= est_loop["loop_cycles"]
    assert est_perf["estimated_throughput_fps"] > 0
    if run_rtlsim_performance:
        with open(report_dir + "/rtlsim_performance.json") as f:
            rtlsim_perf = json.load(f)
        assert rtlsim_perf["measurement_scope"] == "mlo_composed"
        assert rtlsim_perf["performance_interpretation"] == "upper_bound_body_fully_busy"
        assert rtlsim_perf["latency_cycles"] is None
        loop = rtlsim_perf["loops"]["FINNLoop_0"]
        assert loop["iterations"] == iteration
        # the measured body interval matches the analytical body cycles
        assert loop["body_ii_cycles"] == pytest.approx(est_loop["body_max_cycles"], rel=0.15)
        assert loop["fps"] == pytest.approx(1.0e9 / (10.0 * iteration * loop["body_ii_cycles"]))
        if non_mlo_nodes:
            # the head and the tail node, each in a region of its own
            assert len(rtlsim_perf["outer_regions"]) >= 2
        part_fps = [loop["fps"]] + [r["fps"] for r in rtlsim_perf["outer_regions"].values()]
        assert rtlsim_perf["stable_throughput[images/s]"] == pytest.approx(min(part_fps))

    verif_dir = tmp_output_dir + "/verification_output"
    # With verify_save_full_context=True, all verification steps save the full
    # context as .npz. MLO stitched_ip_rtlsim now routes through the parent model
    # (need_parent=True), so it also saves the full context as .npz.
    assert os.path.isfile(
        verif_dir + "/verify_folded_hls_cppsim_0_SUCCESS.npz"
    ), f"Check npz files in {verif_dir}"
    assert os.path.isfile(
        verif_dir + "/verify_node_by_node_rtlsim_0_SUCCESS.npz"
    ), f"Check npz files in {verif_dir}"
    assert os.path.isfile(
        verif_dir + "/verify_stitched_ip_rtlsim_0_SUCCESS.npz"
    ), f"Check npz files in {verif_dir}"

    # Verify that the per-iteration context file was created for FINNLoop
    iteration_context_files = [
        f for f in os.listdir(verif_dir) if f.startswith("iteration_context_")
    ]
    assert len(iteration_context_files) > 0, f"No iteration context files found in {verif_dir}"

    # Load and verify the iteration context file has expected structure
    ctx_file = os.path.join(verif_dir, iteration_context_files[0])
    # close the npz right away: a lazily loaded NpzFile keeps the file open, and on
    # NFS an open file cannot be removed (silly-renamed to .nfs*, EBUSY on unlink),
    # which would break the robust_rmtree() of the build directory at the end
    with np.load(ctx_file) as ctx_data:
        iter_keys = [k for k in ctx_data.files if k.startswith("iter_")]
    assert len(iter_keys) > 0, "No iteration keys found in context file"

    # Verify we have contexts for all iterations
    iter_indices = set()
    for key in iter_keys:
        parts = key.split("_", 2)
        if len(parts) >= 2:
            iter_indices.add(int(parts[1]))
    assert (
        len(iter_indices) == iteration
    ), f"Expected {iteration} iterations in context, found {len(iter_indices)}"

    # Cycle-count verification for the FINNLoop: compare get_exp_cycles() against the
    # measured rtlsim cycles. Gated to the single canonical config so
    # it reuses the already-built loop-body IP with just one extra rtlsim run.
    if run_cycle_check:
        assert_finnloop_cycle_estimate(tmp_output_dir, x)

    if run_fifo_debug:
        assert_mlo_fifo_logs(tmp_output_dir, "FINNLoop_0")

    # also run dcp generation for a subset of the test parameters
    # this extends the test run time quite a lot
    # so only do for 2 of the scenarios

    if (
        elemwise_optype == "ElementwiseMul_hls"
        and rhs_shape == [1]
        and eltw_param_dtype == "FLOAT32"
    ):
        # launch another build just to test dcp generation
        cfg = replace(
            cfg,
            start_step="phase_generate_outputs",
            stitched_ip_gen_dcp=True,
            verify_steps=[],
        )
        build.build_dataflow_cfg(tmp_output_dir + "/mlo_model.onnx", cfg)

        # check if stitched IP dcp is there
        assert os.path.isfile(
            tmp_output_dir + "/stitched_ip/finn_design.dcp"
        ), f"Check vivado.log in {tmp_output_dir}/stitched_ip"

    robust_rmtree(tmp_output_dir)


# the second config double-pumps the loop body DotProd layers (see test_finnloop_end2end_mlo):
# the parallel "stream tap + body" IP then carries ap_clk2x
@pytest.mark.parametrize("dotp_cfg", [(16, 2, 2, 1, 2), (16, 2, 2, 1, 2, "pumpedCompute")])
@pytest.mark.parametrize("iteration", [3])
@pytest.mark.parametrize("elemwise_optype", ["ElementwiseAdd_hls"])
@pytest.mark.parametrize("rhs_shape", [[1]])
@pytest.mark.parametrize("eltw_param_dtype", ["INT8"])
@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
def test_finnloop_end2end_mlo_parallel(
    dotp_cfg, iteration, elemwise_optype, rhs_shape, eltw_param_dtype
):
    dim, dotp_pe, dotp_simd, dotp_th, helper_pe = dotp_cfg[:5]
    pumped_compute = "pumpedCompute" in dotp_cfg[5:]
    # Check vivado version
    vivado_path = os.environ.get("XILINX_VIVADO")
    match = re.search(r"\b(20\d{2})\.(1|2)\b", vivado_path)
    year, minor = int(match.group(1)), int(match.group(2))
    if (year, minor) < (2024, 2):
        pytest.skip("""At least Vivado version 2024.2 needed for MLO.""")
    loop_body_models = create_chained_loop_bodies(
        dim,
        dim,
        iteration,
        elemwise_optype,
        rhs_shape,
        eltw_param_dtype,
        dotp_pe=dotp_pe,
        dotp_simd=dotp_simd,
        dotp_th=dotp_th,
        helper_pe=helper_pe,
        pumped_compute=pumped_compute,
    )
    nodes_per_body = len(loop_body_models[0].graph.node)
    model = loop_body_models[0]
    for m in loop_body_models[1:]:
        model = model.transform(MergeONNXModels(m))

    loop_in_name = model.graph.input[0].name
    pre_in = create_tensor_info("pre_in", [1, 3, 3, dim])
    pre_add = create_node(
        "ElementwiseAdd_hls",
        [pre_in.name, "pre_add_param"],
        [loop_in_name],
        "Add_pre",
        {
            "lhs_shape": [1, 3, 3, dim],
            "rhs_shape": [1],
            "out_shape": [1, 3, 3, dim],
            "lhs_dtype": "INT7",
            "rhs_dtype": "INT7",
            "out_dtype": "INT8",
        },
    )
    model.graph.value_info.append(model.graph.input[0])
    model.graph.input.pop(0)
    model.graph.node.insert(0, pre_add)
    model.graph.input.append(pre_in)
    model.set_tensor_datatype("pre_in", DataType["INT7"])
    model.set_initializer("pre_add_param", gen_finn_dt_tensor(DataType["INT7"], [1]))
    model.set_tensor_datatype("pre_add_param", DataType["INT7"])

    tail_mid = create_tensor_info("tail_mid", [1, 3, 3, dim])
    tail_outp = create_tensor_info("tail_outp", [1, 3, 3, dim])
    tail_add0 = create_node(
        "ElementwiseAdd_hls",
        [model.graph.output[0].name, "tail_add0_param"],
        ["tail_mid"],
        "Add_tail0",
        {
            "lhs_shape": [1, 3, 3, dim],
            "rhs_shape": [1],
            "out_shape": [1, 3, 3, dim],
            "lhs_dtype": "INT8",
            "rhs_dtype": "INT8",
            "out_dtype": "INT9",
        },
    )
    tail_add1 = create_node(
        "ElementwiseAdd_hls",
        ["tail_mid", "tail_add1_param"],
        ["tail_outp"],
        "Add_tail1",
        {
            "lhs_shape": [1, 3, 3, dim],
            "rhs_shape": [1],
            "out_shape": [1, 3, 3, dim],
            "lhs_dtype": "INT9",
            "rhs_dtype": "INT8",
            "out_dtype": "INT10",
        },
    )
    model.graph.value_info.append(model.graph.output[0])
    model.graph.output.pop(0)
    model.graph.node.append(tail_add0)
    model.graph.node.append(tail_add1)
    model.graph.value_info.append(tail_mid)
    model.graph.output.append(tail_outp)
    model.set_initializer("tail_add0_param", gen_finn_dt_tensor(DataType["INT8"], [1]))
    model.set_initializer("tail_add1_param", gen_finn_dt_tensor(DataType["INT8"], [1]))
    model.set_tensor_datatype("tail_add0_param", DataType["INT8"])
    model.set_tensor_datatype("tail_add1_param", DataType["INT8"])

    model = model.transform(RemoveUnusedTensors())
    model = model.transform(InferShapes())
    model = model.transform(InferDataTypes())

    input_dtype = DataType["INT7"]
    x = gen_finn_dt_tensor(input_dtype, (1, 3, 3, dim))
    model = narrow_like_the_flow(model)
    model_ref = model.transform(PrepareCppSim())
    model_ref = model_ref.transform(CompileCppSim())
    model_ref = model_ref.transform(SetExecMode("cppsim"))
    io_dict = {model_ref.graph.input[0].name: x}
    y_dict = oxe.execute_onnx(model_ref, io_dict)
    y_ref = y_dict[model_ref.graph.output[0].name]

    tmp_output_dir = make_build_dir("build_mlo_parallel")
    np.save(tmp_output_dir + "/input.npy", x)
    np.save(tmp_output_dir + "/expected_output.npy", y_ref)
    model.save(tmp_output_dir + "/mlo_model.onnx")

    # Use phase-based pipeline
    # Steps are adjusted because test model already has HLS and RTL layers
    steps = [
        "step_create_dataflow_partition",  # Fine-grained (model already specialized)
        "phase_convert_to_hardware",  # Phase (includes loop rolling)
        "phase_optimize_hardware",  # Phase (includes folding, bit-width, reports)
        "phase_build_hardware",  # Phase (includes codegen, ipgen, FIFOs)
        "phase_generate_outputs",  # Phase (only stitched IP requested, so no full synth)
    ]

    cfg = build_cfg.DataflowBuildConfig(
        output_dir=tmp_output_dir,
        steps=steps,
        synth_clk_period_ns=10.0,
        board="V80",
        mlo=True,
        mlo_parallel_rtlsim=True,
        auto_fifo_strategy="heuristic_analytical",
        # folding is pinned on the nodes at creation time (see test_finnloop_end2end_mlo)
        mute_config_assertions=True,
        loop_body_hierarchy=[["", "layers.0"]],
        # body nodes occupy indices 1..nodes_per_body (index 0 is the pre-loop
        # boundary Add_pre node prepended above).
        loop_body_range=(model.graph.node[1], model.graph.node[nodes_per_body]),
        # "stitched_ip_rtlsim" routes into the parallel MLO path, which does its
        # own golden per-iteration + boundary comparison (run_parallel_mlo_rtlsim).
        verify_steps=["stitched_ip_rtlsim"],
        verify_input_npy=tmp_output_dir + "/input.npy",
        verify_expected_output_npy=tmp_output_dir + "/expected_output.npy",
        # save the xsim waveform (.wdb) for each parallel iteration
        verify_save_rtlsim_waveforms=True,
        generate_outputs=[
            build_cfg.DataflowOutputType.ESTIMATE_REPORTS,
            build_cfg.DataflowOutputType.STITCHED_IP,
        ],
    )
    build.build_dataflow_cfg(tmp_output_dir + "/mlo_model.onnx", cfg)

    if pumped_compute:
        assert_stitched_clk2x(tmp_output_dir, clk2x_gen=False)

    # the parallel path writes one SUCCESS/FAIL file per iteration; assert every
    # iteration matched its golden frame (no FAIL files, one SUCCESS file each).
    verif_dir = tmp_output_dir + "/verification_output"
    verify_fails = glob.glob(verif_dir + "/*FAIL*")
    assert not verify_fails, "parallel rtlsim mismatch: %s" % ", ".join(
        sorted(os.path.basename(p) for p in verify_fails)
    )
    # each iteration's SUCCESS file is named verify_parallel_<loop>_<i>_SUCCESS.npy,
    # where <loop> is a filename-safe form of the FINNLoop node name, so glob for it.
    for i in range(iteration):
        matches = glob.glob(verif_dir + "/verify_parallel_*_%d_SUCCESS.npy" % i)
        assert matches, f"parallel rtlsim iteration {i} did not succeed!"

    robust_rmtree(tmp_output_dir)


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
def test_finnloop_end2end_mlo_batched_verification():
    """verify_batch_size: 5 distinct frames go through the FINNLoop in one stitched-IP
    rtlsim run, while the non-HW parent Transpose runs per frame."""
    model, *bodies = create_chained_loop_bodies(16, 16, 3)
    nodes_per_body = len(model.graph.node)
    for body in bodies:
        model = model.transform(MergeONNXModels(body))
    # as the first node, the Transpose stays non-HW and lands in dataflow_parent.onnx
    inp, outp = model.graph.input[0].name, model.graph.output[0].name
    model.find_consumer(inp).input[0] = "tr_out"
    model.graph.node.insert(0, helper.make_node("Transpose", [inp], ["tr_out"], perm=[0, 2, 1, 3]))
    model = model.transform(InferShapes()).transform(InferDataTypes())

    x = gen_finn_dt_tensor(DataType["INT8"], (5, 3, 3, 16))
    model = narrow_like_the_flow(model)
    ref = model.transform(PrepareCppSim()).transform(CompileCppSim())
    ref = ref.transform(SetExecMode("cppsim"))
    y_ref = np.concatenate([oxe.execute_onnx(ref, {inp: x[i : i + 1]})[outp] for i in range(5)])

    out_dir = make_build_dir("build_mlo_batched_verification_")
    np.save(out_dir + "/input.npy", x)
    np.save(out_dir + "/expected_output.npy", y_ref)
    model.save(out_dir + "/mlo_model.onnx")
    cfg = build_cfg.DataflowBuildConfig(
        output_dir=out_dir,
        steps=build_cfg.default_build_dataflow_steps[2:],  # already HW, skip model phases
        synth_clk_period_ns=10.0,
        board="V80",
        mlo=True,
        auto_fifo_strategy="heuristic_analytical",
        loop_body_hierarchy=[["", "layers.0"]],
        loop_body_range=(model.graph.node[1], model.graph.node[nodes_per_body]),
        verify_steps=["stitched_ip_rtlsim"],
        verify_input_npy=out_dir + "/input.npy",
        verify_expected_output_npy=out_dir + "/expected_output.npy",
        verify_batch_size=5,
        verify_save_full_context=True,
        mute_config_assertions=True,  # folding is pinned on the nodes
        generate_outputs=[build_cfg.DataflowOutputType.STITCHED_IP],
    )
    assert build.build_dataflow_cfg(out_dir + "/mlo_model.onnx", cfg) == 0

    parent = ModelWrapper(out_dir + "/intermediate_models/dataflow_parent.onnx")
    assert parent.get_nodes_by_op_type("Transpose")
    # a single SUCCESS file: all 5 frames were checked in one stitched-IP rtlsim run
    results = os.listdir(out_dir + "/verification_output")
    assert results == ["verify_stitched_ip_rtlsim_0_SUCCESS.npz"], results

    robust_rmtree(out_dir)


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
def test_finnloop_end2end_mlo_index_deadlock():
    """Run a batch of frames through a FINNLoop in one stitched-IP rtlsim run.
    With several frames in flight, the loop control interleaves fresh input frames
    with frames coming back from the intermediate frames in external memory.
    This test guards against a deadlock where the mux has committed to a fresh input
    frame that can only enter once the body makes room, while the intermediate frames
    do not write the frame leaving the body to external memory until the mux takes its
    next-iteration index.
    """
    nodes = []
    for i in range(3):
        nodes += [
            helper.make_node(
                "ElementwiseAdd_rtl",
                [f"act{i}", f"bias{i}"],
                [f"sum{i}"],
                domain="finn.custom_op.fpgadataflow.rtl",
                backend="fpgadataflow",
                lhs_shape=[1, 2, 16, 16],
                rhs_shape=[16],
                out_shape=[1, 2, 16, 16],
                lhs_dtype="INT8",
                rhs_dtype="INT8",
                out_dtype="INT9",
                PE=4,
            ),
            helper.make_node(
                "InnerShuffle_rtl",
                [f"sum{i}"],
                [f"transposed{i}"],
                domain="finn.custom_op.fpgadataflow.rtl",
                backend="fpgadataflow",
                data_type="INT9",
                in_shape=[1, 2, 16, 16],
                transpose_in_shape=[1, 2, 16, 16],
                SIMD=4,
            ),
            helper.make_node(
                "Thresholding_rtl",
                [f"transposed{i}", f"thresh{i}"],
                [f"act{i + 1}"],
                domain="finn.custom_op.fpgadataflow.rtl",
                backend="fpgadataflow",
                NumChannels=16,
                PE=1,
                numInputVectors=[1, 2, 16],
                inputDataType="INT9",
                weightDataType="INT10",
                outputDataType="INT8",
                ActVal=-128,
                numSteps=255,
            ),
        ]
    graph = helper.make_graph(
        nodes,
        "finnloop_index_deadlock",
        [helper.make_tensor_value_info("act0", TensorProto.FLOAT, [1, 2, 16, 16])],
        [helper.make_tensor_value_info("act3", TensorProto.FLOAT, [1, 2, 16, 16])],
        value_info=[
            helper.make_tensor_value_info(node.output[0], TensorProto.FLOAT, [1, 2, 16, 16])
            for node in nodes[:-1]
        ],
    )
    model = ModelWrapper(qonnx_make_model(graph))
    model.set_tensor_datatype("act0", DataType["INT8"])
    for i in range(3):
        model.set_initializer(f"bias{i}", gen_finn_dt_tensor(DataType["INT8"], [16]))
        model.set_tensor_datatype(f"bias{i}", DataType["INT8"])
        model.set_initializer(f"thresh{i}", np.sort(gen_finn_dt_tensor(DataType["INT9"], [1, 255])))
        model.set_tensor_datatype(f"thresh{i}", DataType["INT9"])
    model = model.transform(GiveUniqueNodeNames()).transform(InferDataTypes())

    x = gen_finn_dt_tensor(DataType["INT8"], [10, 2, 16, 16])
    ref = model.transform(SetExecMode("cppsim"))
    y = np.concatenate([oxe.execute_onnx(ref, {"act0": f[np.newaxis]})["act3"] for f in x])

    output_dir = make_build_dir("build_mlo_index_deadlock_")
    np.save(output_dir + "/input.npy", x)
    np.save(output_dir + "/expected_output.npy", y)
    model.save(output_dir + "/model.onnx")
    cfg = build_cfg.DataflowBuildConfig(
        output_dir=output_dir,
        steps=[
            "phase_convert_to_hardware",
            "phase_optimize_hardware",
            "phase_build_hardware",
            "phase_generate_outputs",
        ],
        synth_clk_period_ns=10.0,
        board="V80",
        mlo=True,
        loop_body_hierarchy=[["", "layers.0"]],
        loop_body_range=(model.graph.node[0], model.graph.node[2]),
        auto_fifo_depths=False,
        mute_config_assertions=True,
        verify_steps=["stitched_ip_rtlsim"],
        verify_input_npy=output_dir + "/input.npy",
        verify_expected_output_npy=output_dir + "/expected_output.npy",
        verify_batch_size=10,
        enable_build_pdb_debug=False,
        generate_outputs=[build_cfg.DataflowOutputType.STITCHED_IP],
    )
    assert build.build_dataflow_cfg(output_dir + "/model.onnx", cfg) == 0
    # a single result file: all frames were checked in one stitched-IP rtlsim run
    assert os.listdir(output_dir + "/verification_output") == [
        "verify_stitched_ip_rtlsim_0_SUCCESS.npy"
    ]

    robust_rmtree(output_dir)


@pytest.mark.parametrize(
    "board, dim, simd, pe, dotp_th, helper_pe, bitwidth, weight_bitwidth, dotp_impl",
    [
        # Coverage matrix over {folding} x {256-divisibility of the element widths}.
        ("AUP-ZU3_8GB", 16, 1, 1, 1, 2, 8, 8, "dsp"),  # unfolded, divisor (8|256): baseline PASS
        ("AUP-ZU3_8GB", 8, 8, 4, 1, 2, 4, 4, "dsp"),  # folded, divisor (4|256, DMA_PE=64): guards
        #   word-aligned image stays byte-identical for divisors at the real folding
        ("AUP-ZU3_8GB", 8, 8, 4, 1, 2, 3, 3, "dsp"),  # folded, non-divisor (3 wasted bits/word):
        #   exercises the DMA-word-aligned fix on both the activation and weight paths
        (
            "AUP-ZU3_8GB",
            12,
            3,
            6,
            1,
            6,
            8,
            8,
            "dsp",
        ),  # folded, helper PE > 2: VCK190 folding on ZynqMP
        ("VCK190", 12, 3, 6, 3, 6, 8, 8, "dsp"),  # embedded Versal, tiled DotProd (DSP58)
        ("AUP-ZU3_8GB", 8, 8, 4, 1, 2, 3, 3, "fabric"),  # fabric dot products in the loop body
    ],
)
# iteration count, number of models chained together
@pytest.mark.parametrize("iteration", [3])
# elementwise operation
@pytest.mark.parametrize("elemwise_optype", ["ElementwiseAdd_hls"])
# elementwise shape
@pytest.mark.parametrize("rhs_shape", [[1]])
# tail node
@pytest.mark.parametrize("tail_node", [True])
@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
def test_finnloop_end2end_mlo_ddr(
    board,
    dim,
    simd,
    pe,
    dotp_th,
    helper_pe,
    iteration,
    elemwise_optype,
    rhs_shape,
    bitwidth,
    weight_bitwidth,
    dotp_impl,
    tail_node,
    request,
):
    # End-to-end MLO+DDR flow parametrized by board, data/weight bitwidth and DotProd
    # folding. The shell flow (VIVADO_ZYNQ / VIVADO_VERSAL) is resolved from the board.
    data_dtype = DataType[f"INT{bitwidth}"]
    eltw_param_dtype = data_dtype.name
    # output dtype of adding two `data_dtype` values needs one extra bit
    add_out_dtype = DataType[f"INT{data_dtype.bitwidth() + 1}"]

    vivado_version = get_vivado_version()
    if vivado_version is None or vivado_version < (2024, 2):
        pytest.skip("At least Vivado version 2024.2 needed for MLO.")
    if board == "VCK190":
        if vivado_version != (2025, 2):
            pytest.skip("Vivado version 2025.2 required for the VIVADO_VERSAL flow.")
        golden_dir = get_pynq_golden_dir(board)
        missing = [f for f in pynq_golden_files if not os.path.isfile(os.path.join(golden_dir, f))]
        if missing:
            pytest.skip(
                f"VCK190 golden reference files missing from {golden_dir}: "
                f"{', '.join(missing)}. Build them with `finn resources golden`"
            )
    loop_body_models = create_chained_loop_bodies(
        dim,
        dim,
        iteration,
        elemwise_optype,
        rhs_shape,
        eltw_param_dtype,
        dtype=data_dtype,
        dotp_simd=simd,
        dotp_pe=pe,
        dotp_th=dotp_th,
        helper_pe=helper_pe,
        weight_bitwidth=weight_bitwidth,
        fpgapart=pynq_part_map[board],
        dotp_impl=dotp_impl,
    )
    nodes_per_body = len(loop_body_models[0].graph.node)
    model = loop_body_models[0]
    for m in loop_body_models[1:]:
        model = model.transform(MergeONNXModels(m))

    if tail_node:
        tail_outp = create_tensor_info("tail_outp", [1, 3, 3, dim])
        tr_node = create_node(
            "ElementwiseAdd_hls",
            [model.graph.output[0].name, "tail_add"],
            ["tail_outp"],
            "Add_tail",
            {
                "lhs_shape": [1, 3, 3, dim],
                "rhs_shape": [1],
                "out_shape": [1, 3, 3, dim],
                "lhs_dtype": data_dtype.name,
                "rhs_dtype": data_dtype.name,
                "out_dtype": add_out_dtype.name,
            },
        )
        model.graph.node.insert(len(model.graph.node), tr_node)
        model.graph.value_info.append(model.graph.output[0])
        model.graph.output.pop(0)
        model.graph.output.append(tail_outp)
        AddtailParam = gen_finn_dt_tensor(data_dtype, [1])
        model.set_initializer("tail_add", AddtailParam)
        model.set_tensor_datatype("tail_add", data_dtype)

    # cleanup
    model = model.transform(RemoveUnusedTensors())
    model = model.transform(InferShapes())
    model = model.transform(InferDataTypes())

    # Generate reference output
    input_dtype = data_dtype
    x = gen_finn_dt_tensor(input_dtype, (1, 3, 3, dim))
    model = narrow_like_the_flow(model)
    model_ref = model.transform(PrepareCppSim())
    model_ref = model_ref.transform(CompileCppSim())
    model_ref = model_ref.transform(SetExecMode("cppsim"))
    io_dict = {model_ref.graph.input[0].name: x}
    y_dict = oxe.execute_onnx(model_ref, io_dict)
    y_ref = y_dict[model_ref.graph.output[0].name]

    test_id = re.sub(r"[^0-9A-Za-z_]+", "_", request.node.name)
    tmp_output_dir = make_build_dir(f"build_mlo_{test_id}_")

    np.save(tmp_output_dir + "/input.npy", x)
    np.save(tmp_output_dir + "/expected_output.npy", y_ref)

    model.save(tmp_output_dir + "/mlo_model.onnx")

    # Use phase-based pipeline. phase_convert_to_hardware already partitions
    # internally, so step_create_dataflow_partition must not be listed separately.
    steps = [
        "phase_convert_to_hardware",  # Phase (includes partition + loop rolling)
        "phase_optimize_hardware",  # Phase (includes folding, bit-width, reports)
        "phase_build_hardware",  # Phase (includes codegen, ipgen, FIFOs)
        "phase_generate_outputs",  # Phase (stitched IP, bitfile synth, driver, deployment)
    ]

    cfg = build_cfg.DataflowBuildConfig(
        output_dir=tmp_output_dir,
        enable_build_pdb_debug=False,
        steps=steps,
        synth_clk_period_ns=10.0,
        board=board,
        rtlsim_batch_size=100,
        mlo=True,
        auto_fifo_strategy="heuristic_rtlsim",
        fifosim_save_waveform=True,
        loop_body_hierarchy=[["", "layers.0"]],
        loop_body_range=(model.graph.node[0], model.graph.node[nodes_per_body - 1]),
        verify_steps=verif_steps,
        verify_input_npy=tmp_output_dir + "/input.npy",
        verify_expected_output_npy=tmp_output_dir + "/expected_output.npy",
        verify_save_full_context=True,  # Enable per-iteration context saving
        # MLO pins folding via dotp_pe/dotp_simd on the nodes at creation time, so the
        # folding_missing check (which assumes creation-time PE=1/SIMD=1) is a false
        # positive here; target_fps would instead override the deliberate folding.
        mute_config_assertions=True,
        generate_outputs=[
            build_cfg.DataflowOutputType.ESTIMATE_REPORTS,
            build_cfg.DataflowOutputType.STITCHED_IP,
            build_cfg.DataflowOutputType.BITFILE,
            build_cfg.DataflowOutputType.PYNQ_DRIVER,
            build_cfg.DataflowOutputType.DEPLOYMENT_PACKAGE,
        ],
    )
    build.build_dataflow_cfg(tmp_output_dir + "/mlo_model.onnx", cfg)

    verify_fails = glob.glob(tmp_output_dir + "/verification_output/*FAIL*")
    if verify_fails:
        names = ", ".join(sorted(os.path.basename(p) for p in verify_fails))
        pytest.fail(f"verification mismatch in build output: {names}")

    # check if expected files are there
    assert os.path.isfile(tmp_output_dir + "/loop-body-template.onnx")
    report_dir = tmp_output_dir + "/report"
    assert os.path.isfile(report_dir + "/estimate_layer_config_alternatives_FINNLoop_0.json")
    assert os.path.isfile(report_dir + "/estimate_layer_config_alternatives.json")
    assert os.path.isfile(report_dir + "/estimate_layer_cycles_FINNLoop_0.json")
    assert os.path.isfile(report_dir + "/estimate_layer_cycles.json")
    assert os.path.isfile(report_dir + "/estimate_layer_resources_FINNLoop_0.json")
    assert os.path.isfile(report_dir + "/estimate_layer_resources.json")
    assert os.path.isfile(report_dir + "/op_and_param_counts_FINNLoop_0.json")
    assert os.path.isfile(report_dir + "/op_and_param_counts.json")
    assert os.path.isfile(tmp_output_dir + "/stitched_ip/ip/component.xml")

    verif_dir = tmp_output_dir + "/verification_output"
    # With verify_save_full_context=True, all verification steps save the full
    # context as .npz. MLO stitched_ip_rtlsim now routes through the parent model
    # (need_parent=True), so it also saves the full context as .npz.
    assert os.path.isfile(
        verif_dir + "/verify_folded_hls_cppsim_0_SUCCESS.npz"
    ), f"Check npz files in {verif_dir}"
    assert os.path.isfile(
        verif_dir + "/verify_node_by_node_rtlsim_0_SUCCESS.npz"
    ), f"Check npz files in {verif_dir}"
    assert os.path.isfile(
        verif_dir + "/verify_stitched_ip_rtlsim_0_SUCCESS.npz"
    ), f"Check npz files in {verif_dir}"

    # Verify that the per-iteration context file was created for FINNLoop
    iteration_context_files = [
        f for f in os.listdir(verif_dir) if f.startswith("iteration_context_")
    ]
    assert len(iteration_context_files) > 0, f"No iteration context files found in {verif_dir}"

    # Load and verify the iteration context file has expected structure
    ctx_file = os.path.join(verif_dir, iteration_context_files[0])
    # close the npz right away: a lazily loaded NpzFile keeps the file open, and on
    # NFS an open file cannot be removed (silly-renamed to .nfs*, EBUSY on unlink),
    # which would break the robust_rmtree() of the build directory at the end
    with np.load(ctx_file) as ctx_data:
        iter_keys = [k for k in ctx_data.files if k.startswith("iter_")]
    assert len(iter_keys) > 0, "No iteration keys found in context file"

    # Verify we have contexts for all iterations
    iter_indices = set()
    for key in iter_keys:
        parts = key.split("_", 2)
        if len(parts) >= 2:
            iter_indices.add(int(parts[1]))
    assert (
        len(iter_indices) == iteration
    ), f"Expected {iteration} iterations in context, found {len(iter_indices)}"

    # Hand a verified bitfile for a CI board to the hardware pipeline, which runs it
    # under the mlo_build test type (see ci/finn_ci/config.py) and checks its output
    # on x against y_ref. The title must stay unique per variant.
    if board in BOARDS:
        model_title = (
            f"mlo_ddr_dim{dim}_simd{simd}_pe{pe}_hpe{helper_pe}_a{bitwidth}w{weight_bitwidth}"
            f"_{dotp_impl}"
        )
        stage_hw_deployment(tmp_output_dir + "/deploy", board, model_title, x, y_ref)

    robust_rmtree(tmp_output_dir)


@pytest.mark.fpgadataflow
def test_finnloop_prepare_ip_leaves_block_design_unbuilt(tmp_path, monkeypatch):
    monkeypatch.setenv("FINN_BUILD_DIR", str(tmp_path))
    body = helper.make_graph(
        [
            helper.make_node(
                "StreamingFIFO_rtl",
                ["body_in"],
                ["body_out"],
                name="fifo",
                domain="finn.custom_op.fpgadataflow.rtl",
                backend="fpgadataflow",
                depth=2,
                folded_shape=[1, 4, 1],
                normal_shape=[1, 4],
                dataType="INT8",
            )
        ],
        "body",
        [create_tensor_info("body_in", [1, 4])],
        [create_tensor_info("body_out", [1, 4])],
    )
    loop = helper.make_node(
        "FINNLoop",
        ["inp"],
        ["out"],
        name="loop",
        domain="finn.custom_op.fpgadataflow.rtl",
        backend="fpgadataflow",
        body=body,
        iteration=2,
        inputDataType="INT8",
        outputDataType="INT8",
    )
    model = ModelWrapper(
        qonnx_make_model(
            helper.make_graph(
                [loop],
                "model",
                [create_tensor_info("inp", [1, 4])],
                [create_tensor_info("out", [1, 4])],
            )
        )
    )
    model = model.transform(PrepareIP("xc7z020clg400-1", 5.0))
    inst = getCustomOp(model.graph.node[0])
    assert inst.get_nodeattr("code_gen_dir_ipgen") != ""
    assert inst.get_nodeattr("ipgen_path") == ""
    assert inst.get_nodeattr("ip_path") == ""
    assert inst.get_nodeattr("gen_top_module") == ""
    assert inst.get_nodeattr("gen_kernel") == ""


def _thresholding_rtl(name, inp, outp, thresh, pe, idt):
    return helper.make_node(
        "Thresholding_rtl",
        [inp, thresh],
        [outp],
        name=name,
        domain="finn.custom_op.fpgadataflow.rtl",
        backend="fpgadataflow",
        NumChannels=4,
        PE=pe,
        numSteps=15,
        inputDataType=idt,
        weightDataType=idt,
        outputDataType="UINT4",
        ActVal=0,
    )


def _finnloop_model(body, outer_nodes=()):
    """A model of the outer nodes followed by a FINNLoop named FINNLoop_0 around body,
    all on [1, 4] tensors from inp to out."""
    loop_in = outer_nodes[-1].output[0] if outer_nodes else "inp"
    loop = helper.make_node(
        "FINNLoop",
        [loop_in],
        ["out"],
        name="FINNLoop_0",
        domain="finn.custom_op.fpgadataflow.rtl",
        backend="fpgadataflow",
        body=body,
        iteration=2,
        inputDataType="INT4",
        outputDataType="UINT4",
    )
    return ModelWrapper(
        qonnx_make_model(
            helper.make_graph(
                [*outer_nodes, loop],
                "model",
                [create_tensor_info("inp", [1, 4])],
                [create_tensor_info("out", [1, 4])],
                value_info=[create_tensor_info(n.output[0], [1, 4]) for n in outer_nodes],
            )
        )
    )


@pytest.mark.fpgadataflow
def test_finnloop_body_fifo_sizing_keeps_module_names_unique(tmp_path, monkeypatch):
    """The DWC that FIFO sizing inserts into a loop body has its RTL generated there,
    under the name of the loop body: with the loop's prefix, its module is not the
    one of the DWC of the same number in the outer graph."""

    class NoStitchedIP(Transformation):
        def __init__(self, *args, **kwargs):
            super().__init__()

        def apply(self, model):
            return (model, False)

    # the FIFO sizing simulation needs Vivado: every FIFO reports a fill level of 2
    monkeypatch.setenv("FINN_BUILD_DIR", str(tmp_path))
    monkeypatch.setattr(set_fifo_depths, "CreateStitchedIP", NoStitchedIP)
    monkeypatch.setattr(
        set_fifo_depths,
        "xsi_fifosim",
        lambda *args, **kwargs: {"maxcount": 2, **{"maxcount_%d" % i: 2 for i in range(1, 8)}},
    )

    # PE 1 into PE 4: FIFO sizing inserts a DWC between the two
    body = helper.make_graph(
        [
            _thresholding_rtl("FINNLoop_0_Thresholding_rtl_0", "b_in", "b_mid", "t0", 1, "INT4"),
            _thresholding_rtl("FINNLoop_0_Thresholding_rtl_1", "b_mid", "b_out", "t1", 4, "UINT4"),
        ],
        "body",
        [create_tensor_info("b_in", [1, 4])],
        [create_tensor_info("b_out", [1, 4])],
        value_info=[create_tensor_info("b_mid", [1, 4])],
    )
    body_model = ModelWrapper(qonnx_make_model(body))
    body_model.set_tensor_datatype("b_in", DataType["INT4"])
    for t, dt in [("t0", DataType["INT4"]), ("t1", DataType["UINT4"])]:
        body_model.set_initializer(t, np.sort(gen_finn_dt_tensor(dt, (4, 15)), axis=1))
    body_model = body_model.transform(InferDataTypes())
    # the outer graph's own DWC, generated under its node name
    outer_dwc = helper.make_node(
        "StreamingDataWidthConverter_rtl",
        ["inp"],
        ["dwc_out"],
        name="StreamingDataWidthConverter_rtl_0",
        domain="finn.custom_op.fpgadataflow.rtl",
        backend="fpgadataflow",
        gen_top_module="StreamingDataWidthConverter_rtl_0",
    )
    model = _finnloop_model(body_model.graph, [outer_dwc])

    cfg = build_cfg.DataflowBuildConfig(
        output_dir=str(tmp_path / "out"),
        synth_clk_period_ns=5.0,
        fpga_part="xczu3eg-sbva484-1-e",
        generate_outputs=[],
    )
    model = _apply_to_loop_bodies(model, cfg, step_loop_body_set_fifo_depths)

    body_modules = [(m, n) for m, n in generated_rtl_modules(model) if n.startswith("FINNLoop_0/")]
    assert any("StreamingDataWidthConverter" in m for m, _ in body_modules), body_modules
    unprefixed = [(m, n) for m, n in body_modules if not m.startswith("FINNLoop_0_")]
    assert unprefixed == [], f"loop-body modules without the loop's prefix: {unprefixed}"
    check_unique_rtl_modules(model)


@pytest.mark.fpgadataflow
def test_create_stitched_ip_rejects_duplicate_module_names():
    """Two nodes that generated the same module name, one of them in a loop body,
    stop the stitching before Vivado runs."""

    def fifo(name, inp, outp):
        return helper.make_node(
            "StreamingFIFO_rtl",
            [inp],
            [outp],
            name=name,
            domain="finn.custom_op.fpgadataflow.rtl",
            backend="fpgadataflow",
            gen_top_module="StreamingFIFO_rtl_0",
        )

    body = helper.make_graph(
        [fifo("FINNLoop_0_StreamingFIFO_rtl_0", "b_in", "b_out")],
        "body",
        [create_tensor_info("b_in", [1, 4])],
        [create_tensor_info("b_out", [1, 4])],
    )
    model = _finnloop_model(body, [fifo("StreamingFIFO_rtl_0", "inp", "fifo_out")])
    with pytest.raises(ValueError, match="StreamingFIFO_rtl_0 by StreamingFIFO_rtl_0, "):
        model.transform(CreateStitchedIP("xczu3eg-sbva484-1-e", 5.0))

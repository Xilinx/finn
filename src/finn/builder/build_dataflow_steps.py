# Copyright (C) 2020-2022 Xilinx, Inc.
# Copyright (C) 2022-2025, Advanced Micro Devices, Inc.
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
# * Neither the name of Xilinx nor the names of its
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

"""
Fine-grained steps for the FINN dataflow builder pipeline.

Each step is a ``(model, cfg) -> model`` function that performs one part of the
build (e.g. ``step_tidy_up``, ``step_convert_to_hw``, ``step_hw_ipgen``). The
available steps are registered in ``build_dataflow_step_lookup`` so they can be
referenced by name in a build configuration's ``steps`` list.

The default build flow does not list these steps individually. Instead it groups
them into a handful of logical phases defined in
:py:mod:`finn.builder.build_dataflow_phases` (see ``default_build_dataflow_steps``
in :py:mod:`finn.builder.build_dataflow_config`). Standard (non-MLO) builds can
still compose these fine-grained steps directly, or mix phases and steps, for
custom pipelines. Models using multi-level offloading (MLO / ``FINNLoop`` nodes)
must use the phases, since the loop-body orchestration lives there.
"""

import json
import logging
import numpy as np
import os
import shutil
from copy import deepcopy
from functools import partial
from onnx import NodeProto
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.base import Transformation
from qonnx.transformation.bipolar_to_xnor import ConvertBipolarMatMulToXnorPopcount
from qonnx.transformation.composed import ComposedTransformation
from qonnx.transformation.fold_constants import FoldConstants
from qonnx.transformation.general import (
    GiveReadableTensorNames,
    GiveUniqueNodeNames,
    RemoveStaticGraphInputs,
    RemoveUnusedTensors,
)
from qonnx.transformation.infer_data_layouts import InferDataLayouts
from qonnx.transformation.infer_datatypes import InferDataTypes
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.util.cleanup import cleanup_model
from shutil import copy
from typing import Sequence

import finn.transformation.fpgadataflow.convert_to_hw_layers as to_hw
import finn.transformation.streamline.absorb as absorb
from finn.analysis.fpgadataflow.dataflow_performance import (
    dataflow_performance,
    mlo_dataflow_performance,
)
from finn.analysis.fpgadataflow.exp_cycles_per_layer import exp_cycles_per_layer
from finn.analysis.fpgadataflow.hls_synth_res_estimation import hls_synth_res_estimation
from finn.analysis.fpgadataflow.op_and_param_counts import (
    aggregate_dict_keys,
    op_and_param_counts,
)
from finn.analysis.fpgadataflow.post_synth_res import post_synth_res
from finn.analysis.fpgadataflow.res_estimation import (
    res_estimation,
    res_estimation_complete,
)
from finn.analysis.fpgadataflow.validate_dataflow_conversion import (
    validate_dataflow_conversion,
)
from finn.builder.build_dataflow_config import (
    DataflowBuildConfig,
    DataflowOutputType,
    ShellFlowType,
    VerificationStepType,
)
from finn.core.onnx_exec import execute_onnx, execute_parent
from finn.transformation.bipolar_to_xnor import ConvertBipolarToXnorPopcount
from finn.transformation.fpgadataflow.absorb_into_requant import (
    AbsorbElementwiseOpsIntoRequant,
)
from finn.transformation.fpgadataflow.alveo_build import (
    PrepareForLinking,
    SlashLink,
    VitisLink,
    check_no_clk2x,
)
from finn.transformation.fpgadataflow.annotate_cycles import AnnotateCycles
from finn.transformation.fpgadataflow.assign_ddr_weight_offsets import (
    AssignMemoryOffset,
)
from finn.transformation.fpgadataflow.compile_cppsim import CompileCppSim
from finn.transformation.fpgadataflow.create_dataflow_partition import (
    CreateDataflowPartition,
)
from finn.transformation.fpgadataflow.create_stitched_ip import CreateStitchedIP
from finn.transformation.fpgadataflow.derive_characteristic import (
    DeriveTokenAccessVectors,
    JustInTimeSynthesize,
    needs_rtlsim_characterization,
)
from finn.transformation.fpgadataflow.export_portable_rtl import ExportPortableRTL
from finn.transformation.fpgadataflow.fifo_sizing.derive_fifo_sizes import (
    DeriveFIFOSizes,
)
from finn.transformation.fpgadataflow.fifo_sizing.tav import cleanup_characterization
from finn.transformation.fpgadataflow.hlssynth_ip import HLSSynthIP
from finn.transformation.fpgadataflow.infer_dotprod import InferDotProd
from finn.transformation.fpgadataflow.insert_dwc import InsertDWC
from finn.transformation.fpgadataflow.insert_fifo import InsertFIFO
from finn.transformation.fpgadataflow.loop_rolling import LoopExtraction, LoopRolling
from finn.transformation.fpgadataflow.make_driver import MakeCPPDriver, MakePYNQDriver
from finn.transformation.fpgadataflow.make_pynq_proj import (
    PYNQBuild,
    check_versal_shell_clk2x,
)
from finn.transformation.fpgadataflow.minimize_accumulator_width import (
    MinimizeAccumulatorWidth,
)
from finn.transformation.fpgadataflow.minimize_weight_bit_width import (
    MinimizeWeightBitWidth,
)
from finn.transformation.fpgadataflow.prepare_cppsim import PrepareCppSim
from finn.transformation.fpgadataflow.prepare_ip import PrepareIP
from finn.transformation.fpgadataflow.prepare_rtlsim import PrepareRTLSim
from finn.transformation.fpgadataflow.replace_verilog_relpaths import (
    ReplaceVerilogRelPaths,
)
from finn.transformation.fpgadataflow.resolve_mem_high_performance import (
    ResolveMemHighPerformance,
)
from finn.transformation.fpgadataflow.set_exec_mode import SetExecMode
from finn.transformation.fpgadataflow.set_fifo_depths import (
    InsertAndSetFIFODepths,
    RemoveShallowFIFOs,
    reset_implementation,
    set_fifo_debug_log,
    xsi_fifosim,
)
from finn.transformation.fpgadataflow.set_folding import SetFolding
from finn.transformation.fpgadataflow.set_loop_boundary import SetLoopBoundary
from finn.transformation.fpgadataflow.specialize_layers import SpecializeLayers
from finn.transformation.fpgadataflow.transpose_decomposition import (
    InferInnerOuterShuffles,
    ShuffleDecomposition,
)
from finn.transformation.general import ApplyConfig
from finn.transformation.move_reshape import RemoveCNVtoFCFlatten
from finn.transformation.qonnx.convert_qonnx_to_finn import (
    QONNX_QUANT_OP_TYPES,
    ConvertQONNXtoFINN,
)
from finn.transformation.qonnx.quant_act_to_multithreshold import (
    default_filter_function_generator,
)
from finn.transformation.streamline import Streamline
from finn.transformation.streamline.reorder import (
    MakeMaxPoolNHWC,
    MoveTransposePastEltwise,
    MoveTransposePastFork,
    MoveTransposePastGather,
    MoveTransposePastJoinAdd,
)
from finn.transformation.streamline.round_thresholds import RoundAndClipThresholds
from finn.util.basic import get_rtlsim_trace_depth, robust_rmtree
from finn.util.config import (
    extract_model_config_consolidate_shuffles,
    extract_model_config_to_json,
)
from finn.util.fpgadataflow import find_clk2x_nodes, is_mlo, warn_hls_rtl_dsp_conflict
from finn.util.mlo_performance import measure_mlo_rtlsim_performance
from finn.util.rtlsim import annotate_rtlsim_performance, run_parallel_mlo_rtlsim
from finn.util.vivado import parse_ooc_synth_results

log = logging.getLogger(__name__)


def _maybe_enable_verify_behavioral(cfg: DataflowBuildConfig) -> None:
    if cfg.debug_fifo and not cfg.verify_rtlsim_behavioral:
        log.warning(
            "[debug_fifo] forcing verify_rtlsim_behavioral=True so that "
            "the verify phase uses fifo_gauge and produces per-FIFO logs."
        )
        cfg.verify_rtlsim_behavioral = True


def _fifo_debug_live_dir(cfg: DataflowBuildConfig) -> str:
    return cfg.output_dir + "/debug/fifo_logs/_live"


def _fifo_log_settings(cfg: DataflowBuildConfig) -> tuple[bool, int]:
    """``fifo_log_verbose`` and ``fifo_log_flush_cycles``, which have defaults."""
    assert cfg.fifo_log_verbose is not None, "fifo_log_verbose must be set"
    assert cfg.fifo_log_flush_cycles is not None, "fifo_log_flush_cycles must be set"
    return cfg.fifo_log_verbose, cfg.fifo_log_flush_cycles


def _fifosim_n_inferences(cfg: DataflowBuildConfig) -> int:
    """``fifosim_n_inferences``, which has a default."""
    assert cfg.fifosim_n_inferences is not None, "fifosim_n_inferences must be set"
    return cfg.fifosim_n_inferences


def _attach_fifo_debug_logs(
    model: ModelWrapper, cfg: DataflowBuildConfig, prefix: str = ""
) -> ModelWrapper:
    """Give every StreamingFIFO_rtl node in `model` a fifo_gauge log path."""
    if not cfg.debug_fifo:
        return model
    live_dir = os.path.abspath(_fifo_debug_live_dir(cfg))
    os.makedirs(live_dir, exist_ok=True)
    for node in model.get_nodes_by_op_type("StreamingFIFO_rtl"):
        node_inst = getCustomOp(node)
        log_path = os.path.join(live_dir, prefix + node.name + ".log")
        if node_inst.get_nodeattr("debug_log_path") == log_path:
            continue
        set_fifo_debug_log(node_inst, log_path, *_fifo_log_settings(cfg))
        # any already-generated IP for this node has to be regenerated with the
        # new path
        reset_implementation(node_inst)
    return model


def snapshot_fifo_logs(
    cfg: DataflowBuildConfig, phase_name: str, loop_context: str | None = None
) -> None:
    """
    Move the live fifo logs, located in
    `<output>/debug/fifo_logs/_live`,
    into a "snapshotted" directory, located in
    `<output>/debug/fifo_logs/<phase_name>/<loop_context>`.

    Should only be called after a simulation is finished. Without a loop_context,
    all remaining live logs are moved to `main`, so snapshot the loop bodies first.
    """
    # Determine live directories
    live_dir = _fifo_debug_live_dir(cfg)
    live_onnx_dir = os.path.join(live_dir, "intermediate_models")
    if not cfg.debug_fifo or not os.path.isdir(live_dir):
        return

    # Determine snapshot directories
    prefix = (loop_context + "_") if loop_context else None
    subdir = loop_context or "main"
    dest_dir = os.path.join(cfg.output_dir, "debug", "fifo_logs", phase_name, subdir)
    dest_onnx_dir = os.path.join(dest_dir, "intermediate_models")
    # Drop the previous snapshot of this phase/scope, so a rebuild into the same
    # output_dir with fewer FIFOs doesn't leave stale logs behind.
    if os.path.isdir(dest_dir):
        robust_rmtree(dest_dir)
    os.makedirs(dest_dir, exist_ok=True)
    if os.path.isdir(live_onnx_dir):
        os.makedirs(dest_onnx_dir, exist_ok=True)

    # Filter to only relevant log files
    log_files = [
        log_file
        for log_file in os.listdir(live_dir)
        if log_file.endswith(".log") and (prefix is None or log_file.startswith(prefix))
    ]

    # Identify relevant ONNX files
    onnx_files = [
        onnx_file
        for onnx_file in (os.listdir(live_onnx_dir) if os.path.isdir(live_onnx_dir) else [])
        if onnx_file.endswith(".onnx") and (prefix is None or onnx_file.startswith(prefix))
    ]

    # Move relevant log files to snapshot directory
    for log_file in log_files:
        shutil.move(os.path.join(live_dir, log_file), os.path.join(dest_dir, log_file))

    # Move relevant onnx files to snapshot directory
    for onnx_file in onnx_files:
        shutil.move(os.path.join(live_onnx_dir, onnx_file), os.path.join(dest_onnx_dir, onnx_file))


def verify_step(
    model: ModelWrapper,
    cfg: DataflowBuildConfig,
    step_name: str,
    need_parent: bool,
    batched: bool = False,
) -> None:
    log.info("Running verification for " + step_name)
    verify_out_dir = cfg.output_dir + "/verification_output"
    intermediate_models_dir = cfg.output_dir + "/intermediate_models"
    os.makedirs(verify_out_dir, exist_ok=True)
    io_pair = cfg._resolve_verification_io_pair()
    assert io_pair is not None, "verification needs verify_steps"
    (in_npy_all, exp_out_npy_all) = io_pair
    bsize_in = in_npy_all.shape[0]
    bsize_out = exp_out_npy_all.shape[0]
    assert bsize_in == bsize_out, "Batch sizes don't match for verification IO pair"
    if batched and cfg.verify_batch_size is not None:
        target_batch = int(cfg.verify_batch_size)
        if target_batch < 1:
            raise ValueError("verify_batch_size must be > 0")
        if bsize_in not in (1, target_batch):
            raise ValueError(
                f"Verification IO has batch size {bsize_in}, cannot expand it to "
                f"verify_batch_size={target_batch}"
            )
        if bsize_in == 1 and target_batch > 1:
            in_npy_all = np.repeat(in_npy_all, target_batch, axis=0)
            exp_out_npy_all = np.repeat(exp_out_npy_all, target_batch, axis=0)
            bsize_in = target_batch
            bsize_out = target_batch
    all_res = True
    if batched:
        chunks = [(in_npy_all, exp_out_npy_all, 0)]
    else:
        chunks = [
            (np.expand_dims(in_npy_all[b], axis=0), np.expand_dims(exp_out_npy_all[b], axis=0), b)
            for b in range(bsize_in)
        ]
    for in_npy, exp_out_npy, index in chunks:
        if need_parent:
            assert cfg.save_intermediate_models, "Enable save_intermediate_models for verification"
            parent_model_fn = intermediate_models_dir + "/dataflow_parent.onnx"
            child_model_fn = intermediate_models_dir + "/verify_%s.onnx" % step_name
            model.save(child_model_fn)
            parent_model = ModelWrapper(parent_model_fn)
            out_tensor_name = parent_model.get_first_global_out()
            exp_ishape = tuple(parent_model.get_tensor_shape(parent_model.get_first_global_in()))
            target_ishape = (in_npy.shape[0],) + exp_ishape[1:]
            if in_npy.shape != target_ishape:
                log.info(
                    "Verification input has shape %s while model expects %s"
                    % (str(in_npy.shape), str(target_ishape))
                )
                log.info("Attempting to force model shape on verification input")
                in_npy = in_npy.reshape(target_ishape)
            parent_result = execute_parent(
                parent_model_fn,
                child_model_fn,
                in_npy,
                return_full_ctx=True,
                batch_child=batched,
            )
            if isinstance(parent_result, list):
                frame_contexts = parent_result
                out_npy = np.concatenate(
                    [context[out_tensor_name] for context in frame_contexts], axis=0
                )
                out_dict = {out_tensor_name: out_npy}
                if cfg.verify_save_full_context:
                    parent_input_name = parent_model.get_first_global_in()
                    out_dict[parent_input_name] = np.concatenate(
                        [context[parent_input_name] for context in frame_contexts],
                        axis=0,
                    )
                    for batch_index, context in enumerate(frame_contexts):
                        for tensor_name, value in context.items():
                            out_dict[f"frame_{batch_index}_{tensor_name}"] = value
            else:
                out_dict = parent_result
                out_npy = out_dict[out_tensor_name]
        else:
            inp_tensor_name = model.get_first_global_in()
            out_tensor_name = model.get_first_global_out()
            exp_ishape = tuple(model.get_tensor_shape(inp_tensor_name))
            target_ishape = (in_npy.shape[0],) + exp_ishape[1:]
            if in_npy.shape != target_ishape:
                log.info(
                    "Verification input has shape %s while model expects %s"
                    % (str(in_npy.shape), str(target_ishape))
                )
                log.info("Attempting to force model shape on verification input")
                in_npy = in_npy.reshape(target_ishape)
            inp_dict = {inp_tensor_name: in_npy}
            out_dict = execute_onnx(model, inp_dict, True)
            out_npy = out_dict[out_tensor_name]
        exp_oshape = exp_out_npy.shape
        if out_npy.shape != exp_oshape:
            log.info(
                "Verification output has shape %s while model produces %s"
                % (str(exp_oshape), str(out_npy.shape))
            )
            log.info("Attempting to force model shape on verification output")
            out_npy = out_npy.reshape(exp_oshape)

        if cfg.verification_atol is None:
            res = np.isclose(exp_out_npy, out_npy, atol=1e-3).all()
        else:
            res = np.isclose(exp_out_npy, out_npy, atol=cfg.verification_atol).all()

        all_res = all_res and res
        res_to_str = {True: "SUCCESS", False: "FAIL"}
        res_str = res_to_str[res]
        if cfg.verify_save_full_context:
            verification_output_fn = verify_out_dir + "/verify_%s_%d_%s.npz" % (
                step_name,
                index,
                res_str,
            )
            # skip qonnx's None placeholder for empty tensor names, np.savez would pickle it
            np.savez(verification_output_fn, **{k: v for k, v in out_dict.items() if v is not None})
        else:
            verification_output_fn = verify_out_dir + "/verify_%s_%d_%s.npy" % (
                step_name,
                index,
                res_str,
            )
            np.save(verification_output_fn, out_npy)

        if cfg.verify_save_rtlsim_waveforms:
            # Handle model-level waveform (stitched IP rtlsim)
            wdb_path = model.get_metadata_prop("rtlsim_trace")
            if wdb_path is not None and os.path.isfile(wdb_path):
                new_wdb_path = wdb_path.replace(".wdb", "_%d.wdb" % index)
                shutil.move(wdb_path, new_wdb_path)
            # Handle node-level waveforms (only for node-by-node rtlsim)
            if step_name == "node_by_node_rtlsim":
                for node in model.graph.node:
                    node_inst = getCustomOp(node)
                    node_wdb_path = node_inst.get_nodeattr("rtlsim_trace")
                    if node_wdb_path is not None and os.path.isfile(node_wdb_path):
                        new_node_wdb_path = node_wdb_path.replace(".wdb", "_%d.wdb" % index)
                        shutil.move(node_wdb_path, new_node_wdb_path)

    log.info("Verification for %s : %s" % (step_name, res_to_str[all_res]))


def prepare_for_stitched_ip_rtlsim(
    verify_model: ModelWrapper, cfg: DataflowBuildConfig
) -> ModelWrapper:
    # set top-level prop for stitched-ip rtlsim and launch
    verify_model.set_metadata_prop("exec_mode", "rtlsim")
    # TODO make configurable
    # verify_model.set_metadata_prop("rtlsim_trace", "trace.vcd")
    return verify_model


def step_qonnx_to_finn(model: ModelWrapper, cfg: DataflowBuildConfig) -> ModelWrapper:
    """
    This step will only execute if QONNX quantization nodes are found, i.e. nodes
    with one of the op_types in QONNX_QUANT_OP_TYPES ("IntQuant", "Quant",
    "BipolarQuant", "FloatQuant" and "Trunc").
    If such nodes are found the step will run the tidy-up step from QONNX
    and then convert the QONNX model to the FINN-ONNX dialect.
    """
    # Check if any QONNX quantization nodes exist
    q_count = 0
    for op_type in QONNX_QUANT_OP_TYPES:
        q_count += len(model.get_nodes_by_op_type(op_type))
    if q_count == 0:
        return model

    # QONNX cleanup
    model = cleanup_model(model)
    # QONNX to FINN-ONNX; an unset bit width means the documented default of 16
    max_mt_bits = cfg.max_multithreshold_bit_width
    model = model.transform(
        ConvertQONNXtoFINN(
            filter_function=default_filter_function_generator(
                max_multithreshold_bit_width=16 if max_mt_bits is None else max_mt_bits
            )
        )
    )

    if VerificationStepType.QONNX_TO_FINN_PYTHON in cfg._resolve_verification_steps():
        verify_step(model, cfg, "finn_onnx_python", need_parent=False)

    return model


def step_tidy_up(model: ModelWrapper, cfg: DataflowBuildConfig) -> ModelWrapper:
    """Run the tidy-up step on given model. This includes shape and datatype
    inference, constant folding, and giving nodes and tensors better names.
    """

    model = model.transform(InferShapes())
    model = model.transform(FoldConstants())
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(GiveReadableTensorNames())
    model = model.transform(InferDataTypes())
    model = model.transform(RemoveStaticGraphInputs())

    if VerificationStepType.TIDY_UP_PYTHON in cfg._resolve_verification_steps():
        verify_step(model, cfg, "initial_python", need_parent=False)

    return model


def step_streamline(model: ModelWrapper, cfg: DataflowBuildConfig) -> ModelWrapper:
    """Run streamlining on given model. Streamlining involves moving floating point
    scale/shift parameters around, collapsing adjacent ones into a single parameter,
    then absorbing the scale/shift into the following `MultiThreshold` node.
    Streamlining requires careful topology design and cannot be applied to all
    topologies.
    """

    model = model.transform(absorb.AbsorbScalarBiasIntoMultiThreshold())
    model = model.transform(Streamline())
    # DotProd layers at the convolution level: bipolar convolutions and
    # MatMuls as XNOR popcounts, their corrections streamlined into the
    # thresholds, then every recognized layer as a DotProd between Transposes,
    # which the passes below cancel. Convolutions are not lowered to MatMul.
    # A Transpose moves past a crop Gather, which then crops in NHWC.
    model = model.transform(ConvertBipolarToXnorPopcount())
    model = model.transform(Streamline())
    model = model.transform(InferDotProd())
    model = model.transform(MakeMaxPoolNHWC())
    model = model.transform(absorb.AbsorbTransposeIntoMultiThreshold())
    model = model.transform(MoveTransposePastGather())
    model = model.transform(MakeMaxPoolNHWC())
    model = model.transform(absorb.AbsorbConsecutiveTransposes())
    model = model.transform(ConvertBipolarMatMulToXnorPopcount())
    model = model.transform(Streamline())
    # absorb final add-mul nodes into TopK
    model = model.transform(absorb.AbsorbScalarMulAddIntoTopK())
    model = model.transform(InferDataLayouts())
    model = model.transform(RemoveUnusedTensors())

    if VerificationStepType.STREAMLINED_PYTHON in cfg._resolve_verification_steps():
        verify_step(model, cfg, "streamlined_python", need_parent=False)

    return model


def step_convert_to_hw(model: ModelWrapper, cfg: DataflowBuildConfig) -> ModelWrapper:
    """Convert eligible nodes to `HWCustomOp` subclasses that represent HW
    layers. Which nodes and particular configurations can be converted to HW
    is limited, see the source code of the `convert_to_hw` module for more.
    In the end an empty json file is created which can be used to set user specific
    preferred implementation styles for each node.

    Finally, the conversion result is validated: all layers must be fpgadataflow
    layers or form a contiguous dataflow block, otherwise an AssertionError is
    raised naming the unconverted nodes."""

    # Helper function to conditionally apply transformation
    def apply_if_relevant(
        model: ModelWrapper, op_types: Sequence[str], transform: Transformation, desc: str = ""
    ) -> ModelWrapper:
        # Check if any of the relevant op types exist in the model
        if any(len(model.get_nodes_by_op_type(op_type)) > 0 for op_type in op_types):
            if desc:
                log.info(f"Converting {desc}...")
            model = model.transform(transform)
        return model

    # Dot-product layers step_streamline left (e.g. from a custom streamlining
    # step, also after LowerConvsToMatMul), before the transposes it inserts
    # around NCHW convolutions are cancelled below
    model = apply_if_relevant(
        model,
        ["MatMul", "XnorPopcountMatMul", "Conv", "ConvTranspose", "Im2Col"],
        InferDotProd(),
        "dot-product layers",
    )

    # Cancel channels-last (NCHW<->NHWC) layout transposes to a fixpoint before HW
    # op-conversion, so they absorb into MultiThresholds (fixing their data_layout)
    # instead of freezing into shuffle layers. Idempotent once linear graphs are
    # detangled; the fixpoint is what resolves residual fork/join chains (e.g. ResNet).
    if len(model.get_nodes_by_op_type("Transpose")) > 0:
        model = model.transform(InferDataLayouts())
        model = model.transform(
            ComposedTransformation(
                [
                    MoveTransposePastJoinAdd(),
                    MoveTransposePastFork(),
                    MoveTransposePastEltwise(),
                    absorb.AbsorbConsecutiveTransposes(),
                    absorb.AbsorbTransposeIntoMultiThreshold(),
                ]
            )
        )
        model = model.transform(InferDataLayouts())

    # Activations, always layers of their own: high-bitwidth MultiThreshold
    # and Quant as Requant, low-bitwidth MultiThreshold as Thresholding
    model = apply_if_relevant(
        model,
        ["MultiThreshold", "Quant"],
        to_hw.InferRequantLayer(bitwidth_threshold=cfg.requant_bitwidth_threshold),
        "high-bitwidth quantization as requant",
    )
    model = apply_if_relevant(
        model, ["MultiThreshold"], to_hw.InferThresholdingLayer(), "threshold layers"
    )

    # Piecewise polynomial activations (GELU, SiLU, Sigmoid, Tanh)
    model = apply_if_relevant(
        model,
        ["PWPolyF", "Gelu", "Sigmoid", "Tanh", "Erf"],
        to_hw.InferPWPolyFLayer(),
        "piecewise polynomial activations",
    )

    # Elementwise binary ops (Add/Mul/...). Before InferPool: promoting a preceding
    # integer-valued Add/Mul to an integer ElementwiseAdd/Mul lets the pool's
    # integer-input gate pass (e.g. QuantAvgPool2d).
    model = apply_if_relevant(
        model,
        [
            "Mul",
            "Div",
            "Sub",
            "Add",
            "And",
            "Or",
            "Xor",
            "Equal",
            "Less",
            "LessOrEqual",
            "Greater",
            "GreaterOrEqual",
        ],
        # the float Mul that dequantizes the network output stays off-chip
        to_hw.InferElementwiseBinaryOperation(
            to_hw.InferElementwiseBinaryOperation.reject_output_dequant
        ),
        "elementwise binary operations",
    )

    # Classification/output layers. After the elementwise ops: a final bias Add
    # in front of TopK only becomes integer once it is an ElementwiseAdd, and
    # InferTopKLayer skips non-integer inputs.
    model = apply_if_relevant(model, ["TopK"], to_hw.InferTopKLayer(), "top-k layers")

    # Convolution-related transformations
    model = apply_if_relevant(
        model,
        ["MaxPool", "AveragePool", "MaxPoolNHWC", "QuantAvgPool2d"],
        to_hw.InferPool(),
        "pooling layers",
    )
    # Remove a flatten-into-FC pattern (standalone flatten between two dataflow
    # nodes, or a [0,3,1,2] transpose+flatten absorbed into the following DotProd).
    # The transform is fully self-gating and a no-op unless the exact pattern is
    # present. Runs before InferShuffle so
    # genuinely-absorbable transposes are eliminated rather than turned into
    # (resource-costing) shuffle layers.
    model = apply_if_relevant(model, ["Flatten", "Reshape"], RemoveCNVtoFCFlatten(), "Flatten")

    # Streaming operations
    model = apply_if_relevant(
        model, ["Concat"], to_hw.InferPad1DLayer(), "1D padding and CLS token insertion"
    )
    model = apply_if_relevant(model, ["Concat"], to_hw.InferConcatLayer(), "concat layers")
    model = apply_if_relevant(model, ["Split"], to_hw.InferSplitLayer(), "split layers")

    # Elementwise operations
    model = apply_if_relevant(model, ["Where"], to_hw.InferWhereLayer(), "where selection")
    model = apply_if_relevant(
        model, ["Relu"], to_hw.InferReLUAsElementwiseMax(), "ReLU as elementwise max"
    )

    # Upsampling and resizing
    model = apply_if_relevant(
        model, ["Upsample", "Resize"], to_hw.InferUpsample(), "upsample layers"
    )

    # Global pooling
    model = apply_if_relevant(
        model, ["GlobalAveragePool"], to_hw.InferGlobalAccPoolLayer(), "global pooling"
    )

    # Gather-derived layers. SelectToken must run first because scalar Gather
    # removes the selected axis, whereas the generic Crop keeps it.
    model = apply_if_relevant(
        model, ["Gather"], to_hw.InferSelectTokenLayer(), "token selection layers"
    )
    model = apply_if_relevant(model, ["Gather"], to_hw.InferCrop(), "crop layers")
    model = apply_if_relevant(model, ["Crop"], to_hw.MergeConsecutiveCrops(), "consecutive crops")
    model = apply_if_relevant(model, ["Gather"], to_hw.InferLookupLayer(), "lookup layers")

    # Activation functions
    model = apply_if_relevant(model, ["Softmax"], to_hw.InferHWSoftmax(), "softmax layers")

    # Normalization layers
    model = apply_if_relevant(
        model, ["LayerNormalization"], to_hw.InferLayerNorm(), "layer normalization"
    )

    # Graph topology transformations (always check - not based on op_type)
    # DuplicateStreams: detects forks where tensors have multiple consumers
    log.info("Checking for graph forks (duplicate streams)...")
    model = model.transform(to_hw.InferDuplicateStreamsLayer())

    # Optimization: Absorb ElementwiseMul/Add into Requant
    # This should be run after all HW layers are inferred
    model = apply_if_relevant(
        model,
        ["Requant"],
        AbsorbElementwiseOpsIntoRequant(),
        "absorb elementwise ops into requant",
    )

    # Cleanup and post-processing transformations
    # Get rid of Transpose -> Transpose identity sequences
    model = model.transform(absorb.AbsorbConsecutiveTransposes())
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(InferDataLayouts())

    # Shuffle inference (should come after InferDataLayouts and handles Transpose+Reshape patterns)
    # InferShuffle skips first Transpose by default; override to convert all if disabled
    if cfg.infer_shuffle_skip_first:
        model = apply_if_relevant(
            model, ["Transpose"], to_hw.InferShuffle(), "shuffle/transpose layers"
        )
    else:
        model = apply_if_relevant(
            model,
            ["Transpose"],
            to_hw.InferShuffle(_filter=lambda *_: True),
            "shuffle/transpose layers",
        )

    # Shape operators left between hardware layers become wires. After
    # InferShuffle, which absorbs the Reshapes around a Transpose.
    model = apply_if_relevant(
        model,
        to_hw.InferStreamingReshape.SHAPE_OPS,
        to_hw.InferStreamingReshape(),
        "reshape layers",
    )

    # Validate that conversion succeeded: all layers must be fpgadataflow layers
    # or form a contiguous dataflow block. This runs here (rather than later) so a
    # failed conversion is reported clearly, before step_create_dataflow_partition
    # (which assumes a single clean dataflow block) fails less obviously.
    validation_result = model.analysis(validate_dataflow_conversion)
    log.info(validation_result["message"])
    if not validation_result["valid"]:
        raise AssertionError(validation_result["message"])

    return model


def _report_host_nodes(
    parent_model: ModelWrapper, sdp_node: NodeProto, cfg: DataflowBuildConfig
) -> None:
    """Tell the user which nodes stay outside the accelerator: the nodes of the parent
    model before (head) and after (tail) its dataflow partition, which the host has to
    execute around the accelerator (the generated driver runs the accelerator only).
    Logged as a warning and written to report/host_nodes.json."""
    nodes = list(parent_model.graph.node)
    at = nodes.index(sdp_node)
    host = {
        part: [{"name": n.name, "op_type": n.op_type} for n in sel]
        for part, sel in (("head", nodes[:at]), ("tail", nodes[at + 1 :]))
    }
    report_dir = cfg.output_dir + "/report"
    os.makedirs(report_dir, exist_ok=True)
    with open(report_dir + "/host_nodes.json", "w") as f:
        json.dump(host, f, indent=2)
    for part, where in (("head", "before"), ("tail", "after")):
        if host[part]:
            log.warning(
                "%d node(s) stay outside the accelerator and must run on the host %s it: %s",
                len(host[part]),
                where,
                ", ".join("%s (%s)" % (n["name"], n["op_type"]) for n in host[part]),
            )


def step_create_dataflow_partition(model: ModelWrapper, cfg: DataflowBuildConfig) -> ModelWrapper:
    """Separate consecutive groups of HWCustomOp nodes into StreamingDataflowPartition
    nodes, which point to a separate ONNX file. Dataflow accelerator synthesis
    can only be performed on those HWCustomOp sub-graphs."""

    parent_model = model.transform(
        CreateDataflowPartition(
            partition_model_dir=cfg.output_dir + "/intermediate_models/supported_op_partitions"
        )
    )
    sdp_nodes = parent_model.get_nodes_by_op_type("StreamingDataflowPartition")
    assert len(sdp_nodes) == 1, "Only a single StreamingDataflowPartition supported."
    _report_host_nodes(parent_model, sdp_nodes[0], cfg)
    sdp_node = sdp_nodes[0]
    sdp_node = getCustomOp(sdp_node)
    dataflow_model_filename = sdp_node.get_nodeattr("model")
    if cfg.save_intermediate_models:
        parent_model.save(cfg.output_dir + "/intermediate_models/dataflow_parent.onnx")
    model = ModelWrapper(dataflow_model_filename)

    # create a configuration json file that can be used to set the specialize layer config
    attrs = [
        "preferred_impl_style",
    ]
    extract_model_config_to_json(
        model,
        cfg.output_dir + "/template_specialize_layers_config.json",
        attrs,
        apply_to_subgraphs=True,
    )

    return model


def step_specialize_layers(model: ModelWrapper, cfg: DataflowBuildConfig) -> ModelWrapper:
    """Convert HW nodes to either an HLS or RTL variant of the node. HW nodes
    get converted either based on pre-determined rules (details can be found
    in `specialize_layers` source code) or the user provides a configuration file
    which contains the desired setting. If the user preference cannot be fulfilled,
    a warning will be printed and the implementation style will be set to a default."""

    if cfg.specialize_layers_config_file is not None:
        model = model.transform(GiveUniqueNodeNames())
        model = model.transform(
            ApplyConfig(cfg.specialize_layers_config_file, apply_to_subgraphs=True)
        )
    fabric_max_bits = 16 if cfg.fabric_dotp_max_bits is None else cfg.fabric_dotp_max_bits
    model = model.transform(SpecializeLayers(cfg._resolve_fpga_part(), fabric_max_bits))
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(InferShapes())
    model = model.transform(InferDataTypes())
    return model


def step_transpose_decomposition(model: ModelWrapper, cfg: DataflowBuildConfig) -> ModelWrapper:
    """Decomposes a Shuffle into a chain of InnerShuffle and OuterShuffles that
    can be specialised into hardware operators.
    This should be executed after the folding has been configured.
    """
    # check if model contains a Shuffle node
    has_shuffle = True if model.get_nodes_by_op_type("Shuffle") else False
    loop_nodes = model.get_nodes_by_op_type("FINNLoop")
    for node in loop_nodes:
        node_inst = getCustomOp(node)
        loop_model = node_inst.get_nodeattr("body")
        has_shuffle = True if loop_model.get_nodes_by_op_type("Shuffle") else False

    if has_shuffle:
        model = model.transform(ShuffleDecomposition(), apply_to_subgraphs=True)
        model = model.transform(InferInnerOuterShuffles(), apply_to_subgraphs=True)
        model = model.transform(SpecializeLayers(cfg._resolve_fpga_part()), apply_to_subgraphs=True)
        model = model.transform(InferShapes(), apply_to_subgraphs=True)
        model = model.transform(InferDataTypes(), apply_to_subgraphs=True)
        model = model.transform(GiveUniqueNodeNames())
        loop_nodes = model.get_nodes_by_op_type("FINNLoop")
        for node in loop_nodes:
            node_inst = getCustomOp(node)
            loop_model = node_inst.get_nodeattr("body")
            loop_model = loop_model.transform(GiveUniqueNodeNames(prefix=node.name + "_"))
            node_inst.set_nodeattr("body", loop_model.graph)
    else:
        log.info("Model doesn't contain any Shuffle nodes, skipping step_transpose_decomposition.")
    return model


def step_target_fps_parallelization(model: ModelWrapper, cfg: DataflowBuildConfig) -> ModelWrapper:
    """If target_fps was specified, use the SetFolding transformation to determine
    parallelization attributes. The auto-generated config will be saved under
    auto_folding_config.json under the outputs, which can serve as a basis for
    customizing the folding factors further."""

    target_cycles_per_frame = cfg._resolve_cycles_per_frame()
    if target_cycles_per_frame is not None:
        model = model.transform(
            SetFolding(
                target_cycles_per_frame,
                mvau_wwidth_max=cfg.mvau_wwidth_max,
                two_pass_relaxation=cfg.folding_two_pass_relaxation,
            ),
            apply_to_subgraphs=True,
        )
        model = model.transform(GiveUniqueNodeNames())
        loop_nodes = model.get_nodes_by_op_type("FINNLoop")
        for node in loop_nodes:
            node_inst = getCustomOp(node)
            loop_model = node_inst.get_nodeattr("body")
            loop_model = loop_model.transform(GiveUniqueNodeNames(prefix=node.name + "_"))
            node_inst.set_nodeattr("body", loop_model.graph)
        # extract the suggested configuration and save it as json
        hw_attrs = [
            "PE",
            "SIMD",
            "TH",
            "Lanes",
            "cycleBudget",
            "ram_style",
            "resType",
            "mem_mode",
            "runtime_writeable_weights",
            "depth_trigger_uram",
            "depth_trigger_bram",
        ]
        extract_model_config_to_json(
            model,
            cfg.output_dir + "/auto_folding_config.json",
            hw_attrs,
            apply_to_subgraphs=True,
        )

    else:
        log.info("No target_fps provided, skipping step_target_fps_parallelization.")

    return model


def check_shell_clk2x_support(model: ModelWrapper, cfg: DataflowBuildConfig) -> None:
    """Fail early if a bitfile is requested from a shell flow that cannot provide
    the phase-aligned ap_clk2x of double-pumped nodes. Runs before any hardware
    generation.

    With the internal clock generator (clk2x_source GENERATOR), the Zynq and the
    Vitis flows support double-pumped kernels; Vitis needs an integer kernel
    frequency in MHz. With an ap_clk2x input (EXTERNAL), only Vitis does, mapping
    it to platform clocks (vitis_clk2x_clock_ids). The Versal golden-reference
    shell and SLASH support none."""
    if DataflowOutputType.BITFILE not in cfg.generate_outputs:
        return
    shell_flow_type = cfg._resolve_shell_flow_type()
    if shell_flow_type == ShellFlowType.VIVADO_VERSAL:
        check_versal_shell_clk2x(model, cfg.board)
        return
    if shell_flow_type == ShellFlowType.SLASH_ALVEO:
        check_no_clk2x(model, "slash-vrt")
        return
    clk2x_nodes = find_clk2x_nodes(model)
    if not clk2x_nodes:
        return
    pumped = "These nodes need ap_clk2x (pumpedCompute/pumpedMemory): %s." % ", ".join(clk2x_nodes)
    clk2x_gen = cfg._resolve_clk2x_gen(shell_kernel=True)
    clock_ids = cfg.vitis_clk2x_clock_ids
    if shell_flow_type == ShellFlowType.VITIS_ALVEO and clock_ids is not None:
        if clk2x_gen:
            log.warning(
                "vitis_clk2x_clock_ids is ignored: the kernels derive ap_clk2x by the "
                "internal clock generator (set clk2x_source EXTERNAL to use platform clocks)."
            )
        elif (
            len(clock_ids) != 2
            or not all(isinstance(i, int) and i >= 0 for i in clock_ids)
            or clock_ids[0] == clock_ids[1]
        ):
            raise Exception(
                "vitis_clk2x_clock_ids must be two distinct platform clock ids "
                "[id_ap_clk, id_ap_clk2x], got %s. %s" % (clock_ids, pumped)
            )
    if clk2x_gen:
        f_mhz = 1000.0 / cfg.synth_clk_period_ns
        if shell_flow_type == ShellFlowType.VITIS_ALVEO and abs(f_mhz - round(f_mhz)) > 0.01:
            raise Exception(
                "The vitis-xrt flow links at an integer kernel frequency in MHz, but the "
                "internal ap_clk2x generators would be configured for %.3f MHz (from "
                "synth_clk_period_ns). %s" % (f_mhz, pumped)
            )
    elif shell_flow_type == ShellFlowType.VIVADO_ZYNQ:
        raise Exception(
            "The Zynq shell provides no ap_clk2x: use clk2x_source GENERATOR. %s" % pumped
        )
    elif shell_flow_type == ShellFlowType.VITIS_ALVEO and cfg.vitis_clk2x_clock_ids is None:
        raise Exception(
            "Kernels with an ap_clk2x input (clk2x_source EXTERNAL) need the ids of two "
            "phase-aligned platform clocks in vitis_clk2x_clock_ids. %s" % pumped
        )


def step_apply_folding_config(model: ModelWrapper, cfg: DataflowBuildConfig) -> ModelWrapper:
    """Apply the folding configuration file onto the model to set folding (parallelization)
    and other attributes, if config file is specified."""

    model = model.transform(GiveUniqueNodeNames())
    loop_nodes = model.get_nodes_by_op_type("FINNLoop")
    for node in loop_nodes:
        node_inst = getCustomOp(node)
        loop_model = node_inst.get_nodeattr("body")
        loop_model = loop_model.transform(GiveUniqueNodeNames(prefix=node.name + "_"))
        node_inst.set_nodeattr("body", loop_model.graph)
    if cfg.folding_config_file is not None:
        model = model.transform(ApplyConfig(cfg.folding_config_file, apply_to_subgraphs=True))
    else:
        log.info("No folding config json provided, skipping step_apply_folding_config.")
    # the folding config is where clock pumping is usually switched on
    check_shell_clk2x_support(model, cfg)

    return model


def step_generate_estimate_reports(model: ModelWrapper, cfg: DataflowBuildConfig) -> ModelWrapper:
    "Generate per-layer resource and cycle estimates using analytical models."

    if DataflowOutputType.ESTIMATE_REPORTS in cfg.generate_outputs:
        report_dir = cfg.output_dir + "/report"
        os.makedirs(report_dir, exist_ok=True)
        ops_and_params = model.analysis(op_and_param_counts)
        with open(report_dir + "/op_and_param_counts.json", "w") as f:
            json.dump(ops_and_params, f, indent=2)
        estimate_layer_cycles = model.analysis(exp_cycles_per_layer)
        with open(report_dir + "/estimate_layer_cycles.json", "w") as f:
            json.dump(estimate_layer_cycles, f, indent=2)
        estimate_layer_resources = model.analysis(
            partial(res_estimation, fpgapart=cfg._resolve_fpga_part())
        )
        estimate_layer_resources["total"] = aggregate_dict_keys(estimate_layer_resources)
        with open(report_dir + "/estimate_layer_resources.json", "w") as f:
            json.dump(estimate_layer_resources, f, indent=2)
        estimate_layer_resources_complete = model.analysis(
            partial(res_estimation_complete, fpgapart=cfg._resolve_fpga_part())
        )
        with open(report_dir + "/estimate_layer_config_alternatives.json", "w") as f:
            json.dump(estimate_layer_resources_complete, f, indent=2)

        # generate reports for MLO nodes
        loop_nodes = model.get_nodes_by_op_type("FINNLoop")
        for node in loop_nodes:
            node_inst = getCustomOp(node)
            loop_model = node_inst.get_nodeattr("body")
            ops_and_params = loop_model.analysis(op_and_param_counts)
            with open(report_dir + f"/op_and_param_counts_{node.name}.json", "w") as f:
                json.dump(ops_and_params, f, indent=2)
            estimate_layer_cycles = loop_model.analysis(exp_cycles_per_layer)
            with open(report_dir + f"/estimate_layer_cycles_{node.name}.json", "w") as f:
                json.dump(estimate_layer_cycles, f, indent=2)
            estimate_layer_resources = loop_model.analysis(
                partial(res_estimation, fpgapart=cfg._resolve_fpga_part())
            )
            estimate_layer_resources["total"] = aggregate_dict_keys(estimate_layer_resources)
            with open(report_dir + f"/estimate_layer_resources_{node.name}.json", "w") as f:
                json.dump(estimate_layer_resources, f, indent=2)
            estimate_layer_resources_complete = loop_model.analysis(
                partial(res_estimation_complete, fpgapart=cfg._resolve_fpga_part())
            )
            with open(
                report_dir + f"/estimate_layer_config_alternatives_{node.name}.json", "w"
            ) as f:
                json.dump(estimate_layer_resources_complete, f, indent=2)

        # need to call AnnotateCycles before dataflow_performance
        model = model.transform(AnnotateCycles())
        if is_mlo(model):
            # throughput: each loop takes L * body max_cycles per frame, assuming the
            # loop controller keeps the body fully busy (an upper bound); latency:
            # each FINNLoop's serial-iteration cycles_estimate
            estimate_network_performance = model.analysis(mlo_dataflow_performance)
            estimate_network_performance[
                "performance_interpretation"
            ] = "upper_bound_body_fully_busy"
        else:
            estimate_network_performance = model.analysis(dataflow_performance)
        # add some more metrics to estimated performance
        n_clock_cycles_per_sec = (10**9) / cfg.synth_clk_period_ns
        est_fps = n_clock_cycles_per_sec / estimate_network_performance["max_cycles"]
        estimate_network_performance["estimated_throughput_fps"] = est_fps
        est_latency_ns = (
            estimate_network_performance["critical_path_cycles"] * cfg.synth_clk_period_ns
        )
        estimate_network_performance["estimated_latency_ns"] = est_latency_ns
        with open(report_dir + "/estimate_network_performance.json", "w") as f:
            json.dump(estimate_network_performance, f, indent=2)
    else:
        log.info(
            """DataflowOutputType.ESTIMATE_REPORTS not in requested outputs,
            skipping step_generate_estimate_reports."""
        )
    return model


def step_minimize_bit_width_datatype_only(
    model: ModelWrapper, cfg: DataflowBuildConfig
) -> ModelWrapper:
    """First pass: datatype-based bit width minimization before specialization.

    Always runs (ignores cfg.minimize_bit_width) because specialization needs
    realistic bit widths for correct RTL/HLS decisions. Uses worst-case datatype
    bounds, not actual values. See also: step_minimize_bit_width (second pass).
    """
    model = model.transform(MinimizeWeightBitWidth(datatype_only=True), apply_to_subgraphs=True)
    model = model.transform(MinimizeAccumulatorWidth(datatype_only=True), apply_to_subgraphs=True)
    model = model.transform(InferDataTypes(), apply_to_subgraphs=True)
    return model


def step_minimize_bit_width(model: ModelWrapper, cfg: DataflowBuildConfig) -> ModelWrapper:
    """Second pass: bit width minimization after folding decisions.

    Uses value-based minimization where safe, datatype-based otherwise (e.g.,
    runtime_writeable_weights). Runs RoundAndClipThresholds and verification.
    See also: step_minimize_bit_width_datatype_only (first pass).
    """
    if cfg.minimize_bit_width:
        model = model.transform(MinimizeWeightBitWidth(), apply_to_subgraphs=True)
        model = model.transform(MinimizeAccumulatorWidth(), apply_to_subgraphs=True)
        # make sure the changed datatypes are propagated through the network
        model = model.transform(InferDataTypes(), apply_to_subgraphs=True)
    else:
        log.info("minimize_bit_width set to False, only run RoundAndClipThresholds.")

    # Always run RoundAndClipThresholds after accumulator widths are determined
    model = model.transform(RoundAndClipThresholds(), apply_to_subgraphs=True)
    model = model.transform(InferDataTypes(), apply_to_subgraphs=True)
    # Run MinimizeWeightBitWidth again to minimize threshold datatypes after rounding/clipping
    if cfg.minimize_bit_width:
        model = model.transform(MinimizeWeightBitWidth(), apply_to_subgraphs=True)
        model = model.transform(InferDataTypes(), apply_to_subgraphs=True)

    if VerificationStepType.FOLDED_HLS_CPPSIM in cfg._resolve_verification_steps():
        # prepare cppsim
        model = model.transform(PrepareCppSim(), apply_to_subgraphs=True)
        model = model.transform(CompileCppSim(), apply_to_subgraphs=True)
        model = model.transform(SetExecMode("cppsim"), apply_to_subgraphs=True)
        # Set iteration context path on FINNLoop nodes if verify_save_full_context is enabled
        if cfg.verify_save_full_context:
            verify_out_dir = cfg.output_dir + "/verification_output"
            os.makedirs(verify_out_dir, exist_ok=True)
            for loop_node in model.get_nodes_by_op_type("FINNLoop"):
                loop_inst = getCustomOp(loop_node)
                ctx_path = os.path.join(
                    verify_out_dir, f"iteration_context_{loop_node.name}_folded_hls_cppsim.npz"
                )
                loop_inst.set_nodeattr("iteration_context_path", ctx_path)
        verify_step(model, cfg, "folded_hls_cppsim", need_parent=True)
        # Clear iteration_context_path after verification
        if cfg.verify_save_full_context:
            for loop_node in model.get_nodes_by_op_type("FINNLoop"):
                loop_inst = getCustomOp(loop_node)
                loop_inst.set_nodeattr("iteration_context_path", "")

    return model


def step_hw_codegen(model: ModelWrapper, cfg: DataflowBuildConfig) -> ModelWrapper:
    """Generate Vitis HLS code to prepare HLSBackend nodes for IP generation.
    And fills RTL templates for RTLBackend nodes."""
    check_shell_clk2x_support(model, cfg)
    model = model.transform(GiveUniqueNodeNames())
    # The memstreams run on the synthesis clock (or its pumped double).
    model = model.transform(
        ResolveMemHighPerformance(cfg.synth_clk_period_ns, cfg.mem_high_performance),
        apply_to_subgraphs=True,
    )
    model = model.transform(
        PrepareIP(cfg._resolve_fpga_part(), cfg._resolve_hls_clk_period()),
        apply_to_subgraphs=True,
        use_preorder_traversal=False,
    )
    return model


def step_hw_ipgen(model: ModelWrapper, cfg: DataflowBuildConfig) -> ModelWrapper:
    """Run Vitis HLS synthesis on generated code for HLSBackend nodes,
    in order to generate IP blocks. For RTL nodes this step does not do anything."""
    model = model.transform(HLSSynthIP(cfg._resolve_fpga_part()))
    model = model.transform(ReplaceVerilogRelPaths())
    report_dir = cfg.output_dir + "/report"
    os.makedirs(report_dir, exist_ok=True)
    estimate_layer_resources_hls = model.analysis(hls_synth_res_estimation)
    with open(report_dir + "/estimate_layer_resources_hls.json", "w") as f:
        json.dump(estimate_layer_resources_hls, f, indent=2)
    loop_nodes = model.get_nodes_by_op_type("FINNLoop")
    for node in loop_nodes:
        node_inst = getCustomOp(node)
        loop_model = node_inst.get_nodeattr("body")
        estimate_layer_resources_hls = loop_model.analysis(hls_synth_res_estimation)
        with open(report_dir + f"/estimate_layer_resources_hls_{node.name}.json", "w") as f:
            json.dump(estimate_layer_resources_hls, f, indent=2)

    if VerificationStepType.NODE_BY_NODE_RTLSIM in cfg._resolve_verification_steps():
        # Check for HLS+RTL DSP conflict - only skip for MLO models
        # (unrolled graphs work fine for node-by-node rtlsim)
        skip_verification = False
        if is_mlo(model):
            verify_out_dir = cfg.output_dir + "/verification_output"
            os.makedirs(verify_out_dir, exist_ok=True)
            skip_verification = warn_hls_rtl_dsp_conflict(
                model, "node_by_node_rtlsim", verify_out_dir
            )
            if skip_verification:
                log.info(
                    "NOTE: This model contains a FINNLoop which is treated as a closed IP "
                    "during node-by-node rtlsim. The conflicting ops are inside the loop "
                    "body and cannot be simulated individually."
                )

        if not skip_verification:
            if cfg.verify_save_rtlsim_waveforms:
                verify_out_dir = cfg.output_dir + "/verification_output"
                waveform_dir = verify_out_dir + "/node_by_node_rtlsim_waveforms"
                os.makedirs(waveform_dir, exist_ok=True)
                abspath = os.path.abspath(waveform_dir)
                # Set rtlsim_trace on each node BEFORE PrepareRTLSim so compilation uses debug=True
                for node in model.graph.node:
                    node_inst = getCustomOp(node)
                    node_inst.set_nodeattr("rtlsim_trace", f"{abspath}/{node.name}_rtlsim.wdb")
            model = model.transform(PrepareRTLSim(behav=cfg.verify_rtlsim_behavioral))
            model = model.transform(SetExecMode("rtlsim"))
            verify_step(model, cfg, "node_by_node_rtlsim", need_parent=True)
            # Clear rtlsim_trace attributes to prevent later simulations from
            # accidentally writing waveform files
            if cfg.verify_save_rtlsim_waveforms:
                for node in model.graph.node:
                    node_inst = getCustomOp(node)
                    node_inst.set_nodeattr("rtlsim_trace", "")
    return model


def step_set_fifo_depths(model: ModelWrapper, cfg: DataflowBuildConfig) -> ModelWrapper:
    """
    Depending on the auto_fifo_depths setting, do one of the following:
    * if auto_fifo_depths=True:  Run the appropriate auto-sizing transformation
    to attempt to determine the FIFO sizes that provide full throughput.
    May take a long time.
    * if auto_fifo_depths=False:  Assume the folding config file contains FIFO
    sizes as well. Runs the `InsertFIFO` transformation, then
    `ApplyConfig(cfg.folding_config_file)`, and finally `RemoveShallowFIFOs`.
    Coherency with config file node naming is ensured by calling
    `GiveUniqueNodeNames`.
    """

    if cfg.auto_fifo_depths:
        strategy = cfg._resolve_auto_fifo_strategy()
        # the two heuristic strategies differ only in where the token access
        # vectors come from
        tav_strategy = "tree_model" if strategy == "heuristic_analytical" else "rtlsim"

        if strategy in ("heuristic_analytical", "heuristic_rtlsim"):
            # Heuristic FIFO sizing from per-node token access vectors. The two
            # strategies share everything below and differ only in tav_strategy,
            # i.e. whether a node's schedule comes from its tree model or rtlsim.
            model = model.transform(InsertDWC())
            model = model.transform(SpecializeLayers(cfg._resolve_fpga_part()))
            model = model.transform(GiveUniqueNodeNames())
            model = model.transform(AnnotateCycles())

            # heuristic_analytical takes each node's schedule from its tree
            # model, so only the nodes without one need IP generated for rtlsim.
            # An estimate-only build has to run without Vivado: it leaves those
            # nodes uncharacterized instead (the sizer treats them as transparent).
            only_jit_nodes_without_tree = tav_strategy == "tree_model"
            only_estimates = all(
                out == DataflowOutputType.ESTIMATE_REPORTS for out in cfg.generate_outputs
            )
            rtlsim_fallback = not (only_estimates and tav_strategy == "tree_model")

            # the characterization simulations write their waveforms only if
            # the trace is set before JustInTimeSynthesize compiles them
            traced = []
            if cfg.fifosim_save_waveform and rtlsim_fallback:
                report_dir = os.path.abspath(cfg.output_dir + "/report")
                os.makedirs(report_dir, exist_ok=True)
                traced = [
                    n
                    for n in model.graph.node
                    if needs_rtlsim_characterization(n, only_jit_nodes_without_tree)
                ]
                for node in traced:
                    getCustomOp(node).set_nodeattr(
                        "rtlsim_trace", f"{report_dir}/{node.name}_fifosim_trace.wdb"
                    )

            # a FINNLoop has no tree model, so it is always among the nodes
            # characterized with rtlsim here (with the MLO prehook, see
            # FINNLoop.derive_token_access_vectors)
            if rtlsim_fallback:
                model = model.transform(
                    JustInTimeSynthesize(
                        cfg._resolve_fpga_part(),
                        cfg._resolve_hls_clk_period(),
                        only_jit_nodes_without_tree,
                    )
                )
            model = model.transform(
                DeriveTokenAccessVectors(tav_strategy, rtlsim_fallback=rtlsim_fallback)
            )
            # later simulations must not overwrite the characterization waveforms
            for node in traced:
                getCustomOp(node).set_nodeattr("rtlsim_trace", "")
            if not rtlsim_fallback:
                unsized = [
                    n.name
                    for n in model.graph.node
                    if needs_rtlsim_characterization(n)
                    and getCustomOp(n).get_nodeattr("io_chrc_in") == ""
                ]
                if unsized:
                    log.warning(
                        "Estimate-only build: no tree model for %s, so their FIFOs are "
                        "sized without their token access vectors. A full build "
                        "characterizes them with rtlsim." % ", ".join(unsized)
                    )

            period = int(
                model.analysis(partial(dataflow_performance, use_characterized=True))["max_cycles"]
            )
            model = model.transform(DeriveFIFOSizes(period=period))

            model = model.transform(
                InsertFIFO(
                    create_shallow_fifos=True,
                )
            )

            cleanup_characterization(model)
            model = model.transform(SpecializeLayers(cfg._resolve_fpga_part()))
            model = model.transform(GiveUniqueNodeNames())
            model = model.transform(GiveReadableTensorNames())

        elif strategy == "largefifo_rtlsim":
            # InsertAndSetFIFODepths cannot simulate a FINNLoop in its stitched
            # design and would return the graph untouched; the config check
            # reports this before the build starts
            if is_mlo(model):
                raise ValueError(
                    "auto_fifo_strategy 'largefifo_rtlsim' cannot size the FIFOs around a "
                    "FINNLoop; use 'heuristic_rtlsim' or 'heuristic_analytical' for MLO models"
                )
            if cfg.fifosim_save_waveform:
                report_dir = cfg.output_dir + "/report"
                os.makedirs(report_dir, exist_ok=True)
                model.set_metadata_prop(
                    "rtlsim_trace", os.path.abspath(report_dir) + "/fifosim_trace.wdb"
                )
            model = model.transform(
                InsertAndSetFIFODepths(
                    cfg._resolve_fpga_part(),
                    cfg._resolve_hls_clk_period(),
                    fifosim_input_throttle=cfg.fifosim_input_throttle,
                    cfg_n_inferences=_fifosim_n_inferences(cfg),
                    debug_log_dir=(_fifo_debug_live_dir(cfg) if cfg.debug_fifo else None),
                    fifo_log_verbose=_fifo_log_settings(cfg)[0],
                    fifo_log_flush_cycles=_fifo_log_settings(cfg)[1],
                )
            )
            snapshot_fifo_logs(cfg, "fifo_sizing")
            model = model.transform(GiveUniqueNodeNames())
            model = model.transform(GiveReadableTensorNames())
            # InsertAndSetFIFODepths internally removes any shallow FIFOs
            # so no need to call RemoveShallowFIFOs here
        else:
            raise ValueError("Unsupported auto_fifo_strategy: %s" % strategy)
    else:
        log.info("auto_fifo_depths is set to False, assume folding cfg json contains FIFO sizes.")
        # assume folding cfg json contains FIFO sizes too
        # insert DWCs, FIFOs and run ApplyConfig once more
        model = model.transform(InsertDWC())
        # need to make sure all FIFOs are created so that their depth can be
        # set by ApplyConfig, so create_shallow_fifos=True
        model = model.transform(InsertFIFO(create_shallow_fifos=True))
        model = model.transform(SpecializeLayers(cfg._resolve_fpga_part()))
        model = model.transform(GiveUniqueNodeNames())
        model = model.transform(GiveReadableTensorNames())
        if cfg.folding_config_file is not None:
            # the config may carry FIFO depths for FINNLoop bodies as well, as
            # written to final_hw_config.json with apply_to_subgraphs=True
            model = model.transform(ApplyConfig(cfg.folding_config_file, apply_to_subgraphs=True))

    # extract the final configuration and save it as json
    hw_attrs = [
        "PE",
        "SIMD",
        "TH",
        "Lanes",
        "cycleBudget",
        "ram_style",
        "depth",
        "resType",
        "mem_mode",
        "runtime_writeable_weights",
        "inFIFODepths",
        "outFIFODepths",
        "depth_trigger_uram",
        "depth_trigger_bram",
    ]

    # also folds decomposed Shuffles inside FINNLoop bodies back into their
    # original node; without any Shuffle it is a plain extraction
    extract_model_config_consolidate_shuffles(
        model, cfg.output_dir + "/final_hw_config.json", hw_attrs, apply_to_subgraphs=True
    )

    # perform shallow FIFO removal only after the final config json file has been
    # written. otherwise, since this transform removes FIFOs, we get name mismatch
    # problems when trying to reuse the final config.
    model = model.transform(RemoveShallowFIFOs())

    # NOTE: the FIFOs and DWCs created above are not code-generated or
    # synthesized here. phase_build_hardware owns that: step_hw_codegen runs
    # PrepareIP and step_hw_ipgen runs HLSSynthIP, both after this step for
    # either placement of it (phase_optimize_hardware for plain models,
    # phase_build_hardware for MLO ones). An explicit cfg.steps list that places
    # this step after step_hw_ipgen has to list those two steps again after it.

    # Make sure every surviving top-level FIFO has a gauge log path.
    model = _attach_fifo_debug_logs(model, cfg)
    return model


def step_create_stitched_ip(model: ModelWrapper, cfg: DataflowBuildConfig) -> ModelWrapper:
    """Create stitched IP for a graph after all HLS IP blocks have been generated.
    Depends on the DataflowOutputType.STITCHED_IP output product."""

    if DataflowOutputType.STITCHED_IP in cfg.generate_outputs:
        stitched_ip_dir = cfg.output_dir + "/stitched_ip"
        # If OOC_SYNTH is also requested, run P&R to extract metrics
        run_pnr = DataflowOutputType.OOC_SYNTH in cfg.generate_outputs
        model = model.transform(
            CreateStitchedIP(
                cfg._resolve_fpga_part(),
                cfg.synth_clk_period_ns,
                run_synth=cfg.stitched_ip_gen_dcp or run_pnr,
                run_pnr=run_pnr,
                signature=cfg.signature,
                clk2x_gen=cfg._resolve_clk2x_gen(shell_kernel=False),
            )
        )
        # If P&R was run, parse the OOC results and store in model metadata + write report
        if run_pnr:
            vivado_stitch_proj = model.get_metadata_prop("vivado_stitch_proj")
            ooc_res_dict = parse_ooc_synth_results(vivado_stitch_proj)
            if ooc_res_dict is not None:
                # Call AnnotateCycles before dataflow_performance !
                model = model.transform(AnnotateCycles())
                # Calculate estimated throughput from fmax and cycle analysis
                estimate_network_performance = model.analysis(dataflow_performance)
                max_cycles = estimate_network_performance["max_cycles"]
                n_clock_cycles_per_sec = float(ooc_res_dict["fmax_mhz"]) * (10**6)
                if max_cycles > 0:
                    ooc_res_dict["estimated_throughput_fps"] = n_clock_cycles_per_sec / max_cycles
                else:
                    log.warning(
                        "No cycle estimates available, skipping throughput estimation in "
                        "OOC synthesis report."
                    )

                model.set_metadata_prop("res_total_ooc_synth", str(ooc_res_dict))
                # Write results to report directory
                report_dir = cfg.output_dir + "/report"
                os.makedirs(report_dir, exist_ok=True)
                with open(report_dir + "/ooc_synth_and_timing.json", "w") as f:
                    json.dump(ooc_res_dict, f, indent=2)

        # TODO copy all ip sources into output dir? as zip?
        shutil.copytree(
            model.get_metadata_prop("vivado_stitch_proj"), stitched_ip_dir, dirs_exist_ok=True
        )
        log.info("Vivado stitched IP written into " + stitched_ip_dir)

    else:
        log.info(
            """DataflowOutputType.STITCHED_IP not in requested outputs,
            skipping step_create_stitched_ip."""
        )
    if VerificationStepType.STITCHED_IP_RTLSIM in cfg._resolve_verification_steps():
        # Check for HLS+RTL DSP conflict before rtlsim
        # (affects both MLO and unrolled graphs for stitched IP rtlsim)
        verify_out_dir = cfg.output_dir + "/verification_output"
        os.makedirs(verify_out_dir, exist_ok=True)
        if not warn_hls_rtl_dsp_conflict(model, "stitched_ip_rtlsim", verify_out_dir):
            # No conflict - proceed with verification
            # prepare ip-stitched rtlsim
            verify_model = deepcopy(model)
            verify_model = prepare_for_stitched_ip_rtlsim(verify_model, cfg)
            # use critical path estimate to set rtlsim liveness threshold
            # (very conservative)
            verify_model = verify_model.transform(AnnotateCycles())
            estimate_network_performance = verify_model.analysis(dataflow_performance)
            stitched_liveness_estimate = int(
                estimate_network_performance["critical_path_cycles"] * 1.1 + 50
            )
            verify_model.set_metadata_prop(
                "rtlsim_liveness_estimate", str(stitched_liveness_estimate)
            )
            if cfg.verify_save_rtlsim_waveforms:
                verify_out_dir = cfg.output_dir + "/verification_output"
                waveform_dir = verify_out_dir + "/stitched_ip_rtlsim_waveforms"
                os.makedirs(waveform_dir, exist_ok=True)
                abspath = os.path.abspath(waveform_dir)
                verify_model.set_metadata_prop("rtlsim_trace", abspath + "/verify_rtlsim.wdb")
            if cfg.verify_rtlsim_behavioral:
                verify_model.set_metadata_prop("rtlsim_behavioral", "1")
            if is_mlo(model) and cfg.mlo_parallel_rtlsim:
                # every loop iteration and boundary region simulated on its own
                run_parallel_mlo_rtlsim(verify_model, cfg)
            else:
                # MLO and non-MLO both route through the parent (need_parent=True); the
                # stitched child self-derives its FINNLoop memory-init pre-hook.
                verify_step(
                    verify_model,
                    cfg,
                    "stitched_ip_rtlsim",
                    need_parent=True,
                    batched=cfg.verify_batch_size is not None,
                )
            # loop bodies first, the main snapshot takes whatever is left
            for loop_node in verify_model.get_nodes_by_op_type("FINNLoop"):
                snapshot_fifo_logs(cfg, "stitched_ip_rtlsim", loop_context=loop_node.name)
            snapshot_fifo_logs(cfg, "stitched_ip_rtlsim")
    return model


def step_export_portable_rtl(model: ModelWrapper, cfg: DataflowBuildConfig) -> ModelWrapper:
    """Export a self-contained, portable RTL project.

    If STITCHED_IP was not requested, this step will run CreateStitchedIP
    internally (without synthesis) to generate the wrapper and file lists
    needed for the portable export.

    The export contains:
    - All Verilog/SystemVerilog source files with relative paths
    - All .dat memory initialization files
    - A filelist.f for simulator tools (QuestaSim, ModelSim)
    - A sources.tcl for Vivado non-IPI projects
    """

    if DataflowOutputType.PORTABLE_RTL in cfg.generate_outputs:
        # If stitched IP wasn't created yet, run CreateStitchedIP to generate
        # the wrapper and file lists (without synthesis)
        vivado_stitch_proj = model.get_metadata_prop("vivado_stitch_proj")
        if not vivado_stitch_proj:
            log.info("Creating stitched IP for portable RTL export (synthesis disabled)...")
            model = model.transform(
                CreateStitchedIP(
                    cfg._resolve_fpga_part(),
                    cfg.synth_clk_period_ns,
                    run_synth=False,
                    run_pnr=False,
                    signature=cfg.signature,
                    clk2x_gen=cfg._resolve_clk2x_gen(shell_kernel=False),
                )
            )

        export_dir = cfg.output_dir + "/portable_rtl"
        model = model.transform(ExportPortableRTL(export_dir))
        log.info("Portable RTL export written to " + export_dir)
    else:
        log.info(
            """DataflowOutputType.PORTABLE_RTL not in requested outputs,
            skipping step_export_portable_rtl."""
        )

    return model


def step_measure_rtlsim_performance(model: ModelWrapper, cfg: DataflowBuildConfig) -> ModelWrapper:
    """Measure performance + latency of stitched-IP model in rtlsim (xsi).
    Depends on the DataflowOutputType.STITCHED_IP output product.

    MLO models are measured in parts, the loop bodies and the regions outside the
    loops, and composed into an upper bound (see finn.util.mlo_performance).
    """

    if DataflowOutputType.RTLSIM_PERFORMANCE not in cfg.generate_outputs:
        log.info(
            """DataflowOutputType.RTLSIM_PERFORMANCE not in requested outputs,
            skipping step_measure_rtlsim_performance."""
        )
        return model

    assert DataflowOutputType.STITCHED_IP in cfg.generate_outputs, "rtlsim_perf needs stitched IP"
    report_dir = cfg.output_dir + "/report"
    os.makedirs(report_dir, exist_ok=True)
    assert cfg.rtlsim_batch_size is not None, "rtlsim_batch_size must be set"
    rtlsim_bs = int(cfg.rtlsim_batch_size)
    orig_rtlsim_trace_depth = get_rtlsim_trace_depth()
    assert rtlsim_bs > 0, "rtlsim batch size must be >0"
    if cfg.verify_save_rtlsim_waveforms:
        # set depth to 3 for layer-by-layer visibility
        os.environ["RTLSIM_TRACE_DEPTH"] = "3"
        model.set_metadata_prop(
            "rtlsim_trace",
            "%s/rtlsim_perf_batch_%d.wdb" % (os.path.abspath(report_dir), rtlsim_bs),
        )
    # use the critical_path_cycles estimate to set the timeout limit for sim
    model = model.transform(AnnotateCycles())
    perf = model.analysis(dataflow_performance)
    latency = perf["critical_path_cycles"]
    max_iters = latency * 1.1 + 50
    if is_mlo(model):
        rtlsim_perf_dict = measure_mlo_rtlsim_performance(model, cfg, rtlsim_bs)
    else:
        # Use behav=False for performance measurement to use real RTL components
        # instead of behavioral models (FINN_SIMULATION affects FIFOs, MVU, LayerNorm,
        # and RTL elementwise ops)
        rtlsim_perf_dict = xsi_fifosim(model, rtlsim_bs, max_iters=max_iters, behav=False)
        # keep keys consistent between the Python and C++-styles
        rtlsim_perf_dict = {
            key: val for key, val in rtlsim_perf_dict.items() if "max_count" not in key
        }
        rtlsim_perf_dict = annotate_rtlsim_performance(
            rtlsim_perf_dict, rtlsim_bs, cfg.synth_clk_period_ns
        )

    with open(report_dir + "/rtlsim_performance.json", "w") as f:
        json.dump(rtlsim_perf_dict, f, indent=2)
    if cfg.verify_save_rtlsim_waveforms:
        # restore original trace depth
        os.environ["RTLSIM_TRACE_DEPTH"] = str(orig_rtlsim_trace_depth)

    return model


def step_make_driver(model: ModelWrapper, cfg: DataflowBuildConfig) -> ModelWrapper:
    """Create a driver that can be used to interface the generated accelerator.
    Use DataflowBuildConfig to select PYNQ Python or C++ driver."""

    driver_dir = os.path.join(cfg.output_dir, "driver")
    if DataflowOutputType.PYNQ_DRIVER in cfg.generate_outputs:
        # generate PYNQ driver
        model = model.transform(MakePYNQDriver(cfg._resolve_driver_platform()))
        shutil.copytree(model.get_metadata_prop("pynq_driver_dir"), driver_dir, dirs_exist_ok=True)
        log.info("PYNQ Python driver written into " + driver_dir)
    elif DataflowOutputType.CPP_DRIVER in cfg.generate_outputs:
        # generate C++ Driver
        model = model.transform(
            MakeCPPDriver(
                cfg._resolve_driver_platform(),
                version=cfg.cpp_driver_version,
            )
        )
        shutil.copytree(
            model.get_metadata_prop("cpp_driver_dir"),
            driver_dir,
            dirs_exist_ok=True,
            copy_function=shutil.copyfile,
        )
        log.info("C++ driver written into " + driver_dir)
    else:
        log.info(
            """Neither DataflowOutputType.PYNQ_DRIVER nor DataflowOutputType.CPP_DRIVER
            in requested outputs, skipping step_make_driver."""
        )
    return model


def step_synthesize_bitfile(model: ModelWrapper, cfg: DataflowBuildConfig) -> ModelWrapper:
    """Synthesize a bitfile for the using the specified shell flow, using either
    Vivado or Vitis, to target the specified board."""

    if DataflowOutputType.BITFILE in cfg.generate_outputs:
        bitfile_dir = cfg.output_dir + "/bitfile"
        os.makedirs(bitfile_dir, exist_ok=True)
        report_dir = cfg.output_dir + "/report"
        os.makedirs(report_dir, exist_ok=True)
        partition_model_dir = cfg.output_dir + "/intermediate_models/kernel_partitions"
        shell_flow_type = cfg._resolve_shell_flow_type()
        if shell_flow_type in (ShellFlowType.VIVADO_ZYNQ, ShellFlowType.VIVADO_VERSAL):
            assert cfg.board is not None, "board must be set for a PYNQ shell"
            model = model.transform(
                PYNQBuild(
                    cfg.board,
                    cfg.synth_clk_period_ns,
                    cfg.enable_hw_debug,
                    partition_model_dir=partition_model_dir,
                )
            )
            bitfile = model.get_metadata_prop("bitfile")
            copy(bitfile, bitfile_dir + "/finn-accel" + os.path.splitext(bitfile)[1])
            copy(model.get_metadata_prop("hw_handoff"), bitfile_dir + "/finn-accel.hwh")
            copy(
                model.get_metadata_prop("vivado_synth_rpt"),
                report_dir + "/post_synth_resources.xml",
            )

            post_synth_resources = model.analysis(post_synth_res)
            with open(report_dir + "/post_synth_resources.json", "w") as f:
                json.dump(post_synth_resources, f, indent=2)

            copy(
                model.get_metadata_prop("vivado_timing_rpt"),
                report_dir + "/post_route_timing.rpt",
            )

        elif shell_flow_type == ShellFlowType.VITIS_ALVEO:
            model = model.transform(
                PrepareForLinking(
                    cfg._resolve_fpga_part(),
                    cfg.synth_clk_period_ns,
                    "vitis-xrt",
                    floorplan_file=cfg.vitis_floorplan_file,
                    partition_model_dir=partition_model_dir,
                    clk2x_gen=cfg._resolve_clk2x_gen(shell_kernel=True),
                )
            )
            model = model.transform(
                VitisLink(
                    cfg._resolve_vitis_platform(),
                    cfg.synth_clk_period_ns,
                    strategy=cfg._resolve_vitis_opt_strategy(),
                    enable_debug=cfg.enable_hw_debug,
                    clk2x_clock_ids=(
                        None
                        if cfg._resolve_clk2x_gen(shell_kernel=True)
                        else cfg.vitis_clk2x_clock_ids
                    ),
                )
            )
            copy(model.get_metadata_prop("bitfile"), bitfile_dir + "/finn-accel.xclbin")
            copy(
                model.get_metadata_prop("vivado_synth_rpt"),
                report_dir + "/post_synth_resources.xml",
            )

            post_synth_resources = model.analysis(post_synth_res)
            with open(report_dir + "/post_synth_resources.json", "w") as f:
                json.dump(post_synth_resources, f, indent=2)
        elif shell_flow_type == ShellFlowType.SLASH_ALVEO:
            model = model.transform(
                PrepareForLinking(cfg._resolve_fpga_part(), cfg.synth_clk_period_ns, "slash-vrt")
            )
            model = model.transform(SlashLink(not cfg.enable_hw_sim))
            copy(model.get_metadata_prop("bitfile"), bitfile_dir + "/finn-accel.vbin")
            if not cfg.enable_hw_sim:
                copy(model.get_metadata_prop("slash_report"), bitfile_dir + "/slash_report.xml")
                post_synth_resources = model.analysis(post_synth_res)
                with open(report_dir + "/post_synth_resources.json", "w") as f:
                    json.dump(post_synth_resources, f, indent=2)

        else:
            raise Exception("Unrecognized shell_flow_type: " + str(shell_flow_type))
        log.info("Bitfile written into " + bitfile_dir)

    else:
        log.info(
            "DataflowOutputType.BITFILE not in requested outputs, skipping step_synthesize_bitfile."
        )

    return model


def step_deployment_package(model: ModelWrapper, cfg: DataflowBuildConfig) -> ModelWrapper:
    """Create a deployment package including the driver and bitfile."""

    if DataflowOutputType.DEPLOYMENT_PACKAGE in cfg.generate_outputs:
        deploy_dir = cfg.output_dir + "/deploy"
        bitfile_dir = cfg.output_dir + "/bitfile"
        driver_dir = cfg.output_dir + "/driver"
        os.makedirs(deploy_dir, exist_ok=True)
        shutil.copytree(bitfile_dir, deploy_dir + "/bitfile", dirs_exist_ok=True)
        shutil.copytree(
            driver_dir,
            deploy_dir + "/driver",
            dirs_exist_ok=True,
            copy_function=shutil.copyfile,
        )
    else:
        log.info(
            """DataflowOutputType.DEPLOYMENT_PACKAGE not in requested outputs,
            skipping step_deployment_package."""
        )
    return model


def step_loop_rolling(model: ModelWrapper, cfg: DataflowBuildConfig) -> ModelWrapper:
    """Roll a repeating sequence of layers into a loop. PyTorch metadata node hierarchy
    is used to indicate the loop structure."""

    if cfg.mlo:
        if cfg.loop_body_range is not None:
            # set node metadata like loop rolling would expect
            node_metadata = {
                "pkg.torch.onnx.name_scopes": "['', 'layers.0']",
                "pkg.torch.onnx.class_hierarchy": "['TestModule', 'test']",
            }
            model = model.transform(SetLoopBoundary(node_metadata, cfg.loop_body_range))
        else:
            log.info(
                """MLO is selected but no loop range for the subgraph is specified,
                this might cause an error during loop rolling."""
            )
        if cfg.loop_body_hierarchy is not None:
            log.info(f"Running Loop Rolling on {cfg.loop_body_hierarchy} hierarchy")
            template_path = os.path.join(cfg.output_dir, "loop-body-template.onnx")
            loop_extraction = LoopExtraction(cfg.loop_body_hierarchy, template_path)
            model = model.transform(loop_extraction)
            assert loop_extraction.loop_body_template is not None, "no loop body extracted"
            model = model.transform(LoopRolling(loop_extraction.loop_body_template))
    else:
        log.info("MLO not selected, skipping step_loop_rolling.")

    return model


def step_loop_body_set_fifo_depths(model: ModelWrapper, cfg: DataflowBuildConfig) -> ModelWrapper:
    """Set FIFO depths for loop body model.

    This step is designed to be called on a loop body model (extracted from FINNLoop).
    It performs PrepareIP, HLSSynthIP, and InsertAndSetFIFODepths with parameters
    appropriate for loop bodies.

    The enclosing FINNLoop name is read from the "loop_context" metadata prop
    (set by _apply_to_loop_bodies) and used to tag debug_fifo logs / waveforms so
    that per-loop-body FIFO sizing can be told apart.

    Args:
        model: Loop body ModelWrapper
        cfg: Build configuration

    Returns:
        Loop body ModelWrapper with FIFOs sized
    """
    loop_context = model.get_metadata_prop("loop_context")
    loop_prefix = (loop_context + "_") if loop_context else ""
    # Prepare and synthesize IP for FIFO characterization
    model = model.transform(PrepareIP(cfg._resolve_fpga_part(), cfg._resolve_hls_clk_period()))
    model = model.transform(HLSSynthIP(cfg._resolve_fpga_part()))
    model = model.transform(ReplaceVerilogRelPaths())

    # Set waveform trace if configured
    if cfg.fifosim_save_waveform:
        report_dir = cfg.output_dir + "/report"
        os.makedirs(report_dir, exist_ok=True)
        trace_name = (loop_context or "loop_body") + "_fifosim_trace.wdb"
        model.set_metadata_prop("rtlsim_trace", os.path.abspath(report_dir) + "/" + trace_name)

    # Insert and size FIFOs
    model = model.transform(
        InsertAndSetFIFODepths(
            cfg._resolve_fpga_part(),
            cfg._resolve_hls_clk_period(),
            fifosim_input_throttle=cfg.fifosim_input_throttle,
            cfg_n_inferences=_fifosim_n_inferences(cfg),
            debug_log_dir=(_fifo_debug_live_dir(cfg) if cfg.debug_fifo else None),
            debug_log_prefix=loop_prefix,
            fifo_log_verbose=_fifo_log_settings(cfg)[0],
            fifo_log_flush_cycles=_fifo_log_settings(cfg)[1],
            node_name_prefix=loop_prefix,
        )
    )
    # snapshot per-FIFO debug logs for this loop body before the live dir is reused
    snapshot_fifo_logs(cfg, "fifo_sizing", loop_context=loop_context)
    model = model.transform(RemoveShallowFIFOs())
    # Renumber with the enclosing FINNLoop name as prefix, as InsertAndSetFIFODepths
    # named the nodes it generated code for, so loop-body node (and hence IP/module)
    # names stay unique across the whole design. Without the prefix the loop body's
    # stitched IP uses generic names that collide with the main graph's nodes at
    # top-level stitching, elaborating as a black box (X output) or mixing the
    # modules of different nodes.
    model = model.transform(GiveUniqueNodeNames(prefix=loop_prefix))
    model = model.transform(GiveReadableTensorNames())
    # The renaming above renumbered the FIFOs, so point the surviving ones at logs
    # named after their final node names (which already carry the loop prefix).
    model = _attach_fifo_debug_logs(model, cfg)

    return model


def step_loop_body_ipgen_and_stitch(model: ModelWrapper, cfg: DataflowBuildConfig) -> ModelWrapper:
    """Run HLS synthesis and create stitched IP for loop body model.

    This step is designed to be called on a loop body model (extracted from FINNLoop).
    It performs HLSSynthIP and CreateStitchedIP with parameters appropriate for
    loop bodies (no verification, no output directory operations).

    Args:
        model: Loop body ModelWrapper
        cfg: Build configuration

    Returns:
        Loop body ModelWrapper with synthesized IP and stitched IP created
    """
    # HLS synthesis for this loop body
    model = model.transform(HLSSynthIP(cfg._resolve_fpga_part()))

    # Create stitched IP for this loop body
    model = model.transform(
        CreateStitchedIP(
            cfg._resolve_fpga_part(),
            cfg.synth_clk_period_ns,
        )
    )

    return model


def step_assign_ddr_weight_offsets(model: ModelWrapper, cfg: DataflowBuildConfig) -> ModelWrapper:
    """MLO only: assign DDR address offsets for streamed weights.

    Must run before step_hw_codegen, because PrepareIP bakes the assigned
    address_offset into the generated RTL, and after folding/bit-width
    minimization, because the offsets depend on the final weight layout.
    No-op unless MLO is enabled. AssignMemoryOffset itself skips any FINNLoop
    node whose mem_type attribute is not "DDR".

    Any FINNLoop whose mem_type is still unset is resolved here
    """
    if cfg.mlo:
        resolved_mem_type = cfg._resolve_mem_type()
        for node in model.get_nodes_by_op_type("FINNLoop"):
            node_inst = getCustomOp(node)
            if node_inst.get_nodeattr("mem_type") == "":
                node_inst.set_nodeattr("mem_type", resolved_mem_type)
                if resolved_mem_type == "HBM":
                    log.info(
                        "NOTE: selecting HBM mem_type for FINNLoop '%s' on board %s. "
                        "You can create a stitched IP to use with HBM, but there is "
                        "currently no automatic system integration for HBM as there is "
                        "for boards with DDR. Set mem_type in the folding config to "
                        "override." % (node.name, cfg.board)
                    )
        model = model.transform(AssignMemoryOffset())
    return model


#: map step name strings to step functions
build_dataflow_step_lookup = {
    "step_qonnx_to_finn": step_qonnx_to_finn,
    "step_tidy_up": step_tidy_up,
    "step_streamline": step_streamline,
    "step_convert_to_hw": step_convert_to_hw,
    "step_specialize_layers": step_specialize_layers,
    "step_create_dataflow_partition": step_create_dataflow_partition,
    "step_target_fps_parallelization": step_target_fps_parallelization,
    "step_apply_folding_config": step_apply_folding_config,
    "step_minimize_bit_width_datatype_only": step_minimize_bit_width_datatype_only,
    "step_minimize_bit_width": step_minimize_bit_width,
    "step_transpose_decomposition": step_transpose_decomposition,
    "step_generate_estimate_reports": step_generate_estimate_reports,
    "step_hw_codegen": step_hw_codegen,
    "step_hw_ipgen": step_hw_ipgen,
    "step_set_fifo_depths": step_set_fifo_depths,
    "step_create_stitched_ip": step_create_stitched_ip,
    "step_export_portable_rtl": step_export_portable_rtl,
    "step_measure_rtlsim_performance": step_measure_rtlsim_performance,
    "step_make_driver": step_make_driver,
    "step_synthesize_bitfile": step_synthesize_bitfile,
    "step_deployment_package": step_deployment_package,
    "step_loop_rolling": step_loop_rolling,
    "step_loop_body_set_fifo_depths": step_loop_body_set_fifo_depths,
    "step_loop_body_ipgen_and_stitch": step_loop_body_ipgen_and_stitch,
    "step_assign_ddr_weight_offsets": step_assign_ddr_weight_offsets,
}

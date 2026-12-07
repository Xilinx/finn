# Copyright (c) 2022, Xilinx, Inc.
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

import copy
import numpy as np
import os
import qonnx.analysis.topology as ta
from collections.abc import Callable
from onnx import NodeProto
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.core.onnx_exec import execute_onnx as execute_onnx_base
from qonnx.custom_op.registry import getCustomOp
from typing import Any

from finn.core.rtlsim_exec import rtlsim_exec


def expect_node_simulations(
    model: ModelWrapper, start_node: NodeProto | None = None, end_node: NodeProto | None = None
) -> list[tuple[NodeProto, str, int | None]]:
    """Prepares the simulation check of node-by-node execution.

    Returns, for every hardware node between start_node and end_node that is to
    be simulated, the node itself, its exec_mode and the evidence before
    execution: rtlsim resets cycles_rtlsim to 0, cppsim notes the modification
    time of the first output npy (None if absent). The node is kept by
    reference since node names need not be unique. Ops with node_simulation =
    False are skipped, as are RTL nodes in cppsim, which execute their Python
    model.
    """
    # imported here: the custom ops import this module themselves
    from finn.custom_op.fpgadataflow.hlsbackend import HLSBackend  # noqa: PLC0415
    from finn.custom_op.fpgadataflow.hwcustomop import HWCustomOp  # noqa: PLC0415
    from finn.custom_op.fpgadataflow.rtlbackend import RTLBackend  # noqa: PLC0415

    nodes = list(model.graph.node)
    start = 0 if start_node is None else model.get_node_index(start_node)
    end = len(nodes) if end_node is None else model.get_node_index(end_node) + 1
    expected: list[tuple[NodeProto, str, int | None]] = []
    for node in nodes[start:end]:
        if not node.domain.startswith("finn.custom_op.fpgadataflow"):
            continue
        inst = getCustomOp(node)
        backend = isinstance(inst, (HLSBackend, RTLBackend))
        if not backend or not isinstance(inst, HWCustomOp) or not inst.node_simulation:
            continue
        mode = inst.get_nodeattr("exec_mode")
        is_hls = isinstance(inst, HLSBackend)
        if mode == "rtlsim":
            inst.set_nodeattr("cycles_rtlsim", 0)
            expected.append((node, mode, None))
        elif mode == "cppsim" and is_hls:
            # only HLS nodes have a cppsim code generation directory
            out_npy = os.path.join(inst.get_nodeattr("code_gen_dir_cppsim"), "output_0.npy")
            mtime = os.stat(out_npy).st_mtime_ns if os.path.exists(out_npy) else None
            expected.append((node, mode, mtime))
    return expected


def check_node_simulations(expected: list[tuple[NodeProto, str, int | None]]) -> None:
    """Raises if a node listed by expect_node_simulations was not simulated:
    rtlsim must have counted cycles, cppsim must have (re)written its output."""
    for node, mode, before in expected:
        inst = getCustomOp(node)
        if mode == "rtlsim":
            simulated = inst.get_nodeattr("cycles_rtlsim") > 0
        else:
            out_npy = os.path.join(inst.get_nodeattr("code_gen_dir_cppsim"), "output_0.npy")
            simulated = os.path.exists(out_npy) and os.stat(out_npy).st_mtime_ns != before
        if not simulated:
            raise RuntimeError(
                f"{node.name or node.op_type}: exec_mode {mode} did not simulate the "
                "node; does its execute_node dispatch to the HLS/RTL backend?"
            )


def execute_onnx(
    model: ModelWrapper,
    input_dict: dict[str, np.ndarray],
    return_full_exec_context: bool = False,
    start_node: NodeProto | None = None,
    end_node: NodeProto | None = None,
) -> dict[str, Any]:
    """Executes given ONNX ModelWrapper with given named inputs.
    If return_full_exec_context is False, a dict of named outputs is returned
    as indicated by the model.graph.output.
    If return return_full_exec_context is True, the full set of tensors used by
    the execution (including inputs, weights, activations and final outputs)
    will be returned as a dict.
    When start_node and end_node are set to None, the whole graph is executed.
    If they are set to particular ONNX nodes, only the subgraph between (and
    including) those nodes is executed.
    """

    # validate that all provided input names exist in the model
    # this catches common bugs like using outdated tensor names
    valid_tensor_names = set(model.get_all_tensor_names())
    for inp_name in input_dict.keys():
        if inp_name not in valid_tensor_names:
            graph_input_names = sorted(t.name for t in model.graph.input)
            raise ValueError(
                f"Provided input '{inp_name}' not found in model. "
                f"Valid graph inputs are: {graph_input_names}"
            )

    # check if model has an execution mode set
    # if None, execute model node using the QONNX-provided execute_onnx impl
    # if set to "rtlsim" execute model using xsi
    model_exec_mode = model.get_metadata_prop("exec_mode")
    if (model_exec_mode is None) or (model_exec_mode == ""):
        expected = expect_node_simulations(model, start_node, end_node)
        ret = execute_onnx_base(model, input_dict, return_full_exec_context, start_node, end_node)
        check_node_simulations(expected)
        return ret
    elif model_exec_mode == "rtlsim":
        # check sanity of model and then use stitched IP for rtlsim
        if not model.check_all_tensor_shapes_specified():
            raise Exception("Found unspecified tensor shapes, try infer_shapes")
        ret = model.analysis(ta.nodes_topologically_sorted)
        assert (
            ret["nodes_topologically_sorted"] is True
        ), """Nodes must be
        topologically sorted."""

        graph = model.graph
        # first, we need to make sure that every variable required by the graph has
        # some buffer associated with it. this includes graph inputs (which includes
        # the input data as well as the trained parameters) and the graph ValueInfo
        # (intermediate tensors between layers)
        # this is provided by the execution_context, which is a dict of np.ndarray
        execution_context = model.make_empty_exec_context()
        # fill in any inputs provided to this function
        for inp_name, inp_val in input_dict.items():
            if inp_name in execution_context:
                expected_shape = execution_context[inp_name].shape
                provided_shape = inp_val.shape
                same_shape = expected_shape == provided_shape
                runtime_batch_shape = (
                    len(expected_shape) > 0
                    and len(expected_shape) == len(provided_shape)
                    and expected_shape[1:] == provided_shape[1:]
                )
                if same_shape or runtime_batch_shape:
                    execution_context[inp_name] = inp_val
                else:
                    raise Exception(
                        "Shape mismatch for provided input %s: found %s expected %s "
                        % (
                            inp_name,
                            str(execution_context[inp_name].shape),
                            str(inp_val.shape),
                        )
                    )

        # use stitched IP for rtlsim
        rtlsim_exec(model, execution_context)
    else:
        raise Exception(
            """Metadata property "exec_mode" is set to an unknown value. Can be left
            unset or has to be set to "rtlsim" for execution using xsi!"""
        )

    if return_full_exec_context:
        return execution_context
    else:
        # provide outputs as dict
        output_dict = dict()
        for out_tensor in graph.output:
            out_name = out_tensor.name
            output_dict[out_name] = execution_context[out_name]
        return output_dict


def execute_onnx_and_make_model(
    model: ModelWrapper, input_dict: dict[str, np.ndarray]
) -> ModelWrapper:
    """Executes given ONNX ModelWrapper with given named inputs and return a new
    ModelWrapper where an initializer is provided for each tensor as taken from
    the execution. This new model is useful for debugging, since it contains
    all the intermediate activation values."""

    # retrieve the full execution context
    execution_context = execute_onnx(model, input_dict, True)
    new_model = copy.deepcopy(model)
    # create value_info entries and initializers for everything
    for i in execution_context.keys():
        new_model.set_initializer(i, execution_context[i])
    for vi in new_model.graph.value_info:
        new_model.graph.output.append(vi)
    return new_model


def compare_execution(
    model_a: ModelWrapper,
    model_b: ModelWrapper,
    input_dict: dict[str, np.ndarray],
    compare_fxn: Callable[[np.ndarray, np.ndarray], bool] = lambda x, y: bool(
        np.isclose(x, y, atol=1e-3).all()
    ),
) -> bool:
    """Executes two ONNX models and compare their outputs using given function.

    compare_fxn should take in two tensors and return a Boolean"""
    # compare values from first output tensors produced
    res_a = list(execute_onnx(model_a, input_dict).items())[0][1]
    res_b = list(execute_onnx(model_b, input_dict).items())[0][1]
    return compare_fxn(res_a, res_b)

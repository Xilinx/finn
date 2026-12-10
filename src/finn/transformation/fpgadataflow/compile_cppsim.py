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

from __future__ import annotations

from onnx import NodeProto
from qonnx.transformation.base import NodeLocalTransformation
from typing import TYPE_CHECKING, cast

from finn.util.fpgadataflow import get_hw_custom_op, is_hls_node

if TYPE_CHECKING:
    from finn.custom_op.fpgadataflow.hlsbackend import HLSBackend


class CompileCppSim(NodeLocalTransformation):
    """For every node: compile C++ code in node attribute "code_gen_dir_cppsim"
    and save path to executables in node attribute "executable_path".
    All nodes in the graph must have the fpgadataflow backend attribute.
    A node whose executable was built from the same command line, sources and
    headers is not compiled again.

    To use these executables, exec_mode must be set to "cppsim" (using transformation
    SetExecMode) and the model has to be executed using execute_onnx() from
    finn.core.onnx_exec

    * num_workers (int or None) number of parallel workers, see documentation in
      NodeLocalTransformation for more details.
    """

    def __init__(self, num_workers: int | None = None) -> None:
        super().__init__(num_workers=num_workers)

    def applyNodeLocal(self, node: NodeProto) -> tuple[NodeProto, bool]:
        op_type = node.op_type
        if is_hls_node(node):
            try:
                # lookup op_type in registry of CustomOps
                inst = get_hw_custom_op(node)
                # ensure that code is generated
                assert (
                    inst.get_nodeattr("code_gen_dir_cppsim") != ""
                ), """Node
                attribute "code_gen_dir_cppsim" is not set. Please run
                Transformation PrepareCppSim first."""
                # call the compilation function for this node
                cast("HLSBackend", inst).compile_singlenode_code()
                # ensure that executable path is now set
                assert (
                    inst.get_nodeattr("executable_path") != ""
                ), """Transformation
                compile was not successful, there is no path to executables set
                in node attribute "executable_path"."""
            except KeyError:
                # exception if op_type is not supported
                raise Exception("Custom op_type %s is currently not supported." % op_type)
        return (node, False)

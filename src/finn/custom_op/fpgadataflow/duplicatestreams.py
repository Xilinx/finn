# Copyright (C) 2023, Advanced Micro Devices, Inc.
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

import numpy as np
import warnings
from onnx import GraphProto, NodeProto
from qonnx.core.datatype import BaseDataType, DataType
from qonnx.core.modelwrapper import ModelWrapper
from typing import Any, cast

from finn.custom_op.fpgadataflow.hwcustomop import HWCustomOp


class DuplicateStreams(HWCustomOp):
    """Abstraction layer for HW implementation of DuplicateStreams"""

    def __init__(self, onnx_node: NodeProto, **kwargs: Any) -> None:
        super().__init__(onnx_node, **kwargs)

    def get_nodeattr_types(self) -> dict[str, Any]:
        my_attrs = {
            "NumChannels": ("i", True, 0),
            "PE": ("i", True, 0),
            # how many duplicated output streams to create
            "NumOutputStreams": ("i", True, 0),
            # FINN DataTypes for input
            "inputDataType": ("s", True, ""),
            # number of input vectors, examples:
            # [1] is a single vector (like a FC layer with batch=1)
            # [4] is four vectors (like a FC layer with batch=4)
            # [1, 4, 4] is four * four vectors (like a conv layer with batch=1)
            "numInputVectors": ("ints", False, [1]),
        }
        my_attrs.update(super().get_nodeattr_types())
        return my_attrs

    def get_num_output_streams(self) -> int:
        return cast(int, self.get_nodeattr("NumOutputStreams"))

    def get_normal_input_shape(self, ind: int = 0) -> tuple[int, ...]:
        ch = self.get_nodeattr("NumChannels")
        vecs = list(self.get_nodeattr("numInputVectors"))
        ishape = tuple(vecs + [ch])
        return ishape

    def get_folded_input_shape(self, ind: int = 0) -> tuple[int, ...]:
        ch = self.get_nodeattr("NumChannels")
        pe = self.get_nodeattr("PE")
        vecs = list(self.get_nodeattr("numInputVectors"))
        assert ch % pe == 0, "PE must divide NumChannels"
        folds = int(ch / pe)
        folded_ishape = tuple(vecs + [folds, pe])
        return folded_ishape

    def get_normal_output_shape(self, ind: int = 0) -> tuple[int, ...]:
        # since the output shape of both out streams are the same
        # return independently from index
        return self.get_normal_input_shape()

    def get_folded_output_shape(self, ind: int = 0) -> tuple[int, ...]:
        # since the output shape of both out streams are the same
        # return independently from index
        return self.get_folded_input_shape()

    def make_shape_compatible_op(self, model: ModelWrapper) -> NodeProto:
        ret = super().make_shape_compatible_op(model)
        ret.output[:] = self.onnx_node.output
        return ret

    def infer_node_datatype(self, model: ModelWrapper) -> None:
        node = self.onnx_node
        idt = model.get_tensor_datatype(node.input[0])
        if idt != self.get_input_datatype():
            warn_str = "inputDataType changing for %s: %s -> %s " % (
                node.name,
                str(self.get_input_datatype()),
                str(idt),
            )
            warnings.warn(warn_str)
        self.set_nodeattr("inputDataType", idt.name)
        odt = self.get_output_datatype()
        for my_out in self.onnx_node.output:
            model.set_tensor_datatype(my_out, odt)

    def get_input_datatype(self, ind: int = 0) -> BaseDataType:
        """Returns FINN DataType of input."""
        return DataType[self.get_nodeattr("inputDataType")]

    def get_output_datatype(self, ind: int = 0) -> BaseDataType:
        """Returns FINN DataType of output."""
        return DataType[self.get_nodeattr("inputDataType")]

    def get_instream_width(self, ind: int = 0) -> int:
        """Returns input stream width."""
        ibits = self.get_input_datatype().bitwidth()
        pe = self.get_nodeattr("PE")
        in_width: int = pe * ibits
        return in_width

    def get_outstream_width(self, ind: int = 0) -> int:
        """Returns output stream width."""
        obits = self.get_output_datatype().bitwidth()
        pe = self.get_nodeattr("PE")
        out_width: int = pe * obits
        return out_width

    def get_number_output_values(self) -> dict[str, int]:
        out_val = {}
        for i in range(len(self.onnx_node.output)):
            out_val["out%s" % i] = int(np.prod(self.get_folded_output_shape(i)[1:-1]))
        return out_val

    def get_exp_cycles(self) -> int:
        # Channels/PE * batch size * fmdim * fmdim
        return cast(int, np.prod(self.get_folded_output_shape()[:-1]))

    def get_tav_io_dict(self) -> dict[str, dict[str, list[int]]]:
        # rtlsim has to drain every output: a word leaves on all outputs
        # together, so one that is not read stalls the node
        n_inps = np.prod(self.get_folded_input_shape()[:-1])
        return {
            "inputs": {"in0": [0 for i in range(n_inps)]},
            "outputs": {"out%d" % i: [] for i in range(self.get_num_output_streams())},
        }

    def execute_node(self, context: dict[str, np.ndarray], graph: GraphProto) -> None:
        # passing input to both outputs to make
        # abstraction layer executable
        node = self.onnx_node
        inp = context[node.input[0]]
        exp_shape = self.get_normal_input_shape()

        output = inp
        output = np.asarray([output], dtype=np.float32).reshape(*exp_shape)
        for outp in node.output:
            context[outp] = output

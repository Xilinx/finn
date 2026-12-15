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
from typing import Any

from finn.custom_op.fpgadataflow.hwcustomop import HWCustomOp

# cycles from the last input beat to the last output beat (rtlsim)
_PIPELINE_LATENCY = 7


class GlobalAccPool(HWCustomOp):
    """Sum over all spatial positions per channel: a GlobalAveragePool without
    its division. The input is channels-last, ``numInputVectors`` the batch
    followed by one or more spatial dimensions (``[N, W]``, ``[N, H, W]``, ...);
    the output keeps the spatial dimensions with size 1."""

    def __init__(self, onnx_node: NodeProto, **kwargs: Any) -> None:
        super().__init__(onnx_node, **kwargs)

    def get_nodeattr_types(self) -> dict[str, Any]:
        my_attrs = {
            "NumChannels": ("i", True, 0),
            "PE": ("i", True, 0),
            # FINN DataTypes for input
            "inputDataType": ("s", True, ""),
            # batch and spatial dimensions of the input, e.g. [1, 4, 4] for a
            # 4 x 4 feature map, [1, 9] for a one-dimensional one
            "numInputVectors": ("ints", False, [1, 1]),
        }
        my_attrs.update(super().get_nodeattr_types())
        return my_attrs

    def get_spatial_dims(self) -> list[int]:
        """The spatial dimensions summed over: all of numInputVectors but the
        batch. At least one, as for an ONNX GlobalAveragePool."""
        vecs = list(self.get_nodeattr("numInputVectors"))
        assert len(vecs) >= 2, (
            f"{self.onnx_node.name}: numInputVectors {vecs} needs the batch and at least "
            "one spatial dimension"
        )
        return vecs[1:]

    def get_num_pixels(self) -> int:
        """The number of spatial positions summed per channel."""
        return int(np.prod(self.get_spatial_dims()))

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
        ch = self.get_nodeattr("NumChannels")
        vecs = list(self.get_nodeattr("numInputVectors"))
        return tuple([vecs[0]] + [1] * len(self.get_spatial_dims()) + [ch])

    def get_folded_output_shape(self, ind: int = 0) -> tuple[int, ...]:
        ch = self.get_nodeattr("NumChannels")
        pe = self.get_nodeattr("PE")
        unfolded_shape = list(self.get_normal_output_shape())
        assert ch % pe == 0, "PE must divide NumChannels"
        folds = int(ch / pe)
        oshape = tuple(unfolded_shape[:-1] + [folds, pe])
        return oshape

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
        model.set_tensor_datatype(self.onnx_node.output[0], odt)

    def get_input_datatype(self, ind: int = 0) -> BaseDataType:
        """Returns FINN DataType of input."""
        return DataType[self.get_nodeattr("inputDataType")]

    def get_output_datatype(self, ind: int = 0) -> BaseDataType:
        """Returns FINN DataType of output."""
        # determine data type from image size and input type
        idt = DataType[self.get_nodeattr("inputDataType")]
        npixels = self.get_num_pixels()
        if idt.signed():
            extreme_value = npixels * idt.min()
        else:
            extreme_value = npixels * idt.max()
        return DataType.get_smallest_possible(extreme_value)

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

    def get_exp_cycles(self) -> int:
        # One input beat per channel fold and pixel; the sums of the last pixel's
        # folds leave as that pixel's beats arrive, so only the kernel's constant
        # pipeline latency follows (6-8 cycles measured in rtlsim across channel
        # folds 1-64, PE 1-64 and 1D/2D maps).
        return int(np.prod(self.get_folded_input_shape()[:-1])) + _PIPELINE_LATENCY

    def minimize_accumulator_width(
        self, model: ModelWrapper, datatype_only: bool = False
    ) -> BaseDataType:
        """Minimize output datatype based on accumulation range.

        Parameters
        ----------
        datatype_only : bool
            Not used - GlobalAccPool has no weights, always uses datatype bounds.
        """
        # get_output_datatype() already computes the minimal datatype based on
        # input datatype and pixel count using DataType.get_smallest_possible()
        odt = self.get_output_datatype()
        model.set_tensor_datatype(self.onnx_node.output[0], odt)
        return odt

    def execute_node(self, context: dict[str, np.ndarray], graph: GraphProto) -> None:
        # simulate behavior with Python functionality
        node = self.onnx_node
        inp_values = context[node.input[0]]
        oshape = context[node.output[0]].shape
        spatial_axes = list(range(1, inp_values.ndim - 1))
        result = np.apply_over_axes(np.sum, inp_values, spatial_axes)
        context[node.output[0]] = np.asarray(result, dtype=np.float32).reshape(oshape)

# Copyright (C) 2023-2024, Advanced Micro Devices, Inc.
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

import math
import numpy as np
import warnings
from onnx import GraphProto
from qonnx.core.datatype import BaseDataType, DataType
from qonnx.core.modelwrapper import ModelWrapper
from typing import Any

from finn.custom_op.fpgadataflow.hwcustomop import HWCustomOp

# does not do anything at the ONNX node-by-node level, and input-output
# tensor shapes are the same. performs data width conversion at the rtlsim level


class StreamingDataWidthConverter(HWCustomOp):
    """Abstraction layer for HW implementation of StreamingDataWidthConverter"""

    def get_nodeattr_types(self) -> dict[str, Any]:
        my_attrs = {
            # shape of input/output tensors
            "shape": ("ints", True, []),
            # bit width of input and output streams
            "inWidth": ("i", True, 0),
            "outWidth": ("i", True, 0),
            # FINN DataTypes for inputs/outputs
            "dataType": ("s", True, ""),
        }
        my_attrs.update(super().get_nodeattr_types())
        return my_attrs

    def get_input_datatype(self, ind: int = 0) -> BaseDataType:
        """Returns FINN DataType of input."""
        return DataType[self.get_nodeattr("dataType")]

    def get_output_datatype(self, ind: int = 0) -> BaseDataType:
        """Returns FINN DataType of output."""
        return DataType[self.get_nodeattr("dataType")]

    def get_normal_input_shape(self, ind: int = 0) -> tuple[int, ...]:
        return tuple(self.get_nodeattr("shape"))

    def get_normal_output_shape(self, ind: int = 0) -> tuple[int, ...]:
        return tuple(self.get_nodeattr("shape"))

    def _folded_shape_for_width(self, width: int) -> tuple[int, ...]:
        """Compute folded shape for a given stream width.

        When the number of channels divides evenly by the number of elements
        per stream word, returns shape[:-1] + (channels // elems, elems).

        When channels don't divide evenly (e.g., wide streams spanning multiple
        spatial dimensions), falls back to flattening the entire tensor:
        (total_elems // elems, elems).
        """
        shape = self.get_normal_input_shape()
        bits = self.get_input_datatype().bitwidth()
        assert (
            width % bits == 0
        ), """DWC stream width must be divisible by
        input element bitwidth"""
        elems = int(width // bits)
        channels = shape[-1]
        if channels % elems == 0:
            return tuple(shape[:-1]) + (int(channels // elems), elems)

        total_elems = int(np.prod(shape))
        assert (
            total_elems % elems == 0
        ), "DWC stream width with %d elements does not divide tensor shape %s" % (elems, str(shape))
        return (int(total_elems // elems), elems)

    def get_folded_input_shape(self, ind: int = 0) -> tuple[int, ...]:
        iwidth = self.get_nodeattr("inWidth")
        return self._folded_shape_for_width(iwidth)

    def get_folded_output_shape(self, ind: int = 0) -> tuple[int, ...]:
        owidth = self.get_nodeattr("outWidth")
        return self._folded_shape_for_width(owidth)

    def get_instream_width(self, ind: int = 0) -> int:
        in_width: int = self.get_nodeattr("inWidth")
        return in_width

    def get_outstream_width(self, ind: int = 0) -> int:
        out_width: int = self.get_nodeattr("outWidth")
        return out_width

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
        self.set_nodeattr("dataType", idt.name)
        # data type stays the same
        model.set_tensor_datatype(node.output[0], idt)

    def verify_node(self) -> list[str]:
        info_messages = []
        # verify that "backend" is set to "fpgadataflow"
        backend_value = self.get_nodeattr("backend")
        if backend_value == "fpgadataflow":
            info_messages.append("Attribute backend is set correctly")
        else:
            info_messages.append('Attribute backend should be set to "fpgadataflow"')

        # verify the number of inputs
        if len(self.onnx_node.input) == 1:
            info_messages.append("The number of inputs is correct")
        else:
            info_messages.append("""StreamingDWC needs 1 data input""")

        return info_messages

    def execute_node(self, context: dict[str, np.ndarray], graph: GraphProto) -> None:
        node = self.onnx_node
        exp_shape = self.get_normal_input_shape()
        inp = context[node.input[0]]
        assert str(inp.dtype) == "float32", "Input datatype is not float32"
        assert inp.shape == tuple(exp_shape), "Input shape does not match expected shape."

        output = inp
        output = np.asarray([output], dtype=np.float32).reshape(*exp_shape)
        context[node.output[0]] = output

    def get_exp_cycles(self) -> int:
        # vpc of the kernel library (shape/vpc) moves one word per cycle
        # on the side with more words, also for non-integer width ratios.
        num_in_words = int(np.prod(self.get_folded_input_shape()[:-1]))
        num_out_words = int(np.prod(self.get_folded_output_shape()[:-1]))
        return max(num_in_words, num_out_words)

    def lut_estimation(self, fpgapart: str) -> int:
        """Calculates resource estimations for LUTs of the library's vpc, which
        dwc_axi instantiates with IBITS-bit input and OBITS-bit output beats.
        vpc works on lanes of G = gcd(IBITS, OBITS) bits, PI = IBITS/G input
        and PO = OBITS/G output lanes:

        * PI == PO: wire-through, no logic.
        * PO == 1 (serialization): every buffered input bit muxes between
          load and shift, plus the beat counter.
        * PI == 1 (deserialization): the buffer only shifts; the side-step
          register parks one lane, plus the beat counter.
        * otherwise: the input lanes pass a log-shifter barrel of ceil(log2(PI))
          2:1 stages and one deposit select into the buffer; the capacity
          counters and the deposit mask grow with log2(PI*PO).

        The coefficients are fitted to OOC synthesis (Vivado 2026.1, xc7z020)
        of 38 width pairs from 2 to 512 bits: median error 8 %, at most 37 %
        (synthesis itself varies by that much between e.g. 64->72 and 72->64
        bits).
        """
        inw = self.get_instream_width()
        outw = self.get_outstream_width()
        g = math.gcd(inw, outw)
        pi, po = inw // g, outw // g

        def clog2(x: int) -> int:
            return max(1, math.ceil(math.log2(x)))

        if pi == po:
            return 0
        if po == 1:
            return inw + 2 * clog2(pi) + 5
        if pi == 1:
            return g + 2 * clog2(po) + 4
        return (4 * g * pi * (1 + clog2(pi))) // 5 + 25 * clog2(pi * po) - 45

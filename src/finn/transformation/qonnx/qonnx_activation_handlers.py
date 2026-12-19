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
import logging
import numpy as np
import warnings
from abc import ABC, abstractmethod
from numpy.typing import NDArray
from onnx import NodeProto, TensorProto, helper
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from typing import Any, cast

np_default_dtype = np.float32

log = logging.getLogger(__name__)


class QuantActBaseHandler(ABC):
    """Base class for converting quantized activation expressed in the QONNX dialect
    to the FINN ONNX dialect.
    :param model: The model on which this handler should operate.
    :type model: class: `qonnx.core.modelwrapper.ModelWrapper`
    :param quant_node: The Quant node which a given handler should replace.
    :param quant_node_index: The index of the Quant node in the given model.
    :type quant_node_index: `int`
    """

    def __init__(self, model: ModelWrapper, quant_node: NodeProto, quant_node_index: int) -> None:
        """Base class constructor"""
        super().__init__()
        self._model = model
        self._q_node = quant_node
        self._q_index = quant_node_index

    @classmethod
    def valid_predecessor_op_types(self) -> list[str | None]:
        """Defines which op types the preceding node is allowed to have for
        this type of activation.
        """
        raise NotImplementedError()

    @abstractmethod
    def _check_compatibility(self) -> None:
        """Check for compatibility with FINN.
        There are many more possible combinations of QONNX settings,
        than what is supported by FINN.
        """
        raise NotImplementedError()

    @abstractmethod
    def _calculate_act_bias(self) -> NDArray[Any]:
        """Calculate the activation bias,
        which is introduced as an Add node behind the MultiThreshold node.
        """
        raise NotImplementedError()

    @abstractmethod
    def _calculate_thresholds(self) -> NDArray[Any]:
        """Calculate the threshold array for the MultiThreshold node."""
        raise NotImplementedError()

    @abstractmethod
    def _calculate_act_scale(self) -> NDArray[Any]:
        """Calculate the activation scale,
        which is introduced as a Mul node behind the Add node
        for the activation bias.
        """
        raise NotImplementedError()

    @abstractmethod
    def _remove_activation_node(self, multi_threshold_node: NodeProto) -> None:
        """Remove the activation node in front of the Quant node."""
        raise NotImplementedError()

    def _extract_output_datatype(self) -> str:
        """Get the output datatype for the MultiThreshold node."""
        q_inst: Any = getCustomOp(self._q_node)  # qonnx Quant op, no type stub
        dtype = q_inst.get_integer_datatype(self._model)
        dtype = dtype.name
        return cast(str, dtype)

    def _threshold_offset(self) -> float:
        """Position of the thresholds within a quantization step for the rounding
        mode of the Quant node. MultiThreshold counts x >= threshold: FLOOR is
        exact at 1, CEIL at 0 except for inputs exactly on a step, and the other
        modes round ties up at 0.5.

        FLOOR's thresholds lie on step multiples, where inputs land whenever the
        scales of input and output are commensurate. Absorbing the input scale then
        leaves them a few ulps off the integer grid, which RoundAndClipThresholds
        tolerates."""
        if self._q_node.op_type != "Quant":
            return 0.5
        q_inst: Any = getCustomOp(self._q_node)  # qonnx Quant op, no type stub
        mode = q_inst.get_nodeattr("rounding_mode").upper()
        name = self._q_node.name or self._q_node.op_type
        if mode == "FLOOR":
            return 1.0
        if mode == "CEIL":
            warnings.warn(f"{name}: CEIL rounding, an input exactly on a step ends one step up.")
            return 0.0
        if mode in ("ROUND", "HALF_EVEN"):
            # nearly every model has ROUND, and ties are rare: debug level only
            log.debug("%s: ROUND rounding, the MultiThreshold rounds ties up, not to even.", name)
        elif mode == "HALF_UP":
            if q_inst.get_nodeattr("signed"):
                warnings.warn(
                    f"{name}: HALF_UP rounding, negative ties round up, not away from zero."
                )
        else:
            warnings.warn(f"{name}: {mode} rounding is converted as round half up.")
        return 0.5

    def _get_channel_axis(self, tensor_name: str) -> int | None:
        """Determine the channel axis of the Quant node from the SHAPE of its
        scale initializer, mirroring the numpy broadcasting that Quant/IntQuant
        use to apply the (possibly per-channel) scale. The scale shape is right-
        aligned against the tensor shape (numpy broadcasting semantics) and the
        single non-unit axis is the channel axis.

        Returns the channel axis index into ``tensor_name``'s shape for per-
        channel quantization, or None for a per-tensor (scalar / all-unit)
        scale. Raises for multi-axis scales, which are not supported.
        """
        scale = np.asarray(self._model.get_initializer(self._q_node.input[1]))
        tensor_shape = self._model.get_tensor_shape(tensor_name)
        ndim = len(tensor_shape)
        # Right-align the scale shape against the tensor shape, matching numpy
        # broadcasting: a scale of shape (C,) aligns with the last axis, while a
        # scale of shape (1, C, 1, 1) pins the channel to axis 1.
        scale_shape = tuple(scale.shape)
        padded = (1,) * (ndim - len(scale_shape)) + scale_shape
        nonunit_axes = [axis for axis, dim in enumerate(padded) if dim != 1]
        if len(nonunit_axes) == 0:
            # per-tensor (global) scale: no channel axis
            return None
        if len(nonunit_axes) > 1:
            raise ValueError(
                f"Quant node {self._q_node.name} has a multi-axis scale of shape "
                f"{scale_shape}; only per-tensor or per-channel scales are supported."
            )
        return nonunit_axes[0]

    def _channel_axis_to_data_layout(self, channel_axis: int | None, ndim: int) -> str:
        """Map a channel axis (as derived from the scale shape) to a FINN data
        layout string for the MultiThreshold node. MultiThreshold only supports
        the channel dimension at axis 1 (channels-first) or the last axis
        (channels-last); any other position is unsupported.
        """
        channels_first = {2: "NC", 3: "NCW", 4: "NCHW"}
        channels_last = {2: "NC", 3: "NWC", 4: "NHWC"}
        if ndim not in channels_first:
            raise ValueError(f"Unsupported tensor rank {ndim} for MultiThreshold data layout.")
        if channel_axis == ndim - 1:
            return channels_last[ndim]
        if channel_axis == 1:
            return channels_first[ndim]
        raise ValueError(
            f"Channel axis {channel_axis} (derived from the scale shape) is neither "
            f"axis 1 nor the last axis; MultiThreshold cannot represent this layout."
        )

    def calculate_node_parameters(self) -> dict[str, Any]:
        """Calculate all parameters required for replacing the QONNX style activation
        with a FINN style one.
        """
        return {
            "out_dtype": self._extract_output_datatype(),
            "thresholds": self._calculate_thresholds(),
            "adder_bias": self._calculate_act_bias(),
            "mul_scale": self._calculate_act_scale(),
        }

    def replace_quant_node(self) -> ModelWrapper:
        """Replace the given QONNX style activation with a FINN style one."""

        # Check that we actually support what the user is trying to do
        self._check_compatibility()

        # Shorten instance variables
        model = self._model
        graph = model.graph
        n = self._q_node
        running_node_index = self._q_index

        # Calculate insertion parameters
        parameter_dict = self.calculate_node_parameters()
        thresholds = parameter_dict["thresholds"]
        out_dtype = parameter_dict["out_dtype"]
        adder_bias = parameter_dict["adder_bias"]
        mul_scale = parameter_dict["mul_scale"]

        # Modify graph
        # Insert threshold tensor
        thresh_tensor = helper.make_tensor_value_info(
            model.make_new_valueinfo_name(),
            TensorProto.FLOAT,
            thresholds.shape,
        )
        graph.value_info.append(thresh_tensor)
        model.set_initializer(thresh_tensor.name, thresholds)

        # Derive the MultiThreshold data layout from the channel axis implied by
        # the Quant scale shape. For a per-tensor scale there is no channel axis,
        # so fall back to any existing layout annotation on the input tensor. The
        # annotation is only used if its rank matches the tensor: InferDataLayouts
        # propagates layouts through rank-changing ops such as Reshape unchanged
        # (e.g. a 4D NWHC annotation on a 3D tensor), which MultiThreshold cannot
        # execute; without a layout it falls back to the rank-based default.
        channel_axis = self._get_channel_axis(n.input[0])
        ndim = len(model.get_tensor_shape(n.input[0]))
        if channel_axis is not None:
            data_layout = self._channel_axis_to_data_layout(channel_axis, ndim)
        else:
            annotated = model.get_tensor_layout(n.input[0])
            if annotated is not None and len(annotated) == ndim:
                data_layout = "".join(annotated)
            else:
                data_layout = None

        # Insert MultiThreshold node
        outp_trans_node = helper.make_node(
            "MultiThreshold",
            [n.input[0], thresh_tensor.name],
            [n.output[0]],
            out_dtype="FLOAT32",
            domain="qonnx.custom_op.general",
        )
        graph.node.insert(running_node_index, outp_trans_node)
        running_node_index += 1

        # Get the MultiThreshold node instance to work with
        mt_node = graph.node[running_node_index - 1]
        mt_inst = getCustomOp(mt_node)

        # Inherit the data layout from the input tensor if available
        if data_layout is not None:
            mt_inst.set_nodeattr("data_layout", data_layout)

        # Set scale and bias
        # If these values are scalar then they can be set as attributes
        # of the MultiThreshold node, if not they get inserted as adder and mul nodes
        # behind the MultiThreshold nodes.
        bias_scalar = adder_bias.shape == (1,) or len(adder_bias.shape) == 0
        scale_scalar = mul_scale.shape == (1,) or len(mul_scale.shape) == 0
        if scale_scalar and bias_scalar and self._q_node.op_type == "BipolarQuant":
            # Get Quant parameters
            mul_scale = np.atleast_1d(mul_scale)
            adder_bias = np.atleast_1d(adder_bias)

            # Set Bias and scale
            # note calls to .item() to get Python float instead of numpy float
            # ONNX attribute setting fails otherwise
            mt_inst.set_nodeattr("out_scale", mul_scale[0].item())
            # FINN applies scale first then bias,
            # which is the other way around in Brevitas,
            # we thus need to adjust the bias in the MultiThreshold node
            finn_bias = adder_bias[0].item() * mul_scale[0].item()
            mt_inst.set_nodeattr("out_bias", finn_bias)

            # Set the output data type
            mt_inst.set_nodeattr("out_dtype", out_dtype)
        else:
            # Set datatype
            mt_inst.set_nodeattr("out_dtype", out_dtype)

            # Insertion parameters
            up_stream_node = mt_node

            # Set bias
            zero_bias = False
            if bias_scalar:
                adder_bias = np.atleast_1d(adder_bias)
                adder_bias = adder_bias[0]
                add_shape: tuple[int, ...] = tuple()
                if adder_bias == 0.0:
                    zero_bias = True
            else:
                add_shape = adder_bias.shape

            if not zero_bias:
                # The MultiThreshold now yields the bare step count in
                # [0, num_steps]; out_dtype describes the biased output of the
                # Add, so annotating the count with it would be wrong (e.g. INT2
                # for counts 0..3).
                mt_inst.set_nodeattr(
                    "out_dtype", DataType.get_smallest_possible(thresholds.shape[-1]).name
                )
                # Insert Add node
                add_tensor = helper.make_tensor_value_info(
                    model.make_new_valueinfo_name(),
                    TensorProto.FLOAT,
                    add_shape,
                )
                graph.value_info.append(add_tensor)
                model.set_initializer(add_tensor.name, adder_bias)

                output_shape = model.get_tensor_shape(n.output[0])
                act_add_tensor = helper.make_tensor_value_info(
                    model.make_new_valueinfo_name(),
                    TensorProto.FLOAT,
                    output_shape,
                )
                graph.value_info.append(act_add_tensor)

                add_node = helper.make_node(
                    "Add",
                    [act_add_tensor.name, add_tensor.name],
                    [n.output[0]],
                )
                graph.node.insert(running_node_index, add_node)
                running_node_index += 1
                add_node = graph.node[running_node_index - 1]

                # Re-point the upstream node
                up_stream_node.output[0] = act_add_tensor.name
                up_stream_node = add_node

            # Set scale
            # Insert Mul node
            unity_scale = False
            if scale_scalar:
                mul_scale = np.atleast_1d(mul_scale)
                mul_scale = mul_scale[0]
                mul_shape: tuple[int, ...] = tuple()
                if mul_scale == 1.0:
                    unity_scale = True
            else:
                mul_shape = mul_scale.shape

            if not unity_scale:
                mul_tensor = helper.make_tensor_value_info(
                    model.make_new_valueinfo_name(),
                    TensorProto.FLOAT,
                    mul_shape,
                )
                graph.value_info.append(mul_tensor)
                model.set_initializer(mul_tensor.name, mul_scale)

                output_shape = model.get_tensor_shape(n.output[0])
                act_mul_tensor = helper.make_tensor_value_info(
                    model.make_new_valueinfo_name(),
                    TensorProto.FLOAT,
                    output_shape,
                )
                graph.value_info.append(act_mul_tensor)

                mul_node = helper.make_node(
                    "Mul",
                    [act_mul_tensor.name, mul_tensor.name],
                    [n.output[0]],
                )
                graph.node.insert(running_node_index, mul_node)
                running_node_index += 1
                mul_node = graph.node[running_node_index - 1]

                # Re-point the upstream node
                up_stream_node.output[0] = act_mul_tensor.name
                up_stream_node = mul_node

        # Remove activation node
        self._remove_activation_node(mt_node)

        # Remove the Quant node
        graph.node.remove(n)

        # return the internal model representation
        return self._model


class QuantReluHandler(QuantActBaseHandler):
    """Class for converting a quantized relu operation expressed in the QONNX
    dialect to the FINN ONNX dialect."""

    @classmethod
    def valid_predecessor_op_types(self) -> list[str | None]:
        return [
            "Relu",
            "Selu",
        ]

    def _check_compatibility(self) -> None:
        if self._q_node.op_type == "Quant":
            q_inst: Any = getCustomOp(self._q_node)  # qonnx Quant op, no type stub
            narrow = q_inst.get_nodeattr("narrow")
            signed = q_inst.get_nodeattr("signed")
            if not self._model.get_initializer(self._q_node.input[2]) == 0:
                raise ValueError(
                    "Only Quant nodes with zero-point == 0 "
                    "are currently supported for ReLu activations."
                )
            act_node = self._model.find_direct_predecessors(self._q_node)
            act_node = act_node[0]
            if act_node.op_type == "Relu":
                if signed or narrow:
                    raise ValueError(
                        "FINN only supports unsigned and non-narrow Quant nodes "
                        "for Relu activations."
                    )
        elif self._q_node.op_type == "BipolarQuant":
            return
        else:
            raise RuntimeError("Got an unexpected quantizer node type")

    def _calculate_act_bias(self) -> NDArray[Any]:
        # No bias allowed for Relu activations, see: https://github.com/Xilinx/
        # brevitas/blob/a5bfd6dc5e030f0047ac1ee47932b60e8e873e17/src/brevitas/
        # export/onnx/finn/handler/act.py#L48
        act_node = self._model.find_direct_predecessors(self._q_node)
        act_node = act_node[0]
        if act_node.op_type == "Relu":
            bias = np.array([0.0], dtype=np_default_dtype)
        elif act_node.op_type == "Selu":
            # Gather parameters
            q_inst: Any = getCustomOp(self._q_node)  # qonnx Quant op, no type stub
            if self._q_node.op_type == "Quant":
                bit_width = self._model.get_initializer(self._q_node.input[3]).item()
                narrow = q_inst.get_nodeattr("narrow")
            elif self._q_node.op_type == "BipolarQuant":
                bit_width = 1.0
            else:
                raise RuntimeError("Got an unexpected quantizer node type")
            # Calculate bias, see: https://github.com/Xilinx/brevitas/blob/
            # a5bfd6dc5e030f0047ac1ee47932b60e8e873e17/src/brevitas/export/
            # onnx/finn/handler/act.py#L64
            if bit_width == 1.0:
                bias = np.array([-0.5], dtype=np_default_dtype)
            else:
                if narrow:
                    min_non_scaled_val = -(2 ** (bit_width - 1) - 1)
                else:
                    min_non_scaled_val = -(2 ** (bit_width - 1))
                bias = np.array([min_non_scaled_val], dtype=np_default_dtype)
        return bias

    def _calculate_thresholds(self) -> NDArray[Any]:
        # Gather parameters
        if self._q_node.op_type == "Quant":
            bit_width = self._model.get_initializer(self._q_node.input[3]).item()
        elif self._q_node.op_type == "BipolarQuant":
            bit_width = 1.0
        else:
            raise RuntimeError("Got an unexpected quantizer node type")
        quant_scale = self._model.get_initializer(self._q_node.input[1]).astype(np.float32)
        act_node = self._model.find_direct_predecessors(self._q_node)
        act_node = act_node[0]
        if act_node.op_type == "Relu":
            # Calculate thresholds, see: https://github.com/Xilinx/brevitas/blob/
            # a5bfd6dc5e030f0047ac1ee47932b60e8e873e17/src/brevitas/export/
            # onnx/finn/handler/act.py#L21
            num_distinct_values = 2**bit_width
            num_thresholds = int(num_distinct_values - 1)
            # Accumulate in float64 and narrow to the storage dtype once at the
            # end, so the per-threshold value carries at most a single float32
            # rounding step rather than accumulated error across min_threshold +
            # step*t (see QuantIdentityHandler._calculate_thresholds).
            flat_scale = quant_scale.flatten().astype(np.float64)
            num_scale_channels = flat_scale.shape[0]
            step = np.abs(flat_scale)
            min_threshold = step * self._threshold_offset()
            thresholds = np.empty((num_scale_channels, num_thresholds), dtype=np.float64)
            for c in range(num_scale_channels):
                for t in range(num_thresholds):
                    thresholds[c][t] = min_threshold[c] + step[c] * t

        elif act_node.op_type == "Selu":
            q_inst: Any = getCustomOp(self._q_node)  # qonnx Quant op, no type stub
            narrow = q_inst.get_nodeattr("narrow")
            if narrow:
                num_distinct_values = 2**bit_width - 1
            else:
                num_distinct_values = 2**bit_width

            num_thresholds = int(num_distinct_values - 1)
            flat_scale = quant_scale.flatten().astype(np.float64)
            num_scale_channels = flat_scale.shape[0]
            scale = np.abs(flat_scale)
            offset_scale = scale * self._threshold_offset()
            # alpha and lambda
            # from https://pytorch.org/docs/stable/generated/torch.nn.SELU.html
            alpha = 1.6732632423543772848170429916717
            selu_scale = 1.0507009873554804934193349852946
            thresholds = np.empty((num_scale_channels, num_thresholds), dtype=np.float64)
            for c in range(num_scale_channels):
                for t in range(num_thresholds):
                    step = -1.0 + offset_scale[c] + scale[c] * t
                    if step <= 0:
                        thresholds[c][t] = np.log(step / (alpha * selu_scale) + 1)
                    else:
                        thresholds[c][t] = step / selu_scale

        # narrow back to the storage dtype only after the accumulation
        thresholds = thresholds.astype(np_default_dtype)

        # The channel axis is taken directly from the scale shape (the axis numpy
        # broadcasting uses to apply the per-channel scale), so no data-layout
        # guessing is needed. A per-tensor scale has no channel axis and must
        # yield a single (global) threshold row.
        channel_axis = self._get_channel_axis(self._q_node.input[0])
        if channel_axis is None:
            assert thresholds.shape[0] == 1, (
                "Quant node cannot be converted to MultiThreshold: per-tensor "
                "scale must yield a single (global) threshold row."
            )
        else:
            num_output_channels = self._model.get_tensor_shape(self._q_node.output[0])[channel_axis]
            assert thresholds.shape[0] == 1 or thresholds.shape[0] == num_output_channels, (
                "Quant node cannot be converted to MultiThreshold because only "
                "per tensor or per channel quantization is supported."
            )

        return thresholds

    def _calculate_act_scale(self) -> NDArray[Any]:
        # Gather parameters
        quant_scale = self._model.get_initializer(self._q_node.input[1])
        # Calculate scale, see: https://github.com/Xilinx/brevitas/blob/
        # a5bfd6dc5e030f0047ac1ee47932b60e8e873e17/src/brevitas/export/
        # onnx/finn/handler/act.py#L40
        scale = quant_scale
        return scale

    def _remove_activation_node(self, multi_threshold_node: NodeProto) -> None:
        # Find the activation node
        act_node = self._model.find_direct_predecessors(self._q_node)
        if act_node is None:
            raise RuntimeError(
                "For handling of Relu activations a predecessor to " "the Quant node must exist."
            )
        act_node = act_node[0]
        if act_node.op_type not in self.valid_predecessor_op_types():
            raise RuntimeError(
                "The predecessor of the Quant node must be Relu or Selu for handling "
                "of activations."
            )

        # Reroute upstream tensor
        multi_threshold_node.input[0] = act_node.input[0]

        # Remove the activation node
        self._model.graph.node.remove(act_node)


class QuantIdentityHandler(QuantActBaseHandler):
    """Class for converting a quantized identity operation expressed in the QONNX
    dialect to the FINN ONNX dialect.
    This handler also takes care of quantized HardTanh activations, because
    these are equivalent to quantized identity activations.
    """

    @classmethod
    def valid_predecessor_op_types(self) -> list[str | None]:
        return [
            "BatchNormalization",
            "Sub",
            "Add",
            "Mul",
            "Div",
            "DebugMarker",
            None,
        ]

    def _check_compatibility(self) -> None:
        # Gather parameters to check
        if self._q_node.op_type == "Quant":
            if not self._model.get_initializer(self._q_node.input[2]) == 0:
                raise ValueError(
                    "Only Quant nodes with zero-point == 0 "
                    "are currently supported for identity activations."
                )
        elif self._q_node.op_type == "BipolarQuant":
            quant_scale = self._model.get_initializer(self._q_node.input[1])
            if (quant_scale.flatten().shape[0] != 1) or quant_scale.flatten()[0] != 1.0:
                raise ValueError(
                    "FINN only supports Bipolar identity activations "
                    "with out per channel scaling and the scaling must be 1. "
                )
        else:
            raise RuntimeError("Got an unexpected quantizer node type")

    def _calculate_act_bias(self) -> NDArray[Any]:
        # Gather parameters
        q_inst: Any = getCustomOp(self._q_node)  # qonnx Quant op, no type stub
        if self._q_node.op_type == "Quant":
            bit_width = self._model.get_initializer(self._q_node.input[3]).item()
            narrow = q_inst.get_nodeattr("narrow")
            signed = q_inst.get_nodeattr("signed")
        elif self._q_node.op_type == "BipolarQuant":
            bit_width = 1.0
        else:
            raise RuntimeError("Got an unexpected quantizer node type")
        # Calculate bias, see: https://github.com/Xilinx/brevitas/blob/
        # a5bfd6dc5e030f0047ac1ee47932b60e8e873e17/src/brevitas/export/
        # onnx/finn/handler/act.py#L64
        if bit_width == 1.0:
            bias = np.array([-0.5], dtype=np_default_dtype)
        else:
            if not signed:
                min_non_scaled_val = 0
            else:
                if narrow:
                    min_non_scaled_val = -(2 ** (bit_width - 1) - 1)
                else:
                    min_non_scaled_val = -(2 ** (bit_width - 1))
            bias = np.array([min_non_scaled_val], dtype=np_default_dtype)
        return bias

    def _calculate_thresholds(self) -> NDArray[Any]:
        # Gather parameters
        quant_scale = self._model.get_initializer(self._q_node.input[1])
        q_inst: Any = getCustomOp(self._q_node)  # qonnx Quant op, no type stub
        if self._q_node.op_type == "Quant":
            bit_width = self._model.get_initializer(self._q_node.input[3]).item()
            narrow = q_inst.get_nodeattr("narrow")
            signed = q_inst.get_nodeattr("signed")
        elif self._q_node.op_type == "BipolarQuant":
            bit_width = 1.0
        else:
            raise RuntimeError("Got an unexpected quantizer node type")

        # Calculate thresholds, see: https://github.com/Xilinx/brevitas/
        # blob/a5bfd6dc5e030f0047ac1ee47932b60e8e873e17/src/brevitas/
        # export/onnx/finn/handler/act.py#L76
        if bit_width == 1.0:
            thresholds = np.empty([1, 1], dtype=np_default_dtype)
            thresholds[0] = 0
            return thresholds
        else:
            if narrow:
                num_distinct_values = 2**bit_width - 1
            else:
                num_distinct_values = 2**bit_width

            num_thresholds = int(num_distinct_values - 1)
            # Accumulate the thresholds in float64. Each threshold is computed as
            # a large base (min_threshold ~ -step*num_thresholds/2) plus a large
            # multiple (step*t); doing this in float32 leaves ~1 ulp of error at
            # the base's magnitude (~5e-7 for typical scales), which can shift a
            # boundary below an input that Quant legitimately rounds down, causing
            # a one-step MultiThreshold mismatch. float64 keeps that error ~1e-15.
            flat_scale = quant_scale.flatten().astype(np.float64)
            num_scale_channels = flat_scale.shape[0]
            step = np.abs(flat_scale)
            half_step = step / 2.0
            thresholds = np.empty((num_scale_channels, num_thresholds), dtype=np.float64)
            # compute the value of the smallest threshold, we'll neg-bias all
            # generated thresholds by this much
            min_threshold = -half_step - step * ((num_thresholds // 2) - 1)
            if not narrow:
                min_threshold -= step
            if not signed:
                min_threshold = half_step
            min_threshold += (self._threshold_offset() - 0.5) * step
            for c in range(num_scale_channels):
                for t in range(num_thresholds):
                    thresholds[c][t] = min_threshold[c] + step[c] * t
            # narrow back to the storage dtype only after the accumulation
            thresholds = thresholds.astype(np_default_dtype)

            # The channel axis is taken directly from the scale shape (the axis
            # numpy broadcasting uses to apply the per-channel scale), so no
            # data-layout guessing is needed. A per-tensor scale has no channel
            # axis and must yield a single (global) threshold row.
            channel_axis = self._get_channel_axis(self._q_node.input[0])
            if channel_axis is None:
                assert thresholds.shape[0] == 1, (
                    "Quant node cannot be converted to MultiThreshold: per-tensor "
                    "scale must yield a single (global) threshold row."
                )
            else:
                num_output_channels = self._model.get_tensor_shape(self._q_node.output[0])[
                    channel_axis
                ]
                assert thresholds.shape[0] == 1 or thresholds.shape[0] == num_output_channels, (
                    "Quant node cannot be converted to MultiThreshold because only "
                    "per tensor or per channel quantization is supported."
                )

            return thresholds

    def _calculate_act_scale(self) -> NDArray[Any]:
        # Gather parameters
        if self._q_node.op_type == "Quant":
            bit_width = self._model.get_initializer(self._q_node.input[3]).item()
        elif self._q_node.op_type == "BipolarQuant":
            bit_width = 1.0
        else:
            raise RuntimeError("Got an unexpected quantizer node type")
        quant_scale = self._model.get_initializer(self._q_node.input[1])
        # Calculate scale, see: https://github.com/Xilinx/brevitas/
        # blob/a5bfd6dc5e030f0047ac1ee47932b60e8e873e17/src/brevitas/
        # export/onnx/finn/handler/act.py#L111
        if bit_width != 1:
            scale = quant_scale
        else:
            assert quant_scale.flatten().shape[0] == 1, "Unsupported BIPOLAR per channel scale"
            assert quant_scale.flatten()[0] == 1.0, "Unsupported BIPOLAR scale != 1"
            scale = quant_scale * 2
        return scale

    def _remove_activation_node(self, multi_threshold_node: NodeProto) -> None:
        # The Quant identity activation has per definition no explicit activation node
        return

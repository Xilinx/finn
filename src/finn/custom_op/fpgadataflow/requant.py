# Copyright (C) 2026, Advanced Micro Devices, Inc.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import numpy as np
import warnings
from collections.abc import Callable, Sequence
from onnx import GraphProto, NodeProto
from qonnx.core.datatype import BaseDataType, DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.general.quant import max_int, min_int
from typing import TYPE_CHECKING, Any, cast

from finn.custom_op.fpgadataflow.hwcustomop import HWCustomOp

if TYPE_CHECKING:
    from finn.transformation.fpgadataflow.loop_rolling import LoopBodyInputType


def float32_literal(value: float) -> str:
    """The shortest decimal literal that converts back to exactly ``value`` as a
    float32, in scientific notation with at least one digit after the point, so
    that it is valid in C++ and as a SystemVerilog real literal alike."""
    value = np.float32(value)
    assert np.isfinite(value), "Requant parameters must be finite, got %s" % value
    return cast(str, np.format_float_scientific(value, unique=True, trim="0"))


class Requant(HWCustomOp):
    """Abstraction layer for HW implementation of Requantization.

    Requantization computes: clip(round(x * scale + bias), min, max)

    This is an alternative to Thresholding for cases where the thresholds
    are uniformly spaced. Instead of comparing against N thresholds, we
    compute the output directly using a multiply-add operation.

    Inputs:
        input[0]: Data tensor to requantize
        input[1]: Scale tensor (per-channel or scalar, stored as initializer)
        input[2]: Bias tensor (per-channel or scalar, stored as initializer)
    """

    def __init__(self, onnx_node: NodeProto, **kwargs: Any) -> None:
        super().__init__(onnx_node, **kwargs)

    def get_nodeattr_types(self) -> dict[str, Any]:
        my_attrs = {
            # parallelization; channels processed per cycle
            "PE": ("i", False, 1),
            # number of channels
            "NumChannels": ("i", True, 0),
            # FINN DataTypes for inputs, outputs
            "inputDataType": ("s", True, ""),
            "outputDataType": ("s", True, ""),
            # number of input vectors, examples:
            # [1] is a single vector (like a FC layer with batch=1)
            # [4] is four vectors (like a FC layer with batch=4)
            # [1, 4, 4] is four * four vectors (like a conv layer with batch=1)
            "numInputVectors": ("ints", False, [1]),
            # Whether to use narrow range (1) or full range (0)
            # Note: the RTL backend requires narrow=0 (see _requant_rtl_possible)
            "narrow": ("i", False, 0),
        }
        my_attrs.update(super().get_nodeattr_types())
        return my_attrs

    def adapt_for_loop_body(self, input_types: Sequence[LoopBodyInputType]) -> None:
        """Reject per-iteration scale/bias outside the RTL backend.

        LoopRolling flags a node whose parameters vary per loop iteration by
        setting ``mlo_max_iter``. Only Requant_rtl (which overrides this method)
        can stream them; FINNLoop builds the parameter taps for Requant_rtl
        alone. Requant falls back to HLS for narrow-range quantization and for
        float inputs on non-Versal parts, and such a node would silently keep
        embedded constants. LoopRolling swallows KeyError/AttributeError from
        this hook, hence a plain Exception.
        """
        if self.get_nodeattr("mlo_max_iter") > 0:
            raise Exception(
                "%s: per-iteration Requant parameters in an MLO loop body need the "
                "RTL Requant (narrow=0, and a FLOAT32 input only on Versal); this "
                "node was specialized to %s." % (self.onnx_node.name, self.onnx_node.op_type)
            )

    def _flat_param(
        self, lookup: Callable[[str], np.ndarray | None], ind: int, default: float
    ) -> np.ndarray:
        """Input ``ind`` (scale: 1, bias: 2) flattened, as returned by ``lookup``
        (an initializer or execution-context getter), or ``default`` if absent."""
        if len(self.onnx_node.input) > ind:
            value = lookup(self.onnx_node.input[ind])
            if value is not None:
                return np.asarray(value).flatten()
        return np.array([default], dtype=np.float32)

    def get_scale(self, model: ModelWrapper) -> np.ndarray:
        """Get scale tensor from model initializer (input[1]), default 1.0."""
        return self._flat_param(model.get_initializer, 1, 1.0)

    def get_bias(self, model: ModelWrapper) -> np.ndarray:
        """Get bias tensor from model initializer (input[2]), default 0.0."""
        return self._flat_param(model.get_initializer, 2, 0.0)

    def is_per_channel(self, model: ModelWrapper) -> bool:
        """Check if scale/bias are per-channel (vs per-tensor)."""
        scale = self.get_scale(model)
        bias = self.get_bias(model)
        return cast(bool, scale.size > 1 or bias.size > 1)

    @staticmethod
    def _derive_mul_widths(version: int, k: int) -> tuple[int, int]:
        """Python port of ``derive_MUL_WIDTHS`` in finn-rtllib/requant/hdl/requant.sv.

        Returns (s, x): the multiplier operand widths implied by the DSP
        ``version`` and the input precision ``k``."""
        if version == 1:
            aw, bw = 25, 18
        elif version == 2:
            aw, bw = 27, 18
        elif version == 3:
            aw, bw = 27, 24
        else:
            raise ValueError(f"Unsupported DSP VERSION {version}.")
        if k <= bw:
            return 25, k
        return bw, (aw if aw < k else k)

    def get_core_input_bitwidth(self) -> int:
        """Input precision of the integer RTL core (``KC`` in requant_axi.sv).

        The core computes on signed inputs, so unsigned inputs are zero-extended
        by one bit."""
        idt = self.get_input_datatype(0)
        return idt.bitwidth() + (0 if idt.signed() else 1)

    def decompose_params(self, scale: np.ndarray, bias: np.ndarray, version: int) -> dict[str, Any]:
        """Port of ``derive_PARAMS`` in finn-rtllib/requant/hdl/requant.sv.

        Decomposes the float32 scale/bias per channel into the fixed-point
        parameters the RTL datapath consumes: an integer ``scale`` mantissa, an
        aligned integer ``bias`` (with the round-half-up constant folded in) and
        a per-channel ``shift`` amount. This is the single source of truth
        for the float->fixed-point conversion, used both by the embedded codegen
        and by the decoupled memstream param generation.

        Returns a dict with numpy int arrays shaped ``[PE][CF]``:
        ``scale``, ``bias``, ``shift`` plus scalars ``shift_min``, ``shift_max`` and
        the operand widths ``s_width`` (scale), ``x_width`` (data).
        Raises ``ValueError`` for the same out-of-range conditions the RTL
        asserts (``$error``/``$finish``), so failures surface at build time.
        """
        pe = self.get_nodeattr("PE")
        num_channels = self.get_nodeattr("NumChannels")
        cf = num_channels // pe

        odt = self.get_output_datatype()
        k = self.get_core_input_bitwidth()
        n = odt.bitwidth()

        s_width, x_width = self._derive_mul_widths(version, k)

        # scale and bias: flat per-channel or scalar arrays (see get_scale/get_bias)
        if scale.size == 1:
            scale = np.full(num_channels, scale.item(), dtype=np.float32)
        if bias.size == 1:
            bias = np.full(num_channels, bias.item(), dtype=np.float32)
        # [PE][CF] layout, matching requant_rtl.generate_hdl
        scale = scale.astype(np.float32).reshape(cf, pe).T
        bias = bias.astype(np.float32).reshape(cf, pe).T

        # channels with a constant output, as is_const in requant.sv
        exponent = ((scale.view(np.uint32) >> 23) & 0xFF).astype(np.int64) - 127
        base_shift = (s_width - 2) - exponent
        is_const = (s_width + x_width + 1 < base_shift + n) & (exponent + k < 0)
        live = base_shift[~is_const & (base_shift >= 0)]
        const_shift = int(live.min()) if live.size else 0

        scale_fixed = np.zeros((pe, cf), dtype=object)
        bias_fixed = np.zeros((pe, cf), dtype=object)
        shift_arr = np.zeros((pe, cf), dtype=object)

        for p in range(pe):
            for c in range(cf):
                sc_val = scale[p][c]
                bs_val = bias[p][c]
                s_bits = int(np.float32(sc_val).view(np.uint32))
                b_bits = int(np.float32(bs_val).view(np.uint32))

                # Decomposed scale: sm = {1'b1, mant[22:0], 1'b0} (25 bits, *2^-24)
                sm = (1 << 24) | ((s_bits & 0x7FFFFF) << 1)
                se = ((s_bits >> 23) & 0xFF) - 127
                sign_s = (s_bits >> 31) & 1

                # Decomposed bias: bm = {1'b1, mant[22:0]} (24 bits, *2^-23)
                bm = (1 << 23) | (b_bits & 0x7FFFFF)
                be = ((b_bits >> 23) & 0xFF) - 127
                sign_b = (b_bits >> 31) & 1

                shift = const_shift if is_const[p][c] else (s_width - 2) - se
                if shift < 0:
                    raise ValueError(
                        f"{self.onnx_node.name}: Scale {sc_val} is too large "
                        f"for the output precision."
                    )
                if s_width + x_width + 1 < shift + n:
                    raise ValueError(
                        f"{self.onnx_node.name}: Scale {sc_val} is too small "
                        f"for the output precision."
                    )

                # Mantissa into product datapath
                sm >>= 25 - s_width
                scale_mag = ((sm >> 1) & ((1 << 24) - 1)) + (sm & 1)
                p_scale = -scale_mag if sign_s else scale_mag
                if is_const[p][c]:
                    p_scale = 0

                # Align bias mantissa into product datapath
                if be > (x_width - n):
                    raise ValueError(
                        f"{self.onnx_node.name}: Bias {bs_val} overflows the " f"output range."
                    )
                bias_shift = be - (23 - shift)
                if bias_shift < -24:
                    bias_mag = 0
                elif bias_shift < 0:
                    bias_mag = bm >> (-bias_shift)
                else:
                    bias_mag = bm << bias_shift
                p_bias = -bias_mag if sign_b else bias_mag
                # Rounding (round-half-up constant folded into the bias)
                if shift > 0:
                    p_bias += 1 << (shift - 1)
                elif bias_shift < 0:
                    p_bias += (bm >> (-bias_shift - 1)) & 1

                scale_fixed[p][c] = p_scale
                bias_fixed[p][c] = p_bias
                shift_arr[p][c] = shift

        shift_flat = [int(shift_arr[p][c]) for p in range(pe) for c in range(cf)]
        return {
            "scale": scale_fixed,
            "bias": bias_fixed,
            "shift": shift_arr,
            "shift_min": min(shift_flat),
            "shift_max": max(shift_flat),
            "s_width": s_width,
            "x_width": x_width,
        }

    def infer_node_datatype(self, model: ModelWrapper) -> None:
        node = self.onnx_node
        idt = model.get_tensor_datatype(node.input[0])
        if idt != self.get_input_datatype():
            warn_str = "inputDataType changing for %s: %s -> %s " % (
                node.name,
                str(self.get_input_datatype().name),
                str(idt.name),
            )
            warnings.warn(warn_str)
        self.set_nodeattr("inputDataType", idt.name)
        # set output datatype from property
        odt = self.get_output_datatype()
        model.set_tensor_datatype(node.output[0], odt)

    def verify_node(self) -> None:
        pass

    def get_input_datatype(self, ind: int = 0) -> BaseDataType:
        """Returns FINN DataType of input."""
        if ind == 0:
            return DataType[self.get_nodeattr("inputDataType")]
        else:
            # Scale and bias are float
            return DataType["FLOAT32"]

    def get_output_datatype(self, ind: int = 0) -> BaseDataType:
        """Returns FINN DataType of output."""
        return DataType[self.get_nodeattr("outputDataType")]

    def get_normal_input_shape(self, ind: int = 0) -> tuple[int, ...]:
        """Returns input shape in format [N, H, W, C] or [N, C]."""
        num_input_vecs = self.get_nodeattr("numInputVectors")
        num_channels = self.get_nodeattr("NumChannels")
        return tuple(num_input_vecs + [num_channels])

    def get_normal_output_shape(self, ind: int = 0) -> tuple[int, ...]:
        """Returns output shape."""
        return self.get_normal_input_shape(0)

    def get_folded_input_shape(self, ind: int = 0) -> tuple[int, ...]:
        """Returns folded input shape."""
        if ind == 0:
            normal_shape = self.get_normal_input_shape(0)
            pe = self.get_nodeattr("PE")
            num_channels = self.get_nodeattr("NumChannels")
            fold = num_channels // pe
            return tuple(list(normal_shape[:-1]) + [fold, pe])
        else:
            return self.get_normal_input_shape(ind)

    def get_folded_output_shape(self, ind: int = 0) -> tuple[int, ...]:
        """Returns folded output shape."""
        return self.get_folded_input_shape(0)

    def get_exp_cycles(self) -> int:
        """Returns expected number of cycles for execution."""
        # single output: the base method returns the int count
        return cast(int, self.get_number_output_values())

    def execute_node(self, context: dict[str, np.ndarray], graph: GraphProto) -> None:
        """Execute the requant operation."""
        node = self.onnx_node
        x = context[node.input[0]]

        # Get scale and bias
        scale = (
            self.get_scale(graph.model)
            if hasattr(graph, "model")
            else context.get(node.input[1], np.array([1.0]))
        )
        bias = (
            self.get_bias(graph.model)
            if hasattr(graph, "model")
            else context.get(node.input[2], np.array([0.0]))
        )

        # Get output range from output datatype
        odt = self.get_output_datatype()
        narrow = self.get_nodeattr("narrow")
        signed = 1 if odt.signed() else 0
        bitwidth = odt.bitwidth()
        min_val = min_int(signed, narrow, bitwidth)
        max_val = max_int(signed, narrow, bitwidth)

        # Apply requantization: clip(round(x * scale + bias), min, max)
        # Use floor(x + 0.5) for round-half-up, not np.round which uses banker's rounding
        x_scaled = x * scale + bias
        x_rounded = np.floor(x_scaled + 0.5)
        x_clipped = np.clip(x_rounded, min_val, max_val)

        context[node.output[0]] = x_clipped.astype(np.float32)

    def get_instream_width(self, ind: int = 0) -> int:
        """Returns input stream width."""
        if ind == 0:
            pe: int = self.get_nodeattr("PE")
            idt = self.get_input_datatype(0)
            return pe * idt.bitwidth()
        else:
            # Scale and bias (inputs 1, 2) are embedded, not streamed
            return 0

    def get_outstream_width(self, ind: int = 0) -> int:
        """Returns output stream width."""
        pe: int = self.get_nodeattr("PE")
        odt = self.get_output_datatype()
        return pe * odt.bitwidth()

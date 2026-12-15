# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import numpy as np
import os
from collections.abc import Sequence
from onnx import GraphProto, NodeProto
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.util.basic import roundup_to_integer_multiple
from typing import TYPE_CHECKING, Any, SupportsInt

from finn import resources
from finn.custom_op.fpgadataflow.requant import Requant, float32_literal
from finn.custom_op.fpgadataflow.rtlbackend import RTLBackend
from finn.util.basic import (
    DSP_VERSIONS,
    fifo_rtl_files,
    make_build_dir,
    resolve_dsp_block,
    tcl_list,
)
from finn.util.data_packing import npy_to_rtlsim_input, rtlsim_output_to_npy
from finn.util.mlo import mlo_set_select_bits

if TYPE_CHECKING:
    from finn.transformation.fpgadataflow.loop_rolling import LoopBodyInputType


def _twos(value: SupportsInt, width: int) -> int:
    """Return the ``width``-bit two's-complement representation of ``value``."""
    return int(value) & ((1 << width) - 1)


def _sv_shortreal_array(arr: np.ndarray) -> str:
    """A [PE][CF] array as a SystemVerilog shortreal array literal, every element
    exact in float32."""
    rows = ["'{" + ", ".join(float32_literal(v) for v in row) + "}" for row in arr]
    return "'{" + ", ".join(rows) + "}"


def _clog2(n: int) -> int:
    """Ceil(log2(n)) matching Verilog ``$clog2`` for n >= 1."""
    return (n - 1).bit_length()


class Requant_rtl(Requant, RTLBackend):
    """RTL backend for Requant operation using finn-rtllib/requant."""

    def __init__(self, onnx_node: NodeProto, **kwargs: Any) -> None:
        super().__init__(onnx_node, **kwargs)

    def get_nodeattr_types(self) -> dict[str, Any]:
        my_attrs = {}
        my_attrs.update(Requant.get_nodeattr_types(self))
        my_attrs.update(RTLBackend.get_nodeattr_types(self))
        my_attrs.update(
            {
                # memory mode for the scale/bias parameters
                # internal_embedded: constant-folded into the datapath (default)
                # internal_decoupled: streamed from a unified on-chip memstream
                "mem_mode": (
                    "s",
                    False,
                    "internal_embedded",
                    {"internal_embedded", "internal_decoupled"},
                ),
                "runtime_writeable_weights": ("i", False, 0, {0, 1}),
                # DSP generation of the target part, which fixes the core's operand
                # widths. Set by SpecializeLayers from the part ("": not specialized).
                "dsp_block": ("s", False, "", {"", "DSP48E1", "DSP48E2", "DSP58"}),
            }
        )
        return my_attrs

    def adapt_for_loop_body(self, input_types: Sequence[LoopBodyInputType]) -> None:
        """Adapt Requant_rtl for loop body (MLO) execution.

        Requant's default ``mem_mode`` is ``internal_embedded``, which
        constant-folds scale/bias into the SV datapath and therefore cannot vary
        per loop iteration. When LoopRolling flags this node for MLO (it sets
        ``mlo_max_iter`` on the consumer of each per-iteration PARAMETER input),
        switch to ``internal_decoupled`` so scale+bias are streamed from the
        unified param memstream instead (mirrors DotProd_rtl's
        switch to external_mem, but with Requant's own decoupled target
        mode). Gate on the per-node
        ``mlo_max_iter`` signal rather than the positional ``input_types``.
        """
        if self.get_nodeattr("mlo_max_iter") > 0:
            self.set_nodeattr("mem_mode", "internal_decoupled")

    def _mlo_set_bits_padded(self) -> int:
        """Byte-padded width of the per-iteration set-select stream.

        Must match the FINNLoop stream_tap ``$DATA_WIDTH$``
        (``FINNLoop.generate_hdl_stream_tap``) so that the tap's ``m_axis`` connects cleanly to
        the ``in1_V`` set-select slave pin.
        """
        return mlo_set_select_bits(self.get_nodeattr("mlo_max_iter"))

    def get_verilog_top_module_intf_names(self) -> dict[str, list[Any]]:
        """Interface names for the Requant top module.

        Base case exposes only the activation stream ``in0_V`` and output
        ``out0_V`` (scale/bias are internal to the decoupled hierarchy). In MLO
        mode one extra set-select slave pin ``in1_V`` is appended; it is driven
        by a FINNLoop stream_tap and selects the active parameter set in the
        unified param memstream.
        """
        intf_names: dict[str, list[Any]] = {"clk": ["ap_clk"], "rst": ["ap_rst_n"]}
        intf_names["s_axis"] = [("in0_V", self.get_instream_width_padded(0))]
        if (
            self.get_nodeattr("mlo_max_iter") > 0
            and self.get_nodeattr("mem_mode") == "internal_decoupled"
        ):
            set_bits_padded = self._mlo_set_bits_padded()
            intf_names["s_axis"] += [
                ("in1_V", set_bits_padded),
            ]
        intf_names["m_axis"] = [("out0_V", self.get_outstream_width_padded(0))]
        intf_names["aximm"] = []
        intf_names["axilite"] = []
        intf_names["ap_none"] = []
        return intf_names

    def _dsp_version(self, fpgapart: str | None = None) -> int:
        """The DSP version (requant.sv's VERSION) of this node's DSP block,
        see ``resolve_dsp_block``."""
        return DSP_VERSIONS[resolve_dsp_block(self, fpgapart)]

    def _derive_decoupled_widths(self, model: ModelWrapper, fpgapart: str | None) -> dict[str, Any]:
        """Derive the fixed-point stream layout for decoupled mode.

        Returns a dict with the decomposed params plus the per-lane and
        byte-aligned stream widths for the scale and bias parameter streams and
        the input/output data streams. All widths are consistent with the
        localparam derivation in ``requant_axi_decoupled.sv``.

        For FLOAT32 input the layout is trivial: one FP32 SCALE/BIAS pair per
        lane (64 bits), matching ``requantf_axi_decoupled.sv``
        (PARAMS_STREAM_WIDTH = PE*64, INPUT_STREAM_WIDTH = PE*32). No fixed-point
        decomposition/shift window is involved.
        """
        if self.get_input_datatype(0) == "FLOAT32":
            return self._derive_decoupled_widths_float(model)

        version = self._dsp_version(fpgapart)
        params = self.decompose_params(self.get_scale(model), self.get_bias(model), version)
        s_width = params["s_width"]
        x_width = params["x_width"]
        shift_min = params["shift_min"]
        shift_max = params["shift_max"]

        pe = self.get_nodeattr("PE")
        k = self.get_input_datatype(0).bitwidth()
        n = self.get_output_datatype().bitwidth()

        # In MLO mode the scale stream WIDTH and the core SHIFT_MIN/SHIFT_MAX are
        # baked once at generate_hdl time but must cover *every* loop iteration's
        # params. Since a valid shift is structurally bounded to
        # 0 <= shift <= s_width + x_width + 1 - n (see decompose_params, purely
        # datatype/version-derived), size the window to that worst case instead
        # of the per-layer [min, max]. This makes the layout iteration-invariant
        # and leaf-local (no cross-iteration knowledge needed).
        if self.get_nodeattr("mlo_max_iter") > 0:
            shift_min = 0
            shift_max = s_width + x_width + 1 - n

        bias_width = s_width + x_width
        shift_range = shift_max - shift_min + 1
        shift_width = max(1, _clog2(shift_range)) if shift_range > 1 else 1
        params_lane_width = s_width + shift_width + bias_width

        info = dict(params)
        info.update(
            {
                "version": version,
                "shift_min": shift_min,
                "shift_max": shift_max,
                "bias_width": bias_width,
                "shift_width": shift_width,
                "params_lane_width": params_lane_width,
                "in_stream_width": roundup_to_integer_multiple(pe * k, 8),
                "out_stream_width": roundup_to_integer_multiple(pe * n, 8),
                "params_stream_width": roundup_to_integer_multiple(pe * params_lane_width, 8),
            }
        )
        return info

    def _derive_decoupled_widths_float(self, model: ModelWrapper) -> dict[str, Any]:
        """Decoupled stream layout for the FLOAT32 (requantf) datapath.

        Carries the [PE][CF] scale/bias so ``_pack_param_words`` can emit the raw
        FP32 pairs. Widths mirror ``requantf_axi_decoupled.sv``: one FP32
        SCALE/BIAS pair per lane (64 bits), FP32 data input (PE*32).
        """
        pe = self.get_nodeattr("PE")
        num_channels = self.get_nodeattr("NumChannels")
        cf = num_channels // pe
        n = self.get_output_datatype().bitwidth()

        scale = self.get_scale(model)
        bias = self.get_bias(model)
        if scale.size == 1:
            scale = np.full(num_channels, scale.item(), dtype=np.float32)
        if bias.size == 1:
            bias = np.full(num_channels, bias.item(), dtype=np.float32)
        scale_reshaped = scale.reshape(cf, pe).T  # [PE][CF]
        bias_reshaped = bias.reshape(cf, pe).T  # [PE][CF]

        return {
            "float": True,
            "scale": scale_reshaped,
            "bias": bias_reshaped,
            "params_lane_width": 64,
            "in_stream_width": pe * 32,
            "out_stream_width": roundup_to_integer_multiple(pe * n, 8),
            "params_stream_width": pe * 64,
        }

    def _pack_param_words(self, info: dict[str, Any]) -> list[int]:
        """Pack the decomposed params into per-fold stream words.

        All three fields (scale, shift-offset, bias) are packed into a single
        struct per PE lane. Lane 0 (pe=0) occupies the least significant bits.
        Returns a single list of ``CF`` Python integers.

        Per-lane layout (LSB to MSB):
            [S_WIDTH-1 : 0]                                        = SCALE (signed mantissa)
            [S_WIDTH+SHIFT_WIDTH-1 : S_WIDTH]                      = T (shift-SHIFT_MIN, unsigned)
            [S_WIDTH+SHIFT_WIDTH+BIAS_WIDTH-1 : S_WIDTH+SHIFT_WIDTH] = BIAS (signed)
        """
        if info.get("float"):
            return self._pack_param_words_float(info)

        pe = self.get_nodeattr("PE")
        num_channels = self.get_nodeattr("NumChannels")
        cf = num_channels // pe

        scale = info["scale"]
        bias = info["bias"]
        shift = info["shift"]
        shift_min = info["shift_min"]
        s_width = info["s_width"]
        shift_width = info["shift_width"]
        bias_width = info["bias_width"]
        params_lane_width = info["params_lane_width"]

        params_words = []
        for c in range(cf):
            p_word = 0
            for p in range(pe):
                t_off = int(shift[p][c]) - shift_min
                # Pack: { BIAS[BIAS_WIDTH], T[SHIFT_WIDTH], SCALE[S_WIDTH] }
                lane = (
                    (_twos(bias[p][c], bias_width) << (s_width + shift_width))
                    | (_twos(t_off, shift_width) << s_width)
                    | _twos(scale[p][c], s_width)
                )
                p_word |= lane << (p * params_lane_width)
            params_words.append(p_word)
        return params_words

    def _pack_param_words_float(self, info: dict[str, Any]) -> list[int]:
        """Pack raw FP32 scale/bias pairs into per-fold stream words.

        Per-lane layout (LSB to MSB), matching ``requantf_decoupled.sv``
        ``pdat[pe][0]=SCALE``, ``pdat[pe][1]=BIAS``:
            [31 : 0]  = SCALE (FP32 bits)
            [63 : 32] = BIAS  (FP32 bits, pre-adjusted)
        Lane 0 (pe=0) occupies the least significant 64 bits.

        Unlike the embedded requantf core, ``requantf_decoupled.sv`` does NOT add
        BIAS_ADJ internally; its header requires the feeder to pre-adjust the
        bias, so the round/sign offset is applied here:
            unsigned: bias' = bias + 0.5
            signed:   bias' = bias + 2^(N-1) + 0.5
        """
        pe = self.get_nodeattr("PE")
        num_channels = self.get_nodeattr("NumChannels")
        cf = num_channels // pe
        odt = self.get_output_datatype()
        n = odt.bitwidth()

        scale = info["scale"]
        bias = info["bias"]
        bias_adj = (2.0 ** (n - 1) + 0.5) if odt.signed() else 0.5

        def fp32_bits(v: float) -> int:
            return int(np.float32(v).view(np.uint32))

        params_words = []
        for c in range(cf):
            p_word = 0
            for p in range(pe):
                bias_p = float(bias[p][c]) + bias_adj
                lane = (fp32_bits(bias_p) << 32) | fp32_bits(scale[p][c])
                p_word |= lane << (p * 64)
            params_words.append(p_word)
        return params_words

    @staticmethod
    def _write_memblock(path: str, words: Sequence[int], stream_width: int) -> None:
        """Write memstream init .dat: one hex word per line, zero-padded."""
        hex_digits = stream_width // 4
        with open(path, "w") as f:
            for w in words:
                f.write("{:0{}x}\n".format(int(w), hex_digits))

    def generate_params(self, model: ModelWrapper, path: str, fpgapart: str | None = None) -> None:
        """Emit the unified decoupled memstream init file for the current params.

        Writes ``params_memblock.dat`` into ``path`` for the scale/bias
        currently attached to this node in ``model``. Used both by standalone
        decoupled generation and, per loop iteration, by
        ``FINNLoop.generate_params`` (which sets the per-iteration initializers
        before calling this). ``fpgapart`` is required to resolve the DSP version
        so the fixed-point layout matches the elaborated core.
        """
        assert fpgapart is not None, "Requant_rtl.generate_params requires fpgapart"
        info = self._derive_decoupled_widths(model, fpgapart)
        params_words = self._pack_param_words(info)
        self._write_memblock(
            os.path.join(path, "params_memblock.dat"),
            params_words,
            info["params_stream_width"],
        )

    def generate_hdl(self, model: ModelWrapper, fpgapart: str, clk: float) -> None:
        """Generate RTL code for the requant operation."""
        code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen")
        if code_gen_dir == "":
            code_gen_dir = make_build_dir("requant_rtl_ipgen_")
            self.set_nodeattr("code_gen_dir_ipgen", code_gen_dir)

        self._dsp_version(fpgapart)  # check against, or record, the target part
        mem_mode = self.get_nodeattr("mem_mode")
        if mem_mode == "internal_embedded":
            if self.get_input_datatype(0) == "FLOAT32":
                self._generate_hdl_embedded_float(model, fpgapart, clk, code_gen_dir)
            else:
                self._generate_hdl_embedded(model, fpgapart, clk, code_gen_dir)
        elif mem_mode == "internal_decoupled":
            self._generate_hdl_decoupled(model, fpgapart, clk, code_gen_dir)
        else:
            raise ValueError(f"{self.onnx_node.name}: unsupported mem_mode {mem_mode}.")

        # set ipgen_path and ip_path so that HLS-Synth transformation
        # and stitch ip transformation do not complain
        self.set_nodeattr("ipgen_path", code_gen_dir)
        self.set_nodeattr("ip_path", code_gen_dir)

    def _generate_hdl_embedded(
        self, model: ModelWrapper, fpgapart: str, clk: float, code_gen_dir: str
    ) -> None:
        """Embedded mode: constant-fold scale/bias into the SV datapath."""
        # Get parameters
        pe = self.get_nodeattr("PE")
        num_channels = self.get_nodeattr("NumChannels")
        cf = num_channels // pe  # Channel fold

        idt = self.get_input_datatype(0)
        odt = self.get_output_datatype()
        k = idt.bitwidth()  # Input precision
        n = odt.bitwidth()  # Output precision

        version = self._dsp_version(fpgapart)

        # Get scale and bias from model
        scale = self.get_scale(model)
        bias = self.get_bias(model)

        # Broadcast scalar scale/bias to all channels if needed
        if scale.size == 1:
            scale = np.full(num_channels, scale.item(), dtype=np.float32)
        if bias.size == 1:
            bias = np.full(num_channels, bias.item(), dtype=np.float32)

        # Reshape for PE interleaving: [PE][CF]
        # The RTL expects scales and biases in [PE][CF] layout
        scale_reshaped = scale.reshape(cf, pe).T  # [PE][CF]
        bias_reshaped = bias.reshape(cf, pe).T  # [PE][CF]

        scales_sv = _sv_shortreal_array(scale_reshaped)
        biases_sv = _sv_shortreal_array(bias_reshaped)

        # Calculate stream widths (byte-aligned)
        in_stream_width = ((pe * k + 7) // 8) * 8
        out_stream_width = ((pe * n + 7) // 8) * 8

        top_module_name = self.get_verilog_top_module_name()
        rtllib_dir = resources.join("rtllib", "requant/hdl/")

        # Generate SystemVerilog implementation module (with _impl suffix)
        sv_template_path = rtllib_dir + "requant_wrapper_template.sv"
        with open(sv_template_path, "r") as f:
            sv_template = f.read()

        sv_code = sv_template
        sv_code = sv_code.replace("$TOP_MODULE_NAME$", top_module_name)
        sv_code = sv_code.replace("$VERSION$", str(version))
        sv_code = sv_code.replace("$K$", str(k))
        sv_code = sv_code.replace("$N$", str(n))
        sv_code = sv_code.replace("$C$", str(num_channels))
        sv_code = sv_code.replace("$PE$", str(pe))
        sv_code = sv_code.replace("$SCALES$", scales_sv)
        sv_code = sv_code.replace("$BIASES$", biases_sv)
        sv_code = sv_code.replace("$SIGNED_OUT$", str(int(odt.signed())))
        sv_code = sv_code.replace("$SIGNED_IN$", str(int(idt.signed())))
        sv_code = sv_code.replace("$IN_STREAM_WIDTH$", str(in_stream_width))
        sv_code = sv_code.replace("$OUT_STREAM_WIDTH$", str(out_stream_width))

        sv_output_path = os.path.join(code_gen_dir, top_module_name + "_impl.sv")
        with open(sv_output_path, "w") as f:
            f.write(sv_code)

        # Generate Verilog stub wrapper (for IP packaging - must be .v)
        v_template_path = rtllib_dir + "requant_wrapper_template.v"
        with open(v_template_path, "r") as f:
            v_template = f.read()

        v_code = v_template
        v_code = v_code.replace("$TOP_MODULE_NAME$", top_module_name)
        v_code = v_code.replace("$IN_STREAM_WIDTH$", str(in_stream_width))
        v_code = v_code.replace("$OUT_STREAM_WIDTH$", str(out_stream_width))

        v_output_path = os.path.join(code_gen_dir, top_module_name + ".v")
        with open(v_output_path, "w") as f:
            f.write(v_code)

        self.set_nodeattr("gen_top_module", top_module_name)

    def _generate_hdl_embedded_float(
        self, model: ModelWrapper, fpgapart: str, clk: float, code_gen_dir: str
    ) -> None:
        """Embedded mode, FLOAT32 input: constant-fold scale/bias into requantf.

        Mirrors ``_generate_hdl_embedded`` but targets the requantf core: FP32
        input (in_stream_width = PE*32), no VERSION/K, and the raw scale/bias are
        passed straight through (requantf_axi applies the round/sign BIAS_ADJ
        internally, same as the compile-time requantf.sv path).
        """
        pe = self.get_nodeattr("PE")
        num_channels = self.get_nodeattr("NumChannels")
        cf = num_channels // pe  # Channel fold

        odt = self.get_output_datatype()
        n = odt.bitwidth()  # Output precision

        # Get scale and bias from model
        scale = self.get_scale(model)
        bias = self.get_bias(model)

        # Broadcast scalar scale/bias to all channels if needed
        if scale.size == 1:
            scale = np.full(num_channels, scale.item(), dtype=np.float32)
        if bias.size == 1:
            bias = np.full(num_channels, bias.item(), dtype=np.float32)

        # Reshape for PE interleaving: [PE][CF]
        scale_reshaped = scale.reshape(cf, pe).T  # [PE][CF]
        bias_reshaped = bias.reshape(cf, pe).T  # [PE][CF]

        scales_sv = _sv_shortreal_array(scale_reshaped)
        biases_sv = _sv_shortreal_array(bias_reshaped)

        # Calculate stream widths (byte-aligned); FP32 input -> PE*32
        in_stream_width = ((pe * 32 + 7) // 8) * 8
        out_stream_width = ((pe * n + 7) // 8) * 8

        top_module_name = self.get_verilog_top_module_name()
        rtllib_dir = resources.join("rtllib", "requantf/hdl/nonlin/")

        # Generate SystemVerilog implementation module (with _impl suffix)
        sv_template_path = rtllib_dir + "requantf_wrapper_template.sv"
        with open(sv_template_path, "r") as f:
            sv_template = f.read()

        sv_code = sv_template
        sv_code = sv_code.replace("$TOP_MODULE_NAME$", top_module_name)
        sv_code = sv_code.replace("$N$", str(n))
        sv_code = sv_code.replace("$C$", str(num_channels))
        sv_code = sv_code.replace("$PE$", str(pe))
        sv_code = sv_code.replace("$SCALES$", scales_sv)
        sv_code = sv_code.replace("$BIASES$", biases_sv)
        sv_code = sv_code.replace("$SIGNED_OUT$", str(int(odt.signed())))
        sv_code = sv_code.replace("$IN_STREAM_WIDTH$", str(in_stream_width))
        sv_code = sv_code.replace("$OUT_STREAM_WIDTH$", str(out_stream_width))

        sv_output_path = os.path.join(code_gen_dir, top_module_name + "_impl.sv")
        with open(sv_output_path, "w") as f:
            f.write(sv_code)

        # Generate Verilog stub wrapper (for IP packaging - must be .v)
        v_template_path = rtllib_dir + "requantf_wrapper_template.v"
        with open(v_template_path, "r") as f:
            v_template = f.read()

        v_code = v_template
        v_code = v_code.replace("$TOP_MODULE_NAME$", top_module_name)
        v_code = v_code.replace("$IN_STREAM_WIDTH$", str(in_stream_width))
        v_code = v_code.replace("$OUT_STREAM_WIDTH$", str(out_stream_width))

        v_output_path = os.path.join(code_gen_dir, top_module_name + ".v")
        with open(v_output_path, "w") as f:
            f.write(v_code)

        self.set_nodeattr("gen_top_module", top_module_name)

    def _generate_hdl_decoupled(
        self, model: ModelWrapper, fpgapart: str, clk: float, code_gen_dir: str
    ) -> None:
        """Decoupled mode: stream params from a unified param memstream.

        Integer input: the float->fixed-point decomposition is done in Python
        (``decompose_params``); the per-channel words are packed into a single
        struct-based stream and the core is elaborated with the worst-case
        SHIFT_MIN/SHIFT_MAX window instead of embedded params.

        FLOAT32 input (requantf): the stream carries one raw FP32 SCALE/BIAS pair
        per lane (PE*64). Only the template substitution + rtllib_dir fork here;
        the memstream generation, param packing and IPI wiring are the same
        shared, port-name-driven code path as the integer decoupled variant.
        """
        info = self._derive_decoupled_widths(model, fpgapart)

        pe = self.get_nodeattr("PE")
        num_channels = self.get_nodeattr("NumChannels")
        cf = num_channels // pe
        n = self.get_output_datatype().bitwidth()

        top_module_name = self.get_verilog_top_module_name()
        odt = self.get_output_datatype()

        if self.get_input_datatype(0) == "FLOAT32":
            rtllib_dir = resources.join("rtllib", "requantf/hdl/nonlin/")
            template_name = "requantf_wrapper_decoupled_template.v"
            subst = {
                "$TOP_MODULE_NAME$": top_module_name,
                "$N$": str(n),
                "$C$": str(num_channels),
                "$PE$": str(pe),
                "$SIGNED_OUT$": str(int(odt.signed())),
            }
        else:
            idt = self.get_input_datatype(0)
            rtllib_dir = resources.join("rtllib", "requant/hdl/")
            template_name = "requant_wrapper_decoupled_template.v"
            subst = {
                "$TOP_MODULE_NAME$": top_module_name,
                "$VERSION$": str(info["version"]),
                "$K$": str(idt.bitwidth()),
                "$N$": str(n),
                "$C$": str(num_channels),
                "$PE$": str(pe),
                "$SHIFT_MIN$": str(info["shift_min"]),
                "$SHIFT_MAX$": str(info["shift_max"]),
                "$SIGNED_OUT$": str(int(odt.signed())),
                "$SIGNED_IN$": str(int(idt.signed())),
            }

        # Verilog wrapper (.v) for IP packaging
        with open(rtllib_dir + template_name, "r") as f:
            v_code = f.read()
        for key, val in subst.items():
            v_code = v_code.replace(key, val)
        with open(os.path.join(code_gen_dir, top_module_name + ".v"), "w") as f:
            f.write(v_code)

        self.set_nodeattr("gen_top_module", top_module_name)

        # Emit memstream init file (.dat) via the shared generate_params path,
        # plus the packed words as .npy for standalone rtlsim.
        self.generate_params(model, code_gen_dir, fpgapart)
        params_words = self._pack_param_words(info)
        np.save(
            os.path.join(code_gen_dir, "params_words.npy"),
            np.array(params_words, dtype=object),
        )

        # Emit the unified memstream wrapper (params = scale + shift + bias)
        node_name = self.onnx_node.name
        self.generate_hdl_memstream(
            fpgapart,
            clk,
            name=node_name + "_params",
            depth=cf,
            width=info["params_stream_width"],
            init_file=os.path.join(code_gen_dir, "params_memblock.dat"),
            ram_style="auto",
        )

    def get_rtl_file_list(self, abspath: bool = False) -> list[str]:
        """Return list of RTL files needed for this node."""
        code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen")

        top_module = self.get_nodeattr("gen_top_module")
        if top_module == "":
            top_module = self.get_verilog_top_module_name()

        decoupled = self.get_nodeattr("mem_mode") == "internal_decoupled"

        if self.get_input_datatype(0) == "FLOAT32":
            # requantf core (DSPFP32 via fmaf); Versal only.
            rtllib_dir = resources.join("rtllib", "requantf/hdl/")
            if decoupled:
                rtl_files = [
                    rtllib_dir + "nonlin/requantf_decoupled.sv",
                    rtllib_dir + "nonlin/requantf_axi_decoupled.sv",
                    rtllib_dir + "arith/fmaf.sv",
                    # generated Verilog wrapper (directly instantiates the SV core)
                    os.path.join(code_gen_dir, top_module + ".v"),
                ] + fifo_rtl_files()
            else:
                rtl_files = [
                    rtllib_dir + "nonlin/requantf.sv",
                    rtllib_dir + "nonlin/requantf_axi.sv",
                    rtllib_dir + "arith/fmaf.sv",
                    # generated SystemVerilog impl + Verilog stub wrapper
                    os.path.join(code_gen_dir, top_module + "_impl.sv"),
                    os.path.join(code_gen_dir, top_module + ".v"),
                ] + fifo_rtl_files()
        else:
            rtllib_dir = resources.join("rtllib", "requant/hdl/")
            if decoupled:
                rtl_files = [
                    rtllib_dir + "requant_decoupled.sv",
                    rtllib_dir + "requant_axi_decoupled.sv",
                    # generated Verilog wrapper (directly instantiates the SV core)
                    os.path.join(code_gen_dir, top_module + ".v"),
                ] + fifo_rtl_files()
            else:
                rtl_files = [
                    rtllib_dir + "requant.sv",
                    rtllib_dir + "requant_axi.sv",
                    # generated SystemVerilog impl + Verilog stub wrapper
                    os.path.join(code_gen_dir, top_module + "_impl.sv"),
                    os.path.join(code_gen_dir, top_module + ".v"),
                ] + fifo_rtl_files()

        if abspath:
            return rtl_files
        else:
            return [os.path.basename(f) for f in rtl_files]

    def code_generation_ipi(self) -> list[str]:
        """Return the Vivado IPI Tcl commands that instantiate this node."""
        if self.get_nodeattr("mem_mode") == "internal_decoupled":
            return self._code_generation_ipi_decoupled()

        sourcefiles = self.get_rtl_file_list(abspath=True)

        cmd = []
        for f in sourcefiles:
            cmd += ["add_files -norecurse %s" % tcl_list(f)]
        cmd += [
            "create_bd_cell -type module -reference %s %s"
            % (self.get_nodeattr("gen_top_module"), self.onnx_node.name)
        ]
        return cmd

    def _code_generation_ipi_decoupled(self) -> list[str]:
        """Instantiate the decoupled core plus the unified param memstream."""
        node_name = self.onnx_node.name
        top_module = self.get_nodeattr("gen_top_module")
        code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen")

        cmd = []

        # Hierarchy with external data in/out pins (params are internal)
        cmd.append("create_bd_cell -type hier %s" % node_name)
        cmd.append("create_bd_pin -dir I -type clk /%s/ap_clk" % node_name)
        cmd.append("create_bd_pin -dir I -type rst /%s/ap_rst_n" % node_name)
        cmd.append(
            "create_bd_intf_pin -mode Master "
            "-vlnv xilinx.com:interface:axis_rtl:1.0 /%s/out0_V" % node_name
        )
        cmd.append(
            "create_bd_intf_pin -mode Slave "
            "-vlnv xilinx.com:interface:axis_rtl:1.0 /%s/in0_V" % node_name
        )

        # MLO: expose per-iteration set-select slave pin for the unified param
        # memstream (in1_V). This carries the memstream set index driven by the
        # FINNLoop stream-tap graph; standalone (SETS=1) leaves it absent.
        mlo = self.get_nodeattr("mlo_max_iter") > 0
        if mlo:
            cmd.append(
                "create_bd_intf_pin -mode Slave "
                "-vlnv xilinx.com:interface:axis_rtl:1.0 /%s/in1_V" % node_name
            )

        # Compute core
        for f in self.get_rtl_file_list(abspath=True):
            cmd.append("add_files -norecurse %s" % tcl_list(f))
        cmd.append(
            "create_bd_cell -type module -reference %s /%s/%s" % (top_module, node_name, node_name)
        )
        cmd.append(
            "connect_bd_net [get_bd_pins %s/ap_clk] [get_bd_pins %s/%s/ap_clk]"
            % (node_name, node_name, node_name)
        )
        cmd.append(
            "connect_bd_net [get_bd_pins %s/ap_rst_n] [get_bd_pins %s/%s/ap_rst_n]"
            % (node_name, node_name, node_name)
        )
        cmd.append(
            "connect_bd_intf_net [get_bd_intf_pins %s/in0_V] "
            "[get_bd_intf_pins %s/%s/in0_V]" % (node_name, node_name, node_name)
        )
        cmd.append(
            "connect_bd_intf_net [get_bd_intf_pins %s/out0_V] "
            "[get_bd_intf_pins %s/%s/out0_V]" % (node_name, node_name, node_name)
        )

        # Shared memstream sources
        axi_dir = resources.join("rtllib", "axi/hdl/")
        ms_dir = resources.join("rtllib", "memstream/hdl/")
        for f in [axi_dir + "axilite.sv", ms_dir + "memstream_axi.sv", ms_dir + "memstream.sv"]:
            cmd.append("add_files -norecurse %s" % tcl_list(f))

        # Unified param memstreamer feeding the core's s_params_V port.
        # In MLO mode the external set-select pin (in1_V) drives the
        # memstreamer's s_axis_0; standalone leaves s_axis_0 unwired (SETS=1).
        suffix = "_params"
        core_port = "s_params_V"
        ext_pin = "in1_V"

        # Discover the generated wrapper by suffix rather than reconstructing
        # from node_name: inside a FINNLoop body the node is renamed between
        # generate_hdl (files carry the loop-prefixed name) and ipi time, so
        # the module name lives in gen_top_module / the filename, not in
        # self.onnx_node.name.
        file_suffix = suffix + "_memstream_wrapper.v"
        wrapper_fname = None
        for fname in os.listdir(code_gen_dir):
            if fname.endswith(file_suffix):
                wrapper_fname = fname
        assert wrapper_fname is not None, "Requant decoupled: could not find %s in %s" % (
            file_suffix,
            code_gen_dir,
        )
        wrapper_file = os.path.join(code_gen_dir, wrapper_fname)
        cmd.append("add_files -norecurse %s" % wrapper_file)
        strm_mod = wrapper_fname[:-2]
        strm_inst = node_name + suffix + "_wstrm"
        cmd.append(
            "create_bd_cell -type hier -reference %s /%s/%s" % (strm_mod, node_name, strm_inst)
        )
        cmd.append(
            "connect_bd_net [get_bd_pins %s/ap_clk] [get_bd_pins %s/%s/ap_clk]"
            % (node_name, node_name, strm_inst)
        )
        cmd.append(
            "connect_bd_net [get_bd_pins %s/ap_clk] [get_bd_pins %s/%s/ap_clk2x]"
            % (node_name, node_name, strm_inst)
        )
        cmd.append(
            "connect_bd_net [get_bd_pins %s/ap_rst_n] [get_bd_pins %s/%s/ap_rst_n]"
            % (node_name, node_name, strm_inst)
        )
        cmd.append(
            "connect_bd_intf_net [get_bd_intf_pins %s/%s/m_axis_0] "
            "[get_bd_intf_pins %s/%s/%s]" % (node_name, strm_inst, node_name, node_name, core_port)
        )
        if mlo:
            cmd.append(
                "connect_bd_intf_net [get_bd_intf_pins %s/%s] "
                "[get_bd_intf_pins %s/%s/s_axis_0]" % (node_name, ext_pin, node_name, strm_inst)
            )

        cmd.append("save_bd_design")
        return cmd

    def execute_node(self, context: dict[str, np.ndarray], graph: GraphProto) -> None:
        """Execute the node, using RTL simulation if exec_mode is rtlsim."""
        mode = self.get_nodeattr("exec_mode")
        if mode == "rtlsim":
            node = self.onnx_node
            code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen")
            decoupled = self.get_nodeattr("mem_mode") == "internal_decoupled"

            # Process input 0 (data tensor)
            inp = node.input[0]
            exp_ishape = tuple(self.get_normal_input_shape(0))
            folded_ishape = self.get_folded_input_shape(0)
            inp_val = context[inp]
            assert str(inp_val.dtype) == "float32", "Input datatype is not float32"
            assert inp_val.shape == exp_ishape, "Input shape doesn't match expected shape."
            export_idt = self.get_input_datatype(0)

            reshaped_input = inp_val.reshape(folded_ishape)
            np.save(os.path.join(code_gen_dir, "input_0.npy"), reshaped_input)
            nbits = self.get_instream_width(0)
            rtlsim_inp = npy_to_rtlsim_input(
                "{}/input_0.npy".format(code_gen_dir), export_idt, nbits
            )

            io_dict: dict[str, dict[str, Any]] = {
                "inputs": {"in0": rtlsim_inp},
                "outputs": {"out0": []},
            }

            if decoupled:
                # A SETS>1 (MLO) memstream needs a per-iteration set-select
                # index on s_axis_0, which the standalone .npy streaming path
                # cannot supply. Such nodes must be executed via the stitched
                # FINNLoop rtlsim, which drives the set index in hardware.
                assert self.get_nodeattr("mlo_max_iter") == 0, (
                    "%s: standalone rtlsim cannot drive the set-select index; "
                    "a SETS>1 (MLO) Requant must be executed via FINNLoop." % node.name
                )
                # Feed the unified parameter stream alongside the data.
                # The memstream cycles CF words; replicate per input vector.
                params_words = list(
                    np.load(os.path.join(code_gen_dir, "params_words.npy"), allow_pickle=True)
                )
                num_vectors = int(np.prod(self.get_nodeattr("numInputVectors")))
                io_dict["inputs"]["s_params"] = [int(w) for w in params_words] * num_vectors

            sim = self.get_rtlsim()
            self.reset_rtlsim(sim)
            self.rtlsim_multi_io(sim, io_dict)
            self.close_rtlsim(sim)

            # Process output
            rtlsim_output = io_dict["outputs"]["out0"]
            odt = self.get_output_datatype(0)
            target_bits = odt.bitwidth()
            packed_bits = self.get_outstream_width(0)
            out_npy_path = "{}/output.npy".format(code_gen_dir)
            out_shape = self.get_folded_output_shape(0)
            rtlsim_output_to_npy(
                rtlsim_output, out_npy_path, odt, out_shape, packed_bits, target_bits
            )

            # Load and reshape output
            exp_oshape = tuple(self.get_normal_output_shape(0))
            output = np.load(out_npy_path)
            output = np.asarray([output], dtype=np.float32).reshape(*exp_oshape)
            context[node.output[0]] = output

            assert (
                context[node.output[0]].shape == exp_oshape
            ), "Output shape doesn't match expected shape."
        else:
            if self.get_input_datatype(0).is_integer():
                self._execute_node_integer(context)
            else:
                # Use base class Python execution
                Requant.execute_node(self, context, graph)

    def _execute_node_integer(self, context: dict[str, np.ndarray]) -> None:
        """Bit-exact model of requant.sv: clip((x * scale + bias) >> shift) on the
        fixed-point parameters from decompose_params for this node's DSP version."""
        node = self.onnx_node
        k = self.get_core_input_bitwidth()
        if self.get_nodeattr("dsp_block") == "" and k <= 18:
            # Up to 18 input bits, all DSP generations use the same operand widths
            # (see _derive_mul_widths), so a node built without SpecializeLayers
            # (e.g. by hand in a test graph) is still modelled exactly.
            version = DSP_VERSIONS["DSP48E1"]
        else:
            version = self._dsp_version()
        params = self.decompose_params(
            self._flat_param(context.get, 1, 1.0),
            self._flat_param(context.get, 2, 0.0),
            version,
        )
        # [PE][CF] -> channel cf * PE + pe, the order in which requant.sv rotates
        scale, bias, shift = (
            np.asarray(params[key], dtype=np.int64).T.reshape(-1)
            for key in ("scale", "bias", "shift")
        )
        x = context[node.input[0]].astype(np.int64)
        if k > params["x_width"]:
            # the core drops the low input bits that exceed its multiplier port
            x = x >> (k - params["x_width"])
        y = (x * scale + bias) >> shift
        odt = self.get_output_datatype()
        context[node.output[0]] = np.clip(y, odt.min(), odt.max()).astype(np.float32)

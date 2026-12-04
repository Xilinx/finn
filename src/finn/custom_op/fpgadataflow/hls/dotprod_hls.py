# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""HLS implementation of the DotProd layer: a dataflow composition of the
finn-hlslib kernels

    [crop<>] -> [pad<>] -> input_gen<> -> dotp<> / dotp_dw<> -> [input_gen<> -> crop<>]

configured by the layer's lowering: the input crop and pad stage, the read
nest, the dot products with embedded or streamed weights, and the output
reorder and crop of a transposed convolution. With several kernel positions
per beat (DotProd.uses_window), window<>() serves the dot products instead
of the read nest, and frame_window<>() cuts its beats into dot-product beats
(the width split) and marks the last beat of each dot product."""

import math
import numpy as np
from onnx import GraphProto
from qonnx.core.modelwrapper import ModelWrapper
from typing import Any

from finn.custom_op.fpgadataflow.dotprod import STREAMED_MEM_MODES, DotProd
from finn.custom_op.fpgadataflow.hlsbackend import HLSBackend
from finn.util.data_packing import hls_datatype_str
from finn.util.dotp_lowering import Border, FcLowering, Nest
from finn.util.resource_models import resolve_memory_style
from finn.util.weight_layout import to_hex

_RESOURCE = {"auto": "ap_resource_dflt", "lut": "ap_resource_lut", "dsp": "ap_resource_dsp"}

#: Frames the beats of window<>() for dotp(): a beat of KH x G kernel
#: positions has the bit image of R dot-product beats, lowest first (the
#: width split); every (S*R)-th dot-product beat completes a dot product.
#: The beat waits in a register shifted by a dot-product beat per cycle.
_FRAME_WINDOW = """
template<unsigned  S, unsigned  R, typename  TO, typename  TI>
void frame_window(hls::stream<TI> &src, hls::stream<flit_t<TO>> &dst) {
#pragma HLS pipeline II=1 style=flp
	static_assert(TI::width == R*TO::width, "A window beat must hold R dot-product beats.");
	static ap_uint<TI::width>  beat;
	static unsigned  r = 0;	// dot-product beat of the window beat
	static unsigned  j = 0;	// window beat of the dot product
#pragma HLS reset variable=r
#pragma HLS reset variable=j
	if(r != 0 || !src.empty()) {
		if(r == 0)  beat = ap_uint<TI::width>(src.read());
		bool const  next = r == R-1;
		bool const  last = next && j == S-1;
		dst.write(flit_t<TO>(last, TO(ap_uint<TO::width>(beat))));
		if(R > 1)  beat >>= TO::width;
		r = next? 0 : r+1;
		if(next)  j = last? 0 : j+1;
	}
}
"""


# Vitis HLS aggregates at most 4096 bits into one port: a wider weight tile
# enters as ap_uint and is cast into the tile tensor in the top.
AGGREGATE_MAX_W = 4096

_STREAM_CAST = """
template<typename  TO, typename  TI>
void stream_cast(hls::stream<TI> &src, hls::stream<TO> &dst) {
#pragma HLS pipeline II=1 style=flp
	TI  x;
	if(src.read_nb(x))  dst.write(TO(ap_uint<TO::width>(x)));
}
"""


def _split_border(b: Border) -> tuple[Border, Border]:
    """(crop, pad): the negative entries of a pad border as a crop, the
    positive ones as a pad."""
    crop = Border(*(max(0, -v) for v in b.onnx()))
    pad = Border(*(max(0, v) for v in b.onnx()))
    return crop, pad


# the widest ap_int of Vitis HLS (ap_int.h), taken by a streamed weight tile
AP_INT_MAX_W_STREAMED = 32768


class DotProd_hls(DotProd, HLSBackend):
    """DotProd composed of finn-hlslib dataflow kernels."""

    def get_nodeattr_types(self) -> dict[str, Any]:
        my_attrs = {
            # MAC resource of dotp(): let HLS decide, LUTs or DSPs
            "resType": ("s", False, "auto", {"auto", "lut", "dsp"}),
        }
        my_attrs.update(DotProd.get_nodeattr_types(self))
        my_attrs.update(HLSBackend.get_nodeattr_types(self))
        return my_attrs

    def get_config_errors(self) -> list[str]:
        errs = super().get_config_errors()
        if self.get_tile_height() > 1 or self.get_pixel_lanes() > 1:
            errs.append("the HLS backend has neither tiling nor pixel lanes")
        if self.get_nodeattr("mem_mode") == "external_mem":
            errs.append("mem_mode external_mem (fetch_weights) needs DotProd_rtl")
        return errs

    # -----------------------------------------------------------------------
    # Types and stages

    def _types(self) -> dict[str, str]:
        """Element and stream types of the generated code."""
        pe, simd = self.get_nodeattr("PE"), self.get_nodeattr("SIMD")
        ti = hls_datatype_str(self.get_input_datatype(0))
        tw = hls_datatype_str(self.get_input_datatype(1))
        to = hls_datatype_str(self.get_output_datatype())
        # dotp_dw() takes tensor<TI, SIMD, PE> beats; with SIMD = 1 they are
        # the bit image of the PE-channel input elements
        if self.get_lowering().lanes:
            feed = "tensor<%s, %d, %d>" % (ti, simd, pe)
        else:
            feed = "tensor<%s, %d>" % (ti, simd)
        tin = feed
        if self.uses_window() or not self.get_lowering().lanes:
            tin = "tensor<%s, %d>" % (ti, self.get_elem_channels())
        return {
            "TI": ti,
            "TA": to,
            "in": tin,
            "feed": feed,
            "wgt": "tensor<%s, %d, %d>" % (tw, pe, simd),
            "out": "tensor<%s, %d>" % (to, pe),
        }

    def _streamed(self) -> bool:
        return self.get_nodeattr("mem_mode") in STREAMED_MEM_MODES

    def _wide_weights(self) -> int:
        """Bits of a streamed weight tile beyond what Vitis HLS aggregates
        into a port (AGGREGATE_MAX_W), 0 otherwise."""
        if not self._streamed():
            return 0
        bits = self.get_weight_layout().tile_bits
        return bits if bits > AGGREGATE_MAX_W else 0

    def _pad_value(self, tin: str) -> str:
        """The pad element as a constructor argument, empty for zeros."""
        value = int(self.get_nodeattr("PadValue"))
        if value == 0:
            return ""
        idt = self.get_input_datatype(0)
        e, bits = self.get_elem_channels(), idt.bitwidth()
        word = 0
        for i in range(e):
            word |= (value & ((1 << bits) - 1)) << (i * bits)
        return ', %s(ap_uint<%d>("0x%s", 16))' % (tin, e * bits, to_hex([word], e * bits)[0])

    @staticmethod
    def _nest_args(nest: Nest) -> str:
        return ", ".join(str(a) for a in nest.template_args())

    # -----------------------------------------------------------------------
    # Code generation

    def global_includes(self) -> None:
        lw = self.get_lowering()
        includes = ['#include "dotp.hpp"', '#include "input_gen.hpp"']
        if self.uses_window():
            includes += ['#include "window.hpp"', _FRAME_WINDOW]
        if lw.pad.any():
            includes += ['#include "pad.hpp"', '#include "crop.hpp"']
        if lw.crop.any():
            includes.append('#include "crop.hpp"')
        if self.get_nodeattr("mem_mode") == "internal_embedded":
            includes.append('#include "params.h"')
        if self._wide_weights():
            includes.append(_STREAM_CAST)
        self.code_gen_dict["$GLOBALS$"] = list(dict.fromkeys(includes))

    def defines(self, var: str) -> None:
        errs = self.get_config_errors()
        if errs:
            raise ValueError(f"{self.onnx_node.name}: {'; '.join(errs)}")
        self.code_gen_dict["$DEFINES$"] = [
            "static constexpr unsigned  PE = %d;" % self.get_nodeattr("PE"),
            "static constexpr unsigned  SIMD = %d;" % self.get_nodeattr("SIMD"),
            "static constexpr unsigned  WMEM = %d;" % self.get_weight_layout().tiles,
        ]

    def strm_decl(self) -> None:
        t = self._types()
        decl = [
            'hls::stream<%s> in0_V ("in0_V");' % t["in"],
            'hls::stream<%s> out0_V ("out0_V");' % t["out"],
            'hls::stream<%s> strm0 ("strm0");' % t["out"],
        ]
        if self._streamed():
            decl.append('hls::stream<%s> in1_V ("in1_V");' % t["wgt"])
        self.code_gen_dict["$STREAMDECLARATIONS$"] = decl

    def docompute(self) -> None:
        t = self._types()
        lw = self.get_lowering()
        pe, simd = self.get_nodeattr("PE"), self.get_nodeattr("SIMD")
        lines: list[str] = []

        def stream(ttype: str, name: str) -> str:
            lines.append('static hls::stream<%s>  %s("%s");' % (ttype, name, name))
            lines.append("#pragma HLS stream depth=2 variable=%s" % name)
            return name

        # input crop (negative pads) and pad stage, frames of (H, W, CF) beats
        src = "in0_V"
        h, w = lw.ishape[:2] if len(lw.ishape) == 3 else (1, 1)
        cf = lw.ishape[-1] // self.get_elem_channels()
        crop, pad = _split_border(lw.pad)
        if crop.any():
            dst = stream(t["in"], "cropped")
            lines.append(
                "crop<%d, %d, %d, %d, %d, %d, %d>(%s, %s);"
                % (h, w, cf, crop.top, crop.right, crop.bottom, crop.left, src, dst)
            )
            h, w, src = h - crop.top - crop.bottom, w - crop.left - crop.right, dst
        if pad.any():
            dst = stream(t["in"], "padded")
            lines.append(
                "pad<%d, %d, %d, %d, %d, %d, %d, 1, 1, true>(%s, %s%s);"
                % (
                    h,
                    w,
                    cf,
                    pad.top,
                    pad.right,
                    pad.bottom,
                    pad.left,
                    src,
                    dst,
                    self._pad_value(t["in"]),
                )
            )
            src = dst

        # read nest, or window and framing
        feed = stream("flit_t<%s>" % t["feed"], "feed")
        if self.uses_window():
            win = self.get_window()
            beat = "tensor<%s, %d, %d, %d, %d>" % (
                t["TI"],
                win.lanes,
                win.cols,
                win.kh,
                self.get_elem_channels(),
            )
            dst = stream(beat, "windows")
            lines.append(
                "window<%d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d>(%s, %s);"
                % (
                    win.h,
                    win.w,
                    win.cf,
                    win.kh,
                    win.kw,
                    win.sh,
                    win.sw,
                    win.dh,
                    win.dw,
                    win.lanes,
                    win.cols,
                    win.nf,
                    src,
                    dst,
                )
            )
            lines.append(
                "frame_window<%d, %d, %s>(%s, %s);"
                % (win.subbeats, win.split, t["feed"], dst, feed)
            )
        else:
            lines.append(
                "input_gen<%s>(%s, %s);" % (self._nest_args(lw.read_nest(simd, pe)), src, feed)
            )

        # dot products
        reorder = None if self.uses_window() else lw.reorder_nest(pe)
        dst = stream(t["out"], "blk") if reorder is not None or lw.crop.any() else "out0_V"
        fxn = "dotp_dw" if lw.lanes else "dotp"
        res = _RESOURCE[self.get_nodeattr("resType")]
        if self._streamed():
            wgt = "in1_V"
            if self._wide_weights():
                wgt = stream(t["wgt"], "wgt")
                lines.append("stream_cast(in1_V, %s);" % wgt)
            lines.append("%s<PE, SIMD, %s, %s>(%s, %s, %s);" % (fxn, t["TA"], res, wgt, feed, dst))
        else:
            lines.append(
                "%s<PE, SIMD, WMEM, %s, %s>(weights, %s, %s);" % (fxn, t["TA"], res, feed, dst)
            )

        # output reorder and crop
        src = dst
        if reorder is not None:
            dst = stream(t["out"], "rows") if lw.crop.any() else "out0_V"
            lines.append("input_gen<%s>(%s, %s);" % (self._nest_args(reorder), src, dst))
            src = dst
        if lw.crop.any():
            oh, ow, mh = lw.out_full_shape
            c = lw.crop
            lines.append(
                "crop<%d, %d, %d, %d, %d, %d, %d>(%s, out0_V);"
                % (oh, ow, mh // pe, c.top, c.right, c.bottom, c.left, src)
            )
        self.code_gen_dict["$DOCOMPUTE$"] = lines

    def blackboxfunction(self) -> None:
        t = self._types()
        args = ["hls::stream<%s> &in0_V" % t["in"]]
        if self._streamed():
            wide = self._wide_weights()
            args.append("hls::stream<%s> &in1_V" % ("ap_uint<%d>" % wide if wide else t["wgt"]))
        args.append("hls::stream<%s> &out0_V" % t["out"])
        self.code_gen_dict["$BLACKBOXFUNCTION$"] = [
            "void %s(%s)" % (self.onnx_node.name, ", ".join(args))
        ]

    def pragmas(self) -> None:
        super().pragmas()
        pragmas = self.code_gen_dict["$PRAGMAS$"]
        pragmas.append("#pragma HLS aggregate variable=in0_V compact=bit")
        pragmas.append("#pragma HLS aggregate variable=out0_V compact=bit")
        if self._streamed():
            pragmas.append("#pragma HLS INTERFACE axis port=in1_V")
            if not self._wide_weights():
                pragmas.append("#pragma HLS aggregate variable=in1_V compact=bit")
        else:
            # embedded: one ROM per PE, the 64-bit words of a PE word in one ROM word
            layout = self.get_weight_layout()
            if layout.pe > 1:
                pragmas.append("#pragma HLS ARRAY_PARTITION variable=weights_words complete dim=1")
            if layout.hls_words > 1:
                pragmas.append("#pragma HLS ARRAY_RESHAPE variable=weights_words complete dim=3")

    def code_generation_ipgen(self, model: ModelWrapper, fpgapart: str, clk: float) -> None:
        """The HLS kernel and the wrapper of its weight server."""
        super().code_generation_ipgen(model, fpgapart, clk)
        self.generate_infra_hdl(fpgapart, clk)

    def instantiate_ip(self, cmd: list[str], hier: str | None) -> str:
        """The synthesized HLS core."""
        name = self.onnx_node.name
        cell = name if hier is None else f"{hier}/{name}"
        cmd.append("create_bd_cell -type ip -vlnv %s /%s" % (self.get_nodeattr("ip_vlnv"), cell))
        return cell

    def get_ap_int_max_w(self) -> int:
        """Widest ap_int of the generated code. Streamed weights carry a whole
        PE*SIMD*W tile per beat, which may use the 32768 bits Vitis HLS
        supports (the legacy HLS layer took 9216- and 12544-bit streams); embedded
        weights are read per PE, a word of SIMD weights each, and everything
        else keeps the 8191 bits of the HLS backends."""
        layout = self.get_weight_layout()
        lw = self.get_lowering()
        feed = self.get_nodeattr("SIMD") * self.get_input_datatype(0).bitwidth()
        feed *= self.get_nodeattr("PE") if lw.lanes else 1
        # the window beat in frame_window(): split dot-product beats of the feed
        beat = feed * self.get_window().split if self.uses_window() else 0
        ret = max(
            self.get_instream_width(0),
            feed,
            beat,
            self.get_outstream_width(),
            self.get_nodeattr("PE") * self.get_output_datatype().bitwidth(),
        )
        name = self.onnx_node.name
        assert ret <= 8191, f"{name}: AP_INT_MAX_W={ret} exceeds 8191"
        if self._streamed():
            wgt = layout.tile_bits
            assert (
                wgt <= AP_INT_MAX_W_STREAMED
            ), f"{name}: weight tile of {wgt} bits exceeds {AP_INT_MAX_W_STREAMED}"
        else:
            wgt = 64 * layout.hls_words
            assert wgt <= 8191, f"{name}: embedded PE word of {wgt} bits exceeds 8191"
        return max(ret, wgt)

    def timeout_value(self) -> None:
        """Calls without output before cppsim stops: the input the first dot
        product waits for may take more than the default 1000."""
        self.code_gen_dict["$TIMEOUT_VALUE$"] = [str(self.get_exp_latency() + 1000)]

    # -----------------------------------------------------------------------
    # Resources

    def get_weight_memory(self) -> tuple[int, int] | None:
        """The memstream, or the embedded tile array: PE ROMs of a word per
        tile, as one memory of the tile width."""
        if self.get_nodeattr("mem_mode") == "internal_embedded":
            layout = self.get_weight_layout()
            return layout.tiles, layout.tile_bits
        return super().get_weight_memory()

    def get_memory_plan(self, fpgapart: str) -> list[tuple[int, int, str]]:
        """As the base layer's, an embedded tile array in LUTs up to 128 words
        (as Vitis HLS maps small ROMs)."""
        plan = super().get_memory_plan(fpgapart)
        if self.get_nodeattr("mem_mode") == "internal_embedded":
            d, w, _ = plan[-1]
            plan[-1] = (d, w, "distributed" if d <= 128 else "block")
        return plan

    def get_buffer_memories(self, fpgapart: str) -> list[tuple[int, int, str]]:
        """The buffer of the read nest or the window's row buffers, and the
        reorder buffer of a transposed convolution."""
        lw = self.get_lowering()
        pe, simd = self.get_nodeattr("PE"), self.get_nodeattr("SIMD")
        e = self.get_elem_channels() * self.get_input_datatype(0).bitwidth()
        if self.uses_window():
            return self.get_window_memories()
        mems = [(lw.read_nest(simd, pe).buffer_depth(), e)]
        reorder = lw.reorder_nest(pe)
        if reorder is not None:
            mems.append((reorder.buffer_depth(), self.get_outstream_width()))
        return [(d, w, resolve_memory_style(d, w, "auto")) for d, w in mems]

    def _multiplications(self) -> int:
        """Products per beat: PE x SIMD (dense) or PE channels x SIMD taps."""
        return int(self.get_nodeattr("PE") * self.get_nodeattr("SIMD"))

    def dsp_estimation(self, fpgapart: str = "") -> int:
        """resType dsp maps every multiplication to a DSP, lut to LUTs; auto
        leaves products up to 10 bits in LUTs (as Vitis HLS does)."""
        a = self.get_input_datatype(0).bitwidth()
        w = self.get_input_datatype(1).bitwidth()
        res_type = self.get_nodeattr("resType")
        if self.is_xnor() or res_type == "lut" or (res_type == "auto" and w + a <= 10):
            return 0
        return int(self._multiplications() * math.ceil((w + a) / 48))

    def get_compute_luts(self, fpgapart: str) -> int:
        """The matrix-vector unit estimate of FINN-R (Blott et al., 2018) per
        PE: SIMD multipliers in LUTs unless mapped to DSPs, the adder tree and
        the accumulator, scaled by 0.8; plus the control of the composite:
        130, 200 for a sliding window (input_gen or window, pad) and 200 for
        the reorder and crop of a transposed convolution, and the width split
        of window beats wider than the dot-product beat."""
        pe = int(self.get_nodeattr("PE"))
        q = self._multiplications() // pe
        a = self.get_input_datatype(0).bitwidth()
        w = self.get_input_datatype(1).bitwidth()
        if self.is_xnor():
            mult = q
        elif self.dsp_estimation(fpgapart):
            mult = 0
        else:
            mult = q * (2 * math.ceil((w + a) / 6) - 1) * (w + a)
        adder_tree = (w + a) * (2 * q - 1)
        acc = self.get_output_datatype().bitwidth()
        lw = self.get_lowering()
        control = 130
        if not isinstance(lw, FcLowering):
            control += 200
        if lw.phases > 1 or lw.crop.any():
            control += 100
        if self.uses_window() and self.get_window().split > 1:
            # the width split: the window beat loaded or shifted, two bits per LUT6
            beat = self.get_window().split * q * (pe if lw.lanes else 1) * a
            control += beat // 2
        return int(control + 0.8 * pe * (mult + adder_tree + acc))

    # -----------------------------------------------------------------------
    # Simulation

    def fold_input_for_npy(self, inp_val: np.ndarray, ind: int) -> np.ndarray:
        """The activations folded as usual; the weights as the stream of
        weight tiles of an inference."""
        if ind == 1:
            return self.get_weight_stream(inp_val)
        return super().fold_input_for_npy(inp_val, ind)

    def execute_node(self, context: dict[str, np.ndarray], graph: GraphProto) -> None:
        """The kernel in cppsim or rtlsim (execute_rtlsim), else the Python
        reference."""
        mode = self.get_nodeattr("exec_mode")
        if mode not in ("cppsim", "rtlsim"):
            DotProd.execute_node(self, context, graph)
            return
        if mode == "rtlsim":
            self.execute_rtlsim(context)
            return
        node = self.onnx_node
        saved = {name: context[name] for name in node.input}
        oshape = context[node.output[0]].shape
        context[node.input[0]] = self.prepare_kernel_input(saved[node.input[0]])
        context[node.input[1]] = np.asarray(saved[node.input[1]], dtype=np.float32).reshape(
            self.get_weight_shape()
        )
        try:
            HLSBackend.execute_node(self, context, graph)
        finally:
            context.update(saved)
        context[node.output[0]] = context[node.output[0]].reshape(oshape)

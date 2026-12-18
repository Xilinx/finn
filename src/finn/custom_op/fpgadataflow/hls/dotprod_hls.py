# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""HLS implementation of the DotProd layer: a dataflow composition of the
HLS kernels of the kernel library (``finnlib``)

    [finn::Crop] -> [finn::Pad] -> finn::InputGen -> finn::Dotp -> [finn::InputGen -> finn::Crop]

configured by the layer's lowering: the input crop and pad stage, the read
nest, the dot products with embedded or streamed weights, and the output
reorder and crop of a transposed convolution. With several kernel positions
per beat (DotProd.uses_window), finn::Window or the column buffers of
ColbufWindow serve the dot products instead of the read nest, and FrameWindow
cuts their beats into dot-product beats (the width split) and marks the last
beat of each dot product."""

import math
import numpy as np
from onnx import GraphProto
from qonnx.core.modelwrapper import ModelWrapper
from typing import Any, cast

from finn.custom_op.fpgadataflow.dotprod import STREAMED_MEM_MODES, DotProd
from finn.custom_op.fpgadataflow.hlsbackend import HLSBackend
from finn.util import releases
from finn.util.data_packing import hls_datatype_str
from finn.util.dotp_lowering import Border, FcLowering, Nest
from finn.util.launcher import expected_release
from finn.util.resource_models import resolve_memory_style
from finn.util.weight_layout import to_hex
from finn.util.window import Window

_RESOURCE = {"auto": "ap_resource_dflt", "lut": "ap_resource_lut", "dsp": "ap_resource_dsp"}

#: Frames the beats of finn::Window for finn::Dotp: a beat of KH x G kernel
#: positions has the bit image of R dot-product beats, lowest first (the
#: width split); every (S*R)-th dot-product beat completes a dot product.
#: The beat waits in a register shifted by a dot-product beat per cycle.
_FRAME_WINDOW = """
template<unsigned  S, unsigned  R, typename  TO, typename  TI>
class FrameWindow {
	static_assert(TI::width == R*TO::width, "A window beat must hold R dot-product beats.");
	ap_uint<TI::width>  beat;	// no reset: loaded at r = 0

public:
	struct {
		unsigned  r = 0;	// dot-product beat of the window beat
		unsigned  j = 0;	// window beat of the dot product
	}  rst;

	void execute(hls::stream<TI> &src, hls::stream<flit_t<TO>> &dst) {
#pragma HLS pipeline II=1 style=flp
#pragma HLS reset variable=rst
		if(rst.r != 0 || !src.empty()) {
			if(rst.r == 0)  beat = ap_uint<TI::width>(src.read());
			bool const  next = rst.r == R-1;
			bool const  last = next && rst.j == S-1;
			dst.write(flit_t<TO>(last, TO(ap_uint<TO::width>(beat))));
			if(R > 1)  beat >>= TO::width;
			rst.r = next? 0 : rst.r+1;
			if(next)  rst.j = last? 0 : rst.j+1;
		}
	}
};
"""


_COLBUF_WINDOW = """
// Dense window server by column buffers, the HLS counterpart of the kernel
// library's shape/colbuf_window: columns of KH taps written once into G
// LUTRAM buffers (column mod G), each window read NF times in S = KW/G
// window beats of G columns, (g*KH + kh)*SIMD + s as by window(), for
// FrameWindow to split and frame. A column is written into a free entry
// only; the end of a window frees the entries before the next window, the
// end of a band the rest of the band. DEPTH entries per buffer (0: the least,
// S + ceil(SW/G)) let the input run ahead into the next bands; the read
// compares its band with the write's modulo 2**BAND_BITS, wide enough for
// every band the depth lets the write run ahead (a parity would take a write
// two bands ahead for the read's band and wait forever). An II = 1 pipeline
// that stalls as a whole with the consumer, as finn::Window. The buffers,
// the row buffers and the output register need no reset; the sampling and
// serving state does (rst), and the entry pointers of the buffers restart
// from rst.Init.
template<
	unsigned  H, unsigned  W, unsigned  KH, unsigned  KW, unsigned  SH, unsigned  SW,
	unsigned  G, unsigned  NF, unsigned  DEPTH, typename  TO, typename  TI
>
class ColbufWindow {
	static constexpr unsigned  S = KW / G;
	static constexpr unsigned  OW = (W - KW)/SW + 1;
	static constexpr unsigned  D_MIN = S + (SW+G-1)/G;
	static constexpr unsigned  D = DEPTH? DEPTH : D_MIN;
	static constexpr unsigned  PIX = TI::width;
	static constexpr unsigned  COL = KH * PIX;
	static_assert(TO::width == G*COL, "A window beat holds G columns.");
	static_assert((KW % G == 0) && (W >= KW) && (H >= KH), "Unsupported geometry.");
	static_assert(D >= D_MIN, "Column buffers below the least depth.");
	using  ptr_t = ap_uint<clog2(D+1)+1>;
	using  wide_t = ap_uint<clog2(W+KW+G)+1>;
	// bands the write may be ahead of the read: the read holds at least the
	// S entries of its window in every buffer, a band takes at least W/G
	static constexpr unsigned  AHEAD = (D - S)/(W/G) + 1;
	using  band_t = ap_uint<clog2(AHEAD+1)>;

	// band columns of buffer r (W/G + (r < W%G)): as distances and ring steps
	static constexpr unsigned  band_cols(unsigned  r) { return  W/G + (r < W%G); }

	//=== Sampling: the incoming beat
	static constexpr unsigned  ROW_FIRST = KH-1;
	static constexpr unsigned  ROW_REM = (H-1 - ROW_FIRST) % SH;
	static constexpr unsigned  ROW_LAST = ROW_REM == 0? 0 : SH - ROW_REM;
	static constexpr unsigned  ROW_MAX = ROW_FIRST > SH-1? ROW_FIRST : SH-1;
	static constexpr unsigned  LINES_PAD = KH > 1? KH-1 : 1;	// no arrays of size 0
	static constexpr finn::window_ram_e  ROWS =
		finn::detail::window::ram_style(finn::window_ram_e::AUTO, W, PIX);
	finn::detail::window::RowBuffers<ROWS, ap_uint<PIX>, LINES_PAD, W>  rows;

	//=== Column buffers, their entry pointers set from rst.Init
	ap_uint<COL>  Mem[G][D];
	ptr_t  WrPtr[G];
	ptr_t  Free[G];
	ptr_t  RdBand[G];
	ptr_t  Ptr[G];
	ptr_t  Cur[G];

	ap_uint<TO::width>  ODat;	// valid by rst.OVld

public:
	struct {
		ap_int<1+clog2(W-1)>  X = W-2;
		ap_int<1+clog2(H-1)>  Y = H-2;
		ap_int<1+clog2(ROW_MAX)>  RowGrid = int(ROW_FIRST)-1;
		ap_uint<clog2(G)+1>  R = 0;
		ap_uint<clog2(W)>  RowPtr = 0;	// ring pointer of the row buffers
		bool  Init = true;
		wide_t  WCnt = 0;	// columns written of the write band
		band_t  WBand = 0;	// write band, modulo 2**BAND_BITS
		// ... as of the iteration before: a column is read no earlier than
		// two iterations after its write, which the pipeline may complete late
		wide_t  WCntD = 0;
		band_t  WBandD = 0;
		//=== Serving
		ap_uint<clog2(OW)+1>  Ow = 0;
		wide_t  W0 = 0;
		wide_t  Q = 0;
		ap_uint<clog2(G)+1>  M = 0;
		ap_uint<clog2(NF)+1>  N = 0;
		ap_uint<clog2(S)+1>  J = 0;
		band_t  RBand = 0;	// read band, modulo 2**BAND_BITS
		bool  OVld = false;
	}  rst;

	void execute(hls::stream<TI> &src, hls::stream<TO> &dst) {
#pragma HLS pipeline II=1 style=flp
		// a column written in one cycle is read in the next: no pipeline registers
#pragma HLS latency max=1
#pragma HLS reset variable=rst
#pragma HLS array_partition variable=Mem complete dim=1
#pragma HLS bind_storage variable=Mem type=ram_s2p impl=lutram
#pragma HLS dependence variable=Mem inter false
#pragma HLS dependence variable=Mem intra false
#pragma HLS array_partition variable=WrPtr complete
#pragma HLS array_partition variable=Free complete
#pragma HLS array_partition variable=RdBand complete
#pragma HLS array_partition variable=Ptr complete
#pragma HLS array_partition variable=Cur complete
		if(rst.Init) {
			for(unsigned  r = 0; r < G; r++) {
#pragma HLS unroll
				WrPtr[r] = 0;  Free[r] = D;  RdBand[r] = 0;  Ptr[r] = 0;  Cur[r] = 0;
			}
			rst.Init = false;
		}

		// Blocking: the pipeline stalls with the consumer.
		if(rst.OVld)  dst.write(TO(ODat));

		// Load the next window beat once its G columns are written: all of
		// them once the write has left the read's band.
		bool const  last_j = rst.J == S-1;
		bool const  last_n = rst.N == NF-1;
		bool const  last_w = rst.Ow == OW-1;
		bool const  load = (rst.WBandD != rst.RBand) || (rst.W0 + (rst.J+1)*G <= rst.WCntD);
		rst.WCntD = rst.WCnt;
		rst.WBandD = rst.WBand;
		ap_uint<clog2(G)+2> const  m_sum = rst.M + SW%G;
		bool const  m_carry = m_sum >= G;
		using  res_t = ap_uint<clog2(G)+1>;	// a column mod G
		res_t const  m_nxt = m_carry? res_t(m_sum - G) : res_t(m_sum);
		wide_t const  q_nxt = rst.Q + SW/G + m_carry;
		ptr_t  freed[G];
#pragma HLS array_partition variable=freed complete
		ap_uint<COL>  rd[G];
#pragma HLS array_partition variable=rd complete
		for(unsigned  r = 0; r < G; r++) {
#pragma HLS unroll
			rd[r] = Mem[r][Cur[r]];
			ptr_t const  base = ptr_t(rst.Q + (r < rst.M));
			ptr_t const  delta = ptr_t(q_nxt + (r < m_nxt)) - base;
			ptr_t const  rest = ptr_t(band_cols(r)) - base;
			bool const  win_end = load && last_j && last_n;
			freed[r] = !win_end? ptr_t(0) : last_w? rest : delta;
			if(load) {
				if(!last_j)  Cur[r] = Cur[r] == D-1? ptr_t(0) : ptr_t(Cur[r] + 1);
				else if(!last_n)  Cur[r] = Ptr[r];
				else {
					ptr_t const  step = last_w? ptr_t(band_cols(r) % D) : delta;
					ptr_t const  from = last_w? RdBand[r] : Ptr[r];
					ptr_t const  p = from + step >= D? ptr_t(from + step - D) : ptr_t(from + step);
					if(last_w)  RdBand[r] = p;
					Ptr[r] = p;
					Cur[r] = p;
				}
			}
		}
		if(load) {
			for(unsigned  g = 0; g < G; g++) {
#pragma HLS unroll
				unsigned const  sum = unsigned(rst.M) + g;
				unsigned const  sel = sum >= G? sum - G : sum;
				ODat(g*COL + COL-1, g*COL) = rd[sel];
			}
			if(!last_j)  rst.J++;
			else {
				rst.J = 0;
				if(!last_n)  rst.N++;
				else {
					rst.N = 0;
					if(!last_w) {
						rst.Ow++;
						rst.W0 += SW;
						rst.Q = q_nxt;
						rst.M = m_nxt;
					}
					else {
						rst.Ow = 0;
						rst.W0 = 0;
						rst.Q = 0;
						rst.M = 0;
						rst.RBand++;
					}
				}
			}
		}
		rst.OVld = load;

		// Take an input beat, a column of a band only into a free entry.
		bool const  in_row = rst.RowGrid < 0;
		ap_uint<clog2(G)+1> const  r_in = rst.R;
		bool  take = false;
		TI  x;
		if((!in_row || (Free[rst.R] != 0)) && src.read_nb(x)) {
			bool const  last_x = rst.X < 0;
			bool const  last_y = rst.Y < 0;
			ap_uint<PIX>  v[LINES_PAD+1];
			v[0] = ap_uint<PIX>(x);
			if(KH > 1)  rows.step(rst.RowPtr, v);
			ap_uint<COL>  c;
			for(unsigned  kh = 0; kh < KH; kh++) {
#pragma HLS unroll
				c(kh*PIX + PIX-1, kh*PIX) = v[KH-1-kh];
			}
			if(in_row) {
				for(unsigned  r = 0; r < G; r++) {
#pragma HLS unroll
					if(rst.R == r) {
						Mem[r][WrPtr[r]] = c;
						WrPtr[r] = WrPtr[r] == D-1? ptr_t(0) : ptr_t(WrPtr[r] + 1);
					}
				}
				take = true;
				rst.WCnt = last_x? wide_t(0) : wide_t(rst.WCnt + 1);
				if(last_x)  rst.WBand++;
			}
			rst.X += last_x? int(W)-1 : -1;
			using  r_t = ap_uint<clog2(G)+1>;
			rst.R = (last_x || (rst.R == G-1))? r_t(0) : r_t(rst.R + 1);
			if(last_x) {
				rst.Y += last_y? int(H)-1 : -1;
				rst.RowGrid += last_y? int(ROW_FIRST) - int(ROW_LAST) : in_row? int(SH)-1 : -1;
			}
		}
		for(unsigned  r = 0; r < G; r++) {
#pragma HLS unroll
			Free[r] = Free[r] - (take && (r_in == r)) + freed[r];
		}
	}
};
"""


# Vitis HLS aggregates at most 4096 bits into one port: a wider weight tile
# enters as ap_uint and is cast into the tile tensor in the top.
AGGREGATE_MAX_W = 4096

_STREAM_CAST = """
// Casts the beats of a stream to another type of the same bit image. No state.
class StreamCast {
public:
	template<typename  TO, typename  TI>
	void execute(hls::stream<TI> &src, hls::stream<TO> &dst) {
#pragma HLS pipeline II=1 style=flp
		TI  x;
		if(src.read_nb(x))  dst.write(TO(ap_uint<TO::width>(x)));
	}
};
"""


def _split_border(b: Border) -> tuple[Border, Border]:
    """(crop, pad): the negative entries of a pad border as a crop, the
    positive ones as a pad."""
    crop = Border(*(max(0, -v) for v in b.onnx()))
    pad = Border(*(max(0, v) for v in b.onnx()))
    return crop, pad


# the widest ap_int of Vitis HLS (ap_int.h) from 2026.1, taken by a streamed
# weight tile; older releases reject bitwidths above 8191 (releases "wide-ap-int")
AP_INT_MAX_W_STREAMED = 32768


def ap_int_max_w_streamed() -> int:
    """The widest streamed weight tile the Vitis HLS set up supports:
    AP_INT_MAX_W_STREAMED from 2026.1, 8191 before (and if unknown)."""
    wide = releases.affects("wide-ap-int", expected_release())
    return AP_INT_MAX_W_STREAMED if wide else 8191


class DotProd_hls(DotProd, HLSBackend):
    """DotProd composed of dataflow kernels of the kernel library."""

    def get_nodeattr_types(self) -> dict[str, Any]:
        my_attrs = {
            # MAC resource of finn::Dotp: let HLS decide, LUTs or DSPs
            "resType": ("s", False, "auto", {"auto", "lut", "dsp"}),
            # server of a dense window (use_column_buffers): "auto" by the
            # sub-beats per window, finn::Window of the library, or the column
            # buffers of the generated top
            "windowImpl": ("s", False, "auto", {"auto", "window", "colbuf"}),
        }
        my_attrs.update(DotProd.get_nodeattr_types(self))
        my_attrs.update(HLSBackend.get_nodeattr_types(self))
        return my_attrs

    def use_column_buffers(self, win: Window) -> bool:
        """The column buffers of the generated top (ColbufWindow) serve a
        dense window without dilation from memory, window() from tap
        registers, both followed by the width split of FrameWindow; "auto"
        decides by the sub-beats per window as DotProd_rtl does."""
        impl = self.get_nodeattr("windowImpl")
        if impl == "window" or (win.lanes, win.cf, win.dh, win.dw) != (1, 1, 1, 1):
            return False
        if impl == "colbuf":
            return True
        s, g = win.subbeats, win.cols
        return s >= 4 or (s == 3 and (g == 1 or win.sw % g == 0))

    def get_config_errors(self) -> list[str]:
        errs = super().get_config_errors()
        if self.get_nodeattr("windowImpl") == "colbuf":
            lw = self.get_lowering()
            win = None
            if self.uses_window() and not lw.lanes:
                try:
                    win = self.get_window()
                except ValueError:
                    pass
            if win is None or not win.colbuf:
                errs.append("column buffers serve dense windows without dilation only")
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
        # depthwise lanes take tensor<TI, SIMD, PE> beats; with SIMD = 1 they are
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
        """The pad element as an argument of finn::Pad::execute(), empty for zeros."""
        value = int(self.get_nodeattr("PadValue"))
        if value == 0:
            return ""
        idt = self.get_input_datatype(0)
        e, bits = self.get_elem_channels(), idt.bitwidth()
        word = 0
        for i in range(e):
            word |= (value & ((1 << bits) - 1)) << (i * bits)
        return '%s(ap_uint<%d>("0x%s", 16))' % (tin, e * bits, to_hex([word], e * bits)[0])

    @staticmethod
    def _nest_args(nest: Nest) -> str:
        return ", ".join(str(a) for a in nest.template_args())

    # -----------------------------------------------------------------------
    # Code generation

    def global_includes(self) -> None:
        lw = self.get_lowering()
        includes = ['#include "linalg/dotp.hpp"', '#include "shape/input_gen.hpp"']
        if self.uses_window():
            includes += ['#include "shape/window.hpp"']
            if self.get_window().colbuf:
                includes.append(_COLBUF_WINDOW)
            includes.append(_FRAME_WINDOW)
        if lw.pad.any():
            includes += ['#include "shape/pad.hpp"', '#include "shape/crop.hpp"']
        if lw.crop.any():
            includes.append('#include "shape/crop.hpp"')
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
            cls = "finn::Crop<%s, %d, %d, %d, %d, %d, %d, %d>" % (
                t["in"],
                h,
                w,
                cf,
                crop.top,
                crop.right,
                crop.bottom,
                crop.left,
            )
            lines += self.kernel_object(cls, "in_crop", [src, dst])
            h, w, src = h - crop.top - crop.bottom, w - crop.left - crop.right, dst
        if pad.any():
            dst = stream(t["in"], "padded")
            cls = "finn::Pad<%s, %d, %d, %d, %d, %d, %d, %d, 1, 1, true>" % (
                t["in"],
                h,
                w,
                cf,
                pad.top,
                pad.right,
                pad.bottom,
                pad.left,
            )
            value = self._pad_value(t["in"])
            lines += self.kernel_object(cls, "padding", [src, dst] + ([value] if value else []))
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
            if win.colbuf:
                cls = "ColbufWindow<%d, %d, %d, %d, %d, %d, %d, %d, %d, %s, %s>" % (
                    win.h,
                    win.w,
                    win.kh,
                    win.kw,
                    win.sh,
                    win.sw,
                    win.cols,
                    win.nf,
                    win.colbuf_depth,
                    beat,
                    t["in"],
                )
                lines += self.kernel_object(cls, "colbuf", [src, dst])
            else:
                cls = "finn::Window<%s, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d>" % (
                    t["TI"],
                    self.get_elem_channels(),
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
                )
                lines += self.kernel_object(cls, "win", [src, dst])
            # the width split and the last flag of each dot product
            cls = "FrameWindow<%d, %d, %s, %s>" % (win.subbeats, win.split, t["feed"], beat)
            lines += self.kernel_object(cls, "framing", [dst, feed])
        else:
            nest = self._nest_args(lw.read_nest(simd, pe))
            cls = "finn::InputGen<%s, %s>" % (t["feed"], nest)
            lines += self.kernel_object(cls, "read_gen", [src, feed])

        # dot products
        reorder = None if self.uses_window() else lw.reorder_nest(pe)
        dst = stream(t["out"], "blk") if reorder is not None or lw.crop.any() else "out0_V"
        # finn::Dotp picks dense or depthwise lanes and streamed or embedded
        # weights by the types of its operands
        wgt = "weights"
        if self._streamed():
            wgt = "in1_V"
            if self._wide_weights():
                wgt = stream(t["wgt"], "wgt")
                lines += self.kernel_object("StreamCast", "wgt_cast", ["in1_V", wgt], reset=False)
        res = _RESOURCE[self.get_nodeattr("resType")]
        cls = "finn::Dotp<PE, SIMD, WMEM, %s, %s>" % (t["TA"], res)
        lines += self.kernel_object(cls, "dot", [wgt, feed, dst])

        # output reorder and crop
        src = dst
        if reorder is not None:
            dst = stream(t["out"], "rows") if lw.crop.any() else "out0_V"
            cls = "finn::InputGen<%s, %s>" % (t["out"], self._nest_args(reorder))
            lines += self.kernel_object(cls, "reorder_gen", [src, dst])
            src = dst
        if lw.crop.any():
            oh, ow, mh = lw.out_full_shape
            c = lw.crop
            cls = "finn::Crop<%s, %d, %d, %d, %d, %d, %d, %d>" % (
                t["out"],
                oh,
                ow,
                mh // pe,
                c.top,
                c.right,
                c.bottom,
                c.left,
            )
            lines += self.kernel_object(cls, "out_crop", [src, "out0_V"])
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
        supports from 2026.1 (ap_int_max_w_streamed()); embedded weights are
        read per PE, a word of SIMD weights each, and everything else keeps
        the 8191 bits of the HLS backends."""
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
            limit = ap_int_max_w_streamed()
            assert wgt <= limit, f"{name}: weight tile of {wgt} bits exceeds {limit}"
        else:
            wgt = 64 * layout.hls_words
            assert wgt <= 8191, f"{name}: embedded PE word of {wgt} bits exceeds 8191"
        return cast(int, max(ret, wgt))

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
        if self.uses_window() and self.get_window().colbuf:
            # the rotation of the G column buffers onto the slots of a beat
            win = self.get_window()
            if win.cols > 1 and win.sw % win.cols:
                control += win.split * q * a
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

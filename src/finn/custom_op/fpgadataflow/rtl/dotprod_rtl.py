# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""RTL implementation of the DotProd layer: finn-rtllib's ``dotprod``
composition (``finn-rtllib/dotp/hdl/dotprod.sv``)

    [crop] -> [pad] -> input_gen -> dotp_axi -> [input_gen] -> [crop]

configured by the layer's lowering, plus what only the RTL kernel has:

- TH tiling (dense layers): TH output pixels (or input vectors) share a weight
  tile. The read nest gets the TH vectors innermost, the output reorder
  {TH/1, NF/TH} restores their order.
- Pixel lanes (depthwise layers): LANES adjacent output pixels per beat, read
  by input_gen from banks (``finn.util.taps``) and serialized by an output
  reorder taking LANES results per beat.
- Several kernel positions per beat (DotProd.uses_window): the window core
  (``finn-rtllib/window``, ``finn.util.window``) replaces the read nest, a
  dot product completing every S = KW/G window beats; for depthwise layers
  with its own lanes. A SIMD below the window beat selects its R slices in
  turn (width split, no buffer), a dot product completing every S*R beats.
- Compressor trees (addMultiImpl = "compressor", the default; "tree" selects
  binary adder trees): the lane-sliced core sums the lane parts over SIMD in
  the fabric by compressor trees (``finn-rtllib/arith/add_multi_comp.vhdl``).
  Their schedules come from the project cache that ``WriteCompressorCache``
  writes (``finn.util.compressor_sched``), named by its absolute path.
"""

import numpy as np
import os
from onnx import GraphProto
from qonnx.core.modelwrapper import ModelWrapper
from typing import Any, cast

from finn import resources
from finn.custom_op.fpgadataflow.dotprod import STREAMED_MEM_MODES, DotProd
from finn.custom_op.fpgadataflow.rtlbackend import RTLBackend
from finn.util import compressor_dotp, compressor_sched
from finn.util.basic import (
    DSP_VERSIONS,
    get_dsp_block,
    get_dsp_datapath_limits,
    resolve_dsp_block,
    tcl_list,
)
from finn.util.dotp_lowering import Border, FcLowering, Nest, make_nest
from finn.util.input_gen import input_gen_buffer_depth
from finn.util.resource_models import resolve_memory_style
from finn.util.taps import Spec, generics
from finn.util.weight_layout import byte_aligned
from finn.util.window import Window

RTL_FILES = [
    "dotp/hdl/dotp_pkg.sv",
    "dotp/hdl/dotp_add_multi.sv",
    "dotp/hdl/dotp.sv",
    "dotp/hdl/dotp_8sx9_dsp58.sv",
    "skid/skid.sv",
    "dotp/hdl/dotp_weights_tile.sv",
    "dotp/hdl/dotp_axi.sv",
    "input_gen/hdl/input_gen.sv",
    "delay/hdl/delay_line.sv",
    "window/hdl/window.sv",
    "window/hdl/colbuf_window.sv",
    "pad/hdl/pad.sv",
    "crop/hdl/crop.sv",
    "dotp/hdl/dotprod.sv",
]

#: LUTs of the operand slicing and fabric additions per multiplication with
#: compressor trees, relative to binary adder trees: fitted to the out-of-context
#: synthesis of test_dotprod_res_estimate (DSP48E2 cases, est/syn 0.82 to 1.19);
#: dotp_add_multi alone takes 50 to 91 % of the tree's LUTs
#: (test_dotp_add_multi_compressor_luts).
COMPRESSOR_LUT_SCALE = 0.55

#: The compressor trees: the SV netlist builder, then the VHDL schedule reader
#: and adder (VHDL-2019), instantiated by dotp_add_multi.
#: sources of the fabric dot product (dotpImpl = "fabric"), after COMPRESSOR_FILES
FABRIC_FILES = [
    "arith/mul_comp_map.sv",
    "arith/booth_comp_map.sv",
    "arith/compress_dotp_core.sv",
    "arith/compress_dotp.vhdl",
]

COMPRESSOR_FILES = [
    "arith/compressor_pkg.sv",
    "arith/compressor_counters.sv",
    "arith/compress_core.sv",
    "arith/schedule_core.vhdl",
    "arith/add_multi_comp.vhdl",
]

#: compressor_sched.FAMILIES key of the fabric beside a DSP slice version,
#: as fabric_family() of dotp_pkg.sv
_FAMILY = {1: "7series", 2: "ultrascale", 3: "versal"}

#: LUTs of a fabric multiplication per product bit pair (w * a) and per operand
#: bit (w + a), and of an XNOR popcount product, fitted to the out-of-context
#: place and route of 33 DotProd_rtl layers (staging cdotp_sweep.md, 2026-12-07;
#: 2 to 8 bits, BIPOLAR, SIMD 8 and 32, PE 1 and 4, UltraScale+ and Versal):
#: estimate / measured 0.85 to 1.18
FABRIC_LUTS_PER_BIT2 = 0.75
FABRIC_LUTS_PER_BIT = 0.4
FABRIC_LUTS_PER_XNOR = 1.2

#: compress_dotp's FAMILY generic per compressor_sched family
FAMILY_CODES = {"7series": 0, "versal": 1, "ultrascale": 2}

#: compression stages between register layers of the fabric dot products: one,
#: the trees are fully pipelined on every family (the registers at the stage
#: outputs share the slices of the stage LUTs)
FABRIC_COMB_DEPTH = {"7series": 1, "versal": 1, "ultrascale": 1}

_BANK_KEYS = ("NB", "K", "SKEW", "Q", "G", "PHASE", "ROW_OR", "ADDR_REG", "CAP")


def _colbuf_eligible(win: Window) -> bool:
    """Whether colbuf_window can serve ``win``: a dense window with the
    channel folds as columns, without lanes and dilation."""
    return (win.lanes, win.cf, win.dh, win.dw) == (1, 1, 1, 1)


def dotprod_rtl_unsupported(inst: DotProd, fpgapart: str, fabric: bool = False) -> str | None:
    """Why dotp_axi cannot compute the layer on the DSPs of fpgapart, None if
    it can: it multiplies signed weights of at least two bits with integer
    activations of at least two bits, within the DSP datapath. The fabric dot
    products (fabric) also take the XNOR popcount of BIPOLAR operands."""
    if fabric and inst.is_xnor():
        return None
    idt, wdt, odt = (
        inst.get_input_datatype(0),
        inst.get_input_datatype(1),
        inst.get_output_datatype(),
    )
    if not (idt.is_integer() and wdt.is_integer()) or idt.bitwidth() < 2 or wdt.bitwidth() < 2:
        return f"operands {idt.name} x {wdt.name} are not integers of at least 2 bits"
    if not wdt.signed():
        return f"weights {wdt.name} are unsigned"
    max_act, max_weight, max_acc = get_dsp_datapath_limits(get_dsp_block(fpgapart))
    # unsigned activations take an extra bit in the signed datapath; per
    # channel, the activations take the wide operand and the weights the narrow
    xbits = idt.bitwidth() + (not idt.signed())
    if inst.get_lowering().lanes:
        max_act, max_weight = max_weight, max_act
    if xbits > max_act or wdt.bitwidth() > max_weight:
        return f"operands {idt.name} x {wdt.name} exceed the DSP datapath"
    if odt.bitwidth() > max_acc:
        return f"accumulator {odt.name} exceeds the DSP datapath"
    return None


def lane_count(
    ver: int, x_width: int, x_signed: bool, x_narrow: bool, y_width: int, y_signed: bool
) -> int:
    """Results the lane-sliced core packs into one DSP slice, as lane_count()
    of dotp_pkg.sv."""
    aw = 25 + 2 * (ver > 1)
    guard = int(not x_narrow) if x_signed else 1
    lw = x_width + y_width - int(x_signed or y_signed)
    return 1 if aw < x_width + guard else 1 + (aw - guard - x_width) // lw


def add_multi_configs(
    ver: int,
    lanes: int,
    simd: int,
    x_width: int,
    x_signed: bool,
    x_narrow: bool,
    y_width: int,
    y_signed: bool,
    accu_width: int,
) -> set[tuple[int, int, bool]]:
    """The (N, ARG_WIDTH, signed) of the dotp_add_multi instances of one
    lane-sliced core dotp.sv: per lane in use, the low part (unsigned, of the
    lane width) and the high part (2-bit signed) unless the lane needs none,
    each summed over SIMD. Mirrors sliceLanes() and hi_width() of dotp.sv."""
    aw = 25 + 2 * (ver > 1)
    pw = 58 if ver == 3 else 48
    top_guard = int(not x_narrow) if x_signed else 1
    min_lw = x_width + y_width - int(x_signed or y_signed)
    num = lane_count(ver, x_width, x_signed, x_narrow, y_width, y_signed)
    slack = aw - (top_guard + x_width + (num - 1) * min_lw)
    offsets = [0]
    for i in range(1, num):
        extra = (slack + (num - 1 - i)) // (num - i)
        offsets.append(offsets[-1] + min_lw + extra)
        slack -= extra
    offsets.append(min(offsets[-1] + accu_width, pw))
    # the lanes of the last of the 1 + (lanes-1)//num cores may leave the
    # lowest num*cores - lanes slices unused
    pipes = 1 + (lanes - 1) // num
    first = 0 if pipes > 1 else num - lanes
    configs = set()
    for i in range(first, num):
        lo_width = offsets[i + 1] - offsets[i]
        configs.add((simd, lo_width, False))
        if not (accu_width <= lo_width and i == num - 1):
            configs.add((simd, 2, True))
    return configs


def _split_mux_luts(r: int, bits: int) -> int:
    """LUTs of an r:1 selection of ``bits`` wide slices (the width split
    behind the window): two 2:1 bits per LUT6, a 4:1 bit per LUT6, wider
    selections over the F7/F8 multiplexers of a slice."""
    if r < 2:
        return 0
    if r == 2:
        return (bits + 1) // 2
    return bits * -(-r // 4)


def _input_gen_memories(spec: Spec, width: int) -> list[tuple[int, int, str]]:
    """(depth, width) of the memories of an input_gen over atoms of width
    bits: one buffer of the stall-free depth, or with several taps or input
    atoms per beat NB banks holding the capacity CAP."""
    if spec.b == 1 and spec.i == 1:
        dims = [n for n, _ in spec.seq]
        coefs = [c for _, c in spec.seq]
        depth = input_gen_buffer_depth(spec.fm, dims, coefs)
        return [(depth, width, resolve_memory_style(depth, width, "auto"))]
    g = generics(spec)
    rows = (-(-g["CAP"] // (g["K"] * g["NB"])) + 1) * g["K"]
    depth = 1 << max(rows - 1, 0).bit_length()
    return [(depth, width, resolve_memory_style(depth, width, "auto"))] * g["NB"]


def _strip(levels: list[tuple[int, int]]) -> tuple[list[int], list[int]]:
    dims = [n for n, _ in levels]
    coefs = [c for _, c in levels]
    return dims, coefs


class DotProd_rtl(DotProd, RTLBackend):
    """DotProd on the finn-rtllib dotprod composition around dotp_axi."""

    def get_nodeattr_types(self) -> dict[str, Any]:
        my_attrs = {
            # tile height: TH vectors (output pixels) share a weight tile, dense only
            "TH": ("i", False, 1),
            # depthwise: adjacent output pixels computed per beat
            "Lanes": ("i", False, 1),
            # DSP generation of the target part, set by SpecializeLayers
            "dsp_block": ("s", False, "", {"", "DSP48E1", "DSP48E2", "DSP58"}),
            # the dot products run on ap_clk2x, half the SIMD elements per cycle
            "pumpedCompute": ("i", False, 0, {0, 1}),
            # server of a dense window (use_column_buffers): "auto" by the
            # sub-beats per window, the window core's tap registers, or the
            # column buffers
            "windowImpl": ("s", False, "auto", {"auto", "window", "colbuf"}),
            # fabric additions of the lane-sliced core: compressor trees (the
            # default on all fabric families) or binary adder trees
            "addMultiImpl": ("s", False, "compressor", {"compressor", "tree"}),
            # the dot products on the DSPs or on the fabric, as compressor
            # trees that absorb the bit products (compress_dotp)
            "dotpImpl": ("s", False, "dsp", {"dsp", "fabric"}),
            # dot-product schedule cache index, set by WriteCompressorCache
            "compressor_dotp_cache": ("s", False, ""),
            # schedule cache index of the compressor trees, set by
            # WriteCompressorCache; empty: the schedules are computed at elaboration
            "compressor_cache": ("s", False, ""),
            # compressor trees in rtlsim (xsim only, synthesis always takes the
            # netlist): "behavioral", a plain sum of the same latency and width
            # (fast), or "netlist", the compressor trees as synthesized
            "compressorSim": ("s", False, "behavioral", {"behavioral", "netlist"}),
        }
        my_attrs.update(DotProd.get_nodeattr_types(self))
        my_attrs.update(RTLBackend.get_nodeattr_types(self))
        return my_attrs

    def get_tile_height(self) -> int:
        return int(self.get_nodeattr("TH"))

    def get_pixel_lanes(self) -> int:
        return int(self.get_nodeattr("Lanes"))

    def use_column_buffers(self, win: Window) -> bool:
        """Column buffers (colbuf_window) serve a dense window without
        dilation from memory, the window core from tap registers: "auto"
        takes the column buffers from S = 4 sub-beats per window on, and for
        S = 3 if no output rotation is needed (G = 1 or G dividing SW), as
        the buffers' LUTRAM and rotation outweigh the registers of short
        windows (out-of-context place and route on xczu7ev)."""
        impl = self.get_nodeattr("windowImpl")
        if impl == "window" or not _colbuf_eligible(win):
            return False
        if impl == "colbuf":
            return True
        s, g = win.subbeats, win.cols
        return s >= 4 or (s == 3 and (g == 1 or win.sw % g == 0))

    def get_config_errors(self) -> list[str]:
        errs = super().get_config_errors()
        lw = self.get_lowering()
        if self.get_nodeattr("windowImpl") == "colbuf":
            win = None
            if self.uses_window() and not lw.lanes:
                try:
                    win = self.get_window()
                except ValueError:
                    pass
            if win is None or not win.colbuf:
                errs.append("column buffers serve dense windows without dilation only")
        th, lanes = self.get_tile_height(), self.get_pixel_lanes()
        if self.get_nodeattr("mem_mode") not in STREAMED_MEM_MODES:
            errs.append("the RTL backend streams its weights (no internal_embedded)")
        if self.get_nodeattr("pumpedCompute"):
            if self.get_nodeattr("SIMD") < 2 or th > 1:
                errs.append("pumpedCompute needs SIMD > 1 and no tiling")
        if th < 1 or lanes < 1:
            errs.append(f"TH ({th}) and Lanes ({lanes}) must be positive")
        if self._fabric() and (th > 1 or self.get_nodeattr("pumpedCompute")):
            errs.append(
                "the fabric dot product (dotpImpl fabric) supports neither TH > 1 nor pumpedCompute"
            )
        if th > 1:
            if lw.lanes or lw.phases > 1 or lw.kind == "deconv":
                errs.append(f"tiling (TH={th}) applies to dense layers only")
            elif isinstance(lw, FcLowering):
                if self.get_frames() % th != 0:
                    errs.append(f"TH ({th}) must divide the input vectors ({self.get_frames()})")
            elif lw.oshape[1] % th != 0:
                errs.append(f"TH ({th}) must divide the output width ({lw.oshape[1]})")
            if self.get_nodeattr("mem_mode") == "dynamic":
                errs.append("tiling excludes mem_mode dynamic")
            if self.uses_window():
                errs.append("tiling excludes several kernel positions per beat")
        if lanes > 1:
            if not lw.lanes:
                errs.append(f"pixel lanes (Lanes={lanes}) apply to depthwise layers only")
            elif lw.oshape[1] % lanes != 0:
                errs.append(f"Lanes ({lanes}) must divide the output width ({lw.oshape[1]})")
        return errs

    # -----------------------------------------------------------------------
    # Composition

    def _read_nest(self) -> tuple[Nest, int, list[tuple[int, int]]]:
        """(read nest, LAST_MASK, parallel taps): the lowering's read nest
        with TH vectors innermost (tiling) or LANES output pixels per beat."""
        lw = self.get_lowering()
        pe, simd = self.get_nodeattr("PE"), self.get_nodeattr("SIMD")
        th, lanes = self.get_tile_height(), self.get_pixel_lanes()
        nest = lw.read_nest(simd, pe)
        levels = list(zip(nest.dims, nest.coefs))
        fm, red = nest.fm_size, nest.marker
        par: list[tuple[int, int]] = []
        if th > 1 or lanes > 1:
            if isinstance(lw, FcLowering):
                # the vectors are frames: TH of them make one frame
                vec = (1, fm)
                fm *= th
                pos = None
            else:
                # the output column level, below the row level unless OH = 1
                pos = int(lw.oshape[0] > 1)
                vec = levels[pos]
                cf = lw.elem_channels(simd, pe)
                cf = lw.ishape[-1] // cf
                stride = lw.stride[1]  # type: ignore[attr-defined]
                assert vec == (lw.oshape[1], stride * cf), f"{self.onnx_node.name}: {levels}"
            n = th * lanes
            if pos is not None:
                levels[pos] = (vec[0] // n, n * vec[1])
                if vec[0] == n:
                    del levels[pos]
            if th > 1:
                levels.append((th, vec[1]))
            else:
                par = [(lanes, vec[1])]
        d = len(levels)
        top = d - 1 - int(th > 1)
        mask = sum(1 << i for i in range(top - red + 1, top + 1))
        dims, coefs = _strip(levels)
        return Nest(fm, tuple(dims), tuple(coefs), -1), mask, par

    def _reorder(self) -> tuple[Nest | None, int]:
        """(output reorder nest, results per input beat) over elements of PE
        results, None if the dot products emit NHWC order."""
        lw = self.get_lowering()
        pe = self.get_nodeattr("PE")
        nf = lw.mh // pe
        th, lanes = self.get_tile_height(), self.get_pixel_lanes()
        if lanes > 1:
            return make_nest(nf * lanes, [(lanes, 1), (nf, lanes)], -1), lanes
        if th > 1:
            if nf == 1:
                return None, 1
            return make_nest(nf * th, [(th, 1), (nf, th)], -1), 1
        return lw.reorder_nest(pe), 1

    def get_generics(self, fpgapart: str, clk: float, narrow: bool = False) -> dict[str, Any]:
        """The generics of the dotprod composition; narrow: the weights never
        take the most negative value of their type."""
        lw = self.get_lowering()
        pe, simd = self.get_nodeattr("PE"), self.get_nodeattr("SIMD")
        idt, wdt, odt = (
            self.get_input_datatype(0),
            self.get_input_datatype(1),
            self.get_output_datatype(),
        )
        layout = self.get_weight_layout()
        dsp_block = resolve_dsp_block(self, fpgapart)
        e = self.get_elem_channels()
        h, w, c = (1, 1) + lw.ishape if len(lw.ishape) == 1 else lw.ishape
        crop = Border(*(max(0, -v) for v in lw.pad.onnx()))
        pad = Border(*(max(0, v) for v in lw.pad.onnx()))
        par: list[tuple[int, int]] = []
        if self.uses_window():
            # the window replaces the read nest, which then is a placeholder
            nest, mask = Nest(1, (1,), (0,)), 0
        else:
            nest, mask, par = self._read_nest()
        g: dict[str, Any] = dict(
            VERSION=DSP_VERSIONS[dsp_block],
            DEPTHWISE=int(lw.lanes),
            PE=pe,
            SIMD=simd,
            LANES=self.get_pixel_lanes(),
            TH=self.get_tile_height(),
            WSIMD=layout.wsimd,
            SEGMENTLEN=self._segment_len(dsp_block, clk),
            ACTIVATION_WIDTH=idt.bitwidth(),
            WEIGHT_WIDTH=wdt.bitwidth(),
            ACCU_WIDTH=odt.bitwidth(),
            NARROW_WEIGHTS=int(narrow),
            # BIPOLAR activations of an XNOR popcount arrive as bits
            SIGNED_ACTIVATIONS=int(idt.signed() and not self.is_xnor()),
            PUMPED_COMPUTE=int(self.get_nodeattr("pumpedCompute")),
            C=c,
            E=e,
            IH=h,
            IW=w,
            CROP_N=crop.top,
            CROP_E=crop.right,
            CROP_S=crop.bottom,
            CROP_W=crop.left,
            PAD_N=pad.top,
            PAD_E=pad.right,
            PAD_S=pad.bottom,
            PAD_W=pad.left,
            PAD_VALUE="%d'd%d"
            % (idt.bitwidth(), int(self.get_nodeattr("PadValue")) & ((1 << idt.bitwidth()) - 1)),
            FM_SIZE=nest.fm_size,
            D=len(nest.dims),
            DIMS=list(nest.dims),
            COEFS=list(nest.coefs),
            LAST_MASK=mask,
        )
        if self.uses_window():
            win = self.get_window()
            g.update(
                WINDOW=1,
                KH=win.kh,
                KW=win.kw,
                SH=win.sh,
                SW=win.sw,
                DH=win.dh,
                DW=win.dw,
                WIN_G=win.cols,
                WIN_NF=win.nf,
                WIN_R=win.split,
                WIN_FOLD=int(not lw.lanes and win.dw == 1),
                WIN_COLBUF=int(win.colbuf),
            )
        if par:
            g["LANE_COEF"] = par[0][1]
            g.update(
                {k: v for k, v in generics(Spec(nest.fm_size, 1, nest.seq(), tuple(par))).items()}
            )
        reorder, ri = self._reorder()
        if reorder is not None:
            g.update(
                REORDER=1,
                R_FM_SIZE=reorder.fm_size,
                R_D=len(reorder.dims),
                R_DIMS=list(reorder.dims),
                R_COEFS=list(reorder.coefs),
                R_I=ri,
            )
            if ri > 1:
                bank = generics(Spec(reorder.fm_size, ri, reorder.seq()))
                g.update({"R_" + k: bank[k] for k in _BANK_KEYS})
        key = self.get_dotp_fabric_key(fpgapart)
        if key is not None:
            sched = compressor_dotp.schedule_for(key)
            g.update(
                FABRIC=1,
                FABRIC_FAMILY=FAMILY_CODES[key.family],
                FABRIC_DEPTH=sched.pipeline_stages,
                FABRIC_COMB_DEPTH=key.comb_depth,
                FABRIC_ACC_KIND=key.acc_kind,
                FABRIC_BOOTH=int(key.booth),
                FABRIC_BIPOLAR=int(key.xnor),
                FABRIC_PRELOAD=key.preload,
                FABRIC_CACHE='"%s"' % self.get_nodeattr("compressor_dotp_cache"),
            )
        if self.get_nodeattr("addMultiImpl") == "compressor":
            # The index by its absolute path, as FINN's $readmemh files: the
            # out-of-context synthesis runs of block design module references
            # do not find it by plain name although registered as memory
            # initialization file, unlike xsim and a project's top synthesis.
            # Like the .dat files, this makes the packaged IP not relocatable.
            g.update(COMPRESSOR=1, CACHE='"%s"' % self.get_nodeattr("compressor_cache"))
        if lw.crop.any():
            oh, ow, mh = lw.out_full_shape
            g.update(
                OH=oh,
                OW=ow,
                OCF=mh // pe,
                OCROP_N=lw.crop.top,
                OCROP_E=lw.crop.right,
                OCROP_S=lw.crop.bottom,
                OCROP_W=lw.crop.left,
            )
        return g

    def narrow_weights(self, model: ModelWrapper) -> bool:
        """Whether the weights never take the most negative value of their
        type: constant weights (not dynamic, not runtime-writeable) above
        it."""
        w = model.get_initializer(self.onnx_node.input[1])
        return bool(
            w is not None
            and self.get_nodeattr("mem_mode") != "dynamic"
            and not self.get_nodeattr("runtime_writeable_weights")
            and float(np.min(w)) > self.get_input_datatype(1).min()
        )

    def _compressor(self) -> bool:
        """Whether the fabric additions are compressor trees."""
        return cast(bool, self.get_nodeattr("addMultiImpl") == "compressor")

    def _fabric(self) -> bool:
        """Whether the dot products are compressor trees on the fabric."""
        return cast(bool, self.get_nodeattr("dotpImpl") == "fabric")

    def get_dotp_fabric_key(self, fpgapart: str) -> compressor_dotp.DotpKey | None:
        """The compressor_dotp cache key of the fabric dot products, None on
        the DSPs. Mirrors the compress_dotp instantiation of dotp_axi.sv: per
        channel (pixel lanes), the activations take the place of the weights.
        The preload is the sign correction of the dot product of K products;
        an XNOR popcount (BIPOLAR x BIPOLAR) takes none."""
        if not self._fabric():
            return None
        ver = DSP_VERSIONS[resolve_dsp_block(self, fpgapart or None, record=False)]
        family = _FAMILY[ver]
        if self.is_xnor():
            return compressor_dotp.DotpKey(
                family,
                int(self.get_nodeattr("SIMD")),
                1,
                1,
                False,
                False,
                self.get_output_datatype().bitwidth(),
                comb_depth=FABRIC_COMB_DEPTH[family],
                xnor=True,
            )
        idt, wdt = self.get_input_datatype(0), self.get_input_datatype(1)
        a, w, sa = idt.bitwidth(), wdt.bitwidth(), idt.signed()
        if self.get_lowering().lanes:
            ww, aw, sw_, sa_ = a, w, sa, True
        else:
            ww, aw, sw_, sa_ = w, a, True, sa
        acc = self.get_output_datatype().bitwidth()
        booth = compressor_dotp.booth_selected(ww, aw, sw_, sa_)
        corr = compressor_dotp.correction(ww, aw, sw_, sa_, booth)
        return compressor_dotp.DotpKey(
            family,
            int(self.get_nodeattr("SIMD")),
            ww,
            aw,
            sw_,
            sa_,
            acc,
            comb_depth=FABRIC_COMB_DEPTH[family],
            acc_kind=0,
            booth=booth,
            enable=True,
            preload=(corr * self.get_lowering().k) % (1 << acc),
        )

    def get_add_multi_configs(
        self, model: ModelWrapper, fpgapart: str
    ) -> list[tuple[str, int, int, bool]]:
        """The compressor_sched keys (family, N, ARG_WIDTH, signed) of the
        compressor trees of the layer, none with addMultiImpl = "tree" or on
        the DSP58 INT8 core, which adds in its DSP cascade. Mirrors the core
        selection of dotp_axi.sv."""
        if self.get_nodeattr("addMultiImpl") != "compressor" or self._fabric():
            return []
        ver = DSP_VERSIONS[resolve_dsp_block(self, fpgapart or None, record=False)]
        idt, wdt = self.get_input_datatype(0), self.get_input_datatype(1)
        a, w, sa = idt.bitwidth(), wdt.bitwidth(), idt.signed()
        acc = self.get_output_datatype().bitwidth()
        narrow = self.narrow_weights(model)
        pumped = int(self.get_nodeattr("pumpedCompute"))
        dsp_simd = (int(self.get_nodeattr("SIMD")) + pumped) // (1 + pumped)
        chain = (dsp_simd + 2) // 3
        pe = int(self.get_nodeattr("PE"))
        int8_fit = ver == 3 and w <= 8 and a + (not sa) <= 9
        if self.get_lowering().lanes:
            lanes = self.get_pixel_lanes()
            num = lane_count(ver, a, sa, False, w, True)
            if int8_fit and lanes * chain <= -(-lanes // num) * dsp_simd:
                return []
            configs = add_multi_configs(ver, lanes, dsp_simd, a, sa, False, w, True, acc)
        else:
            num = lane_count(ver, w, True, narrow, a, sa)
            if int8_fit and num <= 3:
                return []
            configs = add_multi_configs(ver, pe, dsp_simd, w, True, narrow, a, sa, acc)
        return sorted((_FAMILY[ver], n, aw, signed) for n, aw, signed in configs)

    def _segment_len(self, dsp_block: str, clk: float) -> int:
        """DSP58 chain segment meeting the clock: ~0.741 ns through the first
        DSP, ~0.605 ns through each further one."""
        if dsp_block != "DSP58":
            return 0
        if clk <= 0.741:
            raise ValueError(f"{self.onnx_node.name}: infeasible clock target of {clk} ns")
        critical = int(np.floor((clk - 0.741) / 0.605 + 1))
        # the chain of dotp_axi: a pumped core takes half the SIMD per cycle
        pumped = int(self.get_nodeattr("pumpedCompute"))
        dsp_simd = (int(self.get_nodeattr("SIMD")) + pumped) // (1 + pumped)
        return int(min(critical, -(-dsp_simd // 3)))

    # -----------------------------------------------------------------------
    # Resources

    def _dsp_cores(self, fpgapart: str) -> tuple[int, bool, int, int]:
        """(VERSION, IS_INT8, NUM_LANES, DSP_SIMD) as dotp_axi.sv selects its
        core, the weights not assumed narrow."""
        ver = DSP_VERSIONS[resolve_dsp_block(self, fpgapart or None, record=False)]
        idt, wdt = self.get_input_datatype(0), self.get_input_datatype(1)
        a, w, sa = idt.bitwidth(), wdt.bitwidth(), idt.signed()
        simd = int(self.get_nodeattr("SIMD"))
        pumped = int(self.get_nodeattr("pumpedCompute"))
        dsp_simd = (simd + pumped) // (1 + pumped)
        chain = (dsp_simd + 2) // 3
        int8_fit = ver == 3 and w <= 8 and a + (not sa) <= 9
        depthwise = self.get_lowering().lanes
        if depthwise:
            lanes = self.get_pixel_lanes()
            num = lane_count(ver, a, sa, False, w, True)
            is_int8 = int8_fit and lanes * chain <= -(-lanes // num) * dsp_simd
        else:
            num = lane_count(ver, w, True, False, a, sa)
            is_int8 = int8_fit and num <= 3
        return ver, is_int8, num, dsp_simd

    def dsp_estimation(self, fpgapart: str = "") -> int:
        """The DSP slices of dotp_axi: per PE the INT8 chain of SIMD/3 slices
        (DSP58), or SIMD slices per NUM_LANES packed results of the
        lane-sliced core (PE results, dense; LANES pixels, depthwise); none
        for the fabric dot products."""
        if self._fabric():
            return 0
        _, is_int8, num, dsp_simd = self._dsp_cores(fpgapart)
        pe = int(self.get_nodeattr("PE"))
        chain = (dsp_simd + 2) // 3
        if self.get_lowering().lanes:
            lanes = self.get_pixel_lanes()
            if is_int8:
                return pe * lanes * chain
            return pe * -(-lanes // num) * dsp_simd
        if is_int8:
            return pe * chain
        return -(-pe // num) * dsp_simd

    def get_dsp_chain_length(self, fpgapart: str = "") -> int:
        """DSP slices of the longest cascade (PCOUT to PCIN): the INT8 chain of
        SIMD/3 slices (DSP58), 1 for the lane-sliced core, which does not
        cascade, 0 for the fabric dot products."""
        if self._fabric():
            return 0
        _, is_int8, _, dsp_simd = self._dsp_cores(fpgapart)
        return (dsp_simd + 2) // 3 if is_int8 else 1

    def get_buffer_memories(self, fpgapart: str) -> list[tuple[int, int, str]]:
        """The buffer of the read nest (one memory, or the banks of pixel
        lanes) or the window's row buffers, and the output reorder's."""
        e = self.get_elem_channels() * self.get_input_datatype(0).bitwidth()
        if self.uses_window():
            mems = self.get_window_memories()
        else:
            nest, _, par = self._read_nest()
            spec = Spec(nest.fm_size, 1, nest.seq(), tuple(par))
            mems = _input_gen_memories(spec, e)
        reorder, ri = self._reorder()
        if reorder is not None:
            out = self.get_nodeattr("PE") * self.get_output_datatype().bitwidth()
            mems += _input_gen_memories(Spec(reorder.fm_size, ri, reorder.seq()), out)
        return mems

    def get_compute_luts(self, fpgapart: str) -> int:
        """dotp_axi and the control of the composite, fitted to out-of-context
        synthesis (test_dotprod_res_estimate): the output queue (a LUT per
        result bit, half behind the DSP58 INT8 core), per multiplication the
        operand slicing and fabric additions of the lane-sliced core (scaled by
        COMPRESSOR_LUT_SCALE for compressor trees; plus the tile buffer of
        TH > 1), the window's tap selection and width split, pad, crop and the reorders'
        control."""
        pe, simd = int(self.get_nodeattr("PE")), int(self.get_nodeattr("SIMD"))
        acc = self.get_output_datatype().bitwidth()
        a = self.get_input_datatype(0).bitwidth()
        w = self.get_input_datatype(1).bitwidth()
        th, lanes = self.get_tile_height(), self.get_pixel_lanes()
        _, is_int8, _, _ = self._dsp_cores(fpgapart)
        rows = pe * lanes
        if self._fabric():
            # compressor trees absorbing the bit products (with the
            # accumulator and the output queue): per multiplication about
            # 0.75 LUT per product bit pair and 0.4 per operand bit, per XNOR
            # 1.2 LUTs
            if self.is_xnor():
                per_mul = FABRIC_LUTS_PER_XNOR
            else:
                per_mul = FABRIC_LUTS_PER_BIT2 * w * a + FABRIC_LUTS_PER_BIT * (w + a)
            luts = 60 + int(per_mul * rows * simd)
        elif is_int8:
            luts = 100 + rows * acc // 2 + rows * simd // 2
        else:
            # the operand slicing and the fabric additions per multiplication:
            # compressor trees take about half the LUTs of binary adder trees
            per_mul = (6 + a + w) * (COMPRESSOR_LUT_SCALE if self._compressor() else 1)
            luts = 100 + rows * acc + int((per_mul + (2 * w if th > 1 else 0)) * rows * simd)
        lw = self.get_lowering()
        if lw.pad.any():
            luts += 30
        if lw.crop.any():
            luts += 30
        if self._reorder()[0] is not None:
            luts += 40
        if self.uses_window():
            win = self.get_window()
            bits = win.storage(self.get_elem_channels(), a)
            if win.colbuf:
                # counters and credits; the rotation of the G buffers onto the
                # slots of a beat unless every window starts in buffer 0
                beat = win.cols * win.kh * self.get_elem_channels() * a
                luts += 100 + (beat if win.cols > 1 and win.sw % win.cols else 0)
            else:
                # selection of the beat's columns among the S sub-beats (none
                # for whole windows, S = 1)
                luts += 50 + (bits["register_bits"] // 4 if win.subbeats > 1 else 0)
            luts += _split_mux_luts(win.split, simd * a * (pe if lw.lanes else 1))
        return int(luts)

    # -----------------------------------------------------------------------
    # HDL generation

    def generate_hdl(self, model: ModelWrapper, fpgapart: str, clk: float) -> None:
        errs = self.get_config_errors()
        reason = dotprod_rtl_unsupported(self, fpgapart, self._fabric())
        if reason is not None:
            errs.append(reason)
        if errs:
            raise ValueError(f"{self.onnx_node.name}: {'; '.join(errs)}")
        code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen")
        self.generate_params(model, code_gen_dir)
        narrow = self.narrow_weights(model)
        top = self.get_verilog_top_module_name()
        values: dict[str, Any] = {
            "TOP_MODULE_NAME": top,
            "WEIGHT_BITS": byte_aligned(self.get_kernel_instream_width(1)),
            "INPUT_BITS": self.get_instream_width_padded(0),
            "OUTPUT_BITS": self.get_outstream_width_padded(0),
        }
        g = self.get_generics(fpgapart, clk, narrow)
        lines = []
        for key, value in g.items():
            if isinstance(value, list):
                value = "'{%s}" % ", ".join(map(str, value))
            lines.append("\t\t.%s(%s)" % (key, value))
        values["GENERICS"] = ",\n".join(lines)
        sim_behav = self._compressor() and self.get_nodeattr("compressorSim") == "behavioral"
        values["COMPRESSOR_BEHAVIORAL"] = int(sim_behav)
        hdl = resources.join("rtllib", "dotp/hdl")
        for template, suffix in (
            ("dotprod_template.v", ".v"),
            ("dotprod_core_template.sv", "_core.sv"),
        ):
            with open(os.path.join(hdl, template)) as f:
                text = f.read()
            for key, value in values.items():
                text = text.replace(f"${key}$", str(value))
            with open(os.path.join(code_gen_dir, top + suffix), "w") as f:
                f.write(text)
        self.generate_infra_hdl(fpgapart, clk)
        self.set_nodeattr("gen_top_module", top)
        self.set_nodeattr("ipgen_path", code_gen_dir)
        self.set_nodeattr("ip_path", code_gen_dir)

    def get_rtl_file_list(self, abspath: bool = False) -> list[str]:
        if abspath:
            code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen") + "/"
            rtllib = resources.path("rtllib") + "/"
        else:
            code_gen_dir = rtllib = ""
        top = self.get_nodeattr("gen_top_module")
        files = [rtllib + f for f in RTL_FILES]
        if self.get_nodeattr("addMultiImpl") == "compressor" or self._fabric():
            fabric = FABRIC_FILES if self._fabric() else []
            files[1:1] = [rtllib + f for f in COMPRESSOR_FILES + fabric]
        files += [f"{code_gen_dir}{top}_core.sv", f"{code_gen_dir}{top}.v"]
        return files + self.get_compressor_cache_files(abspath)

    def get_compressor_cache_files(self, abspath: bool = False) -> list[str]:
        """The project's compressor schedule cache, the index and its schedule
        files, read during the VHDL elaboration. Empty without a cache."""
        files = []
        index = self.get_nodeattr("compressor_cache")
        if self.get_nodeattr("addMultiImpl") == "compressor" and index:
            files += [str(f) for f in compressor_sched.cache_files(index)]
        index = self.get_nodeattr("compressor_dotp_cache")
        if self._fabric() and index:
            files += [str(f) for f in compressor_dotp.dotp_cache_files(index)]
        return files if abspath else [os.path.basename(f) for f in files]

    def adapt_for_loop_body(self, input_types: Any) -> None:
        """Weights indexed per loop iteration (mlo_max_iter, set by
        LoopRolling) are fetched from external memory: mem_mode external_mem
        with the layer index input of fetch_weights. Streamed activations as
        weights (dynamic) are not indexed and keep their mem_mode."""
        if self.get_nodeattr("mlo_max_iter") > 0:
            self.set_nodeattr("mem_mode", "external_mem")

    def get_kernel_clk2x(self) -> bool:
        return bool(self.get_nodeattr("pumpedCompute"))

    def instantiate_ip(self, cmd: list[str], hier: str | None) -> str:
        """The kernel as a module reference, its ap_clk2x on ap_clk unless
        the compute is pumped."""
        cmd += [
            "add_files -norecurse %s" % tcl_list(f) for f in self.get_rtl_file_list(abspath=True)
        ]
        if self.get_nodeattr("addMultiImpl") == "compressor" or self._fabric():
            rtllib = resources.path("rtllib")
            vhdl = [
                os.path.join(rtllib, f)
                for f in COMPRESSOR_FILES + (FABRIC_FILES if self._fabric() else [])
                if f.endswith(".vhdl")
            ]
            cmd.append("set_property FILE_TYPE {VHDL 2019} [get_files %s]" % tcl_list(*vhdl))
            cache = self.get_compressor_cache_files(abspath=True)
            if cache:
                # read during elaboration: the packaged IP carries memory
                # initialization files along
                cmd.append(
                    "set_property FILE_TYPE {Memory Initialization Files} [get_files %s]"
                    % tcl_list(*cache)
                )
        name = self.onnx_node.name
        cell = name if hier is None else f"{hier}/{name}"
        cmd.append(
            "create_bd_cell -type %s -reference %s /%s"
            % ("module" if hier is None else "hier", self.get_nodeattr("gen_top_module"), cell)
        )
        if not self.get_kernel_clk2x():
            clk = f"{hier}/ap_clk" if hier is not None else f"{cell}/ap_clk"
            cmd.append(f"connect_bd_net [get_bd_pins {clk}] [get_bd_pins {cell}/ap_clk2x]")
        return cell

    # -----------------------------------------------------------------------
    # Simulation

    def execute_node(self, context: dict[str, np.ndarray], graph: GraphProto) -> None:
        """The layer in rtlsim, else the Python reference."""
        if self.get_nodeattr("exec_mode") != "rtlsim":
            DotProd.execute_node(self, context, graph)
            return
        self.execute_rtlsim(context)

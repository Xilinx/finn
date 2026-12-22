# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""The DotProd layer: matrix-vector products and convolutions of every kind
(dense, grouped, depthwise, transposed, 1D and 2D, XNOR popcount) as one
hardware layer.

The layer is a composition of the libraries underneath it:

- ``finn.util.dotp_lowering`` describes the layer (``get_lowering()``): the pad
  stage, the read nest of ``input_gen``, the dot products, the output reorder
  and crop, and the reference executor;
- ``finn.util.weight_layout`` serves the logical weight matrix of the lowering
  (``get_weight_layout()``): tiles, stream beats, files and server parameters;
- the backends instantiate the HLS (``DotProd_hls``) or the RTL (``DotProd_rtl``)
  kernels of the kernel library (``finnlib``) for this composition;
- with several kernel positions per beat (a SIMD of a dense convolution
  that does not divide its channels, SIMD > 1 of a depthwise one), the
  window core (``finn.util.window``) serves the dot products instead of the
  read nest, and the weight columns follow its order
  (``Window.weight_order``); a width split behind it cuts each of its beats
  into dot-product beats of SIMD products, in the same order, so that every
  divisor of KH*KW*C (dense) or KH*KW (depthwise) is a legal SIMD.

The node attributes are those that rebuild the lowering, the folding and the
datatypes. Tensors are channels-last: the input is ``(*numInputVectors, K)`` for a
matrix-vector product and ``(*numInputVectors, [H,] W, C)`` for a convolution,
the weights keep the layout of the ONNX operator they come from (MatMul
(K, MH), Conv (MH, C/G, [KH,] KW), ConvTranspose (C, MH, [KH,] KW)).

A product of BIPOLAR activations and BIPOLAR weights is an XNOR popcount: the
output is the number P of matching positions, an unsigned value in [0, K], as
computed by XnorPopcountMatMul. Both operands may arrive in their BINARY
encoding {0, 1} (the form ConvertBipolarToXnorPopcount produces); every value
greater than zero counts as +1.
"""

import dataclasses
import math
import numpy as np
import os
import warnings
from onnx import GraphProto
from qonnx.core.datatype import BaseDataType, DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.util.basic import (
    calculate_matvec_accumulator_range,
    get_by_name,
    roundup_to_integer_multiple,
)
from typing import Any, cast

from finn.custom_op.fpgadataflow.hwcustomop import HWCustomOp
from finn.transformation.fpgadataflow.fifo_sizing.tav import load_tav_npy, save_tav_npy
from finn.transformation.fpgadataflow.fifo_sizing.tree_models.base import model_for
from finn.util import finnlib
from finn.util.basic import is_versal, tcl_list
from finn.util.data_packing import npy_to_rtlsim_input, rtlsim_output_to_npy
from finn.util.dotp_lowering import (
    ConvLowering,
    DeconvLowering,
    DepthwiseLowering,
    FcLowering,
    Lowering,
    conv_lowering,
    deconv_lowering,
    execute,
)
from finn.util.memstream import memstream_files
from finn.util.mlo import DMA_DATA_BITS, mlo_set_select_bits
from finn.util.resource_models import (
    memory_cost,
    resolve_delay_style,
    resolve_memory_style,
)
from finn.util.rtl_wrapper import file_names
from finn.util.weight_layout import (
    FETCH_IDX_BITS,
    WeightLayout,
    to_hex,
    write_server_wrapper,
)
from finn.util.window import Window

#: mem_modes with a weight stream into the dot-product kernel (in1)
STREAMED_MEM_MODES = ("internal_decoupled", "external", "dynamic", "external_mem")

#: mem_modes whose weights may change after the build
CHANGEABLE_MEM_MODES = ("external", "dynamic", "external_mem")

#: mem_modes whose weight server sits next to the kernel in a block-design
#: hierarchy of the layer, by the suffix of the server's wrapper module
SERVER_WRAPPERS = {
    "internal_decoupled": "_memstream_wrapper",
    "dynamic": "_dynamic_load_wrapper",
    "external_mem": "_fetch_weights_wrapper",
}

#: The kernel library's weight servers, by mem_mode
SERVER_KERNELS = {
    "dynamic": "infra/dynamic_load_axi",
    "external_mem": "infra/fetch_weights_axi",
}

#: Upper bound on the layers of a multi-layer offload a fetch_weights unit serves
FETCH_MAX_LAYERS = 64

_AXIS = "xilinx.com:interface:axis_rtl:1.0"
_AXIMM = "xilinx.com:interface:aximm_rtl:1.0"


class DotProd(HWCustomOp):
    """Backend-agnostic DotProd layer, see the module docstring."""

    def get_nodeattr_types(self) -> dict[str, Any]:
        my_attrs: dict[str, Any] = {
            # the layer kind: "fc" (MatMul), "conv" (Conv, incl. grouped and
            # depthwise) or "deconv" (ConvTranspose)
            "Kind": ("s", True, "", {"fc", "conv", "deconv"}),
            # input channels C (fc: the dot product length K) and output
            # channels MH
            "IFMChannels": ("i", True, 0),
            "OFMChannels": ("i", True, 0),
            # leading dimensions of the input, each a frame of its own: batch,
            # and for a matrix-vector product also heads, sequence or pixels
            "numInputVectors": ("ints", False, [1]),
            # convolution geometry, 1 (W) or 2 (H, W) spatial dimensions as in
            # ONNX; Padding as ONNX pads (begins, then ends)
            "IFMDim": ("ints", False, [1, 1]),
            "KernelSize": ("ints", False, [1, 1]),
            "Stride": ("ints", False, [1, 1]),
            "Dilation": ("ints", False, [1, 1]),
            "Padding": ("ints", False, [0, 0, 0, 0]),
            "Group": ("i", False, 1),
            "PadValue": ("i", False, 0),
            # output size of a transposed convolution (deconv only): it covers
            # the trailing pads and output_padding, only the begins of Padding
            # are used
            "OFMDim": ("ints", False, []),
            # folding: products per dot product and beat, output channels per beat
            "PE": ("i", False, 1),
            "SIMD": ("i", False, 1),
            "inputDataType": ("s", True, ""),
            "weightDataType": ("s", True, ""),
            # the accumulator: DotProd never fuses an activation
            "outputDataType": ("s", True, ""),
            # weight source: embedded in the kernel (HLS), a memstream next to
            # it, a stream from outside (external) or a dynamic operand
            "mem_mode": (
                "s",
                False,
                "internal_decoupled",
                {"internal_embedded", "internal_decoupled", "external", "dynamic", "external_mem"},
            ),
            "ram_style": ("s", False, "auto", {"auto", "block", "distributed", "ultra"}),
            "runtime_writeable_weights": ("i", False, 0, {0, 1}),
            # the memstream (internal_decoupled) runs on ap_clk2x and stores
            # a beat as two lines of half the width
            "pumpedMemory": ("i", False, 0, {0, 1}),
            # cycles per inference the layer may take, its target from
            # folding (SetFolding): a dense window takes the cheapest plan
            # within it (get_window_plan); 0, no budget: the fewest cycles
            "cycleBudget": ("i", False, 0),
        }
        my_attrs.update(super().get_nodeattr_types())
        # "rtl" takes the DSP slices or fabric dot products by the standard rule
        # (fabric_dotp_max_bits); "rtl_dsp" and "rtl_fabric" ask for one of them
        my_attrs["preferred_impl_style"] = (
            "s",
            False,
            "",
            {"", "hls", "rtl", "rtl_dsp", "rtl_fabric"},
        )
        # the weights are the second stream input, outside or dynamic
        my_attrs["inFIFODepths"] = ("ints", False, [2, 2])
        return my_attrs

    # -----------------------------------------------------------------------
    # Lowering

    def _spatial(self, name: str) -> list[int]:
        return [int(v) for v in self.get_nodeattr(name)]

    def get_lowering(self) -> Lowering:
        """The lowering of this layer (``finn.util.dotp_lowering``)."""
        kind = self.get_nodeattr("Kind")
        c = int(self.get_nodeattr("IFMChannels"))
        mh = int(self.get_nodeattr("OFMChannels"))
        if kind == "fc":
            return FcLowering(k_in=c, mh_out=mh)
        ifm = self._spatial("IFMDim")
        kernel = self._spatial("KernelSize")
        ishape = [1, c] + ifm
        if kind == "conv":
            g = int(self.get_nodeattr("Group"))
            return conv_lowering(
                ishape,
                [mh, c // g] + kernel,
                kernel,
                self._spatial("Stride"),
                self._spatial("Dilation"),
                self._spatial("Padding"),
                g,
                int(self.get_nodeattr("PadValue")),
            )
        return deconv_lowering(
            ishape,
            [c, mh] + kernel,
            [1, mh] + self._spatial("OFMDim"),
            kernel,
            self._spatial("Stride"),
            self._spatial("Dilation"),
            self._spatial("Padding"),
        )

    def is_xnor(self) -> bool:
        """BIPOLAR x BIPOLAR: the output is the XNOR popcount."""
        bipolar = DataType["BIPOLAR"]
        return self.get_input_datatype(0) == bipolar and self.get_input_datatype(1) == bipolar

    def get_tile_height(self) -> int:
        """TH, the vectors sharing a weight tile (RTL only)."""
        return 1

    def get_pixel_lanes(self) -> int:
        """Output pixels per dot-product beat of a depthwise layer (RTL only)."""
        return 1

    def get_elem_channels(self) -> int:
        """Channels per beat of the input stream: SIMD, or PE for depthwise;
        for a dense layer served by the window the channels of its columns
        (``get_window_plan``)."""
        lw = self.get_lowering()
        if self.uses_window() and not lw.lanes:
            return self.get_window_plan()[1]
        return lw.elem_channels(self.get_nodeattr("SIMD"), self.get_nodeattr("PE"))

    # -----------------------------------------------------------------------
    # Window backend: several kernel positions per beat

    def uses_window(self) -> bool:
        """Whether the window core (shape/window, finn::Window of
        hls/shape/window.hpp in the kernel library)
        serves the dot products instead of the read nest of input_gen: for a
        dense convolution (G = 1) with a SIMD that does not divide the
        channels C, for a depthwise one with SIMD > 1 kernel taps per beat.
        A grouped convolution keeps SIMD within C/G (the read nest)."""
        lw = self.get_lowering()
        simd = int(self.get_nodeattr("SIMD"))
        if isinstance(lw, DepthwiseLowering):
            return simd > 1
        if not isinstance(lw, ConvLowering):
            return False
        return simd > lw.c // lw.groups or (lw.groups == 1 and lw.c % simd != 0)

    def get_window_servers(self, win: Window) -> list[Window]:
        """The servers the backend offers for the dense window ``win``
        (channel folds as columns, without dilation; the window core's
        geometry), its preferred one first: here the window core only."""
        return [win]

    def get_colbuf_depth(self, win: Window) -> int:
        """Entries per column buffer of the dense window ``win``: the least
        depth rounded up to the 32 entries a LUTRAM column has anyway, at
        most a band ahead (S + W/G), as more lets the input run no further
        ahead of a band start."""
        least = win.colbuf_min_depth
        return min(32 * -(-least // 32), max(least, win.subbeats + win.w // win.cols))

    def _window_servers(self, win: Window) -> list[Window]:
        """The window core and the column buffers (colbuf_window, at
        get_colbuf_depth) of both backends for the dense window ``win``,
        as restricted by windowImpl. Preferred by the sub-beats per window:
        the column buffers from S = 4 on, and for S = 3 if no output rotation
        is needed (G = 1 or G dividing SW), as their LUTRAM and rotation
        outweigh the registers of short windows (out-of-context place and
        route on xczu7ev)."""
        impl = self.get_nodeattr("windowImpl")
        core = dataclasses.replace(win, colbuf=False, depth=None)
        if (win.lanes, win.cf, win.dh, win.dw) != (1, 1, 1, 1):
            return [core] if impl != "colbuf" else []
        cols = dataclasses.replace(core, colbuf=True)
        cols = dataclasses.replace(cols, depth=self.get_colbuf_depth(cols))
        s, g = win.subbeats, win.cols
        prefer_cols = s >= 4 or (s == 3 and (g == 1 or win.sw % g == 0))
        servers = {"window": core, "colbuf": cols}
        order = ["colbuf", "window"] if prefer_cols else ["window", "colbuf"]
        return [servers[k] for k in order if impl in ("auto", k)]

    def get_window(self) -> Window:
        """The window core of the layer (see uses_window and
        get_window_plan)."""
        return self.get_window_plan()[0]

    def get_window_plan(self) -> tuple[Window, int]:
        """The window of the layer and the channels E of its columns. A beat
        carries KH x G kernel positions of E channels (dense) or PE channels
        (depthwise), for SIMD products per dot-product beat:

        - Dense without dilation (DW = 1): the C/E channel folds of a pixel
          are taken as adjacent columns of E channels, so that the window
          sees a feature map C/E times as wide with KW and SW in columns and
          keeps the im2col order of the elements. The candidates are the E
          dividing C and the G dividing KW*C/E whose beat KH*G*E is a
          multiple of SIMD, each with the servers of the backend
          (get_window_servers). The dot products take the same cycles for
          all of them, the input does not: wider columns take fewer input
          beats, deeper column buffers wait less at band starts. Of the
          candidates whose cycles stay within max(dot-product beats,
          cycleBudget), the cheapest is taken: the smallest beat, then the
          backend's preferred server, then the most channels E; if none
          does, the fewest cycles. Without a budget a layer thus gets its
          fewest cycles at the least cost, with one (SetFolding's target)
          the least cost within it.
        - Dense with dilation: E = C, G a divisor of KW.
        - Depthwise: E = 1 channel of PE per tap, G a divisor of KW.

        A width split cuts a larger beat into ``split`` = KH*G*E/SIMD (dense)
        or KH*G/SIMD (depthwise) dot-product beats. A dense window is
        replayed for each of the NF row blocks. Raises ValueError for a SIMD
        that does not divide the dot product."""
        lw = self.get_lowering()
        simd, pe = int(self.get_nodeattr("SIMD")), int(self.get_nodeattr("PE"))
        if not isinstance(lw, (ConvLowering, DepthwiseLowering)):
            raise ValueError(f"the window serves convolutions, not {lw.kind}")
        kh, kw = lw.kernel
        lanes = self.get_pixel_lanes()
        if isinstance(lw, DepthwiseLowering):
            if lw.c % pe != 0:
                raise ValueError(f"PE ({pe}) must divide C ({lw.c})")
            if (kh * kw) % simd != 0:
                raise ValueError(f"SIMD ({simd}) must divide KH*KW ({kh * kw})")
            # SIMD counts kernel taps of PE channels each
            g = min(g for g in range(1, kw + 1) if kw % g == 0 and (kh * g) % simd == 0)
            split = kh * g // simd
            if split > 1 and lanes > 1:
                raise ValueError(
                    f"SIMD ({simd}) splits the window beats of KH x G = {kh} x {g} positions, "
                    f"which excludes pixel lanes (Lanes={lanes})"
                )
            kw_dw: dict[str, Any] = dict(lw.window_kwargs(lw.c // pe, 1))
            return Window(**kw_dw, lanes=lanes, g=g, split=split), 1
        if lw.groups != 1:
            raise ValueError(f"SIMD ({simd}) beyond C/G needs a dense convolution (G = 1)")
        if lw.mh % pe != 0:
            raise ValueError(f"PE ({pe}) must divide MH ({lw.mh})")
        c, nf = lw.c, lw.mh // pe
        if (kh * kw * c) % simd != 0:
            raise ValueError(f"SIMD ({simd}) must divide KH*KW*C ({kh * kw * c})")
        kwargs: dict[str, Any] = dict(lw.window_kwargs(1, nf))
        if kwargs["dw"] != 1:
            g = min(g for g in range(1, kw + 1) if kw % g == 0 and (kh * g * c) % simd == 0)
            return Window(**kwargs, g=g, split=kh * g * c // simd), c
        # channel folds as columns: every (E, G, server), cheapest first
        cands = []
        for e in (e for e in range(c, 0, -1) if c % e == 0):
            cf = c // e
            cols = kw * cf
            geom = dict(kwargs, w=kwargs["w"] * cf, kw=cols, sw=kwargs["sw"] * cf)
            # G dividing the columns of a kernel row with a multiple of SIMD
            # products per beat: the multiples of g0
            g0 = simd // math.gcd(simd, kh * e)
            for g in (g for g in range(g0, cols + 1, g0) if cols % g == 0):
                beat = kh * g * e
                win = Window(**geom, g=g, split=beat // simd)
                for rank, server in enumerate(self.get_window_servers(win)):
                    cands.append(((beat, rank, -e), server, e))
        if not cands:
            raise ValueError(f"no window server for SIMD ({simd}) by windowImpl")
        cands.sort(key=lambda cand: cand[0])
        # the dot-product beats per frame, the same for every candidate
        first = cands[0][1]
        compute = first.windows * first.nf * first.subbeats * first.split
        frames = self.get_frames()
        limit = max(compute * frames, int(self.get_nodeattr("cycleBudget")))
        best: tuple[int, Window, int] | None = None
        for _, win, e in cands:
            # a frame takes its input beats at least: skip what cannot win
            floor = win.in_beats * frames
            if floor > limit and best is not None and floor >= best[0]:
                continue
            cycles = win.cycles() * frames
            if cycles <= limit:
                return win, e
            if best is None or cycles < best[0]:
                best = (cycles, win, e)
        assert best is not None
        return best[1], best[2]

    def get_window_order(self) -> list[int]:
        """The window's order of the K elements of a dot product, as indices
        into the column order of the logical weight matrix. The width split
        takes SIMD consecutive elements of a window beat per dot-product beat,
        lowest first, which keeps this order. Channel folds taken as columns
        keep the im2col order of the elements (kh, kw, c)."""
        lw = self.get_lowering()
        win, e = self.get_window_plan()
        # one channel fold covers the dot product: the channels of a column
        # (dense) or a single channel's taps (depthwise)
        c = 1 if lw.lanes else e
        return dataclasses.replace(win, cf=1, colbuf=False, depth=None).weight_order(c)

    def get_frames(self) -> int:
        """Frames per inference: the product of numInputVectors."""
        return int(math.prod(self.get_nodeattr("numInputVectors")))

    def get_vectors(self) -> int:
        """Activation vectors (dot products of one row block) per inference:
        the input vectors of a matrix-vector product, the output pixels of a
        convolution and the (window, phase) pairs of a transposed one; the
        weight serving replays its matrix once per TH*LANES*P of them."""
        lw = self.get_lowering()
        if isinstance(lw, FcLowering):
            per_frame = 1
        elif isinstance(lw, DeconvLowering):
            ah, aw = lw.axes
            per_frame = ah.blocks * aw.blocks * lw.phases
        else:
            per_frame = lw.oshape[0] * lw.oshape[1]
        return self.get_frames() * per_frame

    # -----------------------------------------------------------------------
    # Datatypes and shapes

    def get_input_datatype(self, ind: int = 0) -> BaseDataType:
        if ind == 0:
            return DataType[self.get_nodeattr("inputDataType")]
        if ind == 1:
            return DataType[self.get_nodeattr("weightDataType")]
        raise ValueError(f"{self.onnx_node.name}: invalid input index {ind}")

    def get_output_datatype(self, ind: int = 0) -> BaseDataType:
        return DataType[self.get_nodeattr("outputDataType")]

    def _spatial_dims(self) -> int:
        """Spatial dimensions of the activation tensors: 0 (fc), 1 or 2."""
        return 0 if self.get_nodeattr("Kind") == "fc" else len(self.get_nodeattr("IFMDim"))

    def _io_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        """A per-frame lowering shape (H, W, C) or (K,) in the tensor's
        dimensions, with the leading numInputVectors."""
        nd = self._spatial_dims()
        inner = shape[-1 - nd :]
        return tuple(int(v) for v in self.get_nodeattr("numInputVectors")) + tuple(inner)

    def get_weight_shape(self) -> tuple[int, ...]:
        """Shape of the weight tensor (input 1), in the layout of its ONNX
        operator; dynamic weights carry one matrix per vector group (see
        get_weight_matrices)."""
        c, mh = int(self.get_nodeattr("IFMChannels")), int(self.get_nodeattr("OFMChannels"))
        kind = self.get_nodeattr("Kind")
        if kind == "fc":
            if self.get_nodeattr("mem_mode") == "dynamic":
                lead = tuple(int(v) for v in self.get_nodeattr("numInputVectors")[:-1])
                return lead + (c, mh)
            return (c, mh)
        kernel = tuple(self._spatial("KernelSize"))
        if kind == "conv":
            return (mh, c // int(self.get_nodeattr("Group"))) + kernel
        return (c, mh) + kernel

    def get_normal_input_shape(self, ind: int = 0) -> tuple[int, ...]:
        if ind == 1:
            return self.get_weight_shape()
        return self._io_shape(self.get_lowering().ishape)

    def get_normal_output_shape(self, ind: int = 0) -> tuple[int, ...]:
        return self._io_shape(self.get_lowering().oshape)

    def get_folded_input_shape(self, ind: int = 0) -> tuple[int, ...]:
        if ind == 1:
            layout = self.get_weight_layout()
            if self.get_nodeattr("mem_mode") == "dynamic":
                # the input of the dynamic loader: W.T of each matrix, PE wide
                return self.get_weight_shape()[:-2] + (layout.k * layout.nf, layout.pe)
            return (1, self.get_weight_passes() * layout.beats, layout.wsimd)
        shape = self.get_normal_input_shape()
        e = self.get_elem_channels()
        return shape[:-1] + (shape[-1] // e, e)

    def get_folded_output_shape(self, ind: int = 0) -> tuple[int, ...]:
        shape = self.get_normal_output_shape()
        pe = self.get_nodeattr("PE")
        return shape[:-1] + (shape[-1] // pe, pe)

    def get_instream_width(self, ind: int = 0) -> int:
        """Width of input ind at the layer's interface: for dynamic weights
        the input of the dynamic loader (PE weights), otherwise that of the
        kernel (get_kernel_instream_width)."""
        if ind == 1 and self.get_nodeattr("mem_mode") == "dynamic":
            return self.get_weight_layout().dynload_bits
        return self.get_kernel_instream_width(ind)

    def get_kernel_instream_width(self, ind: int = 0) -> int:
        """Width of input ind of the kernel: the weight stream beats of the
        streamed mem_modes (0 for embedded weights)."""
        if ind == 1:
            if self.get_nodeattr("mem_mode") not in STREAMED_MEM_MODES:
                return 0
            return self.get_weight_layout().beat_bits
        return self.get_elem_channels() * self.get_input_datatype(0).bitwidth()

    def get_outstream_width(self, ind: int = 0) -> int:
        return cast(int, self.get_nodeattr("PE") * self.get_output_datatype().bitwidth())

    def get_number_output_values(self) -> int:
        return int(np.prod(self.get_folded_output_shape()[:-1]))

    # -----------------------------------------------------------------------
    # Weights

    def get_weight_layout(self) -> WeightLayout:
        """The layout of the served weights (``finn.util.weight_layout``)."""
        lw = self.get_lowering()
        shape = (lw.phases, lw.mh, lw.k) if isinstance(lw, DeconvLowering) else (lw.mh, lw.k)
        return WeightLayout(
            shape,
            self.get_nodeattr("PE"),
            self.get_nodeattr("SIMD"),
            self.get_input_datatype(1),
            depthwise=lw.lanes,
            th=self.get_tile_height(),
            lanes=self.get_pixel_lanes(),
        )

    def get_weight_matrices(self) -> int:
        """Weight matrices per inference: dynamic weights take one per group
        of the numInputVectors[-1] vectors sharing the leading dimensions
        (e.g. per batch and head of an attention), static weights one."""
        if self.get_nodeattr("mem_mode") != "dynamic":
            return 1
        return int(math.prod(self.get_nodeattr("numInputVectors")[:-1]))

    def get_weight_passes(self) -> int:
        """Passes over the weight matrices per inference, all matrices."""
        mats = self.get_weight_matrices()
        return mats * self.get_weight_layout().passes(self.get_vectors() // mats)

    def get_logical_weights(self, w: np.ndarray) -> np.ndarray:
        """The logical weight matrix of the ONNX weights w, BIPOLAR weights as
        +-1 (any value greater than zero is +1); one per matrix (leading axis)
        for dynamic weights."""
        w = np.asarray(w).reshape(self.get_weight_shape())
        if self.get_input_datatype(1) == DataType["BIPOLAR"]:
            w = np.where(w > 0, 1, -1)
        lw = self.get_lowering()
        if self.get_nodeattr("mem_mode") == "dynamic":
            mats = w.reshape((-1,) + self.get_weight_shape()[-2:])
            return np.stack([lw.weights(m) for m in mats])
        wl = lw.weights(w)
        if self.uses_window():
            # the columns in the order the window delivers the activations
            wl = wl[..., self.get_window_order()]
        return wl

    def get_weight_stream(self, w: np.ndarray) -> np.ndarray:
        """The weight stream into the kernel over an inference, as values
        (1, beats, WSIMD) for npy2tensorstream and npy_to_rtlsim_input: the
        passes over each matrix in turn."""
        layout = self.get_weight_layout()
        wl = self.get_logical_weights(w)
        if self.get_nodeattr("mem_mode") != "dynamic":
            return layout.stream_npy(wl, self.get_weight_passes())
        passes = self.get_weight_passes() // len(wl)
        return np.concatenate([layout.stream_npy(m, passes) for m in wl], axis=1)

    def generate_params(self, model: ModelWrapper, path: str, fpgapart: str | None = None) -> None:
        """The weight files of the mem_mode: the embedded tile array (params.h)
        or the memstream image (memblock.dat)."""
        w = model.get_initializer(self.onnx_node.input[1])
        mem_mode = self.get_nodeattr("mem_mode")
        if w is None:
            if mem_mode in ("internal_embedded", "internal_decoupled"):
                raise ValueError(f"{self.onnx_node.name}: mem_mode {mem_mode} needs static weights")
            return
        layout = self.get_weight_layout()
        if mem_mode == "internal_embedded":
            with open(f"{path}/params.h", "w") as f:
                f.write(layout.hls_header(self.get_logical_weights(w)))
        elif mem_mode == "external_mem":
            # the external memory image, one bus word per line
            words = layout.ddr_image(self.get_logical_weights(w))
            with open(f"{path}/memblock.dat", "w") as f:
                f.write("\n".join(to_hex(words, DMA_DATA_BITS)) + "\n")
        elif mem_mode == "internal_decoupled":
            lines = layout.memstream_init(
                self.get_logical_weights(w), pumped=bool(self.get_pumped_memory())
            )
            with open(f"{path}/memblock.dat", "w") as f:
                f.write("\n".join(lines) + "\n")

    def get_weight_mem_bytes(self) -> tuple[int, int]:
        """(size, offset) in bytes of the layer's weights in external memory
        (mem_mode external_mem): whole bus words, so the offset between the
        matrices of consecutive layers (LAYER_OFFS of fetch_weights) equals
        the size."""
        size = self.get_weight_layout().ddr_layer_bytes()
        return size, size

    def adapt_for_loop_body(self, input_types: Any) -> None:
        """Weights indexed per loop iteration (mlo_max_iter, set by
        LoopRolling) are fetched from external memory, which only DotProd_rtl
        does. LoopRolling swallows KeyError and AttributeError from this hook,
        hence a plain Exception."""
        if self.get_nodeattr("mlo_max_iter") > 0:
            raise Exception(
                f"{self.onnx_node.name}: multi-layer offload fetches the weights over AXI-MM, "
                "which needs DotProd_rtl; specialize before loop rolling"
            )

    def make_weight_file(self, w: np.ndarray, weight_file_mode: str, weight_file_name: str) -> None:
        """Write the weights w for the runtime: "decoupled_runtime" as the
        32-bit AXI-lite words that write them into the memstream, one hex
        word per line (the driver's runtime weight files)."""
        if weight_file_mode != "decoupled_runtime":
            raise ValueError(f"{self.onnx_node.name}: unknown weight_file_mode {weight_file_mode}")
        words = self.get_weight_layout().memstream_runtime_words(self.get_logical_weights(w))
        with open(weight_file_name, "w") as f:
            f.write("".join("%08x\n" % word for word in words))

    def get_iodma_weight_image(self, w: np.ndarray) -> np.ndarray:
        """The weights of an outside weight stream as an IODMA buffer of one
        pass (beats, WSIMD), replayed by the IODMA (burst mode wrap)."""
        return self.get_weight_layout().get_beats(self.get_logical_weights(w)).astype(np.float32)

    # -----------------------------------------------------------------------
    # Configuration

    def get_config_errors(self) -> list[str]:
        """The reasons why this configuration cannot be built, empty if none."""
        errs = []
        lw = self.get_lowering()
        simd, pe = self.get_nodeattr("SIMD"), self.get_nodeattr("PE")
        try:
            if self.uses_window():
                self.get_window()
            else:
                lw.check_folding(simd, pe)
        except ValueError as e:
            errs.append(str(e))
        idt, wdt = self.get_input_datatype(0), self.get_input_datatype(1)
        bipolar = DataType["BIPOLAR"]
        for name, dt in (("input", idt), ("weight", wdt)):
            if not (dt.is_integer() or dt == bipolar):
                errs.append(f"{name} datatype {dt.name} is not an integer type")
        if self.is_xnor() and (lw.pad.any() or lw.phases > 1):
            errs.append("an XNOR popcount takes neither padding nor transposed convolutions")
        if self.get_nodeattr("PadValue") != 0 and idt == bipolar:
            errs.append("bipolar activations take no pad value")
        mem_mode = self.get_nodeattr("mem_mode")
        if self.get_nodeattr("pumpedMemory") and mem_mode != "internal_decoupled":
            errs.append("pumpedMemory needs the memstream of mem_mode internal_decoupled")
        if mem_mode == "dynamic" and not isinstance(lw, FcLowering):
            errs.append("mem_mode dynamic applies to matrix-vector products (Kind fc)")
        if not errs:
            try:
                self.get_weight_passes()
            except ValueError as e:
                errs.append(str(e))
        return errs

    # FINN ops report their checks as messages; qonnx's base declares None
    def verify_node(self) -> list[str]:
        errs = self.get_config_errors()
        if errs:
            return [f"{self.onnx_node.name}: {e}" for e in errs]
        return ["DotProd configuration is valid."]

    def infer_node_datatype(self, model: ModelWrapper) -> None:
        """Take the input datatype from the graph, keeping a BIPOLAR input in
        its BINARY encoding, and annotate the output with the accumulator.
        A changed input datatype re-minimizes the accumulator for it, so that
        the output never stays narrower than the dot products of the new
        type (e.g. after a datatype change behind the layer's inference)."""
        node = self.onnx_node
        idt = model.get_tensor_datatype(node.input[0])
        own = self.get_input_datatype(0)
        binary_of_bipolar = own == DataType["BIPOLAR"] and idt == DataType["BINARY"]
        if idt != own and not binary_of_bipolar:
            warnings.warn(
                f"{node.name}: inputDataType changing from {own.name} to {idt.name} "
                "to match the graph"
            )
            self.set_nodeattr("inputDataType", idt.name)
            if idt.is_integer():
                self.minimize_accumulator_width(model)
        model.set_tensor_datatype(node.output[0], self.get_output_datatype())

    # -----------------------------------------------------------------------
    # Execution

    def execute_node(self, context: dict[str, np.ndarray], graph: GraphProto) -> None:
        """The reference executor of the lowering (Python execution)."""
        node = self.onnx_node
        x = context[node.input[0]].reshape(self.get_normal_input_shape())
        w = np.asarray(context[node.input[1]]).reshape(self.get_weight_shape())
        lw = self.get_lowering()
        nd = self._spatial_dims()
        if nd == 1:  # (..., W, C) -> (..., 1, W, C)
            x = np.expand_dims(x, -3)
        simd, pe = self.get_nodeattr("SIMD"), self.get_nodeattr("PE")
        if self.uses_window():
            # the window reorders the products of a dot product, not its value
            simd, pe = 1, 1
        xnor = self.is_xnor()
        if xnor:
            x, w = (x > 0).astype(np.float64), (w > 0)
        if self.get_nodeattr("mem_mode") == "dynamic":
            # one matrix per group of numInputVectors[-1] vectors
            mats = self.get_weight_matrices()
            xs = x.reshape(mats, -1, x.shape[-1])
            ws = w.reshape((mats,) + w.shape[-2:])
            y = np.stack([execute(lw, a, b, simd, pe, xnor=xnor) for a, b in zip(xs, ws)])
        else:
            y = execute(lw, x, w, simd, pe, xnor=xnor)
        oshape = context[node.output[0]].shape
        context[node.output[0]] = y.reshape(oshape).astype(np.float32)

    def prepare_kernel_input(self, x: np.ndarray) -> np.ndarray:
        """The activations in the normal input shape as values the kernels
        take: BIPOLAR as +-1 (any value greater than zero is +1)."""
        x = np.asarray(x, dtype=np.float32).reshape(self.get_normal_input_shape())
        if self.get_input_datatype(0) == DataType["BIPOLAR"]:
            x = np.where(x > 0, 1.0, -1.0).astype(np.float32)
        return x

    # -----------------------------------------------------------------------
    # Stitched IP: the weight servers and the block design

    def supports_memstream(self) -> bool:
        return True

    def uses_clk2x(self) -> bool:
        """Whether the layer takes ap_clk2x (pumped compute or memory)."""
        return bool(self.get_pumped_memory() or self.get_kernel_clk2x())

    def get_mlo_idx_bits(self) -> int:
        """Width of the layer index stream in_idx0_V of the weight fetcher
        (external_mem in a FINNLoop body): the loop's set-select stream, which
        its stream taps drive; the fetcher's default where the node is in no loop."""
        mlo_max_iter = self.get_nodeattr("mlo_max_iter")
        return mlo_set_select_bits(mlo_max_iter) if mlo_max_iter else FETCH_IDX_BITS

    def get_verilog_top_module_intf_names(self) -> dict[str, list[Any]]:
        """The interfaces of the layer: in0 and out0; in1 for weights from
        outside (external, dynamic); AXI-lite for runtime-writeable weights in
        a memstream."""
        intf: dict[str, list[Any]] = {
            "clk": ["ap_clk"],
            "rst": ["ap_rst_n"],
            "s_axis": [("in0_V", self.get_instream_width_padded(0))],
            "m_axis": [("out0_V", self.get_outstream_width_padded(0))],
            "aximm": [],
            "axilite": [],
            "ap_none": [],
        }
        mem_mode = self.get_nodeattr("mem_mode")
        if mem_mode in ("external", "dynamic"):
            intf["s_axis"].append(("in1_V", self.get_instream_width_padded(1)))
        elif mem_mode == "external_mem":
            intf["aximm"].append(("axi_mm", 64))
            if self.get_nodeattr("mlo_max_iter") > 0:
                # the loop's index stream, at the width of its stream taps
                intf["s_axis"].append(("in_idx0_V", self.get_mlo_idx_bits()))
                if get_by_name(self.onnx_node.attribute, "address_offset") is not None:
                    intf["ap_none"].append("base_address")
        elif mem_mode == "internal_decoupled" and self.get_nodeattr("runtime_writeable_weights"):
            intf["axilite"] = ["s_axilite"]
        if self.uses_clk2x():
            intf["clk2x"] = ["ap_clk2x"]
        return intf

    def generate_infra_hdl(self, fpgapart: str, clk: float) -> None:
        """The wrapper of the weight server of the mem_mode, from the weight
        layout: the memstream (internal_decoupled), the dynamic loader
        (dynamic) or the weight fetcher (external_mem). The kernel itself is
        generated by each backend."""
        mem_mode = self.get_nodeattr("mem_mode")
        layout = self.get_weight_layout()
        code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen")
        name = self.onnx_node.name
        path = os.path.join(code_gen_dir, name + SERVER_WRAPPERS.get(mem_mode, "") + ".v")
        if mem_mode == "internal_decoupled":
            ram_style = self.get_nodeattr("ram_style")
            init_file = os.path.join(code_gen_dir, "memblock.dat")
            if ram_style == "ultra" and not is_versal(fpgapart):
                if not self.get_nodeattr("runtime_writeable_weights"):
                    raise ValueError(
                        f"{name}: URAM weights on a part without URAM initialization "
                        "need runtime_writeable_weights=1"
                    )
                init_file = ""
            pumped = self.get_pumped_memory()
            layout.write_memstream_wrapper(
                name,
                path,
                init_file,
                ram_style=ram_style,
                pumped=bool(pumped),
                high_performance=bool(self.get_mem_high_performance(clk, pumped)),
            )
        elif mem_mode == "dynamic":
            passes = self.get_weight_passes() // self.get_weight_matrices()
            spec = layout.dynload_wrapper_spec(passes)
            write_server_wrapper(name + SERVER_WRAPPERS[mem_mode], spec, code_gen_dir)
        elif mem_mode == "external_mem":
            spec = layout.fetch_weights_wrapper_spec(
                self.get_weight_passes(),
                n_layers=FETCH_MAX_LAYERS,
                mlo=self.get_nodeattr("mlo_max_iter") > 0,
                idx_bits=self.get_mlo_idx_bits(),
                address_offset=self.get_nodeattr("address_offset"),
                base_address=get_by_name(self.onnx_node.attribute, "address_offset") is not None,
            )
            write_server_wrapper(name + SERVER_WRAPPERS[mem_mode], spec, code_gen_dir)

    def get_pumped_memory(self) -> int:
        """1 if the memstream runs on ap_clk2x, two lines per weight beat."""
        return int(self.get_nodeattr("pumpedMemory"))

    def get_server_wrapper(self) -> str:
        """The module name of the weight server's wrapper. It is named after
        the node at code generation; the node may have been renamed since
        (e.g. prefixed with its partition for the bitfile build), so the
        generated file is looked up in the code generation directory."""
        suffix = SERVER_WRAPPERS[self.get_nodeattr("mem_mode")]
        code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen")
        for fname in sorted(os.listdir(code_gen_dir)):
            if fname.endswith(suffix + ".v"):
                return cast(str, fname[: -len(".v")])
        raise FileNotFoundError(f"{self.onnx_node.name}: no {suffix} in {code_gen_dir}")

    def get_server_files(self) -> list[str]:
        """The HDL sources of the weight server: the kernel library's sources
        of a server it holds, then the generated wrapper; otherwise the
        wrapper first."""
        mem_mode = self.get_nodeattr("mem_mode")
        code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen")
        if mem_mode in SERVER_KERNELS:
            generated = file_names(self.get_server_wrapper())
            return finnlib.rtl_files(SERVER_KERNELS[mem_mode]) + [
                os.path.join(code_gen_dir, f) for f in generated
            ]
        wrapper = os.path.join(code_gen_dir, self.get_server_wrapper() + ".v")
        # the library's memstream_axi_ap, beside the wrapper's core
        sources = memstream_files(os.path.dirname(wrapper), self.get_server_wrapper())
        return [wrapper] + [f for f in sources if f != wrapper]

    def instantiate_ip(self, cmd: list[str], hier: str | None) -> str:
        """Append the TCL instantiating the kernel, inside the block-design
        hierarchy hier (None: at the top level); return its cell path."""
        raise NotImplementedError

    def get_kernel_clk2x(self) -> bool:
        """Whether the kernel's ap_clk2x runs on the doubled clock."""
        return False

    def code_generation_ipi(self) -> list[str]:
        """The layer in the block design. With a weight server (memstream or
        dynamic loader) a hierarchy named after the node holds the kernel and
        the server, with the interfaces of the kernel; otherwise the kernel
        alone."""
        mem_mode = self.get_nodeattr("mem_mode")
        cmd: list[str] = []
        if mem_mode not in SERVER_WRAPPERS:
            self.instantiate_ip(cmd, None)
            return cmd
        name = self.onnx_node.name
        intf = self.get_verilog_top_module_intf_names()
        clk, rst = intf["clk"][0], intf["rst"][0]
        din, dout = intf["s_axis"][0][0], intf["m_axis"][0][0]
        clk2x = intf["clk2x"][0] if "clk2x" in intf else None

        def pin(p: str) -> str:
            return f"[get_bd_pins {name}/{p}]"

        def ipin(p: str) -> str:
            return f"[get_bd_intf_pins {name}/{p}]"

        cmd.append(f"create_bd_cell -type hier {name}")
        cmd.append(f"create_bd_pin -dir I -type clk /{name}/{clk}")
        cmd.append(f"create_bd_pin -dir I -type rst /{name}/{rst}")
        if clk2x is not None:
            cmd.append(f"create_bd_pin -dir I -type clk /{name}/{clk2x}")
        cmd.append(f"create_bd_intf_pin -mode Master -vlnv {_AXIS} /{name}/{dout}")
        cmd.append(f"create_bd_intf_pin -mode Slave -vlnv {_AXIS} /{name}/{din}")
        core = self.instantiate_ip(cmd, name)
        rel = core[len(name) + 1 :]
        for p in (clk, rst):
            cmd.append(f"connect_bd_net {pin(p)} {pin(rel + '/' + p)}")
        if clk2x is not None and self.get_kernel_clk2x():
            cmd.append(f"connect_bd_net {pin(clk2x)} {pin(rel + '/' + clk2x)}")
        cmd.append(f"connect_bd_intf_net {ipin(din)} {ipin(rel + '/' + din)}")
        cmd.append(f"connect_bd_intf_net {ipin(dout)} {ipin(rel + '/' + dout)}")

        # the weight server, feeding the kernel's in1_V
        srv = (
            name
            + {
                "internal_decoupled": "_wstrm",
                "dynamic": "_wdynld",
                "external_mem": "_fetch_weights",
            }[mem_mode]
        )
        srv_out = "out0_V" if mem_mode == "external_mem" else "m_axis_0"
        cmd += ["add_files -norecurse %s" % tcl_list(f) for f in self.get_server_files()]
        cmd.append(
            f"create_bd_cell -type hier -reference {self.get_server_wrapper()} /{name}/{srv}"
        )
        cmd.append(f"connect_bd_intf_net {ipin(srv + '/' + srv_out)} {ipin(rel + '/in1_V')}")
        cmd.append(f"connect_bd_net {pin(clk)} {pin(srv + '/ap_clk')}")
        cmd.append(f"connect_bd_net {pin(rst)} {pin(srv + '/ap_rst_n')}")
        if mem_mode == "dynamic":
            win = intf["s_axis"][1][0]
            cmd.append(f"create_bd_intf_pin -mode Slave -vlnv {_AXIS} /{name}/{win}")
            cmd.append(f"connect_bd_intf_net {ipin(win)} {ipin(srv + '/s_axis_0')}")
        elif mem_mode == "external_mem":
            # weights over AXI-MM; with MLO the layer index stream selects them
            cmd.append(f"create_bd_intf_pin -mode Master -vlnv {_AXIMM} /{name}/axi_mm")
            cmd.append(f"connect_bd_intf_net {ipin('axi_mm')} {ipin(srv + '/axi_mm')}")
            if self.get_nodeattr("mlo_max_iter") > 0:
                cmd.append(f"create_bd_intf_pin -mode Slave -vlnv {_AXIS} /{name}/in_idx0_V")
                cmd.append(f"connect_bd_intf_net {ipin('in_idx0_V')} {ipin(srv + '/in_idx0_V')}")
                if intf["ap_none"]:
                    ba = intf["ap_none"][0]
                    cmd.append(f"create_bd_pin -dir I -from 63 -to 0 /{name}/{ba}")
                    cmd.append(f"connect_bd_net {pin(ba)} {pin(srv + '/' + ba)}")
        else:
            # the 2x port of the memstream runs on ap_clk unless pumped
            mem_clk = clk2x if self.get_pumped_memory() and clk2x else clk
            cmd.append(f"connect_bd_net {pin(mem_clk)} {pin(srv + '/ap_clk2x')}")
            if intf["axilite"] and not self.get_nodeattr("mlo_max_iter"):
                axil = intf["axilite"][0]
                cmd.append(f"create_bd_intf_pin -mode Slave -vlnv {_AXIMM} /{name}/{axil}")
                cmd.append(f"connect_bd_intf_net {ipin(axil)} {ipin(srv + '/' + axil)}")
                cmd.append("assign_bd_address")
        cmd.append("save_bd_design")
        return cmd

    # -----------------------------------------------------------------------
    # Kernel simulation

    def execute_rtlsim(self, context: dict[str, np.ndarray]) -> None:
        """Simulate the kernel (rtlsim) on the activations and the weight
        stream of an inference; with dynamic weights the kernel takes the
        stream its dynamic loader would replay."""
        node = self.onnx_node
        code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen")
        x = self.prepare_kernel_input(context[node.input[0]])
        np.save(os.path.join(code_gen_dir, "input_0.npy"), x.reshape(self.get_folded_input_shape()))
        streams = [0]
        if self.get_kernel_instream_width(1):
            streams.append(1)
            np.save(
                os.path.join(code_gen_dir, "input_1.npy"),
                self.get_weight_stream(context[node.input[1]]),
            )
        inputs = {
            "in%d"
            % i: npy_to_rtlsim_input(
                os.path.join(code_gen_dir, "input_%d.npy" % i),
                self.get_input_datatype(i),
                self.get_kernel_instream_width(i),
            )
            for i in streams
        }
        io_dict: dict[str, dict[str, list[int]]] = {"inputs": inputs, "outputs": {"out0": []}}
        sim = self.get_rtlsim()
        self.reset_rtlsim(sim)
        self.rtlsim_multi_io(sim, io_dict)
        self.close_rtlsim(sim)
        odt = self.get_output_datatype()
        out_npy = os.path.join(code_gen_dir, "output.npy")
        rtlsim_output_to_npy(
            io_dict["outputs"]["out0"],
            out_npy,
            odt,
            self.get_folded_output_shape(),
            self.get_outstream_width(),
            odt.bitwidth(),
        )
        y = np.load(out_npy).astype(np.float32)
        context[node.output[0]] = y.reshape(context[node.output[0]].shape)

    def get_tav_io_dict(self) -> dict[str, dict[str, list[int]]]:
        """The rtlsim stimulus of a characterization period: the input frame
        and the weight beats the kernel takes (a dynamic layer's kernel is
        simulated without its loader, see derive_token_access_vectors)."""
        io_dict = super().get_tav_io_dict()
        if self.get_kernel_instream_width(1):
            beats = self.get_weight_passes() * self.get_weight_layout().beats
            io_dict["inputs"]["in1"] = list(range(beats))
        return io_dict

    def derive_token_access_vectors(self, strategy: str) -> None:
        """As for any layer, plus for dynamic weights the TAV row of the
        loader's input: the loader takes a matrix (K*NF words) as a burst,
        one word a cycle, at the start of the in0 reads of its vectors. The
        row is placed modulo the period and stored after the in0 row, the
        order stream_curves binds rows in."""
        super().derive_token_access_vectors(strategy)
        if self.get_nodeattr("mem_mode") != "dynamic":
            return
        rows = np.atleast_2d(load_tav_npy(self.get_nodeattr("io_chrc_in")))
        cum0 = rows[0].astype(np.int64)
        period = cum0.shape[0] // 2
        mats = self.get_weight_matrices()
        burst = self.get_folded_input_shape(1)[-2]
        reads = int(np.prod(self.get_folded_input_shape(0)[:-1]))
        # cycle of the first in0 read of each matrix's vectors
        first = np.arange(mats) * (reads // mats) + 1
        starts = np.searchsorted(cum0[:period], first, side="left")
        rd = np.zeros(period, dtype=np.int64)
        np.add.at(rd, ((starts[:, None] + np.arange(burst)[None, :]) % period).ravel(), 1)
        cum1 = np.cumsum(np.tile(rd, 2))
        save = np.stack([cum0, cum1]).astype(np.int32)
        self.set_nodeattr("io_chrc_in", save_tav_npy(self, "io_chrc_in", save))

    # -----------------------------------------------------------------------
    # Accumulator and weight width

    def get_accumulator_range(
        self, model: ModelWrapper, datatype_only: bool = False
    ) -> tuple[int | float, int | float]:
        """(min, max) of the dot products: from the weight values unless they
        may change (datatype_only, runtime-writeable or streamed from outside),
        then from the weight datatype."""
        lw = self.get_lowering()
        if self.is_xnor():
            return (0, lw.k)
        idt, wdt = self.get_input_datatype(0), self.get_input_datatype(1)
        w = model.get_initializer(self.onnx_node.input[1])
        fixed = not (
            datatype_only
            or self.get_nodeattr("runtime_writeable_weights")
            or self.get_nodeattr("mem_mode") in CHANGEABLE_MEM_MODES
            or w is None
        )
        if fixed:
            wl = self.get_logical_weights(w).reshape(-1, lw.k)
            return calculate_matvec_accumulator_range(wl.T, idt)
        lo = calculate_matvec_accumulator_range(wdt.min() * np.ones((lw.k, 1)), idt)
        hi = calculate_matvec_accumulator_range(wdt.max() * np.ones((lw.k, 1)), idt)
        return (min(lo + hi), max(lo + hi))

    def minimize_accumulator_width(
        self, model: ModelWrapper, datatype_only: bool = False
    ) -> BaseDataType:
        """Set the output (accumulator) datatype to the smallest integer type
        holding every dot product, whole bytes for a graph output."""
        acc_min, acc_max = self.get_accumulator_range(model, datatype_only)
        if acc_min >= 0:
            bits = max(1, math.ceil(math.log2(acc_max + 1)))
            adt = DataType[f"UINT{bits}"]
        else:
            bits = math.ceil(math.log2(max(-acc_min, 1 + acc_max))) + 1
            adt = DataType[f"INT{bits}"]
        if model.find_direct_successors(self.onnx_node) is None:
            bits = roundup_to_integer_multiple(adt.bitwidth(), 8)
            adt = DataType[adt.name.replace(str(adt.bitwidth()), str(bits))]
        self.set_nodeattr("outputDataType", adt.name)
        model.set_tensor_datatype(self.onnx_node.output[0], adt)
        return adt

    def minimize_weight_bit_width(
        self, model: ModelWrapper, datatype_only: bool = False
    ) -> BaseDataType:
        """Set the weight datatype to the smallest one holding the static
        weights; BIPOLAR stays."""
        wdt = self.get_input_datatype(1)
        w = model.get_initializer(self.onnx_node.input[1])
        changeable = (
            self.get_nodeattr("runtime_writeable_weights")
            or self.get_nodeattr("mem_mode") in CHANGEABLE_MEM_MODES
        )
        if datatype_only or wdt == DataType["BIPOLAR"] or changeable or w is None:
            return wdt
        w_min, w_max = float(np.min(w)), float(np.max(w))
        if w_min < 0:
            wdt = DataType.get_smallest_possible(w_min if -w_min > w_max else -w_max - 1)
        else:
            wdt = DataType.get_smallest_possible(w_max)
        self.set_nodeattr("weightDataType", wdt.name)
        model.set_tensor_datatype(self.onnx_node.input[1], wdt)
        return wdt

    # -----------------------------------------------------------------------
    # Resources

    def get_weight_memory(self) -> tuple[int, int] | None:
        """(depth, width) of the on-chip weight memory, None for weights from
        outside the layer: the memstream (one line per beat, two half lines
        with a pumped memory) or the embedded tile array (backend)."""
        if self.get_nodeattr("mem_mode") != "internal_decoupled":
            return None
        layout = self.get_weight_layout()
        if self.get_pumped_memory():
            return 2 * layout.beats, (layout.beat_bits + 1) // 2
        return layout.beats, layout.beat_bits

    def get_buffer_memories(self, fpgapart: str) -> list[tuple[int, int, str]]:
        """(depth, width, style) of the buffers of the composite (backend):
        the read nest's or the window's, and the output reorder's."""
        return []

    def get_window_memories(self) -> list[tuple[int, int, str]]:
        """The KH-1 row buffers of the window, DH*W*CF words of E channels
        each, as delay lines; the window core's tap chain between its taps
        (none if every position is a tap register: DW = CF = 1), or the G
        column buffers of colbuf_window (LUTRAM)."""
        win = self.get_window()
        e = self.get_elem_channels()
        width = e * self.get_input_datatype(0).bitwidth()
        depth = win.storage(e, 1)["row_buffer_depth"]
        rows = [(depth, width, resolve_delay_style(depth, width))] * (win.kh - 1)
        if win.colbuf:
            return rows + [(win.colbuf_depth, win.kh * width, "distributed")] * win.cols
        if win.dw == 1 and win.cf == 1:
            return rows
        chain = win.span * win.cf
        return rows + [(chain, win.kh * width, resolve_delay_style(chain, win.kh * width))]

    def get_memory_plan(self, fpgapart: str) -> list[tuple[int, int, str]]:
        """(depth, width, style) of every memory: the weights in the style of
        ram_style, the buffers as they elaborate."""
        plan = list(self.get_buffer_memories(fpgapart))
        wmem = self.get_weight_memory()
        if wmem is not None:
            d, w = wmem
            plan.append((d, w, resolve_memory_style(d, w, self.get_nodeattr("ram_style"))))
        return plan

    def _memory_costs(self, fpgapart: str) -> list[tuple[int, int, str, Any]]:
        versal = is_versal(fpgapart)
        return [
            (d, w, st, memory_cost(d, w, st, versal)) for d, w, st in self.get_memory_plan(fpgapart)
        ]

    def bram_estimation(self, fpgapart: str = "") -> int:
        return int(sum(c.bram for *_, c in self._memory_costs(fpgapart)))

    def uram_estimation(self, fpgapart: str = "") -> int:
        return int(sum(c.uram for *_, c in self._memory_costs(fpgapart)))

    def bram_efficiency_estimation(self, fpgapart: str = "") -> float:
        """Bits of the BRAM-backed memories over the capacity of their BRAMs."""
        costs = self._memory_costs(fpgapart)
        bram = sum(c.bram for *_, c in costs)
        bits = sum(d * w for d, w, st, _ in costs if st == "block")
        return 1.0 if bram == 0 else bits / (bram * 18 * 1024)

    def uram_efficiency_estimation(self, fpgapart: str = "") -> float:
        """Bits of the URAM-backed memories over the capacity of their URAMs."""
        costs = self._memory_costs(fpgapart)
        uram = sum(c.uram for *_, c in costs)
        bits = sum(d * w for d, w, st, _ in costs if st == "ultra")
        return 1.0 if uram == 0 else bits / (uram * 72 * 4096)

    def get_compute_luts(self, fpgapart: str) -> int:
        """LUTs of the dot products and the control of the composite
        (backend)."""
        return 0

    def lut_estimation(self, fpgapart: str = "") -> int:
        """The LUTs of the memories in LUTRAM or SRLs and of the compute."""
        mem = sum(c.lut for *_, c in self._memory_costs(fpgapart))
        return int(mem + self.get_compute_luts(fpgapart))

    # -----------------------------------------------------------------------
    # Performance

    def get_exp_weight_fetch_cycles(self) -> int:
        """Cycles of an inference fetch_weights needs (mem_mode external_mem,
        0 otherwise), a best case of one bus word per cycle without memory
        latency: per fetch the slower of the bus words and the beats into its
        weight buffer. The local weight buffer replays a fetched matrix for
        TH = 1; tiling fetches it once per pass."""
        if self.get_nodeattr("mem_mode") != "external_mem":
            return 0
        layout = self.get_weight_layout()
        fetches = self.get_weight_passes() if layout.th > 1 else 1
        beats = layout.tiles * layout.pe * layout.simd // layout.fetch_simd
        return int(fetches * max(layout.ddr_words(), beats))

    def get_compute_beats(self) -> int:
        """Activation beats into the dot-product kernel per inference."""
        if self.uses_window():
            win = self.get_window()
            return self.get_frames() * win.windows * win.nf * win.subbeats * win.split
        nest = self.get_lowering().read_nest(self.get_nodeattr("SIMD"), self.get_nodeattr("PE"))
        return self.get_frames() * nest.beats // self.get_pixel_lanes()

    def get_exp_cycles(self) -> int:
        """Cycles per inference in steady state (the initiation interval, as
        for every HW layer), analytically: the larger of the dot-product beats,
        the input beats (the window's cycle model, or the padded input of the
        read nest) and the weights the layer streams per inference (the fetch
        over AXI-MM, the dynamic loader's input). The tree model of the backend
        (fifo_sizing.tree_models.dotprod) reproduces this II but simulates the
        inferences cycle by cycle, at a cost growing with the cycle count that
        SetFolding's search over the foldings cannot afford; it serves FIFO
        sizing, which needs the schedule."""
        if self.uses_window():
            inputs = self.get_window().cycles() * self.get_frames()
        else:
            nest = self.get_lowering().read_nest(self.get_nodeattr("SIMD"), self.get_nodeattr("PE"))
            inputs = self.get_frames() * nest.fm_size
        cycles = int(max(self.get_compute_beats(), inputs))
        return max(cycles, self.get_exp_weight_fetch_cycles(), self._dynamic_weight_words())

    def get_exp_latency(self) -> int:
        """Cycles of a single inference, from its first input to its last
        output: the tree model over one inference (the steady-state cycles
        plus the input the first dot product waits for and the pipeline
        fill), at least the weight fetch of mem_mode external_mem. The base
        layer, without a tree model, adds the input the first dot product
        waits for to the cycles per inference."""
        model = model_for(self)
        if hasattr(model, "latency") and not self.get_config_errors():
            return max(int(model.latency(self)), self.get_exp_weight_fetch_cycles())
        if self.uses_window():
            return self.get_window().stream_cycles(self.get_frames())
        nest = self.get_lowering().read_nest(self.get_nodeattr("SIMD"), self.get_nodeattr("PE"))
        return self.get_exp_cycles() + int(nest.addresses()[: nest.marker_period].max())

    def _dynamic_weight_words(self) -> int:
        """Words of the dynamic loader's input per inference (0 for weights
        held or streamed otherwise)."""
        if self.get_nodeattr("mem_mode") != "dynamic":
            return 0
        return int(np.prod(self.get_folded_input_shape(1)[:-1]))

    def get_op_and_param_counts(self) -> dict[str, int]:
        idt, wdt = self.get_input_datatype(0), self.get_input_datatype(1)
        lw = self.get_lowering()
        layout = self.get_weight_layout()
        return {
            f"op_mac_{idt.name}_{wdt.name}": self.get_frames() * lw.macs,
            f"param_weight_{wdt.name}": layout.phases * layout.rows * layout.k,
        }

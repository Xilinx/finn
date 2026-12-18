# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Geometry, timing, storage and weight order of the RTL window cores of the
kernel library.

Mirrors ``shape/window``: the input is a padded feature map
streamed as (H, W, CF) beats of SIMD elements, frames back to back; each window
is served NF times in S = KW/G sub-beats of G kernel columns for L lanes along
W. The timing model is exact for a producer and consumer that never stall and
is checked against the rate runs of ``window_tb``; a consumer splitting each
sub-beat into R beats of its own (``split``, one a cycle) holds every sub-beat
for R cycles.

A channel fold CF of a dense convolution may also be taken as CF adjacent
columns of C/CF channels (DW = 1): a feature map CF times as wide with KW and
SW counted in these columns, and CF = 1. The window elements keep their
im2col order (kh, kw, c), so that ``weight_order`` serves both views.
``colbuf`` selects the kernel library's ``shape/colbuf_window`` for such a
geometry (L = 1, DH = DW = 1, CF = 1): column buffers in memory instead of
tap registers, ``depth`` entries each, modelled by ``colbuf_run`` and checked
against the rate runs of ``colbuf_window_tb``.
"""

import functools
import numpy as np
from dataclasses import dataclass


@dataclass(frozen=True)
class Window:
    """Geometry of a window core instance, named after the RTL generics.

    ``g`` defaults to ``kw`` (whole windows per beat). ``split`` is not a
    generic of the core: the beats its consumer cuts each sub-beat into, one
    a cycle (a width split behind the core). ``depth`` is the entries per
    column buffer (``colbuf`` only), None for the least depth
    (``colbuf_min_depth``).
    """

    h: int
    w: int
    cf: int
    kh: int
    kw: int
    sh: int = 1
    sw: int = 1
    dh: int = 1
    dw: int = 1
    lanes: int = 1
    g: int | None = None
    nf: int = 1
    split: int = 1
    colbuf: bool = False
    depth: int | None = None

    def __post_init__(self) -> None:
        if self.colbuf and (self.lanes, self.cf, self.dh, self.dw) != (1, 1, 1, 1):
            raise ValueError(f"column buffers take L = CF = DH = DW = 1: {self}")
        if self.depth is not None and not self.colbuf:
            raise ValueError(f"a depth applies to column buffers only: {self}")
        positive = (self.h, self.w, self.cf, self.kh, self.kw, self.sh, self.sw, self.dh, self.dw)
        if min(positive + (self.lanes, self.nf, self.cols, self.split)) < 1:
            raise ValueError(f"window parameters must be positive: {self}")
        if self.kw % self.cols != 0:
            raise ValueError(f"G = {self.cols} does not divide KW = {self.kw}")
        if self.h <= (self.kh - 1) * self.dh or self.w <= (self.kw - 1) * self.dw:
            raise ValueError(f"input of {self.h}x{self.w} smaller than the dilated kernel")
        if self.ow % self.lanes != 0:
            raise ValueError(f"output width {self.ow} not divisible by {self.lanes} lanes")
        if self.depth is not None and self.depth < self.colbuf_min_depth:
            raise ValueError(f"column buffer depth below {self.colbuf_min_depth}: {self}")

    # --- Geometry ---------------------------------------------------------

    @property
    def cols(self) -> int:
        """Kernel columns per sub-beat and lane (G)."""
        return self.kw if self.g is None else self.g

    @property
    def subbeats(self) -> int:
        """Sub-beats per window (S = KW/G)."""
        return self.kw // self.cols

    @property
    def span(self) -> int:
        """P: horizontal span of the lane windows minus one, in pixels."""
        return (self.kw - 1) * self.dw + (self.lanes - 1) * self.sw

    @property
    def oh(self) -> int:
        return (self.h - (self.kh - 1) * self.dh - 1) // self.sh + 1

    @property
    def ow(self) -> int:
        return (self.w - (self.kw - 1) * self.dw - 1) // self.sw + 1

    @property
    def taps(self) -> list[int]:
        """Horizontal tap positions x = l*SW + kw*DW, from the left edge of lane 0."""
        return sorted(
            {lane * self.sw + k * self.dw for lane in range(self.lanes) for k in range(self.kw)}
        )

    @property
    def in_beats(self) -> int:
        """Input beats per frame."""
        return self.h * self.w * self.cf

    @property
    def windows(self) -> int:
        """Windows per frame: one per output row, lane group and channel fold."""
        return self.oh * (self.ow // self.lanes) * self.cf

    def select(self, select: str = "auto") -> str:
        """Effective tap selection, as resolved by the RTL."""
        if select == "auto":
            return "shift" if self.lanes > 1 else "mux"
        if select not in ("mux", "shift"):
            raise ValueError(f"unsupported tap selection {select!r}")
        return select

    # --- Timing -----------------------------------------------------------

    def gaps(self) -> list[tuple[int, int]]:
        """Input beats without a window between consecutive windows of a frame.

        Returns (count, beats) pairs: between the channel folds of a pixel,
        between lane groups of a row, between rows. The gap across the frame
        boundary is ``wrap_gap()``. Together with the windows they account
        for every input beat of a frame.
        """
        lane_groups = self.ow // self.lanes
        col_last = self.span + (lane_groups - 1) * self.lanes * self.sw
        return [
            (self.oh * lane_groups * (self.cf - 1), 0),
            (self.oh * (lane_groups - 1), (self.lanes * self.sw - 1) * self.cf),
            (self.oh - 1, self.sh * self.w * self.cf + (self.span - col_last - 1) * self.cf),
        ]

    def wrap_gap(self) -> int:
        """Input beats without a window from the last window of a frame to the
        first of the next."""
        lane_groups = self.ow // self.lanes
        row_first = (self.kh - 1) * self.dh
        row_last = row_first + (self.oh - 1) * self.sh
        col_last = self.span + (lane_groups - 1) * self.lanes * self.sw
        rows = self.h - row_last + row_first
        return rows * self.w * self.cf + (self.span - col_last - 1) * self.cf

    def lead_gap(self) -> int:
        """Input beats before the first window of the first frame."""
        return ((self.kh - 1) * self.dh * self.w + self.span) * self.cf

    def period(self, gap: int, select: str = "auto") -> int:
        """Cycles from the start of a window to the start of the next, with
        ``gap`` input beats without a window between them; each sub-beat
        takes ``split`` cycles.

        "mux" reads the chain in every sub-beat, so the gap follows the load
        of the last one; "shift" releases the chain after loading the last
        replay, so the gap overlaps the remaining S-1 sub-beats.
        """
        busy = self.subbeats * self.nf * self.split
        if self.select(select) == "mux":
            # the last sub-beat releases the chain at its load, before the
            # consumer has taken its split beats
            return max(busy, busy - self.split + 1 + gap)
        return max(busy, (self.nf - 1) * self.subbeats * self.split + gap + 1)

    # --- Column buffers ---------------------------------------------------

    @property
    def colbuf_min_depth(self) -> int:
        """The least entries per column buffer: the window and the columns
        of the next, so that the windows of a band follow without a bubble."""
        return self.subbeats + -(-self.sw // self.cols)

    @property
    def colbuf_depth(self) -> int:
        """Entries per column buffer: ``depth``, by default the least. More
        let the input run ahead into the next bands, so that a band start
        and the rows off the stride grid need not wait for the windows."""
        return self.colbuf_min_depth if self.depth is None else self.depth

    def colbuf_run(
        self, avail: np.ndarray, write: int = 2
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The column buffers over the input words available at ``avail``
        (whole frames of H*W words) with a consumer that takes a sub-beat
        every ``split`` cycles. A word is accepted at most one a cycle; a word
        of a band (a row on the stride grid) needs a free entry in its buffer,
        freed by the end of the window after which no window reads the column
        it replaces. A sub-beat is loaded into the output register no earlier
        than ``write`` cycles after the last word it reads (RTL: the column
        register, then the write; HLS: the write and a cycle for it to land)
        and ``split`` cycles after the one before. Returns the load
        times of the sub-beats, the accept times of the words and the last
        word each sub-beat needs."""
        h, w, kh, sh, sw, g = self.h, self.w, self.kh, self.sh, self.sw, self.cols
        s, nf, oh, ow, hold = self.subbeats, self.nf, self.oh, self.ow, self.split
        depth = self.colbuf_depth
        words = int(avail.size)
        frames = words // (h * w)
        nr = [w // g + (r < w % g) for r in range(g)]
        low = -(1 << 60)
        end = np.full((frames * oh, ow), low, dtype=np.int64)
        acc = np.zeros(words, dtype=np.int64)
        av = avail.astype(np.int64).tolist()
        state = {"k": -1, "t": low}

        def accept_upto(kmax: int) -> None:
            t, k0 = state["t"], state["k"]
            if kmax <= k0:
                return
            for k in range(k0 + 1, kmax + 1):
                t = max(t + 1, av[k])
                f, rem = divmod(k, h * w)
                row, col = divmod(rem, w)
                band = row - (kh - 1)
                if band >= 0 and band % sh == 0 and band // sh < oh:
                    r, q = col % g, col // g
                    p = (f * oh + band // sh) * nr[r] + q - depth
                    if p >= 0:
                        b2, q2 = divmod(p, nr[r])
                        t = max(t, int(end[b2, min((q2 * g + r) // sw, ow - 1)]) + 1)
                acc[k] = t
            state["k"], state["t"] = kmax, t

        n_beats = frames * oh * ow * nf * s
        load = np.zeros(n_beats, dtype=np.int64)
        need = np.zeros(n_beats, dtype=np.int64)
        e, i = low, 0
        for band in range(frames * oh):
            f, b = divmod(band, oh)
            base = (f * h + (kh - 1) + b * sh) * w
            for o in range(ow):
                last_k = 0
                for j in range(s):
                    k = base + o * sw + (j + 1) * g - 1
                    accept_upto(k)
                    e = max(e + hold, int(acc[k]) + write)
                    load[i], need[i] = e, k
                    last_k, i = k, i + 1
                rest = (nf - 1) * s
                load[i : i + rest] = e + hold * (1 + np.arange(rest))
                need[i : i + rest] = last_k
                i += rest
                e = int(load[i - 1])
                end[band, o] = e
        accept_upto(words - 1)
        return load, acc, need

    def cycles(self, select: str = "auto") -> int:
        """Cycles per frame in steady state, frames back to back. Cached:
        the column buffers run three frames word by word, and a layer's
        window plan compares the cycles of many windows, repeatedly."""
        return _cycles(self, self.select(select))

    def stream_cycles(self, frames: int = 1, select: str = "auto") -> int:
        """Cycles from accepting the first input beat to accepting the last
        output beat of ``frames`` frames, as measured by ``window_tb``."""
        if self.colbuf:
            load, _, _ = self.colbuf_run(np.zeros(frames * self.h * self.w, dtype=np.int64))
            return int(load[-1]) + 2
        inner = sum(n * self.period(gap, select) for n, gap in self.gaps())
        wraps = (frames - 1) * self.period(self.wrap_gap(), select)
        busy = self.subbeats * self.nf * self.split
        return self.lead_gap() + 1 + frames * inner + wraps + busy

    # --- Storage ----------------------------------------------------------

    def storage(self, simd: int, elem_width: int, select: str = "auto") -> dict[str, int]:
        """Storage of the core in bits: the KH-1 row buffers (memory), the tap
        chain (SRL or LUTRAM) and the registers of the column, the taps and the
        output selection. Column buffers have no tap chain but G buffers of
        ``colbuf_depth`` column words, and registers for the newest input
        beat and the output beat."""
        pix = simd * elem_width
        col = self.kh * pix
        if self.colbuf:
            return {
                "row_buffer_depth": self.w,
                "row_buffer_bits": (self.kh - 1) * self.w * pix,
                "tap_chain_bits": 0,
                "colbuf_depth": self.colbuf_depth,
                "colbuf_bits": self.cols * self.colbuf_depth * col,
                "register_bits": pix + self.cols * col,
            }
        out_cols = self.lanes * self.cols if self.select(select) == "mux" else len(self.taps)
        return {
            "row_buffer_depth": self.dh * self.w * self.cf,
            "row_buffer_bits": (self.kh - 1) * self.dh * self.w * self.cf * pix,
            "tap_chain_bits": self.span * self.cf * col,
            "register_bits": self.kh * pix + (len(self.taps) - 1) * col + out_cols * col,
        }

    # --- Weight order -----------------------------------------------------

    def weight_order(self, simd: int) -> list[int]:
        """Order in which a consumer receives the window elements of one
        output pixel, as indices into the im2col order (kh, kw, c) with
        c = cf*SIMD + s. Consumer weights are permuted the same way. Lanes
        share the order; replays repeat it.
        """
        channels = self.cf * simd
        order = []
        for cf in range(self.cf):
            for j in range(self.subbeats):
                for g in range(self.cols):
                    for kh in range(self.kh):
                        for s in range(simd):
                            kw = j * self.cols + g
                            order.append((kh * self.kw + kw) * channels + cf * simd + s)
        return order


@functools.lru_cache(maxsize=1024)
def _cycles(win: Window, select: str) -> int:
    """Window.cycles of the frozen (hashable) window ``win``."""
    if win.colbuf:
        load, _, _ = win.colbuf_run(np.zeros(3 * win.h * win.w, dtype=np.int64))
        per = load.size // 3
        return int(load[2 * per] - load[per])
    inner = sum(n * win.period(gap, select) for n, gap in win.gaps())
    return inner + win.period(win.wrap_gap(), select)

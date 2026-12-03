# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Geometry, timing, storage and weight order of the finn-rtllib window core.

Mirrors ``finn-rtllib/window/hdl/window.sv``: the input is a padded feature map
streamed as (H, W, CF) beats of SIMD elements, frames back to back; each window
is served NF times in S = KW/G sub-beats of G kernel columns for L lanes along
W. The timing model is exact for a producer and consumer that never stall and
is checked against the rate runs of ``window_tb``; a consumer splitting each
sub-beat into R beats of its own (``split``, one a cycle) holds every sub-beat
for R cycles.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Window:
    """Geometry of a window core instance, named after the RTL generics.

    ``g`` defaults to ``kw`` (whole windows per beat). ``split`` is not a
    generic of the core: the beats its consumer cuts each sub-beat into, one
    a cycle (a width split behind the core).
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

    def __post_init__(self) -> None:
        positive = (self.h, self.w, self.cf, self.kh, self.kw, self.sh, self.sw, self.dh, self.dw)
        if min(positive + (self.lanes, self.nf, self.cols, self.split)) < 1:
            raise ValueError(f"window parameters must be positive: {self}")
        if self.kw % self.cols != 0:
            raise ValueError(f"G = {self.cols} does not divide KW = {self.kw}")
        if self.h <= (self.kh - 1) * self.dh or self.w <= (self.kw - 1) * self.dw:
            raise ValueError(f"input of {self.h}x{self.w} smaller than the dilated kernel")
        if self.ow % self.lanes != 0:
            raise ValueError(f"output width {self.ow} not divisible by {self.lanes} lanes")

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

    def cycles(self, select: str = "auto") -> int:
        """Cycles per frame in steady state, frames back to back."""
        inner = sum(n * self.period(gap, select) for n, gap in self.gaps())
        return inner + self.period(self.wrap_gap(), select)

    def stream_cycles(self, frames: int = 1, select: str = "auto") -> int:
        """Cycles from accepting the first input beat to accepting the last
        output beat of ``frames`` frames, as measured by ``window_tb``."""
        inner = sum(n * self.period(gap, select) for n, gap in self.gaps())
        wraps = (frames - 1) * self.period(self.wrap_gap(), select)
        busy = self.subbeats * self.nf * self.split
        return self.lead_gap() + 1 + frames * inner + wraps + busy

    # --- Storage ----------------------------------------------------------

    def storage(self, simd: int, elem_width: int, select: str = "auto") -> dict[str, int]:
        """Storage of the core in bits: the KH-1 row buffers (memory), the tap
        chain (SRL or LUTRAM) and the registers of the column, the taps and the
        output selection."""
        pix = simd * elem_width
        col = self.kh * pix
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

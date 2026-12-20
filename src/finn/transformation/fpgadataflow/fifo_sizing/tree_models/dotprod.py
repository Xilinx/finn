# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Tree models of the DotProd layer, composed from the cycle models of its
stages:

    [crop] -> [pad] -> input_gen | window -> dotp -> [input_gen] -> [crop]

The stages run with the input always valid and the output always ready:

- Crop and pad move one word per cycle; a pad word costs a cycle and no
  input, a cropped word an input and no cycle downstream.
- input_gen (read nest, output reorder) with its stall-free buffer: a read
  issues ``lat`` cycles after the write of the last word it needs, one per
  cycle; a word is written once the free pointer (``finn.util.taps``
  ``r_flags``), seen ``fp_delay`` cycles late, leaves room for it in the
  capacity. The banked buffers of pixel lanes and multi-atom input take
  ``finn.util.taps``' capacity and delays, as for InnerShuffle_rtl.
- window: an input beat completing a window holds the chain for the
  window's S*NF sub-beats ("mux"), as ``finn.util.window.Window.period``;
  behind a width split each sub-beat takes R cycles, one per slice, and the
  chain waits for the consumer. Column buffers (``Window.colbuf``) serve a
  sub-beat two cycles after its last column and take a column into a free
  entry only, as ``Window.colbuf_run``.
- dotp: one activation beat per cycle; a dot product leaves ``dotp`` cycles
  after the beat marked last (TH > 1: on each of the TH beats of the final
  step).

Weights from outside the activation stream are always ready, as in node
rtlsim, which drives the kernel's weight input directly: memstream
(internal_decoupled), the graph input (external) and fetch_weights
(external_mem, the weights of an MLO loop body). For external_mem this is
the congestion-free fetch that FIFO sizing by rtlsim assumes as well; the
memory latency only delays the first inference, and the bus words a fetch
moves per inference bound the layer's cycles in ``get_exp_cycles``, not its
token schedule (based on PR #1793 by Michail Rontionov). Dynamic weights are
declined: their loader is not modelled.

The model simulates a few inferences in closed form (running maxima over the
stage times, no loop per cycle) and returns the steady-state inference
between the last outputs of two consecutive ones as a flat leaf.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from finn.transformation.fpgadataflow.fifo_sizing.tav import (
    CharacteristicNode,
    flat_characteristic_leaf,
)
from finn.transformation.fpgadataflow.fifo_sizing.tree_models.base import (
    TreeModel,
    register,
)
from finn.util import finnlib
from finn.util.dotp_lowering import Border, FcLowering, Nest
from finn.util.input_gen import input_gen_buffer_depth
from finn.util.taps import Spec, generics, r_flags
from finn.util.window import Window

#: Inferences simulated; the steady state is taken between the second and
#: the third (the stored window of an rtlsim characterization of five starts
#: at two fifths of its cycles).

if TYPE_CHECKING:
    from finn.util import compressor_dotp
else:
    compressor_dotp = finnlib.lazy_module("arith/compressor_dotp.py")

INFERENCES = 5


@dataclass(frozen=True)
class Latencies:
    """Cycle offsets of the stages, fitted to node rtlsim.

    ``inp``: from accepting an input word to its write into the read nest
    (crop and pad pipeline). ``read``: from the write of a word to the first
    read issue that may take it. ``fp``: from a read issue to the release of
    the words it frees. ``out``: from a read issue to the beat at the input
    of the next stage. ``dotp``: from the beat completing a dot product to
    its result at the reorder or the output. ``window``: from the load of a
    window beat to the beat at the dot products. ``colbuf_write``: from
    taking a column into the column buffers to the load of a sub-beat that
    reads it."""

    inp: int
    read: int
    fp: int
    out: int
    dotp: int
    window: int
    queue: int = 1
    colbuf_write: int = 2


@dataclass(frozen=True)
class Buffer:
    """An input_gen stage: specification, capacity in atoms and latencies."""

    spec: Spec
    cap: int
    read: int
    fp: int
    out: int


def _running(base: np.ndarray, step: np.ndarray | None = None) -> np.ndarray:
    """Times of a stage taking one item per cycle (or ``step[k]`` cycles
    after item k) no earlier than ``base``: t[k] = max(t[k-1] + step[k-1],
    base[k])."""
    c = np.zeros(base.size, dtype=np.int64)
    if step is not None and base.size > 1:
        c[1:] = np.cumsum(step[:-1])
    elif base.size > 1:
        c = np.arange(base.size, dtype=np.int64)
    return c + np.maximum.accumulate(base - c)


def _free_after(spec: Spec, frames: int) -> np.ndarray:
    """The free pointer (in atoms) after each read: the base of the next
    unit of the deepest level responsible for it (``finn.util.taps``)."""
    dims = [n for n, _ in spec.seq]
    coefs = [c for _, c in spec.seq]
    r = r_flags(spec.fm, dims, coefs)
    q = max(n for n in range(len(dims) + 1) if r[n])
    idx = np.indices(dims).reshape(len(dims), -1)
    base = sum((coefs[n] * idx[n] for n in range(q)), np.zeros(idx.shape[1], dtype=np.int64))
    base = (np.asarray(base)[None, :] + spec.fm * np.arange(frames)[:, None]).ravel()
    return np.append(base[1:], spec.fm * frames)


def run_buffer(buf: Buffer, avail: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """An input_gen stage over the input words available at ``avail`` (one
    word of ``spec.i`` atoms each, whole frames). Returns the times of its
    output beats, of the writes of its input words, and the last input word
    each output beat needs."""
    spec = buf.spec
    frames = avail.size * spec.i // spec.fm
    need = spec.reads(frames).max(axis=1) // spec.i
    # stall-free: the reads follow the writes of an unbounded buffer
    write_free = _running(avail)
    tau = _running(write_free[need] + buf.read)
    # the capacity delays the writes, not the reads
    lim = (np.arange(avail.size, dtype=np.int64) + 1) * spec.i - buf.cap
    k = np.minimum(np.searchsorted(_free_after(spec, frames), lim), tau.size - 1)
    release = np.where(lim <= 0, 0, tau[k] + buf.fp)
    write = _running(np.maximum(avail, release))
    return tau + buf.out, write, np.maximum.accumulate(need)


def run_window(
    win: Window, avail: np.ndarray, lat: int, queue: int = 1, colbuf_write: int = 2
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The window core over the padded words available at ``avail`` (whole
    frames). A word completing a window holds the chain until its last
    sub-beat ("mux") or the load of its last replay ("shift") reads it; its
    S*NF beats follow, one per cycle, ``lat`` cycles after their load.
    Behind a width split (``win.split`` = R > 1) see ``_run_window_split``.
    Returns the times of the beats, of the accepted words, and the last word
    each beat needs."""
    if win.colbuf:
        # column buffers: Window.colbuf_run, the sub-beats split as by the
        # window core
        load, accept, need = win.colbuf_run(avail, colbuf_write)
        r = win.split
        beats = (load[:, None] + np.arange(r)[None, :]).ravel() + lat
        return beats, accept, np.repeat(need, r)
    fm = win.h * win.w * win.cf
    frames = avail.size // fm
    row, col = np.divmod(np.arange(win.h * win.w), win.w)
    row0 = (win.kh - 1) * win.dh
    on_grid = (
        (row >= row0)
        & ((row - row0) % win.sh == 0)
        & (col >= win.span)
        & ((col - win.span) % (win.lanes * win.sw) == 0)
    )
    done = np.tile(np.repeat(on_grid, win.cf), frames)
    if win.split > 1:
        return _run_window_split(win, avail, done, lat, queue)
    busy = win.subbeats * win.nf
    hold = busy if win.select() == "mux" else (win.nf - 1) * win.subbeats + 1
    accept = _running(avail, np.where(done, hold, 1))
    words = np.flatnonzero(done)
    base = (accept[words][:, None] + 1 + np.arange(busy)[None, :]).ravel()
    beats = _running(base) + lat
    return beats, accept, np.repeat(words, busy)


def _run_window_split(
    win: Window, avail: np.ndarray, done: np.ndarray, lat: int, queue: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The window core behind a width split: each of its S*NF sub-beats per
    window is taken in R = ``win.split`` beats, one per cycle. The window
    loads a sub-beat once the consumer has taken all beats of the sub-beat
    ``queue`` before it (1: the RTL selects from the window's output
    register; HLS: a stream and a register in between), and releases the
    chain, the input, at the load of the last sub-beat ("mux") or of the
    last replay ("shift"). This couples the input to the consumer, so the
    model steps through the sub-beats; the input words between two windows
    are taken in closed form (running maxima per segment)."""
    words = np.flatnonzero(done)
    nw = words.size
    n_words = avail.size
    idx = np.arange(n_words, dtype=np.int64)
    f = avail.astype(np.int64) - idx
    # segment k: the words after window k-1's completing word up to window
    # k's; the trailing words after the last window form segment nw
    starts = np.concatenate(([0], words + 1)).astype(np.int64)
    segmax = np.maximum.reduceat(f[: words[-1] + 1], starts[:-1])
    b, r = win.subbeats * win.nf, win.split
    rel_at = b - 1 if win.select() == "mux" else (win.nf - 1) * win.subbeats
    load = np.zeros(nw * b, dtype=np.int64)
    take = np.zeros(nw * b, dtype=np.int64)
    s0 = np.zeros(nw + 1, dtype=np.int64)
    low = np.iinfo(np.int64).min // 4
    acc_prev, rel = low, low
    a_prev, c_prev = low, low
    for k in range(nw):
        s0[k] = max(rel, acc_prev + 1)
        acc = int(words[k] + max(s0[k] - starts[k], segmax[k]))
        for m in range(b):
            n = k * b + m
            a = max(a_prev + 1, acc + 1 if m == 0 else low)
            if n >= queue:
                a = max(a, int(take[n - queue]) + r)
            c = max(a, c_prev + r)
            load[n], take[n] = a, c
            a_prev, c_prev = a, c
        rel = int(load[k * b + rel_at])
        acc_prev = acc
    s0[nw] = max(rel, acc_prev + 1)
    # every word: the running maximum within its segment from its start s0
    seg = np.searchsorted(starts, idx, side="right") - 1
    g = f - f.min()
    big = int(g.max()) + 1
    cum = np.maximum.accumulate(g + seg * big) - seg * big + f.min()
    accept = idx + np.maximum(s0[seg] - starts[seg], cum)
    beats = (take[:, None] + np.arange(r)[None, :]).ravel() + lat
    return beats, accept, np.repeat(words, b * r)


def _input_words(op: Any, fm: int) -> tuple[np.ndarray, np.ndarray]:
    """Per frame of the read nest (fm words): for each word of the padded
    stream the input word it carries (-1 for a pad word), and for each input
    word whether the input crop keeps it."""
    lw = op.get_lowering()
    if isinstance(lw, FcLowering):
        return np.arange(fm), np.ones(fm, dtype=bool)
    h, w, c = lw.ishape
    cf = c // op.get_elem_channels()
    crop = Border(*(max(0, -v) for v in lw.pad.onnx()))
    pad = Border(*(max(0, v) for v in lw.pad.onnx()))
    row, col = np.divmod(np.arange(h * w), w)
    keep = (row >= crop.top) & (row < h - crop.bottom) & (col >= crop.left) & (col < w - crop.right)
    keep = np.repeat(keep, cf)
    ch, cw = h - crop.top - crop.bottom, w - crop.left - crop.right
    hp, wp = ch + pad.top + pad.bottom, cw + pad.left + pad.right
    row, col = np.divmod(np.arange(hp * wp), wp)
    real = (row >= pad.top) & (row < pad.top + ch) & (col >= pad.left) & (col < pad.left + cw)
    real = np.repeat(real, cf)
    src = np.full(real.size, -1, dtype=np.int64)
    src[real] = np.flatnonzero(keep)
    return src, keep


@dataclass
class Schedule:
    """Times of the input words and output words of ``INFERENCES``
    inferences, and the input words each output word needs."""

    t_in: np.ndarray
    t_out: np.ndarray
    need: np.ndarray
    n_in: int  # input words per inference
    n_out: int  # output words per inference


class DotProdModel(TreeModel):
    """Shared by the DotProd backends, which provide the stages and their
    latencies. Declined (rtlsim): dynamic weights, whose loader is not
    modelled. Weights fetched over AXI-MM (external_mem) are modelled as an
    always-ready stream (see the module docstring)."""

    def declines(self, op: Any) -> bool:
        return op.get_nodeattr("mem_mode") == "dynamic" or bool(op.get_config_errors())

    def latencies(self, op: Any) -> Latencies:
        raise NotImplementedError

    def read_stage(self, op: Any, lat: Latencies) -> tuple[Buffer, np.ndarray]:
        """The read nest as (buffer, last flag per beat of a nest frame)."""
        raise NotImplementedError

    def reorder_stage(self, op: Any, lat: Latencies) -> Buffer | None:
        raise NotImplementedError

    def simulate(self, op: Any, inferences: int = INFERENCES) -> Schedule:
        """The stages over ``inferences`` inferences back to back."""
        lat = self.latencies(op)
        if op.uses_window():
            win = op.get_window()
            src, keep = _input_words(op, win.h * win.w * win.cf)
            reps = inferences * op.get_frames()
        else:
            buf, last = self.read_stage(op, lat)
            src, keep = _input_words(op, buf.spec.fm)
            reps = inferences * self.nest_frames(op)
        n_in = keep.size  # input words per nest frame
        # padded words: available once their input word is taken, one per cycle
        fm = src.size
        f = np.repeat(np.arange(reps, dtype=np.int64), fm)
        s = np.tile(src, reps)
        avail = np.where(s >= 0, f * n_in + s, 0) + lat.inp
        if op.uses_window():
            beats, write, need = run_window(win, avail, lat.window, lat.queue, lat.colbuf_write)
            per_dotp = win.subbeats * win.split
            last = np.arange(per_dotp) == per_dotp - 1
        else:
            beats, write, need = run_buffer(buf, avail)
        # input words: the kept ones when written, the cropped ones in between
        t_keep = write[s >= 0] - lat.inp
        base = np.full(reps * n_in, np.iinfo(np.int64).min // 2, dtype=np.int64)
        kept = np.flatnonzero(np.tile(keep, reps))
        base[kept] = t_keep
        t_in = _running(base)
        # input words each beat needs: those up to the last padded word read
        real_count = np.concatenate(([0], np.cumsum(s >= 0)))
        in_count = np.concatenate(([0], np.cumsum(np.tile(keep, reps))))
        rc = real_count[need + 1]
        need_in = np.where(rc > 0, in_count[kept[np.maximum(rc, 1) - 1] + 1], 0)
        # dot products: the beats marked last
        flags = np.tile(last, beats.size // last.size)
        t_res = beats[flags] + lat.dotp
        need_res = need_in[flags]
        ro = self.reorder_stage(op, lat)
        if ro is not None:
            words = t_res.size // ro.spec.i * ro.spec.i
            t_out, _, ro_need = run_buffer(ro, t_res[:words])
            need_out = np.maximum.accumulate(need_res[ro_need])
        else:
            t_out, need_out = t_res, need_res
        kept_out = self.output_keep(op)
        if kept_out is not None:
            mask = np.tile(kept_out, inferences)
            t_out, need_out = t_out[mask], need_out[mask]
        return Schedule(t_in, t_out, need_out, t_in.size // inferences, t_out.size // inferences)

    def latency(self, op: Any) -> int:
        """Cycles of one inference, from its first input to its last output."""
        sch = self.simulate(op, 1)
        return int(sch.t_out[-1]) + 1

    def period(self, op: Any) -> int:
        """Cycles per inference in steady state: between the last outputs of
        the second and the third inference (the window of schedule())."""
        sch = self.simulate(op)
        return int(sch.t_out[3 * sch.n_out - 1] - sch.t_out[2 * sch.n_out - 1])

    def nest_frames(self, op: Any) -> int:
        """Frames of the read nest per inference."""
        return int(op.get_frames())

    def output_keep(self, op: Any) -> np.ndarray | None:
        """Over the output words of an inference before the output crop:
        those it keeps, None without a crop."""
        lw = op.get_lowering()
        if not lw.crop.any():
            return None
        oh, ow, mh = lw.out_full_shape
        c = lw.crop
        row, col = np.divmod(np.arange(oh * ow), ow)
        inside = (row >= c.top) & (row < oh - c.bottom) & (col >= c.left) & (col < ow - c.right)
        nf = mh // op.get_nodeattr("PE")
        return np.tile(np.repeat(inside, nf), op.get_frames())

    def schedule(self, op: Any) -> CharacteristicNode | None:
        if self.declines(op):
            return None
        sch = self.simulate(op)
        t0 = int(sch.t_out[2 * sch.n_out - 1]) + 1
        t1 = int(sch.t_out[3 * sch.n_out - 1]) + 1
        rd = np.bincount(sch.t_in[(sch.t_in >= t0) & (sch.t_in < t1)] - t0, minlength=t1 - t0)
        wr = np.bincount(sch.t_out[(sch.t_out >= t0) & (sch.t_out < t1)] - t0, minlength=t1 - t0)
        return flat_characteristic_leaf(
            rd.astype(np.int8), wr.astype(np.int8), "%s schedule" % op.onnx_node.op_type
        )

    def input_blocks(self, op: Any) -> dict[int, tuple[int, int]]:
        """With dynamic weights, the outputs of a matrix's vector group need
        the whole matrix (K*NF words of the dynamic loader's input)."""
        if op.get_nodeattr("mem_mode") != "dynamic":
            return {}
        mats = op.get_weight_matrices()
        burst = int(op.get_folded_input_shape(1)[-2])
        return {1: (burst, op.get_number_output_values() // mats)}

    def input_need(self, op: Any, ind: int = 0) -> np.ndarray | None:
        if ind != 0 or self.declines(op):
            return None
        sch = self.simulate(op)
        return sch.need[: sch.n_out]


def _dotp_latency(op: Any) -> int:
    """Cycles of dotp_axi from the activation beat completing a dot product
    to its result: the multiply, the adder tree over SIMD and the
    accumulator (CORE_PIPELINE_DEPTH; on the fabric the pipeline stages of the
    compressor trees), and the output queue, which tiled and
    pixel-lane results pass three cycles sooner (fitted to node rtlsim)."""
    simd = int(op.get_nodeattr("SIMD"))
    depth = 4 + (simd - 1).bit_length() + (simd == 1)
    key = op.get_dotp_fabric_key("")
    if key is not None:
        # the fabric dot products: the stages of their compressor trees
        depth = compressor_dotp.schedule_for(key).pipeline_stages
    queue = 0 if op.get_tile_height() > 1 or op.get_pixel_lanes() > 1 else 3
    return depth + queue


def _nest_spec(nest: Nest, par: list[tuple[int, int]] | None = None) -> Spec:
    return Spec(nest.fm_size, 1, nest.seq(), tuple(par or ()))


@register("DotProd_hls")
class DotProdHlsModel(DotProdModel):
    def latencies(self, op: Any) -> Latencies:
        return Latencies(inp=2, read=3, fp=1, out=1, dotp=10, window=4, queue=2)

    def read_stage(self, op: Any, lat: Latencies) -> tuple[Buffer, np.ndarray]:
        lw = op.get_lowering()
        nest = lw.read_nest(op.get_nodeattr("SIMD"), op.get_nodeattr("PE"))
        cap = input_gen_buffer_depth(nest.fm_size, list(nest.dims), list(nest.coefs))
        buf = Buffer(_nest_spec(nest), cap, lat.read, lat.fp, lat.out)
        return buf, nest.last_flags()

    def reorder_stage(self, op: Any, lat: Latencies) -> Buffer | None:
        nest = op.get_lowering().reorder_nest(op.get_nodeattr("PE"))
        if nest is None:
            return None
        cap = input_gen_buffer_depth(nest.fm_size, list(nest.dims), list(nest.coefs))
        return Buffer(_nest_spec(nest), cap, lat.read, lat.fp, lat.out)


@register("DotProd_rtl")
class DotProdRtlModel(DotProdModel):
    def latencies(self, op: Any) -> Latencies:
        return Latencies(inp=2, read=1, fp=2, out=2, dotp=_dotp_latency(op), window=2)

    def nest_frames(self, op: Any) -> int:
        th = op.get_tile_height()
        if isinstance(op.get_lowering(), FcLowering):
            return cast(int, int(op.get_frames()) // th)
        return int(op.get_frames())

    def read_stage(self, op: Any, lat: Latencies) -> tuple[Buffer, np.ndarray]:
        nest, mask, par = op._read_nest()
        spec = _nest_spec(nest, par)
        if par:
            g = generics(spec)
            buf = Buffer(spec, g["CAP"], lat.read, 1 + g["ADDR_REG"], lat.out + 1 + g["ADDR_REG"])
        else:
            cap = input_gen_buffer_depth(nest.fm_size, list(nest.dims), list(nest.coefs))
            buf = Buffer(spec, cap, lat.read, lat.fp, lat.out)
        idx = np.indices(nest.dims).reshape(len(nest.dims), -1)
        last = np.ones(idx.shape[1], dtype=bool)
        for lvl in range(len(nest.dims)):
            if mask >> lvl & 1:
                last &= idx[lvl] == nest.dims[lvl] - 1
        return buf, last

    def reorder_stage(self, op: Any, lat: Latencies) -> Buffer | None:
        nest, ri = op._reorder()
        if nest is None:
            return None
        spec = Spec(nest.fm_size, ri, nest.seq())
        if ri > 1:
            g = generics(spec)
            return Buffer(spec, g["CAP"], lat.read, 1 + g["ADDR_REG"], lat.out + 1 + g["ADDR_REG"])
        cap = input_gen_buffer_depth(nest.fm_size, list(nest.dims), list(nest.coefs))
        return Buffer(spec, cap, lat.read, lat.fp, lat.out)

# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests of finn.util.window, the model of the window core of the kernel library."""

import pytest

import dataclasses
import itertools
import numpy as np

from finn.util.window import Window

# (H, W, CF, KH, KW, SH, SW, DH, DW, L, G, NF) of the window_tb configurations
# with the cycles its rate runs measure for "mux" and "shift" (two frames,
# no input gaps nor backpressure; xsim 2024.2)
WINDOW_TB = [
    ((6, 7, 1, 3, 3, 1, 1, 1, 1, 1, 3, 1), 85, 85),
    ((5, 6, 3, 3, 3, 1, 1, 1, 1, 1, 1, 2), 541, 531),
    ((7, 7, 2, 3, 3, 2, 2, 1, 1, 1, 3, 1), 197, 197),
    ((8, 8, 2, 3, 3, 1, 1, 2, 2, 1, 1, 1), 385, 371),
    ((5, 6, 1, 3, 3, 1, 1, 1, 1, 2, 3, 1), 61, 61),
    ((5, 10, 4, 3, 3, 1, 1, 1, 1, 4, 1, 3), 785, 763),
    ((7, 9, 2, 3, 3, 2, 2, 1, 1, 2, 3, 1), 253, 253),
    ((6, 8, 3, 2, 2, 2, 2, 1, 1, 2, 2, 1), 289, 289),
    ((3, 4, 2, 1, 1, 1, 1, 1, 1, 1, 1, 2), 97, 97),
    ((2, 9, 1, 1, 5, 1, 1, 1, 1, 1, 1, 1), 117, 105),
    ((7, 5, 2, 5, 3, 1, 1, 1, 1, 1, 3, 1), 141, 141),
    ((5, 10, 1, 3, 3, 1, 1, 1, 2, 3, 1, 1), 125, 103),
    ((4, 70, 4, 3, 3, 1, 1, 1, 1, 1, 3, 1), 2241, 2241),
    ((4, 5, 40, 3, 3, 1, 1, 1, 1, 1, 1, 1), 2561, 2555),
    ((6, 8, 2, 3, 3, 1, 1, 1, 1, 2, 1, 2), 433, 387),
    ((4, 9, 2, 2, 4, 1, 1, 1, 1, 2, 2, 2), 253, 236),
    ((2, 14, 1, 1, 6, 1, 1, 1, 2, 1, 2, 1), 89, 83),
]


def window(cfg: tuple[int, ...]) -> Window:
    h, w, cf, kh, kw, sh, sw, dh, dw, lanes, g, nf = cfg
    return Window(h, w, cf, kh, kw, sh, sw, dh, dw, lanes, g, nf)


def geometries() -> list[Window]:
    """A sweep over strides, dilations, lanes, sub-beats and replays."""
    out = []
    for kh, kw, s, d, lanes, cf, nf in itertools.product(
        (1, 2, 3), (1, 3, 4), (1, 2), (1, 2), (1, 2, 3), (1, 3), (1, 2)
    ):
        for g in (c for c in range(1, kw + 1) if kw % c == 0):
            span = (kw - 1) * d
            ow = lanes * 3
            w = (ow - 1) * s + span + 1 + (s - 1)
            try:
                out.append(Window(7 + kh * d, w, cf, kh, kw, s, s, d, d, lanes, g, nf))
            except ValueError:
                pass
    return out


@pytest.mark.parametrize("cfg,mux,shift", WINDOW_TB)
def test_window_stream_cycles_match_window_tb(cfg, mux, shift):
    win = window(cfg)
    assert win.stream_cycles(frames=2, select="mux") == mux
    assert win.stream_cycles(frames=2, select="shift") == shift


def test_window_accounts_for_every_input_beat():
    for win in geometries():
        gap_beats = sum(n * gap for n, gap in win.gaps()) + win.wrap_gap()
        assert gap_beats + win.windows == win.in_beats, win


def test_window_cycles_bounds():
    for win in geometries():
        busy = win.windows * win.subbeats * win.nf
        # "mux" waits for the chain in every gap, "shift" overlaps the gaps
        assert win.cycles("mux") == win.in_beats - win.windows + busy, win
        assert max(busy, win.in_beats) <= win.cycles("shift") <= win.cycles("mux"), win


def test_window_split_holds_each_sub_beat():
    """A consumer splitting each sub-beat into R beats stretches the busy
    cycles of a window R times; the chain is free once the last sub-beat is
    loaded, so the gap overlaps its R - 1 further beats."""
    for win in geometries():
        split = Window(**{**win.__dict__, "split": 3})
        busy = win.subbeats * win.nf
        for gap in range(6):
            assert split.period(gap, "mux") == max(3 * busy, 3 * busy - 2 + gap), win
        assert split.weight_order(2) == win.weight_order(2), win


def test_window_weight_order_matches_beat_order():
    rng = np.random.default_rng(0)
    simd = 2
    for win in geometries():
        img = rng.integers(0, 1000, size=(win.h, win.w, win.cf * simd))
        order = win.weight_order(simd)
        assert sorted(order) == list(range(win.kh * win.kw * win.cf * simd))
        oh, m = win.oh - 1, win.ow // win.lanes - 1
        for lane in range(win.lanes):
            ow = m * win.lanes + lane
            rows = [oh * win.sh + kh * win.dh for kh in range(win.kh)]
            cols = [ow * win.sw + kw * win.dw for kw in range(win.kw)]
            im2col = img[np.ix_(rows, cols)].reshape(-1)
            # the elements of this lane in the documented beat order
            beats = [
                img[
                    oh * win.sh + kh * win.dh,
                    ow * win.sw + (j * win.cols + g) * win.dw,
                    cf * simd + s,
                ]
                for cf in range(win.cf)
                for j in range(win.subbeats)
                for g in range(win.cols)
                for kh in range(win.kh)
                for s in range(simd)
            ]
            assert list(im2col[order]) == beats, win


def test_window_storage():
    win = Window(8, 256, 4, 3, 3, lanes=2, g=1)
    st = win.storage(simd=8, elem_width=8, select="mux")
    assert st["row_buffer_depth"] == 1024
    assert st["row_buffer_bits"] == 2 * 1024 * 64
    assert st["tap_chain_bits"] == win.span * 4 * 3 * 64
    shift = win.storage(simd=8, elem_width=8, select="shift")
    # the shift line keeps a register per tap position instead of per lane and column
    assert shift["register_bits"] - st["register_bits"] == (len(win.taps) - 2) * 3 * 64


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(h=8, w=8, cf=1, kh=3, kw=3, g=2),  # G does not divide KW
        dict(h=2, w=8, cf=1, kh=3, kw=3),  # kernel taller than the input
        dict(h=8, w=8, cf=1, kh=3, kw=3, lanes=4),  # OW = 6 not divisible by 4
        dict(h=8, w=8, cf=0, kh=3, kw=3),  # no channel folds
        dict(h=8, w=8, cf=1, kh=3, kw=3, split=0),  # no beats per sub-beat
    ],
)
def test_window_rejects_invalid_geometry(kwargs):
    with pytest.raises(ValueError):
        Window(**kwargs)


# (H, W, KH, KW, SH, SW, G, NF), depth D (0: the least) and split R of the
# colbuf_window_tb configurations with the cycles per frame its full-rate
# runs measure (xsim 2026.1 and 2024.2, finnlib 35395e0)
COLBUF_TB = [
    ((5, 6, 3, 3, 1, 1, 3, 1), 0, 1, 30),
    ((6, 12, 3, 6, 1, 2, 3, 4), 0, 1, 152),
    ((5, 20, 3, 12, 1, 4, 1, 5), 0, 1, 540),
    ((5, 24, 3, 24, 1, 8, 3, 3), 0, 1, 138),
    ((3, 48, 3, 48, 1, 16, 1, 2), 0, 1, 144),
    ((4, 36, 3, 24, 1, 8, 3, 2), 0, 1, 154),
    ((7, 15, 3, 9, 2, 3, 3, 2), 0, 1, 111),
    ((9, 14, 2, 4, 2, 2, 4, 1), 0, 1, 126),
    ((3, 17, 1, 6, 1, 2, 2, 3), 0, 1, 177),
    ((6, 10, 3, 6, 3, 4, 2, 1), 0, 1, 60),
    ((4, 9, 4, 9, 1, 3, 1, 2), 0, 1, 36),
    ((5, 16, 3, 8, 1, 2, 4, 3), 0, 1, 122),
    # CNV W2A2 at SIMD = 36: columns of E channels, split into R beats
    ((32, 32, 3, 3, 1, 1, 3, 8), 11, 1, 7200),
    ((30, 120, 3, 12, 1, 4, 3, 1), 0, 4, 12755),
    ((30, 120, 3, 12, 1, 4, 3, 1), 32, 4, 12544),
    ((14, 112, 3, 24, 1, 8, 3, 4), 32, 2, 9216),
    ((12, 192, 3, 48, 1, 16, 3, 4), 32, 2, 12800),
    ((3, 96, 3, 96, 1, 32, 3, 128), 64, 2, 8192),
    # the input one and three bands ahead, SH = 2, G not dividing W
    ((5, 12, 3, 6, 1, 2, 3, 3), 6, 2, 144),
    ((5, 12, 3, 6, 1, 2, 3, 3), 14, 2, 144),
    ((7, 13, 3, 6, 2, 3, 2, 2), 10, 3, 162),
    ((9, 7, 2, 4, 1, 1, 2, 3), 13, 3, 576),
    # W = KW = SW: the least depth already a band ahead (the deadlock of
    # band parity under backpressure)
    ((4, 6, 3, 6, 1, 6, 3, 2), 0, 1, 24),
]


def colbuf(cfg: tuple[int, ...], split: int = 1, depth: int | None = None) -> Window:
    h, w, kh, kw, sh, sw, g, nf = cfg
    return Window(h, w, 1, kh, kw, sh, sw, 1, 1, 1, g, nf, split=split, colbuf=True, depth=depth)


@pytest.mark.parametrize("cfg,depth,split,cycles", COLBUF_TB)
def test_colbuf_cycles_match_colbuf_window_tb(cfg, depth, split, cycles):
    assert colbuf(cfg, split, depth or None).cycles() == cycles


def colbuf_geometries() -> list[Window]:
    """A sweep over strides, columns per sub-beat, replays and widths."""
    out = []
    for kh, kw, sh, sw, nf, w in itertools.product(
        (1, 2, 3), (3, 6, 12), (1, 2), (1, 2, 3, 4, 8), (1, 3), (12, 25)
    ):
        for g in (c for c in range(1, kw + 1) if kw % c == 0):
            try:
                out.append(Window(kh + 4, w, 1, kh, kw, sh, sw, nf=nf, g=g, colbuf=True))
            except ValueError:
                pass
    return out


def test_colbuf_serves_every_window_at_its_bounds():
    """Every sub-beat is loaded after the last word it reads and at least
    ``split`` cycles after the one before; a frame takes at least its input
    words and its sub-beats, and at most both in turn. From the least depth
    up to a band ahead and beyond, deeper buffers never take longer."""
    for win in colbuf_geometries():
        least, band = win.colbuf_min_depth, win.w // win.cols
        depths = sorted({least, least + 1, win.subbeats + band, least + 2 * band})
        for split, (d0, d1) in itertools.product((1, 2), zip(depths, depths[1:] + [None])):
            w = dataclasses.replace(win, split=split, depth=d0)
            frames = 3
            avail = np.zeros(frames * w.h * w.w, dtype=np.int64)
            load, accept, need = w.colbuf_run(avail)
            per_frame = w.oh * w.ow * w.nf * w.subbeats
            assert load.size == frames * per_frame, w
            assert (np.diff(load) >= split).all() and (np.diff(accept) >= 1).all(), w
            assert (load >= accept[need] + 2).all(), w
            busy = per_frame * split
            assert max(busy, w.h * w.w) <= w.cycles() <= busy + w.h * w.w, w
            if d1 is not None:
                assert dataclasses.replace(w, depth=d1).cycles() <= w.cycles(), w


def test_colbuf_keeps_im2col_order_of_folded_channels():
    """Channel folds as columns: a feature map of C = CF*E channels per pixel
    seen as CF columns of E channels serves the elements of a window in the
    im2col order (kh, kw, c) of the original geometry, permuted by
    weight_order, for every G; column buffers serve the same order."""
    rng = np.random.default_rng(1)
    h, w, c, e, kh, kw, sw = 5, 6, 8, 2, 3, 3, 1
    cf = c // e
    img = rng.integers(0, 1000, size=(h, w, c))
    folded = img.reshape(h, w * cf, e)
    for g in (g for g in range(1, kw * cf + 1) if (kw * cf) % g == 0):
        win = Window(h, w * cf, 1, kh, kw * cf, sw=sw * cf, g=g)
        order = win.weight_order(e)
        assert Window(**{**win.__dict__, "colbuf": True}).weight_order(e) == order
        for oh, ow in ((0, 0), (h - kh, w - kw)):
            im2col = img[oh : oh + kh, ow : ow + kw, :].reshape(-1)
            beats = [
                folded[oh + k, ow * cf + j * g + x, s]
                for j in range(win.subbeats)
                for x in range(g)
                for k in range(kh)
                for s in range(e)
            ]
            assert list(im2col[order]) == beats


def test_colbuf_storage():
    win = colbuf((5, 24, 3, 24, 1, 8, 3, 3))
    st = win.storage(simd=8, elem_width=2)
    assert win.colbuf_depth == 8 + 3
    assert st["tap_chain_bits"] == 0
    assert st["colbuf_bits"] == 3 * 11 * 3 * 16
    assert st["row_buffer_bits"] == 2 * 24 * 16


def test_colbuf_rejects_lanes_folds_and_dilation():
    for kwargs in (dict(lanes=2), dict(cf=2), dict(dh=2), dict(dw=2)):
        with pytest.raises(ValueError):
            Window(**{**dict(h=8, w=12, cf=1, kh=3, kw=3, g=3, colbuf=True), **kwargs})


def test_colbuf_depth():
    """The depth defaults to the least, S + ceil(SW/G); it may be deeper,
    not shallower, and applies to column buffers only."""
    geom = dict(h=8, w=12, cf=1, kh=3, kw=6, sw=4, g=3)
    win = Window(**geom, colbuf=True)
    assert win.colbuf_depth == win.colbuf_min_depth == 2 + 2
    assert Window(**geom, colbuf=True, depth=32).colbuf_depth == 32
    assert Window(**geom, colbuf=True, depth=32).storage(4, 2)["colbuf_depth"] == 32
    for kwargs in (dict(colbuf=True, depth=3), dict(depth=8)):
        with pytest.raises(ValueError):
            Window(**geom, **kwargs)

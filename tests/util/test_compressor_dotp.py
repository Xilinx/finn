# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Dot-product compressor schedules (finn.util.compressor_dotp), checked by value.

A cycle-level interpreter evaluates a schedule as the netlist builder
(compress_core.sv) does: the gates of the absorption layer on the operand bits,
registers with their reset and enable, and every counter and adder by the
weighted sum of its inputs, split over its output bits. Any split into the
output shape is valid for the compressor's sum, so the check covers the
schedule's bookkeeping (columns, constants, preload, accumulation, latency),
not the LUT functions of the primitives, which the RTL testbenches check.
"""

import pytest

import itertools
import random

from finn.util import finnlib

FAMILIES = finnlib.load_module("arith/compressor_sched.py").FAMILIES
cd = finnlib.load_module("arith/compressor_dotp.py")

_FA, _COMP25, _COMP63, _TEN_SIX = 12, 10, 11, 7
_ATOMS = {0: (2,), 1: (4, 1), 2: (2, 2, 2), 3: (6, 0)}
_SHAPES = {
    _FA: ((3,), (1, 1)),
    _COMP25: ((5, 2), (1, 2, 1)),
    _COMP63: ((6,), (1, 1, 1)),
    _TEN_SIX: ((10,), (2, 4)),
}


def _split(v, weights):
    """Assigns `v` to output bits of the given weights, heaviest first."""
    bits = [0] * len(weights)
    for i in sorted(range(len(weights)), key=lambda i: -weights[i]):
        if v >= weights[i]:
            bits[i] = 1
            v -= weights[i]
    assert v == 0, "the counter's outputs cannot hold its sum"
    return bits


class Netlist:
    """Evaluates a schedule cycle by cycle."""

    def __init__(self, sched):
        self.s = sched
        self.w = sched.words
        self.regs = {}  # out sig -> (src, has_rst, init, rst_sig)
        i = 0
        while i < len(self.w):
            tag, ln = -self.w[i] - 1, self.w[i + 1]
            r = self.w[i : i + ln]
            if tag == 22:  # TAG_REG
                self.regs[r[6]] = (r[5], r[2], r[3], r[4])
            elif tag == 36:  # TAG_REG_LAYER
                n = r[5]
                for k in range(n):
                    self.regs[r[7 + 2 * k]] = (r[6 + 2 * k], r[2], r[3], r[4])
            i += ln
        self.state = {o: init for o, (_, _, init, _) in self.regs.items()}

    def cycle(self, prim, comp, rst=0, en_neg=0):
        """One clock: evaluates the netlist and returns the result; updates the registers."""
        sig = dict(self.state)
        sig[0] = 0
        for k, b in enumerate(prim, 1):
            sig[k] = b
        hi = len(prim)
        for k, b in enumerate(comp, hi + 1):
            sig[k] = b
        if self.s.accumulate:
            sig[self.s.rst_sig] = rst
            sig[self.s.en_neg_sig] = en_neg

        def gate(code, s):  # LUT index {a, b}: a the complement (oa), b the primary (ob)
            return (code >> ((sig[hi + s] << 1) | sig[s])) & 1

        result = None
        w, i = self.w, 0
        while i < len(w):
            tag, ln = -w[i] - 1, w[i + 1]
            r = w[i : i + ln]
            if tag in _SHAPES:
                ins_shape, outs_shape = _SHAPES[tag]
                nin = sum(ins_shape)
                ins, outs = r[2 : 2 + nin], r[2 + nin : ln]
                v, k = 0, 0
                for c, h in enumerate(ins_shape):
                    for _ in range(h):
                        v += sig[ins[k]] << c
                        k += 1
                weights = [1 << c for c, h in enumerate(outs_shape) for _ in range(h)]
                for o, b in zip(outs, _split(v, weights)):
                    sig[o] = b
            elif tag in _ATOMS:
                cnt = _ATOMS[tag]
                nin = sum(cnt)
                cin, ins = r[2], r[3 : 3 + nin]
                sums = r[3 + nin : 3 + nin + len(cnt)]
                cout = r[3 + nin + len(cnt)]
                v, k = sig[cin], 0
                for c, h in enumerate(cnt):
                    for _ in range(h):
                        v += sig[ins[k]] << c
                        k += 1
                for c, o in enumerate(sums):
                    sig[o] = (v >> c) & 1
                sig[cout] = v >> len(cnt)
            elif tag == 15:  # ripple sum
                wd = r[2]
                ins = r[3 : 4 + 2 * wd]
                cout, sums = r[4 + 2 * wd], r[5 + 2 * wd : 5 + 3 * wd]
                v = sum(sig[s] for s in ins)
                bits = _split(v, [1] + [2] * wd)
                sig[cout] = bits[0]
                for o, b in zip(sums, bits[1:]):
                    sig[o] = b
            elif tag == 16:  # dual-rail ripple sum
                wd = r[2]
                lo0, hi0 = r[3], r[4]
                lo = [lo0, *r[5 : 5 + 4 * wd]]
                hi_ = [hi0, *r[5 + 4 * wd : 5 + 5 * wd]]
                p = 5 + 5 * wd
                cout, top, btm = r[p], r[p + 1 : p + 2 + wd], r[p + 2 + wd : p + 2 + 2 * wd]
                v = sum(sig[s] for s in lo) + 2 * sum(sig[s] for s in hi_)
                bits = _split(v, [1] + [2] * (wd + 1) + [4] * wd)
                for o, b in zip([cout, *top, *btm], bits):
                    sig[o] = b
            elif tag in (4, 33, 5, 34):  # gate absorption: PredAdder, RippleSum pred
                n = r[2]
                codes = r[3 : 3 + n]
                pins = r[5 + n : 5 + 3 * n]
                outs = r[5 + 3 * n : 5 + 3 * n + n + 1]
                vals = [
                    (gate(c & 0xF, pins[2 * k]), gate((c >> 4) & 0xF, pins[2 * k + 1]))
                    for k, c in enumerate(codes)
                ]
                if tag in (4, 33):  # columns anchor..anchor+n-1, carry above
                    v = sum((a + b) << k for k, (a, b) in enumerate(vals))
                    for k, o in enumerate(outs):
                        sig[o] = (v >> k) & 1
                else:  # one column: n sums one up, the carry in the column
                    v = sum(a + b for a, b in vals)
                    bits = _split(v, [2] * n + [1])
                    for o, b in zip(outs, bits):
                        sig[o] = b
            elif tag == 18:  # LUT2 gate
                sig[r[5]] = gate(r[2], r[3])
            elif tag == 17:  # constant
                sig[r[2]] = 1
            elif tag in (24, 21):  # quaternary / ternary adder
                n = r[2]
                nrow = 4 if tag == 24 else 3
                widths = r[3 : 3 + nrow]
                p = 3 + nrow + (1 if tag == 24 else 0)
                t0, t1 = r[p], r[p + 1]
                p += 2
                v = sig[t0] + (sig[t1] << 1 if tag == 24 else sig[t1])
                for wd in widths:
                    v += sum(sig[s] << c for c, s in enumerate(r[p : p + wd]))
                    p += wd
                for c, o in enumerate(r[p : p + n + 2]):
                    sig[o] = (v >> c) & 1
            elif tag == 26:  # binary adder
                n, wa, wb = r[2], r[3], r[4]
                a, b = r[5 : 5 + wa], r[5 + wa : 5 + wa + wb]
                v = sum(sig[s] << c for c, s in enumerate(a)) + sum(
                    sig[s] << c for c, s in enumerate(b)
                )
                for c, o in enumerate(r[5 + wa + wb : 5 + wa + wb + n + 1]):
                    sig[o] = (v >> c) & 1
            elif tag == 14:  # result, MSB first
                np_ = r[2]
                result = sum(sig[s] << (np_ - 1 - k) for k, s in enumerate(r[3 : 3 + np_]))
            elif tag in (22, 36, 37):
                pass  # registers: outputs are state
            else:
                raise AssertionError(f"unknown tag {tag}")
            i += ln
        for o, (src, has_rst, init, rst_sig) in self.regs.items():
            self.state[o] = init if (has_rst and sig[rst_sig]) else sig[src]
        return result


def _operand_bits(simd, ww, aw, sw, sa, wv, av):
    """Primary and complement inputs of the radix-2 heap (compress_dotp's wiring)."""
    swapped = aw > ww
    na, nb, s_a, s_b = (aw, ww, sa, sw) if swapped else (ww, aw, sw, sa)
    ncols = cd.mcm_columns(na, nb, s_a, s_b)
    hgt = [cd.mcm_height(c, na, nb, s_a, s_b) for c in range(ncols)]
    nm = sum(hgt)
    oas, obs = [], []
    for i in range(simd):
        ia = (av[i] if swapped else wv[i]) & ((1 << na) - 1)
        ib = (wv[i] if swapped else av[i]) & ((1 << nb) - 1)
        oa, ob = _mcm_map(na, nb, s_a, s_b, nm, ia, ib)
        oas.append(oa)
        obs.append(ob)
    prim, comp, src = [], [], [0] * simd
    for c in range(ncols):
        for i in range(simd):
            for _ in range(hgt[c]):
                prim.append(obs[i][src[i]])
                comp.append(oas[i][src[i]])
                src[i] += 1
    return prim, comp


def _mcm_map(na, nb, sa, sb, nm, ia, ib):
    """mul_comp_map's broadcast of the operand bits (oa, ob per matrix position)."""
    oa, ob = [0] * nm, [0] * nm
    bit = lambda v, k: (v >> k) & 1  # noqa: E731
    if na == 1:
        return [bit(ia, 0)], [bit(ib, 0)]
    for col in range(nb):
        top = col * (col + 1) // 2
        for row in range(col + 1):
            oa[top + row], ob[top + row] = bit(ia, col - row), bit(ib, row)
    for col in range(na - nb):
        top = nb * (nb + 1) // 2 + col * nb + sb
        for row in range(nb):
            oa[top + row], ob[top + row] = bit(ia, nb + col - row), bit(ib, row)
    high = nm - (sb and not sa)
    for col in range(nb - 1):
        bot = high - col * (col + 1) // 2 - 1
        for row in range(col + 1):
            oa[bot - row], ob[bot - row] = bit(ia, na - 1 - col + row), bit(ib, nb - 1 - row)
    if sb:
        p = nb * (nb + 1) // 2
        oa[p], ob[p] = bit(ia, 0), bit(ib, nb - 1)
        if not sa:
            oa[high], ob[high] = 0, bit(ib, nb - 1)
    return oa, ob


def _range(w, s):
    return range(-(1 << (w - 1)), 1 << (w - 1)) if s else range(1 << w)


def _run(sched, simd, ww, aw, sw, sa, dots, beats):
    """Feeds `dots` dot products of `beats` beats; returns their results (signed)."""
    net = Netlist(sched)
    np_ = sched.out_width
    feed = [(d, b) for d in range(len(dots)) for b in range(beats)]
    outs = []
    lat = sched.pipeline_stages
    pending = []
    for t in range(len(feed) + lat + 1):
        if t < len(feed):
            d, b = feed[t]
            wv, av = dots[d][b]
            prim, comp = _operand_bits(simd, ww, aw, sw, sa, wv, av)
            last = int(b == beats - 1)
        else:
            prim = [0] * sched.input_width
            comp = [0] * sched.comp_width
            last = 0
        res = net.cycle(prim, comp, rst=last, en_neg=0)
        pending.append(last if t < len(feed) else 0)
        if t >= lat and pending[t - lat]:
            v = res % (1 << np_)
            outs.append(v - (1 << np_) if v >> (np_ - 1) else v)
    return outs


# compat_sv schedules reproduce FinnLib's SV producer; the reference words
# were dumped from xsim (2026.1) by tests' maintainers and are checked in the
# round-12 sweep, not here: here the arithmetic of the schedules is checked.
@pytest.mark.util
@pytest.mark.parametrize("family", list(FAMILIES))
@pytest.mark.parametrize("sw,sa", [(1, 0), (1, 1), (0, 0), (0, 1)])
@pytest.mark.parametrize("ww,aw", [(1, 1), (2, 2), (3, 2), (2, 3)])
@pytest.mark.parametrize("comb_depth", [0, 1])
def test_dotp_schedule_exhaustive(family, sw, sa, ww, aw, comb_depth):
    """Every operand pair of a 2-lane dot product over 2 beats, with the preload."""
    simd, beats = 2, 2
    np_ = ww + aw + 3
    corr = cd.correction(ww, aw, bool(sw), bool(sa), False)
    s = cd.schedule_dotp(
        family,
        simd,
        ww,
        aw,
        bool(sw),
        bool(sa),
        np_,
        comb_depth=comb_depth,
        booth=False,
        preload=beats * simd * corr,
    )
    wr, ar = _range(ww, sw), _range(aw, sa)
    dots = []
    for w0, a0 in itertools.product(wr, ar):
        # the second lane mirrors the first within the operand ranges
        w1, a1 = wr[0] + wr[-1] - w0, ar[0] + ar[-1] - a0
        dots.append([((w0, w1), (a0, a1)), ((w1, w0), (a0, a1))])
    got = _run(s, simd, ww, aw, sw, sa, dots, beats)
    exp = [sum(wv[i] * av[i] for wv, av in d for i in range(simd)) for d in dots]
    assert got == exp


@pytest.mark.util
@pytest.mark.parametrize("family", list(FAMILIES))
@pytest.mark.parametrize(
    "simd,ww,aw,sw,sa",
    [(16, 4, 4, 1, 0), (8, 4, 4, 1, 1), (32, 2, 2, 1, 0), (9, 3, 5, 0, 1), (12, 1, 1, 0, 0)],
)
@pytest.mark.parametrize("preload", [True, False])
@pytest.mark.parametrize("acc_kind", [0, 1])
def test_dotp_schedule_random(family, simd, ww, aw, sw, sa, preload, acc_kind):
    """Random dot products of 3 beats, preload or correction in the heap, both accumulators."""
    rng = random.Random(simd * 100 + ww * 10 + aw)
    beats = 3
    np_ = ww + aw + (simd * beats).bit_length() + 1
    corr = cd.correction(ww, aw, bool(sw), bool(sa), False)
    s = cd.schedule_dotp(
        family,
        simd,
        ww,
        aw,
        bool(sw),
        bool(sa),
        np_,
        booth=False,
        acc_kind=acc_kind,
        preload=beats * simd * corr if preload else None,
    )
    wr, ar = list(_range(ww, sw)), list(_range(aw, sa))
    dots = [
        [
            (tuple(rng.choice(wr) for _ in range(simd)), tuple(rng.choice(ar) for _ in range(simd)))
            for _ in range(beats)
        ]
        for _ in range(12)
    ]
    got = _run(s, simd, ww, aw, sw, sa, dots, beats)
    exp = [sum(wv[i] * av[i] for wv, av in d for i in range(simd)) for d in dots]
    assert got == exp


@pytest.mark.util
@pytest.mark.parametrize("family", list(FAMILIES))
@pytest.mark.parametrize("simd,ww,aw", [(4, 6, 6), (8, 8, 8), (5, 8, 4), (3, 7, 3)])
@pytest.mark.parametrize("preload", [True, False])
def test_dotp_booth_heap(family, simd, ww, aw, preload):
    """Booth schedules sum their heap of partial-product bits plus the correction.

    The booth_comp_map partial products are generated in RTL; here the heap
    bits are random and the schedule must return their weighted sum."""
    rng = random.Random(simd * ww + aw)
    beats = 2
    np_ = ww + aw + (simd * beats).bit_length() + 3
    corr = cd.correction(ww, aw, True, True, True)
    s = cd.schedule_dotp(
        family,
        simd,
        ww,
        aw,
        True,
        True,
        np_,
        booth=True,
        preload=beats * simd * corr if preload else None,
    )
    ncols = cd.booth_columns(ww, aw, True, True)
    cols = [simd * cd.booth_height(c, ww, aw, True, True) for c in range(ncols)]
    net = Netlist(s)
    for _ in range(6):
        total = beats * simd * corr
        for b in range(beats):
            bits = [rng.randrange(2) for _ in range(s.input_width)]
            k = 0
            for c, h in enumerate(cols):
                total += sum(bits[k : k + h]) << c
                k += h
            res = net.cycle(bits, [], rst=int(b == beats - 1))
        res = net.cycle([0] * s.input_width, [], rst=0, en_neg=1)  # a bubble
        mask = (1 << np_) - 1
        assert res & mask == total & mask


@pytest.mark.util
@pytest.mark.parametrize("family", list(FAMILIES))
@pytest.mark.parametrize("simd", [1, 2, 3, 7, 16, 64])
@pytest.mark.parametrize("comb_depth", [0, 1])
def test_dotp_schedule_xnor(family, simd, comb_depth):
    """XNOR popcounts of BIPOLAR operands (bit 1 for +1): every operand pattern
    for small SIMD, random patterns beyond, over 3 beats."""
    beats = 3
    np_ = (simd * beats).bit_length() + 1
    s = cd.schedule_dotp(family, simd, 1, 1, False, False, np_, comb_depth=comb_depth, xnor=True)
    assert s.comp_width == s.input_width == simd
    rng = random.Random(simd)
    if simd <= 3:
        pats = list(itertools.product(range(1 << simd), repeat=2))
    else:
        pats = [(rng.getrandbits(simd), rng.getrandbits(simd)) for _ in range(24)]
    dots = []
    for k, (wb, ab) in enumerate(pats):
        dot = []
        for b in range(beats):
            wv = tuple(((wb >> i) ^ (b & k)) & 1 for i in range(simd))
            av = tuple(((ab >> i) ^ (b >> 1)) & 1 for i in range(simd))
            dot.append((wv, av))
        dots.append(dot)
    got = _run(s, simd, 1, 1, 0, 0, dots, beats)
    exp = [sum(int(wv[i] == av[i]) for wv, av in d for i in range(simd)) for d in dots]
    assert got == exp


@pytest.mark.util
def test_dotp_key_xnor_cache(tmp_path):
    """The product kind of an XNOR key round-trips through the cache index."""
    k = cd.DotpKey("versal", 8, 1, 1, False, False, 5, xnor=True)
    assert k.fields()[8] == 2
    cd.write_dotp_cache(tmp_path / "x.idx", [(k, cd.schedule_for(k))])
    assert list(cd.read_dotp_cache(tmp_path / "x.idx")) == [k]
    with pytest.raises(ValueError):
        cd.DotpKey("versal", 8, 2, 1, False, False, 5, xnor=True)

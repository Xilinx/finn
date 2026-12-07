# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Compressor schedules of the fabric dot product ``compress_dotp``.

``schedule_dotp()`` computes the schedule of SIMD products of a weight and an
activation, summed by one compressor tree and, optionally, accumulated over
the beats of a dot product. It follows FinnLib's ``compute_schedule_dotp``
and ``compute_schedule_booth`` (``schedule_core.svh``, Simon Gerber) on the
greedy of ``finn.util.compressor_sched`` (stack columns, carry-chain cascades
as wide as a slice):

- **Heap.** Radix 2: the bit products of each multiplication in the
  ``mul_comp_map`` arrangement, two's-complement operands by inverted gates
  and a constant absolute term. Radix-4 Booth: the partial-product rows of
  ``booth_comp_map``.
- **Gate absorption** (radix 2). A first layer computes the bit products
  inside full-adder LUTs: a PredAdder takes two gates in each of up to four
  adjacent columns, a RippleSumPredAdder pairs gates within one column, a
  single LUT2 takes a leftover gate. Each LUT reads both operand bits of its
  gates, the primary input ``s`` and its complement input
  ``primary_hi + s``.
- **Greedy stages** as in ``compressor_sched``, to the final-adder goal of
  each column, then (when accumulating) to one row less for the feedback.
- **Registers.** With ``comb_depth`` > 0, a register layer follows every
  ``comb_depth`` stages (``TAG_REG_LAYER``).
- **Accumulator.** The live bits are registered (cleared on bubbles) and
  summed with the loop register by a quaternary (Versal) or ternary adder.
  ``preload`` is the value the loop register restarts from after ``last``:
  the dot product's sign correction (``correction()`` times its products)
  instead of a constant in every beat's heap.

``compat_sv=True`` reproduces the SV producer word for word on Versal, for
validation: outputs below the leftovers at the end of a stage, cascades of at
most four slots, the correction folded into the heap.
"""

from __future__ import annotations

from dataclasses import dataclass

from finn.util import compressor_sched as _cs
from finn.util.compressor_sched import FAMILIES, _Producer, _tag_word

__all__ = [
    "DotpSchedule",
    "booth_selected",
    "correction",
    "mcm_columns",
    "mcm_height",
    "mcm_abs_term",
    "mcm_gate",
    "booth_columns",
    "booth_height",
    "booth_abs_term",
    "schedule_dotp",
]

# Tags (compressor_pkg::tag_e) beyond those of compressor_sched
_TAG_VERSAL_GATE_ABS = 4
_TAG_RIPPLE_SUM_PRED_ADDER = 5
_TAG_GATE_LUT2 = 18
_TAG_REG = 22
_TAG_BINARY_ADDER = 26
_TAG_MUXCY_PRED_ADDER = 33
_TAG_MUXCY_RIPPLE_SUM = 34
_TAG_REG_LAYER = 36

_MAX_STAGES = 64  # as the SV producer


# Radix-2 bit-product matrix (compressor_pkg) -----------------------------------
def mcm_columns(na: int, nb: int, sa: bool, sb: bool) -> int:
    """Columns of the bit-product matrix of one na x nb multiplication (na >= nb)."""
    return 1 if na == 1 else nb + na - (not sb or sa)


def mcm_height(col: int, na: int, nb: int, sa: bool, sb: bool) -> int:
    """Bit products of one multiplication in column `col`."""
    if na == 1:
        return int(col < 1)
    if col < nb:
        ret = col + 1
    elif col < na:
        ret = nb
    elif col < nb + na - 1:
        ret = nb + na - 1 - col
    elif col == nb + na - 1:
        ret = int(sb and not sa)
    else:
        ret = 0
    if sb and col == nb:
        ret += 1
    return ret


def mcm_abs_term(na: int, nb: int, sa: bool, sb: bool) -> int:
    """Constant to add to the matrix sum of one multiplication for its signed value."""
    if na == 1:
        return -1 if sa != sb else 0
    return ((1 << (na - 1)) if sa else 0) - ((1 << (na + nb - 1)) if (sa or sb) else 0)


def mcm_gate(idx: int, na: int, nb: int, sa: bool, sb: bool) -> int:
    """4-bit LUT code of the idx-th bit product, indexed {a, b} (a the MSB)."""
    if na == 1:
        return 0x7 if sa != sb else 0x8
    col = base = 0
    while col < na + nb and base + mcm_height(col, na, nb, sa, sb) <= idx:
        base += mcm_height(col, na, nb, sa, sb)
        col += 1
    row = idx - base
    if sb and not sa and col == na + nb - 1:
        return 0xD  # !(!a & b)
    if sb and col == nb and row == 0:
        return 0x2  # !a & b
    base_row = row - 1 if (sb and col == nb) else row
    code = 0x8  # a & b
    if sa and base_row == 0 and na - 1 <= col <= na + nb - 2:
        code = ~code & 0xF  # NAND on the left boundary
    if sb and nb <= col <= nb + na - 2 and row == mcm_height(col, na, nb, sa, sb) - 1:
        code = ((code & 0x3) << 2) | (code >> 2)  # half swap of the bottom gate
    return code


# Radix-4 Booth geometry (compressor_pkg) ---------------------------------------
def _booth_wa(na: int, sa: bool) -> int:
    w = na + (0 if sa else 1)
    return w + w % 2


def _booth_wb(nb: int, sb: bool) -> int:
    w = nb + (0 if sb else 1)
    return w + w % 2


def booth_columns(na: int, nb: int, sa: bool, sb: bool) -> int:
    """Columns of one Booth product (multiplicand na, recoded multiplier nb)."""
    return _booth_wa(na, sa) + _booth_wb(nb, sb)


def booth_height(col: int, na: int, nb: int, sa: bool, sb: bool) -> int:
    """Height of one Booth product in column `col`."""
    wa, nrows = _booth_wa(na, sa), _booth_wb(nb, sb) // 2
    lo = (col - wa) // 2 if col > wa else 0
    hi = min(col // 2, nrows - 1)
    main_cnt = hi - lo + 1 if hi >= lo else 0
    corr_a = int(col % 2 == 0 and col // 2 < nrows)
    return main_cnt + corr_a + int(col == wa)


def booth_abs_term(na: int, nb: int, sa: bool, sb: bool) -> int:
    """Constant of one Booth product: -2**columns."""
    return -(1 << booth_columns(na, nb, sa, sb))


def booth_selected(ww: int, aw: int, sw: bool, sa: bool) -> bool:
    """Radix-4 Booth only pays for signed x signed with weights of six bits or more
    (profiling 2026-12-04: -6 to -17 % LUT; unsigned operands lose up to 2.6x)."""
    return sw and sa and ww >= 6 and aw >= 2


def correction(ww: int, aw: int, sw: bool, sa: bool, booth: bool) -> int:
    """Sign correction of one product, a two's-complement constant."""
    if booth:
        return booth_abs_term(ww, aw, sw, sa)
    na, nb, s_a, s_b = (aw, ww, sa, sw) if aw > ww else (ww, aw, sw, sa)
    return mcm_abs_term(na, nb, s_a, s_b)


# Producer ---------------------------------------------------------------------
@dataclass(frozen=True)
class DotpSchedule:
    """A dot-product schedule and the compress_core generics derived from it."""

    words: tuple[int, ...]
    sig_pool_size: int
    out_width: int
    input_width: int  # primary heap bits (the complements follow, as many again)
    comp_width: int  # complement inputs (absorption only)
    pipeline_stages: int  # last -> vld latency
    accumulate: bool
    enable: bool
    rst_sig: int
    en_neg_sig: int
    booth: bool


class _DotpProducer(_Producer):
    """One dot-product schedule computation (SV ``compute_schedule_core``)."""

    def __init__(
        self,
        family: str,
        h_in: list[int],
        cbit: int,
        np_: int,
        gates: list[list[int]] | None,
        comb_depth: int,
        accumulate: bool,
        enable: bool,
        acc_kind: int,
        preload: int,
        compat_sv: bool,
    ):
        target, slice_luts = FAMILIES[family]
        # The base class sets up an empty add; the heap is rebuilt below.
        super().__init__(1, 1, False, target, slice_luts)
        if compat_sv:
            self.cascade_slots = min(4, slice_luts)
            self.outputs_below = True
        self.np = np_
        self.cbit = cbit
        self.goal = [self._adj_goal(c) for c in range(np_ + 1)]
        self.pool = [[] for _ in range(np_ + 3)]
        self.hmax = [0] * np_
        self.next_idx = 1
        self.comb_depth = comb_depth
        self.accumulate = accumulate
        self.enable = enable
        self.acc_kind = acc_kind
        self.preload = preload
        self.layers = 0
        self.rst_sig = self.en_neg_sig = 0

        for c, h in enumerate(h_in):
            for _ in range(h):
                if c < np_:
                    self.pool[c].append(self.next_idx)
                self.next_idx += 1
        self.input_width = self.next_idx - 1
        self.comp_width = 0
        self._track_heights()
        self.gates = gates

    # Gate absorption ---------------------------------------------------------
    def _absorb(self) -> None:
        """First layer: computes every bit product inside a full-adder LUT."""
        gmap, pool, emit = self.gates, self.pool, self.sched.extend
        assert gmap is not None
        primary_hi = self.next_idx - 1
        self.next_idx += primary_hi  # complements sig[primary_hi + 1 .. 2 primary_hi]
        self.comp_width = primary_hi
        ncols = len(gmap)
        left = [len(pool[c]) if c < self.np else 0 for c in range(ncols)]
        used = [0] * ncols
        new: list[list[int]] = [[] for _ in range(self.np + 3)]

        def gate(col: int, k: int) -> int:
            return gmap[col][k % len(gmap[col])]

        def place(n: int) -> tuple[int, ...]:
            return self._place(n) if self.versal else ()

        anchor = 0
        while anchor < ncols and left[anchor] > 0:
            while left[anchor] > 0:
                pred = 0
                for i in range(4):
                    if anchor + i < ncols and left[anchor + i] > 2:
                        pred += 1
                    else:
                        break
                pairs = min(left[anchor] // 2, 4)
                # (sin, sout, cost2, kind) in the SV order, earliest wins ties
                cands = []
                if pred > 0:
                    cands.append((2 * pred, pred + 1, 2 * pred, 0))
                if pairs > 0:
                    cands.append((2 * pairs, pairs + 1, 2 * pairs, 1))
                cands.append((1, 1, 1, 2))
                best = cands[0]
                for k in cands[1:]:
                    if _cs._beats(k[:3], best[:3]):
                        best = k
                kind = best[3]
                if kind == 0:  # PredAdder: two gates in each of `pred` columns
                    tag = _TAG_VERSAL_GATE_ABS if self.versal else _TAG_MUXCY_PRED_ADDER
                    emit((_tag_word(tag), 4 * pred + (8 if self.versal else 6), pred))
                    emit(
                        (gate(anchor + m, used[anchor + m] + 1) << 4)
                        | gate(anchor + m, used[anchor + m])
                        for m in range(pred)
                    )
                    emit((0, primary_hi))
                    for m in range(pred):
                        c = anchor + m
                        emit((pool[c][used[c]], pool[c][used[c] + 1]))
                    sums = [self._push(new, anchor + m) for m in range(pred)]
                    carry = self._push(new, anchor + pred)
                    emit((*sums, carry, *place(pred)))
                    for m in range(pred):
                        left[anchor + m] -= 2
                        used[anchor + m] += 2
                elif kind == 1:  # RippleSumPredAdder: gate pairs within the column
                    tag = _TAG_RIPPLE_SUM_PRED_ADDER if self.versal else _TAG_MUXCY_RIPPLE_SUM
                    u = used[anchor]
                    emit((_tag_word(tag), 4 * pairs + (8 if self.versal else 6), pairs))
                    emit(
                        (1 << 8) | (gate(anchor, u + 2 * k + 1) << 4) | gate(anchor, u + 2 * k)
                        for k in range(pairs)
                    )
                    emit((0, primary_hi))
                    emit(pool[anchor][u : u + 2 * pairs])
                    sums = [self._sig() for _ in range(pairs)]
                    carry = self._sig()
                    if anchor + 1 < self.np:
                        new[anchor + 1] += sums
                    if anchor < self.np:
                        new[anchor].append(carry)
                    emit((*sums, carry, *place(pairs)))
                    left[anchor] -= 2 * pairs
                    used[anchor] += 2 * pairs
                else:  # a single gate in a LUT2
                    s = pool[anchor][used[anchor]]
                    out = self._push(new, anchor)
                    emit((_tag_word(_TAG_GATE_LUT2), 6, gate(anchor, used[anchor])))
                    emit((s, primary_hi + s, out))
                    left[anchor] -= 1
                    used[anchor] += 1
            anchor += 1

        for c in range(self.np):
            pool[c] = new[c]
        self._track_heights()

    # Register layers ---------------------------------------------------------
    def _reg_layer(self, has_rst: int, init: int, rst_sig: int, pairs: list[int]) -> None:
        self.sched.extend((_tag_word(_TAG_REG_LAYER), 6 + len(pairs), has_rst, init, rst_sig))
        self.sched.extend((len(pairs) // 2, *pairs))

    def _register_pool(self) -> None:
        """Registers every live bit (a pipeline layer)."""
        pairs: list[int] = []
        for col in self.pool[: self.np]:
            for r, src in enumerate(col):
                col[r] = self._sig()
                pairs += (src, col[r])
        self._reg_layer(0, 0, 0, pairs)
        self.layers += 1

    def _flush(self, pending: bool, depth: int) -> int:
        """The deferred layer at a stage boundary; returns the stages since the last."""
        if pending and self.comb_depth > 0:
            depth += 1
            if depth >= self.comb_depth:
                self._register_pool()
                depth = 0
        return depth

    # Accumulator -------------------------------------------------------------
    def _accumulator(self) -> None:
        aw, emit = self.np, self.sched.extend
        pool = self.pool[: self.np]
        live = max((c + 1 for c, col in enumerate(pool) if col), default=0)
        self.rst_sig, self.en_neg_sig = self._sig(), self._sig()

        # rst and en_neg delayed by the pipeline (rst one more: the input registers)
        rst = self.rst_sig
        for _ in range(self.layers + 1):
            nxt = self._sig()
            emit((_tag_word(_TAG_REG), 7, 0, 1, 0, rst, nxt))
            rst = nxt
        en_neg = self.en_neg_sig
        for _ in range(self.layers):
            nxt = self._sig()
            emit((_tag_word(_TAG_REG), 7, 0, 0, 0, en_neg, nxt))
            en_neg = nxt

        if self.acc_kind == 1 and live > 0 and any(len(col) > 1 for col in pool):
            # split: the residual two rows folded into one before the registers
            assert all(len(col) <= 2 for col in pool)
            pa = [col[0] if col else 0 for col in pool[:live]]
            pb = [col[1] if len(col) > 1 else 0 for col in pool[:live]]
            wa = max((c + 1 for c, s in enumerate(pa) if s), default=0)
            wb = max(1, max((c + 1 for c, s in enumerate(pb) if s), default=0))
            out = [self._sig() for _ in range(live + 1)]
            for c in range(self.np):
                self.pool[c] = out[c : c + 1]
            emit((_tag_word(_TAG_BINARY_ADDER), wa + wb + live + 6, live, wa, wb))
            emit((*pa[:wa], *pb[:wb], *out))
            pool = self.pool[: self.np]

        # input registers, cleared on bubbles
        regs: list[list[int]] = [[] for _ in range(self.np)]
        pairs: list[int] = []
        for c, col in enumerate(pool):
            for src in col:
                regs[c].append(self._sig())
                pairs += (src, regs[c][-1])
        self._reg_layer(1, 0, en_neg, pairs)

        ncols = max(live, aw)
        loop = [self._sig() for _ in range(ncols)]
        reg = [regs[c] if c < self.np else [] for c in range(ncols)]

        if self.acc_kind != 0:
            pa = [r[0] if r else 0 for r in reg]
            wa = max(1, max((c + 1 for c, s in enumerate(pa) if s), default=0))
            out = [self._sig() for _ in range(ncols + 1)]
            for c in range(self.np):
                self.pool[c] = out[c : c + 1] if c < aw else []
            emit((_tag_word(_TAG_BINARY_ADDER), wa + ncols + ncols + 6, ncols, wa, ncols))
            emit((*pa[:wa], *loop, *out))
        else:
            cols = []
            for c in range(ncols):
                height = len(reg[c]) + (c < aw)
                col = [loop[c]] if height > 0 else []
                col += reg[c][: height - len(col)]
                cols.append(col)
            nout = ncols + 2
            outs = [self._sig() if c < aw else 0 for c in range(nout)]
            for c in range(self.np):
                self.pool[c] = [outs[c]] if c < aw else []
            rows = [[col[r] if len(col) > r else 0 for col in cols] for r in range(4)]
            if self.versal:
                t0 = cols[0][4] if len(cols[0]) > 4 else 0
                t1 = cols[1][4] if ncols > 1 and len(cols[1]) > 4 else 0
            else:
                rows = rows[:3]
                t0 = cols[0][3] if len(cols[0]) > 3 else 0
                t1 = cols[0][4] if len(cols[0]) > 4 else 0
            widths = [max((c + 1 for c, s in enumerate(row) if s), default=0) for row in rows]
            out = [s if s else self._sig() for s in outs]
            if self.versal:
                emit((_tag_word(_cs._TAG_QUATERNARY_ADDER), sum(widths) + ncols + 12, ncols))
                emit((*widths, 2 * max(widths)))
            else:
                emit((_tag_word(_cs._TAG_TERNARY_ADDER), sum(widths) + ncols + 10, ncols, *widths))
            emit((t0, t1))
            for row, w in zip(rows, widths):
                emit(row[:w])
            emit(out)

        # loop registers, restarting from the preload after `last`
        pre = self.preload % (1 << aw)
        for init in (0, 1) if pre else (0,):
            sel = [c for c in range(ncols) if ((pre >> c) & 1) == init]
            self._reg_layer(1, init, rst, [w for c in sel for w in (out[c], loop[c])])

    # Driver ------------------------------------------------------------------
    def run(self) -> int:
        pending, depth = False, 0
        if self.gates is not None:
            self._absorb()
            pending = True
        phases = 2 if (self.accumulate or self.acc_kind == 1) else 1
        for phase in range(phases):
            if phase == 1:
                goal_cbit = -1 if self.acc_kind == 1 else (1 << self.np) - 1
                self.goal = [
                    2 if goal_cbit < 0 else self._goal_for(c, goal_cbit) for c in range(self.np + 1)
                ]
            for _ in range(_MAX_STAGES):
                if self._reached():
                    break
                depth = self._flush(pending, depth)
                self._stage()
                pending = True
            if phase == 0:
                self._constants()
        self._flush(pending, depth)
        if not self.accumulate:
            self._final_adder()
        else:
            self._accumulator()
        self._result()
        return self.layers + int(self.accumulate)

    def _goal_for(self, col: int, cbit: int) -> int:
        base = (5 if col <= 1 else 4) if self.versal else (5 if col == 0 else 3)
        return max(2, base - ((cbit >> col) & 1))


def schedule_dotp(
    family: str,
    simd: int,
    ww: int,
    aw: int,
    sw: bool,
    sa: bool,
    accu_width: int,
    *,
    booth: bool | None = None,
    comb_depth: int = 0,
    accumulate: bool = True,
    enable: bool = True,
    acc_kind: int = 0,
    preload: int | None = 0,
    compat_sv: bool = False,
) -> DotpSchedule:
    """Computes the compressor schedule of a dot product of `simd` products.

    Args:
        family: device family, a key of compressor_sched.FAMILIES.
        simd: products per beat.
        ww, aw: weight and activation widths.
        sw, sa: signed weights and activations.
        accu_width: result (accumulator) width.
        booth: radix-4 Booth; None selects by `booth_selected`.
        comb_depth: compression stages between register layers, 0 for none.
        accumulate: accumulate the beats of a dot product (until `last`).
        enable: gate the registers by `en`.
        acc_kind: 0 fused accumulator adder, 1 split (two rows, then a binary
            adder in the loop).
        preload: accumulator restart value; None folds the per-beat sign
            correction into the heap instead (as the SV producer, also without
            accumulation).
        compat_sv: reproduce FinnLib's SV producer (validation only).
    """
    if family not in FAMILIES:
        raise ValueError(f"schedule_dotp: unknown family '{family}'")
    if acc_kind not in (0, 1):
        raise ValueError(f"schedule_dotp: acc_kind {acc_kind} not supported")
    if preload is not None and not accumulate:
        raise ValueError("schedule_dotp: a preload needs the accumulator")
    if booth is None:
        booth = booth_selected(ww, aw, sw, sa)
    np_ = accu_width
    if booth:
        ncols = booth_columns(ww, aw, sw, sa)
        h_in = [simd * booth_height(c, ww, aw, sw, sa) for c in range(ncols)]
        gates = None
    else:
        na, nb, s_a, s_b = (aw, ww, sa, sw) if aw > ww else (ww, aw, sw, sa)
        ncols = mcm_columns(na, nb, s_a, s_b)
        h_in = [simd * mcm_height(c, na, nb, s_a, s_b) for c in range(ncols)]
        gates, idx = [], 0
        for c in range(ncols):
            gates.append([mcm_gate(idx + r, na, nb, s_a, s_b) for r in range(h_in[c] // simd)])
            idx += h_in[c] // simd
    cbit = (simd * correction(ww, aw, sw, sa, booth)) % (1 << np_) if preload is None else 0
    p = _DotpProducer(
        family,
        h_in,
        cbit,
        np_,
        gates,
        comb_depth,
        accumulate,
        enable,
        acc_kind,
        preload or 0,
        compat_sv,
    )
    stages = p.run()
    return DotpSchedule(
        tuple(p.sched),
        p.next_idx,
        np_,
        p.input_width,
        p.comp_width,
        stages,
        accumulate,
        enable,
        p.rst_sig,
        p.en_neg_sig,
        booth,
    )

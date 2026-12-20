# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Specification, bank mapping and capacity of the RTL input_gen of the kernel
library with parallel taps (``shape/input_gen``).

A specification describes a stream reordering: the input delivers ``i``
consecutive atoms per beat, ``fm`` atoms per frame; the output follows the
loop nest ``seq`` = [(N, C), ...] (outermost first, base address
sum C*idx) with the parallel taps ``par`` = [(M, K), ...] (tap offsets
sum K*j). With more than one tap or input atom per beat, input_gen keeps the
atoms in NB banks. This module finds a bank mapping that is conflict-free on
both sides, the per-bank row phase the RTL tabulates, and the stall-free
capacity, and returns them as the RTL generics.
"""

import itertools
import math
import numpy as np
from collections.abc import Iterator
from dataclasses import dataclass

from finn.util.input_gen import input_gen_buffer_depth
from finn.util.resource_models import resolve_memory_style

DIGITS = ("r", "ml", "qr", "hs")  # PHASE bits 0..3 of the RTL


@dataclass(frozen=True)
class Spec:
    """A reordering of ``fm`` atoms per frame, ``i`` atoms per input beat."""

    fm: int
    i: int
    seq: tuple[tuple[int, int], ...]
    par: tuple[tuple[int, int], ...] = ()

    @property
    def b(self) -> int:
        """Taps per output beat."""
        return math.prod(m for m, _ in self.par) if self.par else 1

    def offsets(self) -> np.ndarray:
        """Tap offsets, tap index in mixed radix of the parallel dims (outer first)."""
        if not self.par:
            return np.zeros(1, dtype=np.int64)
        idx = np.indices([m for m, _ in self.par]).reshape(len(self.par), -1)
        return np.asarray(sum(k * j for (_, k), j in zip(self.par, idx)), dtype=np.int64)

    def bases(self, frames: int = 1) -> np.ndarray:
        """Base address of every output beat over ``frames`` frames."""
        idx = np.indices([n for n, _ in self.seq]).reshape(len(self.seq), -1)
        b = np.asarray(sum(c * j for (_, c), j in zip(self.seq, idx)), dtype=np.int64)
        return (b[None, :] + self.fm * np.arange(frames)[:, None]).ravel()

    def reads(self, frames: int = 1) -> np.ndarray:
        """Atom addresses per output beat: array [beats, taps]."""
        return self.bases(frames)[:, None] + self.offsets()[None, :]


def inner_shuffle_spec(r: int, j: int, s: int) -> Spec:
    """InnerShuffle (R, J) -> (J, R) on element atoms, S elements per beat in and out."""
    if r % s != 0:
        raise ValueError(f"S = {s} does not divide R = {r}")
    return Spec(r * j, s, ((j, 1), (r // s, s * j)), ((s, j),))


def lanes_spec(
    h: int, w: int, cf: int, kh: int, kw: int, sh: int, sw: int, dh: int, dw: int, lanes: int
) -> Spec:
    """Depthwise pixel lanes on word atoms: per output row and group of
    ``lanes`` output columns, the channel folds and kernel taps, one tap of
    every lane per beat."""
    oh, ow = (h - (kh - 1) * dh - 1) // sh + 1, (w - (kw - 1) * dw - 1) // sw + 1
    if ow % lanes != 0:
        raise ValueError(f"{lanes} lanes do not divide the output width {ow}")
    seq = (
        (oh, sh * w * cf),
        (ow // lanes, lanes * sw * cf),
        (cf, 1),
        (kh, dh * w * cf),
        (kw, dw * cf),
    )
    return Spec(h * w * cf, 1, seq, ((lanes, sw * cf),))


@dataclass(frozen=True)
class BankMap:
    """bank(a) = (floor(a/K) + SKEW*(floor(a/(K*NB*Q)) mod G)) mod NB,
    row(a) = floor(a/(K*NB))*K + a mod K, as in the RTL; ``g`` 0 means NB."""

    nb: int
    k: int = 1
    skew: int = 0
    q: int = 1
    g: int = 0

    @property
    def gm(self) -> int:
        return self.g or self.nb

    @property
    def period(self) -> int:
        """Period of the bank pattern and of the row offsets in atoms."""
        return self.k * self.nb * self.q * (self.gm if self.skew else 1)

    def bank(self, a: np.ndarray) -> np.ndarray:
        a = np.asarray(a)
        return (a // self.k + self.skew * ((a // (self.k * self.nb * self.q)) % self.gm)) % self.nb

    def row(self, a: np.ndarray) -> np.ndarray:
        a = np.asarray(a)
        return (a // (self.k * self.nb)) * self.k + a % self.k

    def digits(self, a: np.ndarray) -> dict[str, np.ndarray]:
        """The digits (r, ml, qr, hs) of the RTL's mixed-radix pointers."""
        a = np.asarray(a)
        row = a // (self.k * self.nb)
        return {
            "r": a % self.k,
            "ml": (a // self.k) % self.nb,
            "qr": row % self.q,
            "hs": (row // self.q) % self.gm,
        }

    def radix(self, digit: str) -> int:
        return {"r": self.k, "ml": self.nb, "qr": self.q, "hs": self.gm}[digit]


def full_period_frames(spec: Spec, bm: BankMap) -> int:
    """Frames after which the read and write patterns repeat relative to the
    mapping, plus one for the reads across a frame boundary."""
    return bm.period // math.gcd(bm.period, spec.fm) + 1


def conflict(spec: Spec, bm: BankMap, frames: int) -> str | None:
    """None if the mapping is conflict-free over ``frames`` frames, else the reason."""
    rd = spec.reads(frames)
    if _row_has_duplicate(rd).any():
        return "overlap"  # the same atom twice in one beat, no mapping helps
    hit = _row_has_duplicate(bm.bank(rd))
    if hit.any():
        return f"read conflict at beat {int(np.argmax(hit))}"
    if spec.i > 1:
        w = np.arange(spec.fm * frames // spec.i)[:, None] * spec.i + np.arange(spec.i)[None, :]
        if _row_has_duplicate(bm.bank(w)).any():
            return "write conflict"
    return None


def _row_has_duplicate(a: np.ndarray) -> np.ndarray:
    """Per row of ``a``, whether any value occurs twice."""
    if a.shape[1] < 2:
        return np.zeros(a.shape[0], dtype=bool)
    return np.asarray((np.diff(np.sort(a, axis=1), axis=1) == 0).any(axis=1))


def constant_delta(spec: Spec, bm: BankMap, frames: int) -> bool:
    """Whether every tap lies at a constant bank offset from tap 0, which the
    output rotation of the RTL relies on."""
    bk = bm.bank(spec.reads(frames))
    delta = (bk - bk[:, :1]) % bm.nb
    return bool((delta == delta[0]).all())


def candidates(spec: Spec) -> Iterator[BankMap]:
    """Mappings in order of preference: fewest banks, then widest K, then
    without skew, then skew with the smallest modulus G."""
    b, i = spec.b, spec.i
    kset = {1}
    if i == 1:
        for _, k in spec.par:
            kset |= {d for d in range(1, k + 1) if k % d == 0}
    for nb in range(max(b, i), 2 * max(b, i) + 1):
        if i > 1 and nb % i:
            continue
        for k in sorted(kset, reverse=True):
            yield BankMap(nb, k, 0, 1, nb)
            qs = {1} | {max(1, math.lcm(kp, k * nb) // (k * nb)) for _, kp in spec.par}
            for q in sorted(qs):
                for g in sorted(d for d in range(2, nb + 1) if nb % d == 0):
                    yield BankMap(nb, k, 1, q, g)


def valid(spec: Spec, bm: BankMap) -> bool:
    """Conflict-free with constant tap offsets over the full period."""
    frames = full_period_frames(spec, bm)
    return conflict(spec, bm, frames) is None and constant_delta(spec, bm, frames)


def search(spec: Spec) -> BankMap | None:
    """Among the valid candidates with the fewest banks, the one whose phase
    table needs the fewest index bits (earliest candidate on ties), or None."""
    best: tuple[int, BankMap] | None = None
    for bm in candidates(spec):
        if best is not None and bm.nb > best[1].nb:
            break
        if conflict(spec, bm, 1) == "overlap":
            return None  # the same atom twice in one beat, no mapping helps
        if valid(spec, bm):
            mask = phase_mask(spec, bm)
            if mask is not None and (best is None or phase_bits(bm, mask) < best[0]):
                best = (phase_bits(bm, mask), bm)
    return None if best is None else best[1]


def phase_table(spec: Spec, bm: BankMap, mask: int) -> dict[tuple[int, ...], dict[int, int]]:
    """ROW_OFS as the RTL elaborates it: per phase (the digits selected by
    ``mask``, the others zero), the row offset of each bank's tap."""
    sel = [d for n, d in enumerate(DIGITS) if mask >> n & 1]
    table = {}
    for vals in itertools.product(*[range(bm.radix(d)) for d in sel]):
        dg = dict.fromkeys(DIGITS, 0) | dict(zip(sel, vals))
        a = ((dg["hs"] * bm.q + dg["qr"]) * bm.nb + dg["ml"]) * bm.k + dg["r"]
        table[vals] = {
            int(bm.bank(a + o)): int(bm.row(a + o) - bm.row(a)) for o in spec.offsets().tolist()
        }
    return table


def _phase_lookup(
    spec: Spec, bm: BankMap, mask: int, frames: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per beat and tap: the row offset the phase table gives (None as
    INT64 minimum), the actual row offset, and the row of the beat's base."""
    sel = [d for n, d in enumerate(DIGITS) if mask >> n & 1]
    table = phase_table(spec, bm, mask)
    radices = [bm.radix(d) for d in sel]
    missing = np.iinfo(np.int64).min
    flat = np.full((max(1, math.prod(radices)), bm.nb), missing, dtype=np.int64)
    for vals, row in table.items():
        idx = int(np.ravel_multi_index(vals, radices)) if sel else 0
        for bank, ofs in row.items():
            flat[idx, bank] = ofs
    base = spec.bases(frames)
    dg = bm.digits(base)
    idx = np.ravel_multi_index([dg[d] for d in sel], radices) if sel else np.zeros_like(base)
    rd = base[:, None] + spec.offsets()[None, :]
    given = flat[np.asarray(idx)[:, None], bm.bank(rd)]
    return given, bm.row(rd) - bm.row(base)[:, None], bm.row(base)


def phase_ok(spec: Spec, bm: BankMap, mask: int, frames: int) -> bool:
    """Whether the phase table gives the row of every tap of every beat."""
    given, actual, _ = _phase_lookup(spec, bm, mask, frames)
    return bool((given == actual).all())


def phase_bits(bm: BankMap, mask: int) -> int:
    """Index bits of the phase table for PHASE ``mask``."""
    return sum(
        max(1, math.ceil(math.log2(bm.radix(d)))) for n, d in enumerate(DIGITS) if mask >> n & 1
    )


def phase_mask(spec: Spec, bm: BankMap) -> int | None:
    """The PHASE with the fewest table index bits that determines the rows."""
    frames = full_period_frames(spec, bm)
    for mask in sorted(range(16), key=lambda m: (phase_bits(bm, m), m)):
        if phase_ok(spec, bm, mask, frames):
            return mask
    return None


def row_or_ok(spec: Spec, bm: BankMap, mask: int) -> bool:
    """Whether the row offsets never share a bit with the row of the read
    pointer, so that the RTL may OR them instead of adding."""
    given, _, row = _phase_lookup(spec, bm, mask, full_period_frames(spec, bm))
    used = given != np.iinfo(np.int64).min
    return bool(((given >= 0) & ((given & row[:, None]) == 0) | ~used).all())


def r_flags(fm: int, dims: list[int], coefs: list[int]) -> list[bool]:
    """The free-pointer responsibility per level, as INIT_R_FLAG in the RTL."""
    d = len(dims)
    w = [fm] + list(coefs)
    fw_if_r = [0] * (d + 1)
    for n in range(d - 1, -1, -1):
        fw = (dims[n] - 1) * coefs[n] + fw_if_r[n + 1]
        fw_if_r[n] = fw if coefs[n] > 0 and fw <= w[n] else 0
    r = [True]
    for n in range(d):
        r.append(r[-1] and coefs[n] > 0 and (dims[n] - 1) * coefs[n] + fw_if_r[n + 1] <= w[n])
    return r


def _free_after(spec: Spec, frames: int) -> np.ndarray:
    """Free pointer after each beat: the base of the next unit of the
    deepest level responsible for the free pointer."""
    dims = [n for n, _ in spec.seq]
    coefs = [c for _, c in spec.seq]
    r = r_flags(spec.fm, dims, coefs)
    q = max(n for n in range(len(dims) + 1) if r[n])
    idx = np.indices(dims).reshape(len(dims), -1)
    base = sum(coefs[n] * idx[n] for n in range(q)) if q else np.zeros(idx.shape[1], dtype=np.int64)
    base = (np.asarray(base)[None, :] + spec.fm * np.arange(frames)[:, None]).ravel()
    return np.append(base[1:], spec.fm * frames)


def schedule_rw(
    spec: Spec, cap: int, frames: int, lat: int, fp_delay: int
) -> tuple[np.ndarray, np.ndarray]:
    """Read issue cycles of the banked input_gen with input always valid and
    output always ready: a read issues once its last atom has been written
    ``lat`` cycles before; an input beat is written while the atoms held,
    freed ``fp_delay`` cycles after their last read issued, plus the beat
    fit ``cap``. Returns the read issue cycles and the input write cycles."""
    need = spec.reads(frames).max(axis=1)
    fpa = _free_after(spec, frames)
    nwords = spec.fm * frames // spec.i
    tau = np.zeros(len(need), dtype=np.int64)
    wtime = np.full(nwords, -1, dtype=np.int64)
    fp_hist = [0]
    fp = w = k = t = 0
    while k < len(need) or w < nwords:
        if k < len(need):
            wn = int(need[k]) // spec.i
            if wn < w and wtime[wn] <= t - lat:
                tau[k] = t
                fp = int(fpa[k])
                k += 1
        fpd = fp_hist[max(0, len(fp_hist) - fp_delay)] if fp_delay else fp
        fp_hist.append(fp)
        if w < nwords and w <= t and (w + 1) * spec.i - fpd <= cap:
            wtime[w] = t
            w += 1
        t += 1
        if t > 100 * (len(need) + nwords) + 1000:
            raise RuntimeError("input_gen schedule deadlocks")
    return tau, wtime


def schedule(spec: Spec, cap: int, frames: int, lat: int, fp_delay: int) -> np.ndarray:
    """The read issue cycles of ``schedule_rw``."""
    return schedule_rw(spec, cap, frames, lat, fp_delay)[0]


def _fp_history(
    spec: Spec, tau: np.ndarray, frames: int, fp_delay: int, horizon: int
) -> np.ndarray:
    """Free pointer seen by the write side at each cycle below ``horizon``:
    the one after the reads issued ``fp_delay`` cycles before (nondecreasing)."""
    fpa = _free_after(spec, frames)
    last = np.searchsorted(tau, np.arange(horizon) - fp_delay, side="right") - 1
    return np.where(last >= 0, fpa[np.maximum(last, 0)], 0)


def stall_free_cap(spec: Spec, addr_reg: bool = False, frames: int = 4) -> int:
    """Smallest capacity in atoms whose read schedule equals the unbounded one.

    The banked RTL reads with the issue (one cycle later with the registered
    bank addresses of ADDR_REG) and frees the atoms then, which admits the
    next write a cycle later; writes are visible to the issue a cycle after
    they happen.

    Closed form of ``schedule_rw``: unbounded, word w is written in cycle w
    and read k issues at max(tau[k-1] + 1, need[k] // I + lat). A capacity
    keeps this schedule iff the writes it delays under the resulting free
    pointer history still precede the reads that need them.
    """
    lat, fp_delay = 1, 1 + int(addr_reg)
    wn = spec.reads(frames).max(axis=1) // spec.i
    nwords = spec.fm * frames // spec.i
    k = np.arange(len(wn))
    tau = np.maximum.accumulate(wn + lat - k) + k
    tau = tau - min(0, int(tau[0]))
    horizon = int(max(tau[-1], nwords)) + fp_delay + 2
    fpd = _fp_history(spec, tau, frames, fp_delay, horizon)
    w = np.arange(nwords)

    def ok(cap: int) -> bool:
        lim = (w + 1) * spec.i - cap
        if lim[-1] > fpd[-1]:
            return False
        t_w = np.maximum(np.searchsorted(fpd, lim, side="left"), w)
        wt = np.maximum.accumulate(t_w - w) + w
        return bool(np.all(wt[wn] <= tau - lat))

    hi = max(1, spec.i)
    while not ok(hi):
        hi *= 2
    lo = max(1, hi // 2)
    while lo < hi:
        mid = (lo + hi) // 2
        if ok(mid):
            hi = mid
        else:
            lo = mid + 1
    return hi


def generics(spec: Spec, addr_reg: bool | None = None) -> dict[str, int]:
    """RTL generics of the banked input_gen for ``spec``: the bank mapping
    (NB, K, SKEW, Q, G), PHASE, ROW_OR, ADDR_REG and the capacity CAP.

    ``addr_reg`` defaults to registering the bank addresses once a bank is
    deep enough for block RAM.
    """
    if spec.b == 1 and spec.i == 1:
        raise ValueError("a single tap and input atom need no banks (B = I = 1)")
    bm = search(spec)
    if bm is None:
        raise ValueError(f"no conflict-free bank mapping for {spec}")
    mask = phase_mask(spec, bm)
    if mask is None:
        raise ValueError(f"no phase determines the bank rows of {spec} under {bm}")
    if addr_reg is None:
        addr_reg = stall_free_cap(spec, False) // bm.nb > 64
    return {
        "NB": bm.nb,
        "K": bm.k,
        "SKEW": bm.skew,
        "Q": bm.q,
        "G": bm.gm,
        "PHASE": mask,
        "ROW_OR": int(row_or_ok(spec, bm, mask)),
        "ADDR_REG": int(addr_reg),
        "CAP": stall_free_cap(spec, addr_reg),
    }


def input_gen_memories(spec: Spec, width: int) -> list[tuple[int, int, str]]:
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

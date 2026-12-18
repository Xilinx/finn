# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Compressor schedules of the multi-input adder ``add_multi_comp`` and their cache.

``schedule_add()`` computes the schedule of a multi-input adder word for word
as ``compute_schedule_add()`` in the kernel library's ``arith/schedule_core`` does
at elaboration time. ``add_multi_comp.vhdl`` passes that schedule to the SV
netlist builder ``compressor`` (``compress_core.sv``) as the generics
SCHEDULE0..5 (the words packed 32 bits each, word 0 in the LSBs),
SCHEDULE_LEN, SIG_POOL_SIZE and, bounded by the requested DEPTH, PIPE_DEPTH
(from ``stages``).

The N addends of W bits form a bit heap that greedy stages reduce column by
column. Each column is a stack: counters take bits from its top, and the
outputs of a stage go on top of the bits it left alone, which thus sink and
may pass several stages untouched. An atom cascade fills at most one
carry-chain slice. A final ternary (7-series) or quaternary (Versal) adder
sums the remaining rows.

Schedule words: an entry opens with a negative tag word -(TAG+1) (TAG from
``compressor_pkg::tag_e``) followed by its total length in words and the
payload; other words are signal ids (0 is constant 0, 1..N*W the input bits
column-major, then fresh ids in order of allocation), widths and placements.

A schedule is keyed by (family, n, arg_width, signed). The family, a key of
FAMILIES, fixes the primitives and the LUTs per carry-chain slice; its index
in FAMILIES is the FAMILY generic of ``add_multi_comp``.

``schedule_bounds()`` returns the sizes of the working buffers the VHDL
producer pre-allocates; ``schedule_add()`` asserts them.

Cache
-----
Computing a schedule at elaboration time is slow in Vivado synthesis, so
``write_cache()`` writes the schedules of a design ahead of time. The CACHE
generic of ``add_multi_comp`` names the index file, which dispatches to one
hex file per schedule beside it; a key missing from the index is computed.
FINN writes the cache in every build, so writer and reader come from the same
checkout and there is no schedule versioning. Lines end in LF, fields are
separated by single spaces (no tabs, CR-1290738):

    line 1          "CSW128 1"  (magic and format revision)
    line 2          K, the number of schedules
    lines 3..K+2    one line per schedule:
                    family n arg_width signed words pool stages lines len name

``signed`` is 0 or 1, ``words`` the schedule length, ``pool`` its
sig_pool_size, ``stages`` its stage-boundary entries, ``lines`` the line
count of its schedule file and ``len`` the length of the file name ``name``,
which Vivado synthesis needs to read the name (CR-1290712, CR-1290744). Keys
are unique. All integers are non-negative (CR-1290740).

A schedule file holds the words as 32-bit two's complement, 8 hex digits each
and 128 to a line, the first word leftmost; the last line is zero-padded. It
is named ``<family>_<n>_<arg_width>_<signed>.w128.hex``, unique per key.

The module is self-contained (standard library only), as in FinnLib
(``rtl/arith/compressor_sched.py``), whose schedules it reproduces.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "FAMILIES",
    "Schedule",
    "Bounds",
    "schedule_add",
    "schedule_bounds",
    "cache_file_name",
    "write_cache",
    "read_cache",
    "cache_files",
]

# Targets (compress_core TARGET), selecting the carry-chain primitives
_SEVEN_SERIES = 0  # LUT6_2 + MUXCY/XORCY, 7-series and UltraScale(+)
_VERSAL = 1  # LUT6CY

# Device families in the order of their FAMILY codes: (target, LUTs per slice)
FAMILIES = {
    "7series": (_SEVEN_SERIES, 4),  # CARRY4
    "versal": (_VERSAL, 8),  # LOOKAHEAD8
    "ultrascale": (_SEVEN_SERIES, 8),  # CARRY8, UltraScale and UltraScale+
}

# Cache format
_MAGIC = "CSW128 1"
_LINE = 128  # words per line of a schedule file

# Tags (compressor_pkg::tag_e)
_TAG_ATOM2 = 0
_TAG_ATOM14 = 1
_TAG_ATOM222 = 2
_TAG_ATOM06 = 3
_TAG_TEN_SIX = 7
_TAG_COMP25 = 10
_TAG_COMP63 = 11
_TAG_FA = 12
_TAG_RESULT = 14
_TAG_RIPPLE_SUM = 15
_TAG_DUAL_RAIL_RIPPLE_SUM = 16
_TAG_CONST = 17
_TAG_TERNARY_ADDER = 21
_TAG_QUATERNARY_ADDER = 24
_TAG_STAGE_BOUNDARY = 37

_MAX_ATOMS = 8  # LUTs of the largest slice
_MAX_CASCADE_LENGTH = 4  # width bound of the ripple-sum counters


@dataclass(frozen=True)
class _Counter:
    """A fixed-shape counter: bits taken and produced per column, LSB first."""

    tag: int
    in_shape: tuple[int, ...]
    out_shape: tuple[int, ...]
    cost2: int  # twice the LUT cost

    @property
    def sin(self) -> int:
        return sum(self.in_shape)

    @property
    def sout(self) -> int:
        return sum(self.out_shape)


_TEN_SIX = _Counter(_TAG_TEN_SIX, (10,), (2, 4), 6)
_FA = _Counter(_TAG_FA, (3,), (1, 1), 2)
_FIVE_TWO = _Counter(_TAG_COMP25, (5, 2), (1, 2, 1), 4)
_SIX_THREE = _Counter(_TAG_COMP63, (6,), (1, 1, 1), 6)


@dataclass(frozen=True)
class _Atom:
    """A carry-chain atom: bits taken per column; one sum output per column."""

    tag: int
    cnt: tuple[int, ...]
    slots: int  # LUTs occupied


_ATOM06 = _Atom(_TAG_ATOM06, (6, 0), 2)
_ATOM14 = _Atom(_TAG_ATOM14, (4, 1), 2)
_ATOM222 = _Atom(_TAG_ATOM222, (2, 2, 2), 2)
_ATOM2 = _Atom(_TAG_ATOM2, (2,), 1)


@dataclass(frozen=True)
class Schedule:
    """A compressor schedule with its key and the metadata of `schedule_result_t`."""

    family: str
    n: int
    arg_width: int
    signed: bool
    words: tuple[int, ...]
    sig_pool_size: int  # signal ids used, including the constant-0 id 0
    stages: int  # number of TAG_STAGE_BOUNDARY entries

    @property
    def key(self) -> tuple[str, int, int, bool]:
        return self.family, self.n, self.arg_width, self.signed

    @property
    def len(self) -> int:
        return len(self.words)


@dataclass(frozen=True)
class Bounds:
    """Sizes of the working buffers the VHDL producer pre-allocates."""

    columns: int  # column heights: the result columns and two empty ones above
    col_cap: tuple[int, ...]  # bits per result column
    stages: int  # compression stages
    sched: int  # schedule words
    slices: int  # slice fill levels, including one probed past the last

    @property
    def pool(self) -> int:
        """Bits of all columns, each in its own region."""
        return sum(self.col_cap)


def schedule_bounds(family: str, n: int, arg_width: int) -> Bounds:
    """Bounds the buffers of the schedule of `n` addends of `arg_width` bits.

    Mirrors the sizing in `schedule_core.vhdl`. Independent of the sign. With
    B = n*arg_width input bits and np = clog2(n) + arg_width:

    - Column c holds at most its supply S(c) = n*[c < arg_width] + ceil(S(c-1)/2),
      its inputs plus half the supply below as carries, as no counter passes
      more than half of the bits it takes from a column to the next. Plus one
      constant bit and one spare: S(c) + 2.
    - Counters compress at least 3:2, so each stage shrinks the column heights,
      at most 2n, to two thirds: stages <= steps of h <- ceil(2h/3) from 2n to 3,
      plus one.
    - Every counter removes at least one live bit with at most 10 words (a
      1-bit ripple sum: 3 bits to 2), <= 10*B. Stage boundaries take 5 words
      plus 2 per live bit, with live bits <= (2/3)^k*B + 6*np after stage k,
      <= 5*stages + 6*B + 12*np*stages. Constants, the final adder and the
      result take <= 9*np + 15.
    - Every LUT removes at least one live bit, so at most B LUTs are placed.
      First fit leaves at most one slice half empty: <= 2*B/slice_luts + 1
      slices, plus the one probed past the last.
    """
    slice_luts = FAMILIES[family][1]
    np_ = _clog2(n) + arg_width
    cap: list[int] = []
    carry = 0
    for c in range(np_):
        supply = (n if c < arg_width else 0) + carry
        cap.append(supply + 2)
        carry = (supply + 1) // 2
    stages, h = 1, 2 * n
    while h > 3:
        h = (2 * h + 2) // 3
        stages += 1
    bits = n * arg_width
    sched = 16 * bits + stages * (5 + 12 * np_) + 9 * np_ + 15
    return Bounds(np_ + 2, tuple(cap), stages, sched, 2 * bits // slice_luts + 2)


def _clog2(n: int) -> int:
    return (n - 1).bit_length()


def _tag_word(tag: int) -> int:
    return -(tag + 1)


def _beats(k: tuple[int, int, int], b: tuple[int, int, int]) -> bool:
    """Ranks (sin, sout, cost2): higher reduction per cost, then higher ratio sin/sout."""
    dk, db = (k[0] - k[1]) * b[2], (b[0] - b[1]) * k[2]
    return dk > db or (dk == db and k[0] * b[1] > b[0] * k[1])


class _Producer:
    """One schedule computation (VHDL `compute_schedule_add`)."""

    def __init__(self, n: int, w: int, signed: bool, target: int, slice_luts: int) -> None:
        self.np = np_ = _clog2(n) + w
        self.slice_luts = slice_luts
        # atom slots per cascade (one carry-chain slice) and end-of-stage merge
        # order; compressor_dotp's SV compatibility mode overrides both
        self.cascade_slots = slice_luts
        self.outputs_below = False
        self.versal = target == _VERSAL
        self.atoms = (_ATOM14, _ATOM222, _ATOM2) if self.versal else (_ATOM06, _ATOM14, _ATOM2)

        # Baugh-Wooley constant, folded into the column goals and the final adder
        self.cbit = (-n << (w - 1)) % (1 << np_) if signed else 0
        self.goal = [self._adj_goal(c) for c in range(np_ + 1)]

        # Columns are stacks (top = end).  One spare empty column above the MSB
        # spares bounds checks of counters reaching past it.
        self.pool: list[list[int]] = [[] for _ in range(np_ + 1)]
        self.hmax = [0] * np_
        self.next_idx = 1  # sig 0 is constant 0
        self.slices: list[int] = []  # LUTs used per slice
        self.sched: list[int] = []

        for c in range(w):
            self.pool[c] = list(range(self.next_idx, self.next_idx + n))
            self.next_idx += n
        self._track_heights()

    def _adj_goal(self, col: int) -> int:
        """Column height the final adder accepts, one less with a constant bit."""
        if self.versal:
            base = 5 if col <= 1 else 4
        else:
            base = 5 if col == 0 else 3
        return max(2, base - ((self.cbit >> col) & 1))

    def _sig(self) -> int:
        self.next_idx += 1
        return self.next_idx - 1

    def _track_heights(self) -> None:
        self.hmax = [max(m, len(p)) for m, p in zip(self.hmax, self.pool)]

    def _place(self, need: int) -> tuple[int, int]:
        """First-fit `need` LUTs into a slice: (slice, first BEL)."""
        luts, cap = self.slices, self.slice_luts
        sx = next((i for i, used in enumerate(luts) if used + need <= cap), len(luts))
        if sx == len(luts):
            luts.append(0)
        bel = luts[sx]
        luts[sx] += need
        return sx, bel

    def _reached(self) -> bool:
        return all(len(self.pool[c]) <= self.goal[c] for c in range(self.np))

    # Compression stage --------------------------------------------------------
    def _fits(self, new: list[list[int]], col: int, height: int) -> bool:
        """Whether an atom may take `height` bits from column `col` (VHDL `fitsc`)."""
        if not 0 <= col < self.np:
            return False
        h = len(self.pool[col])
        return height <= h and h + len(new[col]) - height + 1 - self.goal[col] >= -1

    def _fixed_fits(self, new: list[list[int]], anchor: int, ctr: _Counter) -> bool:
        for i, take in enumerate(ctr.in_shape):
            c = anchor + i
            h = len(self.pool[c])
            if take > h or h + len(new[c]) - take + ctr.out_shape[i] < self.goal[c] - 1:
                return False
        return True

    def _build_cascade(self, new: list[list[int]], anchor: int) -> list[tuple[_Atom, int]]:
        """Chains atoms upward from `anchor`, largest first: [(atom, column offset)]."""
        casc: list[tuple[_Atom, int]] = []
        slot = ofs = 0
        while True:
            for atom in self.atoms:
                if slot + atom.slots > self.cascade_slots:
                    continue
                # The first atom also takes the carry-in from the anchor column.
                need = (atom.cnt[0] + (slot == 0),) + atom.cnt[1:]
                if atom is _ATOM06:
                    need = need[:1]
                if all(self._fits(new, anchor + ofs + i, h) for i, h in enumerate(need)):
                    casc.append((atom, ofs))
                    slot += atom.slots
                    ofs += len(atom.cnt)
                    break
            else:
                return casc

    def _ripple_width(self, new: list[list[int]], anchor: int) -> int:
        h, goal = len(self.pool[anchor]), self.goal[anchor]
        w = min((h - 1) // 2, (h + len(new[anchor]) + 1) // 2 - goal + 1)
        return min(w, _MAX_CASCADE_LENGTH)

    def _dualrail_width(self, new: list[list[int]], anchor: int) -> int:
        h, goal = len(self.pool[anchor]), self.goal[anchor]
        h1 = len(self.pool[anchor + 1])
        if h < 5 or h1 < 2:
            return 0
        return min(
            (h - 1) // 4,
            (h + len(new[anchor]) - goal + 1) // 4,
            h1 - 1,
            _MAX_CASCADE_LENGTH,
        )

    def _push(self, new: list[list[int]], col: int) -> int:
        """Allocates an output signal into column `col`, dropped past the MSB."""
        sig = self._sig()
        if col < self.np:
            new[col].append(sig)
        return sig

    def _stage(self) -> None:
        """One compression stage: greedy column sweep, then merge."""
        pool, emit = self.pool, self.sched.extend
        new: list[list[int]] = [[] for _ in range(self.np + 1)]
        stage_ncols = max((c + 1 for c in range(self.np) if pool[c]), default=0)

        for anchor in range(self.np):
            col = pool[anchor]
            while len(col) >= 3 and len(col) + len(new[anchor]) > self.goal[anchor]:
                # Candidates (sin, sout, cost2, kind) in the VHDL order: the
                # first of equally ranked ones wins.
                rw = self._ripple_width(new, anchor)
                drw = self._dualrail_width(new, anchor)
                casc = self._build_cascade(new, anchor)
                cands: list[tuple[int, int, int, object]] = []
                for ctr in (_TEN_SIX, _FA) if self.versal else (_FA,):
                    if self._fixed_fits(new, anchor, ctr):
                        cands.append((ctr.sin, ctr.sout, ctr.cost2, ctr))
                if self.versal and rw > 0:
                    cands.append((2 * rw + 1, rw + 1, 2 * rw, "ripple"))
                if self.versal and drw > 0:
                    cands.append((5 * drw + 2, 2 * drw + 2, 4 * drw, "dualrail"))
                for ctr in (_FIVE_TWO, _SIX_THREE):
                    if self._fixed_fits(new, anchor, ctr):
                        cands.append((ctr.sin, ctr.sout, ctr.cost2, ctr))
                if casc and (not self.versal or stage_ncols - anchor >= 4):
                    sin = 1 + sum(sum(a.cnt) for a, _ in casc)
                    sout = 1 + sum(len(a.cnt) for a, _ in casc)
                    cands.append((sin, sout, sum(2 * a.slots for a, _ in casc), "cascade"))
                if not cands:
                    break
                best = cands[0]
                for k in cands[1:]:
                    if _beats(k[:3], best[:3]):
                        best = k
                kind = best[3]

                if kind == "ripple":
                    ins = [col.pop() for _ in range(2 * rw + 1)]
                    cout = self._push(new, anchor)
                    sums = [self._push(new, anchor + 1) for _ in range(rw)]
                    emit((_tag_word(_TAG_RIPPLE_SUM), 7 + 3 * rw, rw, *ins, cout, *sums))
                    emit(self._place(rw))
                elif kind == "dualrail":
                    lo = [col.pop() for _ in range(4 * drw + 1)]
                    hi = [pool[anchor + 1].pop() for _ in range(drw + 1)]
                    cout = self._push(new, anchor)
                    top = [self._push(new, anchor + 1) for _ in range(drw + 1)]
                    btm = [self._push(new, anchor + 2) for _ in range(drw)]
                    emit((_tag_word(_TAG_DUAL_RAIL_RIPPLE_SUM), 11 + 7 * drw, drw))
                    emit((lo[0], hi[0], *lo[1:], *hi[1:], cout, *top, *btm))
                    emit(self._place(drw))
                    emit(self._place(drw))
                elif kind == "cascade":
                    self._emit_cascade(new, anchor, casc)
                else:
                    assert isinstance(kind, _Counter)
                    ins = [
                        pool[anchor + i].pop()
                        for i, h in enumerate(kind.in_shape)
                        for _ in range(h)
                    ]
                    outs = [
                        self._push(new, anchor + j)
                        for j, h in enumerate(kind.out_shape)
                        for _ in range(h)
                    ]
                    emit((_tag_word(kind.tag), 2 + len(ins) + len(outs), *ins, *outs))

        # End-stage merge: the outputs go on top, the leftovers sink.
        for c in range(self.np):
            pool[c] = new[c] + pool[c] if self.outputs_below else pool[c] + new[c]
        self._track_heights()

    def _emit_cascade(
        self, new: list[list[int]], anchor: int, casc: list[tuple[_Atom, int]]
    ) -> None:
        """Emits a cascade as one entry per atom, chained through the carry."""
        pool = self.pool
        carry = pool[anchor].pop()
        sx, bel = self._place(sum(a.slots for a, _ in casc))
        for k, (atom, ofs) in enumerate(casc):
            col = anchor + ofs
            ins = [pool[col + i].pop() for i, h in enumerate(atom.cnt) for _ in range(h)]
            sums = [self._push(new, col + i) for i in range(len(atom.cnt))]
            if k == len(casc) - 1:
                cout = self._push(new, col + len(atom.cnt))
            else:
                cout = self._sig()
            head = (_tag_word(atom.tag), 6 + len(ins) + len(sums), carry)
            self.sched.extend((*head, *ins, *sums, cout, sx, bel))
            bel += atom.slots
            carry = cout

    # Phases -----------------------------------------------------------------
    def _stage_boundary(self, idx: int) -> None:
        """Remaps every live bit through a fresh signal, a candidate register."""
        words = [_tag_word(_TAG_STAGE_BOUNDARY), 0, idx, 0, 0]
        for col in self.pool[: self.np]:
            for r, src in enumerate(col):
                col[r] = self._sig()
                words += (src, col[r])
        words[1] = len(words)
        words[4] = (len(words) - 5) // 2
        self.sched.extend(words)

    def _constants(self) -> None:
        for c in range(self.np):
            if (self.cbit >> c) & 1:
                sig = self._sig()
                self.sched.extend((_tag_word(_TAG_CONST), 3, sig))
                self.pool[c].append(sig)
        self._track_heights()

    def _final_adder(self) -> None:
        """Sums the remaining rows by a ternary (7-series) or quaternary (Versal) adder."""
        pool = self.pool[: self.np]
        if all(len(col) <= 1 for col in pool):
            return
        ncols = max(c + 1 for c, col in enumerate(pool) if col)
        rows = [[col[r] if len(col) > r else 0 for col in pool[:ncols]] for r in range(4)]
        if self.versal:
            t0 = pool[0][4] if len(pool[0]) > 4 else 0
            t1 = pool[1][4] if ncols > 1 and len(pool[1]) > 4 else 0
        else:
            rows = rows[:3]
            t0 = pool[0][3] if len(pool[0]) > 3 else 0
            t1 = pool[0][4] if len(pool[0]) > 4 else 0
        widths = [
            max((c + 1 for c, s in enumerate(row) if s), default=int(self.versal)) for row in rows
        ]

        out = [self._sig() for _ in range(ncols + 2)]
        for c in range(self.np):
            self.pool[c] = out[c : c + 1]

        if self.versal:
            hdr = [
                _TAG_QUATERNARY_ADDER,
                sum(widths) + ncols + 12,
                ncols,
                *widths,
                2 * max(widths),
            ]
        else:
            hdr = [_TAG_TERNARY_ADDER, sum(widths) + ncols + 10, ncols, *widths]
        hdr[0] = _tag_word(hdr[0])
        self.sched.extend((*hdr, t0, t1))
        for row, w in zip(rows, widths):
            self.sched.extend(row[:w])
        self.sched.extend(out)

    def _result(self) -> None:
        self.sched.extend((_tag_word(_TAG_RESULT), self.np + 3, self.np))
        self.sched.extend(col[0] if col else 0 for col in reversed(self.pool[: self.np]))

    def run(self) -> int:
        """Computes the schedule into `sched`, returns the number of stages."""
        # A boundary follows every stage; NUM_STAGES is patched in at the end.
        boundaries: list[int] = []
        staged = False
        while not self._reached():
            if staged:
                boundaries.append(len(self.sched))
                self._stage_boundary(len(boundaries) - 1)
            self._stage()
            staged = True
        if staged:
            boundaries.append(len(self.sched))
            self._stage_boundary(len(boundaries) - 1)
        for b in boundaries:
            self.sched[b + 3] = len(boundaries)
        self._constants()
        self._final_adder()
        self._result()
        return len(boundaries)


def schedule_add(family: str, n: int, arg_width: int, signed: bool) -> Schedule:
    """Computes the compressor schedule of a sum of `n` addends of `arg_width` bits.

    Args:
        family: device family, a key of FAMILIES.
        n: number of addends.
        arg_width: addend width in bits.
        signed: two's-complement addends (Baugh-Wooley: the caller inverts each
            addend's MSB, the schedule adds the correction constant).

    Returns:
        The schedule of the clog2(n) + arg_width bits wide sum.
    """
    if family not in FAMILIES:
        raise ValueError(f"schedule_add: unknown family '{family}'")
    if n < 1 or arg_width < 1:
        raise ValueError(f"schedule_add: n ({n}), arg_width ({arg_width}) must be positive")
    p = _Producer(n, arg_width, signed, *FAMILIES[family])
    stages = p.run()
    b = schedule_bounds(family, n, arg_width)
    assert (
        stages <= b.stages
        and len(p.sched) <= b.sched
        and len(p.slices) < b.slices
        and all(h <= cap for h, cap in zip(p.hmax, b.col_cap))
    ), f"schedule_add({family}, {n}, {arg_width}, {signed}) exceeds {b}"
    return Schedule(family, n, arg_width, signed, tuple(p.sched), p.next_idx, stages)


_KeyT = tuple[str, int, int, bool]


def cache_file_name(family: str, n: int, arg_width: int, signed: bool) -> str:
    """The name of the schedule file of a key, beside the index."""
    return f"{family}_{n}_{arg_width}_{int(signed)}.w128.hex"


def write_cache(path: str | Path, schedules: Iterable[Schedule]) -> list[Path]:
    """Writes ``schedules`` as the index ``path`` and one schedule file per key
    beside it; the first of equal keys wins.

    Returns:
        The written files, the index first.
    """
    path = Path(path)
    unique: dict[_KeyT, Schedule] = {}
    for s in schedules:
        unique.setdefault(s.key, s)
    index = [_MAGIC, str(len(unique))]
    files = [path]
    for s in unique.values():
        data = b"".join((w & 0xFFFFFFFF).to_bytes(4, "big") for w in s.words)
        data += bytes(-len(data) % (4 * _LINE))
        lines = [data[i : i + 4 * _LINE].hex().upper() for i in range(0, len(data), 4 * _LINE)]
        name = cache_file_name(*s.key)
        (path.parent / name).write_text("\n".join(lines) + "\n")
        files.append(path.parent / name)
        key = f"{s.family} {s.n} {s.arg_width} {int(s.signed)}"
        index.append(f"{key} {s.len} {s.sig_pool_size} {s.stages} {len(lines)} {len(name)} {name}")
    path.write_text("\n".join(index) + "\n")
    return files


def read_cache(path: str | Path) -> dict[_KeyT, Schedule]:
    """Reads the cache of the index ``path``: its schedules by key."""
    path = Path(path)
    lines = path.read_text().split("\n")
    if lines[0] != _MAGIC:
        raise ValueError(f"{path}: not a schedule cache index ('{lines[0]}')")
    cache: dict[_KeyT, Schedule] = {}
    for entry in lines[2 : 2 + int(lines[1])]:
        family, n, w, signed, words, pool, stages, count, size, name = entry.split(" ")
        if int(size) != len(name):
            raise ValueError(f"{path}: {entry}: file name length {size}")
        text = (path.parent / name).read_text().split()
        if len(text) != int(count):
            raise ValueError(f"{path}: {entry}: {len(text)} lines in {name}")
        data = bytes.fromhex("".join(text))
        if len(data) < 4 * int(words):
            raise ValueError(f"{path}: {entry}: {name} too short")
        vals = tuple(
            int.from_bytes(data[4 * i : 4 * i + 4], "big", signed=True) for i in range(int(words))
        )
        s = Schedule(family, int(n), int(w), signed == "1", vals, int(pool), int(stages))
        cache[s.key] = s
    return cache


def cache_files(path: str | Path) -> list[Path]:
    """The files of the cache of the index ``path``: the index, then the
    schedule files it names."""
    path = Path(path)
    lines = path.read_text().split("\n")
    if lines[0] != _MAGIC:
        raise ValueError(f"{path}: not a schedule cache index ('{lines[0]}')")
    return [path] + [path.parent / e.split(" ")[-1] for e in lines[2 : 2 + int(lines[1])]]

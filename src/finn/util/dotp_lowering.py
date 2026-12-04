# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Lowering of dot-product layers to the loop nests of ``input_gen``.

Every matrix-vector or convolution layer becomes the composition

    pad -> input_gen (read nest) -> dot products -> [reorder nest] -> [crop]

over a stream of NHWC elements (``elem_channels`` channels each). A lowering
is a frozen description of that composition for one layer kind and geometry:

- ``pad``: the pad stage (``Border``, negative entries crop the input),
- ``read_nest(simd, pe)``: the activation read nest over the padded input,
  its marker covering the levels of one dot product,
- ``k`` and ``weights(w)``: the dot product length and the *logical weight
  matrix* derived from the ONNX weights,
- ``reorder_nest(pe)`` and ``crop``: the output reorder and crop, if any,
- ``macs``: the products computed per frame.

The contract with the weight serving (R3) is the logical weight matrix:
``W[MH, K]`` for dense and grouped layers (row = output channel, column k =
the k-th activation element of the dot product in arrival order), ``W[C, K]``
for depthwise layers (per channel its K taps in arrival order) and
``W[P, MH, K]`` for the phase-innermost transposed convolution, whose P phases
are served one after another. Arrival order and column order agree for every
folding: the order of a dot product's elements does not depend on SIMD or PE.
Rows are served in blocks of PE, the blocks in row order (for deconvolution
phase-major), one dot product (marker period of the read nest) per block,
wrapping around for every window. ``execute`` is the reference executor of
exactly this composition.
"""

import math
import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar, Sequence

from finn.util.input_gen import input_gen_buffer_depth

# --- Loop nests -------------------------------------------------------------


@dataclass(frozen=True)
class Nest:
    """A loop nest of ``input_gen``: for every index vector, outermost level
    first, element ``sum(coefs[i] * idx[i])`` of a feature map of ``fm_size``
    elements is emitted. ``marker`` is the number of innermost levels whose
    joint completion raises the ``last`` flag (``input_gen<M, ...>``): 0 flags
    every element, -1 none."""

    fm_size: int
    dims: tuple[int, ...]
    coefs: tuple[int, ...]
    marker: int = -1

    def __post_init__(self) -> None:
        if len(self.dims) != len(self.coefs) or not self.dims:
            raise ValueError(f"dims {self.dims} and coefs {self.coefs} must match")
        if min(self.dims) < 1 or min(self.coefs) < 0 or self.fm_size < 1:
            raise ValueError(f"invalid nest {self}")
        if not -1 <= self.marker <= len(self.dims):
            raise ValueError(f"marker {self.marker} out of range for {len(self.dims)} levels")

    @property
    def beats(self) -> int:
        """Elements emitted per frame."""
        return math.prod(self.dims)

    @property
    def marker_period(self) -> int:
        """Elements between two ``last`` flags (one dot product)."""
        if self.marker < 0:
            return self.beats
        return math.prod(self.dims[len(self.dims) - self.marker :])

    def addresses(self) -> np.ndarray:
        """Element addresses of one frame in emission order."""
        idx = np.indices(self.dims).reshape(len(self.dims), -1)
        return np.asarray(np.tensordot(np.asarray(self.coefs), idx, axes=1), dtype=np.int64)

    def last_flags(self) -> np.ndarray:
        """``last`` of each emitted element of one frame."""
        if self.marker < 0:
            return np.zeros(self.beats, dtype=bool)
        return np.arange(self.beats) % self.marker_period == self.marker_period - 1

    def buffer_depth(self) -> int:
        """Stall-free buffer depth of ``input_gen`` for this nest."""
        return int(input_gen_buffer_depth(self.fm_size, list(self.dims), list(self.coefs)))

    def template_args(self) -> list[int]:
        """``input_gen<M, FM_SIZE, N0, C0, N1, C1, ...>`` template arguments."""
        args = [self.marker, self.fm_size]
        for n, c in zip(self.dims, self.coefs):
            args += [n, c]
        return args

    def seq(self) -> tuple[tuple[int, int], ...]:
        """The nest as the ``seq`` of a ``finn.util.taps.Spec`` with one tap
        per beat: ``Spec(fm_size, 1, seq)``."""
        return tuple(zip(self.dims, self.coefs))


def make_nest(fm_size: int, levels: Sequence[tuple[int, int]], marker: int) -> Nest:
    """Nest from (dim, coef) levels, outermost first, without the levels of a
    single iteration. ``marker`` counts innermost levels before the removal;
    removed levels among them reduce it."""
    keep = [(n, c) for n, c in levels if n > 1]
    if marker > 0:
        marker = sum(1 for n, _ in levels[len(levels) - marker :] if n > 1)
    if not keep:
        # an all-singleton nest still emits one element per frame
        keep = [(1, 0)]
        marker = min(marker, 1)
    dims, coefs = zip(*keep)
    return Nest(fm_size, tuple(dims), tuple(coefs), marker)


# --- Pad and crop -----------------------------------------------------------


@dataclass(frozen=True)
class Border:
    """Rows and columns added (pad) or removed (crop) at the four edges of a
    feature map, in the order of ONNX ``pads`` and FINN's ``Padding``
    (top, left, bottom, right). A negative pad entry removes input rows or
    columns (an input crop)."""

    top: int = 0
    left: int = 0
    bottom: int = 0
    right: int = 0

    def onnx(self) -> tuple[int, int, int, int]:
        """(top, left, bottom, right)."""
        return (self.top, self.left, self.bottom, self.right)

    def any(self) -> bool:
        """Whether the border changes the feature map."""
        return any(self.onnx())

    def pad(self, x: np.ndarray, value: float = 0) -> np.ndarray:
        """Pad frames ``x`` of shape (F, H, W, C); negative entries crop."""
        lo_h, lo_w = max(0, -self.top), max(0, -self.left)
        hi_h = x.shape[1] - max(0, -self.bottom)
        hi_w = x.shape[2] - max(0, -self.right)
        x = x[:, lo_h:hi_h, lo_w:hi_w]
        widths = (
            (0, 0),
            (max(0, self.top), max(0, self.bottom)),
            (max(0, self.left), max(0, self.right)),
            (0, 0),
        )
        return np.pad(x, widths, constant_values=value)

    def crop(self, y: np.ndarray) -> np.ndarray:
        """Crop frames ``y`` of shape (F, H, W, C) by this (non-negative) border."""
        return y[:, self.top : y.shape[1] - self.bottom, self.left : y.shape[2] - self.right]


# --- Lowerings ----------------------------------------------------------------


class Lowering(ABC):
    """Lowering of one dot-product layer, see the module docstring. Shapes are
    per frame: NHWC (H, W, C) for convolutions, (K,) for a matrix-vector
    product (its leading dimensions are frames)."""

    kind: ClassVar[str] = ""

    @property
    @abstractmethod
    def ishape(self) -> tuple[int, ...]:
        """Input shape of one frame (before the pad stage)."""

    @property
    @abstractmethod
    def oshape(self) -> tuple[int, ...]:
        """Output shape of one frame (after the crop)."""

    @property
    @abstractmethod
    def k(self) -> int:
        """Dot product length: products per output."""

    @property
    @abstractmethod
    def mh(self) -> int:
        """Rows of the logical weight matrix per phase (output channels)."""

    @property
    def phases(self) -> int:
        """Leading phase axis of the logical weight matrix (1: none)."""
        return 1

    @property
    def pad_value(self) -> int:
        """Value of the padding elements."""
        return 0

    @property
    def lanes(self) -> bool:
        """Per-channel dot products: the PE channels of an element feed PE
        lanes (depthwise) instead of SIMD products of one dot product."""
        return False

    @property
    def pad(self) -> Border:
        """The pad stage in front of the read nest."""
        return Border()

    @property
    def crop(self) -> Border:
        """The crop behind the output (reorder)."""
        return Border()

    @property
    @abstractmethod
    def macs(self) -> int:
        """Products computed per frame, including zero taps."""

    @abstractmethod
    def check_folding(self, simd: int, pe: int) -> None:
        """Raise ValueError unless (SIMD, PE) is a legal folding."""

    @abstractmethod
    def elem_channels(self, simd: int, pe: int) -> int:
        """Channels per element of the input stream."""

    @abstractmethod
    def read_nest(self, simd: int = 1, pe: int = 1) -> Nest:
        """Activation read nest over the padded input, elements of
        ``elem_channels(simd, pe)`` channels; the marker covers one dot
        product."""

    @abstractmethod
    def weights(self, w: np.ndarray) -> np.ndarray:
        """Logical weight matrix from the ONNX weights ``w``."""

    def reorder_nest(self, pe: int = 1) -> Nest | None:
        """Output reorder over elements of PE outputs (None: the dot products
        emit the output in NHWC order)."""
        return None

    @property
    def out_full_shape(self) -> tuple[int, ...]:
        """Output shape of one frame before the crop."""
        return self.oshape

    def _check_divides(self, what: str, n: int, of: str, m: int) -> None:
        if n < 1 or m % n != 0:
            raise ValueError(f"{self.kind}: {what} ({n}) must divide {of} ({m})")


@dataclass(frozen=True)
class FcLowering(Lowering):
    """Matrix-vector product ``x[K] -> W[MH, K] @ x`` (MatMul with static
    weights). ``vectors`` input vectors per inference (the product of the
    leading dimensions) count as frames. Nest {NF/0, SF/1}: the SF beats of a
    vector are replayed for every PE block of rows."""

    k_in: int
    mh_out: int
    vectors: int = 1
    kind: ClassVar[str] = "fc"

    @property
    def ishape(self) -> tuple[int, ...]:
        return (self.k_in,)

    @property
    def oshape(self) -> tuple[int, ...]:
        return (self.mh_out,)

    @property
    def k(self) -> int:
        return self.k_in

    @property
    def mh(self) -> int:
        return self.mh_out

    @property
    def macs(self) -> int:
        return self.vectors * self.mh_out * self.k_in

    def check_folding(self, simd: int, pe: int) -> None:
        self._check_divides("SIMD", simd, "K", self.k_in)
        self._check_divides("PE", pe, "MH", self.mh_out)

    def elem_channels(self, simd: int, pe: int) -> int:
        return simd

    def read_nest(self, simd: int = 1, pe: int = 1) -> Nest:
        self.check_folding(simd, pe)
        sf, nf = self.k_in // simd, self.mh_out // pe
        return make_nest(sf, [(nf, 0), (sf, 1)], 1)

    def weights(self, w: np.ndarray) -> np.ndarray:
        """``w`` is the MatMul weight (K, MH), possibly with leading unit dims."""
        return np.asarray(w).reshape(self.k_in, self.mh_out).T


def _out_dim(n: int, k: int, s: int, d: int) -> int:
    return (n - (k - 1) * d - 1) // s + 1


@dataclass(frozen=True)
class _ConvGeometry:
    """Shared geometry of the sliding-window lowerings."""

    h: int
    w: int
    c: int
    kernel: tuple[int, int]
    stride: tuple[int, int] = (1, 1)
    dilation: tuple[int, int] = (1, 1)
    padding: Border = Border()
    pad_value: int = 0

    @property
    def hp(self) -> int:
        """Padded input height."""
        return self.h + self.padding.top + self.padding.bottom

    @property
    def wp(self) -> int:
        """Padded input width."""
        return self.w + self.padding.left + self.padding.right

    @property
    def oh(self) -> int:
        return _out_dim(self.hp, self.kernel[0], self.stride[0], self.dilation[0])

    @property
    def ow(self) -> int:
        return _out_dim(self.wp, self.kernel[1], self.stride[1], self.dilation[1])

    @property
    def ishape(self) -> tuple[int, ...]:
        return (self.h, self.w, self.c)

    @property
    def pad(self) -> Border:
        return self.padding

    def _check_geometry(self) -> None:
        if min(self.kernel + self.stride + self.dilation) < 1 or min(self.h, self.w, self.c) < 1:
            raise ValueError(f"invalid convolution geometry {self}")
        if min(self.padding.onnx()) < 0:
            raise ValueError(f"negative convolution padding {self.padding}")
        if self.oh < 1 or self.ow < 1:
            raise ValueError(f"padded input {self.hp}x{self.wp} smaller than the dilated kernel")

    def window_kwargs(self, cf: int, nf: int) -> dict[str, int]:
        """Geometry of the ``finn.util.window.Window`` serving this
        convolution with ``cf`` channel folds and ``nf`` replays. The window
        core delivers a window in the order of ``Window.weight_order``, not in
        the read-nest order: the columns of the logical weight matrix are
        permuted by it."""
        (kh, kw), (sh, sw), (dh, dw) = self.kernel, self.stride, self.dilation
        return dict(h=self.hp, w=self.wp, cf=cf, kh=kh, kw=kw, sh=sh, sw=sw, dh=dh, dw=dw, nf=nf)


@dataclass(frozen=True)
class ConvLowering(_ConvGeometry, Lowering):
    """Dense or grouped convolution, per-group dense: each group is a dense
    convolution of its C/G input channels to its MH/G output channels. Nest
    over elements of SIMD channels (CF = C/SIMD folds per pixel, CFg = CF/G per
    group, NFg = MH/(G*PE) row blocks per group):

        {OH/SH*WP*CF, OW/SW*CF, G/CFg, NFg/0, KH/DH*WP*CF, KW/DW*CF, CFg/1}, M = 3

    K = KH*KW*C/G in the order (kh, kw, c), the im2col order of FINN's lowered
    convolutions. The logical weight matrix is dense, W[MH, K]: row o holds the
    taps of its own group (no block-diagonal zeros). Output in NHWC order."""

    mh_out: int = 1
    groups: int = 1
    kind: ClassVar[str] = "conv"

    def __post_init__(self) -> None:
        self._check_geometry()
        if self.c % self.groups != 0 or self.mh_out % self.groups != 0:
            raise ValueError(
                f"groups ({self.groups}) must divide C ({self.c}) and MH ({self.mh_out})"
            )

    @property
    def oshape(self) -> tuple[int, ...]:
        return (self.oh, self.ow, self.mh_out)

    @property
    def k(self) -> int:
        return self.kernel[0] * self.kernel[1] * self.c // self.groups

    @property
    def mh(self) -> int:
        return self.mh_out

    @property
    def macs(self) -> int:
        return self.oh * self.ow * self.mh_out * self.k

    def check_folding(self, simd: int, pe: int) -> None:
        self._check_divides("SIMD", simd, "C/G", self.c // self.groups)
        self._check_divides("PE", pe, "MH/G", self.mh_out // self.groups)

    def elem_channels(self, simd: int, pe: int) -> int:
        return simd

    def read_nest(self, simd: int = 1, pe: int = 1) -> Nest:
        self.check_folding(simd, pe)
        (kh, kw), (sh, sw), (dh, dw) = self.kernel, self.stride, self.dilation
        cf = self.c // simd
        cfg, nfg = cf // self.groups, self.mh_out // (self.groups * pe)
        levels = [
            (self.oh, sh * self.wp * cf),
            (self.ow, sw * cf),
            (self.groups, cfg),
            (nfg, 0),
            (kh, dh * self.wp * cf),
            (kw, dw * cf),
            (cfg, 1),
        ]
        return make_nest(self.hp * self.wp * cf, levels, 3)

    def weights(self, w: np.ndarray) -> np.ndarray:
        """``w`` is the ONNX Conv weight (MH, C/G, KH, KW) or (MH, C/G, K)."""
        w = np.asarray(w).reshape((self.mh_out, self.c // self.groups) + self.kernel)
        return w.transpose(0, 2, 3, 1).reshape(self.mh_out, self.k)


@dataclass(frozen=True)
class DepthwiseLowering(_ConvGeometry, Lowering):
    """Depthwise convolution (G = C = MH): one dot product of KH*KW taps per
    channel, PE channels per element feeding PE lanes. Nest over elements of
    PE channels (CF = C/PE):

        {OH/SH*WP*CF, OW/SW*CF, CF/1, KH/DH*WP*CF, KW/DW*CF}, M = 2

    K = KH*KW in the order (kh, kw); W[C, K]. SIMD is not a parameter of this
    nest (it must be 1): parallel taps are the window backend's."""

    kind: ClassVar[str] = "depthwise"

    def __post_init__(self) -> None:
        self._check_geometry()

    @property
    def oshape(self) -> tuple[int, ...]:
        return (self.oh, self.ow, self.c)

    @property
    def k(self) -> int:
        return self.kernel[0] * self.kernel[1]

    @property
    def mh(self) -> int:
        return self.c

    @property
    def lanes(self) -> bool:
        return True

    @property
    def macs(self) -> int:
        return self.oh * self.ow * self.c * self.k

    def check_folding(self, simd: int, pe: int) -> None:
        if simd != 1:
            raise ValueError(f"{self.kind}: SIMD ({simd}) must be 1, the lanes are PE channels")
        self._check_divides("PE", pe, "C", self.c)

    def elem_channels(self, simd: int, pe: int) -> int:
        return pe

    def read_nest(self, simd: int = 1, pe: int = 1) -> Nest:
        self.check_folding(simd, pe)
        (kh, kw), (sh, sw), (dh, dw) = self.kernel, self.stride, self.dilation
        cf = self.c // pe
        levels = [
            (self.oh, sh * self.wp * cf),
            (self.ow, sw * cf),
            (cf, 1),
            (kh, dh * self.wp * cf),
            (kw, dw * cf),
        ]
        return make_nest(self.hp * self.wp * cf, levels, 2)

    def weights(self, w: np.ndarray) -> np.ndarray:
        """``w`` is the ONNX Conv weight (C, 1, KH, KW)."""
        return np.asarray(w).reshape(self.c, self.k)


@dataclass(frozen=True)
class DeconvAxis:
    """One axis of the phase-innermost transposed convolution.

    With the (dilated) kernel zero-extended to ``taps * stride`` taps, full
    output row ``q * stride + r`` is ``sum_{t < taps} x[q - t] * w[r + stride * t]``.
    Block b of the read nest covers padded rows b .. b + taps - 1 and computes
    full output rows (b + q0) * stride + r. The input is padded by ``pad_lo``
    (negative: rows cropped) and ``pad_hi``; ``blocks`` blocks of ``stride``
    rows are computed, of which ``crop_lo`` / ``crop_hi`` rows are cropped."""

    taps: int
    pad_lo: int
    pad_hi: int
    blocks: int
    crop_lo: int
    crop_hi: int


def deconv_axis(n: int, k: int, s: int, p0: int, o: int) -> DeconvAxis:
    """Axis geometry for input size ``n``, dilated kernel size ``k``, stride
    ``s``, leading padding ``p0`` and output size ``o`` (which covers the
    trailing padding and ``output_padding``). Only the blocks of the output
    are computed: input rows behind the last one needed stay unread, leading
    rows before the first one are cropped by a negative ``pad_lo``."""
    t = -(-k // s)
    q0, q1 = p0 // s, (p0 + o - 1) // s
    pad_lo = t - 1 - q0
    blocks = q1 - q0 + 1
    pad_hi = max(0, blocks + t - 1 - n - pad_lo)
    crop_lo = p0 - q0 * s
    return DeconvAxis(t, pad_lo, pad_hi, blocks, crop_lo, blocks * s - crop_lo - o)


@dataclass(frozen=True)
class DeconvLowering(Lowering):
    """Transposed convolution (ConvTranspose, group 1), phase-innermost: every
    input window of TH x TW taps is replayed for the SH*SW phases and the NF
    row blocks; the dot products are those of a dense convolution whose kernel
    is the phase slice of the zero-extended kernel, S² fewer products than a
    convolution over the pixel-padded input. Nest over elements of SIMD input
    channels (SF = CI/SIMD), padded width WP:

        {QH/WP*SF, QW/SF, SH*SW*NF/0, TH/WP*SF, TW/SF, SF/1}, M = 3

    K = TH*TW*CI in the order (th, tw, ci); W[P, MH, K] with P = SH*SW phases
    (r, c), r-major; tap (th, tw) of phase (r, c) is kernel position
    (r + SH*(TH-1-th), c + SW*(TW-1-tw)) of the dilated kernel, zero beyond it
    and on the dilation holes. The dot products emit (qh, qw, r, c, MH); the
    reorder nest per block row, {SH/SW*NF, QW/SH*SW*NF, SW*NF/1} over elements
    of PE outputs, gives (qh, r, qw, c, MH), i.e. NHWC rows qh*SH + r and
    columns qw*SW + c, which the crop trims to the ONNX output."""

    h: int
    w: int
    ci: int
    mh_out: int
    kernel: tuple[int, int]
    stride: tuple[int, int]
    out: tuple[int, int]
    dilation: tuple[int, int] = (1, 1)
    lead: tuple[int, int] = (0, 0)
    kind: ClassVar[str] = "deconv"

    def __post_init__(self) -> None:
        if min(self.kernel + self.stride + self.dilation + self.out) < 1:
            raise ValueError(f"invalid transposed convolution geometry {self}")
        if min(self.lead) < 0:
            raise ValueError(f"negative leading padding {self.lead}")

    @property
    def axes(self) -> tuple[DeconvAxis, DeconvAxis]:
        """Per-axis geometry (H, W)."""
        ke = [(k - 1) * d + 1 for k, d in zip(self.kernel, self.dilation)]
        return (
            deconv_axis(self.h, ke[0], self.stride[0], self.lead[0], self.out[0]),
            deconv_axis(self.w, ke[1], self.stride[1], self.lead[1], self.out[1]),
        )

    @property
    def wp(self) -> int:
        """Padded input width."""
        aw = self.axes[1]
        return aw.pad_lo + self.w + aw.pad_hi

    @property
    def hp(self) -> int:
        """Padded input height."""
        ah = self.axes[0]
        return ah.pad_lo + self.h + ah.pad_hi

    @property
    def ishape(self) -> tuple[int, ...]:
        return (self.h, self.w, self.ci)

    @property
    def oshape(self) -> tuple[int, ...]:
        return (self.out[0], self.out[1], self.mh_out)

    @property
    def out_full_shape(self) -> tuple[int, ...]:
        ah, aw = self.axes
        return (ah.blocks * self.stride[0], aw.blocks * self.stride[1], self.mh_out)

    @property
    def k(self) -> int:
        ah, aw = self.axes
        return ah.taps * aw.taps * self.ci

    @property
    def mh(self) -> int:
        return self.mh_out

    @property
    def phases(self) -> int:
        return self.stride[0] * self.stride[1]

    @property
    def pad(self) -> Border:
        ah, aw = self.axes
        return Border(ah.pad_lo, aw.pad_lo, ah.pad_hi, aw.pad_hi)

    @property
    def crop(self) -> Border:
        ah, aw = self.axes
        return Border(ah.crop_lo, aw.crop_lo, ah.crop_hi, aw.crop_hi)

    @property
    def macs(self) -> int:
        ah, aw = self.axes
        return ah.blocks * aw.blocks * self.phases * self.mh_out * self.k

    @property
    def pixel_padding_macs(self) -> int:
        """Products of the same layer as a convolution over the pixel-padded
        input (the former pixel-padding lowering of transposed convolutions)."""
        return self.out[0] * self.out[1] * self.mh_out * self.kernel[0] * self.kernel[1] * self.ci

    def check_folding(self, simd: int, pe: int) -> None:
        self._check_divides("SIMD", simd, "CI", self.ci)
        self._check_divides("PE", pe, "MH", self.mh_out)

    def elem_channels(self, simd: int, pe: int) -> int:
        return simd

    def read_nest(self, simd: int = 1, pe: int = 1) -> Nest:
        self.check_folding(simd, pe)
        ah, aw = self.axes
        sf, nf = self.ci // simd, self.mh_out // pe
        row = self.wp * sf
        levels = [
            (ah.blocks, row),
            (aw.blocks, sf),
            (self.phases * nf, 0),
            (ah.taps, row),
            (aw.taps, sf),
            (sf, 1),
        ]
        return make_nest(self.hp * row, levels, 3)

    def reorder_nest(self, pe: int = 1) -> Nest | None:
        self.check_folding(1, pe)
        (sh, sw), nf, qw = self.stride, self.mh_out // pe, self.axes[1].blocks
        levels = [(sh, sw * nf), (qw, sh * sw * nf), (sw * nf, 1)]
        return make_nest(qw * sh * sw * nf, levels, -1)

    def tap_positions(self) -> np.ndarray:
        """Kernel row and column of every phase-ordered tap: an array of shape
        (SH, SW, TH, TW, 2), -1 for the zero extension and the dilation holes."""
        ah, aw = self.axes
        (sh, sw), (kh, kw), (dh, dw) = self.stride, self.kernel, self.dilation
        out = np.full((sh, sw, ah.taps, aw.taps, 2), -1, dtype=np.int64)
        for r in range(sh):
            for c in range(sw):
                for i in range(ah.taps):
                    for j in range(aw.taps):
                        ky, kx = r + sh * (ah.taps - 1 - i), c + sw * (aw.taps - 1 - j)
                        if ky % dh == 0 and kx % dw == 0 and ky // dh < kh and kx // dw < kw:
                            out[r, c, i, j] = (ky // dh, kx // dw)
        return out

    def weights(self, w: np.ndarray) -> np.ndarray:
        """``w`` is the ONNX ConvTranspose weight (CI, MH, KH, KW) or (CI, MH, K).
        The phase axis is present for every stride, P = 1 included."""
        w = np.asarray(w).reshape((self.ci, self.mh_out) + self.kernel)
        pos = self.tap_positions()
        valid = pos[..., 0] >= 0
        # (SH, SW, TH, TW, CI, MH), zero where no kernel tap exists
        taps = np.where(
            valid[..., None, None],
            w[:, :, np.maximum(pos[..., 0], 0), np.maximum(pos[..., 1], 0)].transpose(
                2, 3, 4, 5, 0, 1
            ),
            0,
        )
        return taps.transpose(0, 1, 5, 2, 3, 4).reshape(self.phases, self.mh_out, self.k)


# --- Construction from ONNX attributes ---------------------------------------


def _spatial_2d(values: Sequence[int], fill: int) -> tuple[int, int]:
    """A 1D spatial attribute as the W axis of a 2D one (H = 1)."""
    v = [int(x) for x in values]
    if len(v) == 1:
        return (fill, v[0])
    if len(v) == 2:
        return (v[0], v[1])
    raise ValueError(f"only 1D and 2D convolutions are supported, got {v}")


def _pads_2d(pads: Sequence[int]) -> Border:
    p = [int(x) for x in pads]
    if len(p) == 2:
        return Border(0, p[0], 0, p[1])
    if len(p) == 4:
        return Border(p[0], p[1], p[2], p[3])
    raise ValueError(f"unsupported pads {p}")


def conv_lowering(
    ishape: Sequence[int],
    wshape: Sequence[int],
    kernel: Sequence[int],
    strides: Sequence[int] | None = None,
    dilations: Sequence[int] | None = None,
    pads: Sequence[int] | None = None,
    group: int = 1,
    pad_value: int = 0,
) -> ConvLowering | DepthwiseLowering:
    """Lowering of an ONNX Conv with NCHW (or NCL) input shape ``ishape`` and
    weight shape ``wshape`` (MH, C/G, KH, KW); 1D convolutions become 2D ones
    of height 1. G = C = MH is depthwise, any other G per-group dense."""
    nd = len(ishape) - 2
    ones = [1] * nd
    spatial = _spatial_2d(ishape[2:], 1)
    c, mh = int(ishape[1]), int(wshape[0])
    geom: dict[str, Any] = dict(
        h=spatial[0],
        w=spatial[1],
        c=c,
        kernel=_spatial_2d(kernel, 1),
        stride=_spatial_2d(strides or ones, 1),
        dilation=_spatial_2d(dilations or ones, 1),
        padding=_pads_2d(pads or [0] * (2 * nd)),
        pad_value=pad_value,
    )
    if group == c and mh == c and c > 1:
        return DepthwiseLowering(**geom)
    return ConvLowering(**geom, mh_out=mh, groups=group)


def deconv_lowering(
    ishape: Sequence[int],
    wshape: Sequence[int],
    oshape: Sequence[int],
    kernel: Sequence[int],
    strides: Sequence[int] | None = None,
    dilations: Sequence[int] | None = None,
    pads: Sequence[int] | None = None,
) -> DeconvLowering:
    """Lowering of an ONNX ConvTranspose (group 1) with NCHW (or NCL) input
    shape ``ishape``, weight shape ``wshape`` (CI, MH, KH, KW) and output
    shape ``oshape``, which fixes the trailing padding and output_padding."""
    nd = len(ishape) - 2
    ones = [1] * nd
    spatial = _spatial_2d(ishape[2:], 1)
    lead = _pads_2d(pads or [0] * (2 * nd))
    return DeconvLowering(
        h=spatial[0],
        w=spatial[1],
        ci=int(ishape[1]),
        mh_out=int(wshape[1]),
        kernel=_spatial_2d(kernel, 1),
        stride=_spatial_2d(strides or ones, 1),
        out=_spatial_2d(oshape[2:], 1),
        dilation=_spatial_2d(dilations or ones, 1),
        lead=(lead.top, lead.left),
    )


def fc_lowering(ishape: Sequence[int], wshape: Sequence[int]) -> FcLowering:
    """Lowering of a MatMul of an input (..., K) with a static weight
    (..., K, MH) whose leading dimensions are all 1 (broadcast). Leading input
    dimensions (batch, heads, sequence) are input vectors."""
    if any(int(d) != 1 for d in wshape[:-2]):
        raise ValueError(f"MatMul weights {list(wshape)} differ along leading dimensions")
    k, mh = int(wshape[-2]), int(wshape[-1])
    if int(ishape[-1]) != k:
        raise ValueError(f"MatMul input {list(ishape)} does not match weights {list(wshape)}")
    return FcLowering(k_in=k, mh_out=mh, vectors=math.prod(int(d) for d in ishape[:-1]))


# --- Reference executor -------------------------------------------------------


def execute(
    lw: Lowering, x: np.ndarray, w: np.ndarray, simd: int = 1, pe: int = 1, xnor: bool = False
) -> np.ndarray:
    """Run the lowering on input ``x`` (frames of ``lw.ishape``, NHWC, any
    leading dimensions) with ONNX weights ``w``: pad, gather by the read nest,
    one dot product per marker period with the logical weight rows of its PE
    block, reorder, crop. Returns frames of ``lw.oshape`` with the leading
    dimensions of ``x``.

    With ``xnor``, inputs and weights are BINARY encodings {0, 1} of bipolar
    values and the result is the XNOR popcount P = (dot + K) / 2 of the
    matching positions, as XnorPopcountMatMul computes it."""
    lead = x.shape[: x.ndim - len(lw.ishape)]
    if tuple(x.shape[len(lead) :]) != lw.ishape:
        raise ValueError(f"input shape {x.shape} does not end in {lw.ishape}")
    x = np.asarray(x, dtype=np.float64)
    wl = np.asarray(lw.weights(w), dtype=np.float64)
    if xnor:
        if lw.pad.any() or lw.phases > 1:
            raise ValueError(f"{lw.kind}: no XNOR popcount with padding or zero taps")
        x, wl = 2 * x - 1, 2 * wl - 1
    frames = int(np.prod(lead, dtype=np.int64))

    # pad stage, then elements of E channels in NHWC order
    e = lw.elem_channels(simd, pe)
    if len(lw.ishape) == 3:
        x = lw.pad.pad(x.reshape((frames,) + lw.ishape), lw.pad_value)
    nest = lw.read_nest(simd, pe)
    fm = x.reshape(frames, -1, e)
    assert fm.shape[1] == nest.fm_size, f"{lw.kind}: {fm.shape[1]} elements, nest {nest}"

    # dot products: one per marker period, served by the PE blocks in turn
    period = nest.marker_period
    seg = fm[:, nest.addresses()].reshape(frames, -1, period, e)
    nseg = seg.shape[1]
    blocks = wl.reshape(-1, pe, lw.k)
    assert nseg % blocks.shape[0] == 0, f"{lw.kind}: {nseg} dot products, {blocks.shape[0]} blocks"
    wseq = blocks[np.arange(nseg) % blocks.shape[0]]
    if lw.lanes:
        assert period == lw.k and e == pe, f"{lw.kind}: lane period {period} != K {lw.k}"
        out = np.einsum("fjle,jel->fje", seg, wseq)
    else:
        assert period * e == lw.k, f"{lw.kind}: dot product of {period * e} != K {lw.k}"
        out = np.einsum("fjk,jek->fje", seg.reshape(frames, nseg, lw.k), wseq)
    if xnor:
        out = (out + lw.k) / 2

    # output reorder and crop
    ostream = out.reshape(frames, -1, pe)
    rn = lw.reorder_nest(pe)
    if rn is not None:
        ostream = ostream.reshape(frames, -1, rn.fm_size, pe)[:, :, rn.addresses()]
    y = ostream.reshape((frames,) + lw.out_full_shape)
    if len(lw.oshape) == 3:
        y = lw.crop.crop(y)
    return y.reshape(lead + lw.oshape)

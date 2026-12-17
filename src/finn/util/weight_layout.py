# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""The declared layout of the weights served to a dot-product engine.

A :class:`WeightLayout` takes a *logical weight matrix* and the folding of the
dot-product engine and fixes everything after it: the tiling, the order of the
tiles, the beat format of the weight stream, the element order within a beat,
the bit encoding of the elements and the widths of all interfaces. Every weight
server and every file generator derives from it, so that a change of the layout
cannot leave one of them behind.

Logical matrix
    ``W[R, K]``: row r is an output channel (dense) or a channel (depthwise),
    column k the k-th element of the dot product in the order in which the
    activations arrive. A leading phase axis ``W[P, R, K]`` (deconvolution with
    the phase innermost) serves the P matrices one after another.

Conventions (the one place they are stated):

- **Tiles.** Tile ``(p, nf, sf)`` is the PE x SIMD block
  ``tile[pe][s] = W[p, nf*PE + pe, sf*SIMD + s]``. Dense and depthwise tile
  alike; they differ in how the engine applies the tile (PE rows share the
  activation beat, or each takes its own channel's activations).
- **Tile order.** p outermost, then nf, then sf innermost: the engine
  accumulates the SF beats of one dot product until ``last`` before it starts
  the next. There are ``WMEM = P*NF*SF`` tiles per pass over the matrix.
- **Elements within a tile.** PE-major: element ``(pe, s)`` is at flat index
  ``pe*SIMD + s``. This is ``tensor<TW, PE, SIMD>`` of finn-hlslib and
  ``logic [PE-1:0][SIMD-1:0][W-1:0]`` of the RTL.
- **Element stream.** The flattened tiles in tile order. Every server stores a
  reshaping of this one sequence: memstream lines and stream beats are WSIMD
  consecutive elements of it (a whole tile for TH = 1, NW = PE*SIMD/WSIMD lines
  per tile for TH > 1); the external-memory image packs DMA_PE consecutive
  elements per bus word; the embedded HLS array holds one tile per entry.
  Only the input of the dynamic loader differs (see :meth:`dynload_stream`).
- **Bit images.** An integer weight is its W-bit two's complement (unsigned
  types: its binary value); BIPOLAR is binary, +1 as 1 and -1 as 0.
- **Packing.** Element i of a packed word occupies bits ``[i*W, (i+1)*W)``:
  element 0 at the LSB, as in ``tensor<>``, packed SV arrays and ``vpc``.
- **Replay.** A beat of the weight stream serves TH vectors (dense tiling) or
  LANES pixels (depthwise pixel lanes) at once. A pass over the matrix serves
  ``P*TH*LANES`` vectors, the TH*LANES of each group in the same phase.

The widths follow from ``beat_bits``, the one declared stream width.
"""

from __future__ import annotations

import math
import numpy as np
import os
from collections.abc import Sequence
from dataclasses import dataclass
from qonnx.core.datatype import BaseDataType, DataType

from finn import resources
from finn.util.basic import least_divisor_at_most
from finn.util.data_packing import hls_datatype_str
from finn.util.memstream import SUFFIX as MEMSTREAM_SUFFIX
from finn.util.memstream import memstream_wrapper
from finn.util.mlo import DMA_DATA_BITS
from finn.util.rtl_wrapper import (
    AxiMaster,
    Bits,
    Open,
    PortSpec,
    Signal,
    Stream,
    Tie,
    Wrapper,
    WrapperSpec,
    emit_wrapper,
    file_names,
)

#: Address width of the weight fetcher's AXI master and base address (ADDR_BITS)
FETCH_ADDR_BITS = 64

#: Width of the weight fetcher's layer index stream (IDX_BITS)
FETCH_IDX_BITS = 16


def byte_aligned(bits: int) -> int:
    """Width of an AXI-Stream carrying bits: rounded up to whole bytes."""
    return (bits + 7) // 8 * 8


def to_hex(words: Sequence[int], bits: int) -> list[str]:
    """Words as zero-padded hex strings of ceil(bits/4) digits, without prefix,
    as read by ``$readmemh``."""
    digits = (bits + 3) // 4
    return [format(word, "0%dx" % digits) for word in words]


def _fill_template(template: str, values: dict[str, int | str], path: str) -> None:
    """Write the finn-rtllib template (path relative to finn-rtllib) to path
    with every $KEY$ replaced by its value."""
    with open(resources.join("rtllib", template)) as f:
        text = f.read()
    for key, value in values.items():
        text = text.replace("$%s$" % key, str(value))
    with open(path, "w") as f:
        f.write(text)


def write_server_wrapper(top: str, spec: WrapperSpec, directory: str) -> Wrapper:
    """Render a weight server's wrapper (a spec of finn.util.rtl_wrapper) as the
    Verilog top ``top`` and its core, write both into directory and return what
    was written."""
    wrapper = emit_wrapper(
        top,
        spec.kernel,
        spec.generics,
        spec.ports,
        spec.sim_generics,
        ifdef_generics=spec.ifdef_generics,
        clocked=spec.clocked,
    )
    for name, text in wrapper.files.items():
        with open(os.path.join(directory, name), "w") as f:
            f.write(text)
    return wrapper


def pack_words(images: np.ndarray, elem_bits: int) -> list[int]:
    """Pack the rows of a 2D array of bit images into words, element 0 of a
    row at the LSB."""
    words = []
    for row in images:
        word = 0
        for i, b in enumerate(row):
            word |= int(b) << (i * elem_bits)
        words.append(word)
    return words


@dataclass(frozen=True)
class WeightLayout:
    """Tiling, beat format and packing of a logical weight matrix.

    Args:
        shape: ``(R, K)`` or ``(P, R, K)`` of the logical matrix.
        pe: rows (output channels) per tile.
        simd: dot-product elements per tile row.
        wdt: weight datatype, integer or BIPOLAR.
        depthwise: one channel per row with its own activations (otherwise
            dense: all rows share the activation beat).
        th: tile height, the vectors sharing a tile (dense only).
        lanes: output pixels sharing a tile (depthwise only).
    """

    shape: tuple[int, ...]
    pe: int
    simd: int
    wdt: BaseDataType
    depthwise: bool = False
    th: int = 1
    lanes: int = 1

    def __post_init__(self) -> None:
        if len(self.shape) not in (2, 3) or min(self.shape) < 1:
            raise ValueError(
                f"Logical weight matrix of shape {self.shape} is not (R, K) or (P, R, K)"
            )
        if self.pe < 1 or self.simd < 1 or self.th < 1 or self.lanes < 1:
            raise ValueError(
                f"PE ({self.pe}), SIMD ({self.simd}), TH ({self.th}) and "
                f"LANES ({self.lanes}) must be positive"
            )
        if self.rows % self.pe != 0:
            raise ValueError(f"PE ({self.pe}) must divide the rows ({self.rows})")
        if self.k % self.simd != 0:
            raise ValueError(f"SIMD ({self.simd}) must divide the dot-product length ({self.k})")
        if self.th > 1 and self.depthwise:
            raise ValueError(f"Tiling (TH={self.th}) needs a dense layout")
        if self.lanes > 1 and not self.depthwise:
            raise ValueError(f"Pixel lanes (LANES={self.lanes}) need a depthwise layout")
        if not (self.wdt.is_integer() or self.wdt == DataType["BIPOLAR"]):
            raise ValueError(f"Weight datatype {self.wdt.name} is neither integer nor BIPOLAR")

    # -----------------------------------------------------------------------
    # Geometry

    @property
    def phases(self) -> int:
        """P, the matrices served one after another (1 without phase axis)."""
        return self.shape[0] if len(self.shape) == 3 else 1

    @property
    def rows(self) -> int:
        """R, output channels (dense) or channels (depthwise) per phase."""
        return self.shape[-2]

    @property
    def k(self) -> int:
        """K, the length of a dot product."""
        return self.shape[-1]

    @property
    def nf(self) -> int:
        """Neuron (channel) fold R/PE."""
        return self.rows // self.pe

    @property
    def sf(self) -> int:
        """Synapse fold K/SIMD."""
        return self.k // self.simd

    @property
    def tiles(self) -> int:
        """WMEM, the PE x SIMD tiles of a pass over the matrix."""
        return self.phases * self.nf * self.sf

    @property
    def wsimd(self) -> int:
        """Weights per beat of the weight stream: PE*SIMD for TH = 1, for TH > 1
        the smallest divisor of PE*SIMD that refills a tile within TH beats."""
        return least_divisor_at_most(self.pe * self.simd, self.th)

    @property
    def nw(self) -> int:
        """Beats per tile, PE*SIMD/WSIMD."""
        return self.pe * self.simd // self.wsimd

    @property
    def beats(self) -> int:
        """Beats of a pass over the matrix: the depth of a memstream."""
        return self.tiles * self.nw

    def passes(self, n_vectors: int) -> int:
        """Passes over the matrix that serve n_vectors activation vectors
        (output pixels), TH*LANES vectors of one phase per tile."""
        groups = -(-n_vectors // (self.th * self.lanes))
        if groups % self.phases != 0:
            raise ValueError(f"{groups} vector groups do not cover the {self.phases} phases evenly")
        return groups // self.phases

    # -----------------------------------------------------------------------
    # Widths: all derived from beat_bits

    @property
    def elem_bits(self) -> int:
        """Bits of a weight."""
        return self.wdt.bitwidth()

    @property
    def beat_bits(self) -> int:
        """Bits of a weight stream beat (WSIMD weights) and a memstream line."""
        return self.wsimd * self.elem_bits

    @property
    def beat_bits_axis(self) -> int:
        """Bits of the weight stream as an AXI-Stream (TDATA), whole bytes."""
        return byte_aligned(self.beat_bits)

    @property
    def tile_bits(self) -> int:
        """Bits of a whole tile, NW beats."""
        return self.nw * self.beat_bits

    @property
    def fetch_simd(self) -> int:
        """Weights per beat into the tile assembly of fetch_weights: SIMD into its
        local weight buffer for TH = 1, the WSIMD beats themselves for TH > 1."""
        return self.wsimd if self.th > 1 else self.simd

    @property
    def dynload_bits(self) -> int:
        """Bits of a beat of the dynamic loader's input: PE weights."""
        return self.pe * self.elem_bits

    # -----------------------------------------------------------------------
    # Element order

    def _matrix(self, w: np.ndarray) -> np.ndarray:
        """w as a (P, R, K) array, checked against the layout and the datatype."""
        w = np.asarray(w)
        if w.shape != tuple(self.shape):
            raise ValueError(f"Weights of shape {w.shape} do not match the layout's {self.shape}")
        if not all(self.wdt.allowed(v) for v in np.unique(w)):
            raise ValueError(f"Weights are not all of type {self.wdt.name}")
        return w.reshape(self.phases, self.rows, self.k)

    def get_tiles(self, w: np.ndarray) -> np.ndarray:
        """The (WMEM, PE, SIMD) tiles of a pass in tile order, as values."""
        t = self._matrix(w).reshape(self.phases, self.nf, self.pe, self.sf, self.simd)
        return np.ascontiguousarray(t.transpose(0, 1, 3, 2, 4)).reshape(-1, self.pe, self.simd)

    def get_beats(self, w: np.ndarray) -> np.ndarray:
        """The (beats, WSIMD) weight stream of a pass, as values."""
        return self.get_tiles(w).reshape(self.beats, self.wsimd)

    def bit_images(self, values: np.ndarray) -> np.ndarray:
        """The bit images (int64, < 2**W) of weight values."""
        v = np.asarray(values)
        if self.wdt == DataType["BIPOLAR"]:
            return ((v.astype(np.int64) + 1) // 2).astype(np.int64)
        return v.astype(np.int64) & ((1 << self.elem_bits) - 1)

    def get_beat_words(self, w: np.ndarray) -> list[int]:
        """The packed beats of a pass."""
        return pack_words(self.bit_images(self.get_beats(w)), self.elem_bits)

    # -----------------------------------------------------------------------
    # Streamed weights: mem_mode external, cppsim and rtlsim

    def stream_npy(self, w: np.ndarray, passes: int) -> np.ndarray:
        """The weight stream of ``passes`` passes as values, (1, beats, WSIMD)
        float32 for npy2tensorstream (cppsim) and npy_to_rtlsim_input. BIPOLAR
        stays +-1: the consumers convert values, not bit images."""
        beats = np.tile(self.get_beats(w), (passes, 1))
        return beats.reshape(1, -1, self.wsimd).astype(np.float32)

    def stream_words(self, w: np.ndarray, passes: int) -> list[int]:
        """The weight stream of ``passes`` passes as packed beats (rtlsim)."""
        return self.get_beat_words(w) * passes

    # -----------------------------------------------------------------------
    # memstream: mem_mode internal_decoupled

    def memstream_init(
        self, w: np.ndarray | Sequence[np.ndarray], pumped: bool = False
    ) -> list[str]:
        """Lines of the memstream init file. A sequence of matrices fills one
        memstream set each (MLO). With a pumped memory, a beat is two lines of
        ceil(beat_bits/2) bits, the low half first."""
        sets = list(w) if isinstance(w, (list, tuple)) else [w]
        words = [word for m in sets for word in self.get_beat_words(m)]
        if not pumped:
            return to_hex(words, self.beat_bits)
        if self.beat_bits < 2:
            raise ValueError("A pumped memory needs beats of at least 2 bits")
        half = (self.beat_bits + 1) // 2
        mask = (1 << half) - 1
        return to_hex([h for word in words for h in (word & mask, word >> half)], half)

    def memstream_params(self) -> dict[str, int]:
        """DEPTH and WIDTH of the memstream wrapper, in beats either way: a
        pumped memstream halves the lines itself."""
        return {"DEPTH": self.beats, "WIDTH": self.beat_bits}

    @property
    def memstream_word_stride(self) -> int:
        """32-bit AXI-lite words per memstream line: a power of two."""
        return 1 << math.ceil(math.log2(math.ceil(self.beat_bits / 32)))

    def memstream_runtime_words(self, w: np.ndarray) -> list[int]:
        """The 32-bit AXI-lite words that write the matrix into a memstream at
        runtime, from address 0 on: memstream_word_stride words per line, the
        low word first. The AXI-lite port takes whole beats, pumped or not."""
        stride = self.memstream_word_stride
        return [
            (word >> (32 * i)) & 0xFFFFFFFF
            for word in self.get_beat_words(w)
            for i in range(stride)
        ]

    # -----------------------------------------------------------------------
    # HLS embedded weights: mem_mode internal_embedded

    @property
    def hls_words(self) -> int:
        """64-bit words per PE word (SIMD weights) of the embedded weight ROMs
        of hls_header()."""
        return -(-self.simd * self.elem_bits // 64)

    def hls_header(self, w: np.ndarray, name: str = "weights") -> str:
        """C++ definition of the embedded weights of finn-hlslib finn::Dotp:
        ``name``, indexable as ``name[tile][pe][simd]``, one ROM per PE with
        the SIMD weights of a tile in one word, as the legacy HLS layer stored
        them, so that no ap_uint is wider than SIMD weights.

        The words are a constant-initialized array ``name_words[PE][WMEM][N]``
        of N = hls_words 64-bit words each (the least significant first)
        behind accessors: ``name[tile]`` selects the tile, ``[pe]`` assembles
        its ``tensor<TW, SIMD>``. An array of tensors initialized from ap_uint
        literals instead makes g++ build a dynamic initializer of constructor
        calls, which took 49 GB for the 18432 tiles of a CNV layer; the plain
        words take 0.5 GB. The top function makes a ROM of each PE
        (``#pragma HLS ARRAY_PARTITION variable=name_words complete dim=1``)
        with the words of a PE word in one ROM word
        (``#pragma HLS ARRAY_RESHAPE variable=name_words complete dim=3``)."""
        tw = hls_datatype_str(self.wdt)
        pe_t = "tensor<%s, %d>" % (tw, self.simd)
        n = self.hls_words
        tiles = self.get_tiles(w)  # (WMEM, PE, SIMD)
        words = pack_words(
            self.bit_images(tiles.transpose(1, 0, 2).reshape(-1, self.simd)), self.elem_bits
        )
        mask = (1 << 64) - 1
        lines = [
            "#include <cstdint>",
            "static uint64_t const  %s_words[%d][%d][%d] = {" % (name, self.pe, self.tiles, n),
        ]
        for pe in range(self.pe):
            lines.append("\t{")
            for word in words[pe * self.tiles : (pe + 1) * self.tiles]:
                lines.append(
                    "\t\t{%s},"
                    % ", ".join("0x%xull" % ((word >> (64 * i)) & mask) for i in range(n))
                )
            lines.append("\t},")
        lines += [
            "};",
            "struct %s_tile_t {" % name,
            "\tunsigned  tile;",
            "\t%s const operator[](unsigned  pe) const {" % pe_t,
            "#pragma HLS inline",
            "\t\tap_uint<%d>  r;" % (64 * n),
            "\t\tfor(unsigned  i = 0; i < %d; i++) {" % n,
            "#pragma HLS unroll",
            "\t\t\tr(64*i + 63, 64*i) = %s_words[pe][tile][i];" % name,
            "\t\t}",
            "\t\treturn  %s(ap_uint<%d>(r));" % (pe_t, self.simd * self.elem_bits),
            "\t}",
            "};",
            "struct %s_rom_t {" % name,
            "\t%s_tile_t operator[](unsigned  tile) const {" % name,
            "#pragma HLS inline",
            "\t\treturn { tile };",
            "\t}",
            "};",
            "static %s_rom_t const  %s{};" % (name, name),
        ]
        return "\n".join(lines) + "\n"

    # -----------------------------------------------------------------------
    # dynamic_load: mem_mode dynamic

    def _check_dynload(self) -> None:
        if self.depthwise or self.phases > 1:
            raise ValueError("The dynamic loader takes a dense matrix without phases")

    def dynload_stream(self, w: np.ndarray) -> np.ndarray:
        """The input of dynamic_load as values, (K*NF, PE): beat ``(k, nf)``
        carries ``W[nf*PE + pe, k]``. This is the operand ``W.T`` of shape
        (K, R) of a MatMul, folded by PE along R, in its natural order."""
        self._check_dynload()
        return self._matrix(w)[0].T.reshape(self.k * self.nf, self.pe)

    def dynload_words(self, w: np.ndarray) -> list[int]:
        """The input of dynamic_load as packed beats."""
        return pack_words(self.bit_images(self.dynload_stream(w)), self.elem_bits)

    def dynload_params(self, n_reps: int) -> dict[str, int]:
        """Parameters of the dynamic loader replaying the matrix n_reps times
        (one pass per TH vectors)."""
        self._check_dynload()
        return {
            "PE": self.pe,
            "SIMD": self.simd,
            "MW": self.k,
            "MH": self.rows,
            "WEIGHT_WIDTH": self.elem_bits,
            "N_REPS": n_reps,
            "WSIMD": self.wsimd,
        }

    # -----------------------------------------------------------------------
    # fetch_weights: mem_mode external_mem and MLO

    def ddr_words(self, data_bits: int = DMA_DATA_BITS) -> int:
        """Bus words of a matrix in external memory."""
        return -(-self.tiles * self.pe * self.simd // (data_bits // self.elem_bits))

    def ddr_layer_bytes(self, data_bits: int = DMA_DATA_BITS) -> int:
        """Bytes of a matrix in external memory and the offset between the
        matrices of consecutive layers (LAYER_OFFS of fetch_weights)."""
        return self.ddr_words(data_bits) * data_bits // 8

    def ddr_image(
        self, w: np.ndarray | Sequence[np.ndarray], data_bits: int = DMA_DATA_BITS
    ) -> list[int]:
        """External memory image read by fetch_weights as bus words: the
        element stream, DMA_PE = data_bits // W whole elements per word in its
        low bits, the top bits and the tail of the last word zero. A sequence
        of matrices are the layers 0, 1, ... at ddr_layer_bytes() apart."""
        dma_pe = data_bits // self.elem_bits
        n = self.ddr_words(data_bits) * dma_pe
        layers = list(w) if isinstance(w, (list, tuple)) else [w]
        words = []
        for m in layers:
            elems = self.bit_images(self.get_tiles(m).reshape(-1))
            elems = np.concatenate([elems, np.zeros(n - elems.size, dtype=np.int64)])
            words += pack_words(elems.reshape(-1, dma_pe), self.elem_bits)
        return words

    def fetch_weights_params(self, n_reps: int, data_bits: int = DMA_DATA_BITS) -> dict[str, int]:
        """Parameters of the weight fetcher replaying the matrix n_reps times.
        Its MH x MW is the whole tile set, all phases included."""
        return {
            "MW": self.k,
            "MH": self.phases * self.rows,
            "PE": self.pe,
            "SIMD": self.simd,
            "TH": self.th,
            "WSIMD": self.wsimd,
            "N_REPS": n_reps,
            "WEIGHT_WIDTH": self.elem_bits,
            "DATA_BITS": data_bits,
        }

    # -----------------------------------------------------------------------
    # Server wrappers: the template parameters, all from the layout

    def write_memstream_wrapper(
        self,
        name: str,
        path: str,
        init_file: str,
        ram_style: str = "auto",
        pumped: bool = False,
        high_performance: bool = False,
        sets: int = 1,
    ) -> list[str]:
        """Write the memstream wrapper ``<name>_memstream_wrapper`` to path and its
        core beside it (finn.util.memstream); return both files, the core first."""
        params = self.memstream_params()
        wrapper = memstream_wrapper(
            name + MEMSTREAM_SUFFIX,
            sets,
            params["DEPTH"],
            params["WIDTH"],
            init_file,
            ram_style,
            pumped=pumped,
            high_performance=high_performance,
        )
        core, top = file_names(wrapper.top)
        written = [os.path.join(os.path.dirname(path), core), path]
        for fname, text in zip(written, (wrapper.files[core], wrapper.files[top])):
            with open(fname, "w") as f:
                f.write(text)
        return written

    def dynload_wrapper_spec(self, n_reps: int) -> WrapperSpec:
        """The dynamic loader (the kernel library's infra/dynamic_load_axi)
        replaying the matrix n_reps times: PE weights per beat in on s_axis_0,
        WSIMD weights per beat out on m_axis_0, both padded to whole bytes at
        the pins."""
        return WrapperSpec(
            "infra/dynamic_load_axi",
            self.dynload_params(n_reps),
            [
                Stream("s_axis_0", "s_axis_input", self.dynload_bits),
                Stream("m_axis_0", "m_axis_output", self.beat_bits),
            ],
        )

    def fetch_weights_wrapper_spec(
        self,
        n_reps: int,
        n_layers: int = 1,
        mlo: bool = False,
        address_offset: int = 0,
        base_address: bool = False,
        data_bits: int = DMA_DATA_BITS,
    ) -> WrapperSpec:
        """The weight fetcher (the kernel library's infra/fetch_weights_axi)
        replaying the matrix n_reps times from external memory over the AXI
        master axi_mm, as the stream out0_V; out_done pulses per completed
        transfer. With mlo, the layer index comes from the in_idx0_V stream,
        otherwise layer 0 is fetched and the wrapper has no index pins; with
        base_address, the external memory base comes from the base_address
        input (DDR), otherwise it is 0 (HBM) and the wrapper has no such pin.
        The weights sit at address_offset from the base."""
        ports: list[PortSpec] = [
            Signal("out_done", "done", 1, output=True),
            AxiMaster("axi_mm", "m_axi_weights", FETCH_ADDR_BITS, data_bits, lowercase=True),
        ]
        if base_address:
            ports.append(Signal("base_address", "base_address", FETCH_ADDR_BITS))
        else:
            ports.append(Tie("base_address", FETCH_ADDR_BITS))
        if mlo:
            ports.append(Stream("in_idx0_V", "s_axis_idx", FETCH_IDX_BITS, lowercase=True))
        else:
            ports += [
                Tie("s_axis_idx_tvalid", 1, 1),
                Open("s_axis_idx_tready", 1),
                Tie("s_axis_idx_tdata", FETCH_IDX_BITS),
            ]
        ports.append(Stream("out0_V", "m_axis_output", self.beat_bits, lowercase=True))
        generics: dict[str, int | bool | Bits] = {
            **self.fetch_weights_params(n_reps, data_bits),
            "N_LAYERS": n_layers,
            "ADDRESS_OFFSET": Bits(address_offset, FETCH_ADDR_BITS),
            "EN_MLO": mlo,
            "HAS_BASE_ADDRESS": base_address,
        }
        return WrapperSpec("infra/fetch_weights_axi", generics, ports)

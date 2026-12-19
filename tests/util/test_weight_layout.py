# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""The packers of finn.util.weight_layout against models of their consumers.

Each consumer is modelled from its own source, not from the layout: how it
unpacks a word, which tile it assembles from which beats, and in which order
the dot-product engine applies the tiles to the activations. The results of
the modelled engine must equal the reference product of the logical matrix.

- dotp_axi (RTL): weight beat [PE][SIMD] (TH = 1) or NW beats of WSIMD weights
  collected by dotp_weights_tile and replayed TH times (TH > 1); per channel
  with LANES pixels sharing a beat.
- finn::Dotp (kernel library, HLS): a tensor<TW, PE, SIMD> per beat, or the
  embedded array wgt[tile][pe][simd] with the tile advancing every beat.
- memstream: one line per beat, two half lines per beat when pumped, AXI-lite
  words of 32 bits.
- dynamic_load: writes PE weights per beat to tile nf*SF + sf, lane simd, with
  nf innermost, then simd, then sf; replays the tiles in address order.
- fetch_weights: bus words of DATA_BITS/W elements from the low bits; for
  TH = 1 local_weight_buffer distributes SIMD groups over the PE rows of a
  tile, for TH > 1 the WSIMD groups pass to dotp_weights_tile.
"""

import pytest

import itertools
import numpy as np
import re
from qonnx.core.datatype import DataType

from finn.util.weight_layout import WeightLayout, write_server_wrapper

N_VECTORS = 4


def _decode(word: int, n: int, wdt) -> list:
    """The n elements of a packed word, element 0 at the LSB."""
    bits = wdt.bitwidth()
    out = []
    for i in range(n):
        b = (word >> (i * bits)) & ((1 << bits) - 1)
        if wdt == DataType["BIPOLAR"]:
            out.append(2 * b - 1)
        elif wdt.signed() and b >= 1 << (bits - 1):
            out.append(b - (1 << bits))
        else:
            out.append(b)
    return out


def _random_weights(layout: WeightLayout, rng) -> np.ndarray:
    wdt = layout.wdt
    if wdt == DataType["BIPOLAR"]:
        return rng.choice([-1, 1], size=layout.shape)
    return rng.integers(wdt.min(), wdt.max() + 1, size=layout.shape)


def _engine(layout: WeightLayout, tiles, a: np.ndarray) -> np.ndarray:
    """The dot-product engine fed by an iterator of (PE, SIMD) tiles.

    a holds the vectors: (V, K) dense, (V, R, K) depthwise. Vector group g of
    TH*LANES vectors uses phase g % P. Returns the (V, R) dot products."""
    pe, simd, th, lanes = layout.pe, layout.simd, layout.th, layout.lanes
    group = th * lanes
    y = np.zeros((a.shape[0], layout.rows), dtype=np.int64)
    for g in range(a.shape[0] // group):
        for nf in range(layout.nf):
            for sf in range(layout.sf):
                t = next(tiles)
                for v in range(g * group, (g + 1) * group):
                    for p in range(pe):
                        for s in range(simd):
                            k = sf * simd + s
                            x = a[v, nf * pe + p, k] if layout.depthwise else a[v, k]
                            y[v, nf * pe + p] += t[p][s] * x
    return y


def _reference(layout: WeightLayout, w: np.ndarray, a: np.ndarray) -> np.ndarray:
    w = w.reshape(layout.phases, layout.rows, layout.k)
    group = layout.th * layout.lanes
    y = np.zeros((a.shape[0], layout.rows), dtype=np.int64)
    for v in range(a.shape[0]):
        m = w[(v // group) % layout.phases]
        y[v] = (m * a[v]).sum(-1) if layout.depthwise else m @ a[v]
    return y


def _tiles_from_beats(layout: WeightLayout, beats):
    """dotp_axi's weight path: a tile per beat for TH = 1; for TH > 1
    dotp_weights_tile shifts NW beats of WSIMD weights in, the first beat
    ending up at the LSBs."""
    while True:
        elems = []
        for _ in range(layout.nw):
            elems += next(beats)
        yield [elems[p * layout.simd : (p + 1) * layout.simd] for p in range(layout.pe)]


def _words_to_beats(layout: WeightLayout, words):
    for word in words:
        yield _decode(word, layout.wsimd, layout.wdt)


# configurations: (shape, depthwise, PE, SIMD, TH, LANES, wdt)
CONFIGS = [
    ((4, 6), False, 1, 1, 1, 1, "INT4"),
    ((8, 12), False, 2, 3, 1, 1, "INT8"),
    ((8, 12), False, 4, 6, 1, 1, "BIPOLAR"),
    ((6, 4), False, 3, 2, 1, 1, "UINT3"),
    ((8, 12), False, 2, 3, 4, 1, "INT4"),
    ((8, 6), False, 4, 2, 3, 1, "INT2"),
    ((4, 4), False, 4, 4, 2, 1, "INT5"),
    ((2, 8, 6), False, 2, 3, 1, 1, "INT3"),
    ((3, 4, 6), False, 2, 2, 2, 1, "INT4"),
    ((6, 9), True, 1, 1, 1, 1, "INT4"),
    ((6, 9), True, 3, 3, 1, 1, "INT8"),
    ((6, 9), True, 2, 3, 1, 2, "INT2"),
    ((8, 4), True, 4, 1, 1, 4, "BIPOLAR"),
    ((2, 4, 9), True, 2, 3, 1, 2, "INT6"),
]


def _config_id(cfg) -> str:
    shape, dw, pe, simd, th, lanes, wdt = cfg
    kind = "dw" if dw else "dense"
    return "%s_%s_pe%d_simd%d_th%d_l%d_%s" % (
        kind,
        "x".join(map(str, shape)),
        pe,
        simd,
        th,
        lanes,
        wdt,
    )


@pytest.fixture(params=CONFIGS, ids=[_config_id(c) for c in CONFIGS])
def case(request):
    shape, dw, pe, simd, th, lanes, wdt = request.param
    layout = WeightLayout(shape, pe, simd, DataType[wdt], dw, th, lanes)
    rng = np.random.default_rng(sum(map(ord, _config_id(request.param))))
    w = _random_weights(layout, rng)
    n = N_VECTORS * th * lanes * layout.phases
    ashape = (n, layout.rows, layout.k) if dw else (n, layout.k)
    a = rng.integers(-8, 8, size=ashape)
    return layout, w, a


@pytest.mark.util
def test_weight_layout_geometry(case):
    layout, w, a = case
    assert layout.tiles == layout.phases * (layout.rows // layout.pe) * (layout.k // layout.simd)
    assert layout.nw * layout.wsimd == layout.pe * layout.simd
    assert layout.nw <= max(layout.th, 1)
    assert layout.tile_bits == layout.pe * layout.simd * layout.wdt.bitwidth()
    assert layout.beat_bits_axis % 8 == 0 and 0 <= layout.beat_bits_axis - layout.beat_bits < 8
    assert layout.passes(a.shape[0]) == N_VECTORS


@pytest.mark.util
@pytest.mark.parametrize("form", ["words", "npy"])
def test_weight_layout_stream(case, form):
    """mem_mode external: the stream into dotp_axi or finn::Dotp, in rtlsim as
    packed beats and in cppsim as npy values."""
    layout, w, a = case
    passes = layout.passes(a.shape[0])
    if form == "words":
        words = layout.stream_words(w, passes)
        assert len(words) == passes * layout.beats
        assert max(words) < 1 << layout.beat_bits
        beats = _words_to_beats(layout, words)
    else:
        npy = layout.stream_npy(w, passes)
        assert npy.shape == (1, passes * layout.beats, layout.wsimd)
        beats = (list(map(int, row)) for row in npy[0])
    y = _engine(layout, _tiles_from_beats(layout, beats), a)
    assert (y == _reference(layout, w, a)).all()


@pytest.mark.util
@pytest.mark.parametrize("pumped", [False, True])
def test_weight_layout_memstream(case, pumped):
    """mem_mode internal_decoupled: memstream cycles through its lines; a
    pumped memstream joins two lines, the first as the low half."""
    layout, w, a = case
    lines = layout.memstream_init(w, pumped=pumped)
    if pumped:
        half = (layout.beat_bits + 1) // 2
        assert all(len(x) == (half + 3) // 4 for x in lines)
        vals = [int(x, 16) for x in lines]
        assert max(vals) < 1 << half
        words = [lo | (hi << half) for lo, hi in zip(vals[0::2], vals[1::2])]
    else:
        assert all(len(x) == (layout.beat_bits + 3) // 4 for x in lines)
        words = [int(x, 16) for x in lines]
    assert len(words) == layout.beats
    beats = _words_to_beats(layout, itertools.cycle(words))
    y = _engine(layout, _tiles_from_beats(layout, beats), a)
    assert (y == _reference(layout, w, a)).all()


@pytest.mark.util
def test_weight_layout_memstream_sets(case):
    """MLO: memstream set s starts at line s*DEPTH."""
    layout, w, a = case
    w1 = w[..., ::-1].copy()
    lines = layout.memstream_init([w1, w])
    words = [int(x, 16) for x in lines[layout.beats :]]
    beats = _words_to_beats(layout, itertools.cycle(words))
    y = _engine(layout, _tiles_from_beats(layout, beats), a)
    assert (y == _reference(layout, w, a)).all()


@pytest.mark.util
def test_weight_layout_memstream_runtime(case):
    """Runtime-writeable memstream: line i at AXI-lite word i*stride, low word first."""
    layout, w, a = case
    stride = layout.memstream_word_stride
    assert stride >= (layout.beat_bits + 31) // 32 and stride & (stride - 1) == 0
    flat = layout.memstream_runtime_words(w)
    assert len(flat) == layout.beats * stride
    words = [
        sum(flat[i * stride + j] << (32 * j) for j in range(stride)) for i in range(layout.beats)
    ]
    assert words == [int(x, 16) for x in layout.memstream_init(w)]


@pytest.mark.util
def test_weight_layout_hls_header(case):
    """mem_mode internal_embedded: wgt[tile][pe][simd] from one ROM per PE of
    SIMD weights per word, the tile advancing with every beat and wrapping at
    WMEM."""
    layout, w, a = case
    text = layout.hls_header(w)
    m = re.search(r"static uint64_t const  weights_words\[(\d+)\]\[(\d+)\]\[(\d+)\]", text)
    assert m is not None, text
    assert tuple(map(int, m.groups())) == (layout.pe, layout.tiles, layout.hls_words)
    m = re.search(r"tensor<(\w+(?:<\d+>)?), (\d+)> const operator", text)
    assert m is not None and int(m.group(2)) == layout.simd
    rows = re.findall(r"^\t\t\{([0-9a-fxul, ]+)\},$", text, re.M)
    assert len(rows) == layout.pe * layout.tiles
    words = []
    for row in rows:
        chunks = [int(c.removesuffix("ull"), 16) for c in row.split(", ")]
        assert len(chunks) == layout.hls_words and all(c < 2**64 for c in chunks)
        word = sum(c << (64 * i) for i, c in enumerate(chunks))
        assert word < 2 ** (layout.simd * layout.wdt.bitwidth())
        words.append(_decode(word, layout.simd, layout.wdt))
    # rows in order [pe][tile]
    tiles = [[words[p * layout.tiles + t] for p in range(layout.pe)] for t in range(layout.tiles)]
    y = _engine(layout, itertools.cycle(tiles), a)
    assert (y == _reference(layout, w, a)).all()


@pytest.mark.util
@pytest.mark.parametrize("data_bits", [64, 256])
def test_weight_layout_ddr_image(case, data_bits):
    """mem_mode external_mem: fetch_weights reads layer 1 of two, DATA_BITS/W
    elements per bus word from its low bits, and assembles the tiles in its
    local weight buffer (TH = 1) or in dotp_weights_tile (TH > 1)."""
    layout, w, a = case
    wbits = layout.wdt.bitwidth()
    dma_pe = data_bits // wbits
    w0 = np.full_like(w, layout.wdt.min())
    image = layout.ddr_image([w0, w], data_bits)
    assert len(image) == 2 * layout.ddr_words(data_bits)
    assert layout.ddr_layer_bytes(data_bits) * 8 == layout.ddr_words(data_bits) * data_bits
    assert max(image) < 1 << (dma_pe * wbits)
    # the DMA of layer 1 from LAYER_OFFS on, cropped to MH*MW elements by vpc
    n = layout.fetch_weights_params(1, data_bits)
    n_elems = n["MH"] * n["MW"]
    offs = layout.ddr_layer_bytes(data_bits) // (data_bits // 8)
    elems = []
    for word in image[offs : offs + layout.ddr_words(data_bits)]:
        elems += _decode(word, dma_pe, layout.wdt)
    elems = elems[:n_elems]
    g = layout.fetch_simd
    groups = [elems[i : i + g] for i in range(0, n_elems, g)]
    if layout.th == 1:
        # local_weight_buffer: PE consecutive SIMD groups form the rows of a tile
        tiles = [
            [groups[t * layout.pe + p] for p in range(layout.pe)]
            for t in range(len(groups) // layout.pe)
        ]
        feed = itertools.cycle(tiles)
    else:
        feed = _tiles_from_beats(layout, itertools.cycle(groups))
    y = _engine(layout, feed, a)
    assert (y == _reference(layout, w, a)).all()


@pytest.mark.util
def test_weight_layout_dynload(case):
    """mem_mode dynamic: dynamic_load writes beat (k, nf) to tile nf*SF + k//SIMD,
    lane k%SIMD, and replays the tiles in address order through dwc_axi
    (TH > 1: WSIMD weights per beat, from the LSBs)."""
    layout, w, a = case
    if layout.depthwise or layout.phases > 1:
        with pytest.raises(ValueError):
            layout.dynload_stream(w)
        return
    params = layout.dynload_params(layout.passes(a.shape[0]))
    sf_n, nf_n = params["MW"] // params["SIMD"], params["MH"] // params["PE"]
    words = layout.dynload_words(w)
    assert len(words) == layout.k * layout.nf
    assert max(words) < 1 << layout.dynload_bits
    ram = [[None] * layout.simd for _ in range(sf_n * nf_n)]
    it = iter(words)
    for sf in range(sf_n):
        for s in range(layout.simd):
            for nf in range(nf_n):
                ram[nf * sf_n + sf][s] = _decode(next(it), layout.pe, layout.wdt)
    # odat[pe][simd] = RAM[simd][pe]
    tiles = [[[t[s][p] for s in range(layout.simd)] for p in range(layout.pe)] for t in ram]
    flat = []
    for _ in range(params["N_REPS"]):
        for t in tiles:
            e = [x for row in t for x in row]
            flat += [e[i : i + params["WSIMD"]] for i in range(0, len(e), params["WSIMD"])]
    y = _engine(layout, _tiles_from_beats(layout, iter(flat)), a)
    assert (y == _reference(layout, w, a)).all()
    assert (layout.dynload_stream(w) == np.asarray(w).T.reshape(-1, layout.pe)).all()


@pytest.mark.util
@pytest.mark.parametrize(
    "kwargs",
    [
        dict(shape=(6, 4), pe=4, simd=1, wdt=DataType["INT4"]),
        dict(shape=(4, 6), pe=1, simd=4, wdt=DataType["INT4"]),
        dict(shape=(4, 6), pe=1, simd=1, wdt=DataType["INT4"], depthwise=True, th=2),
        dict(shape=(4, 6), pe=1, simd=1, wdt=DataType["INT4"], lanes=2),
        dict(shape=(4, 6), pe=1, simd=1, wdt=DataType["FLOAT32"]),
        dict(shape=(4,), pe=1, simd=1, wdt=DataType["INT4"]),
    ],
)
def test_weight_layout_invalid(kwargs):
    with pytest.raises(ValueError):
        WeightLayout(**kwargs)


@pytest.mark.util
def test_weight_layout_value_checks():
    layout = WeightLayout((2, 2), 1, 1, DataType["INT2"], th=1)
    with pytest.raises(ValueError):
        layout.get_tiles(np.array([[2, 0], [0, 0]]))
    with pytest.raises(ValueError):
        layout.get_tiles(np.zeros((2, 3)))
    with pytest.raises(ValueError):
        WeightLayout((2, 2, 2), 1, 1, DataType["INT2"]).passes(3)


@pytest.mark.util
def test_weight_layout_hls_words():
    """PE words wider than 64 bits span several words, the least significant
    first; the words are integer literals (no string constructors). No
    ap_uint is wider than the SIMD weights of a PE."""
    layout = WeightLayout((2, 9), 2, 9, DataType["UINT8"])
    text = layout.hls_header(np.arange(1, 19).reshape(2, 9))
    assert layout.hls_words == 2 and '"' not in text
    assert "\t\t{0x807060504030201ull, 0x9ull}," in text
    assert "\t\t{0x11100f0e0d0c0b0aull, 0x12ull}," in text
    assert max(map(int, re.findall(r"ap_uint<(\d+)>", text))) == 128


@pytest.mark.util
def test_weight_layout_wrappers(tmp_path):
    """The memstream wrapper takes every template parameter from the layout."""
    layout = WeightLayout((8, 12), 2, 3, DataType["INT4"], th=3)
    path = str(tmp_path / "m.v")
    memstream_core, _ = layout.write_memstream_wrapper("x", path, "init.dat", pumped=True)
    with open(path) as f:
        text = f.read()
    assert re.search(r"\$[A-Z_]+\$", text) is None
    # the memstream's generics are in the core of its wrapper
    assert ".WIDTH(%d)," % layout.beat_bits in open(memstream_core).read()


@pytest.mark.util
def test_weight_layout_dynload_wrapper(tmp_path):
    """The dynamic loader's wrapper takes its generics from the layout: PE
    weights per input beat, WSIMD per output beat, both padded to bytes."""
    layout = WeightLayout((8, 12), 2, 3, DataType["INT3"])
    spec = layout.dynload_wrapper_spec(5)
    wrapper = write_server_wrapper("x_dynamic_load_wrapper", spec, str(tmp_path))
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "x_dynamic_load_wrapper.v",
        "x_dynamic_load_wrapper_core.sv",
    ]
    assert spec.kernel == "infra/dynamic_load_axi"
    assert wrapper.generics == {k: str(v) for k, v in layout.dynload_params(5).items()}
    assert wrapper.generics["WSIMD"] == str(layout.wsimd) and wrapper.generics["N_REPS"] == "5"
    widths = {(p.pin, p.width, p.pin_width) for p in wrapper.ports}
    # 2 weights of 3 bits in, a tile of 6 out
    assert widths == {("s_axis_0", 6, 8), ("m_axis_0", 18, 24)}


@pytest.mark.util
@pytest.mark.parametrize("mlo", [False, True])
@pytest.mark.parametrize("base_address", [False, True])
def test_weight_layout_fetch_weights_wrapper(tmp_path, mlo, base_address):
    """The weight fetcher's wrapper takes its generics from the layout; the
    index stream is a pin with MLO and the base address one where it is
    given, each otherwise tied inside the wrapper, its top ignoring it."""
    layout = WeightLayout((8, 12), 2, 3, DataType["INT4"], th=3)
    spec = layout.fetch_weights_wrapper_spec(
        5, 4, mlo=mlo, address_offset=1 << 40, base_address=base_address
    )
    wrapper = write_server_wrapper("x_fetch_weights_wrapper", spec, str(tmp_path))
    assert spec.kernel == "infra/fetch_weights_axi"
    params = {k: str(v) for k, v in layout.fetch_weights_params(5).items()}
    assert params.items() <= wrapper.generics.items()
    assert wrapper.generics["N_LAYERS"] == "4"
    assert wrapper.generics["ADDRESS_OFFSET"] == "64'h10000000000"
    assert wrapper.generics["EN_MLO"] == ("1'b1" if mlo else "1'b0")
    assert wrapper.generics["HAS_BASE_ADDRESS"] == ("1'b1" if base_address else "1'b0")
    pins = {p.pin: p for p in wrapper.pins}
    assert ("in_idx0_V_tdata" in pins) == mlo and ("base_address" in pins) == base_address
    assert pins["out0_V_tdata"].pin_width == 8 and pins["axi_mm_araddr"].pin_width == 64
    tied = {t.port: t.value for t in wrapper.ties}
    expected = {} if base_address else {"base_address": "64'h0"}
    if not mlo:
        expected |= {"s_axis_idx_tvalid": "1'h1", "s_axis_idx_tready": None}
        expected |= {"s_axis_idx_tdata": "16'h0"}
    assert tied == expected

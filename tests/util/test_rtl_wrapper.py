# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Verilog wrappers of the kernel library's canonical tops, rendered from data.

The wrappers here are of real tops of the kernel library (the finnlib resource):
each is checked against the top's own declaration, every port connected in its
direction and at the width the top declares for the wrapper's generics, and every
parameter one the top declares, those without a default given.
"""
import pytest

import numpy as np
import re
from collections.abc import Callable
from dataclasses import dataclass
from onnx import TensorProto, helper
from pathlib import Path
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.util.basic import qonnx_make_model
from typing import Any

from finn.custom_op.fpgadataflow.rtl.crop_rtl import Crop_rtl
from finn.custom_op.fpgadataflow.rtl.dotprod_rtl import DotProd_rtl
from finn.custom_op.fpgadataflow.rtl.elementwise_binary_rtl import (
    ElementwiseAdd_rtl,
    ElementwiseMul_rtl,
    ElementwiseSub_rtl,
)
from finn.custom_op.fpgadataflow.rtl.finn_loop import FINNLoop
from finn.custom_op.fpgadataflow.rtl.hwwhere_rtl import HWWhere_rtl
from finn.custom_op.fpgadataflow.rtl.inner_shuffle_rtl import InnerShuffle_rtl
from finn.util import finnlib, memstream
from finn.util.memstream import memstream_wrapper
from finn.util.rtl_wrapper import (
    AxiLite,
    AxiMaster,
    Bits,
    Clk2x,
    Open,
    Pin,
    Port,
    Raw,
    Signal,
    Stream,
    Tie,
    Tied,
    Wrapper,
    WrapperSpec,
    emit_wrapper,
    render,
)
from finn.util.weight_layout import WeightLayout, write_server_wrapper

pytestmark = pytest.mark.util

_IDENT = re.compile(r"[A-Za-z_]\w*")


def _balanced(text: str, i: int) -> tuple[str, int]:
    """The text inside the parentheses opening at text[i], and the index after them."""
    depth = 0
    for j in range(i, len(text)):
        depth += {"(": 1, ")": -1}.get(text[j], 0)
        if depth == 0:
            return text[i + 1 : j], j + 1
    raise ValueError("unbalanced parentheses")


def _items(text: str) -> list[str]:
    """Comma-separated items at nesting depth 0."""
    items, depth, start = [], 0, 0
    for j, c in enumerate(text):
        depth += {"(": 1, "[": 1, "{": 1, ")": -1, "]": -1, "}": -1}.get(c, 0)
        if c == "," and depth == 0:
            items.append(text[start:j])
            start = j + 1
    items.append(text[start:])
    return [i.strip() for i in items if i.strip()]


# SystemVerilog constant expressions of the tops' headers, evaluated here as the
# language defines them for the integers they use.
_TOKEN = re.compile(
    r"\s*(\d*'[sS]?[bBoOdDhH][0-9a-fA-F_]+|\d[\d_]*|int'|'\{|\$?[A-Za-z_]\w*|\"[^\"]*\""
    r"|\*\*|<<|>>|<=|>=|==|!=|&&|\|\||[-+*/%()?:<>!~\[\]{},])"
)
_BINARY = {"||": 1, "&&": 2, "==": 3, "!=": 3, "<": 4, "<=": 4, ">": 4, ">=": 4}
_BINARY |= {"<<": 5, ">>": 5, "+": 6, "-": 6, "*": 7, "/": 7, "%": 7, "**": 8}


def _apply(op: str, a: int, b: int) -> int:
    if op in ("/", "%"):
        q = abs(a) // abs(b) * (1 if (a < 0) == (b < 0) else -1)  # truncated
        return q if op == "/" else a - q * b
    return int(
        {
            "||": lambda: bool(a or b),
            "&&": lambda: bool(a and b),
            "==": lambda: a == b,
            "!=": lambda: a != b,
            "<": lambda: a < b,
            "<=": lambda: a <= b,
            ">": lambda: a > b,
            ">=": lambda: a >= b,
            "<<": lambda: a << b,
            ">>": lambda: a >> b,
            "+": lambda: a + b,
            "-": lambda: a - b,
            "*": lambda: a * b,
            "**": lambda: a**b,
        }[op]()
    )


@dataclass(frozen=True)
class _Fill:
    """An array of one value in every element, ``'{default: value}``."""

    value: Any

    def __getitem__(self, index: int) -> Any:
        return self.value


def _evaluate(text: str, name: Callable[[str], Any]) -> Any:
    """The value of a constant expression, its identifiers' values by ``name``:
    integers, strings, and arrays (assignment patterns, indexed as declared
    ``[N]``, element 0 first)."""
    text = text.strip()
    tokens, i = [], 0
    while i < len(text):
        m = _TOKEN.match(text, i)
        assert m, "cannot read %r" % text[i:]
        tokens.append(m.group(1))
        i = m.end()
    pos = 0

    def take(expected: str | None = None) -> str:
        nonlocal pos
        token = tokens[pos]
        assert expected is None or token == expected, (expected, text)
        pos += 1
        return token

    def peek() -> str | None:
        return tokens[pos] if pos < len(tokens) else None

    def ternary() -> Any:
        cond = binary(1)
        if peek() != "?":
            return cond
        take("?")
        a = ternary()
        take(":")
        b = ternary()
        return a if cond else b

    def binary(least: int) -> Any:
        value = unary()
        while (op := peek()) in _BINARY and _BINARY[op] >= least:
            take()
            value = _apply(op, value, binary(_BINARY[op] + (op != "**")))
        return value

    def unary() -> Any:
        token = take()
        if token in ("-", "+", "!", "~"):
            v = unary()
            return {"-": -v, "+": v, "!": int(not v), "~": ~v}[token]
        value = primary(token)
        while peek() == "[":
            take("[")
            value = value[ternary()]
            take("]")
        return value

    def primary(token: str) -> Any:
        if token == "'{":
            if peek() == "default":
                take("default")
                take(":")
                fill = _Fill(ternary())
                take("}")
                return fill
            items = [ternary()]
            while (sep := take()) == ",":
                items.append(ternary())
            assert sep == "}", text
            return items
        if token.startswith('"'):
            return token[1:-1]
        if token in ("(", "int'"):
            if token == "int'":
                take("(")
            v = ternary()
            take(")")
            return v
        if token == "$clog2":
            take("(")
            v = ternary()
            take(")")
            return max(0, (v - 1).bit_length())
        if "'" in token:
            size, literal = token.split("'")
            literal = literal.lstrip("sS")
            return int(
                literal[1:].replace("_", ""), {"b": 2, "o": 8, "d": 10, "h": 16}[literal[0].lower()]
            )
        if token[0].isdigit():
            return int(token.replace("_", ""))
        return name(token)

    value = ternary()
    assert pos == len(tokens), "left over in %r" % text
    return value


@dataclass
class _Top:
    """A canonical top's header: its parameters (name: default or None), the
    localparams of its header (name: expression) and its ports (name: direction
    and packed ranges)."""

    params: dict[str, str | None]
    local: dict[str, str]
    ports: dict[str, tuple[str, list[tuple[str, str]]]]

    def widths(self, given: dict[str, str]) -> dict[str, tuple[str, int]]:
        """Each port's direction and width, for the parameters given (as rendered)."""
        values: dict[str, Any] = {}

        def name(n: str) -> Any:
            if n not in values:
                text = given.get(n, self.params.get(n) or self.local.get(n))
                assert text is not None, "%s has no value" % n
                values[n] = _evaluate(text, name)
            return values[n]

        result = {}
        for port, (direction, ranges) in self.ports.items():
            width = 1
            for msb, lsb in ranges:
                width *= abs(_evaluate(msb, name) - _evaluate(lsb, name)) + 1
            result[port] = (direction, width)
        return result


def _range_bounds(text: str) -> tuple[str, str]:
    """``msb:lsb`` of a packed range, split at the colon no ``?`` claims."""
    pending = 0
    for j, c in enumerate(text):
        if c == "?":
            pending += 1
        elif c == ":" and pending:
            pending -= 1
        elif c == ":":
            return text[:j], text[j + 1 :]
    raise ValueError("no range in [%s]" % text)


def _declared(kernel: str) -> _Top:
    """A canonical top's header, read from its source in the library."""
    module = kernel.rsplit("/", 1)[1]
    text = Path(finnlib.rtl_root(), kernel + ".sv").read_text()
    text = re.sub(r"/\*.*?\*/", "", re.sub(r"//[^\n]*", "", text), flags=re.S)
    i = text.index("module %s" % module) + len("module %s" % module)
    top = _Top({}, {}, {})
    if text[i:].lstrip().startswith("#"):
        inner, i = _balanced(text, text.index("(", i))
        for item in _items(inner):
            decl, _, default = item.partition("=")
            name = _IDENT.findall(re.sub(r"\[[^\]]*\]", "", decl))[-1]
            if decl.startswith("localparam"):
                top.local[name] = default
            else:
                top.params[name] = default or None
    inner, _ = _balanced(text, text.index("(", i))
    for item in _items(inner):
        ranges = [_range_bounds(r) for r in re.findall(r"\[([^\]]*)\]", item)]
        decl = re.sub(r"\[[^\]]*\]", "", item)
        top.ports[_IDENT.findall(decl)[-1]] = (decl.split()[0], ranges)
    return top


def _instance(wrapper: Wrapper) -> tuple[set[str], set[str]]:
    """The parameters the core sets (under any macro) and the ports it connects."""
    core = wrapper.files[wrapper.top + "_core.sv"]
    head, ports = core.split("%s #(" % wrapper.module)[1].split(") impl (")
    return set(re.findall(r"\.(\w+)\(", head)), set(re.findall(r"\.(\w+)\(", ports))


def _check(wrapper: Wrapper) -> None:
    """The wrapper instantiates its kernel's top as the top declares itself: the
    parameters, and every port, connected in its direction at its width."""
    top = _declared(wrapper.kernel)
    assigned, connected = _instance(wrapper)
    params = set(top.params)
    assert assigned <= params, "parameters the top lacks: %s" % (assigned - params)
    required = {p for p, default in top.params.items() if default is None}
    assert required <= assigned, "parameters left without a value: %s" % (required - assigned)
    assert connected == set(top.ports), "ports %s" % (connected ^ set(top.ports))
    # the values the core gives outside any macro, or under one where only that sets it
    given = {n: v for g in wrapper.sim_generics.values() for n, v in g.items()}
    widths = top.widths(given | wrapper.generics)
    bound = [(p.port, p.output, p.top_width) for p in wrapper.pins if p.port is not None]
    bound += [(t.port, t.output, t.width) for t in wrapper.ties]
    for port, output, width in bound:
        assert widths[port] == ("output" if output else "input", width), (port, widths[port])


# ----------------------------------------------------------------------------
# Literals


def test_literals_state_their_type_and_width():
    assert render(True) == "1'b1" and render(np.bool_(False)) == "1'b0"
    assert render(7) == "7" and render(-3) == "-3" and render(np.int64(5)) == "5"
    assert render(Bits(1 << 40, 64)) == "64'h10000000000"
    assert render(Bits(-1, 8)) == "8'hff" and render(Bits(-128, 8)) == "8'h80"
    assert render(Bits(255, 8)) == "8'hff"
    assert render("lt") == '"lt"' and render('a"b\\') == '"a\\"b\\\\"'
    # control characters and other bytes as octal escapes: one line per literal
    assert render("a\nb\té") == '"a\\012b\\011\\303\\251"'
    assert render(Raw("logic [7:0]")) == "logic [7:0]"
    assert render([[1, 2], (3, 4)]) == "'{'{1, 2}, '{3, 4}}"
    # float32 values as the shortest decimal that is exactly the same shortreal
    scales = np.array([[0.1, 2.5]], dtype=np.float32)
    text = render(scales)
    assert text == "'{'{1.0e-01, 2.5e+00}}"
    assert np.float32(float(text[4:11])) == scales[0, 0]
    assert float(render(0.1)) == 0.1


@pytest.mark.parametrize("value", [1 << 32, -(1 << 31) - 1, float("nan"), [], object()])
def test_values_without_a_safe_literal_are_refused(value):
    with pytest.raises((ValueError, TypeError)):
        render(value)


@pytest.mark.parametrize("value", [-129, 256])
def test_sized_literals_hold_their_value(value):
    with pytest.raises(ValueError):
        Bits(value, 8)


# ----------------------------------------------------------------------------
# Real tops of the library

CROP = {"H": 4, "W": 5, "CF": 2, "DATA_WIDTH": 12, "CROP_N": 1, "CROP_E": 0, "CROP_S": 1}
CROP_STREAMS = [Stream("in0_V", "s_axis_input", 12), Stream("out0_V", "m_axis_output", 12)]


def test_crop_streams_are_padded_to_bytes_at_the_pins():
    w = emit_wrapper("crop_0", "shape/crop_axi", CROP | {"CROP_W": 2}, CROP_STREAMS)
    _check(w)
    core, top = w.files["crop_0_core.sv"], w.files["crop_0.v"]
    # the Verilog top states every pin's width as a number, padded to bytes
    assert "input [15:0] in0_V_TDATA," in top and "output [15:0] out0_V_TDATA," in top
    assert '"ASSOCIATED_BUSIF in0_V:out0_V, ASSOCIATED_RESET ap_rst_n"' in top
    # inputs truncated to the top's width, outputs zero-extended from it
    assert ".s_axis_input_tdata(in0_V_TDATA[11:0])" in core
    assert "assign out0_V_TDATA = {4'd0, out0_V_TDATA_top};" in core
    assert ".m_axis_output_tdata(out0_V_TDATA_top)" in core
    assert re.search(r"crop_axi #\(\n\t\t\.H\(4\),\n\t\t\.W\(5\),", core)
    assert w.ports == (
        Port("in0_V", "s_axis", "s_axis_input", 12, 16),
        Port("out0_V", "m_axis", "m_axis_output", 12, 16),
    )


@pytest.mark.parametrize("width, repetitions", [(8, 1), (16, 3)])
def test_stream_tap_connects_all_three_streams_at_the_same_width(width, repetitions):
    w = emit_wrapper(
        "tap_0",
        "infra/stream_tap_axi",
        {"DATA_WIDTH": width, "TAP_REP": repetitions},
        [
            Stream("s_axis_0", "s_axis_input", width),
            Stream("m_axis_0", "m_axis_output", width),
            Stream("m_axis_1", "m_axis_tap", width),
        ],
    )
    _check(w)
    assert [(p.pin, p.output, p.pin_width) for p in w.pins if p.pin.endswith("_TDATA")] == [
        ("s_axis_0_TDATA", False, width),
        ("m_axis_0_TDATA", True, width),
        ("m_axis_1_TDATA", True, width),
    ]


@pytest.mark.parametrize("base_width, address_width", [(64, 3), (32, 2)])
def test_address_config_connects_axilite_and_the_base_address(base_width, address_width):
    w = emit_wrapper(
        "address_0",
        "infra/address_config_axi",
        {"BASE_ADDR_BITS": base_width},
        [AxiLite(address_width), Signal("base_address", "base_address", base_width, output=True)],
    )
    _check(w)
    pins = {p.pin: p for p in w.pins}
    assert pins["s_axilite_AWADDR"].pin_width == address_width
    assert pins["s_axilite_ARADDR"].pin_width == address_width
    assert pins["base_address"] == Pin("base_address", "base_address", True, base_width, base_width)


def test_layernorm_sets_its_simulation_generic_under_finn_simulation():
    w = emit_wrapper(
        "ln_0",
        "nonlin/layernorm_axi",
        {"N": 48, "SIMD": 2, "NUM_RSQRT_REFINEMENTS": 1},
        [Stream("in0_V", "s_axis_input", 64), Stream("out0_V", "m_axis_output", 64)],
        {"FORCE_BEHAVIORAL": True},
    )
    _check(w)
    assert (
        "`ifdef FINN_SIMULATION\n\t\t.FORCE_BEHAVIORAL(1'b1),\n`endif\n" in w.files["ln_0_core.sv"]
    )
    assert w.sim_generics == {"FINN_SIMULATION": {"FORCE_BEHAVIORAL": "1'b1"}}


def test_a_generic_set_otherwise_in_simulation_keeps_its_value_elsewhere():
    w = emit_wrapper(
        "f_0",
        "infra/fifo_axi",
        {"DEPTH": 32, "DATA_WIDTH": 8, "GAUGE": False},
        [Stream("in0_V", "s_axis_input", 8), Stream("out0_V", "m_axis_output", 8)],
        {"GAUGE": True},
    )
    assert "`ifdef FINN_SIMULATION\n\t\t.GAUGE(1'b1),\n`else\n\t\t.GAUGE(1'b0),\n`endif\n" in (
        w.files["f_0_core.sv"]
    )
    assert w.files["f_0_core.sv"].count(".GAUGE(") == 2


def test_requant_takes_typed_arrays_and_byte_aligned_streams_straight():
    scales = np.array([[0.5, 0.25], [1.5, 2.0], [0.125, 3.0]], dtype=np.float32)  # [PE][CF]
    w = emit_wrapper(
        "rq_0",
        "nonlin/requant_axi",
        {"VERSION": 2, "K": 4, "N": 4, "C": 6, "PE": 3, "SCALES": scales, "BIASES": -scales}
        | {"SIGNED_OUT": False, "SIGNED_IN": True},
        [
            Stream("in0_V", "s_axis", 12, top_width=16),
            Stream("out0_V", "m_axis", 12, top_width=16),
        ],
    )
    _check(w)
    core = w.files["rq_0_core.sv"]
    assert ".SCALES('{'{5.0e-01, 2.5e-01}, '{1.5e+00, 2.0e+00}, '{1.25e-01, 3.0e+00}})" in core
    assert ".s_axis_tdata(in0_V_TDATA)" in core and ".m_axis_tdata(out0_V_TDATA)" in core
    assert "_top" not in core
    assert w.ports[0] == Port("in0_V", "s_axis", "s_axis", 12, 16)


def test_a_stream_states_its_direction_where_its_name_does_not():
    w = emit_wrapper(
        "rq_0",
        "nonlin/requant_axi_decoupled",
        {"VERSION": 2, "K": 4, "N": 4, "C": 6, "PE": 3, "SHIFT_MIN": 0, "SHIFT_MAX": 20},
        [
            Stream("in0_V", "s_axis", 12, top_width=16),
            # a lane of scale 25, shift 5 (0..20) and bias 29 bits, for each of 3 PEs
            Stream("s_params_V", "s_params", 177, top_width=184, output=False),
            Stream("out0_V", "m_axis", 12, top_width=16),
        ],
    )
    _check(w)
    assert w.ports[1] == Port("s_params_V", "s_axis", "s_params", 177, 184)
    top = w.files["rq_0.v"]
    assert "input [183:0] s_params_V_TDATA," in top and "output s_params_V_TREADY," in top
    assert '"ASSOCIATED_BUSIF in0_V:s_params_V:out0_V, ' in top
    assert ".s_params_tdata(s_params_V_TDATA)" in w.files["rq_0_core.sv"]


def test_a_top_without_clock_keeps_the_pins_and_leaves_them_unconnected():
    w = emit_wrapper(
        "r_0",
        "infra/passthru_axi",
        {"DATA_WIDTH": 8},
        [Stream("in0_V", "s_axis", 8), Stream("out0_V", "m_axis", 8)],
        clocked=False,
    )
    _check(w)
    top = w.files["r_0.v"]
    assert "input ap_clk," in top and "input ap_rst_n," in top
    assert '"ASSOCIATED_BUSIF in0_V:out0_V, ASSOCIATED_RESET ap_rst_n"' in top
    with pytest.raises(ValueError):
        emit_wrapper("r_0", "infra/passthru_axi", {"DATA_WIDTH": 8}, [Clk2x()], clocked=False)


def test_tlast_is_a_pin_of_the_stream():
    w = emit_wrapper(
        "lm_0",
        "infra/lastmarker_axi",
        {"DIRECTION_OUT": True, "NUM_ITERS": 4, "DATA_WIDTH": 12},
        [
            Stream("in0_V", "s_axis", 12, top_width=16, last=True),
            Stream("out0_V", "m_axis", 12, top_width=16, last=True),
        ],
    )
    _check(w)
    top = w.files["lm_0.v"]
    assert "input in0_V_TLAST," in top and "output out0_V_TLAST\n" in top
    assert ".m_axis_tlast(out0_V_TLAST)" in w.files["lm_0_core.sv"]


def test_axilite_and_the_doubled_clock():
    w = emit_wrapper(
        "ms_0",
        "infra/memstream_axi_ap",
        {"SETS": 1, "DEPTH": 64, "WIDTH": 36, "INIT_FILE": "/data/memblock.dat"}
        | {"RAM_STYLE": "auto", "PUMPED_MEMORY": False, "HIGH_PERFORMANCE": True},
        [
            Clk2x(),
            # 64 entries of two words: 7 bits of word address, 2 of byte
            AxiLite(addr_width=9),
            # one bit of set index, rounded to a byte by the top
            Stream("s_axis_0", "s_axis_set", 1, top_width=8, lowercase=True),
            Stream("m_axis_0", "m_axis_output", 36, top_width=40, lowercase=True),
        ],
    )
    _check(w)
    core, top = w.files["ms_0_core.sv"], w.files["ms_0.v"]
    assert '"ASSOCIATED_BUSIF s_axilite:s_axis_0:m_axis_0, ASSOCIATED_RESET ap_rst_n"' in top
    assert "input ap_clk2x," in top and ".ap_clk2x(ap_clk2x)" in core
    assert "input [8:0] s_axilite_AWADDR," in top and "input [2:0] s_axilite_ARPROT," in top
    assert "input [7:0] s_axis_0_tdata," in top and "output [39:0] m_axis_0_tdata" in top
    assert ".s_axis_set_tdata(s_axis_0_tdata)" in core
    assert [p.kind for p in w.ports] == ["clk2x", "axilite", "s_axis", "m_axis"]


@pytest.mark.parametrize("th, output_bits", [(1, 18), (3, 6)], ids=["whole_tile", "split_tile"])
def test_dynamic_loader_spec_matches_the_library_header(
    tmp_path: Path, th: int, output_bits: int
) -> None:
    """Check the real loader's formals, directions and widths for sub-byte weights."""
    layout = WeightLayout((8, 12), 2, 3, DataType["INT3"], th=th)
    wrapper = write_server_wrapper(
        "dynamic_load_wrapper", layout.dynload_wrapper_spec(5), str(tmp_path)
    )
    _check(wrapper)
    data = {p.port: p for p in wrapper.pins if p.port is not None and p.port.endswith("_tdata")}
    assert data["s_axis_input_tdata"].top_width == 6
    assert data["m_axis_output_tdata"].top_width == output_bits


# External-memory address offsets. As an unsized literal, 2^31 is a negative 32-bit
# integer, sign-extended to 64 bits, and an offset above 32 bits keeps its low 32 bits.
ADDRESS_OFFSETS = pytest.mark.parametrize(
    "address_offset",
    [1 << 31, (1 << 40) + 0x20, 1 << 40],
    ids=["bit_31", "above_32_bits", "bit_40"],
)


def _rendered_address_offset(core: str) -> tuple[int, int]:
    """The width and value of the ADDRESS_OFFSET a wrapper's core passes its kernel."""
    offset = re.search(r"\.ADDRESS_OFFSET\((\d+)'h([0-9a-f]+)\)", core)
    assert offset is not None, "ADDRESS_OFFSET must be a sized literal"
    return int(offset[1]), int(offset[2], 16)


@ADDRESS_OFFSETS
def test_external_memory_weight_fetcher_preserves_a_64_bit_address_offset(
    tmp_path: Path, address_offset: int
) -> None:
    """The node's external-memory server emits its offset as given, a sized literal."""
    node = helper.make_node(
        "DotProd_rtl",
        ["inp", "weights"],
        ["out"],
        domain="finn.custom_op.fpgadataflow.rtl",
        name="dotprod_0",
        Kind="fc",
        IFMChannels=12,
        OFMChannels=8,
        PE=2,
        SIMD=3,
        TH=3,
        inputDataType="INT3",
        weightDataType="INT3",
        outputDataType="INT16",
        mem_mode="external_mem",
        address_offset=address_offset,
        code_gen_dir_ipgen=str(tmp_path),
    )
    DotProd_rtl(node).generate_infra_hdl("xczu7ev-ffvc1156-2-e", 5.0)
    core = (tmp_path / "dotprod_0_fetch_weights_wrapper_core.sv").read_text()
    assert _rendered_address_offset(core) == (64, address_offset)


@ADDRESS_OFFSETS
def test_the_loop_controller_preserves_a_64_bit_address_offset(
    tmp_path: Path, address_offset: int
) -> None:
    """The loop's controller emits the offset of its intermediate frames as given."""
    body = helper.make_graph(
        [
            helper.make_node(
                "DotProd_rtl",
                ["data", "weights"],
                ["result"],
                domain="finn.custom_op.fpgadataflow.rtl",
                name="dotp",
                backend="fpgadataflow",
                Kind="fc",
                IFMChannels=16,
                OFMChannels=16,
                PE=2,
                SIMD=2,
                inputDataType="INT8",
                weightDataType="INT8",
                outputDataType="INT8",
            )
        ],
        "body",
        [helper.make_tensor_value_info("data", TensorProto.FLOAT, [1, 16])],
        [helper.make_tensor_value_info("result", TensorProto.FLOAT, [1, 16])],
    )
    node = helper.make_node(
        "FINNLoop",
        ["data"],
        ["result"],
        domain="finn.custom_op.fpgadataflow.rtl",
        name="loop",
        body=body,
        iteration=3,
        inputDataType="INT8",
        outputDataType="INT8",
        address_offset=address_offset,
        code_gen_dir_ipgen=str(tmp_path),
    )
    model = ModelWrapper(qonnx_make_model(helper.make_graph([node], "model", [], [])))
    wrapper = FINNLoop(node).generate_wrapper(model, "xc7z020clg400-1", 5.0)
    core = (tmp_path / (wrapper.top + "_core.sv")).read_text()
    assert _rendered_address_offset(core) == (64, address_offset)


def test_an_axi_master_side_band_signals_and_lower_case_pins():
    w = emit_wrapper(
        "fw_0",
        "infra/fetch_weights_axi",
        {"MW": 64, "MH": 32, "PE": 4, "SIMD": 8, "N_REPS": 1, "WEIGHT_WIDTH": 4}
        | {"N_LAYERS": 64, "DATA_BITS": 256, "ADDRESS_OFFSET": Bits(0x1_0000_0000, 64)}
        | {"EN_MLO": True, "HAS_BASE_ADDRESS": True},
        [
            AxiMaster("axi_mm", "m_axi_weights", 64, 256, lowercase=True),
            Stream("in_idx0_V", "s_axis_idx", 16, lowercase=True),
            Stream("out0_V", "m_axis_output", 128, lowercase=True),
            Signal("base_address", "base_address", 64),
            Signal("out_done", "done", 1, output=True),
        ],
    )
    _check(w)
    core, top = w.files["fw_0_core.sv"], w.files["fw_0.v"]
    assert '"ASSOCIATED_BUSIF axi_mm:in_idx0_V:out0_V, ASSOCIATED_RESET ap_rst_n"' in top
    assert (
        '"xilinx.com:interface:aximm:1.0 axi_mm ARADDR" *)\n\toutput [63:0] axi_mm_araddr,' in top
    )
    assert "input [255:0] axi_mm_rdata," in top and "output [31:0] axi_mm_wstrb," in top
    assert ".m_axi_weights_ARADDR(axi_mm_araddr)" in core
    assert "input [15:0] in_idx0_V_tdata," in top and ".s_axis_idx_tdata(in_idx0_V_tdata)" in core
    assert ".base_address(base_address)" in core and ".done(out_done)" in core
    assert ".ADDRESS_OFFSET(64'h100000000)" in core
    assert [p.kind for p in w.ports] == ["aximm", "s_axis", "m_axis", "ap_none", "ap_none"]


LOOP = {"FM_ELEMS": 64, "N_LAYERS": 4, "ELEM_BITS": 8, "ILEN_BITS": 32, "OLEN_BITS": 24}
LOOP |= {"DATA_BITS": 256, "N_OUTSTANDING_DMAS": 4}
LOOP_PORTS = [
    AxiMaster("m_axi_intermediate_frame", "m_axi_intermediate_frame", 64, 256, lowercase=True),
    Stream("m_axis_core_in", "m_axis_core_in", 32, lowercase=True),
    Stream("m_axis_core_in_fw_idx", "m_axis_core_in_fw_idx", 16, lowercase=True),
    Stream("s_axis_core_out", "s_axis_core_out", 24, lowercase=True),
    Stream("s_axis_core_out_fw_idx", "s_axis_core_out_fw_idx", 16, lowercase=True),
    Stream("in0_V", "s_axis_input", 32, lowercase=True),
    Stream("out0_V", "m_axis_output", 24, lowercase=True),
]


def test_an_input_without_a_pin_is_tied_to_a_constant():
    # the loop controller without an address offset: no base_address pin, a zero base
    w = emit_wrapper(
        "lc_0",
        "infra/loop_control_axi",
        LOOP | {"HAS_BASE_ADDRESS": False},
        LOOP_PORTS + [Tie("base_address", 64)],
    )
    _check(w)
    assert "base_address" not in w.files["lc_0.v"]
    assert ".base_address(64'h0)" in w.files["lc_0_core.sv"]
    assert w.ties == (Tied("base_address", False, 64, "64'h0"),)
    assert "base_address" not in {p.pin for p in w.pins} | {p.pin for p in w.ports}
    # with an offset, the base address is a pin as any side-band input
    w = emit_wrapper(
        "lc_0",
        "infra/loop_control_axi",
        LOOP | {"HAS_BASE_ADDRESS": True, "ADDRESS_OFFSET": Bits(0x1000, 64)},
        LOOP_PORTS + [Signal("base_address", "base_address", 64)],
    )
    _check(w)
    assert "input [63:0] base_address\n" in w.files["lc_0.v"] and w.ties == ()
    assert ".base_address(base_address)" in w.files["lc_0_core.sv"]


def test_an_output_without_a_pin_is_left_open():
    # the weight fetcher without a layer index or base address: the index stream's
    # inputs tied as the old wrapper drove them, its ready left open
    w = emit_wrapper(
        "fw_0",
        "infra/fetch_weights_axi",
        {"MW": 64, "MH": 32, "PE": 4, "SIMD": 8, "N_REPS": 1, "WEIGHT_WIDTH": 4}
        | {"N_LAYERS": 1, "DATA_BITS": 256, "EN_MLO": False, "HAS_BASE_ADDRESS": False},
        [
            AxiMaster("axi_mm", "m_axi_weights", 64, 256, lowercase=True),
            Tie("s_axis_idx_tvalid", 1, 1),
            Open("s_axis_idx_tready", 1),
            Tie("s_axis_idx_tdata", 16),
            Stream("out0_V", "m_axis_output", 128, lowercase=True),
            Tie("base_address", 64),
            Signal("out_done", "done", 1, output=True),
        ],
    )
    _check(w)
    core, top = w.files["fw_0_core.sv"], w.files["fw_0.v"]
    assert "idx" not in top and "base_address" not in top
    assert ".s_axis_idx_tready()" in core and ".s_axis_idx_tvalid(1'h1)" in core
    assert w.ties == (
        Tied("s_axis_idx_tvalid", False, 1, "1'h1"),
        Tied("s_axis_idx_tready", True, 1, None),
        Tied("s_axis_idx_tdata", False, 16, "16'h0"),
        Tied("base_address", False, 64, "64'h0"),
    )
    assert [p.kind for p in w.ports] == ["aximm", "m_axis", "ap_none"]


def test_widths_from_array_parameters():
    # where's stream widths index its shape arrays: a broadcast operand takes one lane
    shapes = {"OUT_SHAPE": [2, 8], "COND_SHAPE": [2, 1], "X_SHAPE": [2, 8]}
    w = emit_wrapper(
        "wh_0",
        "shape/where_axi",
        {"DATA_WIDTH": 8, "PE": 4, "NDIMS": 2} | shapes,  # Y_SHAPE by its default, all ones
        [
            Stream("in0_V", "s_axis_cond", 1),
            Stream("in1_V", "s_axis_x", 32),
            Stream("in2_V", "s_axis_y", 8),
            Stream("out0_V", "m_axis_output", 32),
        ],
    )
    _check(w)
    assert ".COND_SHAPE('{2, 1})" in w.files["wh_0_core.sv"]
    assert [p.pin_width for p in w.ports] == [8, 32, 8, 32]


@pytest.mark.parametrize(
    "attrs,widths",
    [
        ({"Shape": [1, 2, 8], "PE": 2, "inputDataType": "INT4"}, [2, 8, 8, 8]),
        (
            {
                "Shape": [1, 2, 8],
                "CondShape": [1, 2, 1],
                "XShape": [8],
                "YRank": 0,
                "PE": 4,
                "inputDataType": "INT3",
            },
            [1, 12, 3, 12],
        ),
        (
            {"Shape": [1], "CondRank": 0, "XRank": 0, "YRank": 0, "inputDataType": "FLOAT32"},
            [1, 32, 32, 32],
        ),
    ],
    ids=["parallel", "broadcast", "scalar"],
)
def test_where_backend_spec_matches_the_library_header(attrs, widths):
    node = helper.make_node("HWWhere_rtl", ["cond", "x", "y"], ["out"], name="wh_0", **attrs)
    model = ModelWrapper(helper.make_model(helper.make_graph([node], "where", [], [])))
    spec = HWWhere_rtl(node).get_wrapper_spec(model, "", 10)
    w = emit_wrapper(node.name, spec.kernel, spec.generics, spec.ports, spec.sim_generics)
    _check(w)
    assert w.kernel == "shape/where_axi"
    assert [p.width for p in w.ports] == widths


@pytest.mark.parametrize(
    "backend,types,rhs_shape,rhs_style,pe,widths,rep_d",
    [
        (
            ElementwiseAdd_rtl,
            ("INT3", "FLOAT32", "FLOAT32"),
            [4, 1, 12],
            "const",
            2,
            [8, 64, 64],
            3,
        ),
        (ElementwiseMul_rtl, ("INT4", "INT4", "INT8"), [4, 3, 12], "input", 3, [16, 16, 24], 0),
        (
            ElementwiseSub_rtl,
            ("FLOAT32", "INT8", "FLOAT32"),
            [4, 3, 12],
            "input",
            1,
            [32, 8, 32],
            0,
        ),
    ],
    ids=["add-broadcast-int-float", "mul-int-int", "sub-float-int"],
)
def test_elementwise_backend_spec_matches_the_library_header(
    backend, types, rhs_shape, rhs_style, pe, widths, rep_d
):
    node = helper.make_node(
        backend.__name__,
        ["x", "y"],
        ["out"],
        name="elt_0",
        lhs_shape=[4, 3, 12],
        rhs_shape=rhs_shape,
        out_shape=[4, 3, 12],
        lhs_dtype=types[0],
        rhs_dtype=types[1],
        out_dtype=types[2],
        rhs_style=rhs_style,
        PE=pe,
    )
    model = ModelWrapper(helper.make_model(helper.make_graph([node], "elementwise", [], [])))
    spec = backend(node).get_wrapper_spec(model, "", 10)
    w = emit_wrapper(node.name, spec.kernel, spec.generics, spec.ports, spec.sim_generics)
    _check(w)
    assert w.kernel == "arith/eltwise_axi"
    assert [p.pin_width for p in w.ports] == widths
    assert spec.generics["B_REP_D"] == rep_d
    assert w.sim_generics == {"FINN_SIMULATION": {"FORCE_BEHAVIORAL": "1'b1"}}


@pytest.mark.parametrize(
    "shape,simd,dtype,width",
    [([1, 4, 4], 1, "BINARY", 8), ([2, 8, 4], 4, "INT8", 32), ([1, 6, 9], 3, "INT4", 16)],
    ids=["single-memory", "banked", "banked-nonbyte"],
)
def test_inner_shuffle_backend_spec_matches_the_library_header(shape, simd, dtype, width):
    node = helper.make_node(
        "InnerShuffle_rtl",
        ["x"],
        ["out"],
        name="sh_0",
        in_shape=shape,
        transpose_in_shape=shape,
        SIMD=simd,
        data_type=dtype,
    )
    model = ModelWrapper(helper.make_model(helper.make_graph([node], "shuffle", [], [])))
    spec = InnerShuffle_rtl(node).get_wrapper_spec(model, "", 10)
    w = emit_wrapper(node.name, spec.kernel, spec.generics, spec.ports, spec.sim_generics)
    _check(w)
    assert w.kernel == "shape/input_gen_axi"
    assert [p.pin_width for p in w.ports] == [width, width]
    assert spec.generics["B"] == simd


def test_dotprod_tied_clock_and_a_generic_under_xilinx_simulator():
    w = emit_wrapper(
        "m_0",
        "linalg/dotprod",
        {"PE": 2, "SIMD": 4, "ACTIVATION_WIDTH": 4, "WEIGHT_WIDTH": 4, "ACCU_WIDTH": 16}
        | {"C": 8, "E": 4, "IH": 1, "IW": 1, "COMPRESSOR": True, "DIMS": [2, 1], "D": 2}
        | {"COEFS": [1, 0]},
        [
            Clk2x(tied=True),
            Stream("in1_V", "s_axis_weights", 32),
            Stream("in0_V", "s_axis_input", 16),
            Stream("out0_V", "m_axis_output", 32),
        ],
        {"FORCE_BEHAVIORAL": True},
        ifdef_generics={"XILINX_SIMULATOR": {"COMPRESSOR_BEHAVIORAL": False}},
    )
    _check(w)
    core = w.files["m_0_core.sv"]
    assert "ap_clk2x" not in w.files["m_0.v"] and ".ap_clk2x(ap_clk)" in core
    assert "`ifdef XILINX_SIMULATOR\n\t\t.COMPRESSOR_BEHAVIORAL(1'b0),\n`endif\n" in core
    assert ".DIMS('{2, 1})" in core


# ----------------------------------------------------------------------------
# Refusals


@pytest.mark.parametrize(
    "ports",
    [
        [Stream("in0_V", "input", 8)],  # neither s_axis nor m_axis, direction not stated
        [Stream("in0_V", "s_axis_input", 12, top_width=8)],  # top narrower than the stream
        [Stream("in0_V", "s_axis_input", 12, pin_width=8)],  # pin narrower than the top
        [Stream("in0_V", "s_axis_a", 8), Stream("in0_V", "s_axis_b", 8)],  # pin twice
        [Signal("ap_rst_n", "rst", 1)],  # a reserved pin
    ],
)
def test_inconsistent_ports_are_refused(ports):
    with pytest.raises(ValueError):
        emit_wrapper("w", "shape/crop_axi", CROP, ports)


def test_a_generic_under_two_macros_is_refused():
    with pytest.raises(ValueError):
        emit_wrapper(
            "w",
            "linalg/dotprod",
            {"PE": 1},
            CROP_STREAMS,
            {"FORCE_BEHAVIORAL": True},
            ifdef_generics={"XILINX_SIMULATOR": {"FORCE_BEHAVIORAL": False}},
        )


@pytest.mark.parametrize(
    "ports",
    [
        [Stream("in1_V", "s_axis_x", 8), Stream("in2_V", "s_axis_x", 8)],
        [Signal("x", "y_pe", 8), Tie("y_pe", 8)],  # pinned and tied
        [Tie("cond", 1), Open("cond", 1)],
    ],
)
def test_a_port_of_the_top_is_connected_once(ports):
    with pytest.raises(ValueError):
        emit_wrapper("w", "shape/where_axi", {"DATA_WIDTH": 8}, ports)


@pytest.mark.parametrize(
    "make", [lambda: Tie("a", 8, 256), lambda: Tie("a", 0), lambda: Open("a", 0)]
)
def test_a_tie_holds_its_value_at_the_ports_width(make):
    with pytest.raises(ValueError):
        port = make()
        emit_wrapper("w", "shape/crop_axi", CROP, CROP_STREAMS + [port])


def test_every_physical_pin_is_described():
    w = emit_wrapper(
        "t_0",
        "nonlin/thresholding_axi",
        {"N": 3},
        [AxiLite(addr_width=9, prot=False), Stream("in0_V", "s_axis", 4, top_width=8)],
    )
    pins = {p.pin: p for p in w.pins}
    assert [p.pin for p in w.pins[:2]] == ["ap_clk", "ap_rst_n"]
    assert pins["s_axilite_AWADDR"] == Pin("s_axilite_AWADDR", "s_axilite_AWADDR", False, 9, 9)
    assert pins["in0_V_TDATA"] == Pin("in0_V_TDATA", "s_axis_tdata", False, 8, 8)
    assert pins["in0_V_TREADY"].output and "s_axilite_AWPROT" not in pins
    unclocked = emit_wrapper(
        "r_0",
        "infra/passthru_axi",
        {"DATA_WIDTH": 8},
        [Stream("in0_V", "s_axis", 8)],
        clocked=False,
    )
    assert unclocked.pins[0] == Pin("ap_clk", None, False, 1, 1)


def test_the_backends_block_design_reads_the_librarys_vhdl_as_vhdl_2019(tmp_path):
    node = helper.make_node(
        "Crop_rtl", ["inp"], ["outp"], domain="finn.custom_op.fpgadataflow.rtl", name="n0"
    )
    op = Crop_rtl(node)
    op.set_nodeattr("gen_kernel", "linalg/dotprod")
    op.set_nodeattr("gen_top_module", "n0_top")
    op.set_nodeattr("code_gen_dir_ipgen", str(tmp_path))
    files = op.get_rtl_file_list(abspath=True)
    assert files[-2:] == [str(tmp_path / "n0_top_core.sv"), str(tmp_path / "n0_top.v")]
    vhdl = [f for f in files if f.endswith(".vhdl")]
    assert vhdl and op.get_rtl_file_list()[-1] == "n0_top.v"
    tcl = op.code_generation_ipi()
    marked = [c for c in tcl if c.startswith("set_property FILE_TYPE {VHDL 2019}")]
    assert len(marked) == 1 and all(f in marked[0] for f in vhdl)
    assert tcl.index(marked[0]) < len(tcl) - 1 and tcl[-1].startswith("create_bd_cell")


def test_the_elementwise_hierarchy_reads_the_librarys_vhdl_as_vhdl_2019(tmp_path):
    node = helper.make_node("ElementwiseAdd_rtl", ["x", "y"], ["out"], name="elt_0")
    op = ElementwiseAdd_rtl(node)
    # Use a library kernel that contains VHDL to check the hierarchy's file handling.
    op.set_nodeattr("gen_kernel", "linalg/dotprod")
    op.set_nodeattr("gen_top_module", "elt_0_top")
    op.set_nodeattr("code_gen_dir_ipgen", str(tmp_path))
    vhdl = [f for f in op.get_rtl_file_list(abspath=True) if f.endswith(".vhdl")]
    assert vhdl
    tcl = []
    op.instantiate_ip(tcl)
    marked = [c for c in tcl if c.startswith("set_property FILE_TYPE {VHDL 2019}")]
    assert len(marked) == 1 and all(f in marked[0] for f in vhdl)
    assert tcl.index(marked[0]) < len(tcl) - 1
    assert tcl[-1] == "create_bd_cell -type hier -reference elt_0_top /elt_0/elt_0"


def test_the_target_clock_reaches_the_backends_spec(monkeypatch):
    seen = []

    def spec(self, model, fpgapart, clk=None):
        seen.append(clk)
        raise RuntimeError("only the spec's arguments are of interest")

    monkeypatch.setattr(Crop_rtl, "get_wrapper_spec", spec)
    node = helper.make_node(
        "Crop_rtl", ["inp"], ["outp"], domain="finn.custom_op.fpgadataflow.rtl", name="n0"
    )
    with pytest.raises(RuntimeError):
        Crop_rtl(node).generate_hdl(None, "xcvc1902-vsva2197-2MP-e-S", 3.3)
    assert seen == [3.3]


@pytest.mark.parametrize(
    "params, accepted",
    [
        (("s_params_V", None), True),  # width known to the spec alone
        (("s_params_V", 184), True),
        (("s_params_V", 176), False),
        (("in1_V", None), False),
    ],
)
def test_a_wrapper_stream_may_take_its_width_from_the_spec(monkeypatch, tmp_path, params, accepted):
    streams = [
        Stream("in0_V", "s_axis", 12, top_width=16),
        Stream("s_params_V", "s_params", 177, top_width=184, output=False),
        Stream("out0_V", "m_axis", 12, top_width=16),
    ]
    generics = {"VERSION": 2, "K": 4, "N": 4, "C": 6, "PE": 3, "SHIFT_MIN": 0, "SHIFT_MAX": 20}
    spec = WrapperSpec("nonlin/requant_axi_decoupled", generics, streams)
    intf = {"s_axis": [("in0_V", 16), params], "m_axis": [("out0_V", 16)]}
    monkeypatch.setattr(Crop_rtl, "get_wrapper_spec", lambda self, model, part, clk=None: spec)
    monkeypatch.setattr(Crop_rtl, "get_wrapper_intf_names", lambda self: intf)
    node = helper.make_node(
        "Crop_rtl", ["inp"], ["outp"], domain="finn.custom_op.fpgadataflow.rtl", name="n0"
    )
    op = Crop_rtl(node)
    op.set_nodeattr("code_gen_dir_ipgen", str(tmp_path))
    try:
        written = op.generate_wrapper(None, "xcvc1902-vsva2197-2MP-e-S").files
    except ValueError:
        written = {}
    assert list(written) == (["n0_core.sv", "n0.v"] if accepted else [])


_STREAM_TOP_CASES = [
    (
        "SelectToken_rtl",
        dict(NumTokens=4, NumChannels=4, TokenIndex=2, SIMD=1, inputDataType="INT6"),
    ),
    (
        "SelectToken_rtl",
        dict(NumTokens=4, NumChannels=4, TokenIndex=-1, SIMD=2, inputDataType="UINT4"),
    ),
    (
        "Pad1D_rtl",
        dict(
            NumTokens=3, NumChannels=4, SIMD=1, PadLeft=1, PadRight=0, inputDataType="INT6", Eager=1
        ),
    ),
    (
        "Pad1D_rtl",
        dict(
            NumTokens=3,
            NumChannels=4,
            SIMD=2,
            PadLeft=2,
            PadRight=1,
            inputDataType="FLOAT32",
            Eager=0,
        ),
    ),
    (
        "StreamingDataWidthConverter_rtl",
        dict(shape=[1, 4], inWidth=2, outWidth=4, dataType="BIPOLAR"),
    ),
    (
        "StreamingDataWidthConverter_rtl",
        dict(shape=[1, 24], inWidth=24, outWidth=16, dataType="INT4"),
    ),
    (
        "StreamingFIFO_rtl",
        dict(
            depth=16,
            folded_shape=[1, 4, 3],
            normal_shape=[1, 12],
            dataType="INT2",
            ram_style="srl",
            depth_monitor=1,
        ),
    ),
    (
        "StreamingFIFO_rtl",
        dict(
            depth=512,
            folded_shape=[1, 4, 8],
            normal_shape=[1, 32],
            dataType="UINT4",
            ram_style="block",
            depth_monitor=0,
        ),
    ),
    ("TLastMarker_rtl", dict(NumIters=5, StreamWidth=12, ElemWidth=12, Direction="out")),
    ("TLastMarker_rtl", dict(NumIters=1, StreamWidth=64, ElemWidth=64, Direction="in")),
    ("StreamingReshape_rtl", dict(in_shape=[1, 3, 4], out_shape=[1, 12], PE=1, DataType="UINT7")),
    ("StreamingReshape_rtl", dict(in_shape=[1, 3, 4], out_shape=[1, 12], PE=4, DataType="INT4")),
]


@pytest.mark.parametrize(
    "kind,attrs",
    _STREAM_TOP_CASES,
    ids=[f"{kind}-{i}" for i, (kind, _) in enumerate(_STREAM_TOP_CASES)],
)
def test_stream_backend_specs_match_the_canonical_headers(kind, attrs):
    inputs = ["inp", "left", "right"] if kind == "Pad1D_rtl" else ["inp"]
    node = helper.make_node(
        kind,
        inputs,
        ["out"],
        name="dut",
        domain="finn.custom_op.fpgadataflow.rtl",
        backend="fpgadataflow",
        **attrs,
    )
    graph = helper.make_graph(
        [node],
        "stream_header",
        [helper.make_tensor_value_info("inp", TensorProto.FLOAT, [1, 3, 4])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 3, 4])],
    )
    model = ModelWrapper(qonnx_make_model(graph))
    if kind == "Pad1D_rtl":
        model.set_initializer("left", np.array([[[-1, -2, -3, -4]]], dtype=np.float32))
        model.set_initializer("right", np.array([[[0.5, 1, 2, 3]]], dtype=np.float32))
    inst = getCustomOp(model.graph.node[0])
    spec = inst.get_wrapper_spec(model, "xczu7ev-ffvc1156-2-e", 5.0)
    wrapper = emit_wrapper(
        inst.get_verilog_top_module_name(),
        spec.kernel,
        spec.generics,
        spec.ports,
        spec.sim_generics,
        ifdef_generics=spec.ifdef_generics,
        clocked=spec.clocked,
    )
    _check(wrapper)


def _node_model(op_type: str, attrs: dict, params: dict[str, np.ndarray] | None = None):
    """A model of one RTL backend node, its parameters as initializers."""
    inputs = ["inp"] + list(params or {})
    node = helper.make_node(
        op_type, inputs, ["outp"], domain="finn.custom_op.fpgadataflow.rtl", name="n0", **attrs
    )
    graph = helper.make_graph(
        [node],
        "g",
        [helper.make_tensor_value_info("inp", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("outp", TensorProto.FLOAT, [1, 4])],
    )
    model = ModelWrapper(qonnx_make_model(graph))
    for name, value in (params or {}).items():
        model.set_initializer(name, value)
    return model, getCustomOp(model.graph.node[0])


_VERSAL = "xcvc1902-vsva2197-2MP-e-S"
_SCALE = np.array([0.05, 0.04, 0.06, 0.03], dtype=np.float32)
_BIAS = np.array([0.5, 1.0, 0.0, 2.0], dtype=np.float32)
_REQUANT = {"NumChannels": 4, "PE": 2, "outputDataType": "UINT4"}


@pytest.mark.parametrize(
    "op_type, attrs, params, part, stream",
    [
        (
            "HWSoftmax_rtl",
            {"ifm_dim": [1, 4], "SIMD": 2, "input_data_type": "INT9", "NumChannels": 4},
            None,
            _VERSAL,
            Port("in0_V", "s_axis", "s_axis_input", 18, 24),
        ),
        (
            "PWPolyF_rtl",
            {"func": "gelu", "PE": 2, "NumChannels": 4, "inputDataType": "FLOAT32"}
            | {"outputDataType": "FLOAT32"},
            None,
            _VERSAL,
            Port("out0_V", "m_axis", "m_axis_output", 64, 64),
        ),
        (
            "Requant_rtl",
            _REQUANT | {"inputDataType": "FLOAT32", "mem_mode": "internal_embedded"},
            {"scale": _SCALE, "bias": _BIAS},
            _VERSAL,
            Port("out0_V", "m_axis", "m_axis", 8, 8),
        ),
        (
            "Requant_rtl",
            _REQUANT | {"inputDataType": "FLOAT32", "mem_mode": "internal_decoupled"},
            {"scale": _SCALE, "bias": _BIAS},
            _VERSAL,
            Port("s_params_V", "s_axis", "s_params", 128, 128),
        ),
        (
            "Requant_rtl",
            _REQUANT | {"inputDataType": "INT8", "mem_mode": "internal_decoupled"},
            {"scale": _SCALE, "bias": _BIAS},
            "xczu7ev-ffvc1156-2-e",
            Port("in0_V", "s_axis", "s_axis", 16, 16),
        ),
    ],
)
def test_the_float_and_decoupled_nonlinear_backends_instantiate_their_tops(
    op_type, attrs, params, part, stream, tmp_path
):
    model, op = _node_model(op_type, attrs, params)
    op.set_nodeattr("code_gen_dir_ipgen", str(tmp_path))
    w = op.generate_wrapper(model, part)
    _check(w)
    assert stream in w.ports


# ----------------------------------------------------------------------------
# Wrappers of the backends: thresholding, its AXI-lite bridge, the memory streamer


def _thresholding_model(op_type, c, pe, steps, idt, tdt, odt, **attrs):
    """A model of one thresholding node with sorted thresholds."""
    inp = helper.make_tensor_value_info("inp", TensorProto.FLOAT, [1, 4, c])
    outp = helper.make_tensor_value_info("outp", TensorProto.FLOAT, [1, 4, c])
    backend = op_type.rsplit("_", 1)[1]
    node = helper.make_node(
        op_type,
        ["inp", "thresh"],
        ["outp"],
        domain="finn.custom_op.fpgadataflow." + backend,
        backend="fpgadataflow",
        name="t0",
        NumChannels=c,
        PE=pe,
        numSteps=steps,
        inputDataType=idt,
        weightDataType=tdt,
        outputDataType=odt,
        numInputVectors=[1, 4],
        **attrs,
    )
    model = ModelWrapper(qonnx_make_model(helper.make_graph([node], "g", [inp], [outp])))
    model.set_tensor_datatype("thresh", DataType[tdt])
    t = np.sort(np.random.default_rng(0).integers(-100, 100, (c, steps)), axis=-1)
    model.set_initializer("thresh", t.astype(np.float32))
    return model


@pytest.mark.parametrize(
    "cfg, addr, set_pin",
    [
        # a fold of 8, 2 PEs, 15 thresholds: 3+1+4 address bits of thresholds, 2 of bytes
        (dict(c=16, pe=2, steps=15, idt="INT8", tdt="INT8", odt="UINT4"), 10, 8),
        # three sets in a loop body, runtime writeable: 2 bits of set index
        (
            dict(c=6, pe=3, steps=7, idt="INT8", tdt="INT8", odt="INT4", ActVal=-4)
            | dict(mlo_max_iter=3, runtime_writeable_weights=1),
            10,
            8,
        ),
        # 256 sets: 8 bits of set index (0 to 255), as the loop's index stream
        (dict(c=4, pe=2, steps=3, idt="INT8", tdt="INT8", odt="UINT2", mlo_max_iter=256), 14, 8),
        # 257 sets: 9 bits of set index, a byte-padded stream of 16
        (dict(c=4, pe=2, steps=3, idt="INT8", tdt="INT8", odt="UINT2", mlo_max_iter=257), 15, 16),
    ],
)
def test_thresholding_rtl_wrapper(cfg, addr, set_pin):
    model = _thresholding_model("Thresholding_rtl", **cfg)
    op = getCustomOp(model.graph.node[0])
    spec = op.get_wrapper_spec(model, "xczu7ev-ffvc1156-2-e")
    w = emit_wrapper("t0", spec.kernel, spec.generics, spec.ports, spec.sim_generics)
    _check(w)
    pins = {p.pin: p for p in w.pins}
    assert pins["s_axilite_AWADDR"].pin_width == addr and "s_axilite_AWPROT" not in pins
    # the set selection pin as wide as the node declares the stream in a loop body
    assert pins["in1_V_TDATA"].pin_width == set_pin
    intf = op.get_verilog_top_module_intf_names()
    assert dict(intf["s_axis"]).get("in1_V", set_pin) == set_pin
    # the data streams as the node declares them
    assert pins["in0_V_TDATA"].pin_width == dict(intf["s_axis"])["in0_V"]
    assert pins["out0_V_TDATA"].pin_width == dict(intf["m_axis"])["out0_V"]


@pytest.mark.parametrize("threshold_bits, address_bits", [(32, 6), (33, 7), (40, 7), (64, 7)])
@pytest.mark.parametrize("runtime_writeable", [0, 1])
@pytest.mark.parametrize("address_pin", ["s_axilite_AWADDR", "s_axilite_ARADDR"])
def test_thresholding_rtl_axilite_addresses_include_threshold_words(
    threshold_bits, address_bits, runtime_writeable, address_pin
):
    model = _thresholding_model(
        "Thresholding_rtl",
        c=4,
        pe=1,
        steps=3,
        idt="INT8",
        tdt=f"INT{threshold_bits}",
        odt="UINT2",
        runtime_writeable_weights=runtime_writeable,
    )
    spec = getCustomOp(model.graph.node[0]).get_wrapper_spec(model, "xczu7ev-ffvc1156-2-e")
    wrapper = emit_wrapper("t0", spec.kernel, spec.generics, spec.ports, spec.sim_generics)
    pins = {p.pin: p for p in wrapper.pins}
    # Four channel addresses and three threshold addresses take two bits each;
    # byte addressing takes two more. A second 32-bit word needs one extra bit.
    assert pins[address_pin].pin_width == address_bits
    _check(wrapper)


def test_thresholding_hls_axilite_bridge(tmp_path):
    model = _thresholding_model(
        "Thresholding_hls", 6, 2, 15, "INT8", "INT8", "UINT4", runtime_writeable_weights=1
    )
    op = getCustomOp(model.graph.node[0])
    op.set_nodeattr("code_gen_dir_ipgen", str(tmp_path))
    w = op.generate_axilite_bridge(model)
    _check(w)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["t0_axilite.v", "t0_axilite_core.sv"]
    top = w.files["t0_axilite.v"]
    # 2 bits of fold, 1 of PE, 4 of threshold: a request of 16 bits (write flag, address
    # and threshold), a byte of response
    assert "input [8:0] s_axilite_AWADDR," in top and "input [2:0] s_axilite_AWPROT," in top
    assert "output [15:0] m_axis_req_tdata," in top and "input [7:0] s_axis_rsp_tdata," in top


@pytest.mark.parametrize(
    "sets, depth, width, addr, set_pin",
    [
        (1, 64, 36, 9, 8),  # 64 lines of two words
        (3, 16, 8, 8, 8),  # 48 lines of a word
        (256, 2, 64, 12, 8),  # 512 lines of two words, 8 bits of set index
    ],
)
def test_memstream_wrapper(tmp_path, sets, depth, width, addr, set_pin):
    w = memstream_wrapper(
        "m0" + memstream.SUFFIX, sets, depth, width, "/data/memblock.dat", pumped=True
    )
    _check(w)
    pins = {p.pin: p for p in w.pins}
    assert pins["s_axilite_AWADDR"].pin_width == addr and "s_axilite_AWPROT" in pins
    assert pins["s_axis_0_tdata"].pin_width == set_pin
    assert pins["m_axis_0_tdata"].pin_width == (width + 7) // 8 * 8
    assert w.generics["PUMPED_MEMORY"] == "1'b1" and w.generics["INIT_FILE"] == (
        '"/data/memblock.dat"'
    )
    files = memstream.memstream_files(str(tmp_path), w.top)
    assert files[-2:] == [str(tmp_path / "m0_memstream_wrapper_core.sv")] + [
        str(tmp_path / "m0_memstream_wrapper.v")
    ]
    assert finnlib.rtl_files(memstream.KERNEL) == files[:-2]


# sets, depth, the ram_style asked for and passed: an "auto" memory of up to 32
# words is passed as "distributed" (declared at a power of two by the kernel)
@pytest.mark.parametrize(
    "sets, depth, asked, passed",
    [
        (1, 24, "auto", "distributed"),
        (3, 8, "auto", "distributed"),
        (1, 32, "auto", "distributed"),
        (1, 33, "auto", "auto"),
        (1, 24, "block", "block"),
        (1, 512, "ultra", "ultra"),
    ],
)
def test_memstream_wrapper_ram_style(sets, depth, asked, passed):
    w = memstream_wrapper("m0" + memstream.SUFFIX, sets, depth, 768, "", ram_style=asked)
    assert w.generics["RAM_STYLE"] == '"%s"' % passed

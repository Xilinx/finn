# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Verilog wrappers of the kernel library's canonical tops.

A kernel FINN instantiates has a canonical top in the library: a SystemVerilog
module with typed parameters and ports named by their role (``ap_clk``,
``ap_rst_n``, ``s_axis_<name>_*``, ``m_axis_<name>_*``, ``s_axilite_*``,
``m_axi_<name>_*`` and side-band signals). IP integrator references modules by a
Verilog top, so FINN wraps each canonical top in two files, rendered here from data:

- ``<top>.v``, the Verilog top: FINN's interface names (``in<i>_V_*``,
  ``out<i>_V_*``, ...) with their widths stated as numbers, and the
  ``X_INTERFACE_*`` attributes the block design needs;
- ``<top>_core.sv``, its SystemVerilog core: the canonical top with its generics
  as SystemVerilog literals, the streams padded to whole bytes at FINN's pins.

Every port of the canonical top is connected: to a pin of the Verilog top, or,
where FINN's interface has no pin for it, an input to a constant (Tie) and an
output to nothing (Open), each stated in the port map and listed in the result.

For example::

    wrapper = emit_wrapper(
        "Crop_rtl_0",
        "shape/crop_axi",
        {"H": 8, "W": 8, "CF": 2, "DATA_WIDTH": 12, "CROP_N": 1},
        [Stream("in0_V", "s_axis_input", 12), Stream("out0_V", "m_axis_output", 12)],
    )
    wrapper.files     # {"Crop_rtl_0_core.sv": ..., "Crop_rtl_0.v": ...}
    wrapper.ports     # each pin with its logical width and its pin width

emit_wrapper writes nothing: it returns the text of each file and a description of
what it rendered. finn.util.finnlib names the library's sources of the kernel.
"""
import math
import numpy as np
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Union, cast

#: The macro FINN defines for its own simulations (stitched IP and FIFO sizing).
FINN_SIMULATION = "FINN_SIMULATION"

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_$]*")


@dataclass(frozen=True)
class Bits:
    """An integer literal of a stated width, ``<width>'h<hex>``, for a parameter
    the top declares with a size (``bit [63:0]``): any value the width holds,
    unsigned or signed; negative values are written in two's complement."""

    value: int
    width: int

    def __post_init__(self) -> None:
        if self.width < 1:
            raise ValueError(f"Bits: width {self.width} is not positive")
        if not -(1 << (self.width - 1)) <= self.value < (1 << self.width):
            raise ValueError(f"Bits: {self.value} does not fit {self.width} bits")


@dataclass(frozen=True)
class Raw:
    """SystemVerilog text passed as it is, for a value no other form expresses
    (a type, an expression of the top's other parameters)."""

    text: str


#: A generic's value: ints (decimal, at most 32 bits; else Bits), bools (1'b0, 1'b1),
#: floats (real literals: float32 values exactly as shortreal), strings (quoted),
#: Bits, Raw, and nested sequences or arrays of these (assignment patterns '{...}).
Value = Union[
    bool,
    int,
    float,
    str,
    Bits,
    Raw,
    np.integer,
    np.floating,
    np.ndarray,
    Sequence["Value"],
]


@dataclass(frozen=True)
class Stream:
    """An AXI-Stream: FINN's interface ``pin`` (``in0_V``) on the top's stream
    ``port`` (``s_axis_input``, ``m_axis_output``, ``s_axis``). The prefix ``s_axis``
    or ``m_axis`` of the port says its direction; ``output`` states it for a port
    named otherwise (``s_params``).

    ``width`` is the stream's logical width. ``top_width`` is the width of the top's
    ``tdata`` where it declares another than the logical one (tops that round their
    streams to whole bytes themselves). The pin is ``top_width`` (by default
    ``width``) rounded up to whole bytes, or ``pin_width`` where FINN declares a
    pin of another width. An input pin is truncated to the top's width, an output
    is zero-extended from it. ``last`` adds ``tlast``. The pins' suffixes are
    upper case (``in0_V_TDATA``), or lower case with ``lowercase`` (``in0_V_tdata``).
    """

    pin: str
    port: str
    width: int
    top_width: int | None = None
    pin_width: int | None = None
    last: bool = False
    output: bool | None = None
    lowercase: bool = False

    def is_output(self) -> bool:
        """Whether the stream leaves the top."""
        if self.output is not None:
            return self.output
        if self.port.startswith("m_axis"):
            return True
        if self.port.startswith("s_axis"):
            return False
        raise ValueError(
            f"Stream {self.pin}: {self.port} is neither s_axis nor m_axis; state its direction"
        )


@dataclass(frozen=True)
class Signal:
    """A side-band signal (FINN's ``ap_none``): ``pin`` on the top's ``port``."""

    pin: str
    port: str
    width: int
    output: bool = False


@dataclass(frozen=True)
class AxiLite:
    """An AXI-Lite slave: FINN's ``pin`` (``s_axilite``) on the top's ``port``.
    ``prot`` says whether the top has ``AWPROT``/``ARPROT``."""

    addr_width: int
    pin: str = "s_axilite"
    port: str = "s_axilite"
    data_width: int = 32
    prot: bool = True


@dataclass(frozen=True)
class AxiMaster:
    """An AXI4 master: FINN's ``pin`` on the top's ``port`` (``m_axi_weights``).
    The pins' suffixes are upper case (``axi_mm_ARADDR``), or lower case with
    ``lowercase`` (``axi_mm_araddr``)."""

    pin: str
    port: str
    addr_width: int
    data_width: int
    id_width: int = 2
    lowercase: bool = False


@dataclass(frozen=True)
class Clk2x:
    """The top's ``ap_clk2x``: a pin of the Verilog top, or tied to ``ap_clk``
    inside the wrapper (``tied``) for a kernel that does not run pumped."""

    tied: bool = False


@dataclass(frozen=True)
class Tie:
    """An input ``port`` of the top bound to a constant inside the wrapper, with no
    pin of the Verilog top: ``value`` as a sized literal of the port's ``width``
    (``64'h0``). Only inputs are tied; an output without a pin is Open."""

    port: str
    width: int
    value: int = 0

    def __post_init__(self) -> None:
        Bits(self.value, self.width)  # the value fits the port


@dataclass(frozen=True)
class Open:
    """An output ``port`` of the top left unconnected on purpose, with no pin of the
    Verilog top; ``width`` is the port's, for the description."""

    port: str
    width: int


PortSpec = Union[Stream, Signal, AxiLite, AxiMaster, Clk2x, Tie, Open]


@dataclass(frozen=True)
class Port:
    """A pin of the Verilog top, as rendered: FINN's name for it, its kind
    (``s_axis``, ``m_axis``, ``axilite``, ``aximm``, ``ap_none``, ``clk2x``), the
    top's name for it, its logical width and its width at the pin (the data width
    of an AXI interface)."""

    pin: str
    kind: str
    port: str
    width: int
    pin_width: int


@dataclass(frozen=True)
class Pin:
    """One physical pin of the Verilog top: its name, the top's port it drives or
    is driven by (None: unconnected, the clock and reset of a top without them),
    its direction and its widths at the pin and at the top."""

    pin: str
    port: str | None
    output: bool
    pin_width: int
    top_width: int


@dataclass(frozen=True)
class Tied:
    """A port of the top without a pin of the Verilog top, as rendered: an input
    tied to ``value`` (the literal), or an output left open (``value`` None)."""

    port: str
    output: bool
    width: int
    value: str | None


@dataclass(frozen=True)
class Wrapper:
    """What emit_wrapper rendered: the Verilog top's name ``top``, the library
    kernel (``<group>/<module>``) and the module it instantiates, its interfaces
    (``ports``), every physical pin in order (``pins``, the clocks and reset
    first), the top's ports without a pin (``ties``), every generic as rendered
    (``sim_generics``: by the macro they are set under) and the files by name, in
    the order a tool reads them."""

    top: str
    kernel: str
    module: str
    ports: tuple[Port, ...]
    pins: tuple[Pin, ...]
    ties: tuple[Tied, ...]
    generics: dict[str, str]
    sim_generics: dict[str, dict[str, str]]
    files: dict[str, str]


@dataclass(frozen=True)
class WrapperSpec:
    """A backend's wrapper as data: the arguments of emit_wrapper but the top's
    name, which the backend's node gives."""

    kernel: str
    generics: Mapping[str, Value]
    ports: Sequence[PortSpec]
    sim_generics: Mapping[str, Value] | None = None
    ifdef_generics: Mapping[str, Mapping[str, Value]] | None = None
    clocked: bool = True


def byte_width(bits: int) -> int:
    """Bits rounded up to whole bytes."""
    return (bits + 7) // 8 * 8


def file_names(top: str) -> list[str]:
    """The files emit_wrapper renders for a top, in the order a tool reads them."""
    return [top + "_core.sv", top + ".v"]


# ----------------------------------------------------------------------------
# Literals


def _escape(byte: int) -> str:
    """One byte of a string literal: printable ASCII as it is, quotes and
    backslashes escaped, any other byte as an octal escape (IEEE 1800 5.9.1)."""
    if byte in (0x22, 0x5C):
        return "\\" + chr(byte)
    if 0x20 <= byte < 0x7F:
        return chr(byte)
    return "\\%03o" % byte


def render(value: Value) -> str:
    """A Python value as a SystemVerilog literal (see Value)."""
    if isinstance(value, Raw):
        return value.text
    if isinstance(value, Bits):
        return "%d'h%x" % (value.width, value.value & ((1 << value.width) - 1))
    if isinstance(value, (bool, np.bool_)):
        return "1'b1" if value else "1'b0"
    if isinstance(value, (int, np.integer)):
        v = int(value)
        if not -(1 << 31) <= v < (1 << 32):
            raise ValueError(f"{v} exceeds 32 bits: give it as Bits(value, width)")
        return str(v)
    if isinstance(value, np.floating):
        if not np.isfinite(value):
            raise ValueError(f"{value} has no SystemVerilog literal")
        if isinstance(value, np.float32):
            # the shortest decimal that converts back to exactly this float32
            return str(np.format_float_scientific(value, unique=True, trim="0"))
        value = float(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{value} has no SystemVerilog literal")
        return repr(value)
    if isinstance(value, str):
        return '"' + "".join(_escape(b) for b in value.encode("utf-8")) + '"'
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return render(value[()])
        return "'{" + ", ".join(render(v) for v in value) + "}"
    if isinstance(value, Sequence):
        if len(value) == 0:
            raise ValueError("An empty array has no SystemVerilog literal")
        return "'{" + ", ".join(render(v) for v in value) + "}"
    raise TypeError(f"No SystemVerilog literal for {value!r} ({type(value).__name__})")


# ----------------------------------------------------------------------------
# Signals of the interfaces


def _range(width: int) -> str:
    return "[%d:0] " % (width - 1) if width > 1 else ""


def _pin(interface: str, role: str, lowercase: bool) -> str:
    """A pin of an interface: its name and the signal's role, the role in upper or
    lower case."""
    return interface + "_" + (role.lower() if lowercase else role)


def _stream_wires(s: Stream, pin_width: int, top_width: int) -> list[Pin]:
    output = s.is_output()
    wires = [
        Pin(_pin(s.pin, "TDATA", s.lowercase), s.port + "_tdata", output, pin_width, top_width),
        Pin(_pin(s.pin, "TVALID", s.lowercase), s.port + "_tvalid", output, 1, 1),
        Pin(_pin(s.pin, "TREADY", s.lowercase), s.port + "_tready", not output, 1, 1),
    ]
    if s.last:
        wires.append(Pin(_pin(s.pin, "TLAST", s.lowercase), s.port + "_tlast", output, 1, 1))
    return wires


def _axilite_wires(a: AxiLite) -> list[Pin]:
    aw, dw = a.addr_width, a.data_width
    # (signal, output from the slave, width)
    signals: list[tuple[str, bool, int]] = [
        ("AWVALID", False, 1),
        ("AWREADY", True, 1),
        ("AWADDR", False, aw),
        *([("AWPROT", False, 3)] if a.prot else []),
        ("WVALID", False, 1),
        ("WREADY", True, 1),
        ("WDATA", False, dw),
        ("WSTRB", False, dw // 8),
        ("BVALID", True, 1),
        ("BREADY", False, 1),
        ("BRESP", True, 2),
        ("ARVALID", False, 1),
        ("ARREADY", True, 1),
        ("ARADDR", False, aw),
        *([("ARPROT", False, 3)] if a.prot else []),
        ("RVALID", True, 1),
        ("RREADY", False, 1),
        ("RDATA", True, dw),
        ("RRESP", True, 2),
    ]
    return [Pin(a.pin + "_" + n, a.port + "_" + n, o, w, w) for n, o, w in signals]


def _aximm_wires(m: AxiMaster) -> list[Pin]:
    aw, dw, iw = m.addr_width, m.data_width, m.id_width
    signals: list[tuple[str, bool, int]] = []
    for ch in ("AR", "AW"):
        signals += [
            (ch + "ADDR", True, aw),
            (ch + "BURST", True, 2),
            (ch + "CACHE", True, 4),
            (ch + "ID", True, iw),
            (ch + "LEN", True, 8),
            (ch + "LOCK", True, 1),
            (ch + "PROT", True, 3),
            (ch + "SIZE", True, 3),
            (ch + "READY", False, 1),
            (ch + "VALID", True, 1),
        ]
    signals += [
        ("RDATA", False, dw),
        ("RID", False, iw),
        ("RLAST", False, 1),
        ("RRESP", False, 2),
        ("RREADY", True, 1),
        ("RVALID", False, 1),
        ("WDATA", True, dw),
        ("WLAST", True, 1),
        ("WSTRB", True, dw // 8),
        ("WREADY", False, 1),
        ("WVALID", True, 1),
        ("BID", False, iw),
        ("BRESP", False, 2),
        ("BREADY", True, 1),
        ("BVALID", False, 1),
    ]
    return [Pin(_pin(m.pin, n, m.lowercase), m.port + "_" + n, o, w, w) for n, o, w in signals]


def _check_width(what: str, width: int) -> None:
    if width < 1:
        raise ValueError(f"{what}: width {width} is not positive")


def _interfaces(
    ports: Sequence[PortSpec],
) -> tuple[list[Port], list[Pin], Clk2x | None, list[Tied]]:
    """The described pins, the wires of the ports and the ports without a pin, in
    order."""
    described: list[Port] = []
    wires: list[Pin] = []
    clk2x: Clk2x | None = None
    ties: list[Tied] = []
    for p in ports:
        if isinstance(p, Tie):
            _check_width(p.port, p.width)
            ties.append(Tied(p.port, False, p.width, render(Bits(p.value, p.width))))
        elif isinstance(p, Open):
            _check_width(p.port, p.width)
            ties.append(Tied(p.port, True, p.width, None))
        elif isinstance(p, Clk2x):
            if clk2x is not None:
                raise ValueError("ap_clk2x is given twice")
            clk2x = p
            if not p.tied:
                described.append(Port("ap_clk2x", "clk2x", "ap_clk2x", 1, 1))
        elif isinstance(p, Stream):
            output = p.is_output()
            top_width = p.top_width if p.top_width is not None else p.width
            pin_width = p.pin_width if p.pin_width is not None else byte_width(top_width)
            _check_width(p.pin, p.width)
            if p.width > top_width or top_width > pin_width:
                raise ValueError(
                    f"Stream {p.pin}: widths logical {p.width}, top {top_width} and pin "
                    f"{pin_width} must not decrease"
                )
            kind = "m_axis" if output else "s_axis"
            described.append(Port(p.pin, kind, p.port, p.width, pin_width))
            wires += _stream_wires(p, pin_width, top_width)
        elif isinstance(p, Signal):
            _check_width(p.pin, p.width)
            described.append(Port(p.pin, "ap_none", p.port, p.width, p.width))
            wires.append(Pin(p.pin, p.port, p.output, p.width, p.width))
        elif isinstance(p, AxiLite):
            _check_width(p.pin, p.addr_width)
            described.append(Port(p.pin, "axilite", p.port, p.data_width, p.data_width))
            wires += _axilite_wires(p)
        elif isinstance(p, AxiMaster):
            _check_width(p.pin, p.addr_width)
            described.append(Port(p.pin, "aximm", p.port, p.data_width, p.data_width))
            wires += _aximm_wires(p)
        else:
            raise TypeError(f"Unknown port {p!r}")
    names = [d.pin for d in described if d.kind != "ap_none"] + [w.pin for w in wires]
    for name in names + [t.port for t in ties]:
        if not _IDENT.fullmatch(name):
            raise ValueError(f"{name!r} is not a Verilog identifier")
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates or {"ap_clk", "ap_rst_n"} & set(names):
        raise ValueError(f"Pins given twice or reserved: {duplicates or ['ap_clk', 'ap_rst_n']}")
    return described, wires, clk2x, ties


# ----------------------------------------------------------------------------
# The two files


def _decl(wire: Pin, sv: bool) -> str:
    direction = "output" if wire.output else "input"
    net = " wire" if sv else ""
    return "%s%s %s%s" % (direction, net, _range(wire.pin_width), wire.pin)


def _verilog_top(
    top: str, kernel: str, described: list[Port], wires: list[Pin], clk2x_pin: bool
) -> str:
    busif = ":".join(d.pin for d in described if d.kind in ("s_axis", "m_axis", "axilite", "aximm"))
    clk_param = "ASSOCIATED_RESET ap_rst_n"
    if busif:
        clk_param = "ASSOCIATED_BUSIF %s, %s" % (busif, clk_param)
    lines = [
        "// Verilog top of %s for IP integrator, generated by FINN." % kernel,
        "module %s (" % top,
        '\t(* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 ap_clk CLK" *)',
        '\t(* X_INTERFACE_PARAMETER = "%s" *)' % clk_param,
        "\tinput ap_clk,",
    ]
    if clk2x_pin:
        lines += [
            '\t(* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 ap_clk2x CLK" *)',
            '\t(* X_INTERFACE_PARAMETER = "ASSOCIATED_RESET ap_rst_n" *)',
            "\tinput ap_clk2x,",
        ]
    lines += [
        '\t(* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)',
        "\tinput ap_rst_n" + ("," if wires else ""),
    ]
    aximm = {d.pin for d in described if d.kind == "aximm"}
    for i, w in enumerate(wires):
        bundle = w.pin.rsplit("_", 1)
        if bundle[0] in aximm:
            lines.append(
                '\t(* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 %s %s" *)'
                % (bundle[0], bundle[1].upper())
            )
        lines.append("\t" + _decl(w, False) + ("," if i < len(wires) - 1 else ""))
    lines.append(");")
    lines.append("")
    conns = ["ap_clk"] + (["ap_clk2x"] if clk2x_pin else []) + ["ap_rst_n"]
    conns += [w.pin for w in wires]
    lines.append("\t%s_core core (" % top)
    lines += [
        "\t\t.%s(%s)%s" % (c, c, "," if i < len(conns) - 1 else "") for i, c in enumerate(conns)
    ]
    lines.append("\t);")
    lines.append("")
    lines.append("endmodule // %s" % top)
    return "\n".join(lines) + "\n"


def _parameters(generics: dict[str, str], sim_generics: dict[str, dict[str, str]]) -> list[str]:
    """The parameter assignments of the instance, those set under a macro first."""
    lines: list[str] = []
    overridden = {n for g in sim_generics.values() for n in g}
    plain = [n for n in generics if n not in overridden]
    if sim_generics and not plain:
        raise ValueError("At least one generic must be set outside the simulation macros")
    for macro, g in sim_generics.items():
        lines.append("`ifdef %s" % macro)
        lines += ["\t\t.%s(%s)," % (n, v) for n, v in g.items()]
        kept = [n for n in g if n in generics]
        if kept:
            lines.append("`else")
            lines += ["\t\t.%s(%s)," % (n, generics[n]) for n in kept]
        lines.append("`endif")
    lines += [
        "\t\t.%s(%s)%s" % (n, generics[n], "," if i < len(plain) - 1 else "")
        for i, n in enumerate(plain)
    ]
    return lines


def _sv_core(
    top: str,
    kernel: str,
    module: str,
    wires: list[Pin],
    clk2x: Clk2x | None,
    ties: list[Tied],
    generics: dict[str, str],
    sim_generics: dict[str, dict[str, str]],
    clocked: bool,
) -> str:
    clk2x_pin = clk2x is not None and not clk2x.tied
    lines = [
        "// SystemVerilog core of the Verilog top %s: %s, generated by FINN." % (top, kernel),
        "module %s_core (" % top,
        "\tinput wire ap_clk,",
    ]
    if clk2x_pin:
        lines.append("\tinput wire ap_clk2x,")
    lines.append("\tinput wire ap_rst_n" + ("," if wires else ""))
    lines += [
        "\t" + _decl(w, True) + ("," if i < len(wires) - 1 else "") for i, w in enumerate(wires)
    ]
    lines.append(");")
    lines.append("")

    # zero-extended outputs: the top drives a net of its own width
    padded = [w for w in wires if w.output and w.pin_width > w.top_width]
    for w in padded:
        lines.append("\twire %s%s_top;" % (_range(w.top_width), w.pin))
        lines.append("\tassign %s = {%d'd0, %s_top};" % (w.pin, w.pin_width - w.top_width, w.pin))
    if padded:
        lines.append("")

    # a top without clock and reset (a wire) leaves them unconnected
    conns = [("ap_clk", "ap_clk")] if clocked else []
    if clk2x is not None:
        conns.append(("ap_clk2x", "ap_clk" if clk2x.tied else "ap_clk2x"))
    if clocked:
        conns.append(("ap_rst_n", "ap_rst_n"))
    for w in wires:
        port = cast(str, w.port)  # an interface's wires are all connected
        if w.pin_width == w.top_width:
            conns.append((port, w.pin))
        elif w.output:
            conns.append((port, w.pin + "_top"))
        else:
            conns.append((port, "%s[%d:0]" % (w.pin, w.top_width - 1)))
    # inputs tied to a constant, outputs left open
    conns += [(t.port, t.value or "") for t in ties]

    lines.append("\t%s #(" % module)
    lines += _parameters(generics, sim_generics)
    lines.append("\t) impl (")
    lines += [
        "\t\t.%s(%s)%s" % (p, s, "," if i < len(conns) - 1 else "")
        for i, (p, s) in enumerate(conns)
    ]
    lines.append("\t);")
    lines.append("")
    lines.append("endmodule : %s_core" % top)
    return "\n".join(lines) + "\n"


def emit_wrapper(
    top: str,
    kernel: str,
    generics: Mapping[str, Value],
    ports: Sequence[PortSpec],
    sim_generics: Mapping[str, Value] | None = None,
    *,
    ifdef_generics: Mapping[str, Mapping[str, Value]] | None = None,
    clocked: bool = True,
) -> Wrapper:
    """Render the Verilog top ``top`` of the library kernel ``kernel``
    (``<group>/<module>``, the canonical top, e.g. ``shape/crop_axi``).

    ``generics`` are the top's parameters, connected by name (give every one the
    top declares without a default). ``ports`` map FINN's interfaces to the top's
    (Stream, Signal, AxiLite, AxiMaster, Clk2x), in the order of the Verilog top's
    pins after ``ap_clk``, ``ap_clk2x`` and ``ap_rst_n``, and bind the top's ports
    that have no pin: an input to a constant (Tie), an output to nothing (Open).
    ``sim_generics`` are set under ``FINN_SIMULATION``, which FINN's own
    simulations define; a generic given in both is ``generics``' value elsewhere.
    ``ifdef_generics`` sets generics under other macros (``XILINX_SIMULATOR``,
    which tells xsim from synthesis). A top without ``ap_clk`` and ``ap_rst_n``
    (``clocked=False``, a wire) keeps both as pins of the Verilog top, for the
    block design, and leaves them unconnected.

    Returns the files' text and a description (Wrapper); writes nothing.
    """
    for name in (top, *generics):
        if not _IDENT.fullmatch(name):
            raise ValueError(f"{name!r} is not a Verilog identifier")
    module = kernel.rsplit("/", 1)[-1]
    if not _IDENT.fullmatch(module):
        raise ValueError(f"Kernel {kernel!r} does not name a module")

    macros: dict[str, Mapping[str, Value]] = {}
    if sim_generics:
        macros[FINN_SIMULATION] = sim_generics
    for macro, g in (ifdef_generics or {}).items():
        if macro in macros:
            raise ValueError(f"Generics under {macro} are given twice")
        macros[macro] = g
    under = [n for g in macros.values() for n in g]
    if len(under) != len(set(under)):
        raise ValueError("A generic is set under two macros")
    for name in under:
        if not _IDENT.fullmatch(name):
            raise ValueError(f"{name!r} is not a Verilog identifier")

    rendered = {n: render(v) for n, v in generics.items()}
    rendered_sim = {m: {n: render(v) for n, v in g.items()} for m, g in macros.items() if g}
    described, wires, clk2x, ties = _interfaces(ports)
    clk2x_pin = clk2x is not None and not clk2x.tied
    if clk2x is not None and not clocked:
        raise ValueError("A top without ap_clk has no ap_clk2x")
    clocks = [Pin("ap_clk", "ap_clk" if clocked else None, False, 1, 1)]
    if clk2x_pin:
        clocks.append(Pin("ap_clk2x", "ap_clk2x", False, 1, 1))
    clocks.append(Pin("ap_rst_n", "ap_rst_n" if clocked else None, False, 1, 1))
    formals = [p.port for p in clocks + wires if p.port is not None]
    formals += ["ap_clk2x"] if clk2x is not None and clk2x.tied else []
    formals += [t.port for t in ties]
    twice = sorted({f for f in formals if formals.count(f) > 1})
    if twice:
        raise ValueError(f"Ports of {module} connected twice: {twice}")

    core, verilog = file_names(top)
    files = {
        core: _sv_core(top, kernel, module, wires, clk2x, ties, rendered, rendered_sim, clocked),
        verilog: _verilog_top(top, kernel, described, wires, clk2x_pin),
    }
    pins = tuple(clocks + wires)
    return Wrapper(
        top, kernel, module, tuple(described), pins, tuple(ties), rendered, rendered_sim, files
    )

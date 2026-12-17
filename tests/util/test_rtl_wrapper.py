# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Verilog wrappers of the kernel library's canonical tops, rendered from data."""
import pytest

import numpy as np
import re

from finn.util.rtl_wrapper import (
    AxiLite,
    AxiMaster,
    Bits,
    Clk2x,
    Port,
    Raw,
    Signal,
    Stream,
    emit_wrapper,
    render,
)

pytestmark = pytest.mark.util


def _crop(**kw: object) -> tuple[str, str]:
    w = emit_wrapper(
        "crop_0",
        "shape/crop_axi",
        {"H": 4, "W": 4, "CF": 1, "DATA_WIDTH": 12, "CROP_N": 1},
        [Stream("in0_V", "s_axis_input", 12), Stream("out0_V", "m_axis_output", 12)],
        **kw,
    )
    return w.files["crop_0_core.sv"], w.files["crop_0.v"]


def test_literals_state_their_type_and_width():
    assert render(True) == "1'b1" and render(np.bool_(False)) == "1'b0"
    assert render(7) == "7" and render(-3) == "-3" and render(np.int64(5)) == "5"
    assert render(Bits(1 << 40, 64)) == "64'h10000000000"
    assert render(Bits(-1, 8)) == "8'hff"
    assert render("lt") == '"lt"' and render('a"b') == '"a\\"b"'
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


def test_streams_are_padded_to_bytes_at_the_pins():
    core, top = _crop()
    # the Verilog top states every pin's width as a number, padded to bytes
    assert "input [15:0] in0_V_TDATA," in top and "output [15:0] out0_V_TDATA," in top
    assert '"ASSOCIATED_BUSIF in0_V:out0_V, ASSOCIATED_RESET ap_rst_n"' in top
    # inputs truncated to the top's width, outputs zero-extended from it
    assert ".s_axis_input_tdata(in0_V_TDATA[11:0])" in core
    assert "assign out0_V_TDATA = {4'd0, out0_V_TDATA_top};" in core
    assert ".m_axis_output_tdata(out0_V_TDATA_top)" in core
    # connected by name, every generic given
    assert re.search(r"crop_axi #\(\n\t\t\.H\(4\),\n\t\t\.W\(4\),", core)


def test_byte_aligned_tops_are_connected_straight():
    w = emit_wrapper(
        "rq_0",
        "nonlin/requant_axi",
        {"K": 4, "N": 4, "C": 3, "PE": 3},
        [
            Stream("in0_V", "s_axis", 12, top_width=16),
            Stream("out0_V", "m_axis", 12, top_width=16),
        ],
    )
    assert w.ports == (
        Port("in0_V", "s_axis", "s_axis", 12, 16),
        Port("out0_V", "m_axis", "m_axis", 12, 16),
    )
    core = w.files["rq_0_core.sv"]
    assert ".s_axis_tdata(in0_V_TDATA)" in core and ".m_axis_tdata(out0_V_TDATA)" in core
    assert "_top" not in core


def test_simulation_generics_are_set_under_their_macro():
    core, _ = _crop(
        sim_generics={"FORCE_BEHAVIORAL": True, "CROP_N": 0},
        ifdef_generics={"XILINX_SIMULATOR": {"COMPRESSOR_BEHAVIORAL": 1}},
    )
    assert (
        "`ifdef FINN_SIMULATION\n\t\t.FORCE_BEHAVIORAL(1'b1),\n\t\t.CROP_N(0),\n"
        "`else\n\t\t.CROP_N(1),\n`endif\n"
        "`ifdef XILINX_SIMULATOR\n\t\t.COMPRESSOR_BEHAVIORAL(1),\n`endif\n"
    ) in core
    assert core.count(".CROP_N(") == 2


def test_axi_interfaces_side_band_signals_and_the_doubled_clock():
    w = emit_wrapper(
        "fw_0",
        "infra/fetch_weights_axi",
        {"ADDRESS_OFFSET": Bits(0x1000, 64)},
        [
            Clk2x(),
            AxiLite(addr_width=6, prot=False),
            AxiMaster("axi_mm", "m_axi_weights", addr_width=64, data_width=256),
            Signal("base_address", "base_address", 64),
            Signal("out_done", "done", 1, output=True),
            Stream("out0_V", "m_axis_output", 32, last=True),
        ],
    )
    core, top = w.files["fw_0_core.sv"], w.files["fw_0.v"]
    assert '"ASSOCIATED_BUSIF s_axilite:axi_mm:out0_V, ASSOCIATED_RESET ap_rst_n"' in top
    assert "input ap_clk2x," in top and ".ap_clk2x(ap_clk2x)" in core
    assert "input [5:0] s_axilite_AWADDR," in top and "PROT" not in top.split("axi_mm")[0]
    assert '"xilinx.com:interface:aximm:1.0 axi_mm ARADDR"' in top
    assert "output [63:0] axi_mm_ARADDR," in top and "input [255:0] axi_mm_RDATA," in top
    assert ".m_axi_weights_WSTRB(axi_mm_WSTRB)" in core and "output [31:0] axi_mm_WSTRB" in top
    assert ".base_address(base_address)" in core and ".done(out_done)" in core
    assert ".m_axis_output_tlast(out0_V_TLAST)" in core
    assert ".ADDRESS_OFFSET(64'h1000)" in core
    assert [p.kind for p in w.ports] == [
        "clk2x",
        "axilite",
        "aximm",
        "ap_none",
        "ap_none",
        "m_axis",
    ]


def test_a_tied_doubled_clock_is_no_pin():
    w = emit_wrapper(
        "m_0", "linalg/dotprod", {"N": 1}, [Clk2x(tied=True), Stream("in0_V", "s_axis_input", 8)]
    )
    assert "ap_clk2x" not in w.files["m_0.v"]
    assert ".ap_clk2x(ap_clk)" in w.files["m_0_core.sv"]


@pytest.mark.parametrize(
    "ports",
    [
        [Stream("in0_V", "input", 8)],  # neither s_axis nor m_axis
        [Stream("in0_V", "s_axis_input", 12, top_width=8)],  # top narrower than the stream
        [Stream("in0_V", "s_axis_input", 12, pin_width=8)],  # pin narrower than the top
        [Stream("in0_V", "s_axis_a", 8), Stream("in0_V", "s_axis_b", 8)],  # pin twice
        [Signal("ap_rst_n", "rst", 1)],  # a reserved pin
    ],
)
def test_inconsistent_ports_are_refused(ports):
    with pytest.raises(ValueError):
        emit_wrapper("w", "shape/crop_axi", {"H": 1}, ports)


def test_a_generic_under_two_macros_is_refused():
    with pytest.raises(ValueError):
        _crop(sim_generics={"A": 1}, ifdef_generics={"XILINX_SIMULATOR": {"A": 0}})

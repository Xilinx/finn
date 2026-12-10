# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""The fabric generation of FPGA parts: from Vivado's architecture of the part,
cached in FINN_HOME, and from the part name without Vivado."""
import pytest

import json

from finn.util import fpga_part
from finn.util.basic import get_dsp_block, is_versal
from finn.util.launcher import ToolUnavailable, xilinx_tool

pytestmark = pytest.mark.util

# part, Vivado ARCHITECTURE, generation, DSP slice
PARTS = [
    ("xc7z020clg400-1", "zynq", "7series", "DSP48E1"),
    ("xc7a35ticsg324-1L", "artix7", "7series", "DSP48E1"),
    ("xc7s50csga324-1", "spartan7", "7series", "DSP48E1"),
    ("xcku040-ffva1156-2-e", "kintexu", "ultrascale", "DSP48E2"),
    ("xczu3eg-sbva484-1-e", "zynquplus", "ultrascale", "DSP48E2"),
    ("xczu28dr-ffvg1517-2-e", "zynquplusRFSOC", "ultrascale", "DSP48E2"),
    ("xcu55c-fsvh2892-2L-e", "virtexuplusHBM", "ultrascale", "DSP48E2"),
    ("xck26-sfvc784-2LV-c", "zynquplus", "ultrascale", "DSP48E2"),
    ("xcvc1902-vsva2197-2MP-e-S", "versal", "versal", "DSP58"),
    ("xcv80-lsva4737-2MHP-e-S", "versal", "versal", "DSP58"),
    ("xc2vm3558-ssva1440-1LHP-e-S", "versal", "versal", "DSP58"),  # Versal Prime Gen 2
    ("xc2ve3858-ssva2112-1LHP-e-S", "versal", "versal", "DSP58"),  # Versal AI Edge Gen 2
]


@pytest.fixture
def home(tmp_path, monkeypatch):
    """An empty FINN_HOME and no answers kept in this process."""
    monkeypatch.setenv("FINN_HOME", str(tmp_path))
    fpga_part.fabric_architecture.cache_clear()
    fpga_part.fabric_generation.cache_clear()
    yield tmp_path
    fpga_part.fabric_architecture.cache_clear()
    fpga_part.fabric_generation.cache_clear()


# part, architecture, generation, DSP slice
@pytest.mark.parametrize("part,arch,gen,dsp", PARTS)
def test_generation_from_vivado_architecture(home, monkeypatch, part, arch, gen, dsp):
    queried = []
    monkeypatch.setattr(fpga_part, "query_architecture", lambda p: queried.append(p) or arch)
    assert fpga_part.fabric_generation(part) == gen
    assert is_versal(part) == (gen == "versal")
    assert get_dsp_block(part) == dsp
    assert queried == [part]  # once per part and process
    # kept in FINN_HOME for the next process, not asked again
    assert json.loads((home / fpga_part.CACHE_FILE).read_text()) == {part: arch}
    fpga_part.fabric_architecture.cache_clear()
    fpga_part.fabric_generation.cache_clear()
    assert fpga_part.fabric_generation(part) == gen
    assert queried == [part]


# part, architecture, generation, DSP slice
@pytest.mark.parametrize("part,arch,gen,dsp", PARTS)
def test_generation_by_name_without_vivado(home, monkeypatch, part, arch, gen, dsp):
    monkeypatch.setattr(fpga_part, "query_architecture", lambda p: None)
    assert fpga_part.fabric_generation(part) == gen
    assert get_dsp_block(part) == dsp
    assert not (home / fpga_part.CACHE_FILE).exists()  # nothing to keep


def test_no_vivado_query_answers_none(home, monkeypatch):
    def unavailable(name):
        raise ToolUnavailable(name, "not found in PATH")

    monkeypatch.setattr("finn.util.launcher.xilinx_tool", unavailable)
    assert fpga_part.query_architecture("xc2vm3558-ssva1440-1LHP-e-S") is None


def test_unsupported_architecture():
    with pytest.raises(ValueError, match="spartan6"):
        fpga_part.generation_of_architecture("spartan6")


def _vivado_available():
    try:
        xilinx_tool("vivado")
        return True
    except (ToolUnavailable, RuntimeError):
        return False


@pytest.mark.vivado
def test_vivado_architecture(home):
    if not _vivado_available():
        pytest.skip("Vivado not available")
    # one Vivado start per part: one part of each generation, and Gen 2
    for part, arch, gen, _ in (PARTS[0], PARTS[4], PARTS[8], PARTS[10]):
        found = fpga_part.query_architecture(part)
        if found is None and part.startswith("xc2v"):
            continue  # Versal Gen 2 is known from Vivado 2026.1
        assert found == arch, part
        assert fpga_part.fabric_generation(part) == gen
    assert fpga_part.query_architecture("xc9nonexistent-part") is None

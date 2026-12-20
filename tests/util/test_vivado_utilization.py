# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

import pytest

from finn.util.vivado import _parse_vivado_utilization_report

# DSP sections as Vivado writes them (Used, Fixed, Prohibited, Available, Util%)
DSP_SECTIONS = {
    # 7-series and UltraScale+: one total row, the DSP48 rows are breakdowns
    "ultrascale": """\
| DSPs           |   12 |     0 |          0 |      1728 |  0.69 |
|   DSP48E2 only |   12 |       |            |           |       |
""",
    # Versal: the total is "DSP Slices", followed by one row per DSP type
    "versal": """\
| DSP Slices         |    7 |     0 |          0 |      1968 |  0.36 |
|   DSP58            |    4 |     0 |            |           |       |
|   DSPCPLX          |    0 |     0 |            |           |       |
|   DSPFP32          |    3 |     0 |            |           |       |
|   DSP48E5          |    0 |     0 |            |           |       |
| DSP Imux registers |    0 |     0 |            |           |       |
""",
}


@pytest.mark.util
# report family, expected DSP total
@pytest.mark.parametrize("family, dsp", [("ultrascale", 12), ("versal", 7)])
def test_utilization_report_dsp_total(family, dsp, tmp_path):
    """The DSP count is the section total, not one of its breakdown rows."""
    report = tmp_path / "ooc_utilization.rpt"
    report.write_text(DSP_SECTIONS[family])
    assert _parse_vivado_utilization_report(str(report))["DSP"] == dsp


@pytest.mark.util
def test_utilization_report_versal_ramb18(tmp_path):
    """Versal marks its RAMB18E5 row with an asterisk (two count as one Block RAM
    tile); the RAMB18 count reads through it."""
    report = tmp_path / "ooc_utilization.rpt"
    report.write_text(
        """\
| Block RAM Tile           |    2 |     0 |          0 |       967 |  0.21 |
|   RAMB36E5               |    0 |     0 |          0 |       967 |  0.00 |
|   RAMB18E5*              |    4 |     0 |          0 |      1934 |  0.21 |
"""
    )
    res = _parse_vivado_utilization_report(str(report))
    assert (res["BRAM_18K"], res["BRAM_36K"]) == (4, 0)

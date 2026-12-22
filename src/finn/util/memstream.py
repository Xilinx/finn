# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The kernel library's memory streamer, as FINN instantiates it beside a layer.

A layer with parameters in an on-chip memory (DotProd's weights in
mem_mode internal_decoupled, an Elementwise operation's constant, Requant's
parameters) streams them from the library's ``memstream_axi_ap``. Its Verilog
top is named ``<name>_memstream_wrapper`` and has FINN's pins of the streamer:
``ap_clk2x`` for a pumped memory, the AXI-lite port ``s_axilite`` that reads and
writes the memory, the set selection stream ``s_axis_0`` and the parameter
stream ``m_axis_0`` (lower-case suffixes), both rounded to whole bytes::

    wrapper = memstream_wrapper("n0_memstream_wrapper", sets=1, depth=64, width=36, ...)
    memstream_files(code_gen_dir, wrapper.top)   # the library's sources, then the wrapper
"""
import math
import os

from finn.util import finnlib
from finn.util.rtl_wrapper import (
    AxiLite,
    Clk2x,
    Stream,
    Wrapper,
    byte_width,
    emit_wrapper,
    file_names,
)

#: The library kernel of the streamer
KERNEL = "infra/memstream_axi_ap"

#: The suffix of the streamer's Verilog top, after the name of its layer
SUFFIX = "_memstream_wrapper"


def _clog2(x: int) -> int:
    """$clog2 of SystemVerilog: the bits of an index below x, 0 for x <= 1."""
    return math.ceil(math.log2(x)) if x > 1 else 0


#: The deepest "auto" memstream memory passed as "distributed": Vivado infers
#: LUTRAM for it at any width, and its declaration at the next power of two
#: stays at this depth.
AUTO_DISTRIBUTED_MAX = 32


def memstream_wrapper(
    top: str,
    sets: int,
    depth: int,
    width: int,
    init_file: str,
    ram_style: str = "auto",
    pumped: bool = False,
    high_performance: bool = False,
) -> Wrapper:
    """The wrapper ``top`` of a memory streamer of ``sets`` sets of ``depth``
    lines of ``width`` bits each, initialized from ``init_file`` (none if empty),
    in memories of ``ram_style``; ``pumped`` with the memory on ap_clk2x,
    ``high_performance`` for the credit-buffered output. Writes nothing.

    An "auto" memory of at most AUTO_DISTRIBUTED_MAX words is passed as
    "distributed": Vivado takes LUTRAM for it anyway, and the kernel declares a
    distributed memory at a power of two, which Vivado 2024.2 otherwise builds
    from two LUTRAMs per bit (24 words: two RAM16X1S where one RAM32X1S fits)."""
    if ram_style == "auto" and sets * depth <= AUTO_DISTRIBUTED_MAX:
        ram_style = "distributed"
    # as memstream_axi_ap computes them
    addr_width = _clog2(sets * depth * 2 ** _clog2((width + 31) // 32)) + 2
    set_bits = _clog2(sets) if sets > 2 else 1
    return emit_wrapper(
        top,
        KERNEL,
        {
            "SETS": sets,
            "DEPTH": depth,
            "WIDTH": width,
            "INIT_FILE": init_file,
            "RAM_STYLE": ram_style,
            "PUMPED_MEMORY": bool(pumped),
            "HIGH_PERFORMANCE": bool(high_performance),
        },
        [
            Clk2x(),
            AxiLite(addr_width),
            Stream(
                "s_axis_0", "s_axis_set", set_bits, top_width=byte_width(set_bits), lowercase=True
            ),
            Stream("m_axis_0", "m_axis_output", width, top_width=byte_width(width), lowercase=True),
        ],
    )


def memstream_files(directory: str, top: str) -> list[str]:
    """The HDL sources of the streamer ``top`` generated into ``directory``: the
    library's, then the wrapper's core and its Verilog top."""
    return finnlib.rtl_files(KERNEL) + [os.path.join(directory, f) for f in file_names(top)]

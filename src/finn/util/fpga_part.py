# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""The fabric generation of an FPGA part: 7-series, UltraScale(+) or Versal.

FINN's code generation depends on the fabric, not on the device: the DSP slice
(DSP48E1, DSP48E2, DSP58), the LUT structure of the compressor trees, URAM and
the Versal-only cores follow the generation. Vivado knows it as the part's
``ARCHITECTURE`` property (``zynq``, ``kintexuplus``, ``versal``, ...), which
covers every family of a generation, Versal Gen 2 (``xc2v...``) included.

``fabric_generation`` asks Vivado once per part and keeps the answer in memory
and in ``FINN_HOME/fpga_parts.json``. Without Vivado, or for a part this Vivado
does not know, it falls back to the part names of the known families.
"""
from __future__ import annotations

import functools
import json
import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Literal

from finn.util import paths

log = logging.getLogger(__name__)

Generation = Literal["7series", "ultrascale", "versal"]

#: the cache of the Vivado answers (part -> ARCHITECTURE) in FINN_HOME
CACHE_FILE = "fpga_parts.json"

#: part name prefixes of the Versal families (Gen 1 and Gen 2, commercial,
#: defense-grade and space-grade)
VERSAL_PREFIXES = ("xcv", "xqv", "xqrv", "xc2v", "xq2v", "xqr2v")

_QUERY_TCL = """\
set q [lindex [get_parts -quiet {%s}] 0]
if {$q ne ""} { puts "FINN_ARCHITECTURE=[get_property ARCHITECTURE $q]" }
"""


def generation_of_architecture(arch: str) -> Generation:
    """The fabric generation of a Vivado ``ARCHITECTURE`` value: ``versal``;
    ``artix7``, ``kintex7``, ``virtex7``, ``spartan7`` and ``zynq`` (and their
    automotive/defense variants) are 7-series; ``kintexu``, ``virtexu`` and the
    ``...uplus...`` architectures are UltraScale(+)."""
    if arch == "versal":
        return "versal"
    if arch.endswith("7") or arch.endswith("zynq"):
        return "7series"
    if "uplus" in arch or arch.endswith("u"):
        return "ultrascale"
    raise ValueError(f"FPGA architecture {arch!r} is not supported by FINN")


def generation_of_name(fpgapart: str) -> Generation:
    """The fabric generation from the part name alone: the fallback without
    Vivado. Versal by its prefixes, 7-series by the ``7`` after the two-letter
    prefix (``xc7``, ``xa7``, ``xq7``), UltraScale(+) otherwise."""
    part = fpgapart.lower()
    if part.startswith(VERSAL_PREFIXES):
        return "versal"
    if part[2:3] == "7":
        return "7series"
    return "ultrascale"


def _cache_path() -> Path:
    return paths.home() / CACHE_FILE


def _read_cache() -> dict[str, str]:
    try:
        with open(_cache_path()) as f:
            data = json.load(f)
        return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_cache(fpgapart: str, arch: str) -> None:
    """Add one answer to the cache file; concurrent writers at worst repeat
    a query (the file is replaced atomically, never left partial)."""
    path = _cache_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = _read_cache()
        data[fpgapart] = arch
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=CACHE_FILE, suffix=".tmp")
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=1, sort_keys=True)
        os.replace(tmp, path)
    except OSError as e:
        log.debug("Cannot cache the architecture of %s in %s: %s", fpgapart, path, e)


def query_architecture(fpgapart: str) -> str | None:
    """Ask Vivado for the ``ARCHITECTURE`` of ``fpgapart``. None if Vivado is
    not available or does not know the part. The query runs on this host
    (``FINN_USE_LSF=0`` for the compute-farm wrapper): it is a few seconds of
    Tcl, not worth a farm job, and its temporary directory is host-local.
    BASH_ENV is dropped for it: a farm kit's enable.sh, sourced through
    BASH_ENV by every bash process, sets FINN_USE_LSF=1 again in the wrapper."""
    # imported here: launcher imports this package's vivado module
    from finn.util.launcher import (  # noqa: PLC0415
        ToolUnavailable,
        run_process,
        xilinx_tool,
    )

    try:
        vivado = xilinx_tool("vivado")
    except (ToolUnavailable, RuntimeError):
        return None
    with tempfile.TemporaryDirectory(prefix="finn_part_") as tmp:
        tcl = os.path.join(tmp, "query.tcl")
        with open(tcl, "w") as f:
            f.write(_QUERY_TCL % fpgapart)
        try:
            run = run_process(
                [vivado, "-mode", "batch", "-nolog", "-nojournal", "-notrace", "-source", tcl],
                cwd=tmp,
                env={
                    **{k: v for k, v in os.environ.items() if k != "BASH_ENV"},
                    "FINN_USE_LSF": "0",
                },
                timeout=600,
            )
        except (OSError, subprocess.SubprocessError) as e:
            log.warning("Vivado could not look up the part %s: %s", fpgapart, e)
            return None
    out = run.stdout
    text = out.decode(errors="replace") if isinstance(out, bytes) else str(out or "")
    for line in text.splitlines():
        if line.startswith("FINN_ARCHITECTURE="):
            return line.split("=", 1)[1].strip()
    return None


@functools.cache
def fabric_architecture(fpgapart: str) -> str | None:
    """Vivado's ``ARCHITECTURE`` of ``fpgapart`` from the cache or a query,
    None if no Vivado knows it. ``fabric_architecture.cache_clear()`` forgets
    the answers of this process."""
    cached = _read_cache().get(fpgapart)
    if cached:
        return cached
    arch = query_architecture(fpgapart)
    if arch:
        _write_cache(fpgapart, arch)
    return arch


@functools.cache
def fabric_generation(fpgapart: str) -> Generation:
    """The fabric generation of ``fpgapart``: from Vivado's architecture of
    the part, else from its name."""
    arch = fabric_architecture(fpgapart)
    if arch:
        return generation_of_architecture(arch)
    gen = generation_of_name(fpgapart)
    log.debug("%s: no Vivado architecture, %s by its name", fpgapart, gen)
    return gen

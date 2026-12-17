# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Weight servers feeding dotp_axi, with contents packed by finn.util.weight_layout.

Runs ``finn-rtllib/dotp/tb/dotp_weights_tb.sv`` in xsim: memstream (also
pumped), dynamic_load (also TH > 1) and fetch_weights behind an AXI memory
model (TH = 1 through its local weight buffer, TH > 1 straight into the tile
buffer of dotp_axi). The wrappers are generated with the parameters the layout
declares, as the DotProd op does: the dynamic loader's by the wrapper utility
around the kernel library's top, the others from their templates. The
testbench checks the outputs of dotp_axi against its own products of the
logical matrix.

The mutation cases repack the server contents with a wrong tile order or a
wrong element order and expect the testbench to fail.
"""

import pytest

import numpy as np
import os
import re
from qonnx.core.datatype import DataType

from finn import resources
from finn.util import finnlib, memstream
from finn.util.basic import make_build_dir, robust_rmtree
from finn.util.launcher import run_tool
from finn.util.rtl_wrapper import file_names
from finn.util.weight_layout import WeightLayout, to_hex, write_server_wrapper
from finn_test_helpers import prj_word

RTLLIB = resources.path("rtllib")

MEMSTREAM, DYNLOAD, FETCH = 0, 1, 2
SERVER_NAMES = {MEMSTREAM: "memstream", DYNLOAD: "dynload", FETCH: "fetch"}

DOTP_AXI = [
    os.path.join(RTLLIB, "dotp", "hdl", name)
    for name in [
        "dotp_pkg.sv",
        "dotp_add_multi.sv",
        "dotp.sv",
        "dotp_8sx9_dsp58.sv",
        "dotp_weights_tile.sv",
        "dotp_axi.sv",
    ]
] + finnlib.rtl_files("infra/skid")

SERVER_SOURCES = {
    # the kernel library's memstream_axi_ap: listed by _simulate
    MEMSTREAM: [],
    FETCH: finnlib.rtl_files("shape/vpc")
    + finnlib.rtl_files("infra/fifo")
    + [
        os.path.join(RTLLIB, "cdma", "cdma_u", "axi_dma_rd_u.sv"),
        os.path.join(RTLLIB, "fetch_weights", "local_weight_buffer.sv"),
        os.path.join(RTLLIB, "fetch_weights", "fetch_weights.sv"),
    ],
}


def cfg(server, shape, pe, simd, wbits, th=1, lanes=1, depthwise=False, **kw):
    return dict(
        server=server,
        shape=shape,
        pe=pe,
        simd=simd,
        wbits=wbits,
        th=th,
        lanes=lanes,
        depthwise=depthwise,
        passes=kw.get("passes", 2),
        pumped=kw.get("pumped", False),
        data_bits=kw.get("data_bits", 256),
        version=kw.get("version", 2),
    )


def cfg_id(c: dict) -> str:
    kind = "dw" if c["depthwise"] else "dense"
    s = "%s-%s-%s-pe%d-simd%d-th%d-l%d-w%d" % (
        SERVER_NAMES[c["server"]],
        kind,
        "x".join(map(str, c["shape"])),
        c["pe"],
        c["simd"],
        c["th"],
        c["lanes"],
        c["wbits"],
    )
    if c["pumped"]:
        s += "-pumped"
    if c["server"] == FETCH:
        s += "-bus%d" % c["data_bits"]
    return s


CONFIGS = [
    # memstream
    cfg(MEMSTREAM, (8, 12), 2, 3, 4),
    cfg(MEMSTREAM, (4, 4), 4, 4, 8, version=3),
    cfg(MEMSTREAM, (8, 12), 2, 3, 4, th=3),
    cfg(MEMSTREAM, (2, 4, 6), 2, 2, 3),
    cfg(MEMSTREAM, (3, 4, 6), 2, 2, 4, th=2),
    cfg(MEMSTREAM, (6, 9), 3, 3, 4, lanes=2, depthwise=True),
    cfg(MEMSTREAM, (2, 4, 9), 2, 3, 6, depthwise=True, version=1),
    cfg(MEMSTREAM, (4, 8), 2, 4, 5, pumped=True),
    cfg(MEMSTREAM, (3, 6), 1, 3, 3, pumped=True),
    # dynamic_load
    cfg(DYNLOAD, (8, 12), 2, 3, 4),
    cfg(DYNLOAD, (3, 4), 1, 1, 8),
    cfg(DYNLOAD, (8, 12), 2, 3, 4, th=2),
    cfg(DYNLOAD, (4, 8), 4, 2, 8, th=4, passes=3),
    # fetch_weights
    cfg(FETCH, (8, 12), 2, 3, 4),
    cfg(FETCH, (16, 64), 4, 8, 8, passes=3),
    cfg(FETCH, (8, 12), 2, 3, 4, th=3),
    cfg(FETCH, (6, 9), 3, 3, 5, lanes=2, depthwise=True),
    cfg(FETCH, (2, 4, 6), 2, 2, 3, th=2, data_bits=64),
    cfg(FETCH, (4, 4), 4, 4, 2, data_bits=64),
]

# mutations of the packed contents that the testbench must catch
MUTATED = [
    (CONFIGS[0], "tile_order"),
    (CONFIGS[0], "elem_order"),
    (CONFIGS[2], "elem_order"),
    (CONFIGS[9], "tile_order"),
    (CONFIGS[9], "elem_order"),
    (CONFIGS[11], "elem_order"),
    (CONFIGS[13], "tile_order"),
    (CONFIGS[15], "elem_order"),
]


def _mutate_tiles(mutation: str):
    """A get_tiles() with the neuron and synapse folds swapped or the SIMD
    elements of a tile row reversed."""
    get_tiles = WeightLayout.get_tiles

    def mutated(self: WeightLayout, w: np.ndarray) -> np.ndarray:
        t = get_tiles(self, w)
        if mutation == "elem_order":
            return np.ascontiguousarray(t[..., ::-1])
        t = t.reshape(self.phases, self.nf, self.sf, self.pe, self.simd)
        return np.ascontiguousarray(t.transpose(0, 2, 1, 3, 4)).reshape(-1, self.pe, self.simd)

    return mutated


def _mutate_dynload(mutation: str):
    dynload_stream = WeightLayout.dynload_stream

    def mutated(self: WeightLayout, w: np.ndarray) -> np.ndarray:
        s = dynload_stream(self, w)
        if mutation == "elem_order":
            return np.ascontiguousarray(s[:, ::-1])
        s = s.reshape(self.k, self.nf, self.pe).transpose(1, 0, 2)
        return np.ascontiguousarray(s).reshape(-1, self.pe)

    return mutated


def _prepare(c: dict, sim_dir: str) -> tuple[dict, list[str]]:
    """Write the weight files and the server wrapper; return the generics and
    the server's sources."""
    wdt = DataType["INT%d" % c["wbits"]]
    layout = WeightLayout(
        tuple(c["shape"]), c["pe"], c["simd"], wdt, c["depthwise"], c["th"], c["lanes"]
    )
    rng = np.random.default_rng(sum(map(ord, cfg_id(c))))
    w = rng.integers(wdt.min(), wdt.max() + 1, size=layout.shape)
    with open(os.path.join(sim_dir, "w.dat"), "w") as f:
        f.write("\n".join(to_hex(list(layout.bit_images(w).reshape(-1)), wdt.bitwidth())) + "\n")

    n_vectors = c["passes"] * layout.phases * layout.th * layout.lanes
    passes = layout.passes(n_vectors)
    generics = dict(
        SERVER=c["server"],
        PHASES=layout.phases,
        ROWS=layout.rows,
        K=layout.k,
        DEPTHWISE=int(layout.depthwise),
        PE=layout.pe,
        SIMD=layout.simd,
        TH=layout.th,
        WSIMD=layout.wsimd,
        LANES=layout.lanes,
        WEIGHT_WIDTH=layout.elem_bits,
        VERSION=c["version"],
        PASSES=passes,
        PUMPED=int(c["pumped"]),
    )
    if c["server"] == MEMSTREAM:
        with open(os.path.join(sim_dir, "init.dat"), "w") as f:
            f.write("\n".join(layout.memstream_init(w, pumped=c["pumped"])) + "\n")
        layout.write_memstream_wrapper(
            "dut", os.path.join(sim_dir, "server.v"), "init.dat", pumped=c["pumped"]
        )
    elif c["server"] == DYNLOAD:
        words = layout.dynload_words(w)
        with open(os.path.join(sim_dir, "dyn.dat"), "w") as f:
            f.write("\n".join(to_hex(words, layout.dynload_bits)) + "\n")
        generics["DYN_BEATS"] = len(words)
        spec = layout.dynload_wrapper_spec(passes)
        wrapper = write_server_wrapper("dut_dynamic_load_wrapper", spec, sim_dir)
        server = [os.path.join(sim_dir, f) for f in wrapper.files]
        return generics, finnlib.rtl_files(spec.kernel) + server
    else:
        data_bits = c["data_bits"]
        # layer 0 holds other weights: layer 1 is only right at its offset
        w0 = rng.integers(wdt.min(), wdt.max() + 1, size=layout.shape)
        words = layout.ddr_image([w0, w], data_bits)
        with open(os.path.join(sim_dir, "ddr.dat"), "w") as f:
            f.write("\n".join(to_hex(words, data_bits)) + "\n")
        generics["DATA_BITS"] = data_bits
        generics["DDR_WORDS"] = len(words)
        layout.write_fetch_weights_wrapper(
            "dut", os.path.join(sim_dir, "server.v"), passes, 2, mlo=True, data_bits=data_bits
        )
    return generics, SERVER_SOURCES[c["server"]] + [os.path.join(sim_dir, "server.v")]


def _simulate(c: dict) -> tuple[list, str]:
    """Run the testbench; return its RESULT lines and the log."""
    sim_dir = make_build_dir("dotp_weights_tb_")
    generics, server = _prepare(c, sim_dir)
    glbl = os.path.join(os.environ["XILINX_VIVADO"], "data/verilog/src/glbl.v")
    # one definition per module: a source of dotp_axi is not read again for the server
    shared = {os.path.basename(src) for src in DOTP_AXI}
    sources = DOTP_AXI + [src for src in server if os.path.basename(src) not in shared]
    if c["server"] == MEMSTREAM:
        # the library's sources and the core of the wrapper beside server.v
        core = file_names("dut" + memstream.SUFFIX)[0]
        sources += finnlib.rtl_files(memstream.KERNEL) + [os.path.join(sim_dir, core)]
    sources.append(os.path.join(RTLLIB, "dotp", "tb", "dotp_weights_tb.sv"))
    with open(os.path.join(sim_dir, "tb.prj"), "w") as f:
        for src in sources:
            f.write("%s work %s\n" % ("verilog" if src.endswith(".v") else "sv", prj_word(src)))
        f.write("verilog work %s\n" % prj_word(glbl))
    cmd = ["xelab", "-relax", "-prj", "tb.prj", "-L", "unisims_ver"]
    cmd += ["work.dotp_weights_tb", "work.glbl", "-s", "tb", "-R"]
    for key, value in generics.items():
        cmd += ["-generic_top", "%s=%s" % (key, value)]
    # The transcript goes outside sim_dir: a tool dispatcher may run xelab in a
    # copy of its working directory and copy that back afterwards (a batch-farm wrapper).
    log_dir = make_build_dir("dotp_weights_tb_log_")
    run_tool(
        cmd,
        cwd=sim_dir,
        replay=os.path.join(sim_dir, "sim.sh"),
        transcript=os.path.join(log_dir, "sim"),
    )
    with open(os.path.join(sim_dir, "xsim.log")) as f:
        log = f.read()
    robust_rmtree(sim_dir)
    robust_rmtree(log_dir)
    return re.findall(r"^RESULT (PASS|FAIL)\b.*$", log, re.MULTILINE), log


@pytest.mark.parametrize("c", CONFIGS, ids=[cfg_id(c) for c in CONFIGS])
@pytest.mark.fpgadataflow
@pytest.mark.vivado
def test_fpgadataflow_dotp_weights(c: dict):
    results, log = _simulate(c)
    assert results == ["PASS"], log[-3000:]
    checks = re.search(r"^RESULT PASS checks=(\d+)$", log, re.MULTILINE)
    assert checks is not None and int(checks.group(1)) > 0, log[-3000:]
    assert re.search(r"^(Error|Fatal):", log, re.MULTILINE) is None, log[-3000:]


@pytest.mark.parametrize("c,mutation", MUTATED, ids=["%s-%s" % (cfg_id(c), m) for c, m in MUTATED])
@pytest.mark.fpgadataflow
@pytest.mark.vivado
def test_fpgadataflow_dotp_weights_mutated(c: dict, mutation: str, monkeypatch):
    if c["server"] == DYNLOAD:
        monkeypatch.setattr(WeightLayout, "dynload_stream", _mutate_dynload(mutation))
    else:
        monkeypatch.setattr(WeightLayout, "get_tiles", _mutate_tiles(mutation))
    results, log = _simulate(c)
    assert results == ["FAIL"], log[-3000:]

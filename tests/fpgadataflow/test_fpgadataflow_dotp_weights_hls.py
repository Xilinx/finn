# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""The HLS weight files of finn.util.weight_layout against finn::Dotp of the kernel library.

A small C++ program, compiled with g++ against dotp.hpp and the Vitis HLS
headers as the cppsim executables are, runs finn::Dotp (dense or depthwise
lanes by the activation type) twice: with the embedded weights of hls_header() and with the
weight stream of stream_npy() read by npy2tensorstream. Both must reproduce the
reference products of the logical matrix, including XNOR popcounts for
BIPOLAR x BIPOLAR. A mutated packer must make the program fail.
"""

import pytest

import numpy as np
import os
import subprocess
from qonnx.core.datatype import DataType

from finn import resources
from finn.util import finnlib
from finn.util.basic import make_build_dir, robust_rmtree
from finn.util.data_packing import hls_datatype_str
from finn.util.launcher import hls_root, run_tool
from finn.util.weight_layout import WeightLayout

PASSES = 3

MAIN = r"""
#include <iostream>
#include <ap_int.h>
#include <hls_stream.h>
#include "linalg/dotp.hpp"
#include "npy2tensorstream.hpp"
#include "params.h"
#include "data.h"

using  TA = ap_int<24>;
using  TO = ap_int<24>;
using  wgt_t = tensor<TW, PE, SIMD>;
using  act_t = ACT_T;

static void set(tensor<TI, SIMD> &x, unsigned  s, unsigned, int  v) { x[s] = TI(v); }
static void set(tensor<TI, SIMD, PE> &x, unsigned  s, unsigned  pe, int  v) { x[s][pe] = TI(v); }

template<typename  F>
static unsigned run(char const *name, F &&dut) {
	hls::stream<flit_t<act_t>>  src;
	hls::stream<tensor<TO, PE>>  dst;
	for(unsigned  v = 0; v < VECTORS; v++) {
		for(unsigned  nf = 0; nf < NF; nf++) {
			for(unsigned  sf = 0; sf < SF; sf++) {
				act_t  x;
				for(unsigned  s = 0; s < SIMD; s++) {
					for(unsigned  pe = 0; pe < (DW? PE : 1); pe++) {
						unsigned const  k = sf*SIMD + s;
						set(x, s, pe, DW? A[(v*ROWS + nf*PE + pe)*K + k] : A[v*K + k]);
					}
				}
				src.write(flit_t<act_t>(sf == SF-1, x));
			}
		}
	}
	unsigned  errors = 0;
	unsigned  n = 0;
	unsigned  idle = 0;
	while((n < VECTORS*NF) && (idle < 100)) {
		bool  progress = !src.empty();
		dut(src, dst);
		while(!dst.empty()) {
			tensor<TO, PE> const  y = dst.read();
			for(unsigned  pe = 0; pe < PE; pe++) {
				long long const  got = TO(y[pe]).to_int64();
				long long const  exp = Y[(n/NF)*ROWS + (n%NF)*PE + pe];
				if((got != exp) && (errors++ < 10)) {
					std::cerr << name << ": output " << n << " PE " << pe
						<< " is " << got << ", expected " << exp << std::endl;
				}
			}
			n++;
			progress = true;
		}
		idle = progress? 0 : idle+1;
	}
	if(n != VECTORS*NF) {
		std::cerr << name << ": " << n << " outputs instead of " << VECTORS*NF << std::endl;
		errors++;
	}
	std::cout << name << ": " << n << " outputs " << (errors? "FAIL" : "PASS") << std::endl;
	return  errors;
}

// the kernel objects at namespace scope
static finn::Dotp<PE, SIMD, WMEM, TA>  embedded;
static finn::Dotp<PE, SIMD, 1, TA>  streamed;

int main() {
	unsigned  errors = 0;
	errors += run("embedded", [](auto &src, auto &dst) {
		embedded.execute(weights, src, dst);
	});
	hls::stream<wgt_t>  wgt;
	npy2tensorstream<float>("w.npy", wgt);
	if(wgt.size() != PASSES*WMEM) {
		std::cerr << "streamed: " << wgt.size() << " weight beats instead of "
			<< PASSES*WMEM << std::endl;
		errors++;
	}
	errors += run("streamed", [&wgt](auto &src, auto &dst) {
		streamed.execute(wgt, src, dst);
	});
	if(!wgt.empty()) {
		std::cerr << "streamed: weights left over" << std::endl;
		errors++;
	}
	std::cout << "RESULT " << (errors? "FAIL" : "PASS") << std::endl;
	return  errors? 1 : 0;
}
"""

# (shape, depthwise, PE, SIMD, weight type, activation type)
CONFIGS = [
    ((8, 12), False, 2, 3, "INT8", "INT4"),
    ((4, 6), False, 1, 1, "INT4", "INT4"),
    ((8, 16), False, 4, 4, "BIPOLAR", "BIPOLAR"),
    ((6, 8), False, 3, 2, "BIPOLAR", "INT3"),
    ((6, 4), False, 2, 4, "UINT3", "UINT4"),
    ((2, 4, 6), False, 2, 2, "INT3", "INT4"),
    ((6, 9), True, 3, 3, "INT4", "INT4"),
    ((2, 4, 9), True, 2, 3, "INT6", "INT3"),
]


def _values(dt, size, rng) -> np.ndarray:
    if dt == DataType["BIPOLAR"]:
        return rng.choice([-1, 1], size=size)
    return rng.integers(dt.min(), dt.max() + 1, size=size)


def _c_array(name: str, ctype: str, values) -> str:
    return "static %s const  %s[] = { %s };\n" % (ctype, name, ", ".join(map(str, values)))


def _run(cfg: tuple) -> str:
    shape, dw, pe, simd, wname, aname = cfg
    wdt, adt = DataType[wname], DataType[aname]
    layout = WeightLayout(shape, pe, simd, wdt, dw)
    rng = np.random.default_rng(sum(map(ord, str(cfg))))
    w = _values(wdt, layout.shape, rng)
    if wname == "INT8":
        # tile words starting with 0b and 0d: the ap_int radix prefix pitfall
        w[pe - 1, simd - 1] = 0x0B
        w[pe - 1, 2 * simd - 1] = 0x0D
    n = PASSES * layout.phases
    a = _values(adt, (n, layout.rows, layout.k) if dw else (n, layout.k), rng)
    wm = w.reshape(layout.phases, layout.rows, layout.k)
    y = np.zeros((n, layout.rows), dtype=np.int64)
    for v in range(n):
        m = wm[v % layout.phases]
        y[v] = (m * a[v]).sum(-1) if dw else m @ a[v]
    if wdt == DataType["BIPOLAR"] and adt == DataType["BIPOLAR"]:
        y = (layout.k + y) // 2  # XNOR popcount

    build_dir = make_build_dir("dotp_weights_hls_")
    with open(os.path.join(build_dir, "params.h"), "w") as f:
        f.write(layout.hls_header(w))
    np.save(os.path.join(build_dir, "w.npy"), layout.stream_npy(w, PASSES))
    tw, ti = hls_datatype_str(wdt), hls_datatype_str(adt)
    with open(os.path.join(build_dir, "data.h"), "w") as f:
        f.write("using  TW = %s;\nusing  TI = %s;\n" % (tw, ti))
        for key, value in dict(
            PE=pe,
            SIMD=simd,
            NF=layout.nf,
            SF=layout.sf,
            ROWS=layout.rows,
            K=layout.k,
            WMEM=layout.tiles,
            VECTORS=n,
            PASSES=PASSES,
        ).items():
            f.write("constexpr unsigned  %s = %d;\n" % (key, value))
        f.write("constexpr bool  DW = %s;\n" % ("true" if dw else "false"))
        f.write("#define ACT_T tensor<TI, SIMD%s>\n" % (", PE" if dw else ""))
        f.write(_c_array("A", "int", a.reshape(-1)))
        f.write(_c_array("Y", "long long", y.reshape(-1)))
    with open(os.path.join(build_dir, "main.cpp"), "w") as f:
        f.write(MAIN)

    hls_inc = os.path.join(hls_root(), "include")
    qnn_cpp = resources.join("qnn-data", "cpp")
    library = finnlib.hls_dir()
    cmd = ["g++", "--std=c++17", "-O1", "-I", qnn_cpp, "-I", library, "-I", hls_inc]
    cmd += ["main.cpp", os.path.join(qnn_cpp, "cnpy.cpp"), "-lz", "-o", "main"]
    run_tool(cmd, cwd=build_dir, replay=os.path.join(build_dir, "compile.sh"))
    out = subprocess.run(["./main"], cwd=build_dir, capture_output=True, text=True)
    robust_rmtree(build_dir)
    return out.stdout + out.stderr


def _cfg_id(cfg: tuple) -> str:
    shape, dw, pe, simd, wname, aname = cfg
    kind = "dw" if dw else "dense"
    return "%s-%s-pe%d-simd%d-%s-%s" % (kind, "x".join(map(str, shape)), pe, simd, wname, aname)


@pytest.mark.parametrize("cfg", CONFIGS, ids=[_cfg_id(c) for c in CONFIGS])
@pytest.mark.fpgadataflow
@pytest.mark.vivado
def test_fpgadataflow_dotp_weights_hls(cfg: tuple):
    log = _run(cfg)
    assert "RESULT PASS" in log, log[-3000:]
    assert log.count(" PASS") == 3, log[-3000:]


@pytest.mark.parametrize("mutation", ["tile_order", "elem_order"])
@pytest.mark.fpgadataflow
@pytest.mark.vivado
def test_fpgadataflow_dotp_weights_hls_mutated(mutation: str, monkeypatch):
    get_tiles = WeightLayout.get_tiles

    def mutated(self: WeightLayout, w: np.ndarray) -> np.ndarray:
        t = get_tiles(self, w)
        if mutation == "elem_order":
            return np.ascontiguousarray(t[..., ::-1])
        t = t.reshape(self.phases, self.nf, self.sf, self.pe, self.simd).transpose(0, 2, 1, 3, 4)
        return np.ascontiguousarray(t).reshape(-1, self.pe, self.simd)

    monkeypatch.setattr(WeightLayout, "get_tiles", mutated)
    log = _run(CONFIGS[0])
    assert "embedded: %d outputs FAIL" % (PASSES * 4) in log, log[-3000:]
    assert "streamed: %d outputs FAIL" % (PASSES * 4) in log, log[-3000:]

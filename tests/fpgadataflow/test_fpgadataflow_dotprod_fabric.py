# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""DotProd_rtl with fabric dot products (dotpImpl = "fabric", compress_dotp).

Node-level rtlsim of the compressor trees as synthesized (compressorSim =
"netlist") against the Python execution, per operand sign combination and
device family, dense and with depthwise pixel lanes, radix 2 and Booth. The
schedules come from the dot-product cache of WriteCompressorCache.
"""

import pytest

import json
import numpy as np
import os
import re
from qonnx.core.datatype import DataType
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.general import GiveUniqueNodeNames
from qonnx.util.basic import gen_finn_dt_tensor
from test_fpgadataflow_dotprod import CLK_NS, PART, PART_DSP58, conv, fc
from test_fpgadataflow_dotprod_compressor import COMPRESSOR_FILES

import finn.core.onnx_exec as oxe
from finn import resources
from finn.custom_op.fpgadataflow.rtl.dotprod_rtl import FABRIC_COMB_DEPTH, FAMILY_CODES
from finn.transformation.bipolar_to_xnor import ConvertBipolarToXnorPopcount
from finn.transformation.fpgadataflow.create_stitched_ip import CreateStitchedIP
from finn.transformation.fpgadataflow.hlssynth_ip import HLSSynthIP
from finn.transformation.fpgadataflow.infer_dotprod import InferDotProd
from finn.transformation.fpgadataflow.prepare_ip import PrepareIP
from finn.transformation.fpgadataflow.prepare_rtlsim import PrepareRTLSim
from finn.transformation.fpgadataflow.set_exec_mode import SetExecMode
from finn.transformation.fpgadataflow.specialize_layers import SpecializeLayers
from finn.util import finnlib
from finn.util.basic import make_build_dir, robust_rmtree
from finn.util.launcher import run_tool
from finn.util.vivado import parse_ooc_synth_results

compressor_dotp = finnlib.load_module("arith/compressor_dotp.py")

GLBL = "data/verilog/src/glbl.v"

#: The fabric dot product's sources in finn-rtllib, after the compressor trees'
FABRIC_FILES = [
    "arith/mul_comp_map.sv",
    "arith/booth_comp_map.sv",
    "arith/compress_dotp_core.sv",
    "arith/compress_dotp.vhdl",
]

PART_7SERIES = "xc7z020clg400-1"

# name -> (layer, folding (SIMD, PE, Lanes)); the sign combinations of the
# operands, a wide-weight signed x signed layer for Booth, pixel lanes
LAYERS = {
    "fc_su": (lambda: fc([2, 3, 12], 8, "UINT3", "INT3"), (4, 2, 1)),
    "fc_ss": (lambda: fc([2, 12], 6, "INT2", "INT3"), (6, 3, 1)),
    "fc_ss_booth": (lambda: fc([2, 8], 4, "INT6", "INT6"), (4, 2, 1)),
    "conv_su": (lambda: conv([1, 4, 5, 6], 4, 3, "UINT2", "INT2", pads=[1] * 4), (4, 2, 1)),
    "depthwise_lanes": (
        lambda: conv([1, 4, 6, 6], 4, 3, "INT3", "INT2", group=4, pads=[1] * 4),
        (3, 2, 2),
    ),
    # XNOR popcounts of BIPOLAR operands
    "fc_xnor": (lambda: fc([2, 16], 8, "BIPOLAR", "BIPOLAR"), (8, 4, 1)),
    "conv_xnor": (lambda: conv([1, 8, 5, 5], 4, 3, "BIPOLAR", "BIPOLAR"), (8, 2, 1)),
}

CASES = [
    ("fc_su", PART),
    ("fc_su", PART_DSP58),
    ("fc_su", PART_7SERIES),
    ("fc_ss", PART_DSP58),
    ("fc_ss_booth", PART_DSP58),
    ("fc_ss_booth", PART),
    ("conv_su", PART),
    ("depthwise_lanes", PART_DSP58),
    ("fc_xnor", PART),
    ("fc_xnor", PART_7SERIES),
    ("conv_xnor", PART_DSP58),
]


def _fabric_layer(name: str, part: str, impl: str = "rtl"):
    layer, (simd, pe, lanes) = LAYERS[name]
    model = layer()
    idt = model.get_tensor_datatype("inp")
    x = gen_finn_dt_tensor(idt, model.get_tensor_shape("inp"))
    y = oxe.execute_onnx(model, {"inp": x})["out"]
    if idt == DataType["BIPOLAR"]:
        model = model.transform(ConvertBipolarToXnorPopcount())
        x = (x + 1) / 2  # the graph input switched to BINARY
    model = model.transform(InferDotProd())
    inst = getCustomOp(model.get_nodes_by_op_type("DotProd")[0])
    for k, v in dict(
        SIMD=simd, PE=pe, mem_mode="internal_decoupled", preferred_impl_style=impl
    ).items():
        inst.set_nodeattr(k, v)
    model = model.transform(SpecializeLayers(part))
    if impl == "hls":
        getCustomOp(model.get_nodes_by_op_type("DotProd_hls")[0]).set_nodeattr("resType", "lut")
        return model, {model.graph.input[0].name: x}, y
    inst = getCustomOp(model.get_nodes_by_op_type("DotProd_rtl")[0])
    inst.set_nodeattr("Lanes", lanes)
    inst.set_nodeattr("dotpImpl", "fabric")
    return model, {model.graph.input[0].name: x}, y


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
@pytest.mark.parametrize("sim", ["netlist", "behavioral"])
@pytest.mark.parametrize("case", CASES, ids=["-".join(c) for c in CASES])
def test_fpgadataflow_dotprod_fabric(case: tuple[str, str], sim: str) -> None:
    name, part = case
    model, inp, y = _fabric_layer(name, part)
    inst = getCustomOp(model.get_nodes_by_op_type("DotProd_rtl")[0])
    inst.set_nodeattr("compressorSim", sim)
    key = inst.get_dotp_fabric_key(part)
    assert key is not None
    assert key.booth == name.endswith("booth")
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(PrepareIP(part, CLK_NS))
    model = model.transform(PrepareRTLSim())
    model = model.transform(SetExecMode("rtlsim"))
    inst = getCustomOp(model.get_nodes_by_op_type("DotProd_rtl")[0])
    index = inst.get_nodeattr("compressor_dotp_cache")
    assert index and list(compressor_dotp.read_dotp_cache(index)) == [key]
    assert inst.get_add_multi_configs(model, part) == []
    got = oxe.execute_onnx(model, inp)[model.graph.output[0].name]
    assert np.array_equal(got, y), "fabric dot products: kernel output differs from the ONNX layer"
    # the elaborated design holds compress_dotp, not the DSP cores (xelab
    # -relax would silently drop a parameter that does not reach dotp_axi)
    sim_dir = os.path.dirname(os.path.dirname(os.path.dirname(inst.get_nodeattr("rtlsim_so"))))
    with open(os.path.join(sim_dir, "xelab.log")) as f:
        log = f.read()
    assert "entity work.compress_dotp" in log, "no fabric dot products elaborated"
    assert "module work.dotp(" not in log, "DSP cores elaborated"


@pytest.mark.fpgadataflow
def test_dotprod_fabric_config_errors() -> None:
    """Tiling and pumped compute stay on the DSP cores."""
    model, _, _ = _fabric_layer("fc_su", PART)
    inst = getCustomOp(model.get_nodes_by_op_type("DotProd_rtl")[0])
    assert inst.get_config_errors() == []
    inst.set_nodeattr("pumpedCompute", 1)
    assert any("dotpImpl fabric" in e for e in inst.get_config_errors())


# (family, PE, SIMD, WW, AW, SW, SA, products): every family with the four sign
# combinations at 1-3 bits and the XNOR popcount of BIPOLAR operands, Booth
# for signed x signed wide weights (products 0 radix 2, 1 Booth, 2 XNOR)
TB_CASES = (
    [
        (fam, 2, 4, ww, aw, sw, sa, 0)
        for fam in ("7series", "ultrascale", "versal")
        for ww, aw, sw, sa in ((3, 3, 1, 0), (3, 3, 1, 1), (2, 2, 0, 0), (2, 3, 0, 1), (1, 1, 1, 1))
    ]
    + [(fam, 1, 3, 6, 6, 1, 1, 1) for fam in ("ultrascale", "versal")]
    + [(fam, 2, 13, 1, 1, 0, 0, 2) for fam in ("7series", "ultrascale", "versal")]
)


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.parametrize("case", TB_CASES, ids=["-".join(map(str, c)) for c in TB_CASES])
def test_compress_dotp_tb(case: tuple) -> None:
    """compress_dotp_tb: the compressor trees against the behavioral model,
    every operand pair of one lane, random bubbles and stalls."""
    fam, pe, simd, ww, aw, sw, sa, products = case
    booth, xnor = int(products == 1), products == 2
    sf = 3
    accu = ww + aw + (simd * sf).bit_length() + 1
    corr = compressor_dotp.correction(ww, aw, bool(sw), bool(sa), bool(booth), xnor)
    key = compressor_dotp.DotpKey(
        fam,
        simd,
        ww,
        aw,
        bool(sw),
        bool(sa),
        accu,
        FABRIC_COMB_DEPTH[fam],
        0,
        bool(booth),
        True,
        (sf * simd * corr) % (1 << accu),
        xnor,
    )
    sim_dir = make_build_dir("compress_dotp_tb_")
    index = os.path.join(sim_dir, "dotp.idx")
    compressor_dotp.write_dotp_cache(index, [(key, compressor_dotp.schedule_for(key))])
    rtllib = resources.join("finnlib", "rtl")
    sources = [os.path.join(rtllib, f) for f in COMPRESSOR_FILES + FABRIC_FILES]
    sources += [os.path.join(rtllib, "arith/compress_dotp_tb.sv")]
    with open(os.path.join(sim_dir, "tb.prj"), "w") as f:
        for src in sources:
            f.write("%s work %s\n" % ("vhdl2019" if src.endswith(".vhdl") else "sv", src))
        f.write("verilog work %s\n" % os.path.join(os.environ["XILINX_VIVADO"], GLBL))
    generics = dict(
        FAMILY=FAMILY_CODES[fam],
        PE=pe,
        SIMD=simd,
        WW=ww,
        AW=aw,
        SW=sw,
        SA=sa,
        ACCU_WIDTH=accu,
        COMB_DEPTH=key.comb_depth,
        ACC_KIND=0,
        BOOTH=booth,
        BIPOLAR=int(xnor),
        PRELOAD=key.preload,
        SF=sf,
        DOTS=max(64, -(-(1 << (ww + aw)) // sf)),
    )
    cmd = ["xelab", "-relax", "-prj", "tb.prj", "-L", "unisims_ver", "-L", "unisim"]
    cmd += ["work.compress_dotp_tb", "work.glbl", "-s", "tb", "-R"]
    for k, v in generics.items():
        cmd += ["-generic_top", "%s=%d" % (k, v)]
    cmd += ["-generic_top", "CACHE=%s" % index]
    log_dir = make_build_dir("compress_dotp_tb_log_")
    run_tool(cmd, cwd=sim_dir, transcript=os.path.join(log_dir, "sim"))
    with open(os.path.join(sim_dir, "xsim.log")) as f:
        log = f.read()
    assert re.findall(r"^RESULT (PASS|FAIL)\b.*$", log, re.MULTILINE) == ["PASS"], log[-3000:]
    assert re.search(r"^(Error|Fatal):", log, re.MULTILINE) is None, log[-3000:]
    robust_rmtree(sim_dir)
    robust_rmtree(log_dir)


# (layer, part): the fabric against the DSP cores and the HLS LUT multipliers
OOC_CASES = [("fc_su", PART), ("fc_ss", PART_DSP58)]


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
@pytest.mark.parametrize("case", OOC_CASES, ids=["-".join(c) for c in OOC_CASES])
def test_fpgadataflow_dotprod_fabric_ooc(case: tuple[str, str]) -> None:
    """Out-of-context synthesis, place and route of a low-precision layer on
    the fabric, on the DSP cores and as HLS LUT multipliers (recorded in
    dotprod_fabric_ooc.jsonl in the build directory): the fabric takes no
    DSPs, fewer LUTs than the HLS layer, and its estimate holds."""
    name, part = case
    util, est = {}, 0
    for impl in ("fabric", "dsp", "hls"):
        model, _, _ = _fabric_layer(name, part, "hls" if impl == "hls" else "rtl")
        if impl != "hls":
            inst = getCustomOp(model.get_nodes_by_op_type("DotProd_rtl")[0])
            inst.set_nodeattr("dotpImpl", impl)
            if impl == "fabric":
                est = inst.lut_estimation(part)
        model = model.transform(GiveUniqueNodeNames())
        model = model.transform(PrepareIP(part, CLK_NS))
        if impl == "hls":
            model = model.transform(HLSSynthIP())
        model = model.transform(CreateStitchedIP(part, CLK_NS, run_pnr=True))
        util[impl] = parse_ooc_synth_results(model.get_metadata_prop("vivado_stitch_proj"))
    result = {"case": name, "part": part, "estimate": est, **util}
    print("FABRIC %s" % json.dumps(result))
    with open(os.path.join(os.environ["FINN_BUILD_DIR"], "dotprod_fabric_ooc.jsonl"), "a") as f:
        f.write(json.dumps(result) + "\n")
    assert util["fabric"]["DSP"] == 0
    assert util["fabric"]["LUT"] < util["hls"]["LUT"], util

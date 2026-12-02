# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""RTL implementation of the DotProd layer: finn-rtllib's ``dotprod``
composition (``finn-rtllib/dotp/hdl/dotprod.sv``)

    [crop] -> [pad] -> input_gen -> dotp_axi -> [input_gen] -> [crop]

configured by the layer's lowering, plus what only the RTL kernel has:

- TH tiling (dense layers): TH output pixels (or input vectors) share a weight
  tile. The read nest gets the TH vectors innermost, the output reorder
  {TH/1, NF/TH} restores their order.
- Pixel lanes (depthwise layers): LANES adjacent output pixels per beat, read
  by input_gen from banks (``finn.util.taps``) and serialized by an output
  reorder taking LANES results per beat.
"""

import numpy as np
import os
from onnx import GraphProto
from qonnx.core.modelwrapper import ModelWrapper
from typing import Any

from finn.custom_op.fpgadataflow.dotprod import STREAMED_MEM_MODES, DotProd
from finn.custom_op.fpgadataflow.rtlbackend import RTLBackend
from finn.util.basic import (
    DSP_VERSIONS,
    get_dsp_block,
    get_dsp_datapath_limits,
    resolve_dsp_block,
)
from finn.util.data_packing import npy_to_rtlsim_input, rtlsim_output_to_npy
from finn.util.dotp_lowering import Border, FcLowering, Nest, make_nest
from finn.util.taps import Spec, generics
from finn.util.weight_layout import byte_aligned

RTL_FILES = [
    "dotp/hdl/dotp_pkg.sv",
    "dotp/hdl/dotp_add_multi.sv",
    "dotp/hdl/dotp.sv",
    "dotp/hdl/dotp_8sx9_dsp58.sv",
    "skid/skid.sv",
    "dotp/hdl/dotp_weights_tile.sv",
    "dotp/hdl/dotp_axi.sv",
    "input_gen/hdl/input_gen.sv",
    "pad/hdl/pad.sv",
    "crop/hdl/crop.sv",
    "dotp/hdl/dotprod.sv",
]

_BANK_KEYS = ("NB", "K", "SKEW", "Q", "G", "PHASE", "ROW_OR", "ADDR_REG", "CAP")


def dotprod_rtl_unsupported(inst: DotProd, fpgapart: str) -> str | None:
    """Why dotp_axi cannot compute the layer on the DSPs of fpgapart, None if
    it can: it multiplies signed weights of at least two bits with integer
    activations of at least two bits, within the DSP datapath."""
    idt, wdt, odt = (
        inst.get_input_datatype(0),
        inst.get_input_datatype(1),
        inst.get_output_datatype(),
    )
    if not (idt.is_integer() and wdt.is_integer()) or idt.bitwidth() < 2 or wdt.bitwidth() < 2:
        return f"operands {idt.name} x {wdt.name} are not integers of at least 2 bits"
    if not wdt.signed():
        return f"weights {wdt.name} are unsigned"
    if inst.get_nodeattr("PadValue") != 0:
        return "the pad stage pads zeros only"
    max_act, max_weight, max_acc = get_dsp_datapath_limits(get_dsp_block(fpgapart))
    # unsigned activations take an extra bit in the signed datapath; per
    # channel, the activations take the wide operand and the weights the narrow
    xbits = idt.bitwidth() + (not idt.signed())
    if inst.get_lowering().lanes:
        max_act, max_weight = max_weight, max_act
    if xbits > max_act or wdt.bitwidth() > max_weight:
        return f"operands {idt.name} x {wdt.name} exceed the DSP datapath"
    if odt.bitwidth() > max_acc:
        return f"accumulator {odt.name} exceeds the DSP datapath"
    return None


def _strip(levels: list[tuple[int, int]]) -> tuple[list[int], list[int]]:
    dims = [n for n, _ in levels]
    coefs = [c for _, c in levels]
    return dims, coefs


class DotProd_rtl(DotProd, RTLBackend):
    """DotProd on the finn-rtllib dotprod composition around dotp_axi."""

    def get_nodeattr_types(self) -> dict[str, Any]:
        my_attrs = {
            # tile height: TH vectors (output pixels) share a weight tile, dense only
            "TH": ("i", False, 1),
            # depthwise: adjacent output pixels computed per beat
            "Lanes": ("i", False, 1),
            # DSP generation of the target part, set by SpecializeLayers
            "dsp_block": ("s", False, "", {"", "DSP48E1", "DSP48E2", "DSP58"}),
        }
        my_attrs.update(DotProd.get_nodeattr_types(self))
        my_attrs.update(RTLBackend.get_nodeattr_types(self))
        return my_attrs

    def get_tile_height(self) -> int:
        return int(self.get_nodeattr("TH"))

    def get_pixel_lanes(self) -> int:
        return int(self.get_nodeattr("Lanes"))

    def get_config_errors(self) -> list[str]:
        errs = super().get_config_errors()
        lw = self.get_lowering()
        th, lanes = self.get_tile_height(), self.get_pixel_lanes()
        if self.get_nodeattr("mem_mode") not in STREAMED_MEM_MODES:
            errs.append("the RTL backend streams its weights (no internal_embedded)")
        if th < 1 or lanes < 1:
            errs.append(f"TH ({th}) and Lanes ({lanes}) must be positive")
        if th > 1:
            if lw.lanes or lw.phases > 1 or lw.kind == "deconv":
                errs.append(f"tiling (TH={th}) applies to dense layers only")
            elif isinstance(lw, FcLowering):
                if self.get_frames() % th != 0:
                    errs.append(f"TH ({th}) must divide the input vectors ({self.get_frames()})")
            elif lw.oshape[1] % th != 0:
                errs.append(f"TH ({th}) must divide the output width ({lw.oshape[1]})")
            if self.get_nodeattr("mem_mode") == "dynamic":
                errs.append("tiling excludes mem_mode dynamic")
        if lanes > 1:
            if not lw.lanes:
                errs.append(f"pixel lanes (Lanes={lanes}) apply to depthwise layers only")
            elif lw.oshape[1] % lanes != 0:
                errs.append(f"Lanes ({lanes}) must divide the output width ({lw.oshape[1]})")
        return errs

    # -----------------------------------------------------------------------
    # Composition

    def _read_nest(self) -> tuple[Nest, int, list[tuple[int, int]]]:
        """(read nest, LAST_MASK, parallel taps): the lowering's read nest
        with TH vectors innermost (tiling) or LANES output pixels per beat."""
        lw = self.get_lowering()
        pe, simd = self.get_nodeattr("PE"), self.get_nodeattr("SIMD")
        th, lanes = self.get_tile_height(), self.get_pixel_lanes()
        nest = lw.read_nest(simd, pe)
        levels = list(zip(nest.dims, nest.coefs))
        fm, red = nest.fm_size, nest.marker
        par: list[tuple[int, int]] = []
        if th > 1 or lanes > 1:
            if isinstance(lw, FcLowering):
                # the vectors are frames: TH of them make one frame
                vec = (1, fm)
                fm *= th
                pos = None
            else:
                # the output column level, below the row level unless OH = 1
                pos = int(lw.oshape[0] > 1)
                vec = levels[pos]
                cf = lw.elem_channels(simd, pe)
                cf = lw.ishape[-1] // cf
                stride = lw.stride[1]  # type: ignore[attr-defined]
                assert vec == (lw.oshape[1], stride * cf), f"{self.onnx_node.name}: {levels}"
            n = th * lanes
            if pos is not None:
                levels[pos] = (vec[0] // n, n * vec[1])
                if vec[0] == n:
                    del levels[pos]
            if th > 1:
                levels.append((th, vec[1]))
            else:
                par = [(lanes, vec[1])]
        d = len(levels)
        top = d - 1 - int(th > 1)
        mask = sum(1 << i for i in range(top - red + 1, top + 1))
        dims, coefs = _strip(levels)
        return Nest(fm, tuple(dims), tuple(coefs), -1), mask, par

    def _reorder(self) -> tuple[Nest | None, int]:
        """(output reorder nest, results per input beat) over elements of PE
        results, None if the dot products emit NHWC order."""
        lw = self.get_lowering()
        pe = self.get_nodeattr("PE")
        nf = lw.mh // pe
        th, lanes = self.get_tile_height(), self.get_pixel_lanes()
        if lanes > 1:
            return make_nest(nf * lanes, [(lanes, 1), (nf, lanes)], -1), lanes
        if th > 1:
            if nf == 1:
                return None, 1
            return make_nest(nf * th, [(th, 1), (nf, th)], -1), 1
        return lw.reorder_nest(pe), 1

    def get_generics(self, fpgapart: str, clk: float, narrow: bool = False) -> dict[str, Any]:
        """The generics of the dotprod composition; narrow: the weights never
        take the most negative value of their type."""
        lw = self.get_lowering()
        pe, simd = self.get_nodeattr("PE"), self.get_nodeattr("SIMD")
        idt, wdt, odt = (
            self.get_input_datatype(0),
            self.get_input_datatype(1),
            self.get_output_datatype(),
        )
        layout = self.get_weight_layout()
        dsp_block = resolve_dsp_block(self, fpgapart)
        e = self.get_elem_channels()
        h, w, c = (1, 1) + lw.ishape if len(lw.ishape) == 1 else lw.ishape
        crop = Border(*(max(0, -v) for v in lw.pad.onnx()))
        pad = Border(*(max(0, v) for v in lw.pad.onnx()))
        nest, mask, par = self._read_nest()
        g: dict[str, Any] = dict(
            VERSION=DSP_VERSIONS[dsp_block],
            DEPTHWISE=int(lw.lanes),
            PE=pe,
            SIMD=simd,
            LANES=self.get_pixel_lanes(),
            TH=self.get_tile_height(),
            WSIMD=layout.wsimd,
            SEGMENTLEN=self._segment_len(dsp_block, clk),
            ACTIVATION_WIDTH=idt.bitwidth(),
            WEIGHT_WIDTH=wdt.bitwidth(),
            ACCU_WIDTH=odt.bitwidth(),
            NARROW_WEIGHTS=int(narrow),
            SIGNED_ACTIVATIONS=int(idt.signed()),
            C=c,
            E=e,
            IH=h,
            IW=w,
            CROP_N=crop.top,
            CROP_E=crop.right,
            CROP_S=crop.bottom,
            CROP_W=crop.left,
            PAD_N=pad.top,
            PAD_E=pad.right,
            PAD_S=pad.bottom,
            PAD_W=pad.left,
            FM_SIZE=nest.fm_size,
            D=len(nest.dims),
            DIMS=list(nest.dims),
            COEFS=list(nest.coefs),
            LAST_MASK=mask,
        )
        if par:
            g["LANE_COEF"] = par[0][1]
            g.update(
                {k: v for k, v in generics(Spec(nest.fm_size, 1, nest.seq(), tuple(par))).items()}
            )
        reorder, ri = self._reorder()
        if reorder is not None:
            g.update(
                REORDER=1,
                R_FM_SIZE=reorder.fm_size,
                R_D=len(reorder.dims),
                R_DIMS=list(reorder.dims),
                R_COEFS=list(reorder.coefs),
                R_I=ri,
            )
            if ri > 1:
                bank = generics(Spec(reorder.fm_size, ri, reorder.seq()))
                g.update({"R_" + k: bank[k] for k in _BANK_KEYS})
        if lw.crop.any():
            oh, ow, mh = lw.out_full_shape
            g.update(
                OH=oh,
                OW=ow,
                OCF=mh // pe,
                OCROP_N=lw.crop.top,
                OCROP_E=lw.crop.right,
                OCROP_S=lw.crop.bottom,
                OCROP_W=lw.crop.left,
            )
        return g

    def _segment_len(self, dsp_block: str, clk: float) -> int:
        """DSP58 chain segment meeting the clock: ~0.741 ns through the first
        DSP, ~0.605 ns through each further one (as for MVAU_rtl)."""
        if dsp_block != "DSP58":
            return 0
        if clk <= 0.741:
            raise ValueError(f"{self.onnx_node.name}: infeasible clock target of {clk} ns")
        critical = int(np.floor((clk - 0.741) / 0.605 + 1))
        return int(min(critical, -(-self.get_nodeattr("SIMD") // 3)))

    # -----------------------------------------------------------------------
    # HDL generation

    def generate_hdl(self, model: ModelWrapper, fpgapart: str, clk: float) -> None:
        errs = self.get_config_errors()
        reason = dotprod_rtl_unsupported(self, fpgapart)
        if reason is not None:
            errs.append(reason)
        if errs:
            raise ValueError(f"{self.onnx_node.name}: {'; '.join(errs)}")
        code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen")
        self.generate_params(model, code_gen_dir)
        w = model.get_initializer(self.onnx_node.input[1])
        wdt = self.get_input_datatype(1)
        narrow = (
            w is not None
            and self.get_nodeattr("mem_mode") != "dynamic"
            and not self.get_nodeattr("runtime_writeable_weights")
            and float(np.min(w)) > wdt.min()
        )
        top = self.get_verilog_top_module_name()
        values: dict[str, Any] = {
            "TOP_MODULE_NAME": top,
            "WEIGHT_BITS": byte_aligned(self.get_instream_width(1)),
            "INPUT_BITS": self.get_instream_width_padded(0),
            "OUTPUT_BITS": self.get_outstream_width_padded(0),
        }
        g = self.get_generics(fpgapart, clk, narrow)
        lines = []
        for key, value in g.items():
            if isinstance(value, list):
                value = "'{%s}" % ", ".join(map(str, value))
            lines.append("\t\t.%s(%s)" % (key, value))
        values["GENERICS"] = ",\n".join(lines)
        hdl = os.path.join(os.environ["FINN_ROOT"], "finn-rtllib/dotp/hdl")
        for template, suffix in (
            ("dotprod_template.v", ".v"),
            ("dotprod_core_template.sv", "_core.sv"),
        ):
            with open(os.path.join(hdl, template)) as f:
                text = f.read()
            for key, value in values.items():
                text = text.replace(f"${key}$", str(value))
            with open(os.path.join(code_gen_dir, top + suffix), "w") as f:
                f.write(text)
        self.set_nodeattr("gen_top_module", top)
        self.set_nodeattr("ipgen_path", code_gen_dir)
        self.set_nodeattr("ip_path", code_gen_dir)

    def get_rtl_file_list(self, abspath: bool = False) -> list[str]:
        if abspath:
            code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen") + "/"
            rtllib = os.path.join(os.environ["FINN_ROOT"], "finn-rtllib") + "/"
        else:
            code_gen_dir = rtllib = ""
        top = self.get_nodeattr("gen_top_module")
        return [rtllib + f for f in RTL_FILES] + [
            f"{code_gen_dir}{top}_core.sv",
            f"{code_gen_dir}{top}.v",
        ]

    def code_generation_ipi(self) -> list[str]:
        """The layer as a module reference with an outside weight stream
        (mem_mode external). The weight servers of the other mem_modes join
        with the flow integration."""
        mem_mode = self.get_nodeattr("mem_mode")
        if mem_mode != "external":
            raise NotImplementedError(
                f"{self.onnx_node.name}: block design of mem_mode {mem_mode} not available yet"
            )
        cmd = ["add_files -norecurse %s" % f for f in self.get_rtl_file_list(abspath=True)]
        name = self.onnx_node.name
        cmd.append(
            "create_bd_cell -type module -reference %s %s"
            % (self.get_nodeattr("gen_top_module"), name)
        )
        cmd.append(
            "connect_bd_net [get_bd_pins %s/ap_clk] [get_bd_pins %s/ap_clk2x]" % (name, name)
        )
        return cmd

    # -----------------------------------------------------------------------
    # Simulation

    def execute_node(self, context: dict[str, np.ndarray], graph: GraphProto) -> None:
        """The layer in rtlsim, else the Python reference."""
        if self.get_nodeattr("exec_mode") != "rtlsim":
            DotProd.execute_node(self, context, graph)
            return
        node = self.onnx_node
        code_gen_dir = self.get_nodeattr("code_gen_dir_ipgen")
        x = self.prepare_kernel_input(context[node.input[0]])
        np.save(os.path.join(code_gen_dir, "input_0.npy"), x.reshape(self.get_folded_input_shape()))
        np.save(
            os.path.join(code_gen_dir, "input_1.npy"),
            self.get_weight_stream(context[node.input[1]]),
        )
        inputs = {
            "in%d"
            % i: npy_to_rtlsim_input(
                os.path.join(code_gen_dir, "input_%d.npy" % i),
                self.get_input_datatype(i),
                self.get_instream_width(i),
            )
            for i in (0, 1)
        }
        io_dict: dict[str, dict[str, list]] = {"inputs": inputs, "outputs": {"out0": []}}
        sim = self.get_rtlsim()
        self.reset_rtlsim(sim)
        self.rtlsim_multi_io(sim, io_dict)
        self.close_rtlsim(sim)
        odt = self.get_output_datatype()
        out_npy = os.path.join(code_gen_dir, "output.npy")
        rtlsim_output_to_npy(
            io_dict["outputs"]["out0"],
            out_npy,
            odt,
            self.get_folded_output_shape(),
            self.get_outstream_width(),
            odt.bitwidth(),
        )
        y = np.load(out_npy).astype(np.float32)
        context[node.output[0]] = y.reshape(context[node.output[0]].shape)

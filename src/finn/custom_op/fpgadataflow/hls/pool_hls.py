# Copyright (C) 2023-2024, Advanced Micro Devices, Inc.
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of FINN nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import numpy as np
from onnx import GraphProto
from typing import Any

from finn.custom_op.fpgadataflow.hlsbackend import HLSBackend
from finn.custom_op.fpgadataflow.pool import Pool
from finn.util.data_packing import hls_datatype_str


class Pool_hls(Pool, HLSBackend):
    """Consolidated HLS pooling: fuses finn::Pad + finn::InputGen + finn::Pool
    into a single HLS dataflow kernel.

    Input shape (BatchSize, IFMDim_H, IFMDim_W, Channels)  — raw feature map
    Output shape (BatchSize, OutImgDim_H, OutImgDim_W, Channels)

    Channels can be folded using PE.
    """

    def get_nodeattr_types(self) -> dict[str, Any]:
        my_attrs = {}
        my_attrs.update(Pool.get_nodeattr_types(self))
        my_attrs.update(HLSBackend.get_nodeattr_types(self))
        return my_attrs

    def global_includes(self) -> None:
        includes = ['#include "nonlin/pool.hpp"', '#include "shape/input_gen.hpp"']
        pad = self.get_nodeattr("Padding")
        if any(p != 0 for p in pad):
            includes.append('#include "shape/pad.hpp"')
        self.code_gen_dict["$GLOBALS$"] = includes

    def defines(self, var: str) -> None:
        pe = self.get_nodeattr("PE")
        ch = self.get_nodeattr("Channels")
        cf = ch // pe
        kh, kw = self.get_nodeattr("KernelSize")
        sh, sw = self.get_nodeattr("Stride")
        ifm_h, ifm_w = self.get_nodeattr("IFMDim")
        ofm_h, ofm_w = self.get_nodeattr("OutImgDims")
        pad = self.get_nodeattr("Padding")
        has_padding = any(p != 0 for p in pad)

        # Padded dimensions (what input_gen sees)
        ph = ifm_h + pad[0] + pad[2]
        pw = ifm_w + pad[1] + pad[3]

        defines = [
            "static constexpr unsigned PE = {};".format(pe),
            "static constexpr unsigned CF = {};".format(cf),
            "static constexpr unsigned H = {};".format(ph),
            "static constexpr unsigned W = {};".format(pw),
            "static constexpr unsigned KH = {};".format(kh),
            "static constexpr unsigned KW = {};".format(kw),
            "static constexpr unsigned SH = {};".format(sh),
            "static constexpr unsigned SW = {};".format(sw),
            "static constexpr unsigned OH = {};".format(ofm_h),
            "static constexpr unsigned OW = {};".format(ofm_w),
        ]
        if has_padding:
            defines += [
                "static constexpr unsigned IFM_H = {};".format(ifm_h),
                "static constexpr unsigned IFM_W = {};".format(ifm_w),
                "static constexpr unsigned PAD_N = {};".format(pad[0]),
                "static constexpr unsigned PAD_W = {};".format(pad[1]),
                "static constexpr unsigned PAD_S = {};".format(pad[2]),
                "static constexpr unsigned PAD_E = {};".format(pad[3]),
                "static constexpr bool EAGER = {};".format(
                    "true" if self.get_nodeattr("Eager") else "false"
                ),
            ]
        self.code_gen_dict["$DEFINES$"] = defines

    def docompute(self) -> None:
        pe = self.get_nodeattr("PE")
        fxn = self.get_nodeattr("Function")
        idt = self.get_input_datatype()
        odt = self.get_output_datatype()
        i_tensor_dt = "tensor<%s, %d>" % (hls_datatype_str(idt), pe)
        o_tensor_dt = "tensor<%s, %d>" % (hls_datatype_str(odt), pe)

        pad = self.get_nodeattr("Padding")
        has_padding = any(p != 0 for p in pad)

        lines = []

        # Pool functor type (template parameter F of finn::Pool)
        if fxn == "MaxPool":
            pool_type = "finn::MaxPool<%s>" % o_tensor_dt
        elif fxn == "QuantAvgPool":
            shift = self.get_nodeattr("Size")
            accum_bits = self.get_nodeattr("AccumBits")
            act_tensor_dt = "tensor<ap_%sint<%d>, %d>" % (
                "" if idt.signed() else "u",
                accum_bits,
                pe,
            )
            pool_type = "finn::QuantAvgPool<%s,%s,%d>" % (o_tensor_dt, act_tensor_dt, shift)
        else:
            raise Exception("Pool doesn't currently support " + fxn)

        # input_gen loop nest for depthwise 2D pooling with stride:
        #   for oh in OH: for ow in OW: for cf in CF: for kh in KH: for kw in KW:
        #     addr = (oh*SH+kh)*W*CF + (ow*SW+kw)*CF + cf
        # M=2: flit_t last marker fires upon completion of 2 innermost loops
        #       (KW and KH), i.e. every KH*KW = K elements — one kernel window.
        ig_nest = "2, H*W*CF, OH, SH*W*CF, OW, SW*CF, CF, 1, KH, W*CF, KW, CF"
        ig_cls = "finn::InputGen<%s, %s>" % (i_tensor_dt, ig_nest)
        flit_dt = "flit_t<%s>" % i_tensor_dt
        pool_cls = "finn::Pool<%s>" % pool_type

        if has_padding:
            # Pad value expression
            pad_val = self.get_nodeattr("PadValue")
            lines.append('static hls::stream<%s>  padded("padded");' % i_tensor_dt)
            lines.append("#pragma HLS stream depth=2 variable=padded")
            lines.append('static hls::stream<%s>  feed("feed");' % flit_dt)
            lines.append("#pragma HLS stream depth=2 variable=feed")
            # Build pad value initializer (broadcasting constructor)
            pad_cls = "finn::Pad<%s, IFM_H, IFM_W, CF, PAD_N, PAD_E, PAD_S, PAD_W, 1, 1, EAGER>" % (
                i_tensor_dt
            )
            pad_elem = "%s(%s(%d))" % (i_tensor_dt, hls_datatype_str(idt), pad_val)
            lines += self.kernel_object(pad_cls, "padding", ["in0_V", "padded", pad_elem])
            lines += self.kernel_object(ig_cls, "read_gen", ["padded", "feed"])
            lines += self.kernel_object(pool_cls, "pooling", ["feed", "out0_V"])
        else:
            lines.append('static hls::stream<%s>  feed("feed");' % flit_dt)
            lines.append("#pragma HLS stream depth=2 variable=feed")
            lines += self.kernel_object(ig_cls, "read_gen", ["in0_V", "feed"])
            lines += self.kernel_object(pool_cls, "pooling", ["feed", "out0_V"])

        self.code_gen_dict["$DOCOMPUTE$"] = lines

    def pragmas(self) -> None:
        super().pragmas()
        self.code_gen_dict["$PRAGMAS$"].append("#pragma HLS dataflow disable_start_propagation")
        self.code_gen_dict["$PRAGMAS$"].append("#pragma HLS aggregate variable=in0_V compact=bit")
        self.code_gen_dict["$PRAGMAS$"].append("#pragma HLS aggregate variable=out0_V compact=bit")

    def timeout_value(self) -> None:
        """The cppsim loop stops after this many consecutive calls without
        output.  input_gen must buffer up to (KH-1) padded rows of CF folds
        before the first window completes, which exceeds the default of 1000
        for wide/deeply folded inputs and left the final stream read blocking
        forever.  Bound it by the expected cycle count instead."""
        self.code_gen_dict["$TIMEOUT_VALUE$"] = [str(self.get_exp_cycles() + 1000)]

    def ipgen_extra_directives(self) -> list[str]:
        "Return a list of extra tcl directives for HLS synthesis."
        return ["config_compile -pipeline_style flp"]

    def blackboxfunction(self) -> None:
        pe = self.get_nodeattr("PE")
        idt = self.get_input_datatype()
        odt = self.get_output_datatype()
        i_tensor_dt = "tensor<%s, %d>" % (hls_datatype_str(idt), pe)
        o_tensor_dt = "tensor<%s, %d>" % (hls_datatype_str(odt), pe)

        self.code_gen_dict["$BLACKBOXFUNCTION$"] = [
            "void %s(hls::stream<%s> &in0_V, hls::stream<%s> &out0_V)"
            % (self.onnx_node.name, i_tensor_dt, o_tensor_dt)
        ]

    def execute_node(self, context: dict[str, np.ndarray], graph: GraphProto) -> None:
        HLSBackend.execute_node(self, context, graph)

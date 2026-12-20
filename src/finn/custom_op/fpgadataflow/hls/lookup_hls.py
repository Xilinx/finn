# Copyright (C) 2023, Advanced Micro Devices, Inc.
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
from math import ceil, log2
from onnx import GraphProto, NodeProto
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from typing import Any

from finn.custom_op.fpgadataflow.hlsbackend import HLSBackend
from finn.custom_op.fpgadataflow.lookup import Lookup
from finn.util import releases
from finn.util.basic import get_vivado_version, is_versal
from finn.util.data_packing import hls_datatype_str, numpy_to_hls_code

RAM_STYLES = {"auto": "AUTO", "block": "BRAM", "distributed": "LUTRAM", "ultra": "URAM"}


def pack_bytes_as_hex_lines(rows: np.ndarray, line_bits: int) -> str:
    """The hex lines of 8-bit integer rows, one line of line_bits per row, as
    ``pack_innermost_dim_as_hex_string(rows, <8-bit type>, line_bits, True, prefix="")``
    writes them (element 0 in the least significant byte, two's complement), but
    vectorized: the external embedding tables reach hundreds of thousands of rows,
    which the generic packer converts element by element."""
    nbytes = line_bits // 8
    assert (
        line_bits % 8 == 0 and rows.ndim == 2 and rows.shape[1] <= nbytes
    ), "%d-element rows do not fit %d-bit lines" % (rows.shape[1], line_bits)
    data = np.zeros((rows.shape[0], nbytes), dtype=np.uint8)
    # the last element in the most significant byte, leading zeros above the row
    data[:, nbytes - rows.shape[1] :] = (rows[:, ::-1].astype(np.int64) & 0xFF).astype(np.uint8)
    text = data.tobytes().hex()
    width = 2 * nbytes
    return "".join(text[i : i + width] + "\n" for i in range(0, len(text), width))


class Lookup_hls(Lookup, HLSBackend):
    "Streaming elementwise HLS lookup, mapping indices to values."

    def __init__(self, onnx_node: NodeProto, **kwargs: Any) -> None:
        super().__init__(onnx_node, **kwargs)

    def get_nodeattr_types(self) -> dict[str, Any]:
        my_attrs = {}
        my_attrs.update(Lookup.get_nodeattr_types(self))
        my_attrs.update(HLSBackend.get_nodeattr_types(self))
        return my_attrs

    def _check_uram_codegen_support(self, fpgapart: str) -> None:
        mem_mode = self.get_nodeattr("mem_mode")
        ram_style = self.get_nodeattr("ram_style")
        if mem_mode != "internal_embedded" or ram_style != "ultra":
            return
        assert is_versal(fpgapart), (
            "Lookup_hls with internal_embedded URAM requires a Versal target. "
            "Use a non-URAM ram_style or an external/runtime-writeable memory implementation "
            "for non-Versal targets."
        )
        assert not releases.affects("uram-init", get_vivado_version()), (
            "Lookup_hls with internal_embedded URAM requires Vitis HLS "
            f"{releases.minimum('uram-init')} or newer because older HLS versions cannot "
            "initialize URAM-backed global/static embedding tables."
        )

    def code_generation_ipgen(self, model: ModelWrapper, fpgapart: str, clk: float) -> None:
        """Generates c++ code and tcl script for ip generation."""
        self._check_uram_codegen_support(fpgapart)
        super().code_generation_ipgen(model, fpgapart, clk)

    def global_includes(self) -> None:
        mem_mode = self.get_nodeattr("mem_mode")
        global_incls = []
        global_incls.append('#include "shape/lookup.hpp"')
        if mem_mode == "internal_embedded":
            global_incls.append('#include "embeddings.hpp"')
        self.code_gen_dict["$GLOBALS$"] = global_incls

    def defines(self, var: str) -> None:
        dtype = self.get_input_datatype()
        elem_hls_type = hls_datatype_str(dtype)
        emb_type = DataType[self.get_nodeattr("EmbeddingType")]
        emb_hls_type = hls_datatype_str(emb_type)
        emb_dim = self.get_nodeattr("EmbeddingDim")
        mem_mode = self.get_nodeattr("mem_mode")
        my_defines = []
        if mem_mode == "external":
            ext_mem_width = self.get_nodeattr("ext_mem_width")
            ext_mem_emb_size = self.get_folded_output_shape()[-2]
            ext_mem_emb_align = ceil(log2(ext_mem_emb_size))
            my_defines.append("static constexpr unsigned MemBits = %d;" % ext_mem_width)
            my_defines.append("static constexpr unsigned EmbeddingSize = %d;" % ext_mem_emb_size)
            my_defines.append("static constexpr unsigned EmbeddingAlign = %d;" % ext_mem_emb_align)
            my_defines.append("using T_SRC = %s;" % elem_hls_type)
            my_defines.append("using T_DST = ap_uint<MemBits>;")
        elif mem_mode == "internal_embedded":
            my_defines.append(
                "static constexpr unsigned NumEmbeddings = %d;" % self.get_nodeattr("NumEmbeddings")
            )
            my_defines.append("static constexpr unsigned EmbeddingDim = %d;" % emb_dim)
            my_defines.append("using InputType = %s;" % elem_hls_type)
            my_defines.append("using EmbeddingType = %s;" % emb_hls_type)
        self.code_gen_dict["$DEFINES$"] = my_defines

    def dataoutstrm(self) -> None:
        code_gen_dir = self.get_nodeattr("code_gen_dir_cppsim")
        npy_type = "float"
        npy_out = "%s/output_0.npy" % code_gen_dir
        oshape = self.get_folded_output_shape()
        oshape_cpp_str = str(tuple(int(x) for x in oshape)).replace("(", "{").replace(")", "}")

        self.code_gen_dict["$DATAOUTSTREAM$"] = [
            'tensorstream2npy<%s>(strm0, %s, "%s");' % (npy_type, oshape_cpp_str, npy_out)
        ]

    def docompute(self) -> None:
        mem_mode = self.get_nodeattr("mem_mode")
        if mem_mode == "internal_embedded":
            cls = "finn::Lookup<NumEmbeddings, EmbeddingDim, InputType, EmbeddingType>"
            self.code_gen_dict["$DOCOMPUTE$"] = self.kernel_object(
                cls, "lookup", ["in0_V", "out0_V", "embeddings"], reset=False
            )
        elif mem_mode == "external":
            cls = "finn::LookupExt<EmbeddingSize, clog2(EmbeddingSize), T_SRC, T_DST>"
            args = ["in0_V", "out0_V", "mem", "size", "oob_count", "oob_irq"]
            self.code_gen_dict["$DOCOMPUTE$"] = self.kernel_object(cls, "lookup_ext", args)

    def blackboxfunction(self) -> None:
        mem_mode = self.get_nodeattr("mem_mode")
        if mem_mode == "internal_embedded":
            i_hls_type = hls_datatype_str(self.get_input_datatype())
            i_fold = self.get_folded_input_shape()[-1]
            emb_hls_type = hls_datatype_str(DataType[self.get_nodeattr("EmbeddingType")])
            emb_dim = self.get_nodeattr("EmbeddingDim")
            self.code_gen_dict["$BLACKBOXFUNCTION$"] = [
                "void %s(hls::stream<tensor<%s,%d>> &in0_V, "
                "hls::stream<tensor<%s,%d>> &out0_V)"
                % (self.onnx_node.name, i_hls_type, i_fold, emb_hls_type, emb_dim)
            ]
        elif mem_mode == "external":
            self.code_gen_dict["$BLACKBOXFUNCTION$"] = [
                "void "
                + self.onnx_node.name
                + "(hls::stream<T_SRC> &in0_V, hls::stream<T_DST> &out0_V, "
                + "T_DST const *const  mem, unsigned const size, "
                + "unsigned &oob_count, bool &oob_irq)"
            ]

    def pragmas(self) -> None:
        mem_mode = self.get_nodeattr("mem_mode")
        my_pragmas = ["#pragma HLS INTERFACE axis port=in0_V"]
        my_pragmas.append("#pragma HLS INTERFACE axis port=out0_V")
        my_pragmas.append("#pragma HLS INTERFACE ap_ctrl_none port=return")
        my_pragmas.append("#pragma HLS DATAFLOW disable_start_propagation")
        if mem_mode == "internal_embedded":
            ram_style = RAM_STYLES[self.get_nodeattr("ram_style")]
            storage_type = "RAM_S2P" if ram_style == "URAM" else "ROM_2P"
            my_pragmas.append(
                "#pragma HLS BIND_STORAGE variable=embeddings "
                "type=%s impl=%s" % (storage_type, ram_style)
            )
        elif mem_mode == "external":
            my_pragmas.append("#pragma HLS INTERFACE m_axi offset=slave port=mem")
            my_pragmas.append("#pragma HLS INTERFACE s_axilite port=mem bundle=control")
            my_pragmas.append("#pragma HLS INTERFACE s_axilite port=size bundle=control")
            my_pragmas.append("#pragma HLS INTERFACE s_axilite port=oob_count bundle=control")
            my_pragmas.append("#pragma HLS INTERFACE ap_none port=oob_irq")
        else:
            raise Exception("Unrecognized mem_mode: " + mem_mode)
        self.code_gen_dict["$PRAGMAS$"] = my_pragmas

    def generate_params(self, model: ModelWrapper, path: str, fpgapart: str | None = None) -> None:
        mem_mode = self.get_nodeattr("mem_mode")
        embeddings = model.get_initializer(self.onnx_node.input[1])
        if mem_mode == "internal_embedded":
            code_gen_dir = path
            weight_filename = "{}/embeddings.hpp".format(code_gen_dir)
            edt = DataType[self.get_nodeattr("EmbeddingType")]
            # obits = self.get_outstream_width()
            # packed_output_hls_type = "ap_uint<%d>" % obits
            assert np.vectorize(edt.allowed)(
                embeddings
            ).all(), "Embeddings can't be expressed with type %s" % str(edt)
            # aggregate initialization: tensor<EmbeddingType, EmbeddingDim>
            # handles element-to-bit mapping internally, no reversal needed
            emb_hls_type = hls_datatype_str(edt)
            emb_dim = self.get_nodeattr("EmbeddingDim")
            num_emb = self.get_nodeattr("NumEmbeddings")
            init_code = numpy_to_hls_code(embeddings, edt, "embeddings", False, True)
            decl = "tensor<%s, %d> embeddings[%d] = \n" % (emb_hls_type, emb_dim, num_emb)
            f_thresh = open(weight_filename, "w")
            f_thresh.write(decl + init_code)
            f_thresh.close()
        elif mem_mode == "external":
            edt = DataType[self.get_nodeattr("EmbeddingType")]
            ext_mem_width = self.get_nodeattr("ext_mem_width")
            assert edt.bitwidth() == 8, (
                "Lookup with mem_mode=external "
                + "only works with 8-bit embeddings but found "
                + str(edt)
            )
            emb_dim = self.get_nodeattr("EmbeddingDim")
            # need to zero-pad embeddings in external mode for burst alignment
            # compute how much padding we need
            emb_elems_per_ext_mem_width = self.get_folded_output_shape()[-1]
            ext_mem_emb_size = self.get_folded_output_shape()[-2]
            ext_mem_emb_align = ceil(log2(ext_mem_emb_size))
            align_factor = int((ext_mem_width / 8) * 2**ext_mem_emb_align)
            pad_amount = align_factor - emb_dim
            embeddings_padded = np.pad(embeddings, [(0, 0), (0, pad_amount)])
            # reshape for packing the innermost dim
            embeddings_padded = embeddings_padded.reshape(-1, emb_elems_per_ext_mem_width)
            weight_filename = "%s/%s.dat" % (path, self.onnx_node.name)
            with open(weight_filename, "w") as f:
                f.write(pack_bytes_as_hex_lines(embeddings_padded, ext_mem_width))
        else:
            raise Exception("Unrecognized mem_mode: " + mem_mode)

    def execute_node(self, context: dict[str, np.ndarray], graph: GraphProto) -> None:
        mem_mode = self.get_nodeattr("mem_mode")
        assert (
            mem_mode == "internal_embedded"
        ), "Only mem_mode=internal_embedded is supported for simulation of Lookup layer"
        HLSBackend.execute_node(self, context, graph)

    def get_ap_int_max_w(self) -> int:
        parent_max = super().get_ap_int_max_w()
        mem_mode = self.get_nodeattr("mem_mode")
        ext_mem_width: int = self.get_nodeattr("ext_mem_width")
        if mem_mode == "external":
            return max(ext_mem_width, parent_max)
        else:
            return parent_max

# Copyright (C) 2021-2022, Xilinx, Inc.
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

import pytest

import numpy as np
import torch
from brevitas.export import export_qonnx
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.general import GiveUniqueNodeNames
from qonnx.transformation.infer_datatypes import InferDataTypes
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.util.basic import gen_finn_dt_tensor
from qonnx.util.cleanup import cleanup as qonnx_cleanup
from torch import nn

from finn.core.onnx_exec import execute_onnx
from finn.custom_op.fpgadataflow.hls.lookup_hls import pack_bytes_as_hex_lines
from finn.transformation.fpgadataflow.compile_cppsim import CompileCppSim
from finn.transformation.fpgadataflow.convert_to_hw_layers import InferLookupLayer
from finn.transformation.fpgadataflow.create_stitched_ip import CreateStitchedIP
from finn.transformation.fpgadataflow.hlssynth_ip import HLSSynthIP
from finn.transformation.fpgadataflow.minimize_weight_bit_width import (
    MinimizeWeightBitWidth,
)
from finn.transformation.fpgadataflow.prepare_cppsim import PrepareCppSim
from finn.transformation.fpgadataflow.prepare_ip import PrepareIP
from finn.transformation.fpgadataflow.prepare_rtlsim import PrepareRTLSim
from finn.transformation.fpgadataflow.set_exec_mode import SetExecMode
from finn.transformation.fpgadataflow.specialize_layers import SpecializeLayers
from finn.transformation.qonnx.convert_qonnx_to_finn import ConvertQONNXtoFINN
from finn.util import releases
from finn.util.basic import get_vivado_version, make_build_dir, robust_rmtree
from finn.util.data_packing import pack_innermost_dim_as_hex_string
from finn_test_helpers import tree_model_test


def make_lookup_model(embeddings, ishape, idt, edt, build_dir):
    export_onnx_path = f"{build_dir}/test_lookup.onnx"
    num_embeddings, embedding_dim = embeddings.shape

    class LookupModel(nn.Module):
        def __init__(self, num_embeddings, embedding_dim):
            super().__init__()
            self.lookup = nn.Embedding(num_embeddings=num_embeddings, embedding_dim=embedding_dim)

        def forward(self, x):
            x = self.lookup(x)
            return x

    torch_model = LookupModel(num_embeddings, embedding_dim)
    input_t = torch.zeros(ishape, dtype=torch.int64)
    export_qonnx(torch_model, input_t, export_onnx_path, opset_version=11, dynamo=False)
    qonnx_cleanup(export_onnx_path, out_file=export_onnx_path)
    model = ModelWrapper(export_onnx_path)
    model = model.transform(ConvertQONNXtoFINN())
    model = model.transform(InferShapes())
    iname = model.get_first_global_in()
    ename = model.graph.node[0].input[0]
    model.set_tensor_datatype(iname, idt)
    eshape = model.get_tensor_shape(ename)
    assert tuple(eshape) == embeddings.shape
    model.set_initializer(ename, embeddings)
    model.set_tensor_datatype(ename, edt)
    model = model.transform(InferShapes())
    model = model.transform(InferDataTypes())
    return model


# embedding DataType
@pytest.mark.parametrize("edt", [DataType["FIXED<8,2>"]])
# other embedding config
@pytest.mark.parametrize(
    "embedding_cfg", [(130, DataType["UINT8"], 25), (5145, DataType["UINT16"], 20)]
)
# execution mode
@pytest.mark.parametrize("exec_mode", ["cppsim", "rtlsim"])
# fpga part and ram style combinations
@pytest.mark.parametrize(
    "fpga_part, ram_style",
    [
        ("xczu3eg-sbva484-1-e", "auto"),
        ("xczu3eg-sbva484-1-e", "block"),
        ("xczu3eg-sbva484-1-e", "distributed"),
        ("xcvc1902-vsva2197-2MP-e-S", "ultra"),  # URAM requires Versal
    ],
)
@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
def test_fpgadataflow_lookup(edt, embedding_cfg, exec_mode, fpga_part, ram_style):
    build_dir = make_build_dir(prefix="test_fpgadataflow_lookup_")
    try:
        _test_fpgadataflow_lookup(edt, embedding_cfg, exec_mode, fpga_part, ram_style, build_dir)
    finally:
        robust_rmtree(build_dir)


def _test_fpgadataflow_lookup(edt, embedding_cfg, exec_mode, fpga_part, ram_style, build_dir):
    # Skip URAM on old Vivado versions
    if ram_style == "ultra":
        if releases.affects("uram-init", get_vivado_version()):
            pytest.skip(f"URAM lookup requires Vivado {releases.minimum('uram-init')}+")

    ishape = (1, 10)
    num_embeddings, idt, embedding_dim = embedding_cfg
    eshape = (num_embeddings, embedding_dim)
    exp_oshape = tuple(list(ishape) + [embedding_dim])
    embeddings = gen_finn_dt_tensor(edt, eshape)
    model = make_lookup_model(embeddings, ishape, idt, edt, build_dir)
    assert len(model.graph.node) == 1
    assert model.graph.node[0].op_type == "Gather"
    iname = model.get_first_global_in()
    ename = model.graph.node[0].input[0]
    oname = model.get_first_global_out()
    assert model.get_tensor_datatype(iname) == idt
    assert model.get_tensor_datatype(ename) == edt
    assert model.get_tensor_datatype(oname) == edt
    assert tuple(model.get_tensor_shape(ename)) == eshape
    assert tuple(model.get_tensor_shape(oname)) == exp_oshape
    assert (model.get_initializer(ename) == embeddings).all()
    itensor = gen_finn_dt_tensor(idt, ishape).astype(np.int64)
    itensor = np.clip(itensor, 0, num_embeddings - 1)
    ret = execute_onnx(model, {iname: itensor})
    exp_out = np.take(embeddings, itensor, axis=0)
    assert (exp_out == ret[oname]).all()
    # call transformation to convert to HW layer and verify conversion
    model = model.transform(InferLookupLayer())
    assert model.graph.node[0].op_type == "Lookup"
    assert model.graph.node[0].input[0] == iname
    assert model.graph.node[0].input[1] == ename
    assert model.graph.node[0].output[0] == oname
    ret_hw = execute_onnx(model, {iname: itensor})
    assert (exp_out == ret_hw[oname]).all()

    # MinimizeWeightBitWidth - should optimize EmbeddingType based on actual values
    model = model.transform(MinimizeWeightBitWidth())
    new_edt_name = getCustomOp(model.graph.node[0]).get_nodeattr("EmbeddingType")
    new_edt = DataType[new_edt_name]
    # Verify embeddings still fit in the (possibly narrowed) datatype
    new_embeddings = model.get_initializer(ename)
    assert new_embeddings.min() >= new_edt.min()
    assert new_embeddings.max() <= new_edt.max()

    # call transformation to convert abstraction layer into HLS layer
    model = model.transform(SpecializeLayers(fpga_part))
    assert model.graph.node[0].op_type == "Lookup_hls"
    # set the ram_style attribute
    getCustomOp(model.graph.node[0]).set_nodeattr("ram_style", ram_style)
    if exec_mode == "cppsim":
        model = model.transform(GiveUniqueNodeNames())
        model = model.transform(PrepareCppSim())
        model = model.transform(CompileCppSim())
        model = model.transform(SetExecMode("cppsim"))
    elif exec_mode == "rtlsim":
        model = model.transform(GiveUniqueNodeNames())
        model = model.transform(PrepareIP(fpga_part, 10))
        model = model.transform(HLSSynthIP())
        model = model.transform(SetExecMode("rtlsim"))
        model = model.transform(PrepareRTLSim())
    ret_sim = execute_onnx(model, {iname: itensor})
    assert (exp_out == ret_sim[oname]).all()


@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
def test_fpgadataflow_lookup_external():
    build_dir = make_build_dir(prefix="test_fpgadataflow_lookup_external_")
    try:
        _test_fpgadataflow_lookup_external(build_dir)
    finally:
        robust_rmtree(build_dir)


def _test_fpgadataflow_lookup_external(build_dir):
    fpga_part = "xczu3eg-sbva484-1-e"
    edt = DataType["INT8"]
    embedding_cfg = (200000, DataType["UINT32"], 300)
    ishape = (1, 600)
    num_embeddings, idt, embedding_dim = embedding_cfg
    eshape = (num_embeddings, embedding_dim)
    exp_oshape = tuple(list(ishape) + [embedding_dim])
    embeddings = gen_finn_dt_tensor(edt, eshape)
    model = make_lookup_model(embeddings, ishape, idt, edt, build_dir)
    assert len(model.graph.node) == 1
    assert model.graph.node[0].op_type == "Gather"
    iname = model.get_first_global_in()
    ename = model.graph.node[0].input[0]
    oname = model.get_first_global_out()
    assert model.get_tensor_datatype(iname) == idt
    assert model.get_tensor_datatype(ename) == edt
    assert model.get_tensor_datatype(oname) == edt
    assert tuple(model.get_tensor_shape(ename)) == eshape
    assert tuple(model.get_tensor_shape(oname)) == exp_oshape
    assert (model.get_initializer(ename) == embeddings).all()
    model = model.transform(InferLookupLayer())
    assert model.graph.node[0].op_type == "Lookup"
    model = model.transform(SpecializeLayers(fpga_part))
    assert model.graph.node[0].op_type == "Lookup_hls"
    assert model.graph.node[0].input[0] == iname
    assert model.graph.node[0].input[1] == ename
    assert model.graph.node[0].output[0] == oname
    getCustomOp(model.graph.node[0]).set_nodeattr("mem_mode", "external")
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(PrepareIP(fpga_part, 10))
    model = model.transform(HLSSynthIP())
    model = model.transform(CreateStitchedIP(fpga_part, 10.0))
    ifnames = eval(model.get_metadata_prop("vivado_stitch_ifnames"))
    # check some generated files/interfaces for the generated stitched IP
    assert ifnames["aximm"] == [["m_axi_gmem0", 32]]
    assert ifnames["s_axis"] == [["s_axis_0", 32]]
    assert ifnames["m_axis"] == [["m_axis_0", 32]]
    assert ifnames["axilite"] == ["s_axi_control_0"]


# The Lookup_hls tree model is a pass-through (one index in, one embedding word
# out per cycle) for internal_embedded; external declines to rtlsim.
@pytest.mark.parametrize(
    "embedding_cfg", [(130, DataType["UINT8"], 25), (5145, DataType["UINT16"], 20)]
)
@pytest.mark.parametrize("ishape", [(1, 10), (1, 64)])
@pytest.mark.fpgadataflow
@pytest.mark.vivado
@pytest.mark.slow
@pytest.mark.node_tree_modeling
def test_fpgadataflow_analytical_characterization_lookup(embedding_cfg, ishape):
    build_dir = make_build_dir(prefix="test_fpgadataflow_lookup_tav_")
    try:
        num_embeddings, idt, embedding_dim = embedding_cfg
        edt = DataType["FIXED<8,2>"]
        embeddings = gen_finn_dt_tensor(edt, (num_embeddings, embedding_dim))
        model = make_lookup_model(embeddings, ishape, idt, edt, build_dir)
        model = model.transform(InferLookupLayer())
        part = "xczu3eg-sbva484-1-e"
        model = model.transform(SpecializeLayers(part))
        assert model.graph.node[0].op_type == "Lookup_hls"
        assert getCustomOp(model.graph.node[0]).get_nodeattr("mem_mode") == "internal_embedded"

        node_details = ("Lookup", embedding_cfg, ishape)
        # a pass-through: the same budget as the elementwise operations
        assert tree_model_test(
            model, node_details, part, 10, 0.02, 0.05, 5, 20
        ), "characterized TAV does not match RTLsim'd one!"
    finally:
        robust_rmtree(build_dir)


# 8-bit embedding type, elements per line, line width in bits (wider: leading zeros)
@pytest.mark.parametrize(
    "edt,elems,line_bits",
    [("INT8", 64, 512), ("UINT8", 64, 512), ("INT8", 4, 32), ("INT8", 3, 64)],
)
@pytest.mark.fpgadataflow
def test_lookup_external_packing_matches_generic(edt, elems, line_bits):
    """The vectorized packing of the external embedding table writes exactly the
    lines of the generic packer it replaces."""
    dt = DataType[edt]
    rows = gen_finn_dt_tensor(dt, (37, elems))
    generic = pack_innermost_dim_as_hex_string(rows, dt, line_bits, True, prefix="")
    expected = "".join(line + "\n" for line in generic)
    assert pack_bytes_as_hex_lines(rows, line_bits) == expected

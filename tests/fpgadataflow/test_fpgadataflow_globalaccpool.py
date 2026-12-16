# Copyright (c) 2020-2022, Xilinx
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

import pytest

import numpy as np
import qonnx.core.data_layout as DataLayout
from onnx import TensorProto, helper
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.general import GiveUniqueNodeNames
from qonnx.util.basic import gen_finn_dt_tensor, qonnx_make_model

import finn.core.onnx_exec as oxe
from finn.analysis.fpgadataflow.exp_cycles_per_layer import exp_cycles_per_layer
from finn.transformation.fpgadataflow.compile_cppsim import CompileCppSim
from finn.transformation.fpgadataflow.convert_to_hw_layers import (
    InferGlobalAccPoolLayer,
)
from finn.transformation.fpgadataflow.hlssynth_ip import HLSSynthIP
from finn.transformation.fpgadataflow.minimize_accumulator_width import (
    MinimizeAccumulatorWidth,
)
from finn.transformation.fpgadataflow.prepare_cppsim import PrepareCppSim
from finn.transformation.fpgadataflow.prepare_ip import PrepareIP
from finn.transformation.fpgadataflow.prepare_rtlsim import PrepareRTLSim
from finn.transformation.fpgadataflow.set_exec_mode import SetExecMode
from finn.transformation.fpgadataflow.specialize_layers import SpecializeLayers
from finn_test_helpers import assert_midstream_reset, tree_model_test

tree_model_fpga_part = "xczu7ev-ffvc1156-2-e"
tree_model_clk_ns = 5.0


def spatial_dims(idim):
    """The spatial dimensions of a test input: an int is a square feature map,
    a tuple lists them (one for 1D, two for 2D)."""
    return [idim, idim] if isinstance(idim, int) else list(idim)


def make_accpool_modelwrapper(ch, pe, idim, idt, impl_style):
    dims = spatial_dims(idim)
    inp = helper.make_tensor_value_info("inp", TensorProto.FLOAT, [1] + dims + [ch])
    outp = helper.make_tensor_value_info("outp", TensorProto.FLOAT, [1] + [1] * len(dims) + [ch])

    accpool_node = helper.make_node(
        "GlobalAccPool",
        ["inp"],
        ["outp"],
        domain="finn.custom_op.fpgadataflow",
        backend="fpgadataflow",
        NumChannels=ch,
        PE=pe,
        inputDataType=idt.name,
        numInputVectors=[1] + dims,
        preferred_impl_style=impl_style,
    )
    graph = helper.make_graph(nodes=[accpool_node], name="graph", inputs=[inp], outputs=[outp])

    model = qonnx_make_model(graph, producer_name="thresholding-model")
    model = ModelWrapper(model)

    model.set_tensor_datatype("inp", idt)

    return model


def prepare_inputs(input_tensor, idt):
    return {"inp": input_tensor}


# data type
@pytest.mark.parametrize("idt", [DataType["UINT4"], DataType["UINT16"], DataType["INT8"]])
# channels
@pytest.mark.parametrize("ch", [64])
# folding
@pytest.mark.parametrize("fold", [-1, 2, 1])
# image dimension: square size or (H, W)
@pytest.mark.parametrize("imdim", [7, (5, 9), (64,)])
# execution mode
@pytest.mark.parametrize("exec_mode", ["cppsim", "rtlsim"])
# impl_style
@pytest.mark.parametrize("impl_style", ["hls"])
@pytest.mark.fpgadataflow
@pytest.mark.vivado
def test_fpgadataflow_globalaccpool(idt, ch, fold, imdim, exec_mode, impl_style):
    if fold == -1:
        pe = 1
    else:
        pe = ch // fold
    assert ch % pe == 0

    # generate input data
    dims = spatial_dims(imdim)
    x = gen_finn_dt_tensor(idt, tuple([1] + dims + [ch]))

    # prepare input data and execute
    input_dict = prepare_inputs(x, idt)
    expected_y = np.sum(x, axis=tuple(range(1, 1 + len(dims)))).reshape(
        [1] + [1] * len(dims) + [ch]
    )

    model = make_accpool_modelwrapper(ch, pe, imdim, idt, impl_style)

    y = oxe.execute_onnx(model, input_dict)["outp"]

    assert (y == expected_y).all(), "HW layer verification failed"

    # MinimizeAccumulatorWidth - should set output datatype based on accumulation range
    model = model.transform(MinimizeAccumulatorWidth())
    odt = model.get_tensor_datatype("outp")
    npixels = int(np.prod(dims))
    if idt.signed():
        assert odt.min() <= npixels * idt.min()
    else:
        assert odt.max() >= npixels * idt.max()

    model = model.transform(SpecializeLayers("xc7z020clg400-1"))

    if exec_mode == "cppsim":
        model = model.transform(PrepareCppSim())
        model = model.transform(CompileCppSim())
        model = model.transform(SetExecMode("cppsim"))
    elif exec_mode == "rtlsim":
        model = model.transform(SetExecMode("rtlsim"))
        model = model.transform(GiveUniqueNodeNames())
        model = model.transform(PrepareIP("xc7z020clg400-1", 5))
        model = model.transform(HLSSynthIP())
        model = model.transform(PrepareRTLSim())
    else:
        raise Exception("Unknown exec_mode")

    y = oxe.execute_onnx(model, input_dict)["outp"]

    assert (y == expected_y).all(), exec_mode + " failed"
    if exec_mode == "rtlsim":
        assert_midstream_reset(model, "GlobalAccPool_hls", input_dict, expected_y)

    if exec_mode == "rtlsim":
        node = model.get_nodes_by_op_type("GlobalAccPool_hls")[0]
        inst = getCustomOp(node)
        cycles_rtlsim = inst.get_nodeattr("cycles_rtlsim")
        exp_cycles_dict = model.analysis(exp_cycles_per_layer)
        exp_cycles = exp_cycles_dict[node.name]
        # the pipeline latency is a constant of the model, exact to a cycle or two
        assert abs(exp_cycles - cycles_rtlsim) <= 2, (exp_cycles, cycles_rtlsim)


@pytest.mark.parametrize(
    "config",
    [
        (32, 4, 4),
        (64, 8, 4),
        (16, 2, 8),
        (48, 6, 3),
        (12, 4, 5),
        (128, 16, 4),
        (64, 32, 4),
    ],
)
@pytest.mark.fpgadataflow
@pytest.mark.slow
@pytest.mark.vivado
@pytest.mark.node_tree_modeling
def test_fpgadataflow_analytical_characterization_globalaccpool(config):
    ch, pe, idim = config
    model = make_accpool_modelwrapper(ch, pe, idim, DataType["UINT4"], "hls")
    model = model.transform(SpecializeLayers(tree_model_fpga_part))
    model = model.transform(GiveUniqueNodeNames())

    node_details = ("GlobalAccPool", config)

    # The two loops are placed exactly, so the token counts cannot drift at all
    # and the budget is a floor rather than a fraction. The length floor covers
    # the one cycle the reference's period rounds away on a wide accumulator.
    max_allowed_volume_frac = 0.0
    volume_const = 2
    max_allowed_length_frac = 0.0
    length_const = 4

    assert tree_model_test(
        model,
        node_details,
        tree_model_fpga_part,
        tree_model_clk_ns,
        max_allowed_volume_frac,
        max_allowed_length_frac,
        volume_const,
        length_const,
    ), "characterized TAV does not match RTLsim'd one!"


# input layout: channels-first (with Transposes) or channels-last, 1D or 2D
@pytest.mark.parametrize(
    "ishape,layout",
    [
        ([1, 8, 11], DataLayout.NCW),
        ([1, 11, 8], DataLayout.NWC),
        ([1, 8, 5, 7], DataLayout.NCHW),
    ],
)
@pytest.mark.fpgadataflow
def test_infer_globalaccpool(ishape, layout):
    """InferGlobalAccPoolLayer converts a GlobalAveragePool over one or two
    spatial dimensions in either layout, and the result computes the same."""
    channels_last = layout in (DataLayout.NWC, DataLayout.NHWC)
    oshape = [1] + [1] * (len(ishape) - 2) + [ishape[-1] if channels_last else ishape[1]]
    if not channels_last:
        oshape = [oshape[0], oshape[-1]] + oshape[1:-1]
    inp = helper.make_tensor_value_info("inp", TensorProto.FLOAT, ishape)
    outp = helper.make_tensor_value_info("outp", TensorProto.FLOAT, oshape)
    node = helper.make_node("GlobalAveragePool", ["inp"], ["outp"])
    model = ModelWrapper(qonnx_make_model(helper.make_graph([node], "g", [inp], [outp])))
    model.set_tensor_datatype("inp", DataType["UINT4"])
    model.set_tensor_layout("inp", layout)
    model.set_tensor_layout("outp", layout)
    x = gen_finn_dt_tensor(DataType["UINT4"], ishape)
    if channels_last:
        # ONNX GlobalAveragePool is channels-first; the reference sums the middle axes
        expected = np.mean(x, axis=tuple(range(1, len(ishape) - 1)), keepdims=True)
    else:
        expected = oxe.execute_onnx(model, {"inp": x})["outp"]
    model = model.transform(InferGlobalAccPoolLayer())
    assert len(model.get_nodes_by_op_type("GlobalAccPool")) == 1
    assert len(model.get_nodes_by_op_type("GlobalAveragePool")) == 0
    y = oxe.execute_onnx(model, {"inp": x})["outp"]
    assert np.allclose(y, expected)

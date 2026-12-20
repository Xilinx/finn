# Copyright (c) 2020, Xilinx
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
from onnx import TensorProto, helper, numpy_helper
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.general import GiveUniqueNodeNames
from qonnx.transformation.infer_datatypes import InferDataTypes
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.util.basic import gen_finn_dt_tensor, qonnx_make_model

import finn.transformation.fpgadataflow.convert_to_hw_layers as to_hw
from finn.analysis.fpgadataflow.exp_cycles_per_layer import exp_cycles_per_layer
from finn.transformation.fpgadataflow.create_dataflow_partition import (
    CreateDataflowPartition,
)
from finn.transformation.fpgadataflow.set_folding import SetFolding
from finn.transformation.fpgadataflow.specialize_layers import SpecializeLayers
from finn_test_helpers import load_test_checkpoint_or_skip


def make_multi_fclayer_model(ch, wdt, adt, tdt, nnodes):
    """A chain of nnodes fully-connected ch x ch layers, each a DotProd_hls with
    its accumulator into a Thresholding_hls."""
    W = np.random.randint(wdt.min(), wdt.max() + 1, size=(ch, ch))
    W = W.astype(np.float32)

    n_steps = 2 ** adt.bitwidth() - 1
    T = np.random.randint(tdt.min(), tdt.max() + 1, size=(ch, n_steps))
    T = np.sort(T, axis=1).astype(np.float32)
    acc = DataType["INT32"]

    tensors = []
    tensors.append(helper.make_tensor_value_info("inp", TensorProto.FLOAT, [1, ch]))
    for i in range(1, nnodes):
        inter = helper.make_tensor_value_info("inter_" + str(i), TensorProto.FLOAT, [1, ch])
        tensors.append(inter)
    tensors.append(helper.make_tensor_value_info("outp", TensorProto.FLOAT, [1, ch]))
    accs = [
        helper.make_tensor_value_info("acc_" + str(i), TensorProto.FLOAT, [1, ch])
        for i in range(nnodes)
    ]

    nodes = []
    for i in range(nnodes):
        nodes += [
            helper.make_node(
                "DotProd_hls",
                [tensors[i].name, "weights_" + str(i)],
                [accs[i].name],
                domain="finn.custom_op.fpgadataflow.hls",
                backend="fpgadataflow",
                Kind="fc",
                IFMChannels=ch,
                OFMChannels=ch,
                SIMD=1,
                PE=1,
                inputDataType=adt.name,
                weightDataType=wdt.name,
                outputDataType=acc.name,
            ),
            helper.make_node(
                "Thresholding_hls",
                [accs[i].name, "thresh_" + str(i)],
                [tensors[i + 1].name],
                domain="finn.custom_op.fpgadataflow.hls",
                backend="fpgadataflow",
                NumChannels=ch,
                PE=1,
                numSteps=n_steps,
                inputDataType=acc.name,
                weightDataType=tdt.name,
                outputDataType=adt.name,
                ActVal=int(adt.min()),
            ),
        ]

    graph = helper.make_graph(
        nodes=nodes,
        name="fclayer_graph",
        inputs=[tensors[0]],
        outputs=[tensors[-1]],
        value_info=accs,
    )

    model = qonnx_make_model(graph, producer_name="fclayer-model")
    model = ModelWrapper(model)

    model.set_tensor_datatype("inp", adt)
    model.set_tensor_datatype("outp", adt)

    for i in range(1, nnodes + 1):
        if tensors[i].name != "outp":
            model.graph.value_info.append(tensors[i])
        model.set_tensor_datatype("acc_" + str(i - 1), acc)
        model.set_initializer("weights_" + str(i - 1), W)
        model.set_initializer("thresh_" + str(i - 1), T)
        model.set_tensor_datatype("weights_" + str(i - 1), wdt)
        model.set_tensor_datatype("thresh_" + str(i - 1), tdt)

    return model


# desired frames per second
@pytest.mark.parametrize("target_fps", [30, 10**5, 10**7])
# target chip or board
@pytest.mark.parametrize("platform", ["AUP-ZU3_8GB", "Ultra96", "U200"])
@pytest.mark.fpgadataflow
def test_set_folding(target_fps, platform):
    model = make_multi_fclayer_model(128, DataType["INT4"], DataType["INT2"], DataType["INT16"], 5)

    model = model.transform(GiveUniqueNodeNames())
    parent_model = model.transform(CreateDataflowPartition())
    sdp_node = parent_model.get_nodes_by_op_type("StreamingDataflowPartition")[0]
    sdp_node = getCustomOp(sdp_node)
    dataflow_model_filename = sdp_node.get_nodeattr("model")
    dataflow_model = load_test_checkpoint_or_skip(dataflow_model_filename)

    clk_ns = 5
    target_cycles_per_frame = int((10**9 / clk_ns) / target_fps)
    dataflow_model = dataflow_model.transform(SetFolding(target_cycles_per_frame))

    exp_cycles_dict = dataflow_model.analysis(exp_cycles_per_layer)
    achieved_cycles_per_frame = max(exp_cycles_dict.values())

    # the fastest folding of the DotProds within the default weight stream width
    # (36 bits: SIMD 8 of INT4) and fully parallel PE
    fastest = 0
    for node in dataflow_model.get_nodes_by_op_type("DotProd_hls"):
        inst = getCustomOp(node)
        folding = (inst.get_nodeattr("PE"), inst.get_nodeattr("SIMD"))
        inst.set_nodeattr("PE", 128)
        inst.set_nodeattr("SIMD", 8)
        fastest = max(fastest, inst.get_exp_cycles())
        inst.set_nodeattr("PE", folding[0])
        inst.set_nodeattr("SIMD", folding[1])

    min_cycles = dict()
    min_cycles["AUP-ZU3_8GB"] = 64
    min_cycles["Ultra96"] = 64
    min_cycles["U200"] = fastest

    assert achieved_cycles_per_frame <= max(
        min_cycles[platform], target_cycles_per_frame
    ), "Folding target not met"


# target cycles per frame, each landing between two foldings of the layers
@pytest.mark.parametrize("target", [5000, 700, 90])
@pytest.mark.fpgadataflow
def test_set_folding_meets_target_exactly(target):
    """A layer meets the target at exactly the target's cycles: folding again
    to the cycles a folding reached keeps that folding, rather than taking the
    next step of parallelism."""
    model = make_multi_fclayer_model(128, DataType["INT4"], DataType["INT2"], DataType["INT16"], 2)
    model = model.transform(GiveUniqueNodeNames())

    def fold(cycles):
        folded = model.transform(SetFolding(cycles, two_pass_relaxation=False))
        exp = folded.analysis(exp_cycles_per_layer)
        foldings = {}
        for n in folded.graph.node:
            inst = getCustomOp(n)
            attrs = [a for a in ("PE", "SIMD") if a in inst.get_nodeattr_types()]
            foldings[n.name] = {a: inst.get_nodeattr(a) for a in attrs}
        return exp, foldings

    exp, foldings = fold(target)
    for name, cycles in exp.items():
        assert cycles <= target, name
    # every layer's own cycles as the target keep its folding
    for name, cycles in exp.items():
        exp_again, foldings_again = fold(cycles)
        assert foldings_again[name] == foldings[name], (name, cycles)
        assert exp_again[name] == cycles, name


# Versal: RTL Requant/ElementwiseMul/HWSoftmax, Zynq UltraScale+: HLS variants
@pytest.mark.parametrize("part", ["xcvc1902-vsva2197-2MP-e-S", "xczu7ev-ffvc1156-2-e"])
@pytest.mark.fpgadataflow
def test_set_folding_requant_elementwise_softmax(part):
    # Quant (8-bit) -> Mul (float per-channel scale) -> Softmax
    ishape = [1, 8, 64]
    inp = helper.make_tensor_value_info("inp", TensorProto.FLOAT, ishape)
    outp = helper.make_tensor_value_info("outp", TensorProto.FLOAT, ishape)
    nodes = [
        helper.make_node(
            "Quant",
            ["inp", "scale", "zeropt", "bitwidth"],
            ["quant_out"],
            domain="qonnx.custom_op.general",
            signed=1,
            narrow=0,
            rounding_mode="ROUND",
        ),
        helper.make_node("Mul", ["quant_out", "mul_param"], ["mul_out"]),
        helper.make_node("Softmax", ["mul_out"], ["outp"], axis=-1),
    ]
    model = ModelWrapper(qonnx_make_model(helper.make_graph(nodes, "rq_mul_sm", [inp], [outp])))
    model.set_initializer("scale", np.array(1.0, dtype=np.float32))
    model.set_initializer("zeropt", np.array(0.0, dtype=np.float32))
    model.set_initializer("bitwidth", np.array(8.0, dtype=np.float32))
    model.set_initializer("mul_param", gen_finn_dt_tensor(DataType["FLOAT32"], [ishape[-1]]))
    model = model.transform(InferShapes())
    model = model.transform(InferDataTypes())

    model = model.transform(to_hw.InferRequantLayer())
    model = model.transform(to_hw.InferElementwiseBinaryOperation())
    model = model.transform(to_hw.InferHWSoftmax())
    model = model.transform(SpecializeLayers(part))
    model = model.transform(GiveUniqueNodeNames())
    impl = "rtl" if part.startswith("xcvc") else "hls"
    op_types = ["Requant_" + impl, "ElementwiseMul_" + impl, "HWSoftmax_" + impl]
    assert sorted(n.op_type for n in model.graph.node) == sorted(op_types)

    # target below the unfolded cycle count, so all layers have to be parallelized
    target_cycles = min(getCustomOp(n).get_exp_cycles() for n in model.graph.node) // 4
    model = model.transform(
        SetFolding(target_cycles_per_frame=target_cycles, two_pass_relaxation=False)
    )
    for node in model.graph.node:
        inst = getCustomOp(node)
        attr = "SIMD" if node.op_type.startswith("HWSoftmax") else "PE"
        fold = inst.get_nodeattr(attr)
        assert fold > 1 and ishape[-1] % fold == 0, f"{node.name}: {attr}={fold}"


@pytest.mark.fpgadataflow
def test_set_folding_unset_options_take_defaults():
    """The build options mvau_wwidth_max and folding_two_pass_relaxation are
    optional; unset (None), SetFolding takes their defaults instead of failing
    on the first comparison."""
    tr = SetFolding(1000, mvau_wwidth_max=None, two_pass_relaxation=None)
    assert tr.mvau_wwidth_max == 36
    assert tr.two_pass_relaxation is True


def _crop_or_selecttoken(op):
    """A Gather on the token axis of a [1, 16, 16, 32] (crop) or [1, 16, 32]
    (scalar index: selecttoken) INT8 tensor, converted to its HW layer."""
    scalar = op == "selecttoken"
    ishape = [1, 16, 32] if scalar else [1, 16, 16, 32]
    indices = np.asarray(5 if scalar else np.arange(1, 15), dtype=np.int64)
    inp = helper.make_tensor_value_info("inp", TensorProto.FLOAT, ishape)
    outp = helper.make_tensor_value_info("outp", TensorProto.FLOAT, None)
    gather = helper.make_node("Gather", ["inp", "indices"], ["outp"], axis=1)
    graph = helper.make_graph(
        [gather], op, [inp], [outp], [numpy_helper.from_array(indices, name="indices")]
    )
    model = ModelWrapper(qonnx_make_model(graph), fix_missing_initializer_valueinfo=True)
    model = model.transform(InferShapes())
    model.set_tensor_datatype("inp", DataType["INT8"])
    model.set_tensor_datatype("outp", DataType["INT8"])
    if scalar:
        return model.transform(to_hw.InferSelectTokenLayer())
    model = model.transform(to_hw.InferCrop())
    getCustomOp(model.graph.node[0]).set_nodeattr("preferred_impl_style", op.split("-")[1])
    return model


# the layers SetFolding folds over SIMD that gather tokens: Crop in both
# implementations and SelectToken (RTL only)
@pytest.mark.parametrize("op", ["crop-hls", "crop-rtl", "selecttoken"])
@pytest.mark.fpgadataflow
def test_set_folding_crop_and_selecttoken(op):
    """Crop and SelectToken take the smallest SIMD dividing NumChannels that meets
    the target; an unfolded one would set the second pass's target otherwise."""
    model = _crop_or_selecttoken(op)
    model = model.transform(SpecializeLayers("xczu7ev-ffvc1156-2-e"))
    model = model.transform(GiveUniqueNodeNames())
    expected = {"crop-hls": "Crop_hls", "crop-rtl": "Crop_rtl", "selecttoken": "SelectToken_rtl"}
    assert model.graph.node[0].op_type == expected[op]

    inst = getCustomOp(model.graph.node[0])
    # between the cycles of SIMD 4 and SIMD 2, so neither lands on the target
    target_cycles = inst.get_exp_cycles() // 4 + 1
    model = model.transform(SetFolding(target_cycles_per_frame=target_cycles))
    inst = getCustomOp(model.graph.node[0])
    simd = inst.get_nodeattr("SIMD")
    channels = inst.get_nodeattr("NumChannels")
    assert channels % simd == 0 and inst.get_exp_cycles() < target_cycles
    # the next smaller divisor misses the target
    smaller = [d for d in range(1, simd) if channels % d == 0]
    inst.set_nodeattr("SIMD", smaller[-1])
    assert inst.get_exp_cycles() > target_cycles

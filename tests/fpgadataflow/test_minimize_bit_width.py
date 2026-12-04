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
from onnx import TensorProto, helper
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.util.basic import (
    gen_finn_dt_tensor,
    qonnx_make_model,
    roundup_to_integer_multiple,
)
from typing import Optional

from finn.custom_op.fpgadataflow.dotprod import DotProd
from finn.transformation.fpgadataflow.minimize_accumulator_width import (
    MinimizeAccumulatorWidth,
)
from finn.transformation.fpgadataflow.minimize_weight_bit_width import (
    MinimizeWeightBitWidth,
)
from finn.transformation.streamline.round_thresholds import (
    RoundAndClipThresholds,
    widened_datatype,
)


def _dotprod_node(name, inp, out, wname, idt, wdt, **attrs):
    """A generic DotProd node with an INT32 accumulator (its output)."""
    return helper.make_node(
        "DotProd",
        [inp, wname],
        [out],
        name=name,
        domain="finn.custom_op.fpgadataflow",
        backend="fpgadataflow",
        inputDataType=idt.name,
        weightDataType=wdt.name,
        outputDataType="INT32",
        **attrs,
    )


def _thresholding_node(name, inp, out, tname, channels, n_steps, idt, tdt, odt):
    """A generic Thresholding node: the activation of the DotProd before it."""
    return helper.make_node(
        "Thresholding",
        [inp, tname],
        [out],
        name=name,
        domain="finn.custom_op.fpgadataflow",
        backend="fpgadataflow",
        NumChannels=channels,
        PE=1,
        numSteps=n_steps,
        inputDataType=idt.name,
        weightDataType=tdt.name,
        outputDataType=odt.name,
        ActVal=0 if odt == DataType["BIPOLAR"] else int(odt.min()),
    )


def _random_thresholds(tdt: DataType, channels: int, n_steps: int) -> np.ndarray:
    """Non-decreasing random thresholds of datatype tdt."""
    t = np.random.randint(tdt.min(), tdt.max() - 1, (channels, n_steps)).astype(np.float32)
    return np.sort(t, axis=1)


def make_unit_test_model(wdt: DataType, idt: DataType, tdt: Optional[DataType] = None):
    """The first pair of MobileNetV1 as DotProd layers: a 3x3 depthwise
    convolution over 32 channels (same padding) followed by a 32 -> 64
    pointwise layer, with weights of datatype wdt and inputs of idt. With a
    threshold datatype tdt, each DotProd is followed by a Thresholding layer
    back to idt; without, the pointwise layer takes the depthwise accumulator."""
    acc = DataType["INT32"]
    dim, ch, mh = 32, 32, 64
    n_steps = idt.get_num_possible_values() - 1
    hid_dt = idt if tdt is not None else acc
    nodes = [
        _dotprod_node(
            "dw",
            "inp",
            "acc0" if tdt is not None else "hid",
            "params0",
            idt,
            wdt,
            Kind="conv",
            IFMChannels=ch,
            OFMChannels=ch,
            IFMDim=[dim, dim],
            KernelSize=[3, 3],
            Padding=[1, 1, 1, 1],
            Group=ch,
        ),
        _dotprod_node(
            "pw",
            "hid",
            "acc1" if tdt is not None else "outp",
            "params1",
            hid_dt,
            wdt,
            Kind="fc",
            IFMChannels=ch,
            OFMChannels=mh,
            numInputVectors=[1, dim, dim],
        ),
    ]
    value_info = [helper.make_tensor_value_info("hid", TensorProto.FLOAT, [1, dim, dim, ch])]
    if tdt is not None:
        nodes.insert(
            1, _thresholding_node("thr0", "acc0", "hid", "thresh0", ch, n_steps, acc, tdt, idt)
        )
        nodes.append(
            _thresholding_node("thr1", "acc1", "outp", "thresh1", mh, n_steps, acc, tdt, idt)
        )
        value_info += [
            helper.make_tensor_value_info("acc0", TensorProto.FLOAT, [1, dim, dim, ch]),
            helper.make_tensor_value_info("acc1", TensorProto.FLOAT, [1, dim, dim, mh]),
        ]
    graph = helper.make_graph(
        nodes,
        "dw_pw",
        [helper.make_tensor_value_info("inp", TensorProto.FLOAT, [1, dim, dim, ch])],
        [helper.make_tensor_value_info("outp", TensorProto.FLOAT, [1, dim, dim, mh])],
        value_info=value_info,
    )
    model = ModelWrapper(qonnx_make_model(graph, producer_name="minimize-model"))
    model.set_tensor_datatype("inp", idt)
    model.set_tensor_datatype("hid", hid_dt)
    model.set_tensor_datatype("outp", idt if tdt is not None else acc)
    model.set_initializer("params0", gen_finn_dt_tensor(wdt, (ch, 1, 3, 3)))
    model.set_initializer("params1", gen_finn_dt_tensor(wdt, (ch, mh)))
    model.set_tensor_datatype("params0", wdt)
    model.set_tensor_datatype("params1", wdt)
    if tdt is not None:
        model.set_tensor_datatype("acc0", acc)
        model.set_tensor_datatype("acc1", acc)
        model.set_initializer("thresh0", _random_thresholds(tdt, ch, n_steps))
        model.set_initializer("thresh1", _random_thresholds(tdt, mh, n_steps))
        model.set_tensor_datatype("thresh0", tdt)
        model.set_tensor_datatype("thresh1", tdt)
    return model


def make_fc_model(
    wdt: DataType,
    idt: DataType,
    weights: np.ndarray,
    successor: Optional[str] = None,
    thresholds: Optional[np.ndarray] = None,
    tdt: DataType = DataType["INT32"],
    odt: DataType = DataType["UINT4"],
):
    """A fully-connected DotProd of the (MW, MH) weights, optionally followed
    by a successor: "thresholding" (of the thresholds, to odt) or "dotprod"
    (an MH x MH layer, so that the first accumulator is not the graph output)."""
    mw, mh = weights.shape
    acc = DataType["INT32"]
    nodes = [
        _dotprod_node(
            "fc", "inp", "acc", "weights", idt, wdt, Kind="fc", IFMChannels=mw, OFMChannels=mh
        )
    ]
    out_dt = acc
    if successor == "thresholding":
        n_steps = thresholds.shape[1]
        nodes.append(_thresholding_node("thr", "acc", "outp", "thresh", mh, n_steps, acc, tdt, odt))
        out_dt = odt
    elif successor == "dotprod":
        nodes.append(
            _dotprod_node(
                "fc2",
                "acc",
                "outp",
                "weights2",
                acc,
                wdt,
                Kind="fc",
                IFMChannels=mh,
                OFMChannels=mh,
            )
        )
    else:
        nodes[0].output[0] = "outp"
    graph = helper.make_graph(
        nodes,
        "fc",
        [helper.make_tensor_value_info("inp", TensorProto.FLOAT, [1, mw])],
        [helper.make_tensor_value_info("outp", TensorProto.FLOAT, [1, mh])],
        value_info=[helper.make_tensor_value_info("acc", TensorProto.FLOAT, [1, mh])]
        if successor is not None
        else [],
    )
    model = ModelWrapper(qonnx_make_model(graph, producer_name="minimize-fc-model"))
    model.set_tensor_datatype("inp", idt)
    model.set_tensor_datatype("outp", out_dt)
    model.set_initializer("weights", weights)
    model.set_tensor_datatype("weights", wdt)
    if successor is not None:
        model.set_tensor_datatype("acc", acc)
    if successor == "thresholding":
        model.set_initializer("thresh", thresholds)
        model.set_tensor_datatype("thresh", tdt)
    elif successor == "dotprod":
        model.set_initializer("weights2", gen_finn_dt_tensor(wdt, (mh, mh)))
        model.set_tensor_datatype("weights2", wdt)
    return model


weight_data_types = [
    DataType["INT8"],
    DataType["UINT8"],
    DataType["INT7"],
    DataType["UINT7"],
    DataType["INT3"],
    DataType["UINT3"],
    # DataType["BIPOLAR"], # TODO - add support for bipolar weights
    DataType["TERNARY"],
]


input_data_types = [
    DataType["INT8"],
    DataType["UINT8"],
    DataType["INT3"],
    DataType["UINT3"],
    DataType["BIPOLAR"],
    DataType["TERNARY"],
]


@pytest.mark.parametrize("wdt", weight_data_types)
@pytest.mark.parametrize("rww", [True, False])
@pytest.mark.parametrize("external", [True, False])
@pytest.mark.fpgadataflow
def test_minimize_weight_bit_width(wdt: DataType, rww: bool, external: bool):
    """MinimizeWeightBitWidth on depthwise and fully-connected DotProd layers:
    the weights narrow to wdt unless they are runtime-writeable or external.

    :param wdt: (DataType) The data type that we are testing for the weights
    :param rww: (bool) Whether or not to use runtime-writeable weights
    :param_external: (bool) Whether or not the mem_mode is external."""
    # Create a w8a8 model
    def_wdt = DataType["UINT8"]
    model = make_unit_test_model(def_wdt, DataType["INT8"])

    # Create new weights for the model based on wdt
    model.set_initializer("params0", gen_finn_dt_tensor(wdt, (32, 1, 3, 3)))
    model.set_initializer("params1", gen_finn_dt_tensor(wdt, (32, 64)))

    for node in model.graph.node:
        inst = getCustomOp(node)
        inst.set_nodeattr("runtime_writeable_weights", int(rww))
        if external:
            inst.set_nodeattr("mem_mode", "external")

    model = model.transform(MinimizeWeightBitWidth())

    for node in model.graph.node:
        inst = getCustomOp(node)
        cur_wdt = DataType[inst.get_nodeattr("weightDataType")]
        exp_wdt = def_wdt if (rww or external) else wdt
        assert cur_wdt.bitwidth() == exp_wdt.bitwidth(), "Mismatched data types"


def calculate_accumulator_bit_width(inst: DotProd, model: ModelWrapper) -> DataType:
    """Calculate the accumulator bit width using the closed-form expressions
    derived in `Quantized Neural Networks for Low-Precision Accumulation
    with Guaranteed Overflow Avoidance` (2023) by I.Colbert, A. Pappalardo,
    J. Petri-Koenig

    :param inst: The instance of the DotProd
    :param model: (ModelWrapper) The instance of the whole model
    """

    def phi(x: float) -> float:
        return np.log2(1 + pow(2, -x))

    weights = model.get_initializer(inst.onnx_node.input[1])
    if inst.get_nodeattr("Kind") == "conv":
        # (MH, C/G, KH, KW): one dot product of C/G * KH * KW per output channel
        weights = weights.reshape(weights.shape[0], -1).transpose()
    # the dot product length, weights as (K, MH)
    K = weights.shape[0]
    # collect attributes used to determine the accumulator bit width bound
    wdt = inst.get_input_datatype(1)
    idt = inst.get_input_datatype(0)
    rww = inst.get_nodeattr("runtime_writeable_weights")
    external = inst.get_nodeattr("mem_mode") == "external"
    # if runtime-writeable weights, then use the lower bound on the accumulator bit
    # width as determined by the input and weight data types and size of dot product
    if rww or external:
        alpha = np.log2(K) + idt.bitwidth() + wdt.bitwidth() - 1.0 - float(idt.signed())
        P = np.ceil(alpha + phi(alpha) + 1.0)
    # if not runtime-writable weights, then use the tighter bound on the accumulator
    # bit width as determined by the weight values themselves
    else:
        beta = np.log2(abs(weights).sum(axis=0).max()) + idt.bitwidth() - float(idt.signed())
        P = np.ceil(beta + phi(beta) + 1.0)
    # if the node is the last in the graph, then round up to the nearest 8 bits
    if model.find_direct_successors(inst.onnx_node) is None:
        P = roundup_to_integer_multiple(P, 8)
    return DataType[f"INT{int(P)}"]


thresh_data_types = [
    None,
    DataType["INT32"],
    DataType["INT24"],
    DataType["INT16"],
]

# Removing unsigned data types fro weights
weight_data_types = [
    DataType["INT8"],
    DataType["INT7"],
    DataType["INT3"],
    # DataType["BIPOLAR"], # TODO - add support for bipolar weights
    DataType["TERNARY"],
]


@pytest.mark.parametrize("wdt", weight_data_types)
@pytest.mark.parametrize("idt", input_data_types)
@pytest.mark.parametrize("tdt", thresh_data_types)
@pytest.mark.parametrize("rww", [True, False])
@pytest.mark.parametrize("external", [True, False])
@pytest.mark.fpgadataflow
def test_minimize_accumulator_width(
    wdt: DataType, idt: DataType, tdt: DataType, rww: bool, external: bool
):
    """MinimizeAccumulatorWidth on depthwise and fully-connected DotProd
    layers, with or without Thresholding layers after them: the accumulator
    (the DotProd output) is at most the closed-form bound, that of the last
    layer a whole number of bytes.

    :param wdt: (DataType) The data type that we are testing for the weights
    :param idt: (DataType) The data type that we are testing for the activations
    :param tdt: (DataType) The data type that we are testing for the thresholds
    :param rww: (bool) Whether or not to use runtime-writeable weights
    :param_external: (bool) Whether or not the mem_mode is external."""
    model = make_unit_test_model(wdt, idt, tdt)
    def_adt = DataType["INT32"]

    dotprods = [n for n in model.graph.node if n.op_type == "DotProd"]
    for node in dotprods:
        inst = getCustomOp(node)
        inst.set_nodeattr("runtime_writeable_weights", int(rww))
        if external:
            inst.set_nodeattr("mem_mode", "external")
        cur_adt = DataType[inst.get_nodeattr("outputDataType")]
        assert cur_adt.bitwidth() == def_adt.bitwidth(), "Default data type is incorrect"

    model = model.transform(MinimizeAccumulatorWidth())

    for node in model.graph.node:
        if node.op_type != "DotProd":
            continue
        inst = getCustomOp(node)
        cur_adt = DataType[inst.get_nodeattr("outputDataType")]
        # the closed-form expression is a slight over-approximation of the lower
        # bound; the minimization of DotProd is exact and at most this
        exp_adt = calculate_accumulator_bit_width(inst, model)
        assert cur_adt.bitwidth() <= exp_adt.bitwidth(), "Mismatched accumulation data types"
        assert model.get_tensor_datatype(node.output[0]) == cur_adt
        if model.find_direct_successors(node) is None:
            assert cur_adt.bitwidth() % 8 == 0, "bit width of last node needs to be divisible by 8"


@pytest.mark.parametrize("tdt", [DataType["INT16"], DataType["INT24"], DataType["INT32"]])
@pytest.mark.fpgadataflow
def test_minimize_weight_bit_width_threshold_boundary_values(tdt: DataType):
    """Test minimize_weight_bit_width with boundary threshold values for Thresholding layers.
    This tests that threshold datatypes are minimized based on the threshold values
    within the input range."""

    idt = DataType["INT15"]
    inp = helper.make_tensor_value_info("inp", TensorProto.FLOAT, [1, 1, 1, 4])
    outp = helper.make_tensor_value_info("outp", TensorProto.FLOAT, [1, 1, 1, 4])

    boundary_thresholds = np.array(
        [
            [tdt.max() - 1, tdt.max() - 2, tdt.max() - 3],
            [tdt.min(), tdt.min() + 1, tdt.min() + 2],
            [tdt.max() - 7, tdt.max() - 6, tdt.max() - 5],
            [tdt.min() + 7, tdt.min() + 6, tdt.min() + 5],
        ],
        dtype=np.float32,
    )

    node = helper.make_node(
        "Thresholding",
        ["inp", "thresh"],
        ["outp"],
        domain="finn.custom_op.fpgadataflow",
        backend="fpgadataflow",
        NumChannels=4,
        PE=1,
        inputDataType=idt.name,
        weightDataType=tdt.name,
        outputDataType="UINT2",
        numInputVectors=[1, 1, 1],
        numSteps=3,
    )

    graph = helper.make_graph(
        nodes=[node],
        name="threshold_test",
        inputs=[inp],
        outputs=[outp],
        initializer=[
            helper.make_tensor(
                "thresh",
                TensorProto.FLOAT,
                boundary_thresholds.shape,
                boundary_thresholds.flatten(),
            )
        ],
    )

    model = helper.make_model(graph, producer_name="threshold-boundary-test")
    model = ModelWrapper(model)

    model.set_tensor_datatype("inp", idt)
    model.set_tensor_datatype("outp", DataType["UINT2"])
    model.set_tensor_datatype("thresh", tdt)

    inst = getCustomOp(model.graph.node[0])
    result_dt = inst.minimize_weight_bit_width(model)

    assert result_dt is not None

    # thresholds beyond the input range act as the range bounds (always met
    # below min, never met above max + 1), the datatype covers them clipped
    clipped = np.clip(boundary_thresholds, idt.min(), idt.max() + 1)
    threshold_tensor = inst.get_hw_compatible_threshold_tensor(clipped)
    assert np.vectorize(result_dt.allowed)(threshold_tensor).all()
    assert result_dt == widened_datatype(idt)


@pytest.mark.parametrize("wdt", [DataType["INT4"], DataType["INT8"]])
@pytest.mark.parametrize("idt", [DataType["INT8"], DataType["UINT8"]])
@pytest.mark.fpgadataflow
def test_minimize_accumulator_width_independent_of_thresholds(wdt: DataType, idt: DataType):
    """The accumulator of a DotProd is determined by its weights and inputs
    alone, not by the thresholds of the Thresholding layer after it (which
    RoundAndClipThresholds handles separately).

    :param wdt: (DataType) Weight datatype
    :param idt: (DataType) Input datatype
    """
    mw = 4
    mh = 8
    weights = gen_finn_dt_tensor(wdt, (mw, mh))
    thresholds = np.sort(np.random.randint(-10000, 10000, (mh, 7)), axis=1).astype(np.float32)

    # followed by a Thresholding layer of wide thresholds
    model_with_thresh = make_fc_model(
        wdt, idt, weights, successor="thresholding", thresholds=thresholds
    )
    # followed by another DotProd, so that the accumulator is not rounded to bytes
    model_no_thresh = make_fc_model(wdt, idt, weights, successor="dotprod")
    # the DotProd alone, to verify the rounding of the graph output
    model_last = make_fc_model(wdt, idt, weights)

    model_with_thresh = model_with_thresh.transform(MinimizeAccumulatorWidth())
    model_no_thresh = model_no_thresh.transform(MinimizeAccumulatorWidth())
    model_last = model_last.transform(MinimizeAccumulatorWidth())

    adt_with_thresh = DataType[
        getCustomOp(model_with_thresh.graph.node[0]).get_nodeattr("outputDataType")
    ]
    adt_no_thresh = DataType[
        getCustomOp(model_no_thresh.graph.node[0]).get_nodeattr("outputDataType")
    ]
    adt_last = DataType[getCustomOp(model_last.graph.node[0]).get_nodeattr("outputDataType")]

    assert (
        adt_last.bitwidth() % 8 == 0
    ), f"Last node should have accumulator rounded to multiple of 8, got {adt_last}"
    assert adt_with_thresh == adt_no_thresh, (
        f"Accumulator width must be independent of threshold values. "
        f"With thresholds: {adt_with_thresh}, without thresholds: {adt_no_thresh}"
    )


@pytest.mark.parametrize("tdt", [DataType["INT16"], DataType["INT24"], DataType["INT32"]])
@pytest.mark.fpgadataflow
def test_minimize_accumulator_width_threshold_boundary_values(tdt: DataType):
    """A DotProd followed by a Thresholding layer with boundary threshold values
    (near INT24/INT32 limits): deterministic behavior without float32 precision
    issues through the minimization of the accumulator and the rounding and
    clipping of the thresholds into its range.

    :param tdt: (DataType) The data type for the thresholds (INT16/INT24/INT32)
    """
    wdt = DataType["INT8"]
    idt = DataType["INT8"]
    mw = 4
    mh = 8

    n_steps = idt.get_num_possible_values() - 1
    boundary_thresholds = np.zeros((mh, n_steps), dtype=np.float32)

    # Mix boundary values - test near min/max of large datatypes
    for i in range(mh):
        if i % 3 == 0:
            # Near maximum - critical for float32 precision testing
            boundary_thresholds[i] = np.linspace(tdt.max() - n_steps, tdt.max() - 1, n_steps)
        elif i % 3 == 1:
            # Near minimum
            boundary_thresholds[i] = np.linspace(tdt.min(), tdt.min() + n_steps - 1, n_steps)
        else:
            # Mid-range
            mid_point = (tdt.max() + tdt.min()) // 2
            boundary_thresholds[i] = np.linspace(
                mid_point - n_steps // 2, mid_point + n_steps // 2, n_steps
            )

    boundary_thresholds = np.sort(boundary_thresholds, axis=1)

    model = make_fc_model(
        wdt,
        idt,
        gen_finn_dt_tensor(wdt, (mw, mh)),
        successor="thresholding",
        thresholds=boundary_thresholds,
        tdt=tdt,
        odt=idt,
    )

    # MinimizeAccumulatorWidth - not affected by large threshold values
    model = model.transform(MinimizeAccumulatorWidth())

    result_adt = DataType[getCustomOp(model.graph.node[0]).get_nodeattr("outputDataType")]
    assert model.get_tensor_datatype("acc") == result_adt

    # For INT8 x INT8, accumulator should be around INT16-INT18, NOT INT24/INT32
    assert (
        result_adt.bitwidth() < 20
    ), f"Accumulator too wide ({result_adt}), likely incorrectly expanded for thresholds"

    model = model.transform(RoundAndClipThresholds())

    # Verify thresholds were clipped to accumulator range
    final_thresholds = model.get_initializer("thresh")
    assert final_thresholds.min() >= result_adt.min(), "Thresholds not clipped to accumulator min"
    assert (
        final_thresholds.max() <= result_adt.max() + 1
    ), "Thresholds not clipped to accumulator max"

    # Verify all thresholds are integers (rounded up)
    assert all(
        x.is_integer() for x in final_thresholds.flatten()
    ), "Thresholds not rounded to integers"

    # Verify threshold datatype: the accumulator type, one value wider if a
    # channel keeps a never-met threshold (max + 1)
    final_thresh_dt = model.get_tensor_datatype("thresh")
    if np.any(final_thresholds == result_adt.max() + 1):
        expected_thresh_dt = widened_datatype(result_adt)
    else:
        expected_thresh_dt = result_adt
    assert (
        final_thresh_dt == expected_thresh_dt
    ), f"Threshold datatype {final_thresh_dt} should be {expected_thresh_dt}"


@pytest.mark.fpgadataflow
def test_full_bit_width_optimization_pipeline():
    """Test the full bit width optimization pipeline as it runs in
    step_minimize_bit_width on a DotProd followed by its Thresholding layer.

    Pipeline:
    1. MinimizeWeightBitWidth (first pass) - minimize the DotProd weights
    2. MinimizeAccumulatorWidth - minimize the accumulator based on weights/inputs
    3. RoundAndClipThresholds - round/clip thresholds to the accumulator range
    4. MinimizeWeightBitWidth (second pass) - minimize the threshold datatype

    This test verifies:
    - Thresholds are rounded up (ceil) to integers
    - Thresholds are clipped to accumulator range
    - Threshold datatypes are minimized based on rounded/clipped values
    - Final datatypes are optimal
    """
    wdt = DataType["INT8"]
    idt = DataType["INT8"]
    mw = 8
    mh = 16

    # INT8 weight values under a wide INT32 weight datatype
    weights = gen_finn_dt_tensor(wdt, (mw, mh))

    # Create thresholds with non-integer values that will need rounding
    thresholds = np.array(
        [
            [0.5, 10.7, 20.3, 30.9, 40.1, 50.6, 60.2],
            [-5.3, 5.8, 15.2, 25.7, 35.4, 45.9, 55.1],
            [2.1, 12.4, 22.8, 32.5, 42.3, 52.7, 62.9],
            [1.9, 11.2, 21.6, 31.4, 41.8, 51.3, 61.5],
            [3.7, 13.1, 23.5, 33.2, 43.6, 53.8, 63.4],
            [-2.4, 7.9, 17.3, 27.8, 37.2, 47.5, 57.6],
            [4.2, 14.6, 24.1, 34.7, 44.9, 54.2, 64.8],
            [0.8, 10.3, 20.9, 30.4, 40.7, 50.1, 60.5],
            [-1.6, 8.5, 18.7, 28.2, 38.9, 48.4, 58.3],
            [5.4, 15.8, 25.3, 35.6, 45.2, 55.7, 65.1],
            [2.7, 12.9, 22.4, 32.8, 42.5, 52.3, 62.6],
            [-3.1, 6.2, 16.8, 26.3, 36.7, 46.1, 56.4],
            [4.9, 14.3, 24.7, 34.2, 44.6, 54.9, 64.3],
            [1.3, 11.7, 21.2, 31.9, 41.4, 51.8, 61.7],
            [3.5, 13.6, 23.9, 33.3, 43.1, 53.4, 63.8],
            [-4.8, 5.1, 15.4, 25.9, 35.8, 45.3, 55.9],
        ],
        dtype=np.float32,
    )

    model = make_fc_model(
        DataType["INT32"],
        idt,
        weights,
        successor="thresholding",
        thresholds=thresholds,
        tdt=DataType["INT32"],
        odt=DataType["UINT3"],
    )
    original_thresholds = model.get_initializer("thresh").copy()

    # Step 1: MinimizeWeightBitWidth (first pass)
    model = model.transform(MinimizeWeightBitWidth())

    inst = getCustomOp(model.graph.node[0])
    wdt_after_first = DataType[inst.get_nodeattr("weightDataType")]
    assert wdt_after_first == wdt, f"Expected {wdt}, got {wdt_after_first}"
    assert np.array_equal(
        model.get_initializer("thresh"), original_thresholds
    ), "MinimizeWeightBitWidth must not change threshold values"

    # Step 2: MinimizeAccumulatorWidth
    model = model.transform(MinimizeAccumulatorWidth())

    inst = getCustomOp(model.graph.node[0])
    acc_dt = DataType[inst.get_nodeattr("outputDataType")]
    assert (
        acc_dt.bitwidth() < DataType["INT32"].bitwidth()
    ), f"Accumulator datatype should be minimized, got {acc_dt}"
    assert model.get_tensor_datatype("acc") == acc_dt
    assert np.allclose(
        model.get_initializer("thresh"), original_thresholds
    ), "Thresholds should not be modified by MinimizeAccumulatorWidth"

    # Step 3: RoundAndClipThresholds
    model = model.transform(RoundAndClipThresholds())

    rounded_thresholds = model.get_initializer("thresh")
    # all thresholds lie within the accumulator range: rounded up, none dropped
    assert np.array_equal(rounded_thresholds, np.ceil(original_thresholds))
    assert rounded_thresholds.min() >= acc_dt.min()
    assert rounded_thresholds.max() <= acc_dt.max() + 1
    # none is never met, so the thresholds take the accumulator type
    thresh_dt_after_round = model.get_tensor_datatype("thresh")
    assert (
        thresh_dt_after_round == acc_dt
    ), f"Expected threshold datatype {acc_dt}, got {thresh_dt_after_round}"

    # Step 4: MinimizeWeightBitWidth (second pass) - minimize threshold datatypes
    model = model.transform(MinimizeWeightBitWidth())

    final_thresh_dt = model.get_tensor_datatype("thresh")
    assert (
        final_thresh_dt.bitwidth() <= thresh_dt_after_round.bitwidth()
    ), "Second MinimizeWeightBitWidth pass should not increase threshold datatype"
    final_thresholds = model.get_initializer("thresh")
    assert (
        final_thresholds.min() >= final_thresh_dt.min()
    ), f"Min threshold {final_thresholds.min()} cannot be represented in {final_thresh_dt}"
    assert (
        final_thresholds.max() <= final_thresh_dt.max()
    ), f"Max threshold {final_thresholds.max()} cannot be represented in {final_thresh_dt}"


# --- Tests for Pool, GlobalAccPool, Lookup minimize methods ---


def make_pool_model(idt: DataType, k: int, function: str):
    """Create a simple fused Pool node (raw NHWC feature map in, windows
    generated internally) with non-overlapping k x k windows."""
    channels, odim = 4, 4
    idim = odim * k
    inp = helper.make_tensor_value_info("inp", TensorProto.FLOAT, [1, idim, idim, channels])
    outp = helper.make_tensor_value_info("outp", TensorProto.FLOAT, [1, odim, odim, channels])

    node = helper.make_node(
        "Pool",
        ["inp"],
        ["outp"],
        domain="finn.custom_op.fpgadataflow",
        backend="fpgadataflow",
        Channels=channels,
        PE=1,
        KernelSize=[k, k],
        Stride=[k, k],
        IFMDim=[idim, idim],
        Padding=[0, 0, 0, 0],
        Function=function,
        OutImgDims=[odim, odim],
        InputDataType=idt.name,
        OutputDataType=idt.name,
        AccumBits=32,
        BatchSize=1,
    )

    graph = helper.make_graph(nodes=[node], name="pool_test", inputs=[inp], outputs=[outp])
    model = helper.make_model(graph, producer_name="pool-test")
    model = ModelWrapper(model)
    model.set_tensor_datatype("inp", idt)
    model.set_tensor_datatype("outp", idt)
    # guard against the helper drifting from the node's shape contract again
    inst = getCustomOp(node)
    assert inst.get_normal_input_shape() == tuple(model.get_tensor_shape("inp"))
    assert inst.get_normal_output_shape() == tuple(model.get_tensor_shape("outp"))
    return model


def make_globalaccpool_model(idt: DataType, h: int, w: int):
    """Create a simple GlobalAccPool node for testing."""
    channels = 4
    inp = helper.make_tensor_value_info("inp", TensorProto.FLOAT, [1, h, w, channels])
    outp = helper.make_tensor_value_info("outp", TensorProto.FLOAT, [1, 1, 1, channels])

    node = helper.make_node(
        "GlobalAccPool",
        ["inp"],
        ["outp"],
        domain="finn.custom_op.fpgadataflow",
        backend="fpgadataflow",
        NumChannels=channels,
        PE=1,
        inputDataType=idt.name,
        numInputVectors=[1, h, w],
    )

    graph = helper.make_graph(nodes=[node], name="globalaccpool_test", inputs=[inp], outputs=[outp])
    model = helper.make_model(graph, producer_name="globalaccpool-test")
    model = ModelWrapper(model)
    model.set_tensor_datatype("inp", idt)
    return model


def make_lookup_model(edt: DataType, mem_mode: str = "internal_embedded"):
    """Create a simple Lookup node for testing."""
    num_embeddings, embedding_dim = 16, 8
    inp = helper.make_tensor_value_info("inp", TensorProto.FLOAT, [1, 4])
    outp = helper.make_tensor_value_info("outp", TensorProto.FLOAT, [1, 4, embedding_dim])

    node = helper.make_node(
        "Lookup",
        ["inp", "embeddings"],
        ["outp"],
        domain="finn.custom_op.fpgadataflow",
        backend="fpgadataflow",
        NumEmbeddings=num_embeddings,
        EmbeddingDim=embedding_dim,
        EmbeddingType=edt.name,
        InputType="UINT4",
        InputShape=[1, 4],
        mem_mode=mem_mode,
    )

    embeddings = gen_finn_dt_tensor(edt, (num_embeddings, embedding_dim))

    graph = helper.make_graph(
        nodes=[node],
        name="lookup_test",
        inputs=[inp],
        outputs=[outp],
        initializer=[
            helper.make_tensor(
                "embeddings", TensorProto.FLOAT, embeddings.shape, embeddings.flatten()
            )
        ],
    )
    model = helper.make_model(graph, producer_name="lookup-test")
    model = ModelWrapper(model)
    model.set_tensor_datatype("inp", DataType["UINT4"])
    model.set_tensor_datatype("embeddings", edt)
    model.set_tensor_datatype("outp", edt)
    model.set_initializer("embeddings", embeddings)
    return model


@pytest.mark.parametrize(
    "idt", [DataType["INT8"], DataType["UINT8"], DataType["INT4"], DataType["UINT4"]]
)
@pytest.mark.parametrize("k", [2, 3, 4])
@pytest.mark.parametrize("function", ["QuantAvgPool", "MaxPool"])
@pytest.mark.fpgadataflow
def test_pool_minimize_accumulator_width(idt: DataType, k: int, function: str):
    """Test minimize_accumulator_width for Pool (QuantAvgPool and MaxPool)."""
    model = make_pool_model(idt, k=k, function=function)
    inst = getCustomOp(model.graph.node[0])
    initial_accum_bits = inst.get_nodeattr("AccumBits")

    result_dt = inst.minimize_accumulator_width(model)

    if function == "MaxPool":
        # MaxPool has no accumulator - should be no-op
        assert result_dt is None
        assert inst.get_nodeattr("AccumBits") == initial_accum_bits
    else:
        # QuantAvgPool should minimize AccumBits
        assert inst.get_nodeattr("AccumBits") < 32
        # Verify accumulator can hold worst-case sum
        kernel_elements = k * k
        if idt.signed():
            worst_min = kernel_elements * idt.min()
            worst_max = kernel_elements * idt.max()
            assert result_dt.min() <= worst_min and result_dt.max() >= worst_max
        else:
            assert result_dt.max() >= kernel_elements * idt.max()


@pytest.mark.parametrize(
    "idt", [DataType["INT8"], DataType["UINT8"], DataType["INT4"], DataType["UINT4"]]
)
@pytest.mark.parametrize("h,w", [(2, 2), (4, 4), (8, 8), (4, 8)])
@pytest.mark.fpgadataflow
def test_globalaccpool_minimize_accumulator_width(idt: DataType, h: int, w: int):
    """Test minimize_accumulator_width for GlobalAccPool."""
    model = make_globalaccpool_model(idt, h=h, w=w)
    inst = getCustomOp(model.graph.node[0])

    result_dt = inst.minimize_accumulator_width(model)

    # Verify output tensor datatype was set
    assert model.get_tensor_datatype("outp") == result_dt

    # Verify datatype can hold worst-case accumulation
    npixels = h * w
    if idt.signed():
        assert result_dt.min() <= npixels * idt.min()
        assert result_dt.max() >= npixels * idt.max()
    else:
        assert result_dt.max() >= npixels * idt.max()


@pytest.mark.parametrize(
    "edt", [DataType["INT8"], DataType["UINT8"], DataType["INT4"], DataType["INT16"]]
)
@pytest.mark.parametrize("mem_mode", ["internal_embedded", "external"])
@pytest.mark.parametrize("datatype_only", [True, False])
@pytest.mark.fpgadataflow
def test_lookup_minimize_weight_bit_width(edt: DataType, mem_mode: str, datatype_only: bool):
    """Test minimize_weight_bit_width for Lookup with various configurations."""
    model = make_lookup_model(edt, mem_mode=mem_mode)
    inst = getCustomOp(model.graph.node[0])

    result_dt = inst.minimize_weight_bit_width(model, datatype_only=datatype_only)

    if mem_mode == "external" or datatype_only:
        # Should return original datatype without modification
        assert result_dt == edt
    else:
        # Should minimize based on actual embedding values
        new_edt = DataType[inst.get_nodeattr("EmbeddingType")]
        assert new_edt == result_dt
        # Verify embeddings fit in new datatype
        embeddings = model.get_initializer("embeddings")
        assert embeddings.min() >= result_dt.min()
        assert embeddings.max() <= result_dt.max()


@pytest.mark.fpgadataflow
def test_lookup_minimize_weight_bit_width_narrows_wide_datatype():
    """Test that Lookup narrows INT32 to smaller type when values are small."""
    model = make_lookup_model(DataType["INT32"])
    inst = getCustomOp(model.graph.node[0])

    # Replace embeddings with small values that fit in INT4
    small_embeddings = np.random.randint(-8, 7, (16, 8)).astype(np.float32)
    model.set_initializer("embeddings", small_embeddings)

    result_dt = inst.minimize_weight_bit_width(model)

    assert (
        result_dt.bitwidth() <= 8
    ), f"Expected INT8 or smaller for values in [-8,7], got {result_dt}"

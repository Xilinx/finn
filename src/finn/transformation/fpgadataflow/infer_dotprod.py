# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Conversion of the dot-product layers of a graph into DotProd layers."""

import numpy as np
from onnx import NodeProto, helper
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.base import Transformation
from qonnx.transformation.infer_datatypes import InferDataTypes
from qonnx.transformation.infer_shapes import InferShapes
from typing import TYPE_CHECKING, Any, cast

from finn.util.dotp_lowering import (
    ConvLowering,
    DeconvLowering,
    DepthwiseLowering,
    FcLowering,
    Lowering,
)
from finn.util.dotp_match import DotpMatch, match_dotps

if TYPE_CHECKING:
    from finn.custom_op.fpgadataflow.dotprod import DotProd


def _shape(model: ModelWrapper, name: str) -> list[int]:
    shape = model.get_tensor_shape(name)
    assert shape is not None, f"no shape for tensor {name}"
    return shape


def _dotprod(node: NodeProto) -> "DotProd":
    return cast("DotProd", getCustomOp(node))


def _attributes(lw: Lowering, nd: int) -> dict[str, Any]:
    """The DotProd attributes rebuilding the lowering lw of a layer with nd
    spatial dimensions (0: matrix-vector product)."""

    def spatial(v: tuple[int, int]) -> list[int]:
        return [int(x) for x in v][2 - nd :]

    if isinstance(lw, FcLowering):
        return dict(Kind="fc", IFMChannels=lw.k_in, OFMChannels=lw.mh_out)
    if isinstance(lw, DeconvLowering):
        lead = spatial(lw.lead)
        return dict(
            Kind="deconv",
            IFMChannels=lw.ci,
            OFMChannels=lw.mh_out,
            IFMDim=spatial((lw.h, lw.w)),
            KernelSize=spatial(lw.kernel),
            Stride=spatial(lw.stride),
            Dilation=spatial(lw.dilation),
            Padding=lead + [0] * nd,
            OFMDim=spatial(lw.out),
        )
    assert isinstance(lw, (ConvLowering, DepthwiseLowering))
    p = lw.padding
    return dict(
        Kind="conv",
        IFMChannels=lw.c,
        OFMChannels=lw.mh,
        IFMDim=spatial((lw.h, lw.w)),
        KernelSize=spatial(lw.kernel),
        Stride=spatial(lw.stride),
        Dilation=spatial(lw.dilation),
        Padding=spatial((p.top, p.left)) + spatial((p.bottom, p.right)),
        Group=lw.c if isinstance(lw, DepthwiseLowering) else lw.groups,
        PadValue=lw.pad_value,
    )


class InferDotProd(Transformation):
    """Replace every dot-product layer that ``finn.util.dotp_match`` recognizes
    (MatMul, Conv, ConvTranspose, their XNOR-popcount forms and FINN's
    Im2Col + MatMul) by a DotProd layer with PE = SIMD = 1.

    - The operands must be integers. An XNOR-popcount layer (BINARY operands,
      the encoding of bipolar values) becomes BIPOLAR x BIPOLAR; a plain
      product of two bipolar operands is left alone (convert it with
      ConvertBipolarToXnorPopcount first), as are XNOR popcounts of transposed
      convolutions and with padding.
    - A following activation (MultiThreshold) is never absorbed: it becomes a
      layer of its own (InferThresholdingLayer).
    - Convolutions in NCHW get Transposes to and from the NHWC DotProd, which
      streamlining moves and cancels as those of LowerConvsToMatMul.
    - The output datatype is the minimized accumulator.
    - A MatMul of two integer activations, ``(*lead, N, K) x (*lead, K, MH)``,
      becomes a DotProd with dynamic weights, one matrix per lead index (an
      attention's per-head products).
    """

    def _dynamic_matmuls(self, model: ModelWrapper) -> list[NodeProto]:
        """MatMuls whose operands are both activations of integer types,
        the second ``(*lead, K, MH)`` for a first ``(*lead, N, K)``."""
        found = []
        for node in model.graph.node:
            if node.op_type != "MatMul" or len(node.input) != 2:
                continue
            a, b = node.input
            if model.get_initializer(a) is not None or model.get_initializer(b) is not None:
                continue
            ishape, wshape = model.get_tensor_shape(a), model.get_tensor_shape(b)
            if ishape is None or wshape is None or len(ishape) < 2:
                continue
            if len(wshape) != len(ishape) or list(wshape[:-2]) != list(ishape[:-2]):
                continue
            if wshape[-2] != ishape[-1]:
                continue
            idt, wdt = model.get_tensor_datatype(a), model.get_tensor_datatype(b)
            if not (idt.is_integer() and wdt.is_integer()):
                continue
            if DataType["BIPOLAR"] in (idt, wdt):
                continue
            found.append(node)
        return found

    def _replace_dynamic(self, model: ModelWrapper, mm: NodeProto) -> None:
        a, b = mm.input
        ishape = [int(d) for d in _shape(model, a)]
        wshape = [int(d) for d in _shape(model, b)]
        node = helper.make_node(
            "DotProd",
            [a, b],
            [mm.output[0]],
            domain="finn.custom_op.fpgadataflow",
            backend="fpgadataflow",
            name="DotProd_" + mm.name,
            Kind="fc",
            IFMChannels=wshape[-2],
            OFMChannels=wshape[-1],
            numInputVectors=ishape[:-1],
            inputDataType=model.get_tensor_datatype(a).name,
            weightDataType=model.get_tensor_datatype(b).name,
            outputDataType="INT32",
            mem_mode="dynamic",
        )
        pos = list(model.graph.node).index(mm)
        model.graph.node.remove(mm)
        model.graph.node.insert(pos, node)
        _dotprod(model.graph.node[pos]).minimize_accumulator_width(model)

    def _supported(self, model: ModelWrapper, m: DotpMatch) -> bool:
        idt = model.get_tensor_datatype(m.inp)
        wdt = model.get_tensor_datatype(m.weight_name)
        binary = (DataType["BINARY"], DataType["BIPOLAR"])
        if m.xnor:
            return (
                idt in binary
                and wdt in binary
                and not m.lowering.pad.any()
                and m.lowering.phases == 1
                and not isinstance(m.lowering, DeconvLowering)
            )
        if not (idt.is_integer() and wdt.is_integer()):
            return False
        if idt == DataType["BIPOLAR"] and wdt == DataType["BIPOLAR"]:
            return False
        return bool(np.all(np.round(m.weight) == m.weight))

    def _replace(self, model: ModelWrapper, m: DotpMatch) -> None:
        graph = model.graph
        lw = m.lowering
        ishape = [int(d) for d in _shape(model, m.inp)]
        oshape = [int(d) for d in _shape(model, m.out)]
        if isinstance(lw, FcLowering):
            nd, lead = 0, ishape[:-1]
        elif m.layout == "NCHW":
            nd, lead = len(ishape) - 2, ishape[:1]
        else:  # Im2Col: NHWC, 2D
            nd, lead = 2, ishape[:1]
        attrs = _attributes(lw, nd)
        idt = model.get_tensor_datatype(m.inp)
        wdt = model.get_tensor_datatype(m.weight_name)
        if m.xnor:
            idt = wdt = DataType["BIPOLAR"]
        name = "DotProd_" + m.nodes[-1].name
        new_nodes: list[NodeProto] = []

        # NCHW <-> NHWC around the layer
        inp, out = m.inp, m.out
        if m.layout == "NCHW":
            to_nhwc = [0] + list(range(2, nd + 2)) + [1]
            to_nchw = [0, nd + 1] + list(range(1, nd + 1))
            inp = model.make_new_valueinfo_name()
            model.set_tensor_shape(inp, [ishape[i] for i in to_nhwc])
            model.set_tensor_datatype(inp, model.get_tensor_datatype(m.inp))
            new_nodes.append(
                helper.make_node("Transpose", [m.inp], [inp], perm=to_nhwc, name=name + "_in")
            )
            out = model.make_new_valueinfo_name()
            model.set_tensor_shape(out, [oshape[i] for i in to_nhwc])

        node = helper.make_node(
            "DotProd",
            [inp, m.weight_name],
            [out],
            domain="finn.custom_op.fpgadataflow",
            backend="fpgadataflow",
            name=name,
            numInputVectors=lead,
            inputDataType=idt.name,
            weightDataType=wdt.name,
            outputDataType="INT32",
            **attrs,
        )
        new_nodes.append(node)
        if m.layout == "NCHW":
            new_nodes.append(
                helper.make_node("Transpose", [out], [m.out], perm=to_nchw, name=name + "_out")
            )

        # weights in the layout of the DotProd: a new initializer if it differs
        inst = _dotprod(node)
        w = np.asarray(m.weight, dtype=np.float32)
        wshape = inst.get_weight_shape()
        if len(m.nodes) > 1 or tuple(w.shape) != wshape:
            wname = model.make_new_valueinfo_name()
            model.set_initializer(wname, w.reshape(wshape))
            model.set_tensor_datatype(wname, model.get_tensor_datatype(m.weight_name))
            node.input[1] = wname

        pos = list(graph.node).index(m.nodes[0])
        for n in m.nodes:
            graph.node.remove(n)
        for i, n in enumerate(new_nodes):
            graph.node.insert(pos + i, n)
        # the graph holds a copy of the node
        _dotprod(graph.node[pos + new_nodes.index(node)]).minimize_accumulator_width(model)

    def apply(self, model: ModelWrapper) -> tuple[ModelWrapper, bool]:
        # one layer at a time: a replacement invalidates the nodes of other matches
        changed = False
        while True:
            matches = [m for m in match_dotps(model) if self._supported(model, m)]
            if not matches:
                break
            self._replace(model, matches[0])
            changed = True
        for mm in self._dynamic_matmuls(model):
            self._replace_dynamic(model, mm)
            changed = True
        if changed:
            model = model.transform(InferShapes())
            model = model.transform(InferDataTypes())
        return (model, changed)

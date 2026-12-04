# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Recognition of dot-product layers in an ONNX graph and their lowering.

Two graph forms are recognized:

- the ONNX operators, NCHW: MatMul and XnorPopcountMatMul with static weights,
  Conv and XnorPopcountConv (dense, grouped, depthwise, 1D and 2D) and
  ConvTranspose (group 1);
- FINN's lowered convolutions, NHWC: Im2Col followed by MatMul or
  XnorPopcountMatMul (``LowerConvsToMatMul``, incl. its depthwise form with a
  block-sparse weight matrix).

A match carries the lowering (``finn.util.dotp_lowering``) and the weights in
the layout the lowering's ``weights()`` expects, so that the logical weight
matrix is ``match.lowering.weights(match.weight)``. Matching does not modify
the model and does not check datatypes; following activations
(MultiThreshold) are not part of a match.
"""

import ast
import numpy as np
from dataclasses import dataclass
from onnx import NodeProto
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.util.basic import get_by_name
from typing import Any

from finn.util.dotp_lowering import (
    Border,
    ConvLowering,
    DepthwiseLowering,
    Lowering,
    conv_lowering,
    deconv_lowering,
    fc_lowering,
)

MATMULS = ("MatMul", "XnorPopcountMatMul")
CONVS = ("Conv", "XnorPopcountConv")
DECONVS = ("ConvTranspose",)


@dataclass(frozen=True, eq=False)
class DotpMatch:
    """A recognized dot-product layer.

    Attributes:
        lowering: the lowering of the layer.
        weight: the static weights in the layout of ``lowering.weights()``
            (ONNX MatMul, Conv or ConvTranspose layout).
        weight_name: the weight initializer.
        nodes: the matched nodes, in graph order (Im2Col, MatMul or a single node).
        inp: the activation input tensor.
        out: the output tensor.
        layout: ``"NCHW"`` for Conv and ConvTranspose nodes, ``"NHWC"`` otherwise
            (a matrix-vector product's input is (..., K)).
        xnor: an XNOR-popcount node: BINARY operands, output P = (D + K) / 2 of
            the bipolar dot product D.
    """

    lowering: Lowering
    weight: np.ndarray
    weight_name: str
    nodes: tuple[NodeProto, ...]
    inp: str
    out: str
    layout: str
    xnor: bool


def _ints(node: NodeProto, name: str, default: list[int] | None = None) -> list[int] | None:
    attr = get_by_name(node.attribute, name)
    return list(attr.ints) if attr is not None else default


def _int(node: NodeProto, name: str, default: int) -> int:
    attr = get_by_name(node.attribute, name)
    return int(attr.i) if attr is not None else default


def _str(node: NodeProto, name: str, default: str) -> str:
    attr = get_by_name(node.attribute, name)
    return attr.s.decode() if attr is not None else default


def same_pads(
    spatial: list[int], kernel: list[int], strides: list[int], dilations: list[int], upper: bool
) -> list[int]:
    """Explicit ONNX pads (begins, then ends) of ``auto_pad`` SAME_UPPER
    (``upper``) or SAME_LOWER."""
    begins, ends = [], []
    for n, k, s, d in zip(spatial, kernel, strides, dilations):
        total = max(0, (-(-n // s) - 1) * s + (k - 1) * d + 1 - n)
        small, large = total // 2, total - total // 2
        begins.append(small if upper else large)
        ends.append(large if upper else small)
    return begins + ends


def _match_conv(model: ModelWrapper, node: NodeProto) -> DotpMatch | None:
    if len(node.input) != 2:
        return None  # a bias input stays with the ONNX Conv
    w = model.get_initializer(node.input[1])
    ishape = model.get_tensor_shape(node.input[0])
    if w is None or ishape is None or len(ishape) not in (3, 4):
        return None
    nd = len(ishape) - 2
    kernel = _ints(node, "kernel_shape") or list(w.shape[2:])
    ones = [1] * nd
    strides = _ints(node, "strides", ones) or ones
    dilations = _ints(node, "dilations", ones) or ones
    auto_pad = _str(node, "auto_pad", "NOTSET")
    if auto_pad in ("SAME_UPPER", "SAME_LOWER"):
        spatial = [int(d) for d in ishape[2:]]
        pads = same_pads(spatial, kernel, strides, dilations, auto_pad == "SAME_UPPER")
    else:
        pads = (_ints(node, "pads") if auto_pad == "NOTSET" else None) or [0] * (2 * nd)
    lw = conv_lowering(ishape, w.shape, kernel, strides, dilations, pads, _int(node, "group", 1))
    xnor = node.op_type == "XnorPopcountConv"
    return DotpMatch(lw, w, node.input[1], (node,), node.input[0], node.output[0], "NCHW", xnor)


def _match_deconv(model: ModelWrapper, node: NodeProto) -> DotpMatch | None:
    w = model.get_initializer(node.input[1]) if len(node.input) == 2 else None
    ishape = model.get_tensor_shape(node.input[0])
    oshape = model.get_tensor_shape(node.output[0])
    if w is None or ishape is None or oshape is None or len(ishape) not in (3, 4):
        return None
    # grouped transposed convolutions, implicit padding and explicit output
    # shapes (pads derived by ONNX) are not lowered
    if _int(node, "group", 1) != 1 or _str(node, "auto_pad", "NOTSET") != "NOTSET":
        return None
    if _ints(node, "output_shape") is not None:
        return None
    lw = deconv_lowering(
        ishape,
        w.shape,
        oshape,
        _ints(node, "kernel_shape") or list(w.shape[2:]),
        _ints(node, "strides"),
        _ints(node, "dilations"),
        _ints(node, "pads"),
    )
    return DotpMatch(lw, w, node.input[1], (node,), node.input[0], node.output[0], "NCHW", False)


def _im2col_lowering(
    im2col: NodeProto, w: np.ndarray
) -> tuple[ConvLowering | DepthwiseLowering, np.ndarray] | None:
    """Lowering and ONNX Conv weight of an Im2Col + MatMul pair."""
    inst = getCustomOp(im2col)
    _, h, wi, c = (int(d) for d in ast.literal_eval(inst.get_nodeattr("input_shape")))
    kh, kw = (int(k) for k in inst.get_nodeattr("kernel_size"))
    pads = [int(p) for p in inst.get_nodeattr("pad_amount")]
    geom: dict[str, Any] = dict(
        h=h,
        w=wi,
        c=c,
        kernel=(kh, kw),
        stride=tuple(int(s) for s in inst.get_nodeattr("stride")),
        dilation=tuple(int(d) for d in inst.get_nodeattr("dilations")),
        padding=Border(*pads),
        pad_value=int(inst.get_nodeattr("pad_value")),
    )
    mh = int(w.shape[-1])
    if w.shape[0] != kh * kw * c:
        return None
    taps = w.reshape(kh, kw, c, mh)
    if inst.get_nodeattr("depthwise"):
        # the block-sparse matrix of LowerConvsToMatMul: tap (kh, kw, c) feeds output c only
        diag = taps[:, :, np.arange(c), np.arange(c)]
        if mh != c or np.count_nonzero(taps) != np.count_nonzero(diag):
            return None
        return DepthwiseLowering(**geom), diag.transpose(2, 0, 1).reshape(c, 1, kh, kw)
    return ConvLowering(**geom, mh_out=mh), taps.transpose(3, 2, 0, 1)


def _match_matmul(model: ModelWrapper, node: NodeProto) -> DotpMatch | None:
    w = model.get_initializer(node.input[1])
    ishape = model.get_tensor_shape(node.input[0])
    if w is None or ishape is None or w.ndim < 2:
        return None
    xnor = node.op_type == "XnorPopcountMatMul"
    producer = model.find_producer(node.input[0])
    if producer is not None and producer.op_type == "Im2Col":
        if len(model.find_consumers(node.input[0])) != 1 or w.ndim != 2:
            return None
        conv = _im2col_lowering(producer, w)
        if conv is None:
            return None
        lw, wconv = conv
        nodes = (producer, node)
        return DotpMatch(
            lw, wconv, node.input[1], nodes, producer.input[0], node.output[0], "NHWC", xnor
        )
    try:
        lw_fc = fc_lowering(ishape, w.shape)
    except ValueError:
        return None
    return DotpMatch(lw_fc, w, node.input[1], (node,), node.input[0], node.output[0], "NHWC", xnor)


def match_dotp(model: ModelWrapper, node: NodeProto) -> DotpMatch | None:
    """The dot-product layer ending in ``node`` (MatMul, XnorPopcountMatMul,
    Conv, XnorPopcountConv or ConvTranspose), None if the node is not one
    or its form is not lowered (dynamic weights, bias input, grouped
    ConvTranspose, ...)."""
    if node.op_type in MATMULS:
        return _match_matmul(model, node)
    if node.op_type in CONVS:
        return _match_conv(model, node)
    if node.op_type in DECONVS:
        return _match_deconv(model, node)
    return None


def match_dotps(model: ModelWrapper) -> list[DotpMatch]:
    """All dot-product layers of the graph, in graph order."""
    matches = [match_dotp(model, node) for node in model.graph.node]
    return [m for m in matches if m is not None]

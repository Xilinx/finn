# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""The dot-product lowerings, run by the reference executor, against ONNX
execution of the original node over a sweep of geometries and foldings."""

import pytest

import numpy as np
from onnx import TensorProto, helper
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.core.onnx_exec import execute_onnx
from qonnx.util.basic import qonnx_make_model

from finn.util.dotp_lowering import (
    DeconvLowering,
    DepthwiseLowering,
    Lowering,
    Nest,
    conv_lowering,
    deconv_lowering,
    execute,
    fc_lowering,
    make_nest,
)


def _divisors(n: int) -> list[int]:
    return [d for d in range(1, n + 1) if n % d == 0]


def _foldings(lw: Lowering) -> list[tuple[int, int]]:
    """(SIMD, PE): unfolded, fully parallel and one in between, as legal."""
    simds = [1] if lw.kind == "depthwise" else _divisors(lw.ishape[-1])
    if lw.kind == "conv":
        simds = _divisors(lw.ishape[-1] // lw.groups)  # type: ignore[attr-defined]
    pes = _divisors(lw.mh // getattr(lw, "groups", 1))
    picks = {(1, 1), (simds[-1], pes[-1]), (simds[len(simds) // 2], pes[(len(pes) - 1) // 2])}
    return sorted(picks)


def _run_onnx(
    op: str, ishape: list[int], w: np.ndarray, x: np.ndarray, **attrs: object
) -> np.ndarray:
    node = helper.make_node(op, ["x", "w"], ["y"], **attrs)
    graph = helper.make_graph(
        [node],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ishape)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        initializer=[helper.make_tensor("w", TensorProto.FLOAT, w.shape, w.flatten())],
    )
    model = ModelWrapper(qonnx_make_model(graph, producer_name="dotp-lowering-test"))
    return execute_onnx(model, {"x": x})["y"]


def _rand(rng: np.random.Generator, shape: tuple[int, ...] | list[int]) -> np.ndarray:
    return rng.integers(-4, 5, size=shape).astype(np.float32)


def _check(lw: Lowering, x_nhwc: np.ndarray, w: np.ndarray, expected: np.ndarray) -> None:
    for simd, pe in _foldings(lw):
        nest = lw.read_nest(simd, pe)
        assert nest.buffer_depth() >= 4
        assert nest.marker >= 0 and nest.beats % nest.marker_period == 0
        y = execute(lw, x_nhwc, w, simd, pe)
        assert np.array_equal(y, expected), f"{lw} SIMD {simd} PE {pe}"
        # the logical weight matrix has the shape of the contract
        wl = lw.weights(w)
        rows = (lw.phases, lw.mh) if lw.kind == "deconv" else (lw.mh,)
        assert wl.shape == rows + (lw.k,)


# --- Matrix-vector products --------------------------------------------------

FC_CASES = [
    # (input shape, K, MH)
    ([1, 8], 8, 6),
    ([3, 12], 12, 4),
    ([2, 3, 5, 6], 6, 10),  # batch, heads, sequence
    ([1, 1], 1, 3),
    ([4, 9], 9, 1),
]


@pytest.mark.util
@pytest.mark.parametrize("ishape,k,mh", FC_CASES)
def test_dotp_lowering_fc(ishape: list[int], k: int, mh: int) -> None:
    rng = np.random.default_rng(1)
    w = _rand(rng, (k, mh))
    x = _rand(rng, ishape)
    expected = _run_onnx("MatMul", ishape, w, x)
    lw = fc_lowering(ishape, w.shape)
    assert lw.macs == int(np.prod(ishape[:-1])) * k * mh
    _check(lw, x, w, expected)


# --- Convolutions --------------------------------------------------------------

CONV_CASES = [
    # (NCHW / NCL input, MH, kernel, strides, dilations, pads, group)
    ([1, 2, 5, 5], 3, [3, 3], [1, 1], [1, 1], [0, 0, 0, 0], 1),
    ([2, 4, 7, 6], 6, [3, 2], [2, 1], [1, 1], [1, 0, 1, 2], 1),
    ([1, 2, 9, 9], 4, [3, 3], [2, 2], [2, 2], [1, 1, 1, 1], 1),
    ([1, 3, 8, 7], 2, [1, 1], [2, 2], [1, 1], [0, 0, 0, 0], 1),  # strided pointwise
    ([1, 4, 6, 5], 4, [1, 1], [1, 1], [1, 1], [0, 0, 0, 0], 1),  # pointwise
    ([1, 2, 5, 3], 2, [5, 1], [1, 1], [1, 1], [0, 0, 0, 0], 1),  # kernel of full height
    ([1, 2, 6, 6], 2, [2, 2], [2, 2], [1, 1], [0, 0, 0, 0], 1),  # downsampler
    ([1, 3, 11], 2, [3], [2], [2], [2, 1], 1),  # 1D
    ([1, 2, 7], 3, [7], [1], [1], [0, 0], 1),  # 1D, kernel = input
    ([1, 6, 5, 5], 4, [3, 3], [1, 1], [1, 1], [1, 1, 1, 1], 2),  # grouped
    ([1, 8, 6, 6], 12, [2, 2], [2, 2], [1, 1], [0, 0, 0, 0], 4),  # grouped
    ([1, 4, 7, 5], 8, [3, 1], [1, 2], [2, 1], [0, 1, 2, 0], 2),  # grouped, odd
    ([1, 3, 5, 5], 6, [3, 3], [1, 1], [1, 1], [1, 1, 1, 1], 3),  # channel multiplier 2
    ([1, 4, 5, 5], 4, [3, 3], [1, 1], [1, 1], [1, 1, 1, 1], 4),  # depthwise
    ([2, 6, 9, 8], 6, [3, 3], [2, 2], [2, 2], [2, 2, 2, 1], 6),  # depthwise, odd
    ([1, 2, 7, 7], 2, [5, 3], [1, 2], [1, 1], [0, 1, 0, 1], 2),  # depthwise, rectangular
    ([1, 4, 13], 4, [3], [2], [1], [1, 1], 4),  # depthwise 1D
]


def _nhwc(x: np.ndarray) -> np.ndarray:
    """NCHW / NCL to NHWC (1D as height 1)."""
    if x.ndim == 3:
        return x.transpose(0, 2, 1)[:, None]
    return x.transpose(0, 2, 3, 1)


@pytest.mark.util
@pytest.mark.parametrize("ishape,mh,kernel,strides,dilations,pads,group", CONV_CASES)
def test_dotp_lowering_conv(
    ishape: list[int],
    mh: int,
    kernel: list[int],
    strides: list[int],
    dilations: list[int],
    pads: list[int],
    group: int,
) -> None:
    rng = np.random.default_rng(2)
    w = _rand(rng, [mh, ishape[1] // group] + kernel)
    x = _rand(rng, ishape)
    attrs = dict(kernel_shape=kernel, strides=strides, dilations=dilations, pads=pads, group=group)
    expected = _nhwc(_run_onnx("Conv", ishape, w, x, **attrs))
    lw = conv_lowering(ishape, w.shape, kernel, strides, dilations, pads, group)
    depthwise = group == ishape[1] == mh
    assert isinstance(lw, DepthwiseLowering) == depthwise
    assert lw.pad.onnx() == (tuple(pads) if len(pads) == 4 else (0, pads[0], 0, pads[1]))
    assert lw.macs == int(np.prod(expected.shape[1:])) * int(np.prod(w.shape[1:]))
    _check(lw, _nhwc(x), w, expected)


# --- Transposed convolutions ----------------------------------------------------

DECONV_CASES = [
    # (NCHW / NCL input, MH, kernel, strides, pads, output_padding, dilations)
    ([1, 2, 4, 4], 3, [3, 3], [2, 2], [1, 1, 1, 1], [1, 1], [1, 1]),
    ([1, 1, 6, 6], 2, [4, 4], [2, 2], [2, 2, 2, 2], [0, 0], [1, 1]),
    ([1, 2, 5, 5], 2, [2, 2], [2, 3], [0, 0, 0, 0], [0, 0], [1, 1]),  # K < S
    ([1, 2, 4, 5], 3, [5, 5], [3, 3], [1, 1, 1, 1], [0, 0], [1, 1]),
    ([1, 2, 5, 4], 2, [3, 4], [2, 3], [1, 2, 1, 2], [1, 2], [1, 1]),  # asymmetric
    ([1, 2, 5, 5], 2, [3, 3], [2, 2], [4, 3, 1, 4], [0, 0], [1, 1]),  # pads beyond the kernel
    ([1, 2, 4, 4], 2, [3, 3], [2, 2], [1, 1, 1, 1], [0, 0], [2, 2]),  # dilation
    ([1, 3, 6, 6], 4, [2, 2], [2, 2], [0, 0, 0, 0], [0, 0], [1, 1]),  # K = S
    ([1, 2, 5, 5], 2, [3, 3], [1, 1], [1, 1, 1, 1], [0, 0], [1, 1]),  # stride 1
    ([2, 2, 7], 3, [3], [2], [1, 0], [1], [1]),  # 1D
]


@pytest.mark.util
@pytest.mark.parametrize("ishape,mh,kernel,strides,pads,output_padding,dilations", DECONV_CASES)
def test_dotp_lowering_deconv(
    ishape: list[int],
    mh: int,
    kernel: list[int],
    strides: list[int],
    pads: list[int],
    output_padding: list[int],
    dilations: list[int],
) -> None:
    rng = np.random.default_rng(3)
    w = _rand(rng, [ishape[1], mh] + kernel)
    x = _rand(rng, ishape)
    attrs = dict(
        kernel_shape=kernel,
        strides=strides,
        pads=pads,
        output_padding=output_padding,
        dilations=dilations,
    )
    y = _run_onnx("ConvTranspose", ishape, w, x, **attrs)
    lw = deconv_lowering(ishape, w.shape, y.shape, kernel, strides, dilations, pads)
    assert isinstance(lw, DeconvLowering)
    _check(lw, _nhwc(x), w, _nhwc(y))
    if dilations == [1] * len(dilations) and all(k % s == 0 for k, s in zip(kernel, strides)):
        # per computed output position, S² fewer products than pixel padding
        fh, fw, _ = lw.out_full_shape
        dense = mh * ishape[1] * int(np.prod(kernel))
        assert lw.macs * lw.phases == dense * fh * fw


# --- XNOR popcount and nest invariants -----------------------------------------


@pytest.mark.util
@pytest.mark.parametrize("group", [1, 2, 4])
def test_dotp_lowering_xnor(group: int) -> None:
    """With BINARY operands, the executor computes the XNOR popcount P of the
    bipolar dot product D = 2P - K."""
    rng = np.random.default_rng(4)
    ishape = [1, 4, 6, 6]
    w = rng.integers(0, 2, size=(4, 4 // group, 3, 3)).astype(np.float32)
    x = rng.integers(0, 2, size=ishape).astype(np.float32)
    d = _nhwc(_run_onnx("Conv", ishape, 2 * w - 1, 2 * x - 1, kernel_shape=[3, 3], group=group))
    lw = conv_lowering(ishape, w.shape, [3, 3], group=group)
    p = execute(lw, _nhwc(x), w, xnor=True)
    assert np.array_equal(2 * p - lw.k, d)


@pytest.mark.util
def test_dotp_lowering_marker() -> None:
    """The marker counts the innermost levels of one dot product; singleton
    levels are dropped and reduce it, down to 0 (every element)."""
    lw = conv_lowering([1, 4, 5, 5], [8, 4, 3, 3], [3, 3])
    nest = lw.read_nest(simd=2, pe=4)
    assert nest.dims == (3, 3, 2, 3, 3, 2) and nest.marker == 3
    assert nest.marker_period == lw.k // 2
    assert int(nest.last_flags().sum()) == 3 * 3 * 2
    pointwise = conv_lowering([1, 4, 5, 5], [4, 4, 1, 1], [1, 1]).read_nest(simd=4, pe=4)
    assert pointwise.marker == 0 and pointwise.marker_period == 1
    assert make_nest(1, [(1, 0), (1, 1)], 1) == Nest(1, (1,), (0,), 0)
    # convertible to finn.util.taps (B = 1) and finn.util.window
    assert nest.seq() == tuple(zip(nest.dims, nest.coefs))
    assert lw.window_kwargs(cf=2, nf=2) == dict(
        h=5, w=5, cf=2, kh=3, kw=3, sh=1, sw=1, dh=1, dw=1, nf=2
    )


@pytest.mark.util
def test_dotp_lowering_folding_errors() -> None:
    lw = conv_lowering([1, 6, 5, 5], [4, 3, 3, 3], [3, 3], group=2)
    with pytest.raises(ValueError, match="SIMD"):
        lw.read_nest(simd=2)
    with pytest.raises(ValueError, match="PE"):
        lw.read_nest(pe=4)
    dw = conv_lowering([1, 4, 5, 5], [4, 1, 3, 3], [3, 3], group=4)
    with pytest.raises(ValueError, match="SIMD"):
        dw.read_nest(simd=2)

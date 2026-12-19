# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Wrapper specification of the kernel library's pad core."""

from finn.util.rtl_wrapper import Bits, Stream, WrapperSpec


def pad_wrapper_spec(
    c: int,
    pe: int,
    w: int,
    ih: int,
    iw: int,
    pads: tuple[int, int, int, int],
    eager: bool,
    tokens: tuple[Bits, Bits] | None = None,
) -> WrapperSpec:
    """Specify the pad core and its byte-padded AXI streams.

    ``pads`` is (N, W, S, E), the order of FINN's ``Padding`` attribute.
    ``tokens`` contain the west and east token tables, with the first token
    in the least significant bits. Without them the padding is zeros.
    """
    pad_n, pad_w, pad_s, pad_e = (int(p) for p in pads)
    width = pe * w
    return WrapperSpec(
        "shape/pad_axi",
        {
            "C": c,
            "PE": pe,
            "W": w,
            "IH": ih,
            "IW": iw,
            "PAD_N": pad_n,
            "PAD_S": pad_s,
            "PAD_W": pad_w,
            "PAD_E": pad_e,
            "PAD_VALUE": Bits(0, w),
            "EAGER": bool(eager),
            "TOKENS": tokens is not None,
            "TOKENS_W": tokens[0] if tokens is not None else Bits(0, max(1, pad_w) * c * w),
            "TOKENS_E": tokens[1] if tokens is not None else Bits(0, max(1, pad_e) * c * w),
        },
        [Stream("in0_V", "s_axis_input", width), Stream("out0_V", "m_axis_output", width)],
    )

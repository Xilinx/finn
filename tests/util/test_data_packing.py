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
import os
import subprocess
from qonnx.core.datatype import DataType
from qonnx.util.basic import gen_finn_dt_tensor, roundup_to_integer_multiple

from finn import resources
from finn.util import finnlib
from finn.util.basic import make_build_dir, robust_rmtree
from finn.util.data_packing import (
    _pack_innermost_dim_as_hex_string_vectorized,
    array2hexstring,
    finnpy_to_packed_bytearray,
    hls_datatype_str,
    npy_to_rtlsim_input,
    numpy_to_hls_code,
    pack_innermost_dim_as_hex_string,
    packed_bytearray_to_finnpy,
    to_external_tensor,
    weight_stream_to_memory_image,
)
from finn.util.launcher import hls_root, run_tool


@pytest.mark.util
@pytest.mark.parametrize(
    "dtype",
    [
        DataType["BIPOLAR"],
        DataType["BINARY"],
        DataType["INT2"],
        DataType["UINT8"],
        DataType["INT32"],
        DataType["FIXED<9,6>"],
        DataType["FLOAT32"],
    ],
)
@pytest.mark.parametrize("test_shape", [(1, 2, 4), (1, 1, 64), (2, 64)])
@pytest.mark.vivado
def test_npy2tensorstream(test_shape, dtype):
    # round trip npy -> hls::stream<tensor<T, N>> -> npy, N = innermost dim
    ndarray = gen_finn_dt_tensor(dtype, test_shape).astype(np.float32)
    test_dir = make_build_dir(prefix="test_npy2tensorstream_")
    shape = ndarray.shape
    elem_hls_type = hls_datatype_str(dtype)
    npy_in = test_dir + "/in.npy"
    npy_out = test_dir + "/out.npy"
    shape_cpp_str = str(shape).replace("(", "{").replace(")", "}")
    test_app_string = []
    test_app_string += ["#define AP_INT_MAX_W 4096"]
    test_app_string += ['#include "hls_stream.h"']
    test_app_string += ['#include "tensor.hpp"']
    test_app_string += ['#include "npy2tensorstream.hpp"']
    test_app_string += ["int main(int argc, char *argv[]) {"]
    test_app_string += ["hls::stream<tensor<%s, %d>> teststream;" % (elem_hls_type, shape[-1])]
    test_app_string += ['npy2tensorstream<float>("%s", teststream);' % npy_in]
    test_app_string += ['tensorstream2npy<float>(teststream, %s, "%s");' % (shape_cpp_str, npy_out)]
    test_app_string += ["return 0;"]
    test_app_string += ["}"]
    with open(test_dir + "/test.cpp", "w") as f:
        f.write("\n".join(test_app_string))
    cpp = resources.join("qnn-data", "cpp")
    run_tool(
        ["g++", "-o", "test_npy2tensorstream", "test.cpp", os.path.join(cpp, "cnpy.cpp")]
        + ["-I", os.path.join(hls_root(), "include"), "-I", cpp]
        + ["-I", finnlib.hls_dir(), "--std=c++17"],
        cwd=test_dir,
        replay=os.path.join(test_dir, "compile.sh"),
    )
    np.save(npy_in, ndarray)
    subprocess.check_call(["./test_npy2tensorstream"], cwd=test_dir)
    produced = np.load(npy_out)
    if dtype == DataType["BIPOLAR"]:
        # Bipolar reads {-1, +1} but writes back its raw bit {0, 1}
        expected = (ndarray + 1) / 2
    else:
        expected = ndarray
    assert (produced == expected).all()
    robust_rmtree(test_dir)


@pytest.mark.util
def test_numpy_to_hls_code():
    def remove_all_whitespace(s):
        return "".join(s.split())

    A = [[1, 1, 1, 0], [0, 1, 1, 0]]
    ret = numpy_to_hls_code(A, DataType["BINARY"], "test", True)
    eA = """ap_uint<4> test[2] =
    {ap_uint<4>("0xe", 16), ap_uint<4>("0x6", 16)};"""
    assert remove_all_whitespace(ret) == remove_all_whitespace(eA)
    B = [[[3, 3], [3, 3]], [[1, 3], [3, 1]]]
    ret = numpy_to_hls_code(B, DataType["UINT2"], "test", True)
    eB = """ap_uint<4> test[2][2] =
    {{ap_uint<4>("0xf", 16), ap_uint<4>("0xf", 16)},
     {ap_uint<4>("0x7", 16), ap_uint<4>("0xd", 16)}};"""
    assert remove_all_whitespace(ret) == remove_all_whitespace(eB)
    ret = numpy_to_hls_code(B, DataType["UINT2"], "test", True, True)
    eB = """{{ap_uint<4>("0xf", 16), ap_uint<4>("0xf", 16)},
     {ap_uint<4>("0x7", 16), ap_uint<4>("0xd", 16)}};"""
    assert remove_all_whitespace(ret) == remove_all_whitespace(eB)


@pytest.mark.util
@pytest.mark.parametrize(
    "dtype",
    [
        DataType["BINARY"],
        DataType["BIPOLAR"],
        DataType["TERNARY"],
        DataType["INT2"],
        DataType["INT7"],
        DataType["INT8"],
        DataType["INT22"],
        DataType["INT32"],
        DataType["UINT7"],
        DataType["UINT8"],
        DataType["UINT15"],
        DataType["FIXED<9,6>"],
        DataType["FLOAT32"],
    ],
)
def test_npy_to_rtlsim_input(dtype):
    # check if slow and fast data packing produce the same non-sign-extended input for rtlsim
    # fast mode is triggered for certain data types if last (SIMD) dim = 1
    inp_fast = gen_finn_dt_tensor(dtype, (1, 8, 8, 8 // 1, 1))  # N H W FOLD SIMD
    inp_slow = inp_fast.reshape((1, 8, 8, 8 // 2, 2))  # N H W FOLD SIMD

    output_fast = npy_to_rtlsim_input(inp_fast, dtype, 1 * dtype.bitwidth())
    output_slow = npy_to_rtlsim_input(inp_slow, dtype, 2 * dtype.bitwidth())

    output_slow_split = []
    for x in output_slow:
        # least significant bits = first element:
        output_slow_split.append(x & ((1 << dtype.bitwidth()) - 1))
        # remaining bits = second element:
        output_slow_split.append(x >> dtype.bitwidth())

    assert all([(x >> dtype.bitwidth()) == 0 for x in output_fast]), "extraneous bits detected"
    assert np.all(output_fast == output_slow_split), "different behavior of packing modes detected"


@pytest.mark.util
@pytest.mark.parametrize("simd", [1, 2, 4, 8])
@pytest.mark.parametrize("reverse_inner", [False, True])
@pytest.mark.parametrize("reverse_endian", [False, True])
@pytest.mark.parametrize(
    "dtype",
    [
        DataType["BINARY"],
        DataType["BIPOLAR"],
        DataType["TERNARY"],
        DataType["UINT2"],
        DataType["UINT3"],
        DataType["INT7"],
        DataType["INT8"],
        DataType["INT22"],
        DataType["INT32"],
        DataType["UINT7"],
        DataType["UINT8"],
        DataType["UINT15"],
        DataType["UINT32"],
        DataType["UINT63"],
        DataType["FIXED<7,4>"],
        DataType["FIXED<8,4>"],
        DataType["FIXED<9,6>"],
        DataType["FIXED<16,8>"],
        DataType["FIXED<31,23>"],
        DataType["FLOAT32"],
    ],
)
def test_driver_pack_unpack(dtype, reverse_inner, reverse_endian, simd):
    folded_shape = (10, 8 // simd, simd)  # N H W FOLD SIMD
    input = gen_finn_dt_tensor(dtype, folded_shape)
    input_packed = finnpy_to_packed_bytearray(input, dtype, reverse_inner, reverse_endian)
    input_unpacked = packed_bytearray_to_finnpy(
        np.ascontiguousarray(input_packed), dtype, folded_shape, reverse_inner, reverse_endian
    )

    assert input_unpacked.dtype == np.float32
    # Check shape
    assert input.shape == input_unpacked.shape
    # Check values
    assert np.all(input == input_unpacked)


@pytest.mark.util
@pytest.mark.parametrize(
    "dtype,beats,image",
    [
        # lane 0 in the least significant bits: 01 | 11 << 2 | 00 << 4 | 10 << 6
        (DataType["INT2"], [[1, -1, 0, -2], [-2, 0, -1, 1]], "8d 72"),
        # 12-bit beats padded to two bytes, least significant byte first
        (DataType["UINT4"], [[1, 2, 3], [15, 0, 10]], "21 03 0f 0a"),
        # one lane above the int64 range keeps all its bits
        (DataType["UINT64"], [[3 * 2**62], [2**63]], "00000000000000c0 0000000000000080"),
    ],
)
def test_weight_stream_to_memory_image(dtype, beats, image):
    """Weight beats in stream order packed into the image a weight IODMA reads."""
    packed = weight_stream_to_memory_image(np.asarray(beats, dtype=np.float32), dtype)
    assert packed.dtype == np.uint8 and packed.ndim == 1
    assert packed.tobytes() == bytes.fromhex(image)


def hex_lines_per_row(ndarray, dtype, pad_to_nbits, reverse_inner, prefix):
    """One array2hexstring call per innermost row: the reference packer."""
    rows = ndarray.reshape(-1, ndarray.shape[-1])
    lines = [array2hexstring(r, dtype, pad_to_nbits, prefix, reverse_inner) for r in rows]
    return np.array(lines).reshape(ndarray.shape[:-1])


@pytest.mark.util
@pytest.mark.parametrize(
    "dtype",
    [
        DataType["BIPOLAR"],
        DataType["BINARY"],
        DataType["TERNARY"],
        DataType["INT2"],
        DataType["UINT3"],
        DataType["INT8"],
        DataType["UINT8"],
        DataType["INT13"],
        DataType["UINT32"],
        DataType["INT48"],
        DataType["UINT63"],
        DataType["FIXED<9,6>"],
        DataType["FIXED<16,4>"],
        DataType["FIXED<54,20>"],
        DataType["FLOAT32"],
    ],
)
@pytest.mark.parametrize("shape", [(5,), (1,), (3, 7), (2, 3, 4)])
@pytest.mark.parametrize("extra_bits", [0, 1, 4, 13])
@pytest.mark.parametrize("reverse_inner", [False, True])
def test_pack_innermost_dim_as_hex_string(dtype, shape, extra_bits, reverse_inner):
    """Packing whole arrays gives the strings of packing row by row, for every
    padding (including odd hex digit counts) and both value orders."""
    vals = gen_finn_dt_tensor(dtype, shape)
    if dtype != DataType["FLOAT32"]:
        # extremes of the range that the float32 container holds exactly
        vals.flat[0] = dtype.min()
        top = np.float32(dtype.max())
        vals.flat[-1] = top if float(top) <= dtype.max() else np.nextafter(top, np.float32(0))
    pad_to_nbits = roundup_to_integer_multiple(shape[-1] * dtype.bitwidth() + extra_bits, 4)
    for prefix in ["0x", ""]:
        packed = pack_innermost_dim_as_hex_string(vals, dtype, pad_to_nbits, reverse_inner, prefix)
        expected = hex_lines_per_row(vals, dtype, pad_to_nbits, reverse_inner, prefix)
        assert packed.shape == expected.shape == shape[:-1]
        assert packed.dtype == expected.dtype
        assert (packed == expected).all()
    if dtype != DataType["FLOAT32"]:
        # the strings above came from the whole-array packer, not the fallback
        assert (
            _pack_innermost_dim_as_hex_string_vectorized(
                vals, dtype, pad_to_nbits, reverse_inner, "0x"
            )
            is not None
        )
    # a transposed (non-contiguous) array packs like its contiguous copy
    if len(shape) == 2:
        vals_t = np.ascontiguousarray(vals.T).T
        packed = pack_innermost_dim_as_hex_string(vals_t, dtype, pad_to_nbits, reverse_inner)
        assert (packed == hex_lines_per_row(vals, dtype, pad_to_nbits, reverse_inner, "0x")).all()


@pytest.mark.util
def test_pack_innermost_dim_as_hex_string_examples_and_errors():
    assert pack_innermost_dim_as_hex_string(
        [[1, 1, 1, 0], [0, 1, 1, 0]], DataType["BINARY"], 8
    ).tolist() == ["0x0e", "0x06"]
    b = [[[3, 3], [3, 3]], [[1, 3], [3, 1]]]
    assert pack_innermost_dim_as_hex_string(b, DataType["UINT2"], 8, prefix="").tolist() == [
        ["0f", "0f"],
        ["07", "0d"],
    ]
    # widths below one hex digit pad to one digit; the threshold files pack single values
    assert pack_innermost_dim_as_hex_string([1], DataType["BINARY"], 1).item() == "0x1"
    assert (
        pack_innermost_dim_as_hex_string([-3], DataType["INT16"], 32, prefix="").item()
        == "0000fffd"
    )
    with pytest.raises(Exception, match="greater than pad_to_nbits"):
        pack_innermost_dim_as_hex_string([[1, 2, 3]], DataType["UINT4"], 8)
    with pytest.raises(AssertionError):
        pack_innermost_dim_as_hex_string([[1, 16]], DataType["UINT4"], 8)
    # a numpy unsigned width must not wrap in the digit arithmetic
    assert pack_innermost_dim_as_hex_string(
        [[5], [0]], DataType["UINT4"], np.uint8(12)
    ).tolist() == ["0x005", "0x000"]
    # BIPOLAR maps to BINARY in float32 as array2hexstring does: 1 - 2**-24 packs as +1
    assert pack_innermost_dim_as_hex_string(
        [[np.float32(1 - 2**-24), -1]], DataType["BIPOLAR"], 4
    ).tolist() == ["0x2"]
    # the float64 bound of FIXED<55,10> rounds up to 512, which does not fit
    with pytest.raises(ValueError):
        pack_innermost_dim_as_hex_string([[512]], DataType["FIXED<55,10>"], 56)
    # a 0-bit dtype has no digits to cut and keeps the per-element error
    with pytest.raises(ValueError) as per_row:
        array2hexstring(np.zeros(1, dtype=np.float32), DataType["UINT0"], 0)
    with pytest.raises(ValueError) as packed:
        pack_innermost_dim_as_hex_string([0], DataType["UINT0"], 0)
    assert str(packed.value) == str(per_row.value)
    # float32 rounds 2**32 - 1 to 2**32, which does not fit: an error, not a wrapped 0
    with pytest.raises(ValueError):
        pack_innermost_dim_as_hex_string([[1, 2**32 - 1]], DataType["UINT32"], 64)


@pytest.mark.util
def test_to_external_tensor():
    """Each row packed to hex, then stored least significant byte first."""
    init = np.asarray([[1, -2], [3, 4], [-128, 127]], dtype=np.float32)
    packed = to_external_tensor(init, DataType["INT8"])
    assert packed.dtype == np.uint8 and packed.ndim == 1
    assert packed.tobytes() == bytes.fromhex("fe01 0403 7f80")

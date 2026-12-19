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
from qonnx.util.basic import gen_finn_dt_tensor

from finn import resources
from finn.util import finnlib
from finn.util.basic import make_build_dir, robust_rmtree
from finn.util.data_packing import (
    finnpy_to_packed_bytearray,
    hls_datatype_str,
    npy_to_rtlsim_input,
    numpy_to_hls_code,
    packed_bytearray_to_finnpy,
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

# Copyright (C) 2020 Xilinx, Inc.
# Copyright (C) 2025, Advanced Micro Devices, Inc.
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
# * Neither the name of Xilinx nor the names of its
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

import binascii
import numpy as np
import os
import sys
from bitstring import BitArray
from numpy.typing import ArrayLike, NDArray
from qonnx.core.datatype import BaseDataType, DataType, FixedPointType
from qonnx.util.basic import roundup_to_integer_multiple
from typing import Any, Sequence, cast


def hls_datatype_str(dtype: BaseDataType) -> str:
    """Return the kernel library's HLS element type name for FINN DataType dtype.
    BIPOLAR maps to the library's Bipolar class (hls/bipolar.hpp), which implements the XNOR
    multiply; all other types use the qonnx HLS datatype name.

    Use this instead of calling dtype.get_hls_datatype_str() directly: qonnx
    returns "ap_int<1>" for BIPOLAR, which breaks XNOR-popcount layers. The
    mapping lives in FINN because Bipolar is a type of the kernel library and other
    qonnx users may rely on the current return value. If qonnx is ever
    changed to return "Bipolar" itself, this helper can be dropped."""
    if dtype == DataType["BIPOLAR"]:
        return "Bipolar"
    return dtype.get_hls_datatype_str()


def array2hexstring(
    array: ArrayLike,
    dtype: BaseDataType,
    pad_to_nbits: int,
    prefix: str = "0x",
    reverse: bool = False,
) -> str:
    """
    Pack given one-dimensional NumPy array with FINN DataType dtype into a hex
    string.
    Any BIPOLAR values will be converted to a single bit with a 0 representing
    -1.
    pad_to_nbits is used to prepend leading zeros to ensure packed strings of
    fixed width. The minimum value for pad_to_nbits is 4, since a single hex
    digit is four bits. reverse can be used to reverse the array prior to
    packing.

    Examples:

    array2hexstring([1, 1, 1, 0], DataType["BINARY"], 4) = "0xe"

    array2hexstring([1, 1, 1, 0], DataType["BINARY"], 8) = "0x0e"

    array2hexstring([1, 1, 0, 1], DataType["BINARY"], 4, reverse=True) = "0xb"

    array2hexstring([1, 1, 1, 0], DataType["BINARY"], 8, reverse=True) = "0x07"
    """
    if pad_to_nbits < 4:
        pad_to_nbits = 4
    # ensure input is a numpy array with float values
    if type(array) is not np.ndarray or array.dtype != np.float32:
        # try to convert to a float numpy array (container dtype is float)
        array = np.asarray(array, dtype=np.float32)
    # ensure one-dimensional array to pack
    assert array.ndim == 1, "The given array is not one-dimensional."
    if dtype == DataType["BIPOLAR"]:
        # convert bipolar values to binary
        array = (array + 1) / 2
        dtype = DataType["BINARY"]
    # reverse prior to packing, if desired
    if reverse:
        array = np.flip(array, -1)
    lineval = BitArray()
    bw = dtype.bitwidth()
    # special handling for fixed point: rescale, then pack as integers
    if isinstance(dtype, FixedPointType):
        sf = dtype.scale_factor()
        array = array / sf
        # replace dtype with signed integer equivalent
        dtype = DataType["INT" + str(bw)]
    for val in array:
        # ensure that this value is permitted by chosen dtype
        assert dtype.allowed(val), "This value is not permitted by chosen dtype."
        if dtype.is_integer():
            if dtype.signed():
                lineval.append(BitArray(int=int(val), length=bw))
            else:
                lineval.append(BitArray(uint=int(val), length=bw))
        else:
            lineval.append(BitArray(float=val, length=bw))
    if pad_to_nbits >= len(lineval):
        # extend to the desired output width (a minimum of 4 bits)
        lineval.prepend(BitArray(bin="0" * (pad_to_nbits - len(lineval))))
    else:
        raise Exception("Number of bits is greater than pad_to_nbits")
    # represent as hex
    return cast(str, prefix + lineval.hex)


def hexstring2npbytearray(hexstring: str, remove_prefix: str = "0x") -> np.ndarray:
    """Convert a hex string into a NumPy array of dtype uint8.

    Example:

    hexstring2npbytearray("0f01") = array([15,  1], dtype=uint8)
    """
    # remove prefix if found
    if hexstring.startswith(remove_prefix):
        lrp = len(remove_prefix)
        hexstring = hexstring[lrp:]
    # use Python's built-in bytearray
    return np.asarray(bytearray.fromhex(hexstring), dtype=np.uint8)


def npbytearray2hexstring(npbytearray: np.ndarray, prefix: str = "0x") -> str:
    """Convert a NumPy array of uint8 dtype into a hex string.

    Example:

    npbytearray2hexstring(array([15,  1], dtype=uint8)) = "0x0f01"
    """
    return prefix + binascii.hexlify(bytearray(npbytearray)).decode("utf-8")


def pack_innermost_dim_as_hex_string(
    ndarray: ArrayLike,
    dtype: BaseDataType,
    pad_to_nbits: int,
    reverse_inner: bool = False,
    prefix: str = "0x",
) -> np.ndarray:
    """Pack the innermost dimension of the given numpy ndarray into hex
    strings, as array2hexstring does for one row. Integer dtypes narrower than
    64 bits and fixed point dtypes up to 54 bits are packed for the whole array
    at once; other dtypes go through array2hexstring row by row.

    Examples:

    A = [[1, 1, 1, 0], [0, 1, 1, 0]]

    eA = ["0e", "06"]

    pack_innermost_dim_as_hex_string(A, DataType["BINARY"], 8) == eA

    B = [[[3, 3], [3, 3]], [[1, 3], [3, 1]]]

    eB = [[ "0f", "0f"], ["07", "0d"]]

    pack_innermost_dim_as_hex_string(B, DataType["UINT2"], 8) == eB
    """

    if type(ndarray) is not np.ndarray or ndarray.dtype not in [np.float32, np.float16]:
        # try to convert to a float numpy array (container dtype is float)
        ndarray = np.asarray(ndarray, dtype=np.float32)

    packed = _pack_innermost_dim_as_hex_string_vectorized(
        ndarray, dtype, pad_to_nbits, reverse_inner, prefix
    )
    if packed is not None:
        return packed

    def fun(x: np.ndarray) -> str:
        return array2hexstring(x, dtype, pad_to_nbits, reverse=reverse_inner, prefix=prefix)

    return np.apply_along_axis(fun, ndarray.ndim - 1, ndarray)


def _pack_innermost_dim_as_hex_string_vectorized(
    ndarray: NDArray[Any],
    dtype: BaseDataType,
    pad_to_nbits: int,
    reverse_inner: bool,
    prefix: str,
) -> NDArray[Any] | None:
    """Fast path of pack_innermost_dim_as_hex_string for integer dtypes narrower
    than 64 bits and fixed point dtypes up to 54 bits: packs the whole array at
    once with _pack_general instead of one BitArray per element, then cuts the
    hex digits of every line from a single hex string. Returns the same strings
    as array2hexstring. Returns None (use the per-element path) for float
    dtypes, 0-bit integer dtypes (nothing to pack), 64-bit integer dtypes
    (finnpy_to_int_array converts through int64, which cannot hold UINT64
    values from 2**63 up), fixed point dtypes wider
    than 54 bits (qonnx computes their bounds as (2**(w-1) - 1) * scale in
    float64, which rounds up to the first value that does not fit), empty
    arrays, a pad_to_nbits that is not an integer, values outside the dtype
    range (a float32 container rounds e.g. 2**32 - 1 up to 2**32, which
    array2hexstring rejects but masking would wrap to 0) and widths
    array2hexstring rejects (pad_to_nbits not a multiple of 4 or smaller than
    the packed bits), so these keep their errors."""
    if dtype.is_fixed_point():
        if dtype.bitwidth() > 54:
            return None
    elif not dtype.is_integer() or not 0 < dtype.bitwidth() < 64:
        return None
    if ndarray.ndim == 0 or ndarray.size == 0 or not isinstance(pad_to_nbits, (int, np.integer)):
        return None
    # a Python int, so the digit arithmetic below cannot wrap like a numpy unsigned
    pad_to_nbits = max(int(pad_to_nbits), 4)
    if pad_to_nbits % 4 != 0 or ndarray.shape[-1] * dtype.bitwidth() > pad_to_nbits:
        return None
    # the byte views in _pack_general need the innermost axis contiguous
    ndarray = np.ascontiguousarray(ndarray, dtype=np.float32)
    if dtype == DataType["BIPOLAR"]:
        # as array2hexstring does, in float32: values that round to +-1 pack as +-1
        ndarray = (ndarray + 1) / 2
        dtype = DataType["BINARY"]
    # a Python float compares exactly with the integer bounds; NaN fails
    if not (float(ndarray.min()) >= dtype.min() and float(ndarray.max()) <= dtype.max()):
        return None
    # one row of bytes per line, value 0 in the most significant bits
    packed = _pack_general(ndarray, dtype, reverse_inner, False)
    line_bytes = packed.shape[-1]
    hex_digits = packed.tobytes().hex()
    # the packed bits fit in pad_to_nbits, so a digit cut here is a leading 0
    n_digits = pad_to_nbits // 4
    width = 2 * line_bytes
    cut = max(width - n_digits, 0)
    lead = prefix + "0" * max(n_digits - width, 0)
    lines = [lead + hex_digits[i + cut : i + width] for i in range(0, len(hex_digits), width)]
    return np.array(lines).reshape(ndarray.shape[:-1])


def unpack_innermost_dim_from_hex_string(
    ndarray: np.ndarray,
    dtype: BaseDataType,
    out_shape: Sequence[int],
    packedBits: int,
    reverse_inner: bool = False,
) -> np.ndarray:
    """Convert a NumPy array of hex strings into a FINN NumPy array by unpacking
    the hex strings into the specified data type. out_shape can be specified
    such that any padding in the packing dimension is removed. If reverse_inner
    is set, the innermost unpacked dimension will be reversed."""

    if type(ndarray) is not np.ndarray:
        raise Exception(
            """unpack_innermost_dim_from_hex_string needs ndarray
        as input"""
        )
    if ndarray.dtype.kind not in {"U", "S"}:
        raise Exception(
            """unpack_innermost_dim_from_hex_string needs ndarray of
        hex strings as input"""
        )
    # convert ndarray into flattened list
    data = ndarray.flatten().tolist()
    targetBits = dtype.bitwidth()
    # calculate outer and inner dim shapes
    outer_dim_elems = 1
    for dim in range(len(out_shape) - 1):
        outer_dim_elems = outer_dim_elems * out_shape[dim]
    inner_dim_elems = out_shape[-1]

    array: list[list[Any]] = []
    if dtype.is_fixed_point():
        # convert fixed point as signed integer
        conv_dtype = DataType["INT" + str(targetBits)]
    else:
        conv_dtype = dtype
    for outer_elem in range(outer_dim_elems):
        ar_list: list[Any] = []
        ar_elem = data[0]
        data.pop(0)
        ar_elem = ar_elem.split("x")
        ar_elem_bin = bin(int(ar_elem[1], 16))[2:].zfill(packedBits)
        ar_elem_bin_list = [int(x) for x in ar_elem_bin]

        ar_elem_bin_list.reverse()
        for i in range(inner_dim_elems):
            upper_limit = (i + 1) * targetBits
            lower_limit = i * targetBits
            elem = ar_elem_bin_list[lower_limit:upper_limit]
            elem.reverse()
            elem_str = "".join(map(str, elem))
            if conv_dtype == DataType["FLOAT16"]:
                ar_list.append(np.float16(BitArray(bin=elem_str).float16))
            elif conv_dtype == DataType["FLOAT32"]:
                ar_list.append(BitArray(bin=elem_str).float)
            elif conv_dtype.is_integer():
                ar_list.append(int(elem_str, 2))
            else:
                raise Exception("Not implemented for conv_dtype " + conv_dtype.name)
        # reverse inner dimension back to "normal" positions
        if reverse_inner is False:
            ar_list.reverse()

        # interpret output values correctly

        # interpret values as bipolar
        if conv_dtype == DataType["BIPOLAR"]:
            ar_list = [2 * x - 1 for x in ar_list]
        # interpret values as signed values
        elif conv_dtype.signed() and conv_dtype.is_integer():
            mask = 2 ** (conv_dtype.bitwidth() - 1)
            ar_list = [-(x & mask) + (x & ~mask) for x in ar_list]

        array.append(ar_list)
    npy_dtype = np.float16 if conv_dtype == DataType["FLOAT16"] else np.float32
    result = np.asarray(array, dtype=npy_dtype).reshape(out_shape)
    if isinstance(dtype, FixedPointType):
        # convert signed integer to fixed point by applying scale
        result = result * dtype.scale_factor()
    return result


def numpy_to_hls_code(
    ndarray: ArrayLike,
    dtype: BaseDataType,
    hls_var_name: str,
    pack_innermost_dim: bool = True,
    no_decl: bool = False,
) -> str:
    """Return C++ code representation of a numpy ndarray with FINN DataType
    dtype, using hls_var_name as the resulting C++ variable name. If
    pack_innermost_dim is specified, the innermost dimension of the ndarray
    will be packed into a hex string using array2hexstring. If no_decl is
    set to True, no variable name and type will be generated as part of the
    emitted string.
    """
    hls_dtype = hls_datatype_str(dtype)
    if type(ndarray) is not np.ndarray or ndarray.dtype != np.float32:
        # try to convert to a float numpy array (container dtype is float)
        ndarray = np.asarray(ndarray, dtype=np.float32)
    if pack_innermost_dim:
        idimlen = ndarray.shape[-1]
        idimbits = idimlen * dtype.bitwidth()
        idimbits = roundup_to_integer_multiple(idimbits, 4)
        ndarray = pack_innermost_dim_as_hex_string(ndarray, dtype, idimbits)
        hls_dtype = "ap_uint<%d>" % idimbits
    ndims = ndarray.ndim
    # add type string and variable name
    # e.g. "const ap_uint<64>" "weightMem0"
    ret = "%s %s" % (hls_dtype, hls_var_name)
    # add dimensions
    for d in range(ndims):
        ret += "[%d]" % ndarray.shape[d]
    orig_printops = np.get_printoptions()
    np.set_printoptions(threshold=sys.maxsize)

    # define a function to convert a single element into a C++ init string
    # a single element can be a hex string if we are using packing
    def elem2str(x: Any) -> str:
        if type(x) is str or type(x) is np.str_:
            return '%s("%s", 16)' % (hls_dtype, x)
        elif type(x) is np.float32:
            if dtype.is_integer():
                return str(int(x))
            else:
                return str(x)
        else:
            raise Exception("Unsupported type for numpy_to_hls_code")

    strarr = np.array2string(ndarray, separator=", ", formatter={"all": elem2str})
    np.set_printoptions(**orig_printops)
    strarr = strarr.replace("[", "{").replace("]", "}")
    if no_decl:
        ret = strarr + ";"
    else:
        ret = ret + " = \n" + strarr + ";"
    return cast(str, ret)


def npy_to_rtlsim_input(
    input_file: str | np.ndarray,
    input_dtype: BaseDataType,
    pad_to_nbits: int,
    reverse_inner: bool = True,
) -> list[int]:
    """Convert the multidimensional NumPy array of integers (stored as floats)
    from input_file into a flattened sequence of Python arbitrary-precision
    integers, packing the innermost dimension. See
    finn.util.basic.pack_innermost_dim_as_hex_string() for more info on how the
    packing works. If reverse_inner is set, the innermost dimension will be
    reversed prior to packing."""
    pad_to_nbits = roundup_to_integer_multiple(pad_to_nbits, 4)
    if isinstance(input_file, np.ndarray):
        inp = input_file
    elif os.path.isfile(input_file):
        inp = np.load(input_file)
    else:
        raise Exception("input_file must be ndarray or filename for .npy")

    # Check for NaN/Inf before packing for rtlsim
    assert not np.isnan(inp).any(), "NaN values detected in rtlsim input"
    assert not np.isinf(inp).any(), "Inf values detected in rtlsim input"

    if (
        inp.shape[-1] == 1
        and input_dtype.is_integer()
        and input_dtype.get_canonical_name() != "BIPOLAR"
    ):
        mask = (1 << input_dtype.bitwidth()) - 1
        packed_ints = inp.flatten().astype(input_dtype.to_numpy_dt())
        packed_data = [int(x) & mask for x in packed_ints]
    else:
        packed_hex = pack_innermost_dim_as_hex_string(
            inp, input_dtype, pad_to_nbits, reverse_inner=reverse_inner
        )
        packed_data = [int(x[2:], 16) for x in packed_hex.flatten()]
    return packed_data


def rtlsim_output_to_npy(
    output: list[int],
    path: str | None,
    dtype: BaseDataType,
    shape: Sequence[int],
    packedBits: int,
    targetBits: int,
    reverse_inner: bool = True,
) -> np.ndarray:
    """Convert a flattened sequence of Python arbitrary-precision integers
    output into a NumPy array, saved as npy file at path. Each arbitrary-precision
    integer is assumed to be a packed array of targetBits-bit elements, which
    will be unpacked as the innermost dimension of the NumPy array. If path is
    not None it will also be saved as a npy file."""

    # TODO should have its own testbench?
    output_hex = np.asarray([hex(int(x)) for x in output])
    out_array = unpack_innermost_dim_from_hex_string(
        output_hex, dtype, shape, packedBits=packedBits, reverse_inner=reverse_inner
    )
    # make copy before saving the array
    out_array = out_array.copy()

    # Check for NaN/Inf after unpacking rtlsim output
    assert not np.isnan(out_array).any(), "NaN values detected in rtlsim output"
    assert not np.isinf(out_array).any(), "Inf values detected in rtlsim output"

    if path is not None:
        np.save(path, out_array)
    return out_array


def finnpy_to_packed_bytearray(
    ndarray: NDArray[Any],
    dtype: BaseDataType,
    reverse_inner: bool = False,
    reverse_endian: bool = False,
) -> NDArray[Any]:
    """Given a numpy ndarray with FINN DataType dtype, pack the innermost
    dimension and return the packed representation as an ndarray of uint8.
    The packed innermost dimension will be padded to the nearest multiple
    of 8 bits. The returned ndarray has the same number of dimensions as the
    input.

    Three packing paths are tried in order:
    * whole-byte dtypes in a matching native container -> byte views/flips only
    * 1-bit dtypes with no padding and both reverses -> direct np.packbits
    * everything else -> general bit-level packing

    Can return a non-contiguous ndarray. Use np.ascontiguousarray or np.copy to
    make it contiguous.
    """
    if isinstance(ndarray, np.ndarray) and ndarray.ndim >= 1:
        # fast path: whole-byte dtypes (int8/16/32/64, float16/32/64) whose
        # container already holds the packed bit pattern -> byte views/flips only
        packed = _pack_whole_byte_container(ndarray, dtype, reverse_inner, reverse_endian)
        if packed is not None:
            return packed
        # fast path: 1-bit dtype, no padding, both reverses -> direct packbits
        packed = _pack_bit_double_reverse(ndarray, dtype, reverse_inner, reverse_endian)
        if packed is not None:
            return packed
    # general path
    return _pack_general(ndarray, dtype, reverse_inner, reverse_endian)


def _pack_whole_byte_container(
    ndarray: NDArray[Any], dtype: BaseDataType, reverse_inner: bool, reverse_endian: bool
) -> NDArray[Any] | None:
    """Fast path for whole-byte dtypes whose container already holds the packed
    bit pattern (native ints, or matching-width floats). Packs with byte
    views/flips only, no bit-level work. Returns None if not applicable."""
    bitwidth = dtype.bitwidth()
    if bitwidth % 8 != 0:
        return None
    nbytes = bitwidth // 8
    arr_kind, arr_size = ndarray.dtype.kind, ndarray.dtype.itemsize
    if dtype.name.startswith("FLOAT"):
        if arr_kind != "f" or arr_size != nbytes:
            return None
    elif dtype.is_integer() and not dtype.is_fixed_point():
        if arr_kind not in ("i", "u") or arr_size != nbytes:
            return None
    else:
        return None
    packed = ndarray.view(np.uint8)
    if nbytes == 1:
        # one byte per value: both flips act on the same axis
        if reverse_inner != reverse_endian:
            packed = np.flip(packed, axis=-1)
        return packed
    n = ndarray.shape[-1]
    # split bytes into a (value, byte)
    packed = packed.reshape(*ndarray.shape[:-1], n, nbytes)
    if not reverse_endian:
        packed = packed[..., ::-1]  # big-endian within value
    if reverse_inner != reverse_endian:
        packed = packed[..., ::-1, :]  # reverse value order
    return packed.reshape(*ndarray.shape[:-1], n * nbytes)  # flatten back


def _pack_bit_double_reverse(
    ndarray: NDArray[Any], dtype: BaseDataType, reverse_inner: bool, reverse_endian: bool
) -> NDArray[Any] | None:
    """Fast path for 1-bit dtypes with both reverses set and no padding (bits a
    multiple of 8): packs directly with np.packbits. Returns None otherwise."""
    if dtype.bitwidth() != 1 or not (reverse_inner and reverse_endian):
        return None
    bits = dtype.bitwidth() * ndarray.shape[-1]
    if roundup_to_integer_multiple(bits, 8) != bits:
        return None
    in_as_int8 = ndarray.astype(np.int8)
    # bipolar -> binary if needed
    if dtype == DataType["BIPOLAR"]:
        in_as_int8 = (in_as_int8 + 1) // 2
    # reverse inner
    in_as_int8 = np.flip(in_as_int8, axis=-1)
    # pack with numpy
    packed_data = np.packbits(in_as_int8, axis=-1)
    # reverse endianness and return
    return np.flip(packed_data, axis=-1)


def _pack_general(
    ndarray: NDArray[Any], dtype: BaseDataType, reverse_inner: bool, reverse_endian: bool
) -> NDArray[Any]:
    """General fallback: convert to a float32 container, encode each value to its
    target_bits-wide bit pattern, then bit-pack. Handles any dtype/shape (incl.
    sub-byte widths and scalars) but is the slowest path."""
    if (not isinstance(ndarray, np.ndarray)) or ndarray.dtype != np.float32:
        # convert to a float numpy array
        ndarray = np.asarray(ndarray, dtype=np.float32)
    scalar_input = ndarray.ndim == 0
    if scalar_input:
        ndarray = ndarray.reshape(1)
    # convert FINN values to their unsigned target_bits-wide bit pattern
    int_array = finnpy_to_int_array(ndarray, dtype)
    # reverse inner dim prior to packing, if desired (value 0 -> most significant)
    if reverse_inner:
        int_array = np.flip(int_array, axis=-1)
    ret = int_array_to_packed_bytearray(int_array, dtype.bitwidth())
    if reverse_endian:
        # reverse the endianness of packing dimension
        ret = np.flip(ret, axis=-1)
    if scalar_input:
        ret = ret.reshape(-1)
    return ret


def finnpy_to_int_array(ndarray: NDArray[Any], dtype: BaseDataType) -> NDArray[Any]:
    """Encode a float32 container ndarray into an unsigned-integer ndarray whose
    values are the target_bits-wide bit pattern of each element. Container is the
    smallest uint that fits target_bits."""
    target_bits = dtype.bitwidth()
    # choose smallest unsigned container that fits target_bits
    if target_bits <= 8:
        target_dtype = np.uint8
    elif target_bits <= 16:
        target_dtype = np.uint16
    elif target_bits <= 32:
        target_dtype = np.uint32
    elif target_bits <= 64:
        target_dtype = np.uint64
    else:
        raise Exception("finnpy_to_int_array does not support target_bits > 64")

    if dtype.name.startswith("FLOAT"):
        # reinterpret the float bit pattern as an unsigned integer
        nbytes = target_bits // 8
        floats = ndarray.astype(">f%d" % nbytes)
        return floats.view(">u%d" % nbytes).astype(target_dtype)

    assert np.all(dtype.allowed(ndarray)), "This value is not permitted by chosen dtype."

    if dtype.name == "BIPOLAR":
        # bipolar {-1, +1} -> binary {0, 1}
        vals = (ndarray + 1) / 2
    elif isinstance(dtype, FixedPointType):
        # rescale to signed integer representation
        vals = ndarray / dtype.scale_factor()
    else:
        # integer-like (INT/UINT/BINARY/TERNARY)
        vals = ndarray
    ints = vals.astype(np.int64)

    # mask to target_bits, which yields two's-complement for negative values.
    mask = target_dtype((1 << target_bits) - 1)
    return ints.astype(target_dtype) & mask


def int_array_to_packed_bytearray(int_array: NDArray[Any], target_bits: int) -> NDArray[Any]:
    """Pack the innermost dimension of an unsigned-integer ndarray into uint8
    bytes, MSB-first with value 0 occupying the most significant bits and the
    word left-padded to the nearest multiple of 8 bits."""
    itemsize = int_array.dtype.itemsize
    # view each value as big-endian bytes, then expand to MSB-first bits
    be_bytes = int_array.astype(">u%d" % itemsize).view(np.uint8)
    be_bytes = be_bytes.reshape(*int_array.shape, itemsize)
    bits = np.unpackbits(be_bytes, axis=-1)
    # keep only the low target_bits of each value (still MSB-first within value)
    bits = bits[..., -target_bits:]
    # concatenate per-value bits into one word (value 0 -> most significant bits)
    n_values = int_array.shape[-1]
    total_bits = n_values * target_bits
    word_bits = bits.reshape(*int_array.shape[:-1], total_bits)
    # left-pad the word to a whole number of bytes before packing
    bits_padded = roundup_to_integer_multiple(total_bits, 8)
    pad = bits_padded - total_bits
    if pad:
        padding = np.zeros((*word_bits.shape[:-1], pad), dtype=np.uint8)
        word_bits = np.concatenate([padding, word_bits], axis=-1)
    return np.packbits(word_bits, axis=-1)


def packed_bytearray_to_finnpy(
    packed_bytearray: NDArray[Any],
    dtype: BaseDataType,
    output_shape: Sequence[int],
    reverse_inner: bool = False,
    reverse_endian: bool = False,
) -> NDArray[Any]:
    """
    Given a packed numpy uint8 ndarray, unpack it into a FINN array of
    given DataType.

    output_shape must be specified to remove padding from the
    packed dimension
    """

    if (not issubclass(type(packed_bytearray), np.ndarray)) or packed_bytearray.dtype != np.uint8:
        raise Exception("packed_bytearray_to_finnpy needs NumPy uint8 arrays")
    if packed_bytearray.ndim == 0:
        raise Exception("packed_bytearray_to_finnpy expects at least 1D ndarray")

    # The fast path views the bytes as dtype.to_numpy_dt(), which only works if that
    # numpy type has exactly the packed width: not for types mapped to float32, such
    # as fixed point (#1773)
    if (
        (dtype.bitwidth() in [8, 16])
        and dtype.to_numpy_dt().itemsize * 8 == dtype.bitwidth()
        and (reverse_inner and reverse_endian)
    ):
        # Fast mode from the previous implemenation
        data_unpacked = packed_bytearray_to_finnpy_fast(packed_bytearray, dtype, output_shape)
    elif dtype.name == "BIPOLAR":
        data_prepared = prepare_values(
            packed_bytearray, dtype, output_shape, reverse_inner, reverse_endian
        )
        data_unpacked = data_prepared_to_finnpy_bipolar(data_prepared)
    elif dtype.name == "TERNARY":
        data_prepared = prepare_values(
            packed_bytearray, dtype, output_shape, reverse_inner, reverse_endian
        )
        data_unpacked = data_prepared_to_finnpy_ternary(data_prepared)
    elif isinstance(dtype, FixedPointType):  # FIXED<...>
        data_prepared = prepare_values(
            packed_bytearray, dtype, output_shape, reverse_inner, reverse_endian
        )
        data_unpacked = data_prepared_to_finnpy_fixed(data_prepared, dtype)
    elif dtype.name.startswith("FLOAT"):
        data_unpacked = packed_bytearray_to_finnpy_float(
            packed_bytearray, dtype, reverse_inner, reverse_endian
        )
    else:
        data_prepared = prepare_values(
            packed_bytearray, dtype, output_shape, reverse_inner, reverse_endian
        )
        data_unpacked = data_prepared_to_finnpy_int(data_prepared, dtype)

    return data_unpacked


def prepare_values(
    packed_bytearray: NDArray[Any],
    dtype: BaseDataType,
    output_shape: Sequence[int],
    reverse_inner: bool,
    reverse_endian: bool,
) -> NDArray[Any]:
    target_bits = dtype.bitwidth()

    if reverse_endian:
        packed_bytearray = np.flip(packed_bytearray, axis=-1)

    unpacked_array = np.unpackbits(
        packed_bytearray, axis=-1
    )  # Convert data to array filled with bits

    # Split data, last dimesion corrisponds to one value (e.g. one datum of type UINT13)
    used_bits = target_bits * output_shape[-1]
    unpacked_array = unpacked_array[..., -used_bits:]
    unpacked_array = unpacked_array.reshape(
        *unpacked_array.shape[:-1], used_bits // target_bits, -1
    )

    if target_bits <= 8:
        target_dtype = np.uint8
    elif target_bits <= 16:
        target_dtype = np.uint16
    elif target_bits <= 32:
        target_dtype = np.uint32
    else:
        target_dtype = np.uint64

    # Pad numpy array with zeros for conversion to uint numpy datatype
    data_type_bits = np.dtype(target_dtype).itemsize * 8
    padded_arr = np.zeros((unpacked_array.shape[:-1] + (data_type_bits,)), dtype=np.uint8)
    padded_arr[..., -target_bits:] = unpacked_array
    int_packed_array = np.packbits(padded_arr, axis=-1, bitorder="big")  # Create byte array
    int_packed_array = int_packed_array.astype(target_dtype)

    if target_bits <= 8:
        shifts = np.array([0], dtype=np.uint32)
    elif target_bits <= 16:
        shifts = np.array([8, 0], dtype=np.uint32)
    elif target_bits <= 32:
        shifts = np.array([24, 16, 8, 0], dtype=np.uint32)
    elif target_bits <= 64:
        shifts = np.array([56, 48, 40, 32, 24, 16, 8, 0], dtype=np.uint32)
    else:
        raise Exception("prepare_values does not allows target_bits > 64")

    # Convert byte elements to uint numpy datatype element
    int_packed_array = np.sum(int_packed_array << shifts, axis=-1, dtype=target_dtype)

    if reverse_inner:
        int_packed_array = np.flip(int_packed_array, -1)

    return int_packed_array


def unsiged_array_to_signed(data_array: NDArray[Any], bitsize: int) -> NDArray[Any]:
    # Convert uint to int (do the sign extension)
    data_type_bits = np.dtype(data_array.dtype).itemsize * 8
    shift_sign_value = (2 ** (data_type_bits - bitsize) - 1) << bitsize
    data_array = np.where(
        (data_array & (1 << (bitsize - 1))) > 0, data_array + shift_sign_value, data_array
    )
    if data_type_bits == 8:
        target_dtype = np.int8
    elif data_type_bits == 16:
        target_dtype = np.int16
    elif data_type_bits == 32:
        target_dtype = np.int32
    else:
        target_dtype = np.int64
    return data_array.astype(target_dtype)


def packed_bytearray_to_finnpy_fast(
    packed_bytearray: NDArray[Any], dtype: BaseDataType, output_shape: Sequence[int]
) -> NDArray[Any]:
    as_np_type = packed_bytearray.view(dtype.to_numpy_dt())
    return as_np_type.reshape(output_shape).astype(np.float32)


def data_prepared_to_finnpy_bipolar(data_prepared: NDArray[Any]) -> NDArray[Any]:
    data_prepared_converted = data_prepared.astype(np.int32)
    data_prepared_bipolar = data_prepared_converted * 2 - 1
    return data_prepared_bipolar.astype(np.float32)


def data_prepared_to_finnpy_ternary(data_prepared: NDArray[Any]) -> NDArray[Any]:
    data_prepared_converted = data_prepared.astype(np.int32)
    data_prepared = np.where(data_prepared_converted == 3, -1, data_prepared_converted)
    return data_prepared.astype(np.float32)


def data_prepared_to_finnpy_fixed(
    data_prepared: NDArray[Any], dtype: FixedPointType
) -> NDArray[Any]:
    int_bits = dtype.int_bits()
    frac_bits = dtype.frac_bits()
    # Mask data
    frac_array = data_prepared & 2**frac_bits - 1
    int_array = data_prepared >> frac_bits

    int_array = unsiged_array_to_signed(int_array, int_bits)
    int_array_converted = int_array.astype(np.float32)
    combined_array = int_array_converted + (
        frac_array * 1 / (2**frac_bits)
    )  # float32 is converted to float64
    combined_array = combined_array.astype(np.float32)
    return combined_array


def data_prepared_to_finnpy_int(data_prepared: NDArray[Any], dtype: BaseDataType) -> NDArray[Any]:
    target_bits = dtype.bitwidth()
    signed = True if dtype.name.startswith("INT") or dtype.name == "BIPOLAR" else False
    if signed:
        unpacked_data = unsiged_array_to_signed(data_prepared, target_bits)
        return unpacked_data.astype(np.float32)
    else:
        return data_prepared.astype(np.float32)


def packed_bytearray_to_finnpy_float(
    packed_bytearray: NDArray[Any],
    dtype: BaseDataType,
    reverse_inner: bool = False,
    reverse_endian: bool = False,
) -> NDArray[Any]:
    target_bits = dtype.bitwidth()
    if reverse_endian:
        packed_bytearray = np.ascontiguousarray(np.flip(packed_bytearray, axis=-1))
    unpacked_float = packed_bytearray.view(f">f{target_bits//8}")
    unpacked_float = unpacked_float.astype(np.float32)
    if reverse_inner:
        unpacked_float = np.flip(unpacked_float, -1)
    return unpacked_float


def weight_stream_to_memory_image(beats: np.ndarray, w_dtype: BaseDataType) -> np.ndarray:
    """Pack weight beats of shape (beats, lanes), in stream order, into a flat
    uint8 memory image, the lowest-addressed byte first. Lane k occupies bits
    k*W +: W of its beat, where W is the bit width of w_dtype. Each beat is
    zero-padded to whole bytes and stored least significant byte first; the
    beats keep their order. Packs through hex strings, so values of any integer
    width (e.g. UINT64 above the int64 range) keep their bits."""
    width = roundup_to_integer_multiple(beats.shape[1] * w_dtype.bitwidth(), 8)
    lines = pack_innermost_dim_as_hex_string(beats, w_dtype, width, reverse_inner=True, prefix="0x")
    return np.asarray(
        [hexstring2npbytearray(line)[::-1] for line in lines], dtype=np.uint8
    ).reshape(-1)


def to_external_tensor(init: np.ndarray, w_dtype: BaseDataType) -> np.ndarray:
    """Return an appropriately formatted and packed numpy byte array for given
    external parameter tensor."""

    weight_width = init.shape[1] * w_dtype.bitwidth()
    weight_width_padded = roundup_to_integer_multiple(weight_width, 4)
    hex_init = pack_innermost_dim_as_hex_string(init, w_dtype, weight_width_padded, prefix="0x")
    # concatenate once: appending line by line copies the whole image per line
    lines = [hexstring2npbytearray(line, remove_prefix="0x")[::-1] for line in hex_init]
    return np.concatenate([np.array([], dtype=np.uint8), *lines])

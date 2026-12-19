# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""PWPolyF's coefficients come from the kernel library (rtl/nonlin/pwpoly_coeffs.py);
the constants FINN keeps for import time must agree with it."""
import pytest

import numpy as np

from finn.custom_op.general import pwpolyfunction
from finn.util import finnlib

pytestmark = pytest.mark.util


@pytest.fixture(scope="module")
def library():
    return finnlib.load_module("nonlin/pwpoly_coeffs.py")


def test_constants_agree_with_the_library(library):
    for name in ("NUM_OCTAVES", "EXP_BIAS", "EXP_BASE", "EXP_CLAMP", "SUPPORTED_FUNCS"):
        assert getattr(pwpolyfunction, name) == getattr(library, name), name
    assert pwpolyfunction.CLAMP_CFG == library.CLAMP_CFG


@pytest.mark.parametrize("func", pwpolyfunction.SUPPORTED_FUNCS)
@pytest.mark.parametrize("K, degree", [(3, 2), (2, 3), (4, 1)])
def test_coefficients_are_the_librarys(library, func, K, degree):
    table = pwpolyfunction._fit_coefficients(func, K, degree=degree)
    assert table.dtype == np.float32
    assert table.shape == (1 + 2 * pwpolyfunction.NUM_OCTAVES * 2**K, degree + 1)
    assert np.array_equal(table, np.array(library.coefficients(func, K, degree, 1000)))


def test_the_torch_module_computes_with_the_hardwares_coefficients():
    torch_hw_modules = pytest.importorskip("finn.util.torch_hw_modules")
    module = torch_hw_modules.PWPolyFActivation("gelu", K=3, degree=2)
    assert np.array_equal(
        module.coeffs.numpy(), pwpolyfunction._fit_coefficients("gelu", 3, degree=2)
    )

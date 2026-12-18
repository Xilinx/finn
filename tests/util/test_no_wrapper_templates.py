# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Every RTL backend writes its wrapper with the wrapper utility around a top of
the kernel library: no wrapper template is left in FINN's tree, and no source,
test or packaging file names one."""
import pytest

import os

pytestmark = pytest.mark.util

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

#: the wrapper templates the RTL backends filled before the wrapper utility
TEMPLATES = (
    "address_config_wrapper.v",
    "axilite_stream_template.v",
    "crop_template.v",
    "dotprod_core_template.sv",
    "dotprod_template.v",
    "dwc_template.v",
    "dynamic_load_wrapper_template.v",
    "eltwise_template.v",
    "fetch_weights_wrapper.v",
    "fifo_template.v",
    "inner_shuffle_core_template.sv",
    "inner_shuffle_template.v",
    "lastmarker_template.v",
    "layernorm_wrapper_template.v",
    "loop_control_wrapper.v",
    "memstream_wrapper_template.v",
    "pad_template.v",
    "passthru_template.v",
    "pwpolyf_template_wrapper.v",
    "requant_wrapper_decoupled_template.v",
    "requant_wrapper_template.sv",
    "requant_wrapper_template.v",
    "requantf_wrapper_decoupled_template.v",
    "requantf_wrapper_template.sv",
    "requantf_wrapper_template.v",
    "softmax_wrapper_template.v",
    "stream_tap_wrapper_template.v",
    "thresholding_template_wrapper.v",
    "where_core_template.sv",
    "where_template.v",
)

#: the trees and files searched, relative to the repository root
SEARCHED = ("finn-rtllib", "src", "tests", "MANIFEST.in", "pyproject.toml")


def _files():
    for top in SEARCHED:
        path = os.path.join(ROOT, top)
        if os.path.isfile(path):
            yield path
        for dirpath, dirnames, filenames in os.walk(path):
            # not the metadata of an installed checkout, nor byte code
            dirnames[:] = sorted(
                d for d in dirnames if not d.endswith(".egg-info") and d != "__pycache__"
            )
            for name in sorted(filenames):
                yield os.path.join(dirpath, name)


def test_no_wrapper_template_remains():
    found = [os.path.relpath(f, ROOT) for f in _files() if os.path.basename(f) in TEMPLATES]
    assert found == []


def test_nothing_names_a_wrapper_template():
    this = os.path.abspath(__file__)
    hits = []
    for path in _files():
        if path == this or not path.endswith((".py", ".in", ".toml", ".txt", ".tcl", ".sh")):
            continue
        with open(path, encoding="utf-8") as f:
            for number, line in enumerate(f, start=1):
                hits += [
                    "%s:%d: %s" % (os.path.relpath(path, ROOT), number, name)
                    for name in TEMPLATES
                    if name in line
                ]
    assert hits == []

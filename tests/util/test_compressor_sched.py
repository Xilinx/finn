# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""The compressor schedules of finn.util.compressor_sched against FinnLib's
reference, and the round trip through the schedule cache."""

import pytest

import hashlib
import os

from finn.util import finnlib
from finn.util.basic import make_build_dir, robust_rmtree

cs = finnlib.load_module("arith/compressor_sched.py")

NS = list(range(1, 33)) + [48, 64, 100]
WS = list(range(1, 11)) + [16]

#: Digests of the schedules of FinnLib's rtl/arith/compressor_sched.py
#: (compressor.pyref, cec17906) over NS x WS, per family and signedness.
REFERENCE = {
    ("7series", False): "312a425a6f687cca46d3a24742337a73a0db3e04c5895628ca8fbe7ef101be7e",
    ("7series", True): "f7b22adb8df18783d332862d26d4edaf23d4044853573b9a1849dec47c0ed152",
    ("versal", False): "96c8342e5f09c186ae857673f35730d759a43b206ca6e8a24ff745b654c8fa67",
    ("versal", True): "66897cc33fb8fcb12e22d127e2f2b613b777d2dd70f6ba33e48e03dd36ca4976",
    ("ultrascale", False): "e1652dae9efc16ba55d977933a70c13c6e2cbb7290522f23f4c86a2e194488c0",
    ("ultrascale", True): "24cdaf81f1d380af99365a47c9b7aa8190024739ac8a14e6ce1f25457f63ef1d",
}


@pytest.mark.util
@pytest.mark.parametrize("key", REFERENCE, ids=[f"{f}-{'s' if s else 'u'}" for f, s in REFERENCE])
def test_compressor_schedules_match_finnlib(key: tuple[str, bool]) -> None:
    family, signed = key
    h = hashlib.sha256()
    for n in NS:
        for w in WS:
            s = cs.schedule_add(family, n, w, signed)
            h.update(repr((n, w, s.words, s.sig_pool_size, s.stages)).encode())
    assert h.hexdigest() == REFERENCE[key]


@pytest.mark.util
def test_compressor_cache_round_trip() -> None:
    """write_cache and read_cache restore every schedule, including the
    negative tag words and schedules spanning several lines; the files are
    the index and one schedule file per key, the first of equal keys
    winning."""
    keys = [
        (f, n, w, s)
        for f in cs.FAMILIES
        for n, w in ((1, 1), (2, 3), (7, 5), (16, 4), (64, 9))
        for s in (False, True)
    ]
    schedules = [cs.schedule_add(*k) for k in keys]
    assert any(s.len > 128 for s in schedules), "no schedule spans several lines"
    build_dir = make_build_dir("test_compressor_cache_")
    try:
        index = os.path.join(build_dir, "add_multi.idx")
        files = cs.write_cache(index, schedules + schedules[:3])
        assert [str(f) for f in files] == [str(f) for f in cs.cache_files(index)]
        assert len(files) == 1 + len(keys)
        assert sorted(os.listdir(build_dir)) == sorted(os.path.basename(f) for f in files)
        cache = cs.read_cache(index)
        assert set(cache) == set(keys)
        for s in schedules:
            assert cache[s.key] == s, s.key
        # fields separated by single spaces, no negative integers in the index
        with open(index) as f:
            lines = f.read().split("\n")
        assert lines[0] == "CSW128 1" and "\t" not in "".join(lines)
        assert all(not field.startswith("-") for line in lines for field in line.split(" "))
    finally:
        robust_rmtree(build_dir)

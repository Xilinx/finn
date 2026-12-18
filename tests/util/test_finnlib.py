# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The kernel library's sources and scripts, through finn.util.finnlib, on a small
library tree of the same layout."""
import pytest

import os
import sys
import textwrap
from collections.abc import Iterator
from pathlib import Path

from finn import resources
from finn.util import finnlib

pytestmark = pytest.mark.util

# A reader as the library's: it lists paths below its own root.
READER = textwrap.dedent(
    """
    from dataclasses import dataclass
    from pathlib import Path

    ROOT = Path(__file__).resolve().parent

    @dataclass(frozen=True)
    class Source:
        path: Path
        kind: str

    def sources(module):
        group = ROOT / module.split("/")[0]
        return [Source(group / "dep.sv", "sv"), Source(group / "top.xdc", "xdc"),
                Source(ROOT / (module + ".sv"), "sv")]
    """
)


def _library(root: Path, sched: str = "VALUE = 1\n") -> Path:
    (root / "rtl" / "arith").mkdir(parents=True)
    (root / "rtl" / "abc_reader.py").write_text(READER)
    (root / "rtl" / "arith" / "finnlib_test_sched.py").write_text(sched)
    (root / "rtl" / "arith" / "finnlib_test_producer.py").write_text(
        "import finnlib_test_sched as sched\n"
    )
    (root / "rtl" / "linalg").mkdir()
    (root / "rtl" / "linalg" / "finnlib_test_other.py").write_text("VALUE = 0\n")
    return root


@pytest.fixture
def scripts(monkeypatch) -> Iterator[None]:
    monkeypatch.setattr(finnlib, "_scripts", {})
    yield
    for name in ("finnlib_test_sched", "finnlib_test_producer", "finnlib_test_other"):
        sys.modules.pop(name, None)


def test_a_kernels_sources_come_from_the_reader_of_the_current_root(tmp_path, monkeypatch):
    for copy in ("a", "b"):
        root = _library(tmp_path / copy)
        monkeypatch.setenv("FINN_RESOURCES_FINNLIB", str(root))
        rtl = os.path.realpath(root / "rtl")
        assert finnlib.rtl_root() == rtl
        assert finnlib.rtl_files("shape/crop_axi") == [
            os.path.join(rtl, "shape", "dep.sv"),
            os.path.join(rtl, "shape", "crop_axi.sv"),
        ]
        assert ("%s/shape/top.xdc" % rtl, "xdc") in finnlib.sources("shape/crop_axi")


def test_the_hls_directory_is_the_one_of_the_current_root(tmp_path, monkeypatch):
    root = _library(tmp_path / "a")
    monkeypatch.setenv("FINN_RESOURCES_FINNLIB", str(root))
    with pytest.raises(resources.ResourceError, match="does not exist") as missing:
        finnlib.hls_dir()
    assert missing.value.code == "resource-file-missing"
    (root / "hls" / "shape").mkdir(parents=True)
    (root / "hls" / "shape" / "pad.hpp").write_text("")
    assert finnlib.hls_dir() == os.path.join(os.path.realpath(root), "hls")
    assert os.path.isfile(os.path.join(finnlib.hls_dir(), "shape", "pad.hpp"))


def test_scripts_import_their_siblings_once(tmp_path, monkeypatch, scripts):
    monkeypatch.setenv("FINN_RESOURCES_FINNLIB", str(_library(tmp_path / "a")))
    producer = finnlib.load_module("arith/finnlib_test_producer.py")
    assert producer.sched is finnlib.load_module("arith/finnlib_test_sched.py")
    assert producer is finnlib.load_module("arith/finnlib_test_producer.py")
    other = finnlib.load_module("linalg/finnlib_test_other.py")
    # another copy of the same library: the same scripts, each in its own directory
    monkeypatch.setenv("FINN_RESOURCES_FINNLIB", str(_library(tmp_path / "b")))
    assert finnlib.load_module("arith/finnlib_test_producer.py") is producer
    assert finnlib.load_module("linalg/finnlib_test_other.py") is other
    # a different script of the same name is refused
    monkeypatch.setenv("FINN_RESOURCES_FINNLIB", str(_library(tmp_path / "c", "VALUE = 2\n")))
    with pytest.raises(ImportError):
        finnlib.load_module("arith/finnlib_test_sched.py")


def test_another_copy_with_a_different_sibling_is_refused(tmp_path, monkeypatch, scripts):
    monkeypatch.setenv("FINN_RESOURCES_FINNLIB", str(_library(tmp_path / "a")))
    producer = finnlib.load_module("arith/finnlib_test_producer.py")
    assert producer.sched.VALUE == 1
    # the producer is the same file, the scheduler it imported is not
    monkeypatch.setenv("FINN_RESOURCES_FINNLIB", str(_library(tmp_path / "b", "VALUE = 2\n")))
    with pytest.raises(ImportError):
        finnlib.load_module("arith/finnlib_test_producer.py")
    # nor is a copy compared with files changed in place since they were imported
    monkeypatch.setenv("FINN_RESOURCES_FINNLIB", str(tmp_path / "a"))
    (tmp_path / "a" / "rtl" / "arith" / "finnlib_test_sched.py").write_text("VALUE = 3\n")
    monkeypatch.setenv("FINN_RESOURCES_FINNLIB", str(_library(tmp_path / "c", "VALUE = 3\n")))
    with pytest.raises(ImportError):
        finnlib.load_module("arith/finnlib_test_producer.py")


def test_a_reader_that_fails_to_import_is_not_kept(tmp_path, monkeypatch):
    root = _library(tmp_path / "a")
    (root / "rtl" / "abc_reader.py").write_text("raise RuntimeError('broken reader')\n")
    monkeypatch.setenv("FINN_RESOURCES_FINNLIB", str(root))
    names = set(sys.modules)
    for _ in range(2):
        with pytest.raises(RuntimeError):
            finnlib.rtl_files("shape/crop_axi")
    assert set(sys.modules) == names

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
        # several kernels: each file once, where it is first listed
        assert finnlib.rtl_files("shape/crop_axi", "shape/pad") == [
            os.path.join(rtl, "shape", "dep.sv"),
            os.path.join(rtl, "shape", "crop_axi.sv"),
            os.path.join(rtl, "shape", "pad.sv"),
        ]
        assert finnlib.xdc_files("shape/crop_axi", "shape/pad") == [
            os.path.join(rtl, "shape", "top.xdc")
        ]
        assert finnlib.vhdl_files("shape/crop_axi") == []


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


def test_importing_finn_reads_no_library_script(tmp_path):
    import subprocess  # noqa: PLC0415

    # the modules of FINN that use the library's scripts, imported without a library
    code = (
        "import sys\n"
        "import finn.custom_op.fpgadataflow.rtl.dotprod_rtl\n"
        "import finn.transformation.fpgadataflow.compressor_cache\n"
        "import finn.transformation.fpgadataflow.fifo_sizing.tree_models.dotprod\n"
        "print(sorted({'compressor_dotp', 'compressor_sched'} & set(sys.modules)))\n"
    )
    env = {**os.environ, "FINN_RESOURCES_FINNLIB": str(tmp_path / "no library")}
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert (result.returncode, result.stdout.strip()) == (0, "[]"), result.stderr[-2000:]


def test_a_library_script_says_why_the_library_cannot_be_read_when_first_used(tmp_path):
    import subprocess  # noqa: PLC0415

    # FINN imported without a library; the script's first use names the library's override
    code = (
        "from finn import resources\n"
        "from finn.transformation.fpgadataflow import compressor_cache\n"
        "try:\n"
        "    compressor_cache.compressor_sched.schedule_add\n"
        "except resources.ResourceError as e:\n"
        "    print('FINN_RESOURCES_FINNLIB' in str(e))\n"
    )
    env = {**os.environ, "FINN_RESOURCES_FINNLIB": str(tmp_path / "no library")}
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert (result.returncode, result.stdout.strip()) == (0, "True"), result.stderr[-2000:]


def test_a_script_the_library_lacks_names_the_library_and_its_override(tmp_path, monkeypatch):
    # the library's RTL root is there, the directory of its scripts is not
    (tmp_path / "a" / "rtl").mkdir(parents=True)
    monkeypatch.setenv("FINN_RESOURCES_FINNLIB", str(tmp_path / "a"))
    with pytest.raises((resources.ResourceError, OSError)) as raised:
        finnlib.load_module("arith/finnlib_test_sched.py")
    assert isinstance(raised.value, resources.ResourceError), repr(raised.value)
    assert isinstance(raised.value.__cause__, FileNotFoundError)
    root = os.path.realpath(tmp_path / "a" / "rtl")
    for named in (root, "arith/finnlib_test_sched.py", "FINN_RESOURCES_FINNLIB"):
        assert named in str(raised.value)

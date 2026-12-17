# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The kernel library (resource ``finnlib``): where a kernel's sources are.

The library describes each RTL module by an ``.abc`` build configuration beside its
sources (``rtl/<group>/<module>.abc``), which imports the modules it needs. Its own
reader, ``rtl/abc_reader.py``, follows those imports; this module asks it, so that
FINN never builds a library path by hand::

    from finn.util import finnlib

    finnlib.rtl_files("shape/crop_axi")    # the sources of a kernel, dependencies first

A kernel is named as the library names it, ``<group>/<module>`` below ``rtl/``.
"""
import importlib.util
import os
import sys
from types import ModuleType
from typing import Literal, cast

from finn import resources

#: How the library reads a source: SystemVerilog, VHDL-2019 or a constraint file.
SourceKind = Literal["sv", "vhdl2019", "xdc"]


def rtl_root() -> str:
    """The library's RTL root, ``rtl/`` of the ``finnlib`` resource."""
    return resources.join("finnlib", "rtl")


def load_module(relpath: str) -> ModuleType:
    """Import a Python script of the library by its path below ``rtl/``.

    The library's scripts are not a package; they import their siblings by bare
    name (``import compressor_sched``). A script is imported under its own bare
    name with its directory searched first, so a script and the siblings it imports
    are each loaded once per process. A script loaded before from another copy of
    the library (another root) is that module again if its file is the same, byte
    for byte; a different module of the same name refuses the import.
    """
    path = os.path.realpath(os.path.join(rtl_root(), relpath))
    name = os.path.splitext(os.path.basename(path))[0]
    loaded = sys.modules.get(name)
    if loaded is not None:
        origin = os.path.realpath(getattr(loaded, "__file__", None) or "")
        if origin != path and not _same_file(origin, path):
            raise ImportError(f"Module {name} ({origin}) is not the kernel library's {path}")
        return loaded
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path} from the kernel library")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    sys.path.insert(0, os.path.dirname(path))
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    finally:
        sys.path.remove(os.path.dirname(path))
    return module


def _same_file(a: str, b: str) -> bool:
    if not os.path.isfile(a):
        return False
    with open(a, "rb") as fa, open(b, "rb") as fb:
        return fa.read() == fb.read()


# The reader of each library root, by its path: it lists paths below its own root.
_readers: dict[str, ModuleType] = {}


def _reader() -> ModuleType:
    """The library's reader, ``rtl/abc_reader.py``, loaded once per root under a
    private name (it imports nothing of the library's own)."""
    path = os.path.realpath(os.path.join(rtl_root(), "abc_reader.py"))
    reader = _readers.get(path)
    if reader is None:
        spec = importlib.util.spec_from_file_location(
            "_finnlib_abc_reader_%d" % len(_readers), path
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load {path} from the kernel library")
        reader = importlib.util.module_from_spec(spec)
        # registered while it runs: its dataclasses look their module up by name
        sys.modules[spec.name] = reader
        spec.loader.exec_module(reader)
        _readers[path] = reader
    return reader


def sources(kernel: str) -> list[tuple[str, SourceKind]]:
    """The sources of a kernel and how each is read, dependencies first, as the
    library's reader lists them. Paths are absolute, below the current root."""
    return [(str(s.path), cast(SourceKind, s.kind)) for s in _reader().sources(kernel)]


def rtl_files(kernel: str) -> list[str]:
    """The HDL sources of a kernel (SystemVerilog and VHDL), dependencies first;
    without its constraint files, which a caller adds where it needs them."""
    return [path for path, kind in sources(kernel) if kind != "xdc"]

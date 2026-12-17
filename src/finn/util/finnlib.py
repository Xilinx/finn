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
from collections.abc import Iterable
from types import ModuleType
from typing import Literal, cast

from finn import resources

#: How the library reads a source: SystemVerilog, VHDL-2019 or a constraint file.
SourceKind = Literal["sv", "vhdl2019", "xdc"]


def rtl_root() -> str:
    """The library's RTL root, ``rtl/`` of the ``finnlib`` resource."""
    return resources.join("finnlib", "rtl")


def hls_dir() -> str:
    """The library's HLS sources, ``hls/`` of the ``finnlib`` resource: the
    directory FINN's HLS code includes them from."""
    return resources.join("finnlib", "hls")


# The library's scripts loaded so far, by bare name: each file's path below ``rtl/`` and
# its contents when imported, so that a copy of the library at another root can be compared.
_scripts: dict[str, tuple[str, bytes]] = {}


def load_module(relpath: str) -> ModuleType:
    """Import a Python script of the library by its path below ``rtl/``.

    The library's scripts are not a package; they import their siblings by bare
    name (``import compressor_sched``). A script is imported under its own bare
    name with its directory searched first, so a script and the siblings it imports
    are each loaded once per process. Asked for from another copy of the library
    (another root), the script loaded before is returned only if every script of
    the library loaded so far is, byte for byte, the file at its path below the new
    root as it was when imported; otherwise the import is refused, as is a module of
    the same name from elsewhere. A script that cannot be read below the root raises
    the library lookup's ``ResourceError``, which names the library's override.
    """
    root = os.path.realpath(rtl_root())
    path = os.path.realpath(os.path.join(root, relpath))
    directory = os.path.dirname(path)
    name = os.path.splitext(os.path.basename(path))[0]
    loaded = sys.modules.get(name)
    if loaded is not None:
        origin = os.path.realpath(getattr(loaded, "__file__", None) or "")
        if name not in _scripts:
            raise ImportError(f"Module {name} ({origin}) is not the kernel library's {path}")
        if origin != path:
            stale = [
                below
                for below, text in _scripts.values()
                if _read(os.path.join(root, below)) != text
            ]
            if stale:
                raise ImportError(
                    f"The kernel library at {root} differs from the one its scripts were "
                    f"loaded from in {', '.join(sorted(stale))}"
                )
        return loaded
    try:
        with open(path, "rb"):
            pass
    except OSError as e:
        override = resources.declarations()["finnlib"].env
        raise resources.ResourceError(
            "resource-file-unreadable",
            f"Cannot read the kernel library's script {relpath} below {root} "
            f"({e.strerror}); set {override}=DIR to use a library that has it",
        ) from e
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path} from the kernel library")
    module = importlib.util.module_from_spec(spec)
    before = set(sys.modules)
    sys.modules[name] = module
    sys.path.insert(0, directory)
    try:
        spec.loader.exec_module(module)
    except BaseException:
        for added in set(sys.modules) - before:
            del sys.modules[added]
        raise
    finally:
        sys.path.remove(directory)
    # the script and the siblings it imported, as their files were
    for added in set(sys.modules) - before:
        origin = os.path.realpath(getattr(sys.modules[added], "__file__", None) or "")
        if os.path.dirname(origin) == directory:
            text = _read(origin)
            if text is not None:
                _scripts[added] = (os.path.relpath(origin, root), text)
    return module


def _read(path: str) -> bytes | None:
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError:
        return None


def lazy_module(relpath: str) -> ModuleType:
    """A script of the library (``load_module``) that is imported when first used.

    A FINN module that uses a script of the library binds it with this at import,
    so that importing FINN neither needs nor fetches the library. The first
    attribute looked up imports the script, and raises the error of the library's
    lookup or of ``load_module`` where the library cannot be read or the script is
    refused."""
    return cast(ModuleType, _LazyModule(relpath))


class _LazyModule:
    def __init__(self, relpath: str) -> None:
        self._relpath = relpath
        self._module: ModuleType | None = None

    def __getattr__(self, name: str) -> object:
        if self._module is None:
            self._module = load_module(self._relpath)
        return getattr(self._module, name)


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
        try:
            spec.loader.exec_module(reader)
        except BaseException:
            del sys.modules[spec.name]
            raise
        _readers[path] = reader
    return reader


def kernel_dir(kernel: str) -> str:
    """The directory of a kernel's build configuration, where the library also keeps
    what belongs to the kernel but is no source its reader lists: a Tcl generator,
    a packaged IP's directory."""
    return os.path.dirname(os.path.join(rtl_root(), kernel))


def sources(kernel: str) -> list[tuple[str, SourceKind]]:
    """The sources of a kernel and how each is read, dependencies first, as the
    library's reader lists them. Paths are absolute, below the current root."""
    return [(str(s.path), cast(SourceKind, s.kind)) for s in _reader().sources(kernel)]


def rtl_files(*kernels: str) -> list[str]:
    """The HDL sources of the kernels (SystemVerilog and VHDL), dependencies first
    and each file once; without their constraint files (xdc_files)."""
    return _once(path for kernel in kernels for path, kind in sources(kernel) if kind != "xdc")


def vhdl_files(*kernels: str) -> list[str]:
    """Those of rtl_files that the library reads as VHDL-2019."""
    return _once(path for kernel in kernels for path, kind in sources(kernel) if kind == "vhdl2019")


def xdc_files(*kernels: str) -> list[str]:
    """The constraint files of the kernels, each once. The library's reader does not
    say in which step or scope a constraint applies; the caller chooses."""
    return _once(path for kernel in kernels for path, kind in sources(kernel) if kind == "xdc")


def _once(paths: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(paths))

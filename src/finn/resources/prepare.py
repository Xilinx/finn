# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Prepare derived resources in writable storage, leaving source trees intact."""

import hashlib
import json
import os
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Sequence, cast

from finn import resources
from finn.resources import _store
from finn.util.launcher import amd_path, not_set_up, xilinx_tool
from finn.util.paths import home

GOLDEN_FILES = ("golden_ref.tcl", "golden_noc.ncr", "golden_routed.dcp")


def board_files() -> str:
    """Return the assembled upstream board layout, publishing it atomically."""
    override = os.environ.get("FINN_BOARD_FILES_PATH")
    if override:
        if not Path(override).is_dir():
            raise resources.ResourceError(
                "board-path-missing", f"FINN_BOARD_FILES_PATH={override} is not a directory"
            )
        return str(Path(override).resolve())
    sources = _board_sources()
    digest = _board_digest(sources)
    entry = board_entry(sources)
    # A complete entry is final: reading it needs no lock, so a read-only cache serves.
    if _store.complete(entry, digest):
        return str(entry)
    with _store.locked(entry.parent, entry.name) as entry:
        if not _store.complete(entry, digest):
            with tempfile.TemporaryDirectory(
                dir=entry.parent, prefix=f".{entry.name}.", ignore_cleanup_errors=True
            ) as work:
                tree = Path(work) / "tree"
                tree.mkdir()
                for source, _ in sources:
                    _store.copy_into(
                        entry.parent,
                        "the board files",
                        source,
                        tree,
                        dirs_exist_ok=True,
                        symlinks=True,
                        ignore=shutil.ignore_patterns(_store.MARKER),
                    )
                    # The next source's files and the entry's marker go into the tree
                    _owner_writable(tree)
                _store.publish(tree, entry, digest)
    return str(entry)


def _owner_writable(tree: Path) -> None:
    """Gives the owner write permission throughout a tree copied from a cache.

    shutil.copytree carries the source's permissions over, its top directory's
    included, so the copy of a read-only source (a shared cache another user
    filled) is read-only too."""
    for path in [tree, *tree.rglob("*")]:
        if not path.is_symlink():
            mode = path.stat().st_mode
            if not mode & stat.S_IWUSR:
                path.chmod(mode | stat.S_IWUSR)


def _board_sources(fetch: bool = True) -> list[tuple[str, Optional[str]]]:
    """(directory, identity) of each board source: the directory that serves the
    board files. A cached copy was verified against its pinned digest, which with
    the directory inside it identifies the source; an override or a local source is
    identified by its content, since users may edit it in place."""
    sources: list[tuple[str, Optional[str]]] = []
    for resource in resources.declarations().values():
        if "vivado-boards" not in resource.kind:
            continue
        current = resources.status(resource.name)
        if not (current.path or fetch):
            raise resources.ResourceError("resource-not-cached", f"{resource.name} is not cached")
        path = resources.path(resource.name, "vivado-boards")
        served = resource.root("vivado-boards")
        identity: Optional[str]
        if current.state in ("override", "package"):
            identity = _store.tree_digest(path)
        else:
            identity = f"{resource.digest}:{served}" if served else resource.digest
        sources.append((path, identity))
    return sources


def _board_digest(sources: Sequence[tuple[str, Optional[str]]]) -> str:
    identities = [identity for _, identity in sources]
    return "sha256:" + hashlib.sha256(json.dumps(identities).encode()).hexdigest()


def board_entry(sources: Optional[Sequence[tuple[str, Optional[str]]]] = None) -> Path:
    """The cache entry of the board layout assembled from the board sources."""
    sources = _board_sources(fetch=False) if sources is None else sources
    return _store.fetch_root() / ("board-files-" + _board_digest(sources)[-16:])


def golden_root() -> Path:
    """Where FINN builds golden references: ``$FINN_HOME/golden``."""
    return home() / "golden"


def _golden_identity() -> dict[str, str | None]:
    """The inputs of a golden reference, known without fetching or building."""
    pynq = resources.status("pynq")
    vivado = amd_path("XILINX_VIVADO") or ""
    settings = Path(vivado) / "settings64.sh"
    return {
        # A local override or source is unverified, so its content is the identity.
        "source": _store.tree_digest(cast(str, pynq.path))
        if pynq.state in ("override", "package")
        else resources.declarations()["pynq"].digest,
        "vivado": str(Path(vivado).resolve()) if vivado else "",
        # Track installation changes under the same path as well as version selection.
        "settings": hashlib.sha256(settings.read_bytes()).hexdigest()
        if vivado and settings.is_file()
        else "",
    }


def _golden_digest(identity: dict[str, str | None]) -> str:
    return "sha256:" + hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def golden_dir(board: str = "vck190") -> Path:
    """The golden reference directory for a board.

    FINN_GOLDEN_DIR names a site directory holding one ``<board>`` directory
    each, used as supplied. By default references are built into
    ``$FINN_HOME/golden/<board>-<key>``, keyed by the PYNQ sources and the
    selected Vivado installation.
    """
    override = os.environ.get("FINN_GOLDEN_DIR")
    if override:
        return Path(override).expanduser().absolute() / board.lower()
    key = _golden_digest(_golden_identity()).removeprefix("sha256:")[:16]
    return golden_root() / f"{board.lower()}-{key}"


def golden() -> str:
    """Build the optional VCK190 reference from pinned sources using Vivado."""
    output = golden_dir()
    if os.environ.get("FINN_GOLDEN_DIR"):
        # A site-supplied reference is used as is, and never built into.
        missing = [f for f in GOLDEN_FILES if not (output / f).is_file()]
        if missing:
            raise RuntimeError(
                f"FINN_GOLDEN_DIR: {output} lacks {', '.join(missing)}; complete it, or "
                "unset FINN_GOLDEN_DIR to build the reference under FINN_HOME"
            )
        return str(output)
    if not amd_path("XILINX_VIVADO"):
        raise not_set_up(
            "vivado",
            "the VCK190 golden reference is built with Vivado, but XILINX_VIVADO is not set",
        )
    identity = _golden_identity()
    digest = _golden_digest(identity)
    # A complete entry is final: reading it needs no lock, so a read-only cache serves.
    if _store.complete(output, digest):
        return str(output)
    source = Path(resources.path("pynq"))
    with _store.locked(output.parent, output.name) as entry:
        if not _store.complete(entry, digest):
            with tempfile.TemporaryDirectory(
                dir=output.parent, prefix=f".{output.name}.", ignore_cleanup_errors=True
            ) as work:
                tree = Path(work) / "source"
                _store.copy_into(
                    output.parent, "the golden reference's sources", source, tree, symlinks=True
                )
                # The build writes into the copy (its log, make's outputs)
                _owner_writable(tree)
                # The Makefile calls bare `vivado`: the one FINN resolves (a site's wrapper
                # in FINN_TOOL_DIR_OVERRIDE, say) comes first on its PATH.
                vivado_dir = os.path.dirname(xilinx_tool("vivado"))
                env = {
                    **os.environ,
                    "PATH": os.pathsep.join([vivado_dir, os.environ.get("PATH", "")]),
                }
                with (tree / "finn-make.log").open("w") as log:
                    result = subprocess.run(
                        ["make", "-C", str(tree)], stdout=log, stderr=subprocess.STDOUT, env=env
                    )
                if result.returncode:
                    failure_log = output.parent / f"{output.name}-failed.log"
                    shutil.copyfile(tree / "finn-make.log", failure_log)
                    raise RuntimeError(f"Golden reference build failed; see {failure_log}")
                publish = Path(work) / "publish"
                publish.mkdir()
                for name in ("golden_noc.ncr", "golden_routed.dcp"):
                    shutil.copyfile(tree / name, publish / name)
                shutil.copyfile(tree / "golden.tcl", publish / "golden_ref.tcl")
                (publish / "provenance.json").write_text(json.dumps(identity, indent=2) + "\n")
                _store.publish(publish, entry, digest)
    return str(output)

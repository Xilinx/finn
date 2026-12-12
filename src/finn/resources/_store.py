# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Digest-keyed caches and the fetchers that fill them.

Each cache entry is ``<root>/<name>-<digest16>/`` with a marker file holding the
full digest; an entry without a matching marker is incomplete. A fetch builds
and verifies the tree in a host-local temporary directory, stages the verified
tree beside the entry, writes the marker and renames it into place, under a file
lock, so a failed or concurrent fetch never publishes a partial or unverified
tree. Cache roots may be on NFS shared by concurrent jobs: the git checkouts and
their cleanup stay off it, and a temporary directory that NFS will not let go
(silly-renamed files) never fails a fetch.
"""
import contextlib
import errno
import fcntl
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Iterator, Optional, Union, cast

from finn.util.paths import home

from ._declare import PREFIX, Resource, ResourceError

MARKER = ".finn-resource"
DEFAULT_SYSTEM_CACHE = "/opt/finn/resources"


def tree_digest(path: Union[str, "os.PathLike[str]"]) -> str:
    """Content digest of a directory tree: sorted relative paths and file hashes.

    Symbolic links contribute their target, not the content they point to. The
    top-level marker file is excluded.
    """
    root = Path(path)
    if not root.is_dir():
        raise ResourceError("tree-not-directory", f"{root} is not a directory")
    items: list[tuple[list[str], str, Path]] = []
    for directory, dirs, files in os.walk(root):
        # os.walk lists symbolic links to directories in dirs without entering them.
        for name in files + [d for d in dirs if os.path.islink(os.path.join(directory, d))]:
            item = Path(directory, name)
            relative = item.relative_to(root).as_posix()
            if relative != MARKER:
                items.append((relative.split("/"), relative, item))
    digest = hashlib.sha256()
    for _, relative, item in sorted(items):
        digest.update(relative.encode() + b"\0")
        if item.is_symlink():
            digest.update(hashlib.sha256(b"symlink\0" + os.readlink(item).encode()).digest())
        else:
            digest.update(_file_sha256(item).digest())
    return "sha256:" + digest.hexdigest()


def _file_sha256(path: Path) -> "hashlib._Hash":
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest


def roots() -> list[tuple[Path, bool]]:
    """Cache roots as (path, writable), in search order."""
    own = os.environ.get(PREFIX + "DIR")
    result = [(Path(own).expanduser().absolute() if own else home() / "resources", True)]
    system = os.environ.get(PREFIX + "SYSTEM_CACHE") or DEFAULT_SYSTEM_CACHE
    if Path(system).is_dir():
        result.append((Path(system).absolute(), False))
    return result


def fetch_root() -> Path:
    """The root new fetches go into: the first writable one."""
    return next(path for path, writable in roots() if writable)


def offline() -> bool:
    return os.environ.get(PREFIX + "OFFLINE", "") not in ("", "0")


def complete(entry: Union[str, "os.PathLike[str]"], digest: Optional[str]) -> bool:
    marker = Path(entry) / MARKER
    try:
        return marker.read_text().strip() == digest
    except OSError:
        return False


def lookup(resource: Resource) -> Optional[Path]:
    """The first complete cached copy of a resource, or None."""
    for root, _ in roots():
        entry = root / resource.entry
        if complete(entry, resource.digest):
            return entry
    return None


@contextlib.contextmanager
def locked(root: Union[str, "os.PathLike[str]"], entry: str) -> Iterator[Path]:
    """Hold an entry's lock in a cache root, creating the root if needed."""
    root = Path(root)
    try:
        root.mkdir(parents=True, exist_ok=True)
        lock = open(root / f".{entry}.lock", "w")
    except OSError as error:
        raise ResourceError(
            "cache-not-writable",
            f"Cannot write to the resource cache {root}: {error}",
        ) from None
    with lock:
        # Parallel first uses wait for a single fetch instead of racing.
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield root / entry


def fetch(resource: Resource, root: Path) -> Path:
    """Fetch, verify and publish a resource into a cache root; return the entry."""
    with locked(root, resource.entry) as entry:
        if complete(entry, resource.digest):
            return entry
        # Checkouts and downloads on host-local storage, the cache root only receives
        # the verified tree.
        with tempfile.TemporaryDirectory(
            prefix=f"finn-{resource.entry}.", ignore_cleanup_errors=True
        ) as work:
            tree = _verified_tree(resource, Path(work))
            with tempfile.TemporaryDirectory(
                dir=entry.parent, prefix=f".{resource.entry}.", ignore_cleanup_errors=True
            ) as stage:
                staged = Path(stage, "tree")
                # Only the rename itself tells whether it can cross: two mounts of one
                # file system share a device number but still refuse it with EXDEV.
                try:
                    tree.rename(staged)
                except OSError as error:
                    if error.errno != errno.EXDEV:
                        raise
                    copy_into(root, f"resource {resource.name}", tree, staged, symlinks=True)
                    actual = tree_digest(staged)
                    if actual != resource.digest:
                        raise ResourceError(
                            "copy-corrupted",
                            f"Copying resource {resource.name} into {root} changed its digest "
                            f"to {actual}",
                        )
                publish(staged, entry, cast(str, resource.digest))
    return entry


def copy_into(where: Path, what: str, source: Union[str, Path], dest: Path, **options: Any) -> None:
    """shutil.copytree into the directory where, with a short error when its file system
    is full."""
    try:
        shutil.copytree(source, dest, **options)
    except OSError as error:
        # shutil.Error lists each file that failed, as text: thousands of lines.
        failed = error.args[0] if isinstance(error, shutil.Error) else [error]
        full = [os.strerror(errno.ENOSPC), os.strerror(errno.EDQUOT)]
        if not any(reason in str(line) for line in failed for reason in full):
            raise
        needed = sum(p.lstat().st_size for p in Path(source).rglob("*") if not p.is_dir())
        free = shutil.disk_usage(where).free
        raise ResourceError(
            "disk-full",
            f"{where} is full: {what} needs {_size(needed)} there, {_size(free)} is free",
        ) from None


def _size(count: int) -> str:
    return f"{count / 2**20:.0f} MiB"


def _verified_tree(resource: Resource, work: Path) -> Path:
    """Try each place a resource can come from until one yields its digest."""
    # A copy in another cache (e.g. when filling a directory to carry offline)
    # saves the download; it is verified like a fetched tree.
    copy = lookup(resource)
    failures: list[str] = []
    if offline() and not copy:
        raise ResourceError(
            "resource-offline",
            f"Resource {resource.name} is not cached, and {PREFIX}OFFLINE is set",
        )

    def places() -> Iterator[Union[Path, str, None]]:
        if copy:
            yield copy
        # Named only past the copy: a verified copy needs no repository.
        if not offline():
            yield resource.git

    for number, where in enumerate(places()):
        print(f"finn: fetching resource {resource.name} from {where}", file=sys.stderr)
        try:
            if where == copy:
                tree = work / f"copy{number}"
                copy_into(work, f"resource {resource.name}", cast(Path, copy), tree, symlinks=True)
            else:
                tree = assemble(resource, work / f"source{number}", cast(str, where))
        except ResourceError as error:
            if error.code == "disk-full":
                raise
            failures.append(str(error))
            continue
        actual = tree_digest(tree)
        if actual == resource.digest:
            return tree
        failures.append(f"{where} has digest {actual}")
    message = "\n  ".join(failures)
    raise ResourceError(
        "fetch-failed",
        f"Cannot fetch resource {resource.name} with the digest {resource.origin} declares "
        f"({resource.digest}):\n  {message}\nIf the source changed on purpose, update the "
        "pin with scripts/update-resource.py.",
    )


def publish(tree: Path, entry: Path, digest: str) -> None:
    """Move a verified tree into place as a complete entry; hold the entry's lock."""
    (tree / MARKER).write_text(digest + "\n")
    if entry.exists():
        # A leftover without a valid marker, e.g. from an interrupted copy: moved aside
        # first, so that what NFS will not delete cannot block the entry.
        stale = Path(tempfile.mkdtemp(dir=entry.parent, prefix=f".{entry.name}.stale."))
        entry.rename(stale / "entry")
        shutil.rmtree(stale, ignore_errors=True)
    tree.rename(entry)


def assemble(resource: Resource, work: Path, url: Optional[str] = None) -> Path:
    """Fetch a resource's commit (by default from its repository) into work and lay out
    its tree, unverified."""
    url = url or resource.git
    # git resources: the declaration sets git and commit
    source = git_source(
        cast(str, url), cast(str, resource.commit), resource.subdir, work / "source"
    )
    if resource.subdir:
        source = source / resource.subdir
        if not source.is_dir():
            raise ResourceError(
                "subdir-missing",
                f"{resource.subdir} is not a directory in {url}",
            )
    tree = work / "tree"
    copy_into(
        work,
        f"resource {resource.name}",
        source,
        tree / resource.into if resource.into else tree,
        symlinks=True,
        ignore=shutil.ignore_patterns(".git"),
    )
    return tree


def git_source(url: str, commit: str, subdir: Optional[str], dest: Path) -> Path:
    """One commit of a git repository: a sparse checkout, or without git, GitHub's
    archive of the commit."""
    if shutil.which("git"):
        return git_checkout(url, commit, subdir, dest)
    tarball = github_archive(url, commit)
    if tarball is None:
        raise ResourceError("git-unavailable", f"git is required to fetch {url}")
    print(f"finn: git is not installed; using {tarball}", file=sys.stderr)
    # GitHub archives are not byte-stable, so there is no archive checksum; the
    # tree digest verifies the content.
    return archive(tarball, dest)


def github_archive(url: str, commit: str) -> Optional[str]:
    """The URL of GitHub's tarball of a commit, or None for other hosts."""
    match = re.fullmatch(r"https://github\.com/([\w.-]+)/([\w.-]+?)(?:\.git)?/?", url)
    return match and f"https://github.com/{match[1]}/{match[2]}/archive/{commit}.tar.gz"


def git_checkout(url: str, commit: str, subdir: Optional[str], dest: Path) -> Path:
    """Check out one commit, fetching only the blobs under subdir; return the checkout."""
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")

    def git(*args: str) -> None:
        result = subprocess.run(
            ["git", "-C", str(dest), *args], env=env, capture_output=True, text=True
        )
        if result.returncode:
            raise ResourceError(
                "git-failed",
                f"git {args[0]} failed for {url}: {result.stderr.strip()}",
            )

    dest.mkdir(parents=True)
    git("init", "--quiet")
    git("remote", "add", "origin", url)
    if subdir:
        git("sparse-checkout", "set", subdir)
    git("fetch", "--quiet", "--depth", "1", "--filter=blob:none", "origin", commit)
    git("checkout", "--quiet", "FETCH_HEAD")
    return dest


def archive(url: str, dest: Path) -> Path:
    """Download and safely extract a tar archive; return its root directory.

    An archive holding a single top-level directory has that directory as its
    root, as source archives usually do.
    """
    dest.mkdir(parents=True)
    download = dest / "archive"
    try:
        # urllib honours the usual proxy variables.
        with urllib.request.urlopen(url, timeout=60) as response, open(download, "wb") as out:
            shutil.copyfileobj(response, out)
    except OSError as error:
        raise ResourceError("download-failed", f"Cannot download {url}: {error}") from None
    tree = dest / "tree"
    tree.mkdir()
    if not tarfile.is_tarfile(download):
        raise ResourceError("archive-format-unknown", f"{url} is not a tar archive")
    with tarfile.open(download) as tar:
        try:
            tar.extractall(tree, filter="data")
        except tarfile.FilterError as error:
            raise ResourceError("archive-unsafe", f"Unsafe archive {url}: {error}") from None
    download.unlink()
    children = list(tree.iterdir())
    if len(children) == 1 and children[0].is_dir() and not children[0].is_symlink():
        return children[0]
    return tree

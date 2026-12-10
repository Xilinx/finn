# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Gate against the operators the DotProd layer retired.

MVAU, VVAU, the sliding window generator (ConvolutionInputGenerator) and
FMPadding / FMPadding_Pixel, their inference transformations and the
finn-rtllib cores mvu and swg are gone. Their names must not come back into
the sources, the RTL library, the tests, the documentation or the notebooks:
not as code, and not as stale prose describing a flow that no longer exists.
Intentional mentions are allowlisted per file below, with the reason.
"""

import pytest

import os
import re

pytestmark = pytest.mark.util

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

#: Directories (and files) scanned, relative to the repository root
SCANNED = ["src", "finn-rtllib", "finn_xsi", "tests", "docs", "notebooks", "tutorials", "README.md"]

#: The retired names: op types and their backends, inference transformations,
#: the RTL modules and testbenches, and the sliding window generator's short name
RETIRED = re.compile(
    r"MVAU|VVAU|MatrixVectorActivation|VectorVectorActivation|ConvolutionInputGenerator"
    r"|ConvInpGen|FMPadding|PixelPadding|mvu_|\bswg|_swg|\bSWG\b"
)

#: Files that may name a retired op, with the reason
ALLOWED = {
    # the deprecated, ineffective builder options keep their public names
    "src/finn/builder/build_dataflow_config.py": "default_swg_exception (deprecated no-op)",
    "src/finn/builder/build_dataflow_checks.py": "warns about default_swg_exception",
    # this gate
    "tests/util/test_retired_ops.py": "the gate itself",
}

#: Binary and generated content is not scanned
SKIPPED_SUFFIXES = (".onnx", ".npy", ".npz", ".png", ".jpg", ".pdf", ".dat", ".pyc", ".gz")
SKIPPED_DIRS = {"__pycache__", ".ipynb_checkpoints", "finn.egg-info"}


def scanned_files() -> list[str]:
    """Repository-relative paths of the scanned text files."""
    found = []
    for entry in SCANNED:
        path = os.path.join(REPO_ROOT, entry)
        if os.path.isfile(path):
            found.append(entry)
            continue
        for root, dirs, files in os.walk(path):
            dirs[:] = [d for d in dirs if d not in SKIPPED_DIRS]
            for name in files:
                if not name.endswith(SKIPPED_SUFFIXES):
                    found.append(os.path.relpath(os.path.join(root, name), REPO_ROOT))
    return sorted(found)


def test_retired_ops_scan_finds_files():
    # guard the discovery itself: an empty scan would pass vacuously
    files = scanned_files()
    assert len(files) > 500
    assert "src/finn/custom_op/fpgadataflow/dotprod.py" in files


def test_retired_ops_absent():
    hits = []
    for rel in scanned_files():
        if rel in ALLOWED:
            continue
        try:
            with open(os.path.join(REPO_ROOT, rel), encoding="utf-8") as f:
                lines = f.readlines()
        except UnicodeDecodeError:
            continue
        for no, line in enumerate(lines, 1):
            m = RETIRED.search(line)
            if m:
                hits.append(f"{rel}:{no}: {m.group(0)}: {line.strip()[:120]}")
    assert not hits, "retired op names found:\n" + "\n".join(hits[:200])


def test_retired_ops_allowlist_is_used():
    # an allowlisted file that no longer mentions a retired name is stale
    for rel in ALLOWED:
        if rel == "tests/util/test_retired_ops.py":
            continue
        with open(os.path.join(REPO_ROOT, rel), encoding="utf-8") as f:
            assert RETIRED.search(f.read()), f"{rel} no longer needs its allowlist entry"

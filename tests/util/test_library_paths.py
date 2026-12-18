# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""FINN reaches the kernel library's files only through finn.util.finnlib: a file
list is the closure the library's reader gives for a kernel, and a file the reader
does not list (a Tcl generator, a packaged IP, a testbench) is found beside its
kernel's configuration. No other module of FINN or of its tests spells a path in
the library's layout or joins one below the resource."""
import pytest

import os
import re

pytestmark = pytest.mark.util

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

#: the lookup module, and the resource store whose documentation shows a join
OWNERS = {"src/finn/util/finnlib.py", "src/finn/resources/__init__.py"}
#: scenarios of finnlib and of the resource store on small trees of their own layout,
#: and this rule
FIXTURES = {
    "tests/util/test_finnlib.py",
    "tests/util/test_resources.py",
    "tests/util/test_library_paths.py",
}

#: a file below one of the library's RTL groups, as the reader's paths end
LIBRARY_FILE = re.compile(
    r"\b(?:arith|infra|linalg|nonlin|shape)/\w+\.(?:sv|svh|svi|v|vh|vhd|vhdl|xdc|tcl)\b"
)
#: a path joined below the library's resource
RESOURCE_JOIN = re.compile(r"""resources\.join\(\s*["']finnlib["']""")


def _python_files() -> list[str]:
    """FINN's and its tests' Python files, below the repository root; the links to
    the source trees FINN ships (src/finn/_sources) are not followed."""
    found = []
    for top in ("src/finn", "tests"):
        for dirpath, dirnames, filenames in os.walk(os.path.join(ROOT, top)):
            dirnames.sort()
            for name in sorted(filenames):
                if name.endswith(".py"):
                    found.append(os.path.relpath(os.path.join(dirpath, name), ROOT))
    return [f for f in found if f.replace(os.sep, "/") not in OWNERS | FIXTURES]


def test_only_finnlib_spells_a_library_path():
    files = _python_files()
    assert "src/finn/custom_op/fpgadataflow/rtl/dotprod_rtl.py" in files
    hits = []
    for rel in files:
        with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
            for number, line in enumerate(f, start=1):
                if LIBRARY_FILE.search(line) or RESOURCE_JOIN.search(line):
                    hits.append("%s:%d: %s" % (rel, number, line.strip()))
    assert hits == []

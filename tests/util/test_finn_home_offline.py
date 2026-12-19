# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Run the resource IPI scenarios from an offline system cache."""

import pytest

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from finn import resources
from finn.resources import _store

pytestmark = pytest.mark.util


@pytest.mark.skipif(not shutil.which("tclsh"), reason="tclsh is not installed")
def test_rtl_resource_tests_keep_the_original_offline_cache(tmp_path, monkeypatch):
    cache = tmp_path / "system-cache"
    resource = resources.declarations()["finnlib"]
    entry = cache / resource.entry
    shutil.copytree(resources.path("finnlib"), entry)
    entry.chmod(0o755)
    if (entry / _store.MARKER).exists():
        (entry / _store.MARKER).chmod(0o644)
    (entry / _store.MARKER).write_text(resource.digest)
    for key in list(os.environ):
        if key.startswith("FINN_RESOURCES_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("FINN_RESOURCES_SYSTEM_CACHE", str(cache))
    monkeypatch.setenv("FINN_RESOURCES_OFFLINE", "1")
    monkeypatch.setenv("FINN_HOME", str(tmp_path / "original-home"))
    fetched = tmp_path / "fetches.json"
    # Record attempted fetches and serve them from the cache, so the Tcl
    # assertions still run even if a test has discarded the original settings.
    driver = """
import json
import pytest
import sys
from pathlib import Path
from unittest.mock import patch
from finn.resources import _store

cache, receipt, *tests = sys.argv[1:]
attempted = []
def fetch(resource, root):
    attempted.append(resource.name)
    return Path(cache) / resource.entry
with patch.object(_store, "fetch", fetch):
    result = pytest.main(["-q", *tests])
Path(receipt).write_text(json.dumps(attempted))
sys.exit(result)
"""
    cases = [
        str(Path(__file__).resolve().with_name("test_finn_home.py")) + "::" + name
        for name in (
            "test_rtl_resources_reach_ipi_tcl_as_one_file_each",
            "test_a_stitched_project_reads_rtl_resources_whole",
        )
    ]
    result = subprocess.run(
        [sys.executable, "-c", driver, str(cache), str(fetched), *cases],
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(fetched.read_text()) == [], "The original offline cache must remain usable"

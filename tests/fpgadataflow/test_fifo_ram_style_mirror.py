# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

# Guards finn.util.resource_models against drift from the kernel library's fifo.sv: _resolve()
# mirrors its RAM_STYLE_EFF selection and _depth_req() its memory request (DEPTH_REQ), both
# used for resource estimation and the build report. If someone edits fifo.sv without
# updating them, these tests fail.
#
# They do not restate the logic: they parse fifo.sv, turn its expressions into callables,
# and use those as the oracle. So a threshold change in fifo.sv moves the oracle too, and
# the mismatch surfaces against the unchanged mirror.

import pytest

import os
import re

from finn.util import finnlib
from finn.util.resource_models import _depth_req, _resolve

# fifo.sv spells the SRL backing "shift"; FINN's vocabulary calls it "srl" (translated
# back at the codegen boundary in streamingfifo_rtl.py).
RTL_TO_FINN = {"shift": "srl"}


def _read_ram_style_eff():
    """Return the ordered (condition_source, result_token) branches of fifo.sv's
    RAM_STYLE_EFF selection, or fail loudly if it cannot be located/parsed."""
    sv_path = os.path.join(finnlib.rtl_root(), "infra", "fifo.sv")
    with open(sv_path, "r") as f:
        sv_text = f.read()
    m = re.search(r"localparam\s+RAM_STYLE_EFF\s*=(.*?);", sv_text, re.S)
    if m is None:
        pytest.fail(
            "Could not find the RAM_STYLE_EFF selection in %s. If fifo.sv's style "
            "selection was restructured, update resource_models._resolve() and this test." % sv_path
        )
    body = m.group(1)
    # drop /* ... */ and // comments (e.g. the trailing "/* else */") so only code remains
    body = re.sub(r"/\*.*?\*/", "", body, flags=re.S)
    body = re.sub(r"//[^\n]*", "", body)
    # the expression is  <cond>? <result> : <cond>? <result> : ... : <result>
    segments = [seg.strip() for seg in body.split(":") if seg.strip()]
    branches = []
    for seg in segments:
        if "?" in seg:
            cond, result = seg.split("?", 1)
            branches.append((cond.strip(), result.strip()))
        else:
            # the final fall-through branch has no condition
            branches.append((None, seg.strip()))
    if len(branches) < 2 or branches[-1][0] is not None:
        pytest.fail(
            "Parsed an unexpected RAM_STYLE_EFF shape from fifo.sv: %r. Update "
            "resource_models._resolve() and this test to match." % branches
        )
    return branches


def _eval_condition(cond_src, depth, width, requested):
    """Evaluate one SystemVerilog branch condition for the given inputs."""
    expr = cond_src
    expr = expr.replace("DATA_WIDTH", "width")
    # fifo.sv's CAPACITY = DEPTH + 1 (the headroom slot of its registered irdy)
    expr = expr.replace("CAPACITY", "(DEPTH + 1)")
    expr = expr.replace("DEPTH", "depth")
    expr = expr.replace("RAM_STYLE", "requested")
    expr = expr.replace("&&", " and ").replace("||", " or ")
    try:
        return bool(
            eval(  # noqa: S307 - expression comes from the trusted in-tree fifo.sv
                expr,
                {"__builtins__": {}},
                {"depth": depth, "width": width, "requested": requested},
            )
        )
    except Exception as e:  # pragma: no cover - only hit if fifo.sv adds new syntax
        pytest.fail(
            "Could not evaluate RAM_STYLE_EFF condition %r from fifo.sv (%s). Extend "
            "this test's parser and check resource_models._resolve()." % (cond_src, e)
        )


def _oracle(branches, depth, width, requested):
    """The style fifo.sv elaborates, expressed in FINN's vocabulary."""
    for cond_src, result in branches:
        if cond_src is None or _eval_condition(cond_src, depth, width, requested):
            if result == "RAM_STYLE":  # the passthrough branch honors the request as-is
                token = requested
            else:
                token = result.strip('"')
            return RTL_TO_FINN.get(token, token)
    pytest.fail("RAM_STYLE_EFF produced no result for (%d, %d, %s)" % (depth, width, requested))


# boundaries of every threshold in the selection, plus one on each side
DEPTHS = [2, 32, 33, 34, 63, 64, 65, 256, 257, 258, 2027, 2028, 2029, 65536]
WIDTHS = [1, 4, 5, 6, 11, 12, 13, 64]
REQUESTS = ["auto", "srl", "distributed", "block", "ultra"]


@pytest.mark.fpgadataflow
def test_resolve_mirrors_fifo_sv():
    branches = _read_ram_style_eff()
    for depth in DEPTHS:
        for width in WIDTHS:
            for requested in REQUESTS:
                expected = _oracle(branches, depth, width, requested)
                actual = _resolve(depth, width, requested)
                assert actual == expected, (
                    "_resolve(%d, %d, %s) = %s but fifo.sv elaborates %s. "
                    "resource_models._resolve() has drifted from fifo.sv's RAM_STYLE_EFF."
                    % (depth, width, requested, actual, expected)
                )


def _read_localparam(sv_text, name):
    m = re.search(r"localparam\s+int\s+unsigned\s+%s\s*=\s*(.*?);" % name, sv_text, re.S)
    if m is None:
        pytest.fail(
            "Could not find localparam %s in fifo.sv. If its memory sizing was restructured, "
            "update resource_models._depth_req() and this test." % name
        )
    return re.sub(r"//[^\n]*", "", m.group(1)).strip()


def _sv_ternary_to_py(expr):
    """`c? a : b` as a Python conditional (one level, as fifo.sv writes these)."""
    m = re.fullmatch(r"\(?\s*([\w\s=!<>]+?)\s*\?\s*(\w+)\s*:\s*(\w+)\s*\)?", expr)
    return "(%s if %s else %s)" % (m.group(2), m.group(1), m.group(3)) if m else expr


@pytest.mark.fpgadataflow
def test_depth_req_mirrors_fifo_sv():
    """_depth_req() requests the memory fifo.sv requests: DEPTH_REQ from CAPACITY and
    QDEPTH, as fifo.sv states them."""
    sv_path = os.path.join(finnlib.rtl_root(), "infra", "fifo.sv")
    with open(sv_path, "r") as f:
        sv_text = f.read()
    qdepth = _sv_ternary_to_py(_read_localparam(sv_text, "QDEPTH"))
    depth_req = _read_localparam(sv_text, "DEPTH_REQ")
    depth_req = re.sub(
        r"\(([^()]*\?[^()]*)\)", lambda m: "(" + _sv_ternary_to_py(m.group(1)) + ")", depth_req
    )
    for depth in [2, 257, 512, 513, 2028, 2029, 2064, 4113, 4114, 65536, 98320]:
        for is_uram in (False, True):
            env = {"IS_URAM": is_uram, "CAPACITY": depth + 1}
            env["QDEPTH"] = eval(qdepth, {"__builtins__": {}}, env)  # noqa: S307
            expected = max(eval(depth_req, {"__builtins__": {}}, env), 1)  # noqa: S307
            assert _depth_req(depth, is_uram) == expected, (
                "_depth_req(%d, %s) = %d but fifo.sv requests %d words: "
                "resource_models._depth_req() has drifted from fifo.sv's DEPTH_REQ."
                % (depth, is_uram, _depth_req(depth, is_uram), expected)
            )

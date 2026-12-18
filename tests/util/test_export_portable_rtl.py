# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Portable memory images and their references at the stitched-model boundary."""

import pytest

import codecs
import re
from onnx import helper
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.util.basic import qonnx_make_model

from finn.transformation.fpgadataflow.export_portable_rtl import ExportPortableRTL
from finn.util.rtl_wrapper import render

pytestmark = pytest.mark.util


@pytest.mark.parametrize("directory", ["café", 'build "quoted"', r"build\backslash", "build space"])
@pytest.mark.parametrize("extension", [".v", ".sv"])
def test_portable_memory_paths_are_complete_rendered_literals(tmp_path, directory, extension):
    root = tmp_path / directory
    generated = root / "ip"
    generated.mkdir(parents=True)
    mapped = generated / ("mapped-" + directory + ".dat")
    scanned = root / ("scanned-" + directory + ".dat")
    mapped.write_text("01\n02\n")
    scanned.write_text("03\n04\n")
    moved = root / "removed" / mapped.name
    label = str(mapped) + ".unused"
    source = generated / ("memory" + extension)
    source.write_text(
        "module memory;\n"
        f"parameter LABEL = {render(label)};\n"
        f"parameter INIT_FILE = {render(str(mapped))};\n"
        f"initial $readmemh({render(str(mapped))}, memory);\n"
        f"initial $readmemh({render(str(scanned))}, memory);\n"
        f"initial $readmemh({render(str(moved))}, memory);\n"
        "endmodule\n"
    )
    (generated / "all_verilog_srcs.txt").write_text(str(source) + "\n")
    node = helper.make_node(
        "Crop_rtl",
        ["x"],
        ["y"],
        name="crop",
        domain="finn.custom_op.fpgadataflow.rtl",
        backend="fpgadataflow",
        code_gen_dir_ipgen=str(generated),
    )
    model = ModelWrapper(qonnx_make_model(helper.make_graph([node], "model", [], [])))
    model.set_metadata_prop("vivado_stitch_proj", str(generated))
    export = tmp_path / "portable"
    model.transform(ExportPortableRTL(str(export)))

    text = (export / "rtl/src" / source.name).read_text()
    # Decode the emitted literals independently of the wrapper's renderer.
    literals = [
        codecs.escape_decode(literal.encode("utf-8"))[0].decode("utf-8")
        for literal in re.findall(r'"((?:\\.|[^"\\])*)"', text)
    ]
    assert literals == [
        label,
        "../../data/" + mapped.name,
        "../../data/" + mapped.name,
        "../../data/" + scanned.name,
        "../../data/" + mapped.name,
    ]
    assert (export / "data" / mapped.name).read_bytes() == mapped.read_bytes()
    assert (export / "data" / scanned.name).read_bytes() == scanned.read_bytes()

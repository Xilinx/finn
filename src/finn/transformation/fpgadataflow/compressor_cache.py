# Copyright (C) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""The project-wide schedule cache of the compressor trees (``add_multi_comp``)."""

import hashlib
import os
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.base import Transformation

from finn.util import compressor_sched
from finn.util.basic import make_build_dir
from finn.util.fpgadataflow import is_rtl_node


class WriteCompressorCache(Transformation):
    """Writes the compressor schedules of all layers into one cache and points
    the layers to it.

    Collects the configurations (family, N, ARG_WIDTH, signed) of the
    compressor trees of all RTL layers offering ``get_add_multi_configs``,
    computes their schedules (``finn.util.compressor_sched``) and writes the
    cache index with one schedule file per configuration into a new build
    directory. Sets the ``compressor_cache`` attribute of the layers with
    compressor trees to the index, which the layers pass to the VHDL
    elaboration and register with the simulation and the Vivado projects, and
    the model's ``compressor_cache`` metadata property. The index is named
    by a hash of its configurations, so that the caches of several designs
    combined in one Vivado project do not collide; the schedule files are
    named by their configuration.

    Without compressor trees, the model is left unchanged. PrepareIP applies
    this transformation before the code generation.
    """

    def __init__(self, fpgapart: str) -> None:
        super().__init__()
        self.fpgapart = fpgapart

    def apply(self, model: ModelWrapper) -> tuple[ModelWrapper, bool]:
        users = []
        keys: set[tuple[str, int, int, bool]] = set()
        for node in model.graph.node:
            if not is_rtl_node(node):
                continue
            inst = getCustomOp(node)
            if not hasattr(inst, "get_add_multi_configs"):
                continue
            configs = inst.get_add_multi_configs(model, self.fpgapart)
            if configs:
                users.append(inst)
                keys.update(configs)
        if not users:
            return (model, False)
        keys_sorted = sorted(keys)
        digest = hashlib.sha256(repr(keys_sorted).encode()).hexdigest()[:12]
        index = os.path.join(make_build_dir("compressor_cache_"), f"add_multi_{digest}.idx")
        compressor_sched.write_cache(
            index, [compressor_sched.schedule_add(*key) for key in keys_sorted]
        )
        for inst in users:
            inst.set_nodeattr("compressor_cache", index)
        model.set_metadata_prop("compressor_cache", index)
        return (model, False)

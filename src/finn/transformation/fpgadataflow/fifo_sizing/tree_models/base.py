# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Registry of tree models and the ``TreeModel`` base class.

A tree model describes the steady-state schedule of one operator as a
``CharacteristicNode`` tree, from which ``DeriveTokenAccessVectors`` builds the
node's token access vectors without IP generation or rtlsim. It also carries
the sizing hints the chained-TAV pass needs about the operator beyond its TAV.

Models are registered under a custom-op class name and looked up along the
op's class hierarchy, so a model registered for ``DotProd`` applies to
``DotProd_hls`` and ``DotProd_rtl`` unless one of them has its own. The convention:
a schedule is registered for the backend class it describes; a model registered
for a base class either holds for every backend of the op or carries only
sizing hints. A backend without a schedule of its own falls back to rtlsim
rather than inheriting one that was written for another circuit.
"""

import numpy as np
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TypeVar

if TYPE_CHECKING:
    from finn.transformation.fpgadataflow.fifo_sizing.tav import CharacteristicNode

_T = TypeVar("_T", bound=type)

#: Pipeline latency in cycles assumed for every characterized node, added to
#: its write times. A TAV records the steady state at an arbitrary phase, so a
#: node's latency is in no TAV; it only matters where paths of different
#: latency meet (joins, reconvergent shortcuts), where under-estimating it
#: starves the join. Conservative: rtlsim measures 1 to 69 cycles (DWC 1,
#: ElementwiseMul 11, Split 16, Thresholding_rtl 18, matrix-vector units
#: 22 to 69).
TAV_PIPELINE_LATENCY = 32

_REGISTRY: dict[str, "TreeModel"] = {}


def register(*class_names: str) -> Callable[[_T], _T]:
    """Class decorator: register one instance of the model for each of
    ``class_names``."""

    def wrap(cls: _T) -> _T:
        for name in class_names:
            assert name not in _REGISTRY, "tree model for %s registered twice" % name
            _REGISTRY[name] = cls()
        return cls

    return wrap


class TreeModel:
    """No schedule (the node falls back to rtlsim) and the generic sizing hints.
    Subclasses override what they know about their operator."""

    def schedule(self, op: Any) -> "CharacteristicNode | None":
        """The ``CharacteristicNode`` tree of one period of ``op``, or None if
        this configuration is not modelled."""
        return None

    def input_blocks(self, op: Any) -> dict[int, tuple[int, int]]:
        """``{input index: (in_words, out_words)}`` for the inputs ``op``
        consumes in whole blocks, block *b* of ``out_words`` output words
        needing block *b* of ``in_words`` words of that input complete."""
        return {}

    def input_window(self, op: Any, ind: int = 0) -> tuple[int, int]:
        """For the join floor: ``(in_words, out_words)``, output block *b* of
        ``out_words`` words needs the first ``(b + 1) * in_words`` words of input
        ``ind``. By default the blocks of ``input_blocks``, else the ratio of
        the folded frame sizes in lowest terms (a 48:1 width converter needs 48
        words a word, a one-to-one node one)."""
        blocks = self.input_blocks(op)
        if ind in blocks:
            return blocks[ind]
        n_in = int(np.prod(op.get_folded_input_shape(ind)[:-1]))
        n_out = int(np.prod(op.get_folded_output_shape()[:-1]))
        g = np.gcd(n_in, n_out)
        return n_in // g, n_out // g

    def input_need(self, op: Any, ind: int = 0) -> "np.ndarray | None":
        """For the join floor, nodes that reorder a frame: an array over one
        frame's output words, entry *j* the number of words of input ``ind``
        output word *j* needs. None for every other node (``input_window`` then
        applies)."""
        return None

    def extra_latency(self, op: Any) -> int:
        """Cycles from the arrival of an input word to the first output word
        that depends on it, beyond ``TAV_PIPELINE_LATENCY``. A TAV records the
        steady state at an arbitrary phase and cannot show it."""
        return 0


_DEFAULT = TreeModel()


def model_for(op: Any) -> TreeModel:
    """The tree model registered for the closest class in ``op``'s hierarchy."""
    for cls in type(op).__mro__:
        model = _REGISTRY.get(cls.__name__)
        if model is not None:
            return model
    return _DEFAULT


def get_tree_model(op: Any) -> "CharacteristicNode | None":
    """The schedule tree of ``op``, or None if it has no tree model (it is then
    characterized with rtlsim)."""
    return model_for(op).schedule(op)


def input_blocks(op: Any) -> dict[int, tuple[int, int]]:
    return model_for(op).input_blocks(op)


def input_window(op: Any, ind: int = 0) -> tuple[int, int]:
    return model_for(op).input_window(op, ind)


def input_need(op: Any, ind: int = 0) -> "np.ndarray | None":
    return model_for(op).input_need(op, ind)


def extra_latency(op: Any) -> int:
    return model_for(op).extra_latency(op)

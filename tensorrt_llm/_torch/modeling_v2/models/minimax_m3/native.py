# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The family's native ops (``csrc/``), ``torch.ops.mv2_minimax_m3``, and a target's own (``<target>/csrc/``).

``family_ops()`` opens ``libth_modeling_v2_minimax_m3.so`` on first use and returns its shared ops namespace; later
calls are a dictionary lookup. The lookup is deferred to the call so that importing a family module does not need the
library (CPU checks import family modules without it). It raises ``NoTarget`` when this installation does not carry
the family library and ``NativeLoadError`` when the library is broken (``_native.load_family_ops``).
``target_ops(target)`` does the same for the ops a target keeps in its own ``csrc/``,
``torch.ops.mv2_minimax_m3_<target>`` (``_native.load_target_ops``; ``NoTarget`` also when this build did not
compile that target). ``has_op(name[, target])`` asks whether this installation carries an op, False instead of
``NoTarget``.
"""

from typing import Any, Dict, Optional

import torch

from ..._native import load_family_ops, load_target_ops, namespace_of
from ..._router_index import NoTarget

_PACKAGE = __name__.rpartition(".")[0]
_FAMILY_NS = namespace_of(__name__)  # mv2_minimax_m3
_target_ops: Dict[str, Any] = {}


def family_ops() -> Any:
    """``torch.ops.mv2_minimax_m3``: the ops of the family's shared native code."""
    if torch.compiler.is_compiling():
        # A trace sees the namespace as written, ``torch.ops.<ns>``, as it saw ``torch.ops.trtllm``; the library is
        # open by then (a target's import opens it).
        return getattr(torch.ops, _FAMILY_NS)
    return load_family_ops(__name__)


def target_ops(target: str) -> Any:
    """``torch.ops.mv2_minimax_m3_<target>``: the ops of ``<target>/csrc/``, e.g.
    ``target_ops("minimax_m3_nvfp4__sm_103__tp4")``."""
    if torch.compiler.is_compiling():
        # mv2_minimax_m3_<target> with "__" collapsed (_native._identifier), in a form a trace folds.
        return getattr(torch.ops, f"{_FAMILY_NS}_{target.replace('__', '_')}")
    ops = _target_ops.get(target)
    if ops is None:
        ops = _target_ops[target] = load_target_ops(f"{_PACKAGE}.{target}")
    return ops


def has_op(name: str, target: Optional[str] = None) -> bool:
    """Whether ``family_ops()`` (or ``target_ops(target)``) has the op ``name``; False when this installation does not
    carry the family library or the target."""
    try:
        ops = family_ops() if target is None else target_ops(target)
    except NoTarget:
        return False
    return hasattr(ops, name)

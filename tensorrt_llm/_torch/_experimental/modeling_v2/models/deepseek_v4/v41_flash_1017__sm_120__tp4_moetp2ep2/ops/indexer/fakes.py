# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fake (meta) implementations of the indexer's native ops (csrc/dsv41IndexSelectOp.cpp, csrc/dsv41IndexCandOp.cpp).

Imported by ``select.native_op`` / ``cand.native_op`` and ``fake_ops.py`` only once ``dsv41_index_select`` is known
to exist in the target library (registering a fake for an op the library lacks would fail). The candidate-scoring
op came later, so its fake is registered only when the library defines it too.
"""

import torch

from tensorrt_llm._torch._experimental.modeling_v2._native import namespace_of

_NS = namespace_of(__name__)


def _has_op(name: str) -> bool:
    try:
        getattr(getattr(torch.ops, _NS), name)
    except (AttributeError, RuntimeError):
        return False
    return True


@torch.library.register_fake(f"{_NS}::dsv41_index_select")
def _(score, out, lens=None, positions=None, pos_row0=0, cluster=1, threads=512, pdl=False):
    return None


if _has_op("dsv41_index_scores_cand"):

    @torch.library.register_fake(f"{_NS}::dsv41_index_scores_cand")
    def _cand(q, k_data, k_scale, w, mask, out, nbc=512):
        return None

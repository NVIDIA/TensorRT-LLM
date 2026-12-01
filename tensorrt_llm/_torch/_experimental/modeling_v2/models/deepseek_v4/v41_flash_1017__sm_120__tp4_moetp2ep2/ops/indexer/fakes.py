# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fake (meta) implementations of the indexer's native ops (csrc/dsv41IndexSelectOp.cpp).

Imported by ``select.native_op`` only once the op is known to exist in the target library (registering a fake for
an op the library lacks would fail), so the target's ``fake_ops.py`` stays untouched.
"""

import torch

from tensorrt_llm._torch._experimental.modeling_v2._native import namespace_of

_NS = namespace_of(__name__)


@torch.library.register_fake(f"{_NS}::dsv41_index_select")
def _(score, out, lens=None, positions=None, pos_row0=0, cluster=1, threads=512, pdl=False):
    return None

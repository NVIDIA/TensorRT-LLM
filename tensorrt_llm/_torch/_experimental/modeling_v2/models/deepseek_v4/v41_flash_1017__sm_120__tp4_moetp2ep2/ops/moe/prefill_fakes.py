# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fake (meta) implementations of the routed-MoE prefill native ops (csrc/czieMoeMxPrefillOp.cpp).

Import this module from the target's ``fake_ops.py`` (``from .ops.moe import prefill_fakes  # noqa: F401``) once
csrc/czieMoeMxPrefill*.{h,cu,cpp} are in the build: the loader then checks that the library defines these ops.
All three ops write into caller-provided buffers and return nothing.
"""

import torch

from tensorrt_llm._torch._experimental.modeling_v2._native import namespace_of

# namespace_of maps a module of the target package to the target's torch namespace.
_NS = namespace_of(__name__)


@torch.library.register_fake(f"{_NS}::czie_moe_mx_w13")
def _(xq, xs, rows, tiles, n_tiles, w1, s1, w3, s3, wsel, hq, hs, limit):
    return None


@torch.library.register_fake(f"{_NS}::czie_moe_mx_w2_chunk")
def _(hq, hs, tiles, n_tiles, w2, s2, out, nb0, nbc):
    return None


@torch.library.register_fake(f"{_NS}::czie_moe_mx_prepare")
def _(w1, w3, w2):
    return None

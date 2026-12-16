# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fake (meta) implementations of the spec area's native ops (csrc/spec*), imported by the ModelCore's `fake_ops`
when the loader finds the ModelCore in the family library. The ops write caller-allocated outputs and return nothing."""

import torch

from tensorrt_llm._torch.modeling_v2._native import namespace_of

_NS = namespace_of(__name__)


def _returns_none(*args, **kwargs):
    return None


torch.library.register_fake(f"{_NS}::minimax_m31_dep_block_residual")(_returns_none)
torch.library.register_fake(f"{_NS}::minimax_m31_dep_block_emit")(_returns_none)
torch.library.register_fake(f"{_NS}::minimax_m31_dep_block_assemble")(_returns_none)
torch.library.register_fake(f"{_NS}::minimax_m31_dep_draft_decode_stats")(_returns_none)

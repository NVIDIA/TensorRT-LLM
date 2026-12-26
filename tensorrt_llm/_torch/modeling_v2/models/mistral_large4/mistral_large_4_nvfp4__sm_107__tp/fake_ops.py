# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fake implementations for all native C++ Torch operators of the Mistral Large 4 SM107 TP target.

Covers the key-sharded DSA histogram top-k ops (``ml4_dsa_hist_topk``,
``ml4_dsa_hist_shard_meta``) compiled into ``libth_modeling_v2_mistral_large4.so``.
"""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2._native import namespace_of

_NS = namespace_of(__name__)


def register_fakes(namespace: str = _NS) -> None:
    """Register Torch fake kernels for all SM107 TP native ops in ``namespace``."""

    @torch.library.register_fake(f"{namespace}::ml4_dsa_hist_topk")
    def _ml4_dsa_hist_topk(
        logits: torch.Tensor,
        kv_lens: torch.Tensor,
        out: torch.Tensor,
        comm_buffer: torch.Tensor,
        state: torch.Tensor,
        next_n: int,
        group_size: int,
    ) -> None:
        return None

    @torch.library.register_fake(f"{namespace}::ml4_dsa_hist_shard_meta")
    def _ml4_dsa_hist_shard_meta(
        kv_lens: torch.Tensor,
        block_table: torch.Tensor,
        shard_ctx: torch.Tensor,
        shard_block_table: torch.Tensor,
        group_size: int,
        rank: int,
        tokens_per_block: int,
    ) -> None:
        return None


register_fakes()

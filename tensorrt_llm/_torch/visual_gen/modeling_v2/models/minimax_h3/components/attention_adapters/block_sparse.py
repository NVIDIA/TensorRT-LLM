# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL block-sparse VSA adapter backed by ``catalog/attention/block_sparse_attention.py``."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm.visual_gen.args import AttentionConfig
from tensorrt_llm.visual_gen.sparse_attention import VideoSparseAttentionConfig

from .....catalog.attention import KeyPadding
from ...ops.vsa import H3VSARoutes
from .base import H3AdapterBase
from .runtime import H3AttentionRuntime


class H3BlockSparseAttention(H3AdapterBase):
    """CuTe DSL block-sparse attention adapter for FastH3 VSA."""

    accepted_inputs = frozenset({"routes"})

    @staticmethod
    def claims(attention_config: AttentionConfig) -> bool:
        return (
            attention_config.backend == "CUTEDSL"
            and isinstance(
                getattr(attention_config, "sparse_attention_config", None),
                VideoSparseAttentionConfig,
            )
            and getattr(attention_config, "quant_attention_config", None) is None
        )

    @staticmethod
    def key_padding(attention_config: AttentionConfig) -> KeyPadding:
        del attention_config
        return KeyPadding.NONE

    @staticmethod
    def check_device_support(device: torch.device | str) -> None:
        if torch.device(device).type == "cuda" and torch.cuda.is_available():
            from .....catalog.attention.block_sparse_attention import (
                is_block_sparse_attention_supported,
            )

            if not is_block_sparse_attention_supported(device):
                raise NotImplementedError(
                    "FastH3 CUTEDSL attention requires CuTe DSL on SM100, SM103, or SM107."
                )

    @classmethod
    def build(
        cls,
        config: DiffusionModelConfig,
        *,
        num_heads: int,
        head_dim: int,
        layer_idx: int,
        module_name: str,
        runtime: H3AttentionRuntime | None = None,
    ) -> H3BlockSparseAttention:
        """Construct ``H3BlockSparseAttention`` from a model config."""
        del config, layer_idx, module_name, runtime
        return cls(num_heads=num_heads, head_dim=head_dim)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        batch_size: int | None = None,
        seq_len: int | None = None,
        seq_len_kv: int | None = None,
        routes: H3VSARoutes | None = None,
    ) -> torch.Tensor:
        del batch_size, seq_len, seq_len_kv
        if not isinstance(routes, H3VSARoutes):
            raise ValueError("H3BlockSparseAttention requires H3VSARoutes.")
        from .....catalog.attention.block_sparse_attention import (
            block_sparse_attention,
            is_block_sparse_attention_supported,
        )

        if (
            q.dtype != k.dtype
            or q.dtype != v.dtype
            or not is_block_sparse_attention_supported(
                q.device, dtype=q.dtype, head_dim=q.shape[-1]
            )
        ):
            raise ValueError(
                "H3 CUTEDSL VSA requires matching FP16/BF16 tensors with head_dim=128 on SM100, SM103, or SM107."
            )
        selected = routes.selected
        metadata = routes.metadata
        batch, _, heads, _ = q.shape
        ntiles = metadata.sizes.numel()
        prefix = metadata.prefix_tiles
        # Prefix queries are dense; video queries retain the prefix plus selected video tiles.
        indices = torch.zeros((batch, heads, ntiles, ntiles), device=q.device, dtype=torch.int32)
        indices[:, :, :prefix] = torch.arange(ntiles, device=q.device, dtype=torch.int32)
        indices[:, :, prefix:, :prefix] = torch.arange(prefix, device=q.device, dtype=torch.int32)
        indices[:, :, prefix:, prefix : prefix + selected.shape[-1]] = selected[:, :, prefix:]
        counts = torch.full(
            (batch, heads, ntiles), prefix + selected.shape[-1], device=q.device, dtype=torch.int32
        )
        counts[:, :, :prefix] = ntiles
        # The kernel shares a route count across each pair of query tiles. Duplicate
        # boundary queries so dense and sparse groups each have an even tile count.
        query_tiles = list(range(prefix))
        if prefix % 2:
            query_tiles.append(prefix - 1)
        query_tiles.extend(range(prefix, ntiles))
        if (ntiles - prefix) % 2:
            query_tiles.append(ntiles - 1)
        query_tiles_t = torch.tensor(query_tiles, device=q.device)
        restore = torch.arange(ntiles, device=q.device)
        restore[prefix:] += prefix % 2
        queries = q.view(batch, ntiles, 64, heads, -1).index_select(1, query_tiles_t).flatten(1, 2)
        fine, _ = block_sparse_attention(
            *[x.transpose(1, 2).contiguous() for x in (queries, k, v)],
            q2k_idx=indices.index_select(2, query_tiles_t),
            q2k_num=counts.index_select(2, query_tiles_t),
            variable_block_sizes=metadata.sizes.to(torch.int32),
        )
        return (
            fine.transpose(1, 2)
            .reshape(batch, -1, 64, heads, q.shape[-1])
            .index_select(1, restore)
            .flatten(1, 2)
        )

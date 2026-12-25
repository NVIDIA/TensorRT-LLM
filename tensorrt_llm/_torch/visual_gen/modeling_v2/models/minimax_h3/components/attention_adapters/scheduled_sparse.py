# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-level wrapper switching between a dense and sparse H3 attention adapter by step."""

from __future__ import annotations

from typing import Any

import torch

from tensorrt_llm._torch.visual_gen.cuda_graph_runner import resolved_extra_key
from tensorrt_llm._torch.visual_gen.utils import Modality

from .base import H3AttentionAdapter, H3StepContext, filter_adapter_inputs
from .skip_softmax_threshold import dense_prefix


class H3ScheduledSparseAttention:
    """Route denoising steps to a dense child during the dense prefix and a sparse child after.

    Honors CUDA-graph ``sparse_attn_phase`` overrides (phase 0 = dense, phase 1 = sparse) before
    falling back to ``disabled_until_timestep``, keeping CuTe and TRTLLM sparse schedules aligned.
    """

    def __init__(
        self,
        *,
        dense: H3AttentionAdapter,
        sparse: H3AttentionAdapter,
        disabled_until_timestep: float,
    ) -> None:
        if dense.heads_first != sparse.heads_first:
            raise ValueError(
                "H3ScheduledSparseAttention requires matching heads_first layouts for dense "
                f"({type(dense).__name__}) and sparse ({type(sparse).__name__}) children."
            )
        self.dense = dense
        self.sparse = sparse
        self.disabled_until_timestep = disabled_until_timestep
        self.num_heads = getattr(sparse, "num_heads", getattr(dense, "num_heads", 0))
        self.head_dim = getattr(sparse, "head_dim", getattr(dense, "head_dim", 0))
        self.heads_first = sparse.heads_first
        self.accepted_inputs: frozenset[str] = (
            frozenset({"timestep"}) | dense.accepted_inputs | sparse.accepted_inputs
        )

    def support_fused_qkv(self) -> bool:
        return self.dense.support_fused_qkv() and self.sparse.support_fused_qkv()

    @torch.compiler.disable
    def _use_dense_by_step(self, timestep: object) -> bool:
        phase = resolved_extra_key("sparse_attn_phase")
        if phase is not None:
            return phase == 0
        return dense_prefix(timestep, self.disabled_until_timestep)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None = None,
        v: torch.Tensor | None = None,
        *,
        batch_size: int | None = None,
        seq_len: int | None = None,
        seq_len_kv: int | None = None,
        timestep: torch.Tensor | float | None = None,
        valid_seq_len: int | None = None,
        discard_padded_queries: bool = False,
        key_padding_mask: torch.Tensor | None = None,
        token_tags: torch.Tensor | Modality | None = None,
        routes: object = None,
        step_context: H3StepContext | None = None,
    ) -> torch.Tensor:
        target = self.dense if self._use_dense_by_step(timestep) else self.sparse
        geo: dict[str, Any] = {}
        if batch_size is not None:
            geo["batch_size"] = batch_size
        if seq_len is not None:
            geo["seq_len"] = seq_len
        if seq_len_kv is not None:
            geo["seq_len_kv"] = seq_len_kv
        optional = filter_adapter_inputs(
            target,
            {
                "timestep": timestep,
                "valid_seq_len": valid_seq_len,
                "discard_padded_queries": discard_padded_queries,
                "key_padding_mask": key_padding_mask,
                "token_tags": token_tags,
                "routes": routes,
                "step_context": step_context,
            },
        )
        return target.forward(q, k, v, **geo, **optional)

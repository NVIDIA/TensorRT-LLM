# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Weight table and SM103 TEP4/TEP8 performance packing helpers.

Extends the shared TEP weight table with fused/sharded DSpark draft layouts:
- ``draft_w13`` concatenating ``w1`` and ``w3`` for single-GEMM draft SwiGLU;
- K-sharded ``draft_target_projection`` across TP ranks;
- Vocab-sharded ``draft_markov_output`` for vocab-parallel RNN-Markov drafting.
"""

from __future__ import annotations

from types import SimpleNamespace

from ..weight_table import W, draft_layers, shard_rows, stack
from ..weights_tep import MistralLarge4TepWeights


class MistralLarge4Sm103TepWeights(MistralLarge4TepWeights):
    """SM103 TEP4/TEP8 weight table with fused/sharded DSpark draft layouts."""

    DRAFT_WEIGHTS: tuple[W, ...] = tuple(
        entry
        for entry in MistralLarge4TepWeights.DRAFT_WEIGHTS
        if entry.name
        not in ("draft_w1", "draft_w3", "draft_target_projection", "draft_markov_output")
    ) + (
        W(
            "draft_w13",
            lambda d: (2 * d.dense_inter, d.hidden),
            stack(
                ("{p}.feed_forward.w1.weight", lambda d: (slice(0, d.dense_inter),)),
                (
                    "{p}.feed_forward.w3.weight",
                    lambda d: (slice(d.dense_inter, 2 * d.dense_inter),),
                ),
                prefix="mtp_dspark.backbone.layers",
            ),
            layers=draft_layers,
            shard=shard_rows(lambda d: d.draft_tp_rank * d.dense_inter, lambda d: d.dense_inter),
        ),
        W(
            "draft_target_projection",
            lambda d: (d.hidden, d.draft_target_proj_k),
            "mtp_dspark.backbone.target_projection.weight",
            layers=None,
            shard=lambda d: (
                (
                    lambda e: e[
                        :,
                        d.draft_tp_rank * d.draft_target_proj_k : (d.draft_tp_rank + 1)
                        * d.draft_target_proj_k,
                    ]
                )
                if d.draft_split_target_proj
                else None
            ),
        ),
        W(
            "draft_markov_output",
            lambda d: (d.draft_markov_out_vocab, d.draft_rank),
            "mtp_dspark.autoregressive_head.output.weight",
            layers=None,
            shard=lambda d: (
                (
                    lambda e: e[
                        d.draft_tp_rank * d.draft_markov_out_vocab : (d.draft_tp_rank + 1)
                        * d.draft_markov_out_vocab
                    ]
                )
                if d.draft_shard_markov_out
                else None
            ),
        ),
    )

    def dims(self, core) -> SimpleNamespace:
        d = super().dims(core)
        tp = d.tp_size
        draft_k_total = d.hidden * d.draft_capture_layers
        draft_split_target_proj = tp > 1 and draft_k_total > 0 and draft_k_total % tp == 0
        draft_target_proj_k = draft_k_total // tp if draft_split_target_proj else draft_k_total
        draft_shard_markov_out = tp > 1 and d.vocab % tp == 0
        draft_markov_out_vocab = d.vocab // tp if draft_shard_markov_out else d.vocab
        return SimpleNamespace(
            **vars(d),
            draft_split_target_proj=draft_split_target_proj,
            draft_target_proj_k=draft_target_proj_k,
            draft_shard_markov_out=draft_shard_markov_out,
            draft_markov_out_vocab=draft_markov_out_vocab,
        )


MODEL_WEIGHTS = MistralLarge4Sm103TepWeights()

__all__ = ["MODEL_WEIGHTS", "MistralLarge4Sm103TepWeights", "MistralLarge4TepWeights"]

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Weight table and SM107 TP4/TP8/TP16 performance packing helpers.

Extends the shared TP weight table with SM107-specific performance layouts:
- ``draft_w13`` concatenating ``w1`` and ``w3`` for single-GEMM draft SwiGLU;
- K-sharded ``draft_target_projection`` across TP ranks;
- Vocab-sharded ``draft_markov_output`` for vocab-parallel RNN-Markov drafting;
- Contiguous bf16 ``v_b`` (``[heads, 128, 512]``) preparation for ``cute_dsl_ds_mla_sparse_decode_vup``;
- Fail-closed Paradigm-B Rubin uGPU VMM placement (:func:`place_target_ugpu_weights`).
"""

from __future__ import annotations

from types import SimpleNamespace

import torch

from tensorrt_llm.logger import logger

from ..weight_table import W, draft_layers, shard_rows, stack
from ..weights_tp import MistralLarge4TpWeights


class MistralLarge4Sm107TpWeights(MistralLarge4TpWeights):
    """SM107 TP4/TP8/TP16 weight table with fused/sharded DSpark draft layouts."""

    DRAFT_WEIGHTS: tuple[W, ...] = tuple(
        entry
        for entry in MistralLarge4TpWeights.DRAFT_WEIGHTS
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


def prepare_decode_v_b(
    wkv_b: torch.Tensor, heads: int, nope: int, v_dim: int, kv_lora: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(v_b, v_b_t)`` for one layer's regrouped ``wkv_b`` parameter.

    ``v_b`` is pre-prepared once at load as contiguous, 16-byte aligned bf16
    ``[heads, v_dim, kv_lora]`` for ``cute_dsl_ds_mla_sparse_decode_vup`` so the decode
    hot path launches zero layout copies. ``v_b_t`` is its ``[heads, kv_lora, v_dim]`` view.
    """
    hn = heads * nope
    v_b = wkv_b[hn:].reshape(heads, v_dim, kv_lora).contiguous()
    return v_b, torch.transpose(v_b, 1, 2)


def place_target_ugpu_weights(
    layers: list[SimpleNamespace],
    *,
    moe_locality_mode: str = "none",
    gemv_ugpu: bool = False,
    device=None,
    max_batch_size: int | None = None,
    use_cuda_graph: bool = True,
) -> SimpleNamespace | None:
    """Place Target FP8 Linears and Routed MoE weights into Paradigm-B Rubin uGPU VMM memory.

    Fail-closed: raises explicitly if dual-domain VMM placement is required by the resolved
    mode and unavailable on ``device`` (never silently falls back to an unplaced slow path).
    Returns ``None`` only when ``moe_locality_mode`` resolves to ``"none"`` and
    ``gemv_ugpu=False``.
    """
    if moe_locality_mode == "none" and not gemv_ugpu:
        return None
    if not layers:
        return None
    from .ops.gemm.locality import (
        LocalityMap,
        required_moe_ctas_per_domain,
        resolve_moe_locality_mode,
    )
    from .ops.gemm.ml4_mx_gemv import prepare_ugpu_gemv_weight

    moe_layer = next((L.moe for L in layers if L.moe is not None), None)
    inter = moe_layer.fc1_w.shape[1] // 2 if moe_layer is not None else 0
    num_experts = moe_layer.fc1_w.shape[0] if moe_layer is not None else 128
    if moe_layer is None:
        resolved_moe_mode = "none"
        skip_reason = None
    else:
        resolved_moe_mode, skip_reason = resolve_moe_locality_mode(
            moe_locality_mode,
            inter,
            num_experts,
            max_batch_size=max_batch_size,
            use_cuda_graph=use_cuda_graph,
        )
    if skip_reason is not None:
        logger.info(f"[ML4 sm_107] Paradigm-B MoE uGPU skipped: {skip_reason}")

    if resolved_moe_mode == "none" and not gemv_ugpu:
        return None

    dev = layers[0].wq.device if device is None else torch.device(device)
    if dev.type != "cuda":
        raise RuntimeError(
            f"[ML4 sm_107] Paradigm-B uGPU placement requires a CUDA device, got {dev}"
        )
    auto_only = moe_locality_mode == "auto" and not gemv_ugpu
    try:
        lm = LocalityMap.get(dev)
    except RuntimeError as exc:
        if auto_only:
            logger.info(f"[ML4 sm_107] Paradigm-B MoE uGPU skipped on {dev}: {exc}")
            return None
        raise

    if resolved_moe_mode != "none":
        req_per_domain = required_moe_ctas_per_domain(lm.num_sms, shared=True)
        resolved_moe_mode, fallback_reason = resolve_moe_locality_mode(
            resolved_moe_mode,
            inter,
            num_experts,
            sms_per_domain=lm.sms_per_domain,
            required_per_domain=req_per_domain,
        )
        if fallback_reason is not None:
            if auto_only:
                logger.info(f"[ML4 sm_107] Paradigm-B MoE uGPU skipped on {dev}: {fallback_reason}")
                return None
            raise RuntimeError(
                f"[ML4 sm_107] Paradigm-B MoE uGPU unsupported on {dev}: {fallback_reason}"
            )

    for L in layers:
        if gemv_ugpu:
            L.wq_ugpu = prepare_ugpu_gemv_weight(L.wq, L.wq_s, lm)
            L.wo_ugpu = prepare_ugpu_gemv_weight(L.wo, L.wo_s, lm)
            if L.indexer is not None:
                L.indexer.wq_b_ugpu = prepare_ugpu_gemv_weight(L.indexer.wq_b, L.indexer.wq_b_s, lm)
            if L.moe is None:
                L.mlp_gu_ugpu = prepare_ugpu_gemv_weight(L.mlp_gu, L.mlp_gu_s, lm)
                L.mlp_dn_ugpu = prepare_ugpu_gemv_weight(L.mlp_dn, L.mlp_dn_s, lm)
        if L.moe is not None and resolved_moe_mode in ("n_split", "expert_half"):
            m = L.moe
            if resolved_moe_mode == "n_split":
                m.placed_fc1_w = lm.split_rows_padded(m.fc1_w, dim=1, mode="n_split")
                m.placed_fc1_s = lm.split_rows_padded(m.fc1_s, dim=1, mode="n_split")
                m.placed_fc2_w = lm.split_rows_padded(m.fc2_w, dim=1, mode="n_split")
                m.placed_fc2_s = lm.split_rows_padded(m.fc2_s, dim=1, mode="n_split")
            else:
                m.placed_fc1_w = lm.place_expert_half(m.fc1_w, allow_padded=False)
                m.placed_fc1_s = lm.place_expert_half(m.fc1_s, allow_padded=False)
                m.placed_fc2_w = lm.place_expert_half(m.fc2_w, allow_padded=False)
                m.placed_fc2_s = lm.place_expert_half(m.fc2_s, allow_padded=True)

    logger.info(
        f"[ML4 sm_107] Paradigm-B uGPU weights placed: moe={resolved_moe_mode}, "
        f"gemv_ugpu={gemv_ugpu}, domains={lm.n_domains}, sms_per_domain={lm.sms_per_domain}"
    )
    return SimpleNamespace(locality_map=lm, moe_locality_mode=resolved_moe_mode)


MODEL_WEIGHTS = MistralLarge4Sm107TpWeights()

__all__ = [
    "MODEL_WEIGHTS",
    "MistralLarge4Sm107TpWeights",
    "MistralLarge4TpWeights",
    "place_target_ugpu_weights",
    "prepare_decode_v_b",
]

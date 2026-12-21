# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unified Mapping-driven weight table: mistral-large-4-nvfp4 / sm_10x / default.

Text-only, speculation-off language model loader. The checkpoint is Mistral-native
(`consolidated-*.safetensors`, `layers.N.attention.wq`, ...) and ModelOpt `MIXED_PRECISION`:
the routed experts NVFP4, the other big linears FP8 128x128 block (`FP8_PB_WO`), everything
else bf16. Every rank is handed the whole checkpoint, and every split is derived from
`model_config.mapping`:

* **attention, dense MLP and shared expert** -- when `enable_attention_dp` is False, sharded
  over `tp_size` at `tp_rank`: `wq` by output rows and `wo` by input columns (`heads =
  num_attention_heads // tp_size`), `wkv_b` and MLA SSMax `s`/`b` by heads, and the dense
  layer's and shared expert's `w1`/`w3` by output rows and `w2` by input columns. When
  `enable_attention_dp` is True, replicated whole on every rank (`attn_tp_size = 1`,
  `attn_tp_rank = 0`).
* **routed experts** -- expert window `[expert_offset, expert_offset + local_experts)` with
  `local_experts = n_routed_experts // moe_ep_size` at `moe_ep_rank`, AND intermediate width
  slice `moe_inter = moe_intermediate_size // moe_tp_size` at `moe_tp_rank * moe_inter`:
  `w1`/`w3` codes and block scales by output rows `[Ir, Ir + I)`, `w2` codes by input bytes
  `[Ir/2, Ir/2 + I/2)` and block scales by columns `[Ir/16, Ir/16 + I/16)`. Covers pure EP
  (`tep4`, `dep4`: 32 experts x width 6144), pure MoE TP (`tp4`: 128 experts x width 1536),
  and mixed EP x MoE TP (`tp4` + `moe_tp=2, moe_ep=2`: 64 experts x width 3072) uniformly.
  At `moe_inter` in `{6144, 3072, 1536}`, FC1 has `2 * moe_inter` in `{12288, 6144, 3072}`
  rows and 384 scale columns, and FC2 has 6144 rows and `moe_inter // 16` in `{384, 192, 96}`
  scale columns -- every one an exact multiple of the 32-row block shuffle and the 128x4
  scale swizzle without padding.
* **lm_head** -- matches `LMHead.__init__` (`tensorrt_llm/_torch/modules/embedding.py`),
  which forces `tensor_parallel_mode = None` whenever `enable_attention_dp` is True (even when
  `enable_lm_head_tp_in_adp=True`, where spec heads slice `self.weight` dynamically in
  `forward`): whole (`None`) under attention DP, and vocab-parallel row slice
  `[tp_rank * vocab // tp_size, + vocab // tp_size)` under attention TP.
* **replicated** -- `wkv_a_with_mqa` and `kv_a_norm`, the whole DSA indexer, the router,
  the embedding, every norm, `lerope.alpha`, and the routed experts' per-tensor scalars
  (checked across all experts of each MoE layer).

Vision encoder tensors (`VISION_PREFIXES`) and DSpark draft tensors (`mtp_dspark.`) are
neither declared nor read; `expected_unconsumed` accounts for them alongside off-rank routed
experts so checkpoint coverage assertions hold exactly against the real checkpoint.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch

from ..weight_table import (
    ALL_LAYERS,
    BLOCK,
    E2M1_PER_BYTE,
    F8,
    F32,
    I32,
    NVFP4_BLOCK,
    U8,
    VISION_PREFIXES,
    MistralLarge4Weights,
    W,
    block_sf,
    checkpoint_dims,
    dense_layers,
    expert_window,
    fc1_codes,
    fc1_scales,
    fc2_codes,
    fc2_scales,
    fp8_linear,
    indexer_layers,
    moe_layers,
    nope_layers,
    nope_owners,
    owners,
    rope_layers,
    rope_owners,
    sf_words,
    shard_cols,
    shard_rows,
    shard_sf_cols,
    shared_scalar,
    stack,
    to_fp32,
    window_scalar,
)


def _attn_shard_rows(start, width):
    """Row slice under attention TP; whole tensor when attention is replicated (attention DP)."""

    def make(d):
        if d.attn_tp_size <= 1:
            return lambda e: e[...]
        return shard_rows(start, width)(d)

    return make


def _attn_shard_cols(start, width):
    """Column slice under attention TP; whole tensor when attention is replicated."""

    def make(d):
        if d.attn_tp_size <= 1:
            return lambda e: e[...]
        return shard_cols(start, width)(d)

    return make


def _attn_shard_sf_cols(start, width):
    """FP8 scale column slice under attention TP; whole tensor when attention is replicated."""

    def make(d):
        if d.attn_tp_size <= 1:
            return lambda e: e[...]
        return shard_sf_cols(start, width)(d)

    return make


def _regroup_kv_b(t: torch.Tensor, core) -> torch.Tensor:
    """This rank's `[heads * (k_nope + v), kv_lora]` rows, per-head `[k_nope | v]` ->
    `[heads * k_nope ; heads * v]`: the K-B operand, then the V-B one. k_nope is read off the
    slice: 64 on RoPE layers, 128 on NoPE layers."""
    cfg = core.model_config.pretrained_config
    mapping = core.model_config.mapping
    attn_tp = 1 if mapping.enable_attention_dp else mapping.tp_size
    heads = cfg.num_attention_heads // attn_tp
    v = cfg.v_head_dim
    t3 = t.reshape(heads, t.shape[0] // heads, t.shape[1])
    nope = t3.shape[1] - v
    return torch.cat(
        [t3[:, :nope, :].reshape(heads * nope, -1), t3[:, nope:, :].reshape(heads * v, -1)], dim=0
    ).contiguous()


def _mlp(module, inter, layers):
    """A SwiGLU MLP sharded over attention TP (whole under attention DP): `[w1 ; w3]` by output
    rows, gate first (the half order `flashinfer_silu_and_mul` reads), `w2` by input columns.
    Block scales follow on 128-block boundaries."""
    blocks = lambda d: inter(d) // BLOCK  # noqa: E731
    start = lambda d: d.attn_tp_rank * inter(d)  # noqa: E731
    b_start = lambda d: d.attn_tp_rank * blocks(d)  # noqa: E731
    p = "{p}." + module
    return (
        W(
            "mlp_gu",
            shape=lambda d: (2 * inter(d), d.hidden),
            dtype=F8,
            src=stack(
                (f"{p}.w1.weight", lambda d: (slice(0, inter(d)),)),
                (f"{p}.w3.weight", lambda d: (slice(inter(d), 2 * inter(d)),)),
            ),
            layers=layers,
            shard=_attn_shard_rows(start, inter),
        ),
        W(
            "mlp_gu_s",
            shape=lambda d: (sf_words(d.hidden), 2 * inter(d)),
            dtype=I32,
            src=stack(
                (f"{p}.w1.weight_scale", lambda d: (slice(None), slice(0, inter(d)))),
                (f"{p}.w3.weight_scale", lambda d: (slice(None), slice(inter(d), 2 * inter(d)))),
            ),
            transform=block_sf,
            layers=layers,
            shard=_attn_shard_rows(b_start, blocks),
        ),
        *fp8_linear(
            "mlp_dn",
            f"{p}.w2.weight",
            lambda d: d.hidden,
            inter,
            layers,
            w_shard=_attn_shard_cols(start, inter),
            s_shard=_attn_shard_sf_cols(b_start, blocks),
        ),
    )


def _kv_b(nope, layers):
    """`wkv_b`, this rank's heads, regrouped. Per-head rows are `nope(d) + v` wide."""
    width = lambda d: d.heads * (nope(d) + d.v_dim)  # noqa: E731
    return W(
        "wkv_b",
        shape=lambda d: (width(d), d.kv_lora),
        src="{p}.attention.wkv_b.weight",
        transform=_regroup_kv_b,
        layers=layers,
        shard=_attn_shard_rows(lambda d: d.attn_tp_rank * width(d), width),
    )


def _heads(width):
    """This rank's slice of a per-head axis of the given per-head width."""
    return _attn_shard_rows(
        lambda d: d.attn_tp_rank * d.heads * width(d), lambda d: d.heads * width(d)
    )


def _expert_rows():
    """This rank's intermediate-row slice of an expert's `w1`/`w3` (codes or block scales):
    `[moe_tp_rank * moe_inter, + moe_inter)` when `moe_tp_size > 1`, else whole."""

    def make(d):
        if d.moe_tp_size <= 1:
            return lambda e: e[...]
        return shard_rows(lambda d: d.moe_tp_rank * d.moe_inter, lambda d: d.moe_inter)(d)

    return make


def _expert_cols(per_column: int):
    """This rank's intermediate-column slice of an expert's `w2` (`per_column` inputs per column:
    2 for e2m1 codes, 16 for e4m3 block scales) when `moe_tp_size > 1`, else whole."""
    width = lambda d: d.moe_inter // per_column  # noqa: E731

    def make(d):
        if d.moe_tp_size <= 1:
            return lambda e: e[...]
        return shard_cols(lambda d: d.moe_tp_rank * width(d), width)(d)

    return make


class MistralLarge4DefaultWeights(MistralLarge4Weights):
    """Unified Mapping-driven weight table for `mistral_large_4_nvfp4__sm_10x__default`.

    Text-only and speculation-off: declares neither vision tower nor DSpark draft weights.
    """

    WEIGHTS: tuple[W, ...] = (
        # --- MLA: every layer, KV owners only where marked ---
        W("attn_norm", shape=lambda d: (d.hidden,), src="{p}.attention_norm.weight"),
        # Per head `[nope 64 | rope 64]` on RoPE layers, 128 nope on NoPE layers: 128 either way.
        *fp8_linear(
            "wq",
            "{p}.attention.wq.weight",
            lambda d: d.heads * d.qk_dim,
            lambda d: d.hidden,
            ALL_LAYERS,
            w_shard=_heads(lambda d: d.qk_dim),
            s_shard=_heads(lambda d: d.qk_dim // BLOCK),
        ),
        W(
            "ssmax_s",
            shape=lambda d: (d.heads,),
            src="{p}.attention.ssmax_scaling.s",
            shard=_heads(lambda d: 1),
        ),
        W(
            "ssmax_b",
            shape=lambda d: (d.heads,),
            src="{p}.attention.ssmax_scaling.b",
            shard=_heads(lambda d: 1),
        ),
        # `[c_kv 512 | k_pe 64]` on RoPE owners; NoPE owners project the 512 latent alone.
        W(
            "wkv_a",
            shape=lambda d: (d.lat_dim, d.hidden),
            src="{p}.attention.wkv_a_with_mqa.weight",
            layers=rope_owners,
        ),
        W(
            "wkv_a",
            shape=lambda d: (d.kv_lora, d.hidden),
            src="{p}.attention.wkv_a_with_mqa.weight",
            layers=nope_owners,
        ),
        W(
            "kv_a_norm",
            shape=lambda d: (d.kv_lora,),
            src="{p}.attention.kv_a_norm.weight",
            layers=owners,
        ),
        # Every layer absorbs through its own `wkv_b`, KV sharers included.
        _kv_b(lambda d: d.nope, rope_layers),
        _kv_b(lambda d: d.qk_dim, nope_layers),
        *fp8_linear(
            "wo",
            "{p}.attention.wo.weight",
            lambda d: d.hidden,
            lambda d: d.heads * d.v_dim,
            ALL_LAYERS,
            w_shard=_attn_shard_cols(
                lambda d: d.attn_tp_rank * d.heads * d.v_dim, lambda d: d.heads * d.v_dim
            ),
            s_shard=_attn_shard_sf_cols(
                lambda d: d.attn_tp_rank * d.heads * d.v_dim // BLOCK,
                lambda d: d.heads * d.v_dim // BLOCK,
            ),
        ),
        W("ffn_norm", shape=lambda d: (d.hidden,), src="{p}.ffn_norm.weight"),
        # --- the DSA indexer: replicated, on the 'full' layers ---
        W(
            "ix_q_norm_w",
            shape=lambda d: (d.hidden,),
            src="{p}.attention.indexer.q_input_norm.weight",
            layers=indexer_layers,
        ),
        W(
            "ix_q_norm_b",
            shape=lambda d: (d.hidden,),
            src="{p}.attention.indexer.q_input_norm.bias",
            layers=indexer_layers,
        ),
        # Per head `[rope 64 | nope 64]`, the reverse of MLA's.
        *fp8_linear(
            "ix_wq_b",
            "{p}.attention.indexer.wq_b.weight",
            lambda d: d.idx_heads * d.idx_dim,
            lambda d: d.hidden,
            indexer_layers,
        ),
        # `[wk ; weights_proj]`: the key and the head weights, one GEMM.
        W(
            "ix_wk_wp",
            shape=lambda d: (d.idx_dim + d.idx_heads, d.hidden),
            src=stack(
                ("{p}.attention.indexer.wk.weight", lambda d: (slice(0, d.idx_dim),)),
                (
                    "{p}.attention.indexer.weights_proj.weight",
                    lambda d: (slice(d.idx_dim, d.idx_dim + d.idx_heads),),
                ),
            ),
            layers=indexer_layers,
        ),
        # fp32, as the fused key entry (LayerNorm in fp32) takes them.
        W(
            "ix_k_norm_w",
            shape=lambda d: (d.idx_dim,),
            dtype=F32,
            src="{p}.attention.indexer.k_norm.weight",
            transform=to_fp32,
            layers=indexer_layers,
        ),
        W(
            "ix_k_norm_b",
            shape=lambda d: (d.idx_dim,),
            dtype=F32,
            src="{p}.attention.indexer.k_norm.bias",
            transform=to_fp32,
            layers=indexer_layers,
        ),
        W(
            "ix_ssmax_s",
            shape=lambda d: (d.idx_heads,),
            src="{p}.attention.indexer.ssmax_scaling.s",
            layers=indexer_layers,
        ),
        W(
            "ix_ssmax_b",
            shape=lambda d: (d.idx_heads,),
            src="{p}.attention.indexer.ssmax_scaling.b",
            layers=indexer_layers,
        ),
        # --- the SwiGLU MLP: dense layer 0 and each MoE layer's shared expert ---
        *_mlp("feed_forward", lambda d: d.dense_inter, dense_layers),
        *_mlp("shared_experts", lambda d: d.shared_inter, moe_layers),
        # --- routing ---
        W(
            "router",
            shape=lambda d: (d.num_experts, d.hidden),
            src="{p}.gate.weight",
            layers=moe_layers,
        ),
        # --- this rank's routed experts, NVFP4: EP window x MoE TP width slice, `[w3 ; w1]`
        # as stored, then rearranged into the MoE runner's layout ---
        W(
            "fc1_w",
            shape=lambda d: (d.local_experts, 2 * d.moe_inter, d.hidden // E2M1_PER_BYTE),
            dtype=U8,
            src=expert_window(
                ("w3.weight", lambda d: (slice(0, d.moe_inter),)),
                ("w1.weight", lambda d: (slice(d.moe_inter, 2 * d.moe_inter),)),
            ),
            layers=moe_layers,
            shard=_expert_rows(),
            layout=fc1_codes,
        ),
        W(
            "fc1_s",
            shape=lambda d: (d.local_experts, 2 * d.moe_inter, d.hidden // NVFP4_BLOCK),
            dtype=F8,
            src=expert_window(
                ("w3.weight_scale", lambda d: (slice(0, d.moe_inter),)),
                ("w1.weight_scale", lambda d: (slice(d.moe_inter, 2 * d.moe_inter),)),
            ),
            layers=moe_layers,
            shard=_expert_rows(),
            layout=fc1_scales,
        ),
        W(
            "fc2_w",
            shape=lambda d: (d.local_experts, d.hidden, d.moe_inter // E2M1_PER_BYTE),
            dtype=U8,
            src=expert_window(("w2.weight", lambda d: ())),
            layers=moe_layers,
            shard=_expert_cols(E2M1_PER_BYTE),
            layout=fc2_codes,
        ),
        W(
            "fc2_s",
            shape=lambda d: (d.local_experts, d.hidden, d.moe_inter // NVFP4_BLOCK),
            dtype=F8,
            src=expert_window(("w2.weight_scale", lambda d: ())),
            layers=moe_layers,
            shard=_expert_cols(NVFP4_BLOCK),
            layout=fc2_scales,
        ),
        # Per-tensor scalars: the layer's one FC1 and one FC2 activation scale, and each local
        # expert's global weight scales (`w3`'s are `w1`'s).
        W(
            "isc1",
            shape=lambda d: (1,),
            dtype=F32,
            src=window_scalar("w1.input_scale", "w3.input_scale"),
            transform=shared_scalar,
            layers=moe_layers,
        ),
        W(
            "isc2",
            shape=lambda d: (1,),
            dtype=F32,
            src=window_scalar("w2.input_scale"),
            transform=shared_scalar,
            layers=moe_layers,
        ),
        W(
            "ws2_13",
            shape=lambda d: (d.local_experts,),
            dtype=F32,
            src=expert_window((("w1.weight_scale_2", "w3.weight_scale_2"), lambda d: ())),
            transform=shared_scalar,
            layers=moe_layers,
        ),
        W(
            "ws2_2",
            shape=lambda d: (d.local_experts,),
            dtype=F32,
            src=expert_window(("w2.weight_scale_2", lambda d: ())),
            layers=moe_layers,
        ),
        # --- not per-layer ---
        W("final_norm", shape=lambda d: (d.hidden,), src="norm.weight", layers=None),
        W("embed", shape=lambda d: (d.vocab, d.hidden), src="tok_embeddings.weight", layers=None),
        W(
            "lerope_alpha",
            shape=lambda d: (d.rope_dim // 2,),
            dtype=F32,
            src="lerope.alpha",
            transform=to_fp32,
            layers=None,
        ),
    )

    DRAFT_WEIGHTS: tuple[W, ...] = ()

    def lm_head_shard(self, d: SimpleNamespace):
        """Matches `LMHead.__init__`: whole under attention DP (including when
        `enable_lm_head_tp_in_adp=True`, as `LMHead` keeps full-vocab weights and slices
        dynamically in `forward`), vocab-parallel row slice over `tp_size` otherwise."""
        if not d.lm_head_tp or d.tp_size <= 1:
            return None
        rows = d.vocab // d.tp_size
        return shard_rows(lambda _: d.tp_rank * rows, lambda _: rows)(d)

    def expected_unconsumed(self, core, weights) -> dict[str, str]:
        """Account for off-rank routed experts, disabled DSpark draft weights, and ignored
        vision encoder/projector tensors."""
        keys = super().expected_unconsumed(core, weights)
        for k in weights.keys():
            if k.startswith(VISION_PREFIXES):
                keys[k] = "text-only target: vision encoder/projector not loaded"
            elif k.startswith("mtp_dspark."):
                keys[k] = "DSpark draft disabled"
        return keys

    def dims(self, core) -> SimpleNamespace:
        cfg = core.model_config.pretrained_config
        mapping = core.model_config.mapping
        attn_dp = bool(mapping.enable_attention_dp)
        attn_tp_size = 1 if attn_dp else mapping.tp_size
        attn_tp_rank = 0 if attn_dp else mapping.tp_rank
        # LMHead.__init__ forces tensor_parallel_mode=None under attention DP regardless of
        # enable_lm_head_tp_in_adp, so lm_head.weight is always full [vocab, hidden] in ADP.
        lm_head_tp = not attn_dp
        local_experts = cfg.n_routed_experts // mapping.moe_ep_size
        base = checkpoint_dims(core)
        # Text-only, speculation-off target: never declare vision or draft weights even when
        # the checkpoint config carries them.
        base["has_vision"] = False
        base["v_layers"] = 0
        base["draft_layers"] = 0
        return SimpleNamespace(
            **base,
            attn_dp=attn_dp,
            attn_tp_size=attn_tp_size,
            attn_tp_rank=attn_tp_rank,
            lm_head_tp=lm_head_tp,
            tp_size=mapping.tp_size,
            tp_rank=mapping.tp_rank,
            heads=cfg.num_attention_heads // attn_tp_size,
            dense_inter=cfg.intermediate_size // attn_tp_size,
            shared_inter=cfg.moe_intermediate_size * cfg.n_shared_experts // attn_tp_size,
            moe_tp_size=mapping.moe_tp_size,
            moe_tp_rank=mapping.moe_tp_rank,
            moe_ep_size=mapping.moe_ep_size,
            moe_ep_rank=mapping.moe_ep_rank,
            moe_inter=cfg.moe_intermediate_size // mapping.moe_tp_size,
            local_experts=local_experts,
            expert_offset=local_experts * mapping.moe_ep_rank,
        )


MODEL_WEIGHTS = MistralLarge4DefaultWeights()

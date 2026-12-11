# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dimensions, sharding, streaming safetensor loading, and post-load weight preparation
for ``hy4_flash_fp8__sm_103__unified``.

Handles all checkpoint-as-data transformations:
- BF16 ``*_scale_inv`` -> contiguous FP32 scales for ``fp8_blockwise_gemm`` and
  ``fp8_block_scale_moe_runner``.
- Stacked 3D ``experts.gate_up_proj`` & ``gate_up_proj_scale_inv`` ``[gate; up]`` ->
  ``[up; gate]`` (``[w3; w1]``) swap for ``fp8_block_scale_moe_runner``.
- Exact parallel sharding across ``tep2``, ``tp4``, ``tep4``, ``dep4``, and ``tep8``.
- Streaming chunked row-wise FP8 quantization of the 4 x 31.7 GB BF16 Engram tables into
  node-shared CUDA VMM host-NUMA pinned memory (66.1 GB/node, 0 GB GPU HBM, bit-exact to
  HF ``_fp8_round_trip``).
- Post-load transforms: ``kv_b_proj`` -> contiguous ``(w_uk, w_uv)`` split, dense/shared
  ``gate_up`` fusion, compressed indexer ``token_key`` + ``head_weight`` fusion, and
  keys-first Engram fused ``[key_0..3, value]`` projection + rank-0-only bias.
"""

from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Mapping, Optional

import torch
from safetensors import safe_open
from torch import nn

from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping as ParallelMapping

from .engram_host_table import EngramHostTable
from .ops.engram.engram_hash_lookback import (
    ENGRAM_LAYER_HEAD_VOCAB_SIZES,
    LOOKUP_TABLE_SIZE,
    PAD_ID,
    compute_head_offsets,
    draw_hash_multipliers,
)

#: Block edge for 128x128 FP8 weight scales.
FP8_BLOCK = 128
#: Default bundled DFly2 dense FFN width (verified against checkpoint safetensors).
DEFAULT_DFLY_INTERMEDIATE_SIZE = 9216
DEFAULT_DFLY_MASK_TOKEN_ID = 120009
DEFAULT_DFLY_TARGET_KV_LAYERS = (25, 29, 33, 37, 41)

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
_DFLY_LAYER_RE = re.compile(r"^(\d+)\.(.+)$")


@dataclass(frozen=True)
class Hy4FlashDims:
    """Resolved geometry and per-rank sharding of Hy4-Flash."""

    num_layers: int
    hidden_size: int
    vocab_size: int
    intermediate_size: int
    moe_intermediate_size: int
    routed_expert_hidden_size: int
    n_routed_experts: int
    num_experts_per_tok: int
    n_shared_experts: int
    routed_scaling_factor: float
    swiglu_limit: float

    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    sparse_num_heads: int
    swa_num_heads: int
    sliding_window: int

    index_topk: int
    index_n_heads: int
    index_head_dim: int
    compress_ratio: int
    group_topk: int

    hc_mult: int
    hc_magnitude: float
    hc_eps: float
    rms_norm_eps: float
    max_position_embeddings: int

    layer_types: tuple[str, ...]
    is_sparse_layer: tuple[bool, ...]
    is_moe_layer: tuple[bool, ...]
    engram_layer_ids_1based: tuple[int, ...]
    engram_layer_ids_0based: tuple[int, ...]
    engram_layer_to_slot: Mapping[int, int]
    engram_max_ngram_size: int
    engram_heads_per_ngram: int
    engram_head_dim: int
    engram_total_heads: int
    engram_pad_id: int
    engram_seed: int
    engram_primes: tuple[tuple[tuple[int, ...], ...], ...]
    image_token_id: int
    video_token_id: int

    # Parallel topology
    world_size: int
    rank: int
    local_rank: int
    local_world: int
    attn_dp: bool
    attn_tp: int
    attn_rank: int
    moe_tp: int
    moe_tp_rank: int
    moe_ep: int
    moe_ep_rank: int

    # Derived per-rank local sizes
    vocab_local: int
    vocab_start: int
    vocab_end: int
    local_num_experts: int
    local_expert_offset: int
    local_expert_inter: int
    local_dense_inter: int
    local_shared_inter: int
    engram_local_heads: int
    engram_head_start: int
    engram_head_end: int

    # Bundled DFly2 draft geometry
    dfly_num_layers: int
    dfly_intermediate_size: int
    dfly_local_inter: int
    dfly_hc_inter: int
    dfly_local_hc_inter: int
    dfly_mask_token_id: int
    dfly_target_kv_layers: tuple[int, ...]
    dfly_local_heads: int
    dfly_head_start: int
    dfly_head_end: int

    @classmethod
    def from_config(cls, pretrained_config: Any, mapping: ParallelMapping) -> "Hy4FlashDims":
        text = getattr(pretrained_config, "text_config", None) or pretrained_config

        num_layers = int(text.num_hidden_layers)
        hidden_size = int(text.hidden_size)
        vocab_size = int(text.vocab_size)
        intermediate_size = int(text.intermediate_size)
        moe_intermediate_size = int(text.moe_intermediate_size)
        routed_expert_hidden_size = int(getattr(text, "routed_expert_hidden_size", 1536))
        n_routed_experts = int(text.n_routed_experts)
        num_experts_per_tok = int(text.num_experts_per_tok)
        n_shared_experts = int(text.n_shared_experts)
        routed_scaling_factor = float(text.routed_scaling_factor)
        swiglu_limit = float(getattr(text, "swiglu_limit", 10.0))

        q_lora_rank = int(text.q_lora_rank)
        kv_lora_rank = int(text.kv_lora_rank)
        qk_nope_head_dim = int(text.qk_nope_head_dim)
        qk_rope_head_dim = int(text.qk_rope_head_dim)
        v_head_dim = int(text.v_head_dim)
        sparse_num_heads = int(text.num_attention_heads)
        swa_num_heads = int(getattr(text, "swa_num_attention_heads", 64))
        sliding_window = int(getattr(text, "sliding_window", 512))

        index_topk = int(getattr(text, "index_topk", 2048))
        index_n_heads = int(getattr(text, "index_n_heads", 16))
        index_head_dim = int(getattr(text, "index_head_dim", 128))
        compress_ratio = int(getattr(text, "compressed_indexer_compress_ratio", 4))
        group_topk = int(getattr(text, "compressed_indexer_group_topk", 512))

        hc_mult = int(getattr(text, "hc_mult", 4))
        hc_magnitude = float(getattr(text, "hc_magnitude", 2.0))
        hc_eps = float(getattr(text, "hc_eps", 1e-6))
        rms_norm_eps = float(getattr(text, "rms_norm_eps", 1e-5))
        max_position_embeddings = int(getattr(text, "max_position_embeddings", 1048576))

        raw_layer_types = getattr(text, "layer_types", None)
        if raw_layer_types is None:
            layer_types = tuple(
                "deepseek_sparse_attention"
                if i < 2 or (i - 1) % 4 == 0
                else "sliding_attention"
                for i in range(num_layers)
            )
        else:
            layer_types = tuple(str(lt) for lt in raw_layer_types[:num_layers])
        is_sparse_layer = tuple("sliding" not in lt.lower() for lt in layer_types)

        raw_mlp_types = getattr(text, "mlp_layer_types", None)
        if raw_mlp_types is None:
            first_k = int(getattr(text, "first_k_dense_replace", 1))
            is_moe_layer = tuple(i >= first_k for i in range(num_layers))
        else:
            is_moe_layer = tuple(str(mt).lower() != "dense" for mt in raw_mlp_types[:num_layers])

        raw_engram_ids = list(getattr(text, "engram_layer_ids", None) or [])
        # Keep only Engram layers that exist within num_layers (supports reduced-layer unit tests).
        engram_1based = tuple(int(lid) for lid in raw_engram_ids if 0 <= int(lid) - 1 < num_layers)
        engram_0based = tuple(lid - 1 for lid in engram_1based)
        engram_layer_to_slot = {l0: slot for slot, l0 in enumerate(engram_0based)}

        engram_max_ngram_size = int(getattr(text, "engram_max_ngram_size", 3))
        engram_heads_per_ngram = int(getattr(text, "engram_n_head_per_ngram", 8))
        engram_embed_per_ngram = int(getattr(text, "engram_n_embed_per_ngram", 768))
        engram_head_dim = engram_embed_per_ngram // engram_heads_per_ngram
        engram_total_heads = (engram_max_ngram_size - 1) * engram_heads_per_ngram
        engram_pad_id = int(getattr(text, "engram_pad_id", PAD_ID))
        engram_seed = int(getattr(text, "engram_seed", 0))

        raw_vocab_sizes = getattr(text, "engram_layer_head_vocab_sizes", None)
        if raw_vocab_sizes is not None:
            engram_primes = tuple(
                tuple(tuple(int(p) for p in order) for order in raw_vocab_sizes[str(lid)])
                for lid in engram_1based
            )
        else:
            engram_primes = ENGRAM_LAYER_HEAD_VOCAB_SIZES[: len(engram_1based)]

        image_token_id = int(getattr(pretrained_config, "image_token_id", 120120))
        video_token_id = int(getattr(pretrained_config, "video_token_id", 120124))

        attn_dp = bool(mapping.enable_attention_dp)
        attn_tp = 1 if attn_dp else int(mapping.tp_size)
        attn_rank = 0 if attn_dp else int(mapping.tp_rank)
        moe_tp = int(mapping.moe_tp_size)
        moe_tp_rank = int(mapping.moe_tp_rank)
        moe_ep = int(mapping.moe_ep_size)
        moe_ep_rank = int(mapping.moe_ep_rank)

        world_size = int(mapping.world_size)
        rank = int(mapping.rank)
        gpus_per_node = max(1, int(getattr(mapping, "gpus_per_node", world_size) or world_size))
        local_world = min(world_size, gpus_per_node)
        local_rank = int(getattr(mapping, "local_rank", rank % local_world))

        assert vocab_size % attn_tp == 0, f"vocab_size {vocab_size} % attn_tp {attn_tp} != 0"
        vocab_local = vocab_size // attn_tp
        vocab_start = attn_rank * vocab_local
        vocab_end = vocab_start + vocab_local

        assert n_routed_experts % moe_ep == 0
        local_num_experts = n_routed_experts // moe_ep
        local_expert_offset = moe_ep_rank * local_num_experts

        assert moe_intermediate_size % moe_tp == 0
        local_expert_inter = moe_intermediate_size // moe_tp

        assert intermediate_size % attn_tp == 0
        local_dense_inter = intermediate_size // attn_tp

        shared_total = moe_intermediate_size * n_shared_experts
        assert shared_total % attn_tp == 0
        local_shared_inter = shared_total // attn_tp

        assert engram_total_heads % attn_tp == 0
        engram_local_heads = engram_total_heads // attn_tp
        engram_head_start = attn_rank * engram_local_heads
        engram_head_end = engram_head_start + engram_local_heads

        raw_dfly_layers = getattr(pretrained_config, "dfly_num_hidden_layers", None)
        if raw_dfly_layers is None:
            raw_dfly_layers = getattr(text, "dfly_num_hidden_layers", 0)
        dfly_num_layers = int(raw_dfly_layers or 0)
        dfly_intermediate_size = int(
            getattr(pretrained_config, "dfly_intermediate_size", None)
            or getattr(text, "dfly_intermediate_size", None)
            or DEFAULT_DFLY_INTERMEDIATE_SIZE
        )
        assert dfly_intermediate_size % attn_tp == 0
        dfly_local_inter = dfly_intermediate_size // attn_tp
        dfly_hc_inter = int(
            getattr(pretrained_config, "dfly_hidden_correction_intermediate_size", None)
            or getattr(text, "dfly_hidden_correction_intermediate_size", None)
            or hidden_size
        )
        assert dfly_hc_inter % attn_tp == 0
        dfly_local_hc_inter = dfly_hc_inter // attn_tp
        dfly_mask_token_id = int(
            getattr(pretrained_config, "dfly_mask_token_id", None)
            or getattr(text, "dfly_mask_token_id", None)
            or DEFAULT_DFLY_MASK_TOKEN_ID
        )
        raw_dfly_kv = (
            getattr(pretrained_config, "dfly_target_kv_layers", None)
            or getattr(pretrained_config, "dfly_target_index_layer", None)
            or getattr(text, "dfly_target_kv_layers", None)
            or DEFAULT_DFLY_TARGET_KV_LAYERS
        )
        dfly_target_kv_layers = tuple(int(i) for i in raw_dfly_kv)
        assert sparse_num_heads % attn_tp == 0
        dfly_local_heads = sparse_num_heads // attn_tp
        dfly_head_start = attn_rank * dfly_local_heads
        dfly_head_end = dfly_head_start + dfly_local_heads

        return cls(
            num_layers=num_layers,
            hidden_size=hidden_size,
            vocab_size=vocab_size,
            intermediate_size=intermediate_size,
            moe_intermediate_size=moe_intermediate_size,
            routed_expert_hidden_size=routed_expert_hidden_size,
            n_routed_experts=n_routed_experts,
            num_experts_per_tok=num_experts_per_tok,
            n_shared_experts=n_shared_experts,
            routed_scaling_factor=routed_scaling_factor,
            swiglu_limit=swiglu_limit,
            q_lora_rank=q_lora_rank,
            kv_lora_rank=kv_lora_rank,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            v_head_dim=v_head_dim,
            sparse_num_heads=sparse_num_heads,
            swa_num_heads=swa_num_heads,
            sliding_window=sliding_window,
            index_topk=index_topk,
            index_n_heads=index_n_heads,
            index_head_dim=index_head_dim,
            compress_ratio=compress_ratio,
            group_topk=group_topk,
            hc_mult=hc_mult,
            hc_magnitude=hc_magnitude,
            hc_eps=hc_eps,
            rms_norm_eps=rms_norm_eps,
            max_position_embeddings=max_position_embeddings,
            layer_types=layer_types,
            is_sparse_layer=is_sparse_layer,
            is_moe_layer=is_moe_layer,
            engram_layer_ids_1based=engram_1based,
            engram_layer_ids_0based=engram_0based,
            engram_layer_to_slot=engram_layer_to_slot,
            engram_max_ngram_size=engram_max_ngram_size,
            engram_heads_per_ngram=engram_heads_per_ngram,
            engram_head_dim=engram_head_dim,
            engram_total_heads=engram_total_heads,
            engram_pad_id=engram_pad_id,
            engram_seed=engram_seed,
            engram_primes=engram_primes,
            image_token_id=image_token_id,
            video_token_id=video_token_id,
            world_size=world_size,
            rank=rank,
            local_rank=local_rank,
            local_world=local_world,
            attn_dp=attn_dp,
            attn_tp=attn_tp,
            attn_rank=attn_rank,
            moe_tp=moe_tp,
            moe_tp_rank=moe_tp_rank,
            moe_ep=moe_ep,
            moe_ep_rank=moe_ep_rank,
            vocab_local=vocab_local,
            vocab_start=vocab_start,
            vocab_end=vocab_end,
            local_num_experts=local_num_experts,
            local_expert_offset=local_expert_offset,
            local_expert_inter=local_expert_inter,
            local_dense_inter=local_dense_inter,
            local_shared_inter=local_shared_inter,
            engram_local_heads=engram_local_heads,
            engram_head_start=engram_head_start,
            engram_head_end=engram_head_end,
            dfly_num_layers=dfly_num_layers,
            dfly_intermediate_size=dfly_intermediate_size,
            dfly_local_inter=dfly_local_inter,
            dfly_hc_inter=dfly_hc_inter,
            dfly_local_hc_inter=dfly_local_hc_inter,
            dfly_mask_token_id=dfly_mask_token_id,
            dfly_target_kv_layers=dfly_target_kv_layers,
            dfly_local_heads=dfly_local_heads,
            dfly_head_start=dfly_head_start,
            dfly_head_end=dfly_head_end,
        )

    def local_heads(self, layer_idx: int) -> int:
        total = self.sparse_num_heads if self.is_sparse_layer[layer_idx] else self.swa_num_heads
        assert total % self.attn_tp == 0
        return total // self.attn_tp

    def head_slice(self, layer_idx: int) -> tuple[int, int]:
        h_local = self.local_heads(layer_idx)
        h0 = self.attn_rank * h_local
        return h0, h0 + h_local

    def is_fp8_attn_layer(self, layer_idx: int) -> bool:
        """Layer 0 is 100% BF16; layers 1..41 use 128x128 FP8 for q_b/linear_gate/o_proj."""
        return layer_idx > 0


def _param(shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> nn.Parameter:
    return nn.Parameter(torch.empty(shape, dtype=dtype, device=device), requires_grad=False)


class IndexerWeights(nn.Module):
    """Replicated compressed IndexPool weights for one sparse MLA layer."""

    def __init__(self, dims: Hy4FlashDims, device: torch.device) -> None:
        super().__init__()
        self.query_proj = _param(
            (dims.index_n_heads * dims.index_head_dim, dims.q_lora_rank), torch.bfloat16, device
        )
        self.token_key_proj = _param(
            (dims.index_head_dim, dims.hidden_size), torch.bfloat16, device
        )
        self.head_weight_proj = _param(
            (dims.index_n_heads, dims.hidden_size), torch.bfloat16, device
        )
        self.token_key_norm = _param((dims.index_head_dim,), torch.bfloat16, device)
        self.key_value_proj = _param(
            (dims.index_head_dim, dims.index_head_dim), torch.float32, device
        )
        self.key_gate_proj = _param(
            (dims.index_head_dim, dims.index_head_dim), torch.float32, device
        )
        self.key_norm = _param((dims.index_head_dim,), torch.float32, device)
        self.intra_group_ape = _param(
            (dims.compress_ratio, dims.index_head_dim), torch.float32, device
        )
        # Fused [token_key_proj; head_weight_proj] -> [144, 3072], built in post_load_weights.
        self.tk_hw_weight: Optional[torch.Tensor] = None

    def post_load(self) -> None:
        self.tk_hw_weight = torch.cat(
            [self.token_key_proj.data, self.head_weight_proj.data], dim=0
        ).contiguous()


class EngramLayerWeights(nn.Module):
    """Per-layer GPU projection/norm weights + pinned-host UVA FP8 table for one Engram layer."""

    def __init__(
        self, dims: Hy4FlashDims, layer_idx: int, slot: int, device: torch.device
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.slot = slot
        self.local_heads = dims.engram_local_heads
        self.head_dim = dims.engram_head_dim
        self.local_in_dim = self.local_heads * self.head_dim
        self.hidden_size = dims.hidden_size
        self.hc_mult = dims.hc_mult
        self.num_table_rows = sum(
            p for order in dims.engram_primes[slot] for p in order
        )

        self.lookup_per_head_norms = _param(
            (self.local_heads, self.head_dim), torch.bfloat16, device
        )
        # Keys-first fused KV projection: [key_0, key_1, key_2, key_3, value] -> [(hc+1)*H, local_in]
        self.fused_kv_weight = _param(
            ((self.hc_mult + 1) * self.hidden_size, self.local_in_dim), torch.bfloat16, device
        )
        # Rank-0 holds real bias, attn_rank > 0 holds zeros so TP AllReduce applies bias once.
        self.fused_kv_bias = _param(
            ((self.hc_mult + 1) * self.hidden_size,), torch.bfloat16, device
        )
        self.norm_key_weight = _param((self.hc_mult, self.hidden_size), torch.bfloat16, device)
        self.norm_query_weight = _param((self.hc_mult, self.hidden_size), torch.bfloat16, device)
        self.unified_pre_gamma = _param((self.hidden_size,), torch.bfloat16, device)
        self.unified_per_hc_scales = _param(
            (self.hc_mult, self.hidden_size), torch.bfloat16, device
        )

        self.host_table = EngramHostTable(
            rows=self.num_table_rows,
            head_dim=self.head_dim,
            device=device,
            layer_idx=layer_idx,
            local_rank=dims.local_rank,
            local_world=dims.local_world,
        )


class LayerWeights(nn.Module):
    """All weights for one Hy4-Flash decoder layer (iHC, MLA, optional IndexPool/Engram, FFN/MoE)."""

    def __init__(self, dims: Hy4FlashDims, layer_idx: int, device: torch.device) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.is_sparse = dims.is_sparse_layer[layer_idx]
        self.is_moe = dims.is_moe_layer[layer_idx]
        self.is_fp8_attn = dims.is_fp8_attn_layer(layer_idx)
        self.local_heads = dims.local_heads(layer_idx)

        h = dims.hidden_size
        hc = dims.hc_mult
        qk_dim = dims.qk_nope_head_dim + dims.qk_rope_head_dim
        v_dim = dims.v_head_dim
        q_out = self.local_heads * qk_dim
        g_out = self.local_heads * v_dim

        # iHC weights (FP32)
        self.hc_attn_fn = _param((2 * hc, hc * h), torch.float32, device)
        self.hc_attn_scale = _param((2,), torch.float32, device)
        self.hc_attn_base = _param((2 * hc,), torch.float32, device)
        self.hc_mlp_fn = _param((2 * hc, hc * h), torch.float32, device)
        self.hc_mlp_scale = _param((2,), torch.float32, device)
        self.hc_mlp_base = _param((2 * hc,), torch.float32, device)

        # Sandwich norms (BF16)
        self.input_layernorm = _param((h,), torch.bfloat16, device)
        self.post_proj_norm = _param((h,), torch.bfloat16, device)
        self.post_attention_layernorm = _param((h,), torch.bfloat16, device)
        self.post_mlp_norm = _param((h,), torch.bfloat16, device)

        # MLA projections
        self.q_a_proj = _param((dims.q_lora_rank, h), torch.bfloat16, device)
        self.q_a_layernorm = _param((dims.q_lora_rank,), torch.bfloat16, device)
        self.kv_a_proj = _param((dims.kv_lora_rank + dims.qk_rope_head_dim, h), torch.bfloat16, device)
        self.kv_a_layernorm = _param((dims.kv_lora_rank,), torch.bfloat16, device)
        self.kv_b_proj = _param(
            (self.local_heads * (dims.qk_nope_head_dim + v_dim), dims.kv_lora_rank),
            torch.bfloat16,
            device,
        )
        self.learnable_sink_param = _param((self.local_heads,), torch.float32, device)

        if self.is_fp8_attn:
            self.q_b_proj = _param((q_out, dims.q_lora_rank), torch.float8_e4m3fn, device)
            self.q_b_proj_scale = _param(
                (q_out // FP8_BLOCK, dims.q_lora_rank // FP8_BLOCK), torch.float32, device
            )
            self.linear_gate = _param((g_out, h), torch.float8_e4m3fn, device)
            self.linear_gate_scale = _param(
                (g_out // FP8_BLOCK, h // FP8_BLOCK), torch.float32, device
            )
            self.o_proj = _param((h, g_out), torch.float8_e4m3fn, device)
            self.o_proj_scale = _param(
                (h // FP8_BLOCK, g_out // FP8_BLOCK), torch.float32, device
            )
        else:
            self.q_b_proj = _param((q_out, dims.q_lora_rank), torch.bfloat16, device)
            self.q_b_proj_scale = None
            self.linear_gate = _param((g_out, h), torch.bfloat16, device)
            self.linear_gate_scale = None
            self.o_proj = _param((h, g_out), torch.bfloat16, device)
            self.o_proj_scale = None

        # Derived contiguous MLA absorption/expansion matrices (populated in post_load_weights)
        self.w_uk: Optional[torch.Tensor] = None
        self.w_uv: Optional[torch.Tensor] = None

        # Compressed IndexPool (sparse layers only)
        self.indexer: Optional[IndexerWeights] = (
            IndexerWeights(dims, device) if self.is_sparse else None
        )

        # Engram (layers 1, 11, 21, 31)
        engram_slot = dims.engram_layer_to_slot.get(layer_idx)
        self.engram: Optional[EngramLayerWeights] = (
            EngramLayerWeights(dims, layer_idx, engram_slot, device)
            if engram_slot is not None
            else None
        )

        # FFN / LatentMoE
        if not self.is_moe:
            # Layer 0 BF16 dense FFN: fused [gate; up] for flashinfer_silu_and_mul
            self.dense_gate_up = _param((2 * dims.local_dense_inter, h), torch.bfloat16, device)
            self.dense_down = _param((h, dims.local_dense_inter), torch.bfloat16, device)
        else:
            e_loc = dims.local_num_experts
            i_loc = dims.local_expert_inter
            lat = dims.routed_expert_hidden_size
            self.router_weight = _param((dims.n_routed_experts, h), torch.bfloat16, device)
            self.router_bias = _param((dims.n_routed_experts,), torch.float32, device)
            self.routed_down_proj = _param((lat, h), torch.bfloat16, device)
            self.routed_up_proj = _param((h, lat), torch.bfloat16, device)
            self.shared_gate_up = _param((2 * dims.local_shared_inter, h), torch.bfloat16, device)
            self.shared_down = _param((h, dims.local_shared_inter), torch.bfloat16, device)
            # Experts stored in [up; gate] ([w3; w1]) order with FP32 128x128 scales
            self.experts_gemm1 = _param((e_loc, 2 * i_loc, lat), torch.float8_e4m3fn, device)
            self.experts_gemm1_scale = _param(
                (e_loc, (2 * i_loc) // FP8_BLOCK, lat // FP8_BLOCK), torch.float32, device
            )
            self.experts_gemm2 = _param((e_loc, lat, i_loc), torch.float8_e4m3fn, device)
            self.experts_gemm2_scale = _param(
                (e_loc, lat // FP8_BLOCK, i_loc // FP8_BLOCK), torch.float32, device
            )

    def post_load(self, dims: Hy4FlashDims) -> None:
        kv_b = self.kv_b_proj.data.view(
            self.local_heads, dims.qk_nope_head_dim + dims.v_head_dim, dims.kv_lora_rank
        )
        self.w_uk = kv_b[:, : dims.qk_nope_head_dim, :].contiguous()
        self.w_uv = kv_b[:, dims.qk_nope_head_dim :, :].transpose(1, 2).contiguous()
        if self.indexer is not None:
            self.indexer.post_load()


def _copy_param(dst: nn.Parameter, src: torch.Tensor) -> None:
    if src.dtype != dst.dtype:
        src = src.to(dst.dtype)
    if src.device != dst.device:
        src = src.to(dst.device, non_blocking=False)
    dst.data.copy_(src)


def _load_one_dfly_key(
    key: str,
    rel: str,
    get_tensor,
    get_slice,
    dfly,
    dims: Hy4FlashDims,
    loaded: set[str],
) -> None:
    """Load one ``model.dfly_layers.*`` tensor into ``dfly`` (ignoring ``confidence_head.*``)."""
    if rel.startswith("confidence_head."):
        return
    if rel == "final_norm.weight":
        _copy_param(dfly.final_norm, get_tensor())
        loaded.add(key)
        return
    if rel == "mtp_fusion.enorm.weight":
        _copy_param(dfly.mtp_enorm, get_tensor())
        loaded.add(key)
        return
    if rel == "mtp_fusion.hnorm.weight":
        _copy_param(dfly.mtp_hnorm, get_tensor())
        loaded.add(key)
        return
    if rel == "mtp_fusion.eh_proj.weight":
        _copy_param(dfly.mtp_eh_proj, get_tensor())
        loaded.add(key)
        return
    if rel == "mtp_fusion.gate":
        _copy_param(dfly.mtp_gate, get_tensor())
        loaded.add(key)
        return
    if rel == "hidden_correction.hidden_norm.weight":
        _copy_param(dfly.hc_hidden_norm, get_tensor())
        loaded.add(key)
        return
    if rel == "hidden_correction.embed_norm.weight":
        _copy_param(dfly.hc_embed_norm, get_tensor())
        loaded.add(key)
        return

    hc_loc = dims.dfly_local_hc_inter
    c0 = dims.attn_rank * hc_loc
    c1 = c0 + hc_loc
    if rel == "hidden_correction.gate_proj.weight":
        sl = get_slice()
        dfly.hc_gate_up.data[:hc_loc].copy_(
            sl[c0:c1].to(dtype=torch.bfloat16, device=dfly.hc_gate_up.device)
        )
        loaded.add(key)
        return
    if rel == "hidden_correction.up_proj.weight":
        sl = get_slice()
        dfly.hc_gate_up.data[hc_loc:].copy_(
            sl[c0:c1].to(dtype=torch.bfloat16, device=dfly.hc_gate_up.device)
        )
        loaded.add(key)
        return
    if rel == "hidden_correction.down_proj.weight":
        sl = get_slice()
        _copy_param(dfly.hc_down, sl[:, c0:c1])
        loaded.add(key)
        return

    m = _DFLY_LAYER_RE.match(rel)
    if not m:
        return
    layer_idx = int(m.group(1))
    if layer_idx >= dfly.num_layers:
        return
    suffix = m.group(2)
    dl = dfly.layers[layer_idx]

    h0, h1 = dims.dfly_head_start, dims.dfly_head_end
    qk_dim = dims.qk_nope_head_dim + dims.qk_rope_head_dim
    v_dim = dims.v_head_dim
    kvb_h_dim = dims.qk_nope_head_dim + v_dim
    d_loc = dims.dfly_local_inter
    d0 = dims.attn_rank * d_loc
    d1 = d0 + d_loc
    sd0, sd1 = d0 // FP8_BLOCK, d1 // FP8_BLOCK
    s_loc = d_loc // FP8_BLOCK

    if suffix == "input_layernorm.weight":
        _copy_param(dl.input_layernorm, get_tensor())
        loaded.add(key)
        return
    if suffix == "post_attention_layernorm.weight":
        _copy_param(dl.post_attention_layernorm, get_tensor())
        loaded.add(key)
        return
    if suffix == "self_attn.post_proj_norm.weight":
        _copy_param(dl.post_proj_norm, get_tensor())
        loaded.add(key)
        return
    if suffix == "self_attn.q_a_proj.weight":
        _copy_param(dl.q_a_proj, get_tensor())
        loaded.add(key)
        return
    if suffix == "self_attn.q_a_layernorm.weight":
        _copy_param(dl.q_a_layernorm, get_tensor())
        loaded.add(key)
        return
    if suffix == "self_attn.kv_a_proj_with_mqa.weight":
        _copy_param(dl.kv_a_proj, get_tensor())
        loaded.add(key)
        return
    if suffix == "self_attn.kv_a_layernorm.weight":
        _copy_param(dl.kv_a_layernorm, get_tensor())
        loaded.add(key)
        return
    if suffix == "self_attn.kv_b_proj.weight":
        sl = get_slice()
        _copy_param(dl.kv_b_proj, sl[h0 * kvb_h_dim : h1 * kvb_h_dim])
        loaded.add(key)
        return
    if suffix == "self_attn.learnable_sink_param":
        # BF16 on disk -> cast to FP32 via _copy_param.
        _copy_param(dl.learnable_sink_param, get_tensor()[h0:h1])
        loaded.add(key)
        return
    if suffix == "self_attn.q_b_proj.weight":
        sl = get_slice()
        _copy_param(dl.q_b_proj, sl[h0 * qk_dim : h1 * qk_dim])
        loaded.add(key)
        return
    if suffix == "self_attn.q_b_proj.weight_scale_inv":
        s0, s1 = (h0 * qk_dim) // FP8_BLOCK, (h1 * qk_dim) // FP8_BLOCK
        _copy_param(dl.q_b_proj_scale, get_tensor()[s0:s1])
        loaded.add(key)
        return
    if suffix == "self_attn.linear_gate.weight":
        sl = get_slice()
        _copy_param(dl.linear_gate, sl[h0 * v_dim : h1 * v_dim])
        loaded.add(key)
        return
    if suffix == "self_attn.linear_gate.weight_scale_inv":
        s0, s1 = (h0 * v_dim) // FP8_BLOCK, (h1 * v_dim) // FP8_BLOCK
        _copy_param(dl.linear_gate_scale, get_tensor()[s0:s1])
        loaded.add(key)
        return
    if suffix == "self_attn.o_proj.weight":
        sl = get_slice()
        _copy_param(dl.o_proj, sl[:, h0 * v_dim : h1 * v_dim])
        loaded.add(key)
        return
    if suffix == "self_attn.o_proj.weight_scale_inv":
        s0, s1 = (h0 * v_dim) // FP8_BLOCK, (h1 * v_dim) // FP8_BLOCK
        _copy_param(dl.o_proj_scale, get_tensor()[:, s0:s1])
        loaded.add(key)
        return
    if suffix == "mlp.gate_proj.weight":
        sl = get_slice()
        dl.mlp_gate_up.data[:d_loc].copy_(
            sl[d0:d1].to(dtype=dl.mlp_gate_up.dtype, device=dl.mlp_gate_up.device)
        )
        loaded.add(key)
        return
    if suffix == "mlp.gate_proj.weight_scale_inv":
        dl.mlp_gate_up_scale.data[:s_loc].copy_(
            get_tensor()[sd0:sd1].to(dtype=torch.float32, device=dl.mlp_gate_up_scale.device)
        )
        loaded.add(key)
        return
    if suffix == "mlp.up_proj.weight":
        sl = get_slice()
        dl.mlp_gate_up.data[d_loc:].copy_(
            sl[d0:d1].to(dtype=dl.mlp_gate_up.dtype, device=dl.mlp_gate_up.device)
        )
        loaded.add(key)
        return
    if suffix == "mlp.up_proj.weight_scale_inv":
        dl.mlp_gate_up_scale.data[s_loc:].copy_(
            get_tensor()[sd0:sd1].to(dtype=torch.float32, device=dl.mlp_gate_up_scale.device)
        )
        loaded.add(key)
        return
    if suffix == "mlp.down_proj.weight":
        sl = get_slice()
        _copy_param(dl.mlp_down, sl[:, d0:d1])
        loaded.add(key)
        return
    if suffix == "mlp.down_proj.weight_scale_inv":
        _copy_param(dl.mlp_down_scale, get_tensor()[:, sd0:sd1])
        loaded.add(key)
        return


def _load_one_key(
    key: str,
    get_tensor,
    get_slice,
    core,
    lm_head_weight: nn.Parameter,
    dims: Hy4FlashDims,
    loaded: set[str],
    dfly=None,
) -> None:
    """Route and load one checkpoint key into ``core`` / ``lm_head_weight`` / optional ``dfly``."""
    if key.startswith("vit."):
        return
    if key.startswith("model.dfly_layers."):
        if dfly is not None:
            _load_one_dfly_key(
                key=key,
                rel=key[len("model.dfly_layers.") :],
                get_tensor=get_tensor,
                get_slice=get_slice,
                dfly=dfly,
                dims=dims,
                loaded=loaded,
            )
        return

    if key == "model.embed_tokens.weight":
        _copy_param(core.embed_tokens, get_tensor())
        loaded.add(key)
        return
    if key == "lm_head.weight":
        sl = get_slice()
        _copy_param(lm_head_weight, sl[dims.vocab_start : dims.vocab_end])
        loaded.add(key)
        return
    if key == "model.norm.weight":
        _copy_param(core.final_norm, get_tensor())
        loaded.add(key)
        return
    if key == "model.hc_head.hc_head_fn":
        _copy_param(core.hc_head_fn, get_tensor())
        loaded.add(key)
        return
    if key == "model.hc_head.hc_head_scale":
        _copy_param(core.hc_head_scale, get_tensor())
        loaded.add(key)
        return
    if key == "model.hc_head.hc_head_base":
        _copy_param(core.hc_head_base, get_tensor())
        loaded.add(key)
        return

    m = _LAYER_RE.match(key)
    if not m:
        return
    layer_idx = int(m.group(1))
    if layer_idx >= dims.num_layers:
        return
    suffix = m.group(2)
    lw: LayerWeights = core.layers[layer_idx]
    h0, h1 = dims.head_slice(layer_idx)
    qk_dim = dims.qk_nope_head_dim + dims.qk_rope_head_dim
    v_dim = dims.v_head_dim
    kvb_h_dim = dims.qk_nope_head_dim + v_dim

    # iHC
    if suffix == "hc_attn_layer.hc_pre.hc_fn":
        _copy_param(lw.hc_attn_fn, get_tensor())
        loaded.add(key)
        return
    if suffix == "hc_attn_layer.hc_pre.hc_scale":
        _copy_param(lw.hc_attn_scale, get_tensor())
        loaded.add(key)
        return
    if suffix == "hc_attn_layer.hc_pre.hc_base":
        _copy_param(lw.hc_attn_base, get_tensor())
        loaded.add(key)
        return
    if suffix == "hc_mlp_layer.hc_pre.hc_fn":
        _copy_param(lw.hc_mlp_fn, get_tensor())
        loaded.add(key)
        return
    if suffix == "hc_mlp_layer.hc_pre.hc_scale":
        _copy_param(lw.hc_mlp_scale, get_tensor())
        loaded.add(key)
        return
    if suffix == "hc_mlp_layer.hc_pre.hc_base":
        _copy_param(lw.hc_mlp_base, get_tensor())
        loaded.add(key)
        return

    # Sandwich norms
    if suffix == "input_layernorm.weight":
        _copy_param(lw.input_layernorm, get_tensor())
        loaded.add(key)
        return
    if suffix == "self_attn.post_proj_norm.weight":
        _copy_param(lw.post_proj_norm, get_tensor())
        loaded.add(key)
        return
    if suffix == "post_attention_layernorm.weight":
        _copy_param(lw.post_attention_layernorm, get_tensor())
        loaded.add(key)
        return
    if suffix in ("mlp.post_fc2_norm.weight", "mlp.combine_output_norm.weight"):
        _copy_param(lw.post_mlp_norm, get_tensor())
        loaded.add(key)
        return

    # MLA
    if suffix == "self_attn.q_a_proj.weight":
        _copy_param(lw.q_a_proj, get_tensor())
        loaded.add(key)
        return
    if suffix == "self_attn.q_a_layernorm.weight":
        _copy_param(lw.q_a_layernorm, get_tensor())
        loaded.add(key)
        return
    if suffix == "self_attn.kv_a_proj_with_mqa.weight":
        _copy_param(lw.kv_a_proj, get_tensor())
        loaded.add(key)
        return
    if suffix == "self_attn.kv_a_layernorm.weight":
        _copy_param(lw.kv_a_layernorm, get_tensor())
        loaded.add(key)
        return
    if suffix == "self_attn.kv_b_proj.weight":
        sl = get_slice()
        _copy_param(lw.kv_b_proj, sl[h0 * kvb_h_dim : h1 * kvb_h_dim])
        loaded.add(key)
        return
    if suffix == "self_attn.learnable_sink_param":
        _copy_param(lw.learnable_sink_param, get_tensor()[h0:h1])
        loaded.add(key)
        return
    if suffix == "self_attn.q_b_proj.weight":
        sl = get_slice()
        _copy_param(lw.q_b_proj, sl[h0 * qk_dim : h1 * qk_dim])
        loaded.add(key)
        return
    if suffix == "self_attn.q_b_proj.weight_scale_inv":
        assert lw.q_b_proj_scale is not None
        s0, s1 = (h0 * qk_dim) // FP8_BLOCK, (h1 * qk_dim) // FP8_BLOCK
        _copy_param(lw.q_b_proj_scale, get_tensor()[s0:s1])
        loaded.add(key)
        return
    if suffix == "self_attn.linear_gate.weight":
        sl = get_slice()
        _copy_param(lw.linear_gate, sl[h0 * v_dim : h1 * v_dim])
        loaded.add(key)
        return
    if suffix == "self_attn.linear_gate.weight_scale_inv":
        assert lw.linear_gate_scale is not None
        s0, s1 = (h0 * v_dim) // FP8_BLOCK, (h1 * v_dim) // FP8_BLOCK
        _copy_param(lw.linear_gate_scale, get_tensor()[s0:s1])
        loaded.add(key)
        return
    if suffix == "self_attn.o_proj.weight":
        sl = get_slice()
        _copy_param(lw.o_proj, sl[:, h0 * v_dim : h1 * v_dim])
        loaded.add(key)
        return
    if suffix == "self_attn.o_proj.weight_scale_inv":
        assert lw.o_proj_scale is not None
        s0, s1 = (h0 * v_dim) // FP8_BLOCK, (h1 * v_dim) // FP8_BLOCK
        _copy_param(lw.o_proj_scale, get_tensor()[:, s0:s1])
        loaded.add(key)
        return

    # Compressed IndexPool
    if suffix.startswith("self_attn.compressed_indexer."):
        assert lw.indexer is not None
        idx_leaf = suffix[len("self_attn.compressed_indexer.") :]
        idx_map = {
            "query_projection.weight": lw.indexer.query_proj,
            "token_key_projection.weight": lw.indexer.token_key_proj,
            "head_weight_projection.weight": lw.indexer.head_weight_proj,
            "token_key_norm.weight": lw.indexer.token_key_norm,
            "key_value_projection.weight": lw.indexer.key_value_proj,
            "key_gate_projection.weight": lw.indexer.key_gate_proj,
            "key_norm.weight": lw.indexer.key_norm,
            "intra_group_ape": lw.indexer.intra_group_ape,
        }
        if idx_leaf in idx_map:
            _copy_param(idx_map[idx_leaf], get_tensor())
            loaded.add(key)
        return

    # Layer 0 dense FFN
    if not lw.is_moe:
        d0 = dims.attn_rank * dims.local_dense_inter
        d1 = d0 + dims.local_dense_inter
        if suffix == "mlp.gate_proj.weight":
            sl = get_slice()
            lw.dense_gate_up.data[: dims.local_dense_inter].copy_(
                sl[d0:d1].to(dtype=torch.bfloat16, device=lw.dense_gate_up.device)
            )
            loaded.add(key)
            return
        if suffix == "mlp.up_proj.weight":
            sl = get_slice()
            lw.dense_gate_up.data[dims.local_dense_inter :].copy_(
                sl[d0:d1].to(dtype=torch.bfloat16, device=lw.dense_gate_up.device)
            )
            loaded.add(key)
            return
        if suffix == "mlp.down_proj.weight":
            sl = get_slice()
            _copy_param(lw.dense_down, sl[:, d0:d1])
            loaded.add(key)
            return

    # Layers 1..41 LatentMoE + shared expert
    if lw.is_moe:
        s0 = dims.attn_rank * dims.local_shared_inter
        s1 = s0 + dims.local_shared_inter
        if suffix == "mlp.gate.weight":
            _copy_param(lw.router_weight, get_tensor())
            loaded.add(key)
            return
        if suffix == "mlp.gate.e_score_correction_bias":
            _copy_param(lw.router_bias, get_tensor())
            loaded.add(key)
            return
        if suffix == "mlp.routed_expert_down_proj.weight":
            _copy_param(lw.routed_down_proj, get_tensor())
            loaded.add(key)
            return
        if suffix == "mlp.routed_expert_up_proj.weight":
            _copy_param(lw.routed_up_proj, get_tensor())
            loaded.add(key)
            return
        if suffix == "mlp.shared_experts.gate_proj.weight":
            sl = get_slice()
            lw.shared_gate_up.data[: dims.local_shared_inter].copy_(
                sl[s0:s1].to(dtype=torch.bfloat16, device=lw.shared_gate_up.device)
            )
            loaded.add(key)
            return
        if suffix == "mlp.shared_experts.up_proj.weight":
            sl = get_slice()
            lw.shared_gate_up.data[dims.local_shared_inter :].copy_(
                sl[s0:s1].to(dtype=torch.bfloat16, device=lw.shared_gate_up.device)
            )
            loaded.add(key)
            return
        if suffix == "mlp.shared_experts.down_proj.weight":
            sl = get_slice()
            _copy_param(lw.shared_down, sl[:, s0:s1])
            loaded.add(key)
            return

        e0 = dims.local_expert_offset
        e1 = e0 + dims.local_num_experts
        i0 = dims.moe_tp_rank * dims.local_expert_inter
        i1 = i0 + dims.local_expert_inter
        inter_full = dims.moe_intermediate_size
        if suffix == "mlp.experts.gate_up_proj":
            sl = get_slice()
            # Swap [gate; up] -> [up; gate] ([w3; w1]) for fp8_block_scale_moe_runner.
            local_gu = sl[e0:e1]
            gate_part = local_gu[:, i0:i1, :]
            up_part = local_gu[:, inter_full + i0 : inter_full + i1, :]
            swapped = torch.cat([up_part, gate_part], dim=1).contiguous()
            _copy_param(lw.experts_gemm1, swapped)
            loaded.add(key)
            return
        if suffix == "mlp.experts.gate_up_proj_scale_inv":
            sl = get_slice()
            local_gs = sl[e0:e1]
            si0, si1 = i0 // FP8_BLOCK, i1 // FP8_BLOCK
            si_full = inter_full // FP8_BLOCK
            gate_s = local_gs[:, si0:si1, :]
            up_s = local_gs[:, si_full + si0 : si_full + si1, :]
            swapped_s = torch.cat([up_s, gate_s], dim=1).to(torch.float32).contiguous()
            _copy_param(lw.experts_gemm1_scale, swapped_s)
            loaded.add(key)
            return
        if suffix == "mlp.experts.down_proj":
            sl = get_slice()
            local_dn = sl[e0:e1]
            _copy_param(lw.experts_gemm2, local_dn[:, :, i0:i1].contiguous())
            loaded.add(key)
            return
        if suffix == "mlp.experts.down_proj_scale_inv":
            sl = get_slice()
            local_ds = sl[e0:e1]
            si0, si1 = i0 // FP8_BLOCK, i1 // FP8_BLOCK
            _copy_param(lw.experts_gemm2_scale, local_ds[:, :, si0:si1].to(torch.float32).contiguous())
            loaded.add(key)
            return

    # Engram layer
    if suffix.startswith("engram_layer."):
        assert lw.engram is not None
        ew = lw.engram
        el = suffix[len("engram_layer.") :]
        c0 = dims.engram_head_start * dims.engram_head_dim
        c1 = dims.engram_head_end * dims.engram_head_dim
        h_dim = dims.hidden_size

        if el == "lookup_table":
            t = get_tensor().to(dtype=torch.int32, device=core.engram_lookup_table.device)
            core.engram_lookup_table.copy_(t)
            core._lookup_table_loaded = True
            loaded.add(key)
            return
        if el == "multi_head_embedding.embedding.weight":
            sl = get_slice()
            ew.host_table.fill_from_bf16(lambda lo, hi: sl[lo:hi])
            loaded.add(key)
            return
        if el.startswith("lookup_per_head_norms.") and el.endswith(".weight"):
            head = int(el.split(".")[1])
            local_h = head - dims.engram_head_start
            if 0 <= local_h < dims.engram_local_heads:
                ew.lookup_per_head_norms.data[local_h].copy_(
                    get_tensor().to(dtype=torch.bfloat16, device=ew.lookup_per_head_norms.device)
                )
            loaded.add(key)
            return
        if el.startswith("key_projs.") and el.endswith(".weight"):
            hc_i = int(el.split(".")[1])
            sl = get_slice()
            ew.fused_kv_weight.data[hc_i * h_dim : (hc_i + 1) * h_dim].copy_(
                sl[:, c0:c1].to(dtype=torch.bfloat16, device=ew.fused_kv_weight.device)
            )
            loaded.add(key)
            return
        if el.startswith("key_projs.") and el.endswith(".bias"):
            hc_i = int(el.split(".")[1])
            dst = ew.fused_kv_bias.data[hc_i * h_dim : (hc_i + 1) * h_dim]
            if dims.attn_rank == 0:
                dst.copy_(get_tensor().to(dtype=torch.bfloat16, device=dst.device))
            else:
                dst.zero_()
            loaded.add(key)
            return
        if el == "value_proj.weight":
            sl = get_slice()
            ew.fused_kv_weight.data[dims.hc_mult * h_dim :].copy_(
                sl[:, c0:c1].to(dtype=torch.bfloat16, device=ew.fused_kv_weight.device)
            )
            loaded.add(key)
            return
        if el == "value_proj.bias":
            dst = ew.fused_kv_bias.data[dims.hc_mult * h_dim :]
            if dims.attn_rank == 0:
                dst.copy_(get_tensor().to(dtype=torch.bfloat16, device=dst.device))
            else:
                dst.zero_()
            loaded.add(key)
            return
        if el.startswith("norm_key.") and el.endswith(".weight"):
            hc_i = int(el.split(".")[1])
            ew.norm_key_weight.data[hc_i].copy_(
                get_tensor().to(dtype=torch.bfloat16, device=ew.norm_key_weight.device)
            )
            loaded.add(key)
            return
        if el.startswith("norm_query.") and el.endswith(".weight"):
            hc_i = int(el.split(".")[1])
            ew.norm_query_weight.data[hc_i].copy_(
                get_tensor().to(dtype=torch.bfloat16, device=ew.norm_query_weight.device)
            )
            loaded.add(key)
            return
        if el == "unified_pre_gamma":
            _copy_param(ew.unified_pre_gamma, get_tensor())
            loaded.add(key)
            return
        if el.startswith("unified_per_hc_scales."):
            hc_i = int(el.split(".")[1])
            ew.unified_per_hc_scales.data[hc_i].copy_(
                get_tensor().to(dtype=torch.bfloat16, device=ew.unified_per_hc_scales.device)
            )
            loaded.add(key)
            return


def _expected_text_keys(dims: Hy4FlashDims) -> set[str]:
    keys = {
        "model.embed_tokens.weight",
        "lm_head.weight",
        "model.norm.weight",
        "model.hc_head.hc_head_fn",
        "model.hc_head.hc_head_scale",
        "model.hc_head.hc_head_base",
    }
    for i in range(dims.num_layers):
        p = f"model.layers.{i}"
        keys.update(
            {
                f"{p}.hc_attn_layer.hc_pre.hc_fn",
                f"{p}.hc_attn_layer.hc_pre.hc_scale",
                f"{p}.hc_attn_layer.hc_pre.hc_base",
                f"{p}.hc_mlp_layer.hc_pre.hc_fn",
                f"{p}.hc_mlp_layer.hc_pre.hc_scale",
                f"{p}.hc_mlp_layer.hc_pre.hc_base",
                f"{p}.input_layernorm.weight",
                f"{p}.post_attention_layernorm.weight",
                f"{p}.self_attn.post_proj_norm.weight",
                f"{p}.self_attn.q_a_proj.weight",
                f"{p}.self_attn.q_a_layernorm.weight",
                f"{p}.self_attn.kv_a_proj_with_mqa.weight",
                f"{p}.self_attn.kv_a_layernorm.weight",
                f"{p}.self_attn.kv_b_proj.weight",
                f"{p}.self_attn.learnable_sink_param",
                f"{p}.self_attn.q_b_proj.weight",
                f"{p}.self_attn.linear_gate.weight",
                f"{p}.self_attn.o_proj.weight",
            }
        )
        if dims.is_fp8_attn_layer(i):
            keys.update(
                {
                    f"{p}.self_attn.q_b_proj.weight_scale_inv",
                    f"{p}.self_attn.linear_gate.weight_scale_inv",
                    f"{p}.self_attn.o_proj.weight_scale_inv",
                }
            )
        if dims.is_sparse_layer[i]:
            ip = f"{p}.self_attn.compressed_indexer"
            keys.update(
                {
                    f"{ip}.query_projection.weight",
                    f"{ip}.token_key_projection.weight",
                    f"{ip}.head_weight_projection.weight",
                    f"{ip}.token_key_norm.weight",
                    f"{ip}.key_value_projection.weight",
                    f"{ip}.key_gate_projection.weight",
                    f"{ip}.key_norm.weight",
                    f"{ip}.intra_group_ape",
                }
            )
        if not dims.is_moe_layer[i]:
            keys.update(
                {
                    f"{p}.mlp.gate_proj.weight",
                    f"{p}.mlp.up_proj.weight",
                    f"{p}.mlp.down_proj.weight",
                    f"{p}.mlp.post_fc2_norm.weight",
                }
            )
        else:
            keys.update(
                {
                    f"{p}.mlp.combine_output_norm.weight",
                    f"{p}.mlp.gate.weight",
                    f"{p}.mlp.gate.e_score_correction_bias",
                    f"{p}.mlp.routed_expert_down_proj.weight",
                    f"{p}.mlp.routed_expert_up_proj.weight",
                    f"{p}.mlp.shared_experts.gate_proj.weight",
                    f"{p}.mlp.shared_experts.up_proj.weight",
                    f"{p}.mlp.shared_experts.down_proj.weight",
                    f"{p}.mlp.experts.gate_up_proj",
                    f"{p}.mlp.experts.gate_up_proj_scale_inv",
                    f"{p}.mlp.experts.down_proj",
                    f"{p}.mlp.experts.down_proj_scale_inv",
                }
            )
        if i in dims.engram_layer_to_slot:
            ep = f"{p}.engram_layer"
            keys.update(
                {
                    f"{ep}.lookup_table",
                    f"{ep}.multi_head_embedding.embedding.weight",
                    f"{ep}.value_proj.weight",
                    f"{ep}.value_proj.bias",
                    f"{ep}.unified_pre_gamma",
                }
            )
            for h_idx in range(dims.engram_total_heads):
                keys.add(f"{ep}.lookup_per_head_norms.{h_idx}.weight")
            for hc_idx in range(dims.hc_mult):
                keys.update(
                    {
                        f"{ep}.key_projs.{hc_idx}.weight",
                        f"{ep}.key_projs.{hc_idx}.bias",
                        f"{ep}.norm_key.{hc_idx}.weight",
                        f"{ep}.norm_query.{hc_idx}.weight",
                        f"{ep}.unified_per_hc_scales.{hc_idx}",
                    }
                )
    return keys


def _expected_dfly_keys(dfly) -> set[str]:
    prefix = "model.dfly_layers"
    keys = {
        f"{prefix}.final_norm.weight",
        f"{prefix}.mtp_fusion.enorm.weight",
        f"{prefix}.mtp_fusion.hnorm.weight",
        f"{prefix}.mtp_fusion.eh_proj.weight",
        f"{prefix}.mtp_fusion.gate",
        f"{prefix}.hidden_correction.hidden_norm.weight",
        f"{prefix}.hidden_correction.embed_norm.weight",
        f"{prefix}.hidden_correction.gate_proj.weight",
        f"{prefix}.hidden_correction.up_proj.weight",
        f"{prefix}.hidden_correction.down_proj.weight",
    }
    for i in range(dfly.num_layers):
        p = f"{prefix}.{i}"
        keys.update(
            {
                f"{p}.input_layernorm.weight",
                f"{p}.post_attention_layernorm.weight",
                f"{p}.self_attn.post_proj_norm.weight",
                f"{p}.self_attn.q_a_proj.weight",
                f"{p}.self_attn.q_a_layernorm.weight",
                f"{p}.self_attn.kv_a_proj_with_mqa.weight",
                f"{p}.self_attn.kv_a_layernorm.weight",
                f"{p}.self_attn.kv_b_proj.weight",
                f"{p}.self_attn.learnable_sink_param",
                f"{p}.self_attn.q_b_proj.weight",
                f"{p}.self_attn.q_b_proj.weight_scale_inv",
                f"{p}.self_attn.linear_gate.weight",
                f"{p}.self_attn.linear_gate.weight_scale_inv",
                f"{p}.self_attn.o_proj.weight",
                f"{p}.self_attn.o_proj.weight_scale_inv",
                f"{p}.mlp.gate_proj.weight",
                f"{p}.mlp.gate_proj.weight_scale_inv",
                f"{p}.mlp.up_proj.weight",
                f"{p}.mlp.up_proj.weight_scale_inv",
                f"{p}.mlp.down_proj.weight",
                f"{p}.mlp.down_proj.weight_scale_inv",
            }
        )
    return keys


def _finalize_engram_hash_tables(core) -> None:
    """Derive per-layer odd int64 multipliers, primes, and flat head offsets once lookup_table is loaded."""
    dims: Hy4FlashDims = core.dims
    if not dims.engram_layer_ids_1based:
        return
    dev = core.embed_tokens.device
    compressed_vocab_size = int(core.engram_lookup_table.max().item()) + 1
    mults = draw_hash_multipliers(
        compressed_vocab_size=compressed_vocab_size,
        layer_ids=dims.engram_layer_ids_1based,
        ngram_size=dims.engram_max_ngram_size,
        seed=dims.engram_seed,
    )
    primes = torch.tensor(dims.engram_primes, dtype=torch.int64)
    offsets = compute_head_offsets(primes)
    core.engram_mults = mults.to(device=dev).contiguous()
    core.engram_primes = primes.to(device=dev).contiguous()
    core.engram_head_offsets = offsets.to(device=dev).contiguous()


def load_checkpoint_into_model(model, checkpoint_dir: str) -> None:
    """Stream safetensor shards from ``checkpoint_dir`` directly into ``model``."""
    core = model.model
    dims: Hy4FlashDims = core.dims
    lm_head_weight = model.lm_head.weight

    index_path = os.path.join(checkpoint_dir, "model.safetensors.index.json")
    single_path = os.path.join(checkpoint_dir, "model.safetensors")

    file_to_keys: dict[str, list[str]] = defaultdict(list)
    if os.path.isfile(index_path):
        with open(index_path, "r", encoding="utf-8") as fh:
            weight_map = json.load(fh)["weight_map"]
        for key, filename in weight_map.items():
            file_to_keys[filename].append(key)
    elif os.path.isfile(single_path):
        with safe_open(single_path, framework="pt", device="cpu") as sf:
            for key in sf.keys():
                file_to_keys["model.safetensors"].append(key)
    else:
        raise FileNotFoundError(
            f"No model.safetensors.index.json or model.safetensors found in {checkpoint_dir!r}"
        )

    loaded: set[str] = set()
    dfly = getattr(model, "dfly", None)
    vision_tower = getattr(model, "vision_tower", None)
    vit_tensors: dict[str, torch.Tensor] = {}
    for filename in sorted(file_to_keys):
        shard_path = os.path.join(checkpoint_dir, filename)
        with safe_open(shard_path, framework="pt", device="cpu") as sf:
            for key in file_to_keys[filename]:
                if key.startswith("vit."):
                    if vision_tower is not None:
                        vit_tensors[key] = sf.get_tensor(key)
                    continue
                _load_one_key(
                    key=key,
                    get_tensor=lambda k=key, f=sf: f.get_tensor(k),
                    get_slice=lambda k=key, f=sf: f.get_slice(k),
                    core=core,
                    lm_head_weight=lm_head_weight,
                    dims=dims,
                    loaded=loaded,
                    dfly=dfly,
                )

    expected = _expected_text_keys(dims)
    if dfly is not None:
        expected |= _expected_dfly_keys(dfly)
    missing = sorted(expected - loaded)
    if missing:
        raise RuntimeError(
            f"hy4_flash load_checkpoint missing {len(missing)} required keys "
            f"(first 10: {missing[:10]})"
        )

    vit_loaded = 0
    if vision_tower is not None:
        vit_loaded = vision_tower.load_vit_weights(vit_tensors, strict=True)
        model._vit_weights_loaded = True

    _finalize_engram_hash_tables(core)
    if dims.rank == 0:
        modes = [
            f"L{l0}:{core.layers[l0].engram.host_table.mode}"
            for l0 in dims.engram_layer_ids_0based
        ]
        dfly_tag = f", dfly_layers={dfly.num_layers}" if dfly is not None else ""
        vit_tag = f", vit_tensors={vit_loaded}" if vision_tower is not None else ", vit=disabled"
        logger.info(
            f"[hy4_flash_fp8__sm_103__unified] loaded {len(loaded) + vit_loaded} tensors "
            f"(world={dims.world_size}, attn_tp={dims.attn_tp}, attn_dp={dims.attn_dp}, "
            f"moe_tp={dims.moe_tp}, moe_ep={dims.moe_ep}{dfly_tag}{vit_tag}; "
            f"engram host tables: {', '.join(modes)})"
        )


def load_state_dict_into_model(model, weights: Mapping[str, torch.Tensor]) -> None:
    """Load an in-memory checkpoint dict into ``model`` (used by unit tests and load_weights)."""
    core = model.model
    dims: Hy4FlashDims = core.dims
    lm_head_weight = model.lm_head.weight
    dfly = getattr(model, "dfly", None)
    vision_tower = getattr(model, "vision_tower", None)
    vit_tensors: dict[str, torch.Tensor] = {}
    loaded: set[str] = set()
    for key, tensor in weights.items():
        if key.startswith("vit."):
            if vision_tower is not None:
                vit_tensors[key] = tensor
            continue
        _load_one_key(
            key=key,
            get_tensor=lambda t=tensor: t,
            get_slice=lambda t=tensor: t,
            core=core,
            lm_head_weight=lm_head_weight,
            dims=dims,
            loaded=loaded,
            dfly=dfly,
        )
    expected = _expected_text_keys(dims)
    if dfly is not None:
        expected |= _expected_dfly_keys(dfly)
    missing = sorted(expected - loaded)
    if missing:
        raise RuntimeError(
            f"hy4_flash load_weights missing {len(missing)} required keys (first 10: {missing[:10]})"
        )
    if vision_tower is not None and vit_tensors:
        vision_tower.load_vit_weights(vit_tensors, strict=True)
        model._vit_weights_loaded = True
    _finalize_engram_hash_tables(core)


def load_dummy_weights(model) -> None:
    """Populate finite dummy weights and zeroed pinned-host Engram tables for LoadFormat.DUMMY."""
    core = model.model
    dims: Hy4FlashDims = core.dims
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.dtype == torch.float8_e4m3fn:
                param.view(torch.uint8).zero_()
            elif "norm" in name or "gamma" in name or "scale" in name:
                param.fill_(1.0)
            else:
                param.zero_()
        if dims.engram_layer_ids_0based:
            core.engram_lookup_table.copy_(
                torch.arange(
                    LOOKUP_TABLE_SIZE, dtype=torch.int32, device=core.engram_lookup_table.device
                )
            )
            core._lookup_table_loaded = True
            for l0 in dims.engram_layer_ids_0based:
                core.layers[l0].engram.host_table.fill_zeros()
    if getattr(model, "vision_tower", None) is not None:
        model._vit_weights_loaded = True
    _finalize_engram_hash_tables(core)

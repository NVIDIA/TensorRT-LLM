# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""SM103-shared checkpoint manifest, validation, and striped safetensors streaming.

This module intentionally does not import from ``mxfp4__sm_10x__default`` so that
``mxfp4__sm_10x__default`` stays isolated and unmodified while ``mxfp4__sm_103__tep``
and ``mxfp4__sm_103__dep`` share a single, self-contained checkpoint I/O path.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from tensorrt_llm._torch.configs.mistral_5_flash import Mistral5FlashConfig

from ..ops.moe.mxfp4_clamped_relu2 import (
    MMA_TILE_MN,
    MX_BLOCK_SIZE,
    VALUES_PER_BYTE,
    PackedMxfp4Experts,
    _round_up,
    linear_to_mma_scales,
    pack_mxfp4_expert_weights,
)
from ..vision import VISION_WEIGHT_PREFIXES, required_vision_weight_keys

_WARM_CHUNK_BYTES = 64 << 20
_WARM_STRIPE_ALIGN = 1 << 20


@dataclass(frozen=True)
class TensorSpec:
    """Expected checkpoint tensor shape and safetensors dtype tag."""

    shape: tuple[int, ...]
    dtype: str


def row_slice(dim: int, rank: int, size: int) -> slice:
    """Return the contiguous slice owned by ``rank`` out of ``size`` shards."""
    if dim % size != 0:
        raise ValueError(f"Dimension {dim} is not divisible by shard size {size}.")
    chunk = dim // size
    return slice(rank * chunk, (rank + 1) * chunk)


def transpose_gdp_head_householder(
    tensor: torch.Tensor,
    num_heads: int,
    num_householder: int,
    *,
    tp_rank: int = 0,
    tp_size: int = 1,
) -> torch.Tensor:
    """Transpose a GDP parameter from ``(H, M, *rest)`` checkpoint layout to ``(M, H_local, *rest)``."""
    if num_heads % tp_size != 0:
        raise ValueError(f"num_heads ({num_heads}) must divide tp_size ({tp_size}).")
    total_hm = num_heads * num_householder
    if tensor.shape[0] % total_hm != 0:
        raise ValueError(f"Leading dimension {tensor.shape[0]} is not divisible by H*M={total_hm}.")
    inner_per_hm = tensor.shape[0] // total_hm
    trailing = tensor.shape[1:]
    heads_per_rank = num_heads // tp_size
    head_start = tp_rank * heads_per_rank
    head_end = head_start + heads_per_rank
    reshaped = tensor.reshape(num_heads, num_householder, inner_per_hm, *trailing)
    local = reshaped[head_start:head_end]
    transposed = local.transpose(0, 1).contiguous()
    return transposed.reshape(num_householder * heads_per_rank * inner_per_hm, *trailing)


def _add_wide_connection_specs(manifest: dict[str, TensorSpec], prefix: str, streams: int) -> None:
    manifest[f"{prefix}.reader.read_logit"] = TensorSpec((streams,), "BF16")
    manifest[f"{prefix}.writer.write_logit"] = TensorSpec((streams,), "BF16")
    manifest[f"{prefix}.writer.discount.retention_logit"] = TensorSpec((streams,), "BF16")


def _add_gdp_specs(
    manifest: dict[str, TensorSpec], sublayer_prefix: str, cfg: Mistral5FlashConfig
) -> None:
    h_dim = cfg.hidden_size
    n_heads = cfg.gdp_num_heads
    m = cfg.gdp_num_householder
    dk = cfg.gdp_key_head_dim
    dv = cfg.gdp_head_dim
    conv_k = cfg.gdp_conv_kernel
    v_width = n_heads * dv
    q_width = n_heads * dk
    k_width = n_heads * m * dk
    v_all_width = n_heads * m * dv

    manifest[f"{sublayer_prefix}attention_norm.weight"] = TensorSpec((h_dim,), "BF16")
    manifest[f"{sublayer_prefix}attention.wq.weight"] = TensorSpec((q_width, h_dim), "BF16")
    manifest[f"{sublayer_prefix}attention.wk.weight"] = TensorSpec((k_width, h_dim), "BF16")
    manifest[f"{sublayer_prefix}attention.wv.weight"] = TensorSpec((v_all_width, h_dim), "BF16")
    manifest[f"{sublayer_prefix}attention.wo_gate.weight"] = TensorSpec((v_width, h_dim), "BF16")
    manifest[f"{sublayer_prefix}attention.wo.weight"] = TensorSpec((h_dim, v_width), "BF16")
    manifest[f"{sublayer_prefix}attention.w_beta.weight"] = TensorSpec((n_heads * m, h_dim), "BF16")
    manifest[f"{sublayer_prefix}attention.w_decay.weight"] = TensorSpec((n_heads, h_dim), "BF16")
    manifest[f"{sublayer_prefix}attention.q_conv1d.weight"] = TensorSpec((q_width, conv_k), "BF16")
    manifest[f"{sublayer_prefix}attention.k_conv1d.weight"] = TensorSpec((k_width, conv_k), "BF16")
    manifest[f"{sublayer_prefix}attention.v_conv1d.weight"] = TensorSpec(
        (v_all_width, conv_k), "BF16"
    )
    manifest[f"{sublayer_prefix}attention.decay.A_log"] = TensorSpec((n_heads,), "BF16")
    manifest[f"{sublayer_prefix}attention.decay.dt_bias"] = TensorSpec((n_heads,), "BF16")
    manifest[f"{sublayer_prefix}attention.o_norm.weight"] = TensorSpec((v_width,), "BF16")


def _add_attention_specs(
    manifest: dict[str, TensorSpec],
    sublayer_prefix: str,
    cfg: Mistral5FlashConfig,
    *,
    has_indexer: bool,
) -> None:
    h_dim = cfg.hidden_size
    q_width = cfg.num_attention_heads * cfg.head_dim
    kv_width = cfg.num_key_value_heads * cfg.head_dim

    manifest[f"{sublayer_prefix}attention_norm.weight"] = TensorSpec((h_dim,), "BF16")
    manifest[f"{sublayer_prefix}attention.wq.weight"] = TensorSpec((q_width, h_dim), "BF16")
    manifest[f"{sublayer_prefix}attention.wk.weight"] = TensorSpec((kv_width, h_dim), "BF16")
    manifest[f"{sublayer_prefix}attention.wv.weight"] = TensorSpec((kv_width, h_dim), "BF16")
    manifest[f"{sublayer_prefix}attention.wo.weight"] = TensorSpec((h_dim, q_width), "BF16")
    if has_indexer and cfg.index_topk is not None:
        idx_h = cfg.index_n_heads
        idx_d = cfg.index_head_dim
        manifest[f"{sublayer_prefix}attention.indexer.q_input_norm.weight"] = TensorSpec(
            (h_dim,), "BF16"
        )
        manifest[f"{sublayer_prefix}attention.indexer.q_input_norm.bias"] = TensorSpec(
            (h_dim,), "BF16"
        )
        manifest[f"{sublayer_prefix}attention.indexer.wq_b.weight"] = TensorSpec(
            (idx_h * idx_d, h_dim), "BF16"
        )
        manifest[f"{sublayer_prefix}attention.indexer.wk.weight"] = TensorSpec(
            (idx_d, h_dim), "BF16"
        )
        manifest[f"{sublayer_prefix}attention.indexer.k_norm.weight"] = TensorSpec((idx_d,), "BF16")
        manifest[f"{sublayer_prefix}attention.indexer.k_norm.bias"] = TensorSpec((idx_d,), "BF16")
        manifest[f"{sublayer_prefix}attention.indexer.weights_proj.weight"] = TensorSpec(
            (idx_h, h_dim), "BF16"
        )


def _add_moe_specs(
    manifest: dict[str, TensorSpec],
    sublayer_prefix: str,
    cfg: Mistral5FlashConfig,
    *,
    include_shortcut: bool,
) -> None:
    h_dim = cfg.hidden_size
    latent = cfg.moe_latent_size
    inter = cfg.moe_intermediate_size
    shared_inter = cfg.moe_shared_expert_intermediate_size
    n_experts = cfg.n_routed_experts
    if latent % MX_BLOCK_SIZE != 0 or inter % MX_BLOCK_SIZE != 0:
        raise ValueError(
            f"MXFP4 block scaling requires moe_latent_size ({latent}) and "
            f"moe_intermediate_size ({inter}) divisible by {MX_BLOCK_SIZE}."
        )

    manifest[f"{sublayer_prefix}ffn_norm.weight"] = TensorSpec((h_dim,), "BF16")
    if include_shortcut:
        manifest[f"{sublayer_prefix}shortcut_moe_pre_norm.weight"] = TensorSpec((h_dim,), "BF16")
        manifest[f"{sublayer_prefix}shortcut_moe_reader.read_logit"] = TensorSpec(
            (cfg.wide_residual_num_streams,), "BF16"
        )
    manifest[f"{sublayer_prefix}gate.weight"] = TensorSpec((n_experts, h_dim), "BF16")
    manifest[f"{sublayer_prefix}router_biases"] = TensorSpec((n_experts,), "F32")
    manifest[f"{sublayer_prefix}routed_expert_down_proj.weight"] = TensorSpec(
        (latent, h_dim), "BF16"
    )
    manifest[f"{sublayer_prefix}routed_expert_norm.weight"] = TensorSpec((latent,), "BF16")
    manifest[f"{sublayer_prefix}routed_expert_up_proj.weight"] = TensorSpec((h_dim, latent), "BF16")
    manifest[f"{sublayer_prefix}shared_experts.w1.weight"] = TensorSpec(
        (shared_inter, h_dim), "BF16"
    )
    manifest[f"{sublayer_prefix}shared_experts.w2.weight"] = TensorSpec(
        (h_dim, shared_inter), "BF16"
    )

    for expert_idx in range(n_experts):
        ep = f"{sublayer_prefix}experts.{expert_idx}."
        manifest[f"{ep}w1.weight"] = TensorSpec((inter, latent // VALUES_PER_BYTE), "U8")
        manifest[f"{ep}w1.weight_scale"] = TensorSpec((inter, latent // MX_BLOCK_SIZE), "U8")
        manifest[f"{ep}w2.weight"] = TensorSpec((latent, inter // VALUES_PER_BYTE), "U8")
        manifest[f"{ep}w2.weight_scale"] = TensorSpec((latent, inter // MX_BLOCK_SIZE), "U8")


def _add_vision_specs(manifest: dict[str, TensorSpec], cfg: Mistral5FlashConfig) -> None:
    vision = cfg.vision_config
    if vision is None:
        return
    v_dim = vision.hidden_size
    v_inter = vision.intermediate_size
    h_dim = cfg.hidden_size
    merge_sq = vision.spatial_merge_size**2

    manifest["vision_encoder.patch_conv.weight"] = TensorSpec(
        (v_dim, vision.num_channels, vision.patch_size, vision.patch_size), "BF16"
    )
    manifest["vision_encoder.ln_pre.weight"] = TensorSpec((v_dim,), "BF16")
    for layer_idx in range(vision.num_hidden_layers):
        prefix = f"vision_encoder.transformer.layers.{layer_idx}."
        manifest[f"{prefix}attention_norm.weight"] = TensorSpec((v_dim,), "BF16")
        manifest[f"{prefix}attention.wq.weight"] = TensorSpec((v_dim, v_dim), "BF16")
        manifest[f"{prefix}attention.wk.weight"] = TensorSpec((v_dim, v_dim), "BF16")
        manifest[f"{prefix}attention.wv.weight"] = TensorSpec((v_dim, v_dim), "BF16")
        manifest[f"{prefix}attention.wo.weight"] = TensorSpec((v_dim, v_dim), "BF16")
        manifest[f"{prefix}ffn_norm.weight"] = TensorSpec((v_dim,), "BF16")
        manifest[f"{prefix}feed_forward.w1.weight"] = TensorSpec((v_inter, v_dim), "BF16")
        manifest[f"{prefix}feed_forward.w2.weight"] = TensorSpec((v_dim, v_inter), "BF16")
        manifest[f"{prefix}feed_forward.w3.weight"] = TensorSpec((v_inter, v_dim), "BF16")

    manifest["pre_mm_projector_norm.weight"] = TensorSpec((v_dim,), "BF16")
    manifest["patch_merger.merging_layer.weight"] = TensorSpec((v_dim, v_dim * merge_sq), "BF16")
    manifest["vision_language_adapter.w_in.weight"] = TensorSpec((h_dim, v_dim), "BF16")
    manifest["vision_language_adapter.w_out.weight"] = TensorSpec((h_dim, h_dim), "BF16")
    if vision.adapter_bias:
        manifest["vision_language_adapter.w_in.bias"] = TensorSpec((h_dim,), "BF16")
        manifest["vision_language_adapter.w_out.bias"] = TensorSpec((h_dim,), "BF16")


def build_checkpoint_manifest(
    cfg: Mistral5FlashConfig,
    *,
    include_vision: bool = True,
    include_mtp: bool = True,
) -> dict[str, TensorSpec]:
    """Build the expected safetensors key -> ``TensorSpec`` map for Mistral 5 Flash."""
    manifest: dict[str, TensorSpec] = {
        "tok_embeddings.weight": TensorSpec((cfg.vocab_size, cfg.hidden_size), "BF16"),
        "norm.weight": TensorSpec((cfg.hidden_size,), "BF16"),
        "wide_residual_readout.read_logit": TensorSpec((cfg.wide_residual_num_streams,), "BF16"),
        "output.weight": TensorSpec((cfg.vocab_size, cfg.hidden_size), "BF16"),
    }

    h_dim = cfg.hidden_size
    streams = cfg.wide_residual_num_streams
    for block_idx, (kind, sub_idx) in enumerate(zip(cfg.block_types, cfg.sublayer_indices)):
        prefix = f"layers.{sub_idx}."
        if kind == "linear_attention":
            _add_wide_connection_specs(manifest, f"{prefix}attention_connection", streams)
            _add_gdp_specs(manifest, prefix, cfg)
        elif kind == "mlp":
            _add_wide_connection_specs(manifest, f"{prefix}ffn_connection", streams)
            manifest[f"{prefix}ffn_norm.weight"] = TensorSpec((h_dim,), "BF16")
            manifest[f"{prefix}ffn.ffn.w1.weight"] = TensorSpec(
                (cfg.intermediate_size, h_dim), "BF16"
            )
            manifest[f"{prefix}ffn.ffn.w2.weight"] = TensorSpec(
                (h_dim, cfg.intermediate_size), "BF16"
            )
        elif kind == "shortcut_moe_gdp":
            _add_wide_connection_specs(manifest, f"{prefix}attention_connection", streams)
            _add_gdp_specs(manifest, prefix, cfg)
            _add_wide_connection_specs(manifest, f"{prefix}ffn_connection", streams)
            _add_moe_specs(manifest, prefix, cfg, include_shortcut=True)
        elif kind == "shortcut_moe_attn":
            _add_wide_connection_specs(manifest, f"{prefix}attention_connection", streams)
            _add_attention_specs(
                manifest,
                prefix,
                cfg,
                has_indexer=(cfg.index_sharing[block_idx] == "full"),
            )
            _add_wide_connection_specs(manifest, f"{prefix}ffn_connection", streams)
            _add_moe_specs(manifest, prefix, cfg, include_shortcut=True)
        else:
            raise ValueError(f"Unsupported block kind {kind!r} at block {block_idx}.")

    if include_mtp and cfg.mtp_num_hidden_layers > 0:
        manifest["mtp_linear.weight"] = TensorSpec((h_dim, 2 * h_dim), "BF16")
        manifest["mtp_norm.weight"] = TensorSpec((h_dim,), "BF16")
        manifest["mtp_norm_e.weight"] = TensorSpec((h_dim,), "BF16")
        manifest["mtp_norm_h.weight"] = TensorSpec((h_dim,), "BF16")
        for mtp_idx in range(cfg.mtp_num_hidden_layers):
            mtp_prefix = f"mtp_layers.{mtp_idx}."
            _add_attention_specs(
                manifest,
                mtp_prefix,
                cfg,
                has_indexer=(cfg.index_topk is not None),
            )
            _add_moe_specs(manifest, mtp_prefix, cfg, include_shortcut=False)

    if include_vision and cfg.vision_config is not None:
        _add_vision_specs(manifest, cfg)

    return manifest


def validate_checkpoint_keys(
    cfg: Mistral5FlashConfig,
    available_keys: set[str],
    *,
    disable_mm_encoder: bool = False,
    require_mtp: bool = False,
) -> tuple[set[str], set[str]]:
    """Verify strict checkpoint manifest coverage against available safetensors keys."""
    has_mtp_in_ckpt = any(key.startswith("mtp_") for key in available_keys)
    include_mtp = require_mtp or has_mtp_in_ckpt
    decoder_manifest = build_checkpoint_manifest(cfg, include_vision=False, include_mtp=include_mtp)
    decoder_keys = set(decoder_manifest.keys())

    vision_keys = (
        required_vision_weight_keys(
            cfg.vision_config.num_hidden_layers,
            adapter_bias=cfg.vision_config.adapter_bias,
        )
        if cfg.vision_config is not None
        else set()
    )

    present_vision = {key for key in available_keys if key.startswith(VISION_WEIGHT_PREFIXES)}
    if disable_mm_encoder:
        unexpected_vision = present_vision - vision_keys
        if unexpected_vision:
            sample = sorted(unexpected_vision)[:5]
            raise ValueError(f"Unexpected vision checkpoint keys: {sample}")
        skipped = present_vision
        expected_present = decoder_keys
        actual_decoder = available_keys - skipped
    else:
        skipped = set()
        expected_present = decoder_keys | (present_vision if present_vision else set())
        if present_vision and present_vision != vision_keys:
            missing_v = sorted(vision_keys - present_vision)[:5]
            extra_v = sorted(present_vision - vision_keys)[:5]
            raise ValueError(
                f"Incomplete vision checkpoint keys (missing={missing_v}, extra={extra_v})."
            )
        actual_decoder = available_keys

    missing = expected_present - actual_decoder
    extra = actual_decoder - expected_present
    if missing or extra:
        raise ValueError(
            f"Checkpoint manifest mismatch: missing={len(missing)} ({sorted(missing)[:5]}), "
            f"extra={len(extra)} ({sorted(extra)[:5]})."
        )
    return decoder_keys, skipped


def checkpoint_shards(checkpoint_dir: str | Path) -> tuple[Path, dict[str, str]]:
    """Return ``(directory, key -> shard filename)`` for a safetensors checkpoint directory."""
    directory = Path(checkpoint_dir)
    for candidate in (
        "consolidated.safetensors.index.json",
        "model.safetensors.index.json",
    ):
        index_path = directory / candidate
        if index_path.is_file():
            raw = json.loads(index_path.read_text())
            return directory, dict(raw["weight_map"])

    shards = sorted(directory.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No safetensors shards found in {directory}")
    weight_map: dict[str, str] = {}
    for shard in shards:
        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            weight_map.update(dict.fromkeys(handle.keys(), shard.name))
    return directory, weight_map


def _copy_tensor(dst: torch.nn.Parameter, src: torch.Tensor) -> None:
    dst.data.copy_(src.to(device=dst.device, dtype=dst.dtype))


def _copy_to_dst(dst: torch.Tensor, src: torch.Tensor, *, cast_fp32: bool = False) -> None:
    if cast_fp32:
        src = src.float()
    if src.dtype != dst.dtype:
        src = src.to(dtype=dst.dtype)
    dst.copy_(src, non_blocking=True)


def _load_connection(
    w: torch.nn.ParameterDict,
    weights: Mapping[str, torch.Tensor],
    src_prefix: str,
    dst_prefix: str,
) -> None:
    _copy_tensor(w[f"{dst_prefix}_read"], weights[f"{src_prefix}.reader.read_logit"].float())
    _copy_tensor(w[f"{dst_prefix}_write"], weights[f"{src_prefix}.writer.write_logit"].float())
    _copy_tensor(
        w[f"{dst_prefix}_retain"],
        weights[f"{src_prefix}.writer.discount.retention_logit"].float(),
    )


def _load_gdp_block(
    w: torch.nn.ParameterDict,
    weights: Mapping[str, torch.Tensor],
    src_prefix: str,
    dst_prefix: str,
    cfg: Mistral5FlashConfig,
    *,
    tp_rank: int,
    tp_size: int,
) -> None:
    n_heads = cfg.gdp_num_heads
    m = cfg.gdp_num_householder
    h_slice = row_slice(n_heads, tp_rank, tp_size)
    v_slice = row_slice(n_heads * cfg.gdp_head_dim, tp_rank, tp_size)
    q_slice = row_slice(n_heads * cfg.gdp_key_head_dim, tp_rank, tp_size)

    _copy_tensor(w[f"{dst_prefix}norm_in"], weights[f"{src_prefix}attention_norm.weight"])

    z_w = weights[f"{src_prefix}attention.wo_gate.weight"][v_slice]
    v_w = transpose_gdp_head_householder(
        weights[f"{src_prefix}attention.wv.weight"],
        n_heads,
        m,
        tp_rank=tp_rank,
        tp_size=tp_size,
    )
    k_w = transpose_gdp_head_householder(
        weights[f"{src_prefix}attention.wk.weight"],
        n_heads,
        m,
        tp_rank=tp_rank,
        tp_size=tp_size,
    )
    q_w = weights[f"{src_prefix}attention.wq.weight"][q_slice]
    beta_w = transpose_gdp_head_householder(
        weights[f"{src_prefix}attention.w_beta.weight"],
        n_heads,
        m,
        tp_rank=tp_rank,
        tp_size=tp_size,
    )
    dt_w = weights[f"{src_prefix}attention.w_decay.weight"][h_slice]
    _copy_tensor(w[f"{dst_prefix}gdp_in"], torch.cat((z_w, v_w, k_w, q_w, beta_w, dt_w), dim=0))

    v_conv = transpose_gdp_head_householder(
        weights[f"{src_prefix}attention.v_conv1d.weight"],
        n_heads,
        m,
        tp_rank=tp_rank,
        tp_size=tp_size,
    )
    k_conv = transpose_gdp_head_householder(
        weights[f"{src_prefix}attention.k_conv1d.weight"],
        n_heads,
        m,
        tp_rank=tp_rank,
        tp_size=tp_size,
    )
    q_conv = weights[f"{src_prefix}attention.q_conv1d.weight"][q_slice]
    _copy_tensor(w[f"{dst_prefix}gdp_conv"], torch.cat((v_conv, k_conv, q_conv), dim=0))

    _copy_tensor(
        w[f"{dst_prefix}gdp_a_log"],
        weights[f"{src_prefix}attention.decay.A_log"][h_slice].float(),
    )
    _copy_tensor(
        w[f"{dst_prefix}gdp_dt_bias"],
        weights[f"{src_prefix}attention.decay.dt_bias"][h_slice].float(),
    )
    _copy_tensor(
        w[f"{dst_prefix}gdp_norm"], weights[f"{src_prefix}attention.o_norm.weight"][v_slice]
    )
    _copy_tensor(w[f"{dst_prefix}gdp_out"], weights[f"{src_prefix}attention.wo.weight"][:, v_slice])


def _load_attention_block(
    w: torch.nn.ParameterDict,
    weights: Mapping[str, torch.Tensor],
    src_prefix: str,
    dst_prefix: str,
    cfg: Mistral5FlashConfig,
    *,
    has_indexer: bool,
    tp_rank: int,
    tp_size: int,
) -> None:
    q_slice = row_slice(cfg.num_attention_heads * cfg.head_dim, tp_rank, tp_size)
    _copy_tensor(w[f"{dst_prefix}norm_in"], weights[f"{src_prefix}attention_norm.weight"])
    wq = weights[f"{src_prefix}attention.wq.weight"][q_slice]
    wk = weights[f"{src_prefix}attention.wk.weight"]
    wv = weights[f"{src_prefix}attention.wv.weight"]
    _copy_tensor(w[f"{dst_prefix}qkv"], torch.cat((wq, wk, wv), dim=0))
    _copy_tensor(w[f"{dst_prefix}o"], weights[f"{src_prefix}attention.wo.weight"][:, q_slice])

    if has_indexer and cfg.index_topk is not None:
        idx_src = f"{src_prefix}attention.indexer."
        _copy_tensor(w[f"{dst_prefix}idx_q_norm_w"], weights[f"{idx_src}q_input_norm.weight"])
        _copy_tensor(w[f"{dst_prefix}idx_q_norm_b"], weights[f"{idx_src}q_input_norm.bias"])
        _copy_tensor(w[f"{dst_prefix}idx_wq_b"], weights[f"{idx_src}wq_b.weight"])
        _copy_tensor(w[f"{dst_prefix}idx_wk"], weights[f"{idx_src}wk.weight"])
        _copy_tensor(w[f"{dst_prefix}idx_k_norm_w"], weights[f"{idx_src}k_norm.weight"])
        _copy_tensor(w[f"{dst_prefix}idx_k_norm_b"], weights[f"{idx_src}k_norm.bias"])
        _copy_tensor(w[f"{dst_prefix}idx_weights_proj"], weights[f"{idx_src}weights_proj.weight"])


def _load_moe_block(
    decoder: Any,
    weights: Mapping[str, torch.Tensor],
    src_prefix: str,
    dst_prefix: str,
    cfg: Mistral5FlashConfig,
    *,
    include_shortcut: bool,
    pack_experts_fn: Callable[..., Any],
) -> None:
    w = decoder.w
    tp_rank, tp_size = decoder.tp_rank, decoder.tp_size
    shared_slice = row_slice(cfg.moe_shared_expert_intermediate_size, tp_rank, tp_size)

    _copy_tensor(w[f"{dst_prefix}pre_moe_norm"], weights[f"{src_prefix}ffn_norm.weight"])
    if include_shortcut:
        _copy_tensor(
            w[f"{dst_prefix}shortcut_read"],
            weights[f"{src_prefix}shortcut_moe_reader.read_logit"].float(),
        )
        _copy_tensor(
            w[f"{dst_prefix}shortcut_norm"],
            weights[f"{src_prefix}shortcut_moe_pre_norm.weight"],
        )

    _copy_tensor(w[f"{dst_prefix}router"], weights[f"{src_prefix}gate.weight"])
    _copy_tensor(w[f"{dst_prefix}router_bias"], weights[f"{src_prefix}router_biases"].float())
    _copy_tensor(
        w[f"{dst_prefix}fc1_latent"],
        weights[f"{src_prefix}routed_expert_down_proj.weight"],
    )
    _copy_tensor(w[f"{dst_prefix}fc2_norm"], weights[f"{src_prefix}routed_expert_norm.weight"])
    fc2_dst = w[f"{dst_prefix}fc2_latent"]
    fc2_src = weights[f"{src_prefix}routed_expert_up_proj.weight"]
    if fc2_dst.shape[1] != fc2_src.shape[1]:
        fc2_slice = row_slice(fc2_src.shape[1], tp_rank, tp_size)
        _copy_tensor(fc2_dst, fc2_src[:, fc2_slice])
    else:
        _copy_tensor(fc2_dst, fc2_src)
    _copy_tensor(
        w[f"{dst_prefix}shared_up"],
        weights[f"{src_prefix}shared_experts.w1.weight"][shared_slice],
    )
    _copy_tensor(
        w[f"{dst_prefix}shared_down"],
        weights[f"{src_prefix}shared_experts.w2.weight"][:, shared_slice],
    )

    ep_start = decoder.moe_ep_rank * decoder.local_experts
    ep_end = ep_start + decoder.local_experts
    w1_list = []
    w1_scale_list = []
    w2_list = []
    w2_scale_list = []
    for expert_idx in range(ep_start, ep_end):
        ep = f"{src_prefix}experts.{expert_idx}."
        w1_list.append(weights[f"{ep}w1.weight"].to(torch.uint8))
        w1_scale_list.append(weights[f"{ep}w1.weight_scale"].to(torch.uint8))
        w2_list.append(weights[f"{ep}w2.weight"].to(torch.uint8))
        w2_scale_list.append(weights[f"{ep}w2.weight_scale"].to(torch.uint8))

    device = w[f"{dst_prefix}fc1_latent"].device
    decoder.packed_experts[dst_prefix] = pack_experts_fn(
        torch.stack(w1_list, dim=0),
        torch.stack(w1_scale_list, dim=0),
        torch.stack(w2_list, dim=0),
        torch.stack(w2_scale_list, dim=0),
        tp_rank=decoder.moe_tp_rank,
        tp_size=decoder.moe_tp_size,
        device=device,
    )


def load_sm103_weights(
    causal_lm: Any,
    weights: Mapping[str, torch.Tensor],
    *,
    pack_experts_fn: Callable[..., Any] | None = None,
) -> None:
    """Load consolidated Mistral 5 Flash weights into an SM103 CausalLM target."""
    decoder = causal_lm.model
    cfg: Mistral5FlashConfig = decoder.config
    w = decoder.w

    if pack_experts_fn is None:
        pack_experts_fn = pack_mxfp4_expert_weights

    disable_mm = bool(getattr(causal_lm.model_config, "disable_mm_encoder", False))
    validate_checkpoint_keys(
        cfg,
        set(weights.keys()),
        disable_mm_encoder=disable_mm,
        require_mtp=decoder.mtp_enabled,
    )

    _copy_tensor(w["embed"], weights["tok_embeddings.weight"])
    _copy_tensor(w["final_norm"], weights["norm.weight"])
    _copy_tensor(w["readout"], weights["wide_residual_readout.read_logit"].float())

    lm_head_weight = causal_lm.lm_head.weight
    output_src = weights["output.weight"]
    if lm_head_weight.shape[0] != output_src.shape[0]:
        lm_slice = row_slice(output_src.shape[0], decoder.tp_rank, decoder.tp_size)
        _copy_tensor(lm_head_weight, output_src[lm_slice])
    else:
        _copy_tensor(lm_head_weight, output_src)

    tp_rank, tp_size = decoder.tp_rank, decoder.tp_size
    for block_idx, (kind, sub_idx) in enumerate(zip(cfg.block_types, cfg.sublayer_indices)):
        src_prefix = f"layers.{sub_idx}."
        dst_prefix = f"l{block_idx}_"
        if kind == "linear_attention":
            _load_connection(w, weights, f"{src_prefix}attention_connection", f"{dst_prefix}res")
            _load_gdp_block(
                w, weights, src_prefix, dst_prefix, cfg, tp_rank=tp_rank, tp_size=tp_size
            )
        elif kind == "mlp":
            _load_connection(w, weights, f"{src_prefix}ffn_connection", f"{dst_prefix}res")
            _copy_tensor(w[f"{dst_prefix}norm_in"], weights[f"{src_prefix}ffn_norm.weight"])
            mlp_slice = row_slice(cfg.intermediate_size, tp_rank, tp_size)
            _copy_tensor(w[f"{dst_prefix}up"], weights[f"{src_prefix}ffn.ffn.w1.weight"][mlp_slice])
            _copy_tensor(
                w[f"{dst_prefix}down"], weights[f"{src_prefix}ffn.ffn.w2.weight"][:, mlp_slice]
            )
        elif kind == "shortcut_moe_gdp":
            _load_connection(w, weights, f"{src_prefix}attention_connection", f"{dst_prefix}mix")
            _load_gdp_block(
                w, weights, src_prefix, dst_prefix, cfg, tp_rank=tp_rank, tp_size=tp_size
            )
            _load_connection(w, weights, f"{src_prefix}ffn_connection", f"{dst_prefix}moe")
            _load_moe_block(
                decoder,
                weights,
                src_prefix,
                dst_prefix,
                cfg,
                include_shortcut=True,
                pack_experts_fn=pack_experts_fn,
            )
        elif kind == "shortcut_moe_attn":
            _load_connection(w, weights, f"{src_prefix}attention_connection", f"{dst_prefix}mix")
            _load_attention_block(
                w,
                weights,
                src_prefix,
                dst_prefix,
                cfg,
                has_indexer=(cfg.index_sharing[block_idx] == "full"),
                tp_rank=tp_rank,
                tp_size=tp_size,
            )
            _load_connection(w, weights, f"{src_prefix}ffn_connection", f"{dst_prefix}moe")
            _load_moe_block(
                decoder,
                weights,
                src_prefix,
                dst_prefix,
                cfg,
                include_shortcut=True,
                pack_experts_fn=pack_experts_fn,
            )
        else:
            raise ValueError(f"Unsupported block kind {kind!r} at block {block_idx}.")

    if decoder.mtp_enabled:
        eh_dst = w["mtp_eh"]
        eh_src = weights["mtp_linear.weight"]
        if eh_dst.shape[1] != eh_src.shape[1]:
            eh_slice = row_slice(eh_src.shape[1], tp_rank, tp_size)
            _copy_tensor(eh_dst, eh_src[:, eh_slice])
        else:
            _copy_tensor(eh_dst, eh_src)
        _copy_tensor(w["mtp_final_norm"], weights["mtp_norm.weight"])
        _copy_tensor(w["mtp_enorm"], weights["mtp_norm_e.weight"])
        _copy_tensor(w["mtp_hnorm"], weights["mtp_norm_h.weight"])
        _load_attention_block(
            w,
            weights,
            "mtp_layers.0.",
            "mtp_",
            cfg,
            has_indexer=(cfg.index_topk is not None),
            tp_rank=tp_rank,
            tp_size=tp_size,
        )
        _load_moe_block(
            decoder,
            weights,
            "mtp_layers.0.",
            "mtp_",
            cfg,
            include_shortcut=False,
            pack_experts_fn=pack_experts_fn,
        )

    if hasattr(decoder, "invalidate_derived_views"):
        decoder.invalidate_derived_views()


def _local_shard_comm(decoder: Any) -> Any | None:
    """Node-local MPI communicator shared by ranks loading together, or None when uncoordinated."""
    mapping = getattr(getattr(decoder, "model_config", None), "mapping", None)
    if mapping is None or mapping.world_size <= 1:
        return None
    from tensorrt_llm._utils import local_mpi_comm, mpi_disabled, mpi_world_size

    if mpi_disabled() or mpi_world_size() != mapping.world_size:
        return None
    try:
        comm = local_mpi_comm()
    except RuntimeError:
        return None
    return comm if comm.Get_size() > 1 else None


class _TorchDistGlobalComm:
    """Adapter exposing MPI-style ``Get_rank``/``Get_size``/``allgather`` over ``torch.distributed``."""

    def __init__(self, group: Any = None) -> None:
        self._group = group

    def Get_rank(self) -> int:
        return int(torch.distributed.get_rank(self._group))

    def Get_size(self) -> int:
        return int(torch.distributed.get_world_size(self._group))

    def allgather(self, payload: Any) -> list[Any]:
        gathered: list[Any] = [None] * self.Get_size()
        torch.distributed.all_gather_object(gathered, payload, group=self._group)
        return gathered


def _global_shard_comm(decoder: Any) -> Any | None:
    """Cross-node global communicator for multi-node preflight error sync, or None."""
    mapping = getattr(getattr(decoder, "model_config", None), "mapping", None)
    if mapping is None or mapping.world_size <= 1:
        return None
    from tensorrt_llm._utils import mpi_comm, mpi_disabled, mpi_world_size

    if not mpi_disabled():
        if mpi_world_size() != mapping.world_size:
            return None
        try:
            comm = mpi_comm()
        except RuntimeError:
            return None
        return comm if comm.Get_size() > 1 else None

    if (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
        and torch.distributed.get_world_size() == mapping.world_size
    ):
        return _TorchDistGlobalComm()
    return None


def _warm_shard_stripe(size: int, local_rank: int, local_size: int) -> tuple[int, int]:
    """Contiguous, 1 MiB-aligned byte range ``[start, end)`` warmed by ``local_rank``."""
    if size <= 0 or local_size <= 1:
        return 0, max(0, size)
    per_rank = (
        ((size + local_size - 1) // local_size + _WARM_STRIPE_ALIGN - 1)
        // _WARM_STRIPE_ALIGN
        * _WARM_STRIPE_ALIGN
    )
    start = min(size, local_rank * per_rank)
    end = min(size, (local_rank + 1) * per_rank)
    return start, end


def _warm_shard(path: Path, local_rank: int = 0, local_size: int = 1) -> None:
    """Sequentially read this rank's stripe of a shard file into the node's page cache."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        size = os.fstat(fd).st_size
        start, end = _warm_shard_stripe(size, local_rank, local_size)
        if start >= end:
            return
        try:
            os.posix_fadvise(fd, start, end - start, os.POSIX_FADV_SEQUENTIAL)
        except OSError:
            pass
        os.lseek(fd, start, os.SEEK_SET)
        buf = bytearray(min(_WARM_CHUNK_BYTES, end - start))
        view = memoryview(buf)
        remaining = end - start
        while remaining > 0:
            n = os.readv(fd, [view[: min(len(buf), remaining)]])
            if n <= 0:
                break
            remaining -= n
    except (OSError, MemoryError):
        pass
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def _collect_comm_error(
    comm: Any,
    rank: int,
    own_err: Exception | None,
    context: str,
    *,
    scope: str = "Local",
    after_sync: Callable[[], None] | None = None,
) -> Exception | None:
    """Gather rank errors across ``comm`` and return the exception to raise, without raising yet."""
    payload = None if own_err is None else (rank, type(own_err).__name__, str(own_err))
    errors = comm.allgather(payload)
    if after_sync is not None:
        try:
            after_sync()
        except OSError:
            pass
    first_err = next((e for e in errors if e is not None), None)
    if first_err is None:
        return None
    if own_err is not None:
        return own_err
    failed_rank, err_type, err_msg = first_err
    return RuntimeError(
        f"{scope} rank {failed_rank} failed during {context}: {err_type}: {err_msg}"
    )


def _sync_local_error(
    local_comm: Any,
    local_rank: int,
    local_err: Exception | None,
    context: str,
    after_sync: Callable[[], None] | None = None,
) -> None:
    err = _collect_comm_error(
        local_comm, local_rank, local_err, context, scope="Local", after_sync=after_sync
    )
    if err is not None:
        raise err


def _sync_global_error(
    global_comm: Any,
    global_rank: int,
    own_err: Exception | None,
    context: str,
    *,
    fallback_err: Exception | None = None,
) -> None:
    err = _collect_comm_error(global_comm, global_rank, own_err, context, scope="Global")
    if err is not None:
        raise err
    if fallback_err is not None:
        raise fallback_err


def _drop_page_cache(path: Path) -> None:
    """Advise the kernel to drop a consumed shard file's cached pages."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


class ExpertLayerBuffer:
    """Rank-local MXFP4 expert accumulator that finalizes on device once a layer completes."""

    def __init__(
        self,
        decoder: Any,
        dst_prefix: str,
        *,
        num_local_experts: int,
        hidden_size: int,
        inter_full: int,
        moe_tp_rank: int,
        moe_tp_size: int,
        device: torch.device,
        pack_experts_fn: Callable[..., Any] | None,
    ) -> None:
        if moe_tp_size < 1 or not 0 <= moe_tp_rank < moe_tp_size:
            raise ValueError(
                f"Expected 0 <= tp_rank < tp_size, got tp_rank={moe_tp_rank}, tp_size={moe_tp_size}"
            )
        if num_local_experts <= 0:
            raise ValueError(f"Expected at least one local expert, got {num_local_experts}")
        if hidden_size % MX_BLOCK_SIZE != 0:
            raise ValueError(f"hidden_size ({hidden_size}) must be divisible by {MX_BLOCK_SIZE}")
        if inter_full % moe_tp_size != 0:
            raise ValueError(
                f"intermediate_size ({inter_full}) must be divisible by tp_size ({moe_tp_size})"
            )
        inter_local = inter_full // moe_tp_size
        if inter_local % MX_BLOCK_SIZE != 0:
            raise ValueError(
                f"Per-rank intermediate_size ({inter_local}) must be divisible by {MX_BLOCK_SIZE}"
            )

        self.decoder = decoder
        self.dst_prefix = dst_prefix
        self.num_local_experts = num_local_experts
        self.hidden_size = hidden_size
        self.inter_full = inter_full
        self.inter_local = inter_local
        self.hidden_pad = _round_up(hidden_size, MMA_TILE_MN)
        self.inter_pad = _round_up(inter_local, MMA_TILE_MN)
        self.moe_tp_rank = moe_tp_rank
        self.moe_tp_size = moe_tp_size
        self.device = device
        self.pack_experts_fn = pack_experts_fn
        self.remaining = num_local_experts * 4

        self.w1_row_slice = slice(moe_tp_rank * inter_local, (moe_tp_rank + 1) * inter_local)
        self.w2_col_slice = slice(
            moe_tp_rank * (inter_local // VALUES_PER_BYTE),
            (moe_tp_rank + 1) * (inter_local // VALUES_PER_BYTE),
        )
        self.w2_sf_slice = slice(
            moe_tp_rank * (inter_local // MX_BLOCK_SIZE),
            (moe_tp_rank + 1) * (inter_local // MX_BLOCK_SIZE),
        )

        self.w1_weight: torch.Tensor | None = None
        self.w1_sf_lin: torch.Tensor | None = None
        self.w2_weight: torch.Tensor | None = None
        self.w2_sf_lin: torch.Tensor | None = None

    def _ensure_allocated(self) -> None:
        if self.w1_weight is not None:
            return
        e = self.num_local_experts
        if self.pack_experts_fn is not None:
            self.w1_weight = torch.empty(
                (e, self.inter_full, self.hidden_size // VALUES_PER_BYTE),
                dtype=torch.uint8,
            )
            self.w1_sf_lin = torch.empty(
                (e, self.inter_full, self.hidden_size // MX_BLOCK_SIZE),
                dtype=torch.uint8,
            )
            self.w2_weight = torch.empty(
                (e, self.hidden_size, self.inter_full // VALUES_PER_BYTE),
                dtype=torch.uint8,
            )
            self.w2_sf_lin = torch.empty(
                (e, self.hidden_size, self.inter_full // MX_BLOCK_SIZE),
                dtype=torch.uint8,
            )
            return

        alloc = (
            torch.zeros
            if (self.inter_pad != self.inter_local or self.hidden_pad != self.hidden_size)
            else torch.empty
        )
        self.w1_weight = alloc(
            (e, self.inter_pad, self.hidden_pad // VALUES_PER_BYTE),
            dtype=torch.uint8,
            device=self.device,
        )
        self.w2_weight = alloc(
            (e, self.hidden_pad, self.inter_pad // VALUES_PER_BYTE),
            dtype=torch.uint8,
            device=self.device,
        )
        self.w1_sf_lin = torch.empty(
            (e, self.inter_local, self.hidden_size // MX_BLOCK_SIZE),
            dtype=torch.uint8,
            device=self.device,
        )
        self.w2_sf_lin = torch.empty(
            (e, self.hidden_size, self.inter_local // MX_BLOCK_SIZE),
            dtype=torch.uint8,
            device=self.device,
        )

    def write(self, kind: str, local_e: int, slice_obj: Any) -> None:
        self._ensure_allocated()
        assert self.w1_weight is not None
        assert self.w1_sf_lin is not None
        assert self.w2_weight is not None
        assert self.w2_sf_lin is not None

        if self.pack_experts_fn is not None:
            src = slice_obj[:].to(torch.uint8)
            if kind == "w1":
                self.w1_weight[local_e].copy_(src)
            elif kind == "w1_sf":
                self.w1_sf_lin[local_e].copy_(src)
            elif kind == "w2":
                self.w2_weight[local_e].copy_(src)
            else:
                self.w2_sf_lin[local_e].copy_(src)
        else:
            full_inter = self.moe_tp_size == 1
            if kind == "w1":
                src = (slice_obj[:] if full_inter else slice_obj[self.w1_row_slice]).to(torch.uint8)
                self.w1_weight[
                    local_e, : self.inter_local, : self.hidden_size // VALUES_PER_BYTE
                ].copy_(src, non_blocking=True)
            elif kind == "w1_sf":
                src = (slice_obj[:] if full_inter else slice_obj[self.w1_row_slice]).to(torch.uint8)
                self.w1_sf_lin[local_e].copy_(src, non_blocking=True)
            elif kind == "w2":
                src = (slice_obj[:] if full_inter else slice_obj[:, self.w2_col_slice]).to(
                    torch.uint8
                )
                self.w2_weight[
                    local_e, : self.hidden_size, : self.inter_local // VALUES_PER_BYTE
                ].copy_(src, non_blocking=True)
            else:
                src = (slice_obj[:] if full_inter else slice_obj[:, self.w2_sf_slice]).to(
                    torch.uint8
                )
                self.w2_sf_lin[local_e].copy_(src, non_blocking=True)

        self.remaining -= 1
        if self.remaining == 0:
            self._finalize()

    def _finalize(self) -> None:
        assert self.w1_weight is not None
        assert self.w1_sf_lin is not None
        assert self.w2_weight is not None
        assert self.w2_sf_lin is not None
        try:
            if self.pack_experts_fn is not None:
                self.decoder.packed_experts[self.dst_prefix] = self.pack_experts_fn(
                    self.w1_weight,
                    self.w1_sf_lin,
                    self.w2_weight,
                    self.w2_sf_lin,
                    tp_rank=self.moe_tp_rank,
                    tp_size=self.moe_tp_size,
                    device=self.device,
                )
            else:
                w1_scale_mma = linear_to_mma_scales(
                    self.w1_sf_lin, self.inter_pad, self.hidden_pad // MX_BLOCK_SIZE
                )
                w2_scale_mma = linear_to_mma_scales(
                    self.w2_sf_lin, self.hidden_pad, self.inter_pad // MX_BLOCK_SIZE
                )
                alpha = torch.ones(self.num_local_experts, dtype=torch.float32, device=self.device)
                self.decoder.packed_experts[self.dst_prefix] = PackedMxfp4Experts(
                    w1_weight=self.w1_weight,
                    w1_scale_mma=w1_scale_mma,
                    w2_weight=self.w2_weight,
                    w2_scale_mma=w2_scale_mma,
                    num_local_experts=self.num_local_experts,
                    hidden_size=self.hidden_size,
                    intermediate_size_local=self.inter_local,
                    intermediate_size_full=self.inter_full,
                    hidden_size_padded=self.hidden_pad,
                    intermediate_size_padded=self.inter_pad,
                    tp_rank=self.moe_tp_rank,
                    tp_size=self.moe_tp_size,
                    alpha=alpha,
                )
        finally:
            self.w1_weight = None
            self.w1_sf_lin = None
            self.w2_weight = None
            self.w2_sf_lin = None


def _build_streaming_plan(
    causal_lm: Any,
    weight_map: Mapping[str, str],
    *,
    capture_vision: bool,
    pack_experts_fn: Callable[..., Any] | None,
) -> tuple[dict[str, list[tuple[Any, ...]]], dict[str, ExpertLayerBuffer]]:
    """Group all rank-local tensor reads by shard filename for single-pass streaming."""
    decoder = causal_lm.model
    cfg: Mistral5FlashConfig = decoder.config
    w = decoder.w
    tp_rank, tp_size = decoder.tp_rank, decoder.tp_size

    by_file: dict[str, list[tuple[Any, ...]]] = defaultdict(list)
    expert_buffers: dict[str, ExpertLayerBuffer] = {}

    def _add_copy(
        key: str,
        dst: torch.Tensor,
        *,
        src_slice: Any = None,
        cast_fp32: bool = False,
        gdp_hm: tuple[int, int] | None = None,
    ) -> None:
        by_file[weight_map[key]].append(("copy", key, dst, src_slice, cast_fp32, gdp_hm))

    def _plan_connection(src_prefix: str, dst_prefix: str) -> None:
        _add_copy(f"{src_prefix}.reader.read_logit", w[f"{dst_prefix}_read"].data, cast_fp32=True)
        _add_copy(f"{src_prefix}.writer.write_logit", w[f"{dst_prefix}_write"].data, cast_fp32=True)
        _add_copy(
            f"{src_prefix}.writer.discount.retention_logit",
            w[f"{dst_prefix}_retain"].data,
            cast_fp32=True,
        )

    def _plan_gdp_block(src_prefix: str, dst_prefix: str) -> None:
        n_heads = cfg.gdp_num_heads
        m = cfg.gdp_num_householder
        heads_local = n_heads // tp_size
        dv = cfg.gdp_head_dim
        dk = cfg.gdp_key_head_dim
        v_local = heads_local * dv
        v_all_local = heads_local * m * dv
        k_all_local = heads_local * m * dk
        q_local = heads_local * dk
        beta_local = heads_local * m

        h_sl = None if tp_size == 1 else row_slice(n_heads, tp_rank, tp_size)
        v_sl = None if tp_size == 1 else row_slice(n_heads * dv, tp_rank, tp_size)
        q_sl = None if tp_size == 1 else row_slice(n_heads * dk, tp_rank, tp_size)
        v_all_sl = None if tp_size == 1 else row_slice(n_heads * m * dv, tp_rank, tp_size)
        k_all_sl = None if tp_size == 1 else row_slice(n_heads * m * dk, tp_rank, tp_size)
        beta_sl = None if tp_size == 1 else row_slice(n_heads * m, tp_rank, tp_size)
        vo_sl = None if tp_size == 1 else (slice(None), row_slice(n_heads * dv, tp_rank, tp_size))
        hm = (heads_local, m)

        _add_copy(f"{src_prefix}attention_norm.weight", w[f"{dst_prefix}norm_in"].data)

        gdp_in = w[f"{dst_prefix}gdp_in"].data
        off1 = v_local
        off2 = off1 + v_all_local
        off3 = off2 + k_all_local
        off4 = off3 + q_local
        off5 = off4 + beta_local
        off6 = off5 + heads_local
        _add_copy(f"{src_prefix}attention.wo_gate.weight", gdp_in[:off1], src_slice=v_sl)
        _add_copy(
            f"{src_prefix}attention.wv.weight", gdp_in[off1:off2], src_slice=v_all_sl, gdp_hm=hm
        )
        _add_copy(
            f"{src_prefix}attention.wk.weight", gdp_in[off2:off3], src_slice=k_all_sl, gdp_hm=hm
        )
        _add_copy(f"{src_prefix}attention.wq.weight", gdp_in[off3:off4], src_slice=q_sl)
        _add_copy(
            f"{src_prefix}attention.w_beta.weight",
            gdp_in[off4:off5],
            src_slice=beta_sl,
            gdp_hm=hm,
        )
        _add_copy(f"{src_prefix}attention.w_decay.weight", gdp_in[off5:off6], src_slice=h_sl)

        gdp_conv = w[f"{dst_prefix}gdp_conv"].data
        c1 = v_all_local
        c2 = c1 + k_all_local
        c3 = c2 + q_local
        _add_copy(
            f"{src_prefix}attention.v_conv1d.weight", gdp_conv[:c1], src_slice=v_all_sl, gdp_hm=hm
        )
        _add_copy(
            f"{src_prefix}attention.k_conv1d.weight",
            gdp_conv[c1:c2],
            src_slice=k_all_sl,
            gdp_hm=hm,
        )
        _add_copy(f"{src_prefix}attention.q_conv1d.weight", gdp_conv[c2:c3], src_slice=q_sl)

        _add_copy(
            f"{src_prefix}attention.decay.A_log",
            w[f"{dst_prefix}gdp_a_log"].data,
            src_slice=h_sl,
            cast_fp32=True,
        )
        _add_copy(
            f"{src_prefix}attention.decay.dt_bias",
            w[f"{dst_prefix}gdp_dt_bias"].data,
            src_slice=h_sl,
            cast_fp32=True,
        )
        _add_copy(
            f"{src_prefix}attention.o_norm.weight", w[f"{dst_prefix}gdp_norm"].data, src_slice=v_sl
        )
        _add_copy(
            f"{src_prefix}attention.wo.weight", w[f"{dst_prefix}gdp_out"].data, src_slice=vo_sl
        )

    def _plan_attention_block(src_prefix: str, dst_prefix: str, *, has_indexer: bool) -> None:
        q_total = cfg.num_attention_heads * cfg.head_dim
        q_local = q_total // tp_size
        kv_width = cfg.num_key_value_heads * cfg.head_dim
        q_sl = None if tp_size == 1 else row_slice(q_total, tp_rank, tp_size)
        o_sl = None if tp_size == 1 else (slice(None), row_slice(q_total, tp_rank, tp_size))

        _add_copy(f"{src_prefix}attention_norm.weight", w[f"{dst_prefix}norm_in"].data)
        qkv = w[f"{dst_prefix}qkv"].data
        _add_copy(f"{src_prefix}attention.wq.weight", qkv[:q_local], src_slice=q_sl)
        _add_copy(f"{src_prefix}attention.wk.weight", qkv[q_local : q_local + kv_width])
        _add_copy(
            f"{src_prefix}attention.wv.weight", qkv[q_local + kv_width : q_local + 2 * kv_width]
        )
        _add_copy(f"{src_prefix}attention.wo.weight", w[f"{dst_prefix}o"].data, src_slice=o_sl)

        if has_indexer and cfg.index_topk is not None:
            idx_src = f"{src_prefix}attention.indexer."
            _add_copy(f"{idx_src}q_input_norm.weight", w[f"{dst_prefix}idx_q_norm_w"].data)
            _add_copy(f"{idx_src}q_input_norm.bias", w[f"{dst_prefix}idx_q_norm_b"].data)
            _add_copy(f"{idx_src}wq_b.weight", w[f"{dst_prefix}idx_wq_b"].data)
            _add_copy(f"{idx_src}wk.weight", w[f"{dst_prefix}idx_wk"].data)
            _add_copy(f"{idx_src}k_norm.weight", w[f"{dst_prefix}idx_k_norm_w"].data)
            _add_copy(f"{idx_src}k_norm.bias", w[f"{dst_prefix}idx_k_norm_b"].data)
            _add_copy(f"{idx_src}weights_proj.weight", w[f"{dst_prefix}idx_weights_proj"].data)

    def _plan_moe_block(src_prefix: str, dst_prefix: str, *, include_shortcut: bool) -> None:
        shared_sl = (
            None
            if tp_size == 1
            else row_slice(cfg.moe_shared_expert_intermediate_size, tp_rank, tp_size)
        )
        shared_col_sl = (
            None
            if tp_size == 1
            else (slice(None), row_slice(cfg.moe_shared_expert_intermediate_size, tp_rank, tp_size))
        )

        _add_copy(f"{src_prefix}ffn_norm.weight", w[f"{dst_prefix}pre_moe_norm"].data)
        if include_shortcut:
            _add_copy(
                f"{src_prefix}shortcut_moe_reader.read_logit",
                w[f"{dst_prefix}shortcut_read"].data,
                cast_fp32=True,
            )
            _add_copy(
                f"{src_prefix}shortcut_moe_pre_norm.weight",
                w[f"{dst_prefix}shortcut_norm"].data,
            )
        _add_copy(f"{src_prefix}gate.weight", w[f"{dst_prefix}router"].data)
        _add_copy(f"{src_prefix}router_biases", w[f"{dst_prefix}router_bias"].data, cast_fp32=True)
        _add_copy(f"{src_prefix}routed_expert_down_proj.weight", w[f"{dst_prefix}fc1_latent"].data)
        _add_copy(f"{src_prefix}routed_expert_norm.weight", w[f"{dst_prefix}fc2_norm"].data)
        fc2_dst = w[f"{dst_prefix}fc2_latent"].data
        fc2_col_sl = (
            (slice(None), row_slice(cfg.moe_latent_size, tp_rank, tp_size))
            if (tp_size > 1 and fc2_dst.shape[1] != cfg.moe_latent_size)
            else None
        )
        _add_copy(
            f"{src_prefix}routed_expert_up_proj.weight",
            fc2_dst,
            src_slice=fc2_col_sl,
        )
        _add_copy(
            f"{src_prefix}shared_experts.w1.weight",
            w[f"{dst_prefix}shared_up"].data,
            src_slice=shared_sl,
        )
        _add_copy(
            f"{src_prefix}shared_experts.w2.weight",
            w[f"{dst_prefix}shared_down"].data,
            src_slice=shared_col_sl,
        )

        device = w[f"{dst_prefix}fc1_latent"].device
        buf = ExpertLayerBuffer(
            decoder,
            dst_prefix,
            num_local_experts=decoder.local_experts,
            hidden_size=cfg.moe_latent_size,
            inter_full=cfg.moe_intermediate_size,
            moe_tp_rank=decoder.moe_tp_rank,
            moe_tp_size=decoder.moe_tp_size,
            device=device,
            pack_experts_fn=pack_experts_fn,
        )
        expert_buffers[dst_prefix] = buf
        ep_start = decoder.moe_ep_rank * decoder.local_experts
        for local_e in range(decoder.local_experts):
            ep = f"{src_prefix}experts.{ep_start + local_e}."
            by_file[weight_map[f"{ep}w1.weight"]].append(
                ("expert", f"{ep}w1.weight", buf, "w1", local_e)
            )
            by_file[weight_map[f"{ep}w1.weight_scale"]].append(
                ("expert", f"{ep}w1.weight_scale", buf, "w1_sf", local_e)
            )
            by_file[weight_map[f"{ep}w2.weight"]].append(
                ("expert", f"{ep}w2.weight", buf, "w2", local_e)
            )
            by_file[weight_map[f"{ep}w2.weight_scale"]].append(
                ("expert", f"{ep}w2.weight_scale", buf, "w2_sf", local_e)
            )

    _add_copy("tok_embeddings.weight", w["embed"].data)
    _add_copy("norm.weight", w["final_norm"].data)
    _add_copy("wide_residual_readout.read_logit", w["readout"].data, cast_fp32=True)

    lm_head_weight = causal_lm.lm_head.weight
    lm_slice = (
        row_slice(cfg.vocab_size, tp_rank, tp_size)
        if lm_head_weight.shape[0] != cfg.vocab_size
        else None
    )
    _add_copy("output.weight", lm_head_weight.data, src_slice=lm_slice)

    mlp_sl = None if tp_size == 1 else row_slice(cfg.intermediate_size, tp_rank, tp_size)
    mlp_col_sl = (
        None if tp_size == 1 else (slice(None), row_slice(cfg.intermediate_size, tp_rank, tp_size))
    )
    for block_idx, (kind, sub_idx) in enumerate(zip(cfg.block_types, cfg.sublayer_indices)):
        src_prefix = f"layers.{sub_idx}."
        dst_prefix = f"l{block_idx}_"
        if kind == "linear_attention":
            _plan_connection(f"{src_prefix}attention_connection", f"{dst_prefix}res")
            _plan_gdp_block(src_prefix, dst_prefix)
        elif kind == "mlp":
            _plan_connection(f"{src_prefix}ffn_connection", f"{dst_prefix}res")
            _add_copy(f"{src_prefix}ffn_norm.weight", w[f"{dst_prefix}norm_in"].data)
            _add_copy(f"{src_prefix}ffn.ffn.w1.weight", w[f"{dst_prefix}up"].data, src_slice=mlp_sl)
            _add_copy(
                f"{src_prefix}ffn.ffn.w2.weight",
                w[f"{dst_prefix}down"].data,
                src_slice=mlp_col_sl,
            )
        elif kind == "shortcut_moe_gdp":
            _plan_connection(f"{src_prefix}attention_connection", f"{dst_prefix}mix")
            _plan_gdp_block(src_prefix, dst_prefix)
            _plan_connection(f"{src_prefix}ffn_connection", f"{dst_prefix}moe")
            _plan_moe_block(src_prefix, dst_prefix, include_shortcut=True)
        elif kind == "shortcut_moe_attn":
            _plan_connection(f"{src_prefix}attention_connection", f"{dst_prefix}mix")
            _plan_attention_block(
                src_prefix, dst_prefix, has_indexer=(cfg.index_sharing[block_idx] == "full")
            )
            _plan_connection(f"{src_prefix}ffn_connection", f"{dst_prefix}moe")
            _plan_moe_block(src_prefix, dst_prefix, include_shortcut=True)
        else:
            raise ValueError(f"Unsupported block kind {kind!r} at block {block_idx}.")

    if decoder.mtp_enabled:
        eh_dst = w["mtp_eh"].data
        eh_col_sl = (
            (slice(None), row_slice(2 * cfg.hidden_size, tp_rank, tp_size))
            if (tp_size > 1 and eh_dst.shape[1] != 2 * cfg.hidden_size)
            else None
        )
        _add_copy("mtp_linear.weight", eh_dst, src_slice=eh_col_sl)
        _add_copy("mtp_norm.weight", w["mtp_final_norm"].data)
        _add_copy("mtp_norm_e.weight", w["mtp_enorm"].data)
        _add_copy("mtp_norm_h.weight", w["mtp_hnorm"].data)
        _plan_attention_block("mtp_layers.0.", "mtp_", has_indexer=(cfg.index_topk is not None))
        _plan_moe_block("mtp_layers.0.", "mtp_", include_shortcut=False)

    if capture_vision:
        for key in sorted(weight_map):
            if key.startswith(VISION_WEIGHT_PREFIXES):
                by_file[weight_map[key]].append(("vision", key))

    return by_file, expert_buffers


def load_sm103_checkpoint(
    model: Any,
    checkpoint_dir: str | Path,
    *,
    pack_experts_fn: Callable[..., Any] | None = None,
) -> None:
    """Stream consolidated Mistral 5 Flash safetensors shards into an SM103 target."""
    causal_lm = model.llm if hasattr(model, "llm") else model
    decoder = causal_lm.model
    cfg: Mistral5FlashConfig = decoder.config
    mm_encoders = getattr(model, "mm_encoders", None) if hasattr(model, "llm") else None
    vision_encoder = mm_encoders["vision"] if mm_encoders and "vision" in mm_encoders else None
    disable_mm = bool(getattr(causal_lm.model_config, "disable_mm_encoder", False))
    capture_vision = vision_encoder is not None and not disable_mm

    local_comm = _local_shard_comm(decoder)
    local_rank = local_comm.Get_rank() if local_comm is not None else 0
    local_size = local_comm.Get_size() if local_comm is not None else 1
    global_comm = _global_shard_comm(decoder)
    use_global_sync = global_comm is not None and global_comm.Get_size() > local_size
    global_rank = global_comm.Get_rank() if use_global_sync else local_rank

    pre_err: Exception | None = None
    directory: Path | None = None
    by_file: dict[str, list[tuple[Any, ...]]] = defaultdict(list)
    expert_buffers: dict[str, ExpertLayerBuffer] = {}
    try:
        directory, weight_map = checkpoint_shards(checkpoint_dir)
        validate_checkpoint_keys(
            cfg,
            set(weight_map.keys()),
            disable_mm_encoder=disable_mm,
            require_mtp=decoder.mtp_enabled,
        )
        by_file, expert_buffers = _build_streaming_plan(
            causal_lm,
            weight_map,
            capture_vision=capture_vision,
            pack_experts_fn=pack_experts_fn,
        )
    except Exception as exc:
        if local_comm is None and not use_global_sync:
            raise
        pre_err = exc

    local_preflight_err: Exception | None = None
    if local_comm is not None:
        if use_global_sync:
            local_preflight_err = _collect_comm_error(
                local_comm, local_rank, pre_err, "checkpoint preflight", scope="Local"
            )
        else:
            _sync_local_error(local_comm, local_rank, pre_err, "checkpoint preflight")
    if use_global_sync:
        _sync_global_error(
            global_comm,
            global_rank,
            pre_err,
            "checkpoint preflight",
            fallback_err=local_preflight_err,
        )
    assert directory is not None

    shard_names = (
        sorted({n for names in local_comm.allgather(list(by_file)) for n in names})
        if local_comm is not None
        else sorted(by_file)
    )
    on_device = (
        causal_lm.lm_head.weight.device.type == "cuda" or decoder.w["embed"].device.type == "cuda"
    )
    vision_tensors: dict[str, torch.Tensor] = {}

    for name in shard_names:
        fpath = directory / name
        _warm_shard(fpath, local_rank, local_size)
        if local_comm is not None:
            local_comm.Barrier()
        ops = by_file.get(name)
        local_err: Exception | None = None
        if ops:
            try:
                with safe_open(str(fpath), framework="pt", device="cpu") as handle:
                    for op in ops:
                        tag = op[0]
                        if tag == "expert":
                            _, key, buf, kind, local_e = op
                            buf.write(kind, local_e, handle.get_slice(key))
                        elif tag == "copy":
                            _, key, dst, src_slice, cast_fp32, gdp_hm = op
                            sl = handle.get_slice(key)
                            tensor = sl[:] if src_slice is None else sl[src_slice]
                            if gdp_hm is not None:
                                heads_local, m = gdp_hm
                                tensor = transpose_gdp_head_householder(
                                    tensor, heads_local, m, tp_rank=0, tp_size=1
                                )
                            _copy_to_dst(dst, tensor, cast_fp32=cast_fp32)
                        else:
                            _, key = op
                            vision_tensors[key] = handle.get_slice(key)[:].clone()
                if on_device:
                    torch.cuda.synchronize()
            except Exception as exc:
                if local_comm is None:
                    raise
                local_err = exc
        if local_comm is not None:
            _sync_local_error(
                local_comm,
                local_rank,
                local_err,
                f"loading shard {name}",
                after_sync=(lambda p=fpath: _drop_page_cache(p)) if local_rank == 0 else None,
            )
        elif local_rank == 0:
            _drop_page_cache(fpath)

    unfinished = [prefix for prefix, buf in expert_buffers.items() if buf.remaining != 0]
    if unfinished:
        raise RuntimeError(f"Incomplete MXFP4 expert streaming for layers: {unfinished}")
    if capture_vision and vision_tensors:
        vision_encoder.load_weights(vision_tensors)
        vision_tensors.clear()
    if hasattr(decoder, "invalidate_derived_views"):
        decoder.invalidate_derived_views()

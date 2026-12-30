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
"""Weight loader for the dedicated GB300 / SM103 attention-TP (TEP/TP) target."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn

from ..sm103_common.ops.dense_gemm import (
    pack_router_fc1_latent_weight,
    pack_router_fc1_shared_up_weight,
    shard_mtp_eh_proj_weight,
    sm103_pack_bf16_projs_enabled,
    sm103_pack_router_fc1_enabled,
    sm103_shard_mtp_eh_enabled,
)
from ..sm103_common.weights import load_sm103_checkpoint, load_sm103_weights, row_slice


#: Env toggle for SM103 Part 2 (K-sharded fc2_latent concatenated with shared_down).
def tep_sharded_fc2_concat_enabled() -> bool:
    """Return True (K-sharded [shared_down, fc2_latent_shard] concat is enabled on TEP)."""
    return True


def can_shard_fc2_concat(decoder: Any) -> bool:
    """Whether ``decoder`` qualifies for K-sharded ``fc2_latent`` + ``shared_down`` concatenation."""
    tp_size = int(getattr(decoder, "tp_size", 1))
    latent = int(getattr(decoder, "latent", 0))
    return (
        not bool(getattr(decoder, "attn_dp", False))
        and tp_size > 1
        and latent > 0
        and latent % tp_size == 0
    )


def build_tep_moe_down_concat(
    decoder: Any,
    *,
    drop_unsharded_fc2_latent: bool = False,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Build per-MoE-layer concatenated ``[shared_down, fc2_latent_shard]`` weights on TEP.

    For each MoE prefix (all 36 target MoE blocks plus ``mtp_`` when MTP is enabled), shards
    ``fc2_latent [H, L]`` along input columns ``K = L`` to ``[H, L // tp_size]`` and
    concatenates with ``shared_down [H, shared_inter]`` along ``dim=1`` ->
    ``[H, shared_inter + L // tp_size]`` (``[5632, 8704 // tp_size]`` for full ML5).

    When ``drop_unsharded_fc2_latent=True`` (used on real checkpoint loads when the toggle is
    enabled), replaces ``w[f"{prefix}fc2_latent"]`` with this rank's K-shard (and
    ``w[f"{prefix}shared_down"]`` with a zero-copy view of the concatenated tensor) so the
    redundant ``(tp - 1) / tp`` portion of ``fc2_latent`` is freed immediately from HBM
    (~458 MiB/GPU on TP4, ~534 MiB/GPU on TP8).
    """
    if not can_shard_fc2_concat(decoder):
        return {}

    tp_rank = int(decoder.tp_rank)
    tp_size = int(decoder.tp_size)
    latent = int(decoder.latent)
    latent_slice = row_slice(latent, tp_rank, tp_size)
    latent_shard = latent // tp_size
    w = decoder.w

    prefixes = [
        f"l{i}_"
        for i, kind in enumerate(decoder.kinds)
        if kind in ("shortcut_moe_attn", "shortcut_moe_gdp")
    ]
    if getattr(decoder, "mtp_enabled", False):
        prefixes.append("mtp_")

    out: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for prefix in prefixes:
        shared_key = f"{prefix}shared_down"
        fc2_key = f"{prefix}fc2_latent"
        if shared_key not in w or fc2_key not in w:
            continue
        shared_down = w[shared_key].data
        fc2_raw = w[fc2_key].data
        if (
            shared_down.ndim != 2
            or shared_down.numel() == 0
            or fc2_raw.ndim != 2
            or fc2_raw.numel() == 0
        ):
            # Already quantized & released into decoder._tep_moe_down_concat_mxfp8 (when keep_bf16=False).
            continue
        if fc2_raw.shape[1] == latent:
            fc2_shard = fc2_raw[:, latent_slice]
        elif fc2_raw.shape[1] == latent_shard:
            fc2_shard = fc2_raw
        else:
            raise ValueError(
                f"Unexpected {fc2_key} shape {tuple(fc2_raw.shape)}; "
                f"expected K={latent} or sharded K={latent_shard}"
            )
        shared_k = shared_down.shape[1]
        concat_k = shared_k + latent_shard
        # Zero-copy fast path: if w[shared_down] and w[fc2_latent] already slice the same
        # contiguous [H, shared_k + latent_shard] storage (e.g. post_load_weights() after
        # load_checkpoint()), reuse the existing backing tensor without duplicating HBM!
        if (
            fc2_shard.shape[1] == latent_shard
            and shared_down.device == fc2_shard.device
            and shared_down.dtype == fc2_shard.dtype
            and shared_down.untyped_storage().data_ptr() == fc2_shard.untyped_storage().data_ptr()
            and shared_down.stride() == (concat_k, 1)
            and fc2_shard.stride() == (concat_k, 1)
            and shared_down.storage_offset() == 0
            and fc2_shard.storage_offset() == shared_k
        ):
            base = torch.empty(0, dtype=shared_down.dtype, device=shared_down.device)
            base.set_(
                shared_down.untyped_storage(), 0, (shared_down.shape[0], concat_k), (concat_k, 1)
            )
            concat = base
        else:
            concat = torch.cat((shared_down, fc2_shard), dim=1).contiguous()
        out[prefix] = (concat, concat.t())
        if drop_unsharded_fc2_latent:
            # Replace Parameter storages with zero-copy slices of the single packed tensor
            # so HBM holds only [H, (7168 + 1536) / tp] per MoE layer.
            w[shared_key] = nn.Parameter(concat[:, :shared_k], requires_grad=False)
            w[fc2_key] = nn.Parameter(concat[:, shared_k:], requires_grad=False)
    return out


def _maybe_finalize_tep_sharded_fc2(model: Any) -> None:
    """Apply K-sharded ``fc2_latent`` + ``shared_down``, packed router+fc1, and sharded mtp_eh after TEP load."""
    causal_lm = model.llm if hasattr(model, "llm") else model
    decoder = causal_lm.model
    if hasattr(decoder, "invalidate_derived_views"):
        decoder.invalidate_derived_views()
    if tep_sharded_fc2_concat_enabled() and hasattr(decoder, "prepare_tep_moe_down_concat"):
        decoder.prepare_tep_moe_down_concat(drop_unsharded_fc2_latent=True)
    if sm103_pack_router_fc1_enabled():
        w = decoder.w
        prefixes = [
            f"l{i}_"
            for i, kind in enumerate(decoder.kinds)
            if kind in ("shortcut_moe_attn", "shortcut_moe_gdp")
        ]
        if getattr(decoder, "mtp_enabled", False):
            prefixes.append("mtp_")
        for prefix in prefixes:
            r_key = f"{prefix}router"
            f_key = f"{prefix}fc1_latent"
            s_key = f"{prefix}shared_up"
            if (
                prefix == "mtp_"
                and sm103_pack_bf16_projs_enabled()
                and r_key in w
                and f_key in w
                and s_key in w
            ):
                packed3 = pack_router_fc1_shared_up_weight(
                    w[r_key].data, w[f_key].data, w[s_key].data
                )
                w[r_key] = nn.Parameter(packed3.router_view, requires_grad=False)
                w[f_key] = nn.Parameter(packed3.fc1_latent_view, requires_grad=False)
                w[s_key] = nn.Parameter(packed3.shared_up_view, requires_grad=False)
            elif r_key in w and f_key in w:
                packed = pack_router_fc1_latent_weight(w[r_key].data, w[f_key].data)
                w[r_key] = nn.Parameter(packed.router_view, requires_grad=False)
                w[f_key] = nn.Parameter(packed.fc1_latent_view, requires_grad=False)
    if (
        getattr(decoder, "mtp_enabled", False)
        and int(getattr(decoder, "tp_size", 1)) > 1
        and sm103_shard_mtp_eh_enabled()
        and "mtp_eh" in decoder.w
    ):
        eh_param = decoder.w["mtp_eh"]
        if (
            eh_param.shape[1] == 2 * eh_param.shape[0]
            and (2 * eh_param.shape[0]) % int(decoder.tp_size) == 0
        ):
            sharded = shard_mtp_eh_proj_weight(
                eh_param.data,
                tp_rank=int(decoder.tp_rank),
                tp_size=int(decoder.tp_size),
                mode="k",
            )
            decoder.w["mtp_eh"] = nn.Parameter(sharded.weight, requires_grad=False)


def load_weights(
    causal_lm: Any,
    weights: Mapping[str, torch.Tensor],
    *,
    pack_experts_fn: Callable[..., Any] | None = None,
) -> None:
    """Load consolidated weights into ``Mistral5FlashMxfp4Sm103TepForCausalLM``."""
    load_sm103_weights(causal_lm, weights, pack_experts_fn=pack_experts_fn)
    _maybe_finalize_tep_sharded_fc2(causal_lm)


def load_checkpoint(
    model: Any,
    checkpoint_dir: str | Path,
    *,
    pack_experts_fn: Callable[..., Any] | None = None,
) -> None:
    """Stream consolidated safetensors shards into the SM103 TEP target."""
    load_sm103_checkpoint(model, checkpoint_dir, pack_experts_fn=pack_experts_fn)
    _maybe_finalize_tep_sharded_fc2(model)

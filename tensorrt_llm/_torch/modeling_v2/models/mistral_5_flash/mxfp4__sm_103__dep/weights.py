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
"""Weight loader for the dedicated GB300 / SM103 attention-DP + EP (DEP) target."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn

from ..sm103_common.ops.dense_gemm import (
    pack_router_fc1_latent_weight,
    pack_router_fc1_shared_up_weight,
    sm103_pack_bf16_projs_enabled,
    sm103_pack_router_fc1_enabled,
)
from ..sm103_common.weights import load_sm103_checkpoint, load_sm103_weights


def _maybe_pack_dep_router_fc1(model: Any) -> None:
    """Pack ``router`` and ``fc1_latent`` into zero-copy views for BF16 unfused callers."""
    causal_lm = model.llm if hasattr(model, "llm") else model
    decoder = causal_lm.model
    if hasattr(decoder, "invalidate_derived_views"):
        decoder.invalidate_derived_views()
    if not sm103_pack_router_fc1_enabled():
        return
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
            packed3 = pack_router_fc1_shared_up_weight(w[r_key].data, w[f_key].data, w[s_key].data)
            w[r_key] = nn.Parameter(packed3.router_view, requires_grad=False)
            w[f_key] = nn.Parameter(packed3.fc1_latent_view, requires_grad=False)
            w[s_key] = nn.Parameter(packed3.shared_up_view, requires_grad=False)
        elif r_key in w and f_key in w:
            packed = pack_router_fc1_latent_weight(w[r_key].data, w[f_key].data)
            w[r_key] = nn.Parameter(packed.router_view, requires_grad=False)
            w[f_key] = nn.Parameter(packed.fc1_latent_view, requires_grad=False)


def load_weights(
    causal_lm: Any,
    weights: Mapping[str, torch.Tensor],
    *,
    pack_experts_fn: Callable[..., Any] | None = None,
) -> None:
    """Load consolidated weights into ``Mistral5FlashMxfp4Sm103DepForCausalLM``."""
    load_sm103_weights(causal_lm, weights, pack_experts_fn=pack_experts_fn)
    _maybe_pack_dep_router_fc1(causal_lm)


def load_checkpoint(
    model: Any,
    checkpoint_dir: str | Path,
    *,
    pack_experts_fn: Callable[..., Any] | None = None,
) -> None:
    """Stream consolidated safetensors shards into the SM103 DEP target."""
    load_sm103_checkpoint(model, checkpoint_dir, pack_experts_fn=pack_experts_fn)
    _maybe_pack_dep_router_fc1(model)

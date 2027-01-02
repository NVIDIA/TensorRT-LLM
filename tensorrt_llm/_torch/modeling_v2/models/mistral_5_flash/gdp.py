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
"""GDP with packed prefill substeps and indexed per-request decode state."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch.nn import functional as F

from .attention_metadata import generation_width
from .ops.ssm.causal_conv import causal_conv_prefill, causal_conv_update
from .ops.ssm.gdp import gdp_decode, gdp_recurrent


def _verify_conv(
    raw: torch.Tensor,
    weight: torch.Tensor,
    cache: Any,
    slots: torch.Tensor,
    intermediate_rows: torch.Tensor,
    width: int,
) -> torch.Tensor:
    """Keep the committed window intact until the executor selects an accepted candidate."""
    batch, channels = slots.numel(), raw.shape[-1]
    windows = cache.conv.index_select(0, slots.clamp_min(0).long())
    local = torch.arange(batch, device=slots.device, dtype=slots.dtype)
    local = torch.where(slots >= 0, local, -1)
    rows = intermediate_rows.long()
    candidates = raw.reshape(batch, width, channels)
    outputs = []
    for step in range(width):
        # causal_conv1d_update overwrites its input with the convolved result.
        token = candidates[:, step].clone(memory_format=torch.contiguous_format)
        causal_conv_update(token.unsqueeze(-1), weight, windows, local)
        cache.intermediate_conv_window[:, step].index_copy_(0, rows, windows)
        outputs.append(token)
    return torch.stack(outputs, dim=1).flatten(0, 1)


def _prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    pool: torch.Tensor,
    slots: torch.Tensor,
    resumed: torch.Tensor,
    bounds: torch.Tensor,
) -> torch.Tensor:
    tokens, heads, key_dim = q.shape
    steps = v.shape[1]
    queries = q.new_zeros(tokens, steps, heads, key_dim)
    queries[:, -1] = q
    # The first Householder update applies the token's log decay. The other
    # updates retain all prior state. Pass log gates directly to avoid an
    # epsilon offset when converting very small linear gates back to logs.
    gates = log_decay.new_zeros(tokens, steps, heads)
    gates[:, 0] = log_decay
    initial = torch.where(resumed[:, None, None, None].bool(), pool[slots], 0.0)
    # The recurrent op reads and writes a contiguous [request, head, V, K] pool.
    # The cache manager may expose a strided plane, so scatter the final states back.
    local_slots = torch.arange(slots.numel(), device=slots.device, dtype=torch.int64)
    output = gdp_recurrent(
        q=queries.flatten(0, 1).unsqueeze(0),
        k=k.flatten(0, 1).unsqueeze(0),
        v=v.flatten(0, 1).unsqueeze(0),
        g=gates.flatten(0, 1).unsqueeze(0),
        beta=beta.flatten(0, 1).float().unsqueeze(0),
        scale=key_dim**-0.5,
        state=initial,
        slots=local_slots,
        cu_seqlens=bounds * steps,
    )
    pool[slots] = initial
    return output.squeeze(0).unflatten(0, (tokens, steps))[:, -1]


@dataclass(frozen=True)
class GdpStep:
    contexts: int
    ctx_tokens: int
    decodes: int
    width: int
    slots: torch.Tensor
    resumed: torch.Tensor | None
    bounds: torch.Tensor | None
    long_bounds: torch.Tensor | None
    intermediate_rows: torch.Tensor | None


def prepare_gdp_step(md: Any, n_rows: int) -> GdpStep:
    """Read host-side batch geometry once, before a Target's captured forward."""
    contexts = md.num_contexts
    ctx_tokens = md.num_ctx_tokens if contexts else 0
    meta = md.mamba_metadata
    slots = meta.state_indices[: md.seq_lens.shape[0]]
    decodes = slots.shape[0] - contexts
    width = generation_width(n_rows - ctx_tokens, decodes)
    return GdpStep(
        contexts,
        ctx_tokens,
        decodes,
        width,
        slots,
        meta.has_initial_states[:contexts] if contexts else None,
        meta.query_start_loc[: contexts + 1] if contexts else None,
        meta.query_start_loc_long[: contexts + 1] if contexts else None,
        md.kv_cache_manager.intermediate_state_indices[:decodes] if decodes and width > 1 else None,
    )


def gdp_mixer(
    core: Any,
    layer: Mapping[str, Any],
    x: torch.Tensor,
    md: Any,
    layer_idx: int,
    *,
    step: GdpStep | None = None,
) -> torch.Tensor:
    if x.shape[0] == 0:
        return x.new_empty((0, core.gdp_v))
    projection = core.mm(x, layer["gdp_in"])
    gate, raw, beta, time = projection.split(
        (core.gdp_v, core.gdp_conv, core.m * core.gdp_heads, core.gdp_heads), dim=-1
    )
    step = prepare_gdp_step(md, x.shape[0]) if step is None else step
    contexts, ctx_tokens, decodes = step.contexts, step.ctx_tokens, step.decodes
    tokens_per_decode, slots = step.width, step.slots
    cache = md.kv_cache_manager.mamba_layer_cache(layer_idx)
    rows = raw
    if contexts:
        offsets = step.bounds
        resumed = step.resumed
        convolved = torch.empty_like(raw[:ctx_tokens], memory_format=torch.contiguous_format)
        causal_conv_prefill(
            raw[:ctx_tokens].T,
            layer["gdp_conv"],
            cache.conv,
            offsets,
            slots[:contexts],
            resumed,
            convolved.T,
        )
        rows = convolved
    if decodes:
        tail = raw[ctx_tokens:]
        if tokens_per_decode > 1:
            intermediate_rows = step.intermediate_rows
            tail = _verify_conv(
                tail,
                layer["gdp_conv"],
                cache,
                slots[contexts:],
                intermediate_rows,
                tokens_per_decode,
            )
        else:
            causal_conv_update(tail.unsqueeze(-1), layer["gdp_conv"], cache.conv, slots[contexts:])
        rows = torch.cat((convolved, tail)) if contexts else tail
    h, m, dv, dk = core.gdp_heads, core.m, core.gdp_dv, core.gdp_dk
    # The family runs one key group per value head.
    v, k, q = rows.split((m * h * dv, m * h * dk, h * dk), dim=-1)
    v = v.reshape(-1, m, h, dv)
    k = k.reshape(-1, m, h, dk)
    q = q.reshape(-1, h, dk)
    log_decay = -layer["gdp_a_log"].float().exp() * F.softplus(time.float() + layer["gdp_dt_bias"])
    log_decay = log_decay.clamp_min(-core.gdp_g_clamp_value)
    beta = beta.sigmoid().view(-1, m, h)
    out = x.new_empty((x.shape[0], h, dv))
    if contexts:
        out[:ctx_tokens] = _prefill(
            q[:ctx_tokens],
            k[:ctx_tokens],
            v[:ctx_tokens],
            log_decay[:ctx_tokens],
            beta[:ctx_tokens],
            cache.temporal,
            slots[:contexts].long(),
            resumed,
            step.long_bounds,
        )
    if decodes:
        state = cache.temporal
        intermediate = cache.intermediate_ssm if tokens_per_decode > 1 else None
        gdp_decode(
            q[ctx_tokens:].contiguous(),
            k[ctx_tokens:].contiguous(),
            v[ctx_tokens:].contiguous(),
            log_decay[ctx_tokens:].exp().contiguous(),
            beta[ctx_tokens:].contiguous(),
            state,
            slots[contexts:],
            out[ctx_tokens:],
            intermediate,
            intermediate_rows if tokens_per_decode > 1 else None,
            tokens_per_decode,
        )
    gated = out.float() * F.silu(gate.float().reshape_as(out))
    normalized = gated * torch.rsqrt(gated.square().mean(-1, keepdim=True) + core.gdp_eps)
    return (normalized.flatten(1) * layer["gdp_norm"].float()).to(x.dtype)

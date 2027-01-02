# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GDP with packed prefill substeps, replay decode, and indexed per-request decode state."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import torch
from torch.nn import functional as F

from .attention_metadata import generation_width
from .gdp_replay import gdp_replay_decode, seed_conv_ring
from .ops.ssm.causal_conv import causal_conv_prefill, causal_conv_update
from .ops.ssm.gdp import gdp_decode, gdp_recurrent
from .ops.ssm.gdp_chunked import (
    gdp_chunked_prefill,
    gdp_state_gather_fp32,
    gdp_state_scatter,
    supports_chunked_prefill,
)
from .ops.ssm.gdp_conv_prefill import fast_causal_conv1d_fwd
from .ops.ssm.gdp_decay_beta import gdp_decay_beta
from .ops.ssm.gdp_norm import gated_rmsnorm, gdp_gated_rmsnorm, supports_gated_rmsnorm
from .ops.ssm.gdp_recurrent import gdp_ordered_prefill, supports_ordered_prefill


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


def pack_substeps(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Lay out each token's Householder updates as consecutive substeps of the recurrence.

    Only the last substep reads the token's query. This is the layout of `ops.ssm.gdp_pack`.
    """
    tokens, heads, key_dim = q.shape
    steps = v.shape[1]
    queries = q.new_zeros(tokens, steps, heads, key_dim)
    queries[:, -1] = q
    # The first Householder update applies the token's log decay. The other
    # updates retain all prior state. Pass log gates directly to avoid an
    # epsilon offset when converting very small linear gates back to logs.
    gates = log_decay.new_zeros(tokens, steps, heads)
    gates[:, 0] = log_decay
    return (
        queries.flatten(0, 1),
        k.flatten(0, 1),
        v.flatten(0, 1),
        gates.flatten(0, 1),
        beta.flatten(0, 1).float(),
    )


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
    *,
    prepared_state: bool = False,
    pack: Callable[..., tuple[torch.Tensor, ...]] | None = None,
    recurrence: Callable[..., torch.Tensor] | None = None,
) -> torch.Tensor:
    # With None, each call reads `pack_substeps` and `gdp_recurrent` from this module.
    pack = pack_substeps if pack is None else pack
    recurrence = gdp_recurrent if recurrence is None else recurrence
    tokens, heads, key_dim = q.shape
    steps = v.shape[1]
    queries, keys, values, gates, betas = pack(q, k, v, log_decay, beta)
    # The recurrent op reads and writes a contiguous [request, head, V, K] pool.
    # Reuse prepared FP32 scratch in place; gather and scatter unprepared pools.
    if prepared_state:
        initial = pool if pool.is_contiguous() else pool.contiguous()
    else:
        initial = torch.where(resumed[:, None, None, None].bool(), pool[slots], 0.0)
    local_slots = torch.arange(slots.numel(), device=slots.device, dtype=torch.int64)
    output = recurrence(
        q=queries.unsqueeze(0),
        k=keys.unsqueeze(0),
        v=values.unsqueeze(0),
        g=gates.unsqueeze(0),
        beta=betas.unsqueeze(0),
        scale=key_dim**-0.5,
        state=initial,
        slots=local_slots,
        cu_seqlens=bounds * steps,
    )
    if prepared_state:
        if initial.data_ptr() != pool.data_ptr():
            pool.copy_(initial)
    else:
        pool[slots] = initial
    return output.squeeze(0).unflatten(0, (tokens, steps))[:, -1]


@dataclass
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
    ctx_longest: int = 0
    ctx_cu_cpu: torch.Tensor | None = None
    ctx_slots_cpu: Sequence[int] | torch.Tensor | None = None


def prepare_gdp_step(md: Any, n_rows: int, *, batch_invariant: bool = False) -> GdpStep:
    """Read host-side batch geometry once, before a Target's captured forward."""
    contexts = md.num_contexts
    ctx_tokens = md.num_ctx_tokens if contexts else 0
    meta = md.mamba_metadata
    slots = meta.state_indices[: md.seq_lens.shape[0]]
    decodes = slots.shape[0] - contexts
    width = generation_width(n_rows - ctx_tokens, decodes)
    intermediate_indices = getattr(md.kv_cache_manager, "intermediate_state_indices", None)
    ctx_longest = 0
    ctx_cu_cpu = None
    ctx_slots_cpu: Sequence[int] | torch.Tensor | None = None
    if contexts:
        ctx_lens_cpu = md.seq_lens[:contexts]
        ctx_longest = int(ctx_lens_cpu.max())
        if not batch_invariant:
            ctx_cu_cpu = torch.zeros(contexts + 1, dtype=torch.int32)
            torch.cumsum(ctx_lens_cpu.to(dtype=torch.int32), 0, out=ctx_cu_cpu[1:])
        meta_slots_cpu = getattr(meta, "state_indices_cpu", None)
        if meta_slots_cpu is not None:
            ctx_slots_cpu = meta_slots_cpu[:contexts]
    return GdpStep(
        contexts,
        ctx_tokens,
        decodes,
        width,
        slots,
        meta.has_initial_states[:contexts] if contexts else None,
        meta.query_start_loc[: contexts + 1] if contexts else None,
        meta.query_start_loc_long[: contexts + 1] if contexts else None,
        intermediate_indices[:decodes]
        if decodes and width > 1 and intermediate_indices is not None
        else None,
        ctx_longest,
        ctx_cu_cpu,
        ctx_slots_cpu,
    )


def gdp_mixer(
    core: Any,
    layer: Mapping[str, Any],
    x: torch.Tensor,
    md: Any,
    layer_idx: int,
    *,
    step: GdpStep | None = None,
    projection: torch.Tensor | None = None,
    out_buf: torch.Tensor | None = None,
    x_q: Any = None,
) -> torch.Tensor:
    if projection is None:
        if x.shape[0] == 0:
            return x.new_empty((0, core.gdp_v))
        projection = (
            core.mm(x, layer["gdp_in"], quantized=x_q)
            if x_q is not None
            else core.mm(x, layer["gdp_in"])
        )
    elif projection.shape[0] == 0:
        return out_buf if out_buf is not None else projection.new_empty((0, core.gdp_v))
    cache = md.kv_cache_manager.mamba_layer_cache(layer_idx)
    if getattr(cache, "replay", None) is None:
        return _recurrent_rows(
            core,
            layer,
            projection,
            md,
            cache,
            md.seq_lens.shape[0],
            step=step,
            out_buf=out_buf,
        )
    # Decode rows verify their draft with the replay op; context rows keep the packed prefill,
    # which writes the native state. Replay planes in the state slots take the prefill state as
    # their checkpoint and get their conv ring seeded here; replay slots of their own are seeded
    # when the request first decodes.
    contexts = md.num_contexts if step is None else step.contexts
    ctx_tokens = (md.num_ctx_tokens if contexts else 0) if step is None else step.ctx_tokens
    decodes = (md.seq_lens.shape[0] - contexts) if step is None else step.decodes
    full_out = (
        out_buf
        if out_buf is not None
        else (
            projection.new_empty((projection.shape[0], core.gdp_v))
            if (contexts and decodes)
            else None
        )
    )
    dec_buf = full_out[ctx_tokens:] if full_out is not None else None
    decoded = (
        gdp_replay_decode(core, layer, projection[ctx_tokens:], cache, decodes, out_buf=dec_buf)
        if decodes
        else None
    )
    if not contexts:
        if full_out is not None and decoded.data_ptr() != full_out.data_ptr():
            full_out.copy_(decoded)
            return full_out
        return decoded
    ctx_buf = full_out[:ctx_tokens] if full_out is not None else None
    conv_ring = (
        cache.conv_ring if (not cache.replay.own_slots and cache.conv_ring is not None) else None
    )
    prefilled, ring_seeded = _recurrent_rows(
        core,
        layer,
        projection[:ctx_tokens],
        md,
        cache,
        contexts,
        step=step,
        contexts_only=True,
        out_buf=ctx_buf,
        conv_ring=conv_ring,
        return_ring_seeded=True,
    )
    if not cache.replay.own_slots and not ring_seeded:
        seed_conv_ring(cache, md.mamba_metadata.state_indices[:contexts])
    if full_out is None:
        return prefilled
    if prefilled.data_ptr() != ctx_buf.data_ptr():
        ctx_buf.copy_(prefilled)
    if decodes and decoded.data_ptr() != dec_buf.data_ptr():
        dec_buf.copy_(decoded)
    return full_out


def _recurrent_rows(
    core: Any,
    layer: Mapping[str, Any],
    projection: torch.Tensor,
    md: Any,
    cache: Any,
    num_rows: int,
    *,
    step: GdpStep | None = None,
    contexts_only: bool = False,
    out_buf: torch.Tensor | None = None,
    conv_ring: torch.Tensor | None = None,
    return_ring_seeded: bool = False,
) -> Any:
    """Conv, recurrence, and gated RMSNorm of the first ``num_rows`` requests' rows."""
    batch_invariant = getattr(core, "batch_invariant", False)
    gate, raw, beta, time = projection.split(
        (core.gdp_v, core.gdp_conv, core.m * core.gdp_heads, core.gdp_heads), dim=-1
    )
    meta = md.mamba_metadata
    if step is not None:
        contexts = step.contexts
        ctx_tokens = step.ctx_tokens
        slots = step.slots[:contexts] if contexts_only else step.slots
        decodes = 0 if contexts_only else step.decodes
        tokens_per_decode = 1 if contexts_only else step.width
        resumed = step.resumed
        offsets = step.bounds
        long_bounds = step.long_bounds
        intermediate_rows = None if contexts_only else step.intermediate_rows
    else:
        contexts = md.num_contexts
        ctx_tokens = md.num_ctx_tokens if contexts else 0
        slots = meta.state_indices[:num_rows]
        decodes = 0 if contexts_only else (slots.shape[0] - contexts)
        tokens_per_decode = (
            1 if contexts_only else generation_width(projection.shape[0] - ctx_tokens, decodes)
        )
        resumed = meta.has_initial_states[:contexts] if contexts else None
        offsets = meta.query_start_loc[: contexts + 1] if contexts else None
        long_bounds = meta.query_start_loc_long[: contexts + 1] if contexts else None
        intermediate_indices = getattr(md.kv_cache_manager, "intermediate_state_indices", None)
        intermediate_rows = (
            intermediate_indices[:decodes]
            if decodes and tokens_per_decode > 1 and intermediate_indices is not None
            else None
        )
    ring_seeded = False
    convolved = None
    longest = 0
    cu_cpu: torch.Tensor | None = None
    if contexts:
        if step is not None and step.ctx_longest > 0:
            longest = step.ctx_longest
            cu_cpu = None if batch_invariant else step.ctx_cu_cpu
        else:
            ctx_lens_cpu = md.seq_lens[:contexts]
            longest = int(ctx_lens_cpu.max())
            if not batch_invariant:
                cu_cpu = torch.zeros(contexts + 1, dtype=torch.int32)
                torch.cumsum(ctx_lens_cpu.to(dtype=torch.int32), 0, out=cu_cpu[1:])
        conv_scratch = getattr(md, "_gdp_conv_scratch", None)
        if (
            conv_scratch is None
            or conv_scratch.shape[0] < ctx_tokens
            or conv_scratch.shape[1] != raw.shape[1]
            or conv_scratch.dtype != raw.dtype
            or conv_scratch.device != raw.device
        ):
            conv_scratch = torch.empty(
                (ctx_tokens, raw.shape[1]), dtype=raw.dtype, device=raw.device
            )
            md._gdp_conv_scratch = conv_scratch
        convolved = conv_scratch[:ctx_tokens]
        if not batch_invariant and fast_causal_conv1d_fwd(
            raw[:ctx_tokens],
            layer["gdp_conv"],
            cache.conv,
            offsets,
            slots[:contexts],
            resumed,
            convolved,
            longest,
            conv_ring=conv_ring,
        ):
            ring_seeded = conv_ring is not None
        else:
            causal_conv_prefill(
                raw[:ctx_tokens].T,
                layer["gdp_conv"],
                cache.conv,
                offsets,
                slots[:contexts],
                resumed,
                convolved.T,
            )
    tail = None
    if decodes:
        tail = raw[ctx_tokens:]
        if tokens_per_decode > 1:
            tail = core.gdp_verify_conv(
                tail,
                layer["gdp_conv"],
                cache,
                slots[contexts:],
                intermediate_rows,
                tokens_per_decode,
            )
        else:
            causal_conv_update(tail.unsqueeze(-1), layer["gdp_conv"], cache.conv, slots[contexts:])

    h, m, dv, dk = core.gdp_heads, core.m, core.gdp_dv, core.gdp_dk
    if (
        not batch_invariant
        and time.is_cuda
        and time.stride(-1) == 1
        and beta.stride(-1) == 1
        and projection.shape[0] > 0
    ):
        g_lin_start = ctx_tokens if decodes else projection.shape[0]
        log_decay, g_lin, beta = gdp_decay_beta(
            time,
            beta,
            layer["gdp_a_log"],
            layer["gdp_dt_bias"],
            core.gdp_g_clamp_value,
            m,
            g_lin_start=g_lin_start,
        )
    else:
        log_decay = -layer["gdp_a_log"].float().exp() * F.softplus(
            time.float() + layer["gdp_dt_bias"]
        )
        log_decay = log_decay.clamp_min(-core.gdp_g_clamp_value)
        g_lin = None
        beta = beta.sigmoid().view(-1, m, h)

    out = None if (contexts and not decodes) else projection.new_empty((projection.shape[0], h, dv))
    if contexts:
        vc, kc, qc = convolved.split((m * h * dv, m * h * dk, h * dk), dim=-1)
        vc = vc.reshape(-1, m, h, dv)
        kc = kc.reshape(-1, m, h, dk)
        qc = qc.reshape(-1, h, dk)
        pool, pool_slots = cache.temporal, slots[:contexts]
        gathered_fp32 = False
        slots_cpu: Sequence[int] | torch.Tensor | None = None
        if pool.dtype != torch.float32:
            fp32_cache = getattr(md, "_gdp_fp32_state_cache", None)
            need_shape = (contexts, *pool.shape[1:])
            if (
                fp32_cache is None
                or fp32_cache[0].shape[0] < contexts
                or fp32_cache[0].shape[1:] != pool.shape[1:]
                or fp32_cache[0].device != pool.device
            ):
                scratch_fp32 = torch.empty(need_shape, dtype=torch.float32, device=pool.device)
                arange_i32 = torch.arange(contexts, dtype=torch.int32, device=pool.device)
                md._gdp_fp32_state_cache = (scratch_fp32, arange_i32)
            else:
                scratch_fp32, arange_i32 = fp32_cache
            pool = scratch_fp32[:contexts]
            gdp_state_gather_fp32(
                cache.temporal, pool, pool_slots, resumed, meta.use_initial_states
            )
            pool_slots = arange_i32[:contexts]
            slots_cpu = range(contexts)
            gathered_fp32 = True
        else:
            if step is not None and step.ctx_slots_cpu is not None:
                slots_cpu = step.ctx_slots_cpu
            else:
                meta_slots_cpu = getattr(meta, "state_indices_cpu", None)
                if meta_slots_cpu is not None:
                    slots_cpu = meta_slots_cpu[:contexts]
                elif not pool_slots.is_cuda or not torch.cuda.is_current_stream_capturing():
                    slots_cpu = pool_slots.tolist()
                if step is not None and slots_cpu is not None:
                    step.ctx_slots_cpu = slots_cpu
        context = (qc, kc, vc, log_decay[:ctx_tokens], beta[:ctx_tokens], pool)
        prefilled = None
        if not batch_invariant and supports_chunked_prefill(*context, longest):
            prefilled = gdp_chunked_prefill(
                *context,
                pool_slots,
                resumed,
                offsets,
                meta.use_initial_states,
                cu_seqlens_cpu=cu_cpu,
                longest=longest,
                skip_zero=gathered_fp32,
                slots_cpu=slots_cpu,
            )
        if prefilled is None:
            # The cuDNN chunked kernel above runs first where it can. Otherwise a recurrence that
            # the decoder class binds at load runs in `_prefill`, on the layout it binds. Without
            # that binding the ordered kernel runs where it can, else `_prefill` with
            # `gdp_recurrent`; a layout bound alone does not change this order. The pool here is
            # FP32: an FP16 pool was gathered into FP32 scratch above.
            recurrence = getattr(core, "gdp_prefill_recurrence", gdp_recurrent)
            if recurrence is not gdp_recurrent:
                pack = getattr(core, "gdp_prefill_pack", pack_substeps)
                prefill = partial(_prefill, pack=pack, recurrence=recurrence)
            elif supports_ordered_prefill(*context):
                prefill = gdp_ordered_prefill
            else:
                prefill = _prefill
            prefill_slots = pool_slots if gathered_fp32 else pool_slots.long()
            prefilled = prefill(
                *context, prefill_slots, resumed, long_bounds, prepared_state=gathered_fp32
            )
        if gathered_fp32:
            gdp_state_scatter(pool, cache.temporal, slots[:contexts])
        if out is None:
            out = prefilled
        else:
            out[:ctx_tokens] = prefilled
    if decodes:
        vd, kd, qd = tail.split((m * h * dv, m * h * dk, h * dk), dim=-1)
        vd = vd.reshape(-1, m, h, dv)
        kd = kd.reshape(-1, m, h, dk)
        qd = qd.reshape(-1, h, dk)
        state = cache.temporal
        intermediate = cache.intermediate_ssm if tokens_per_decode > 1 else None
        g_dec = g_lin if g_lin is not None else log_decay[ctx_tokens:].exp()
        gdp_decode(
            qd.contiguous(),
            kd.contiguous(),
            vd.contiguous(),
            g_dec.contiguous(),
            beta[ctx_tokens:].contiguous(),
            state,
            slots[contexts:],
            out[ctx_tokens:],
            intermediate,
            intermediate_rows if tokens_per_decode > 1 else None,
            tokens_per_decode,
        )

    if not batch_invariant:
        result = gdp_gated_rmsnorm(out, gate, layer["gdp_norm"], core.gdp_eps, out=out_buf)
    else:
        if supports_gated_rmsnorm(out, gate, layer["gdp_norm"]):
            result = gated_rmsnorm(out, gate, layer["gdp_norm"], core.gdp_eps)
        else:
            gated = out.float() * F.silu(gate.float().reshape_as(out))
            normalized = gated * torch.rsqrt(gated.square().mean(-1, keepdim=True) + core.gdp_eps)
            result = (normalized.flatten(1) * layer["gdp_norm"].float()).to(projection.dtype)
        if out_buf is not None and result.data_ptr() != out_buf.data_ptr():
            out_buf.copy_(result)
            result = out_buf
    return (result, ring_seeded) if return_ring_seeded else result

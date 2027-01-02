# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Expert selection and ungated BF16 or block-scaled routed experts."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch.nn import functional as F

from tensorrt_llm._torch.moe.fused_moe.triton_dequant_nvfp4 import build_active_expert_mask

from .kernels.dense.clamped_relu2 import supports_clamped_relu2
from .kernels.moe.routing_tail import supports_selected_weights
from .ops.activation.clamped_relu2 import clamped_relu2 as _clamped_relu2_op
from .ops.activation.clamped_relu2_fp8 import clamped_relu2_fp8 as _clamped_relu2_fp8_op
from .ops.activation.clamped_relu2_nvfp4 import clamped_relu2_nvfp4 as _clamped_relu2_nvfp4_op
from .ops.moe.routing_tail import routing_tail

# Expert rows (tokens x slots + 1) whose activation a bounded call computes at once. A call with at
# most this many rows computes it in one expression, as an unbounded call does. A decode CUDA graph
# of at most this many rows therefore captures the same kernels.
_ACT_ROWS = 16384


def routing_weights(
    logits: torch.Tensor, bias: torch.Tensor, topk: int, scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select on corrected logits and weight the selected experts by their unbiased scores."""
    ids = torch.topk(logits + bias, topk, dim=-1, sorted=False).indices
    if logits.is_cuda and supports_selected_weights(logits, ids):
        return routing_tail(logits, ids, scale)
    weights = torch.sigmoid(logits).gather(1, ids)
    if topk > 1:
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
    return weights * scale, ids.int()


def soft_clamped_relu2(x: torch.Tensor, clamp: float) -> torch.Tensor:
    limited = (clamp * torch.tanh(x.float() / clamp)).to(x.dtype)
    return limited.relu().square()


def clamped_relu2(
    x: torch.Tensor, clamp: float, row_scale: torch.Tensor | None = None
) -> torch.Tensor:
    """Soft-clamped squared ReLU; ``row_scale`` multiplies each row in FP32 before rounding."""
    if x.is_cuda and supports_clamped_relu2(x, clamp, row_scale=row_scale):
        return _clamped_relu2_op(x, clamp, row_scale)
    activated = soft_clamped_relu2(x, clamp)
    if row_scale is not None:
        activated = (activated.float() * row_scale.unsqueeze(-1)).to(x.dtype)
    return activated


def clamped_relu2_q(
    x: torch.Tensor,
    clamp: float,
    plan: Any = None,
) -> tuple[torch.Tensor, Any]:
    """Compute soft-clamped squared ReLU and optionally produce quantized output for ``plan``."""
    if plan is not None and x.is_cuda and plan.wants(x.shape[0]):
        if plan.kind == "fp8" and supports_clamped_relu2(x, clamp, quant=1, q_scale=plan.scale):
            return _clamped_relu2_fp8_op(x, clamp, plan.scale)
        if plan.kind == "nvfp4" and supports_clamped_relu2(x, clamp, quant=2, q_scale=plan.scale):
            y, q_data, q_sf = _clamped_relu2_nvfp4_op(x, clamp, plan.scale)
            return y, (q_data, q_sf)
    return clamped_relu2(x, clamp), None


def _check_act_rows(act_rows: int | None) -> None:
    """Raise unless ``act_rows`` is None or a positive number of rows."""
    if act_rows is not None and act_rows <= 0:
        # A negative block size would skip the activation of every row.
        raise ValueError(f"act_rows must be None or a positive number of rows, got {act_rows}.")


def _weighted_clamped_relu2_(
    hidden: torch.Tensor, scale: torch.Tensor, clamp: float, rows: int, *, fused_scale: bool
) -> torch.Tensor:
    """Weight the clamped activation of ``hidden`` in place, ``rows`` rows at a time.

    Each block holds the expression of the unbounded call for its rows:
    ``clamped_relu2(h, clamp, scale)`` with ``fused_scale``, else
    ``(clamped_relu2(h, clamp).float() * scale[:, None]).to(h.dtype)``. Both compute each row
    from that row and its weight alone, so the result is bitwise the same. The loop count depends
    only on the shape: the loop has no host synchronization, and a CUDA graph can capture it.

    Args:
        hidden: [R, I] expert activations; overwritten with the result.
        scale: [R] FP32 routing weight of each row.
        clamp: Activation clamp value.
        rows: Rows per block.
        fused_scale: Whether the unbounded call passes ``scale`` to ``clamped_relu2``.

    Returns:
        ``hidden``.
    """
    for start in range(0, hidden.shape[0], rows):
        h = hidden[start : start + rows]
        block_scale = scale[start : start + rows]
        if fused_scale:
            h.copy_(clamped_relu2(h, clamp, block_scale))
        else:
            h.copy_((clamped_relu2(h, clamp).float() * block_scale[:, None]).to(h.dtype))
    return hidden


def grouped_experts_reference(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    scores: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    ep_rank: int,
    clamp: float,
) -> torch.Tensor:
    """Plain-PyTorch FP32 per-expert reference for ungated routed experts."""
    num_tokens, hidden = x.shape
    if num_tokens == 0:
        return x.float()
    num_local = up.shape[0]
    topk = expert_ids.shape[1]
    out = torch.zeros((num_tokens, hidden), dtype=torch.float32, device=x.device)
    ids_cpu = expert_ids.tolist()
    base = ep_rank * num_local
    for tok in range(num_tokens):
        x_row = x[tok : tok + 1].float()
        for slot in range(topk):
            local_e = int(ids_cpu[tok][slot]) - base
            if 0 <= local_e < num_local:
                h = (x_row @ up[local_e].float().T).to(x.dtype)
                h = (soft_clamped_relu2(h, clamp).float() * scores[tok, slot].float()).to(x.dtype)
                y = (h.float() @ down[local_e].float().T).to(x.dtype)
                out[tok] += y[0].float()
    return out


#: Routed slots (token x top-k) one pass of the BF16 experts holds; longer calls run in token
#: chunks so the activation of the routed rows stays bounded at large prefill chunks.
_MAX_BF16_SLOTS = 1 << 17


def grouped_experts(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    scores: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    ep_rank: int,
    clamp: float,
    *,
    mm_fn: Callable[..., torch.Tensor] = F.grouped_mm,
    act_rows: int | None = None,
) -> torch.Tensor:
    """Apply the routing weight before the down projection and sum slots in FP32.

    Calls of more than ``_MAX_BF16_SLOTS`` routed slots run in token chunks; every token's
    result comes from its own slots alone. With ``act_rows``, a chunk with more expert rows
    computes their activation in place, in blocks of ``act_rows`` rows, and the result is bitwise
    the same. None computes it in one expression.
    """
    _check_act_rows(act_rows)
    if x.shape[0] == 0:
        return x.float()
    chunk = max(1, _MAX_BF16_SLOTS // expert_ids.shape[1])
    if x.shape[0] <= chunk:
        return _grouped_experts(
            x, expert_ids, scores, up, down, ep_rank, clamp, mm_fn=mm_fn, act_rows=act_rows
        )
    return torch.cat(
        [
            _grouped_experts(
                x[i : i + chunk],
                expert_ids[i : i + chunk],
                scores[i : i + chunk],
                up,
                down,
                ep_rank,
                clamp,
                mm_fn=mm_fn,
                act_rows=act_rows,
            )
            for i in range(0, x.shape[0], chunk)
        ]
    )


def _grouped_experts(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    scores: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    ep_rank: int,
    clamp: float,
    *,
    mm_fn: Callable[..., torch.Tensor] = F.grouped_mm,
    act_rows: int | None = None,
) -> torch.Tensor:
    num_local = up.shape[0]
    local = expert_ids.flatten() - ep_rank * num_local
    # Remote experts sort after the last local group. Keep a fixed number of rows
    # so graph replay can change every token's routing decision.
    local = torch.where((local >= 0) & (local < num_local), local, num_local)
    ordered, perm = local.sort(stable=True)
    groups = torch.arange(num_local, device=x.device, dtype=ordered.dtype)
    ends = torch.searchsorted(ordered, groups, right=True, out_int32=True)
    tokens = perm // expert_ids.shape[1]
    # grouped_mm permits an unused suffix. Retain one spare row even on EP1.
    rows = F.pad(x[tokens], (0, 0, 0, 1))
    hidden = mm_fn(rows, up.transpose(1, 2), offs=ends)
    del rows
    scale = F.pad(scores.flatten()[perm], (0, 1))
    if act_rows is not None and hidden.shape[0] > act_rows:
        _weighted_clamped_relu2_(hidden, scale, clamp, act_rows, fused_scale=True)
    else:
        hidden = clamped_relu2(hidden, clamp, scale)
    result = mm_fn(hidden, down.transpose(1, 2), offs=ends)[:-1]
    del hidden
    result = torch.where((ordered < num_local)[:, None], result, 0)
    slots = torch.empty_like(result).index_copy_(0, perm, result)
    return slots.view(x.shape[0], expert_ids.shape[1], x.shape[1]).float().sum(1)


def grouped_chunked_experts(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    scores: torch.Tensor,
    num_local: int,
    dequant_up: Callable[[int, int, torch.Tensor], torch.Tensor],
    dequant_down: Callable[[int, int, torch.Tensor], torch.Tensor],
    ep_rank: int,
    clamp: float,
    chunk_size: int = 64,
    *,
    mm_fn: Callable[..., torch.Tensor] = F.grouped_mm,
    act_rows: int | None = _ACT_ROWS,
) -> torch.Tensor:
    """Dequantize only active local experts in bounded chunks and run ungated grouped_mm.

    ``act_rows`` bounds the activation of each chunk as in ``grouped_experts``; None computes it in
    one expression.
    """
    _check_act_rows(act_rows)
    if x.shape[0] == 0:
        return x.float()
    local = expert_ids - ep_rank * num_local
    is_local = (local >= 0) & (local < num_local)
    # Keep active-mask scatter CUDA-graph-safe by routing remote IDs to a trailing sentinel slot.
    safe_ids = torch.where(is_local, local, num_local)
    active_mask = build_active_expert_mask(safe_ids, num_local + 1)[:num_local]
    local_flat = local.flatten()
    scores_flat = scores.flatten()
    topk = expert_ids.shape[1]
    slots: torch.Tensor | None = None
    for start in range(0, num_local, chunk_size):
        end = min(start + chunk_size, num_local)
        chunk = end - start
        in_chunk = (local_flat >= start) & (local_flat < end)
        chunk_local = torch.where(in_chunk, local_flat - start, chunk)
        ordered, perm = chunk_local.sort(stable=True)
        groups = torch.arange(chunk, device=x.device, dtype=ordered.dtype)
        ends = torch.searchsorted(ordered, groups, right=True, out_int32=True)
        tokens = perm // topk
        rows = F.pad(x[tokens], (0, 0, 0, 1))
        chunk_active = active_mask[start:end]
        up_bf16 = dequant_up(start, end, chunk_active)
        hidden = mm_fn(rows, up_bf16.transpose(1, 2), offs=ends)
        del up_bf16, rows
        scale = F.pad(scores_flat[perm], (0, 1))
        if act_rows is not None and hidden.shape[0] > act_rows:
            _weighted_clamped_relu2_(hidden, scale, clamp, act_rows, fused_scale=False)
        else:
            hidden = (clamped_relu2(hidden, clamp).float() * scale[:, None]).to(x.dtype)
        down_bf16 = dequant_down(start, end, chunk_active)
        result = mm_fn(hidden, down_bf16.transpose(1, 2), offs=ends)[:-1]
        del down_bf16, hidden
        result = torch.where((ordered < chunk)[:, None], result, 0)
        chunk_slots = torch.empty_like(result).index_copy_(0, perm, result)
        slots = chunk_slots if slots is None else slots.add_(chunk_slots)
        # On the first chunk, slots is chunk_slots: del drops only the names.
        del result, chunk_slots
    assert slots is not None
    return slots.view(x.shape[0], topk, x.shape[1]).float().sum(1)


def grouped_quantized_experts(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    scores: torch.Tensor,
    up: Any,
    down: Any,
    ep_rank: int,
    clamp: float,
) -> torch.Tensor:
    """Run two block-scaled projections around the slot-weighted expert activation."""
    ntokens, topk = expert_ids.shape
    if ntokens == 0:
        return x.float()
    num_local = up.weight.shape[0]
    local = expert_ids.flatten() - ep_rank * num_local
    local = torch.where((local >= 0) & (local < num_local), local, num_local)
    ordered, perm = local.sort(stable=True)
    boundaries = torch.searchsorted(
        ordered, torch.arange(num_local + 1, device=x.device, dtype=ordered.dtype)
    )
    counts = boundaries.diff().to(torch.int32)
    # Every token chooses distinct experts. No expert can have more than ntokens
    # assignments. Up to 1024 padded rows fit in the per-pair activation workspace.
    rows = min(ntokens, 128)
    # The NVFP4 GEMM requires a 16-byte aligned FP32 alpha pointer at the start
    # of each consecutive expert batch. Slice at multiples of four experts.
    per_batch = min(num_local, (1024 // rows // 4) * 4)
    # For large eager prefill a single count read gives the number of tiles in
    # each group. Graph replay must permit routes to change after capture.
    eager_counts = None
    if ntokens > rows and not torch.cuda.is_current_stream_capturing():
        eager_counts = counts.tolist()

    sink = ntokens * topk
    slots = x.new_zeros((sink + 1, x.shape[-1]))
    row = torch.arange(rows, device=x.device)
    for first in range(0, num_local, per_batch):
        last = min(first + per_batch, num_local)
        max_count = ntokens if eager_counts is None else max(eager_counts[first:last])
        for base in range(0, max_count, rows):
            mask = (counts[first:last] - base).clamp(0, rows)
            indices = (boundaries[first:last, None] + base + row).clamp_max(sink - 1)
            routed_slots = perm[indices]
            inputs = x[routed_slots // topk]
            hidden = up.apply_experts(inputs, mask, first, last)
            weighted = clamped_relu2(hidden, clamp, scores.flatten()[routed_slots])
            result = down.apply_experts(weighted.contiguous(), mask, first, last)
            # Each active slot has exactly one writer. All padding writes land on
            # the discarded final row. Non-local slots retain zero for the EP sum.
            dest = torch.where(row < mask[:, None], routed_slots, sink)
            slots.index_copy_(0, dest.flatten(), result.reshape(-1, x.shape[-1]))
    return slots[:sink].view(ntokens, topk, -1).float().sum(1)

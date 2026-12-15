# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
import math
from collections.abc import Iterable
from dataclasses import replace
from typing import Callable, Dict, NamedTuple, Optional

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig

from tensorrt_llm._errors import ConfigInputError, UnsupportedError
from tensorrt_llm._utils import env_switch
from tensorrt_llm.llmapi.llm_args import is_dflash2_checkpoint, is_lilicorr_checkpoint
from tensorrt_llm.logger import logger
from tensorrt_llm.quantization.mode import QuantAlgo

from ...functional import AllReduceFusionOp, AllReduceParams, RotaryScalingType
from ..attention.rotary_embedding import RotaryEmbedding
from ..kv_cache_scales import fp8_kv_scale_pairs

try:
    from ..custom_ops import flashinfer_apply_rope_with_cos_sin_cache_inplace as _flashinfer_rope
except ImportError:
    _flashinfer_rope = None
from ..distributed import AllReduce
from ..modules.embedding import LMHead
from ..modules.logits_processor import scale_and_soft_cap_logits
from ..pyexecutor.config_utils import (
    dflash_attention_mask_args,
    dflash_fp8_window_refusal,
    dflash_swa_windows,
    get_layer_attention_window,
)
from ..pyexecutor.config_utils import dspark_layer_window_size as dspark_layer_window_size
from ..speculative.dflash_attention import (
    DFLASH_FOLDED_DECODE_LOWERING,
    DFlashTrtllmGenOps,
    dflash_trtllm_gen_unavailability_reason,
    get_dflash_fa4_fwd,
    get_dflash_flash_attention,
    get_dflash_folded_decode_chunk_size,
    get_dflash_paged_append,
    get_dflash_trtllm_gen_ops,
)
from ..speculative.interface import SpeculativeDecodingMode
from ..speculative.spec_tail_kernels import DraftBlockPlacement
from .modeling_utils import FUSED_MODULE_COMPONENTS, get_model_architecture, register_draft_model

# trtllm-gen reports the log-sum-exp in base 2; the merge and the MLA fixup
# (modeling_dspark) multiply by this to get the natural-log LSE flashinfer's
# merge expects. One constant, so a flashinfer convention change is fixed once.
TRTLLM_GEN_LSE_LN2 = math.log(2.0)


def dflash_merge_future_block_attention(
    out_causal: torch.Tensor,
    lse_causal: torch.Tensor,
    query: torch.Tensor,
    block_key: torch.Tensor,
    block_value: torch.Tensor,
    scale: float,
    window_right: int,
) -> torch.Tensor:
    """Extend a causal block attention to a non-causal one, exactly.

    A non-causal block query ``j`` attends the keys a causal one does (context
    within the left window, block keys ``<= j``) plus the block keys after it,
    ``j < k <= j + window_right``. Given the causal output and its natural-log
    log-sum-exp, this adds that second key set's softmax mass and renormalizes:
    the result is the non-causal attention up to rounding. It is how the TRTLLM
    backend serves a non-causal sliding-window layer, which the trtllm-gen
    context kernel rejects while its causal decode kernel windows natively.

    Args:
        out_causal: [B * blk, Hq, D] causal attention output.
        lse_causal: [B * blk, Hq] float32 log-sum-exp of the scaled causal logits.
        query: [B, blk, Hq, D] block queries, as the kernel saw them.
        block_key / block_value: [B, blk, Hkv, D] block K/V, as appended to the cache.
        scale: softmax scale the kernel applied to ``q @ k``.
        window_right: inclusive right window in tokens; -1 means unbounded.
    Returns:
        [B * blk, Hq, D] in ``out_causal.dtype``.
    """
    B, blk, num_heads, head_dim = query.shape
    num_kv_heads = block_key.shape[2]
    group = num_heads // num_kv_heads
    q = query.float().reshape(B, blk, num_kv_heads, group, head_dim)
    logits = torch.einsum("bjhgd,bkhd->bhgjk", q, block_key.float()) * scale
    offsets = torch.arange(blk, device=query.device)
    distance = offsets.view(1, -1) - offsets.view(-1, 1)  # [j, k] = k - j
    future = distance > 0
    if window_right >= 0:
        future &= distance <= window_right
    logits = logits.masked_fill(~future, float("-inf"))
    lse_future = torch.logsumexp(logits, dim=-1)  # [B, Hkv, g, blk], -inf for no future keys
    lse_future_finite = torch.where(
        torch.isfinite(lse_future), lse_future, torch.zeros_like(lse_future)
    )
    probs = torch.exp(logits - lse_future_finite.unsqueeze(-1))
    out_future = torch.einsum("bhgjk,bkhd->bjhgd", probs, block_value.float())
    out_future = out_future.reshape(B * blk, num_heads, head_dim)
    lse_future = lse_future.permute(0, 3, 1, 2).reshape(B * blk, num_heads)

    lse_total = torch.logaddexp(lse_causal, lse_future)
    weight_causal = torch.exp(lse_causal - lse_total).unsqueeze(-1)
    weight_future = torch.exp(lse_future - lse_total).unsqueeze(-1)
    merged = weight_causal * out_causal.float() + weight_future * out_future
    return merged.to(out_causal.dtype)


def dflash_trtllm_windowed_block_attention(
    trtllm_gen_ops,
    query: torch.Tensor,
    block_key: torch.Tensor,
    block_value: torch.Tensor,
    layer_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seq_len: int,
    causal: bool,
    window_size: tuple[int, int],
    workspace: torch.Tensor,
    counters: torch.Tensor,
    out: torch.Tensor,
    enable_pdl: bool = False,
    merge_future_op: Optional[Callable[..., bool]] = None,
) -> None:
    """Block attention through the trtllm-gen decode kernel, into ``out``.

    Serves a causal layer (windowed or not) and a non-causal windowed one; a
    non-causal unwindowed layer folds block queries into decode heads. trtllm-gen
    windows only causal attention, so the non-causal windowed case runs the
    causal decode with its log-sum-exp and then adds the block keys after each
    query (:func:`dflash_merge_future_block_attention`).

    Args:
        query: [B, blk, Hq, D] block queries.
        block_key / block_value: [B, blk, Hkv, D], already appended to ``layer_cache``.
        layer_cache: [pages, 2, Hkv, page_size, D] HND pages of this layer.
        seq_lens: [B] context plus block tokens per request.
        window_size: (left, right) inclusive token bounds, -1 for none.
        out: [B * blk, Hq, D] output.
        enable_pdl: launch the decode with programmatic dependent launch (the
            same kernel and inputs, overlapping the previous kernel's tail).
        merge_future_op: the drafter's one-launch form of the non-causal merge
            (``DFlashForCausalLM._dflash_merge_future_op``), or None for the built-in one.
    """
    B, block_size, num_heads, head_dim = query.shape
    window_left, window_right = window_size
    merge_future = not causal and window_left >= 0
    decoded = trtllm_gen_ops.batch_decode_with_kv_cache(
        query=query.reshape(-1, num_heads, head_dim),
        kv_cache=(layer_cache[:, 0], layer_cache[:, 1]),
        workspace_buffer=workspace,
        block_tables=block_tables,
        seq_lens=seq_lens,
        max_seq_len=max_seq_len,
        bmm1_scale=head_dim**-0.5,
        bmm2_scale=1.0,
        window_left=window_left,
        out=out,
        sinks=None,
        enable_pdl=enable_pdl,
        kv_layout="HND",
        backend="trtllm-gen",
        q_len_per_req=block_size,
        max_q_len=None,
        cum_seq_lens_q=None,
        kv_cache_sf=None,
        uses_shared_paged_kv_idx=True,
        bmm1_scale_log2=None,
        return_lse=merge_future,
        multi_ctas_kv_counter_buffer=counters,
    )
    if merge_future:
        block_key = block_key.to(layer_cache.dtype)
        block_value = block_value.to(layer_cache.dtype)
        if merge_future_op is not None and merge_future_op(
            out, decoded[1], query, block_key, block_value, head_dim**-0.5, window_right
        ):
            return
        lse = decoded[1] * TRTLLM_GEN_LSE_LN2
        out.copy_(
            dflash_merge_future_block_attention(
                out,
                lse,
                query,
                block_key,
                block_value,
                head_dim**-0.5,
                window_right,
            )
        )


def dflash_trtllm_folded_block_attention(
    trtllm_gen_ops: DFlashTrtllmGenOps,
    query: torch.Tensor,
    layer_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seq_len: int,
    workspace: torch.Tensor,
    counters: torch.Tensor,
    out: torch.Tensor,
    enable_pdl: bool = False,
) -> None:
    """Full non-causal attention with bounded chunks of folded query heads.

    Args:
        query: [B, block, Hq, D] block queries.
        layer_cache: [pages, 2, Hkv, page_size, D] HND pages containing
            the complete context and draft block.
        block_tables: [B, max_pages] page indices for each request.
        seq_lens: [B] context plus block lengths, shared by all query chunks.
        out: [B * block, Hq, D] output in the original query order.
        enable_pdl: launch each chunk's decode with programmatic dependent launch.
    """
    batch, block_size, num_heads, head_dim = query.shape
    num_kv_heads = layer_cache.shape[2]
    chunk_size = get_dflash_folded_decode_chunk_size(block_size, num_heads, num_kv_heads)
    group = num_heads // num_kv_heads
    grouped_query = query.reshape(batch, block_size, num_kv_heads, group, head_dim)
    grouped_out = out.view(batch, block_size, num_kv_heads, group, head_dim)
    for start in range(0, block_size, chunk_size):
        end = min(start + chunk_size, block_size)
        tokens = end - start
        q_folded = (
            grouped_query[:, start:end]
            .permute(0, 2, 1, 3, 4)
            .reshape(batch, num_kv_heads * tokens * group, head_dim)
            .contiguous()
        )
        out_folded = q_folded.new_empty(q_folded.shape, dtype=out.dtype)
        trtllm_gen_ops.batch_decode_with_kv_cache(
            query=q_folded,
            kv_cache=(layer_cache[:, 0], layer_cache[:, 1]),
            workspace_buffer=workspace,
            block_tables=block_tables,
            seq_lens=seq_lens,
            max_seq_len=max_seq_len,
            bmm1_scale=head_dim**-0.5,
            bmm2_scale=1.0,
            window_left=-1,
            out=out_folded,
            sinks=None,
            enable_pdl=enable_pdl,
            kv_layout="HND",
            backend="trtllm-gen",
            q_len_per_req=1,
            max_q_len=None,
            cum_seq_lens_q=None,
            kv_cache_sf=None,
            uses_shared_paged_kv_idx=True,
            bmm1_scale_log2=None,
            multi_ctas_kv_counter_buffer=counters,
        )
        grouped_out[:, start:end].copy_(
            out_folded.view(batch, num_kv_heads, tokens, group, head_dim).permute(0, 2, 1, 3, 4)
        )


def declares_lilicorr(config: PretrainedConfig) -> bool:
    """Whether the checkpoint requires the LiLiCorr candidate scorer."""
    return is_lilicorr_checkpoint(
        getattr(config, "architectures", None), getattr(config, "dflash_config", None) or {}
    )


def dflash2_grouped_conv(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    base_kernel: torch.Tensor,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    """Short dynamic depthwise convolution across one drafted block.

    ``Conv(x)_t = sum_i k_{t,i} * x_{t-i}``, with ``k_{t,i} = base_kernel[i] +
    delta[t, i]`` (a per-position correction shared by every ``group_size``
    channels). Taps reaching past a block's start contribute nothing.

    Args:
        hidden_states: ``[B * block_size, hidden_size]``, request-major.
        delta: ``[B * block_size, taps, hidden_size // group_size]``.
        base_kernel: ``[taps, hidden_size]``.
    Returns:
        ``[B * block_size, hidden_size]``
    """
    taps, hidden_size = base_kernel.shape
    num_groups = hidden_size // group_size
    blocks = hidden_states.unflatten(-1, (num_groups, group_size))
    coefficients = base_kernel.view(1, taps, num_groups, group_size) + delta.unsqueeze(-1)
    output = coefficients[:, 0] * blocks
    if taps > 1:
        position = torch.arange(hidden_states.shape[0], device=hidden_states.device) % block_size
        for tap in range(1, taps):
            shifted = F.pad(blocks[:-tap], (0, 0, 0, 0, tap, 0))
            output += coefficients[:, tap] * shifted * (position >= tap).view(-1, 1, 1)
    return output.flatten(-2)


def dflash2_score_edges(
    predecessor_codebook: torch.Tensor,
    successor_codebook: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    gate: torch.Tensor,
    anchor_token_ids: torch.Tensor,
) -> torch.Tensor:
    """Score every adjacent candidate pair in a drafted block at once.

    ``S_t(a, b) = U_t(b) + <A(a) * H(h_t), B(b)>``: the drafter's logit for
    ``b`` plus a low-rank bilinear match between predecessor ``a`` and
    successor ``b``. Position 0's predecessor is the anchor token.

    Accumulated in fp32; bf16 rounding moves candidate argmaxes often enough to
    change the walk's path.

    Args:
        predecessor_codebook / successor_codebook: ``[vocab_size, rank]``.
        candidate_ids: ``[B, K, top_k]`` per-position candidate token ids.
        unary_logits: ``[B, K, top_k]`` drafter logits for those candidates.
        gate: ``[B, K, rank]`` projected hidden state per block position.
        anchor_token_ids: ``[B]``.
    Returns:
        ``[B, K, top_k, top_k]`` fp32 scores indexed
        ``[batch, position, predecessor, candidate]``.
    """
    top_k = candidate_ids.shape[-1]
    successors = successor_codebook[candidate_ids].float()
    predecessor_ids = torch.cat(
        (anchor_token_ids[:, None, None].expand(-1, 1, top_k), candidate_ids[:, :-1]), dim=1
    )
    predecessors = predecessor_codebook[predecessor_ids].float()
    return unary_logits.float()[:, :, None] + torch.einsum(
        "blpr,blcr->blpc", predecessors * gate.float()[:, :, None], successors
    )


def dflash2_walk_candidate_paths(
    candidate_ids: torch.Tensor,
    edge_scores: torch.Tensor,
) -> torch.Tensor:
    """Walk the scored lattice and return the realized score row per position.

    Starting from the anchor, each step keeps the highest-scoring successor and
    conditions the next step on it. Sequential, but only over precomputed
    scores: ``top_k`` values per step, no vocabulary work.

    Args:
        candidate_ids: ``[B, K, top_k]``.
        edge_scores: ``[B, K, top_k, top_k]`` from :func:`dflash2_score_edges`.
    Returns:
        ``[B, K, top_k]`` scores of each position's candidates under the
        predecessor the walk settled on.
    """
    batch, num_steps, top_k, _ = edge_scores.shape
    realized = edge_scores.new_empty(batch, num_steps, top_k)
    # Step 0 replicates the anchor across the predecessor axis, so any row works.
    predecessor = torch.zeros(batch, 1, 1, dtype=torch.long, device=edge_scores.device)
    for step in range(num_steps):
        scores = edge_scores[:, step].gather(1, predecessor.expand(-1, 1, top_k)).squeeze(1)
        realized[:, step] = scores
        predecessor = scores.argmax(-1).view(batch, 1, 1)
    return realized


class DFlashWindowGather(NamedTuple):
    """Where one draft block's non-causal windowed attention reads its keys, per batch row.

    ``positions`` ``[B, S]`` are the slot-local key positions the block's queries can reach,
    ``S = window + block_size - 1`` (see :func:`dflash_window_gather`); ``valid`` marks those
    that hold a key of the request (its committed context and the current block, nothing at
    or past ``num_ctx + block_size``); ``mask`` ``[B, 1, block_size, S]`` is query ``j``'s
    visibility: a valid key at most ``window - 1`` positions from ``num_ctx + j``. ``pages``
    and ``offsets`` address every position in the paged pool; an invalid position is
    redirected to the block's own first slot, a page the request owns and the append wrote.
    """

    positions: torch.Tensor
    valid: torch.Tensor
    mask: torch.Tensor
    pages: torch.Tensor
    offsets: torch.Tensor


def dflash_window_gather(
    block_tables: torch.Tensor,
    num_ctx: torch.Tensor,
    block_size: int,
    window: int,
    page_size: int,
) -> DFlashWindowGather:
    """Key addressing of a non-causal ``window``-token block attention over a paged pool.

    Query ``j`` of a request's block sits at slot-local position ``num_ctx + j`` (the block's
    K/V were appended at ``num_ctx .. num_ctx + block_size - 1``) and sees every key of the
    request within ``window - 1`` positions on either side, so the block together spans
    ``[num_ctx - (window - 1), num_ctx + block_size)``. A single most-recent-``window`` gather
    would be wrong for every query but the last.

    Args:
        block_tables: ``[B, pages_per_row]`` page indices of each batch row's slot-local pages.
        num_ctx: ``[B]`` context length per row before the block.
    Fixed shapes and device arithmetic only: no host synchronization.
    """
    device = num_ctx.device
    ctx = num_ctx.long()
    span = window + block_size - 1
    positions = (ctx - (window - 1)).unsqueeze(1) + torch.arange(span, device=device)
    valid = (positions >= 0) & (positions < (ctx + block_size).unsqueeze(1))
    queries = ctx.unsqueeze(1) + torch.arange(block_size, device=device)
    distance = (queries.unsqueeze(2) - positions.unsqueeze(1)).abs()
    mask = (valid.unsqueeze(1) & (distance <= window - 1)).unsqueeze(1)
    safe = torch.where(valid, positions, ctx.unsqueeze(1))
    pages = block_tables.long().gather(1, torch.div(safe, page_size, rounding_mode="floor"))
    return DFlashWindowGather(positions, valid, mask, pages, safe % page_size)


#: Largest finite magnitude of ``torch.float8_e4m3fn``.
FP8_E4M3_MAX = 448.0


def dflash_quantize_kv(x: torch.Tensor, kv_scale: float) -> torch.Tensor:
    """E4M3 codes of ``x / kv_scale``: ``e4m3(clamp(fp32(x) * fp32(1 / kv_scale), +-448))``.

    The write half of the drafter's FP8 KV contract; ``x * kv_scale`` read back from the codes
    in FP32 is the stored value. The clamp saturates out-of-range values instead of leaving
    them to the cast, whose overflow behavior differs between torch versions.
    """
    scaled = x.float() * (1.0 / kv_scale)
    return scaled.clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)


def dflash_store_fp8_kv(
    layer_cache: torch.Tensor,
    pages: torch.Tensor,
    offsets: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_scale: float,
) -> None:
    """Quantize ``k``/``v`` ``[N, Hkv, D]`` and store them in one layer's FP8 HND pool.

    ``layer_cache`` is ``[pages, 2, Hkv, page_size, D]`` ``float8_e4m3fn``; row ``i`` lands at
    page ``pages[i]``, in-page slot ``offsets[i]``. The codes are copied as bytes, so the pool
    holds exactly ``dflash_quantize_kv``'s output.
    """
    cache = layer_cache.view(torch.uint8)
    pages, offsets = pages.long(), offsets.long()
    cache[pages, 0, :, offsets] = dflash_quantize_kv(k, kv_scale).view(torch.uint8)
    cache[pages, 1, :, offsets] = dflash_quantize_kv(v, kv_scale).view(torch.uint8)


def dflash_windowed_block_attention(
    q: torch.Tensor,
    layer_cache: torch.Tensor,
    gather: DFlashWindowGather,
    scale: float,
    kv_scale: Optional[float] = None,
) -> torch.Tensor:
    """Non-causal windowed attention of draft blocks over the HND paged pool, in torch SDPA.

    ``q`` ``[B, block_size, Hq, D]`` (post-norm/RoPE), ``layer_cache`` one layer's pool
    ``[pages, 2, Hkv, page_size, D]`` holding the context and the block's own K/V. Gathers the
    ``S`` positions ``gather`` names, zeroes the invalid ones and lets ``gather.mask`` select
    each query's keys; Hq / Hkv query heads share a KV head. Returns ``[B, block_size, Hq, D]``.

    ``kv_scale`` is the layer's scale over an FP8 pool (``dflash_store_fp8_kv``): the gathered
    codes are dequantized once, in FP32 (``code * kv_scale``), and rounded to ``q``'s dtype
    before the attention; ``None`` reads a pool already in ``q``'s dtype.
    """
    keep = gather.valid.unsqueeze(-1).unsqueeze(-1)
    if kv_scale is None:
        if layer_cache.dtype == torch.float8_e4m3fn:
            raise ValueError("reading an FP8 pool requires kv_scale")
        k = layer_cache[gather.pages, 0, :, gather.offsets]
        v = layer_cache[gather.pages, 1, :, gather.offsets]
    else:
        if layer_cache.dtype != torch.float8_e4m3fn:
            raise ValueError(f"kv_scale reads an FP8 pool, got a {layer_cache.dtype} pool")
        codes = layer_cache.view(torch.uint8)
        k = codes[gather.pages, 0, :, gather.offsets].view(torch.float8_e4m3fn)
        v = codes[gather.pages, 1, :, gather.offsets].view(torch.float8_e4m3fn)
        k = (k.float() * kv_scale).to(q.dtype)
        v = (v.float() * kv_scale).to(q.dtype)
    k = k.masked_fill(~keep, 0)
    v = v.masked_fill(~keep, 0)
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=gather.mask,
        dropout_p=0.0,
        is_causal=False,
        scale=scale,
        enable_gqa=True,
    )
    return out.transpose(1, 2)


class DFlash2BlockConv(nn.Module):
    """Two-tap dynamic depthwise convolutions wrapped around one sublayer.

    DFlash 2 (https://inco.ai/blog/dflash2/) moves the within-block mixing into
    a short convolution. ``prepare`` convolves the sublayer's input and
    ``finish`` its output; a single projection of the *input* drives both, so
    ``finish`` takes the coefficients ``prepare`` hands back.
    """

    def __init__(
        self,
        base_kernel: torch.Tensor,
        kernel_projection_weight: torch.Tensor,
        taps: int,
        group_size: int,
        hidden_size: int,
    ):
        super().__init__()
        # Side 0 wraps the sublayer input, side 1 its output.
        if tuple(base_kernel.shape) != (2, taps, hidden_size):
            raise ValueError(
                f"DFlash2 conv base_kernel has shape "
                f"{tuple(base_kernel.shape)}, expected [2, conv_kernel_size, "
                f"hidden_size] = {(2, taps, hidden_size)}."
            )
        if hidden_size % group_size:
            raise ValueError(
                f"DFlash2 conv_group_size={group_size} must divide hidden_size={hidden_size}."
            )
        self.taps = taps
        self.group_size = group_size
        self.num_groups = hidden_size // group_size
        expected = (2 * taps * self.num_groups, hidden_size)
        if tuple(kernel_projection_weight.shape) != expected:
            raise ValueError(
                f"DFlash2 conv kernel_projection has shape "
                f"{tuple(kernel_projection_weight.shape)}, expected "
                f"[2 * conv_kernel_size * hidden_size / conv_group_size, "
                f"hidden_size] = {expected}."
            )
        self.base_kernel = nn.Parameter(base_kernel, requires_grad=False)
        self.kernel_projection = nn.Linear(
            hidden_size,
            expected[0],
            bias=False,
            device=kernel_projection_weight.device,
            dtype=kernel_projection_weight.dtype,
        )
        self.kernel_projection.weight.data.copy_(kernel_projection_weight)

    def _convolve(
        self, hidden_states: torch.Tensor, delta: torch.Tensor, side: int, block_size: int
    ) -> torch.Tensor:
        return dflash2_grouped_conv(
            hidden_states, delta, self.base_kernel[side], block_size, self.group_size
        )

    def prepare(
        self, hidden_states: torch.Tensor, block_size: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convolve the sublayer input; also return ``finish``'s coefficients."""
        coefficients = self.kernel_projection(hidden_states).view(
            hidden_states.shape[0], 2, self.taps, self.num_groups
        )
        return (
            self._convolve(hidden_states, coefficients[:, 0], 0, block_size),
            coefficients[:, 1],
        )

    def finish(
        self, hidden_states: torch.Tensor, coefficients: torch.Tensor, block_size: int
    ) -> torch.Tensor:
        """Convolve the sublayer output with the coefficients from ``prepare``."""
        return self._convolve(hidden_states, coefficients, 1, block_size)


class DFlash2CandidateSelector(nn.Module):
    """Pairwise path selector over a DFlash block's top-k candidates.

    Independent per-position picks leave the right token in the candidate list
    far more often than in first place, so DFlash 2 keeps the top
    ``selector_top_k`` per position and scores every adjacent pair (see
    :func:`dflash2_score_edges`) in one shot for the whole block.
    """

    def __init__(
        self,
        predecessor_codebook: torch.Tensor,
        successor_codebook: torch.Tensor,
        hidden_projection_weight: torch.Tensor,
        top_k: int,
        vocab_size: int,
        rank: int,
    ):
        super().__init__()
        for name, table in (
            ("predecessor_codebook", predecessor_codebook),
            ("successor_codebook", successor_codebook),
        ):
            if tuple(table.shape) != (vocab_size, rank):
                raise ValueError(
                    f"DFlash2 {name} has shape {tuple(table.shape)}, expected "
                    f"[vocab_size, selector_rank] = ({vocab_size}, {rank})."
                )
        if tuple(hidden_projection_weight.shape)[0] != rank:
            raise ValueError(
                "DFlash2 candidate_selector.hidden_projection has shape "
                f"{tuple(hidden_projection_weight.shape)}, expected "
                f"selector_rank={rank} output features."
            )
        self.top_k = top_k
        self.predecessor_codebook = nn.Parameter(predecessor_codebook, requires_grad=False)
        self.successor_codebook = nn.Parameter(successor_codebook, requires_grad=False)
        self.hidden_projection = nn.Linear(
            hidden_projection_weight.shape[1],
            rank,
            bias=False,
            device=hidden_projection_weight.device,
            dtype=hidden_projection_weight.dtype,
        )
        self.hidden_projection.weight.data.copy_(hidden_projection_weight)

    def forward(
        self,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        anchor_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Score all adjacent candidate pairs; see :func:`dflash2_score_edges`."""
        gate = self.hidden_projection(hidden_states.to(self.hidden_projection.weight.dtype))
        return dflash2_score_edges(
            self.predecessor_codebook,
            self.successor_codebook,
            candidate_ids,
            unary_logits,
            gate,
            anchor_token_ids,
        )


def resolve_draft_logit_transform(dflash_config: Dict) -> tuple[float, Optional[float]]:
    """The `(multiplier, softcap)` a drafter's `dflash_config` declares.

    A DFlash drafter scores tokens through the target's LM head. When the
    target scales and soft-caps its own logits (`output_multiplier`, then
    `final_logit_softcapping`), its drafters are trained on logits transformed
    the same way, and their `dflash_config` repeats the two values. `(1.0,
    None)` means no transform; a softcap of 0 means none.

    Raises `ValueError` for a multiplier that is not positive and finite, or a
    softcap that is negative or not finite: such a value only lowers acceptance
    without failing, and a negative multiplier also reverses the argmax that
    the vocabulary-parallel draft path takes without the transform.
    """
    multiplier = dflash_config.get("output_multiplier")
    multiplier = 1.0 if multiplier is None else float(multiplier)
    if not (math.isfinite(multiplier) and multiplier > 0):
        raise ValueError(
            f"dflash_config.output_multiplier must be positive and finite, got {multiplier}"
        )
    softcap = dflash_config.get("final_logit_softcapping")
    softcap = 0.0 if softcap is None else float(softcap)
    if not (math.isfinite(softcap) and softcap >= 0):
        raise ValueError(
            f"dflash_config.final_logit_softcapping must be non-negative and finite, got {softcap}"
        )
    return multiplier, softcap or None


# A row-parallel Linear / GatedMLP call that leaves its partial sum unreduced.
_NO_ALLREDUCE = AllReduceParams(enable_allreduce=False)


def dflash_paged_indices(
    num_ctx: torch.Tensor,
    batch_idx: torch.Tensor,
    query_positions: torch.Tensor,
    block_size: int,
    pages_per_slot: int,
    page_size: int,
    block_offsets: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Index tensors of dflash_forward's paged path: cache lengths before the block, cache rows,
    lengths after the block, kv_indptr, kv_last_page_len, append positions, flat query positions.
    A fused replacement (``_dflash_fused_indices``) must return the same values."""
    cache_seqlens = num_ctx.to(torch.int32)
    seq_lens_after = cache_seqlens + block_size
    kv_indptr = torch.arange(
        0,
        (query_positions.shape[0] + 1) * pages_per_slot,
        pages_per_slot,
        dtype=torch.int32,
        device=query_positions.device,
    )
    return (
        cache_seqlens,
        batch_idx.to(torch.int32),
        seq_lens_after,
        kv_indptr,
        ((seq_lens_after - 1) % page_size) + 1,
        (cache_seqlens.view(-1, 1) + block_offsets).reshape(-1).contiguous(),
        query_positions.reshape(-1).to(torch.int32),
    )


def dflash_qk_norm_rope(
    qkv, q_size, kv_size, head_dim, q_norm, k_norm, positions, cos_sin_cache, is_neox
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-head RMSNorm on q / k (new contiguous tensors), then flashinfer in-place RoPE with the
    same cos/sin cache as precompute_context_kv. Fused replacements must match it."""
    q = q_norm(qkv[:, :q_size].reshape(-1, head_dim)).view(-1, q_size)
    k = k_norm(qkv[:, q_size : q_size + kv_size].reshape(-1, head_dim)).view(-1, kv_size)
    _flashinfer_rope(positions, q, k, head_dim, cos_sin_cache, is_neox)
    return q, k


def _dflash_ar_residual_norm(linear, partial, residual, norm, op=None):
    """All-reduce a row-parallel ``linear``'s partial sum, add ``residual`` and RMSNorm with ``norm``'s weight, in one
    fused launch: a target's ``op`` when it takes the operands (see DFlashWorker.enable_fused_ar_norm_op), else the
    Linear's own all-reduce. Returns (normed, residual + reduced), as ``norm(x, residual)`` does on the reduced x."""
    if op is not None:
        out = op(partial, residual, norm.weight, norm.variance_epsilon)
        if out is not None:
            return out
    out = linear.all_reduce(
        partial,
        all_reduce_params=AllReduceParams(
            fusion_op=AllReduceFusionOp.RESIDUAL_RMS_NORM,
            residual=residual,
            norm_weight=norm.weight,
            eps=norm.variance_epsilon,
        ),
    )
    return out[0], out[1]


class DFlashForCausalLM(nn.Module):
    """Draft model wrapper for DFlash speculative decoding.

    DFlash uses cross-attention where Q comes from noise/query tokens and K/V
    come from the concatenation of target hidden states and noise hidden states.
    The target_hidden stays CONSTANT across all layers (no input_layernorm applied).

    Reference: https://arxiv.org/pdf/2602.06036
    """

    # Whether ``dflash_attention_backend`` drives this drafter's block decode.
    # Subclasses that bring their own attention set this False: neither backend
    # can express every drafter shape, the ops behind them are optional
    # dependencies, and the worker's per-backend shape checks do not apply.
    _uses_worker_attention_backend = True

    # What ``attention_backend="AUTO"`` resolves to, and what the field may say
    # at all. Per drafter family, because the fastest kernel that can express
    # the shape differs: GQA DFlash cross-attention is what the two worker op
    # sets were built for, while an MLA drafter runs its own block decode and
    # has a third implementation they cannot express.
    _default_attention_backend = "VANILLA"
    _uses_lilicorr = False
    _supported_attention_backends = ("VANILLA", "TRTLLM", "FA4")
    # Where AUTO lands when the preferred backend cannot run. None means AUTO
    # propagates the reason instead: a family whose only deployable target can
    # run the fast kernel gains nothing from a silently slower path.
    _auto_fallback_attention_backend = "VANILLA"

    # Whether the drafter's context KV lives in the draft KV cache manager's
    # paged pool rather than a private arena dense in max_seq_len. Orthogonal
    # to the attention backend: paging is about where the KV lives, the backend
    # is about which kernel reads it.
    _paged_ctx_cache = False

    # Whether the drafter runs its TP fusions under plain TP (tp > 1, no
    # attention DP): fc keeps only this rank's input features and one
    # all-reduce sums the partial projections with hidden_norm fused in, and
    # the drafter's own block decode may fuse its all-reduces with the residual
    # add and the RMSNorm after them. They change the drafter's rounding, so a
    # family declares this once its acceptance length has been measured with
    # them; the others keep the unsplit fc and the unfused norms.
    _tp_fusions = False

    # Positions the worker will actually serve, published once by
    # DFlashDrafter._lazy_init_ctx_buffers before the first forward. A drafter
    # that sizes an absolute-position table reads it in place of its
    # config-derived cap; None means no worker has run (direct construction in
    # tests), so the config cap stands.
    _runtime_position_ceiling = None

    def reads_managed_ctx_pages(self, tokens_per_block: int) -> bool:
        """Whether the block decode reads the context KV from a KV cache
        manager's pages of ``tokens_per_block`` tokens.

        The TRTLLM block decode takes only the page sizes its trtllm-gen
        kernels support; at any other size the drafter keeps its own pool.
        """
        from ..speculative.dflash_attention import _TRTLLM_GEN_TOKENS_PER_BLOCK

        return (
            self.dflash_attention_backend == "TRTLLM"
            and tokens_per_block in _TRTLLM_GEN_TOKENS_PER_BLOCK
        )

    @property
    def reads_helix_sharded_ctx_pages(self) -> bool:
        """Whether the block decode reads a context whose pages are sharded over
        helix CP, merging the ranks' partial attention."""
        return False

    # A noise block the worker owns outright (written this step, read by nothing but the next dflash_forward), named
    # for that one call by a target: layer 0's residual stream then starts in it instead of in a copy of it. Layer 0
    # reads the block only through its input norm, before the residual's first write, so every value read is the
    # copy's. None (the default) keeps the copy. ``_dflash_owned_noise_taken`` reports that a forward took it.
    _dflash_owned_noise = None
    _dflash_owned_noise_taken = False

    # Optional hooks a target installs through DFlashWorker.enable_* (class defaults, so a drafter built without
    # __init__ has them too). Unarmed draft models keep the stock path.
    # Lean glue: skip copies whose consumer reads strided views; ``_dflash_cache_rows`` is the (start, end) slice of
    # the page table holding this step's rows when the worker knows they are contiguous.
    _dflash_lean_glue = False
    _dflash_cache_rows = None
    # One-launch replacements for the paged decode's index prelude and the q / k norm + RoPE (with or without the
    # block's K / V append); each returns None for a layout it does not reproduce.
    _dflash_fused_indices = None
    _dflash_fused_qk_norm_rope = None
    _dflash_fused_qk_norm_rope_append = None
    # Launch the TRTLLM-backend block attention with programmatic dependent launch.
    _dflash_attn_pdl = False
    # Fused AR + norm (see DFlashWorker.enable_fused_ar_norm): each row-parallel o_proj / down_proj skips its own
    # all-reduce and the next add + RMSNorm runs fused into it; the optional op is a target's one-launch variant.
    _dflash_fused_ar_norm = False
    _dflash_fused_ar_norm_op = None
    # MV2-EXCEPTION(op): _dflash_merge_future_op - a target's one-launch form of the non-causal block merge for this
    # drafter (``merge(out, lse_log2, query, block_key, block_value, scale, window_right)`` adds the later block keys
    # to the causal ``out`` in place and returns True, or False for operands it does not take, which keeps the
    # built-in merge). Set per drafter, so it never outlives the model that installed it; None keeps the built-in one.
    _dflash_merge_future_op = None
    # Windowed decode cap (see DFlashWorker.enable_window_capped_decode): batches of at most this many requests pass
    # the TRTLLM-Gen decode a window-bounded max_seq_len (0 = off).
    _dflash_window_cap_max_batch = 0
    # fc split (see DFlashWorker.enable_fc_tp_split): (K start, K end, weight shard, all-reduce).
    _dflash_fc_split = None
    # fc column shard: an object with ``applies(fc, rows)`` and ``__call__(x)`` returning ``fc(x)`` bit for bit.
    _dflash_fc_shard = None

    @classmethod
    def _resolve_auto_attention_backend(cls) -> str:
        """Turn ``AUTO`` into a concrete backend for this drafter family."""
        want = cls._default_attention_backend
        reason = cls._attention_backend_unavailability_reason(want)
        if reason is None:
            return want
        fallback = cls._auto_fallback_attention_backend
        if fallback is None:
            raise ValueError(
                f"{cls.__name__} has no usable attention backend: its default "
                f"{want!r} is unavailable ({reason}) and this family does not "
                f"degrade."
            )
        logger.info_once(
            f"{cls.__name__} prefers the {want} attention backend but it is "
            f"unavailable ({reason}); falling back to {fallback}.",
            key=f"dflash_auto_backend_fallback_{cls.__name__}",
        )
        return fallback

    @classmethod
    def _attention_backend_unavailability_reason(cls, backend: str) -> Optional[str]:
        """Why this build cannot run ``backend``, or None. Overridden per family.

        The GQA and absorbed-MLA drafters use different kernels for the same
        backend name, so each family checks its own dependencies.
        """
        if backend == "TRTLLM":
            return dflash_trtllm_gen_unavailability_reason()
        return None

    @classmethod
    def check_valid_attention_backend(cls, backend: str) -> None:
        """Raise unless this build can actually run ``backend``.

        Both halves are fatal on an EXPLICIT request: a typo, and a backend the
        build cannot serve. Silently running something else is what this
        replaces -- the MLA drafter used to fall through to its eager reference,
        correct but orders slower, with nothing raised.
        """
        if backend not in cls._supported_attention_backends:
            raise ValueError(
                f"{cls.__name__} attention backend must be one of "
                f"{list(cls._supported_attention_backends)}, got {backend!r}."
            )
        reason = cls._attention_backend_unavailability_reason(backend)
        if reason is not None:
            raise ValueError(
                f"attention_backend={backend!r} was requested but it is "
                f"unavailable for {cls.__name__}: {reason}."
            )

    def _resolve_target_hidden_size(self, pretrained_config) -> None:
        """Set ``target_hidden_size`` from the draft config, before anything is built.

        A drafter whose hidden_size differs from the target's, usually a narrower
        one, has two extra bias-free linear layers:
        - input_adapter maps the target's token embeddings to hidden_size
          before the first draft layer.
        - output_adapter maps the draft's output to target_hidden_size after
          the final norm, so the target's LM head can read it. On one GPU, a
          folded LM head can replace both (see _build_folded_lm_head).
        Only generic DFlash drafters support them.
        """
        target_hidden_size = getattr(pretrained_config, "target_hidden_size", None)
        if target_hidden_size is not None and target_hidden_size <= 0:
            raise ValueError(
                f"{type(self).__name__}: target_hidden_size must be positive, "
                f"got {target_hidden_size}."
            )
        hidden_size = pretrained_config.hidden_size
        self.target_hidden_size = target_hidden_size or hidden_size
        if self.target_hidden_size == hidden_size:
            return
        dflash_config = getattr(pretrained_config, "dflash_config", None) or {}
        is_dflash2 = not self._uses_lilicorr and is_dflash2_checkpoint(
            getattr(pretrained_config, "architectures", None), dflash_config
        )
        if type(self) is not DFlashForCausalLM or is_dflash2:
            raise NotImplementedError(
                f"{type(self).__name__}: a drafter whose width differs from the target's (hidden_size="
                f"{hidden_size}, target_hidden_size={self.target_hidden_size}) is supported only "
                "for generic DFlash, not DFlash 2, LiLiCorr, DSpark or Laguna drafters."
            )

    def __init__(self, draft_config, *, dflash_attention_backend: str = "AUTO"):
        """Build the draft model, resolving its architecture from the draft config
        (falling back to a model_type-derived name when the checkpoint uses a
        custom DFlash architecture label)."""
        super().__init__()

        pretrained_cfg = draft_config.pretrained_config
        self._resolve_target_hidden_size(pretrained_cfg)
        try:
            DraftModelClass, _ = get_model_architecture(pretrained_cfg)
        except (RuntimeError, ConfigInputError, UnsupportedError):
            model_type = pretrained_cfg.model_type
            arch_name = "".join(w.capitalize() for w in model_type.split("_")) + "ForCausalLM"
            logger.info(
                f"DFlash: architecture {pretrained_cfg.architectures} not found, "
                f"falling back to {arch_name} based on model_type={model_type}"
            )
            original_archs = pretrained_cfg.architectures
            try:
                pretrained_cfg.architectures = [arch_name]
                DraftModelClass, _ = get_model_architecture(pretrained_cfg)
            finally:
                pretrained_cfg.architectures = original_archs

        # Remove spec_config to prevent recursive spec-dec initialization
        draft_config_no_spec = replace(draft_config, spec_config=None, lm_head_gather_output=False)
        # ModelConfig.extra_attrs is init=False, so dataclasses.replace() does
        # not preserve the shared custom-op registries.
        draft_config_no_spec.extra_attrs = draft_config.extra_attrs

        # Weights will be loaded later by ModelLoader.load_draft_weights()
        self.draft_model_full = DraftModelClass(draft_config_no_spec)
        self.model = self.draft_model_full.model
        self.lm_head = self.draft_model_full.lm_head

        # Required by weight mappers
        self.model_config = draft_config_no_spec
        self.config = draft_config_no_spec.pretrained_config

        # Get mask_token_id from dflash_config
        pretrained_config = draft_config.pretrained_config
        dflash_config = getattr(pretrained_config, "dflash_config", None) or {}
        self.mask_token_id = dflash_config.get(
            "mask_token_id",
            getattr(pretrained_config, "mask_token_id", pretrained_config.vocab_size),
        )

        self.target_layer_ids = dflash_config.get("target_layer_ids", None)
        self.block_size = dflash_config.get(
            "block_size", getattr(pretrained_config, "block_size", None)
        )
        # The block's draft tokens sit in slots 0..K-1 (the DSpark shift_label
        # convention, set by DSpark heads) instead of 1..K.
        self.shift_label = False
        self.logit_multiplier, self.logit_softcap = resolve_draft_logit_transform(dflash_config)
        if dflash_attention_backend == "AUTO":
            dflash_attention_backend = self._resolve_auto_attention_backend()
        self.dflash_attention_backend = dflash_attention_backend
        self.check_valid_attention_backend(self.dflash_attention_backend)
        # Each backend loads only its own ops; the rest stay None so the
        # shared paged prologue can read them unconditionally.
        self._dflash_flash_attention = None
        self._dflash_trtllm_gen_ops = None
        self._dflash_fa4_fwd = None
        self._dflash_paged_append = None
        if not self._uses_worker_attention_backend:
            # Still validated above so a typo fails here rather than silently,
            # but no op set is loaded: this drafter calls none of them.
            logger.info_once(
                f"{type(self).__name__} brings its own block decode; "
                f"attention_backend={self.dflash_attention_backend!r} selects "
                f"among its implementations, not the shared DFlash op sets.",
                key=f"dflash_own_attention_{type(self).__name__}",
            )
        elif self.dflash_attention_backend == "VANILLA":
            self._dflash_flash_attention = get_dflash_flash_attention()
        elif self.dflash_attention_backend == "TRTLLM":
            self._dflash_trtllm_gen_ops = get_dflash_trtllm_gen_ops()
        elif self.dflash_attention_backend == "FA4":
            self._dflash_fa4_fwd = get_dflash_fa4_fwd()
            self._dflash_paged_append = get_dflash_paged_append()
        else:
            # Not the user's typo -- check_valid_attention_backend rejected
            # those above. This is a subclass that widened
            # _supported_attention_backends without adding the branch that
            # loads the ops, which a bare else would answer by silently
            # handing it FA4's.
            raise ValueError(
                f"{type(self).__name__} allows attention_backend="
                f"{self.dflash_attention_backend!r} but loads no op set for it."
            )
        self._dflash_trtllm_gen_workspace = None
        self._dflash_trtllm_gen_counters = None
        self.register_buffer("_dflash_batch_indices", None, persistent=False)
        self.register_buffer("_dflash_block_offsets", None, persistent=False)
        self._dflash_trtllm_gen_device = None
        self._dflash_trtllm_gen_sm_count = None
        logger.info(
            f"DFlash draft model initialized with mask_token_id: {self.mask_token_id}, "
            f"target_layer_ids: {self.target_layer_ids}, block_size: {self.block_size}, "
            f"attention_backend: {self.dflash_attention_backend}, "
            f"logit_multiplier: {self.logit_multiplier}, logit_softcap: {self.logit_softcap}"
        )

        # Sliding-window block decode (use_swa / swa_window_size). Kept in the
        # base class rather than in the DSpark subclass because the block decode
        # below indexes ``self._layer_windows`` directly: a base-class forward
        # must not reach for an attribute only a subclass defines. Drafters that
        # leave use_swa unset get all-(-1,-1) windows, i.e. a no-op.
        self._use_swa = bool(dflash_config.get("use_swa", False))
        self._swa_window = int(dflash_config.get("swa_window_size", 0) or 0)
        layer_types = getattr(pretrained_config, "layer_types", None)
        self._layer_windows = dflash_swa_windows(pretrained_config, dflash_config)
        # A wrong resolution costs acceptance without raising, and the inputs
        # come from three config fields, so log what was resolved.
        logger.info(
            f"DFlash draft attention windows: use_swa={self._use_swa}, "
            f"swa_window_size={self._swa_window}, layer_types={layer_types}, "
            f"window_size per layer: {self._layer_windows}"
        )

        # DFlash 2 (https://inco.ai/blog/dflash2/) keeps the DFlash block decode
        # and adds per-sublayer convolutions plus a pairwise candidate selector.
        # Both are keyed off the draft checkpoint rather than a separate
        # decoding_type, matching how SGLang and vLLM serve DFlash 2 drafters.
        self._dflash2_conv_taps = int(dflash_config.get("conv_kernel_size", 0) or 0)
        self._dflash2_conv_group_size = int(dflash_config.get("conv_group_size", 0) or 0)
        self._dflash2_selector_rank = int(dflash_config.get("selector_rank", 0) or 0)
        self._dflash2_selector_top_k = int(dflash_config.get("selector_top_k", 0) or 0)
        # LiLiCorr supplies its own scorer and permits convolution-free checkpoints.
        self._is_dflash2 = not self._uses_lilicorr and is_dflash2_checkpoint(
            getattr(pretrained_config, "architectures", None), dflash_config
        )
        if self._is_dflash2:
            self._validate_dflash2_config()
            logger.info(
                "DFlash 2 drafter: conv_kernel_size="
                f"{self._dflash2_conv_taps}, conv_group_size="
                f"{self._dflash2_conv_group_size}, selector_rank="
                f"{self._dflash2_selector_rank}, selector_top_k="
                f"{self._dflash2_selector_top_k}"
            )
        # Built in load_weights() from the checkpoint, like fc / hidden_norm.
        self.attention_convs = None
        self.mlp_convs = None
        self.candidate_selector = None

        # Built in load_weights() for a drafter of another width than the target.
        self.input_adapter = None
        self.output_adapter = None
        # The target's LM head with output_adapter folded in.
        # load_weights_from_target_model() sets it and cache_derived_state() fills it.
        # It is not a submodule, so checkpoint loading and refit do not look for
        # its weight.
        self._folded_lm_head: Optional[LMHead] = None

        self.logits_processor = None  # Set by caller after construction

        # RoPE - lazily initialized from draft model's attention module
        self._rope_initialized = False
        self._rotary_cos_sin = None
        self._is_neox = True

        self._cos_sin_cache_fp32 = None
        self._rope_dummy_q = None

        # Lazy-built after weights load (see _build_fused_kv_buffers).
        self._fused_kv_weight = None
        self._fused_kv_bias = None
        self._k_norm_stacked = None
        self._k_norm_eps = None
        self._num_attn_layers = 0
        self._num_heads = 0
        self._head_dim = 0
        self._num_kv_heads = 0
        # Cache halves per token per layer: K and V for a GQA drafter, one MLA
        # latent (and no V) for an MLA one. The worker sizes its context arena
        # and validates the managed pool against this, so a drafter that stores
        # a single tensor must override it (see MLADSparkForCausalLM).
        self._kv_factor = 2
        # The drafter's TP fusions (see _tp_fusions) run under plain
        # TP: fc keeps only this rank's input features (_project_features),
        # and a drafter's block decode may fuse its all-reduces with the
        # residual add and the following RMSNorm.
        mapping = self.model_config.mapping
        self._tp_split = (
            self._tp_fusions and mapping.tp_size > 1 and not mapping.enable_attention_dp
        )
        # This rank's input features of fc and the all-reduce that sums the
        # partial projections, set by _load_target_projection under _tp_split
        # when the fc input width splits over tp_size.
        self._fc_input_slice: Optional[slice] = None
        self._fc_all_reduce: Optional[AllReduce] = None
        self._has_qk_norm = False
        self._use_fused_qk_norm_rope = False
        # Laguna-specific draft-layer behaviors, disabled by default so generic
        # DFlash drafters keep the original contract (no context input_layernorm,
        # non-causal block attention). Subclasses opt in.
        self._context_input_layernorm = False
        self._sliding_layers_causal = False
        # Per-layer FP8 KV-cache scales (set_kv_cache_scales); None stores the context cache
        # in the activation dtype.
        self._configured_kv_scales: tuple[float, ...] = ()
        self._kv_cache_scales: Optional[tuple[float, ...]] = None
        self._validate_gqa_shape()
        self._warn_inferred_attention_windows()

    def fp8_kv_cache_unsupported_reason(self) -> Optional[str]:
        """Why this drafter cannot keep its context cache in FP8, or None when it can.

        FP8 storage is read by the TRTLLM backend's non-causal windowed block attention only
        (``dflash_windowed_block_attention``, which dequantizes what it gathers); every layer
        must resolve to that branch. The trtllm-gen causal and full-context decodes, FA4 and
        VANILLA read the pool in the activation dtype.
        """
        if not self._uses_worker_attention_backend:
            return f"{type(self).__name__} brings its own block decode"
        if self.dflash_attention_backend != "TRTLLM":
            return f"attention_backend {self.dflash_attention_backend!r} is not TRTLLM"
        num_layers = getattr(self.config, "num_hidden_layers", None) or len(self.model.layers)
        return dflash_fp8_window_refusal(
            self._resolve_block_attention(i) for i in range(num_layers)
        )

    def set_kv_cache_scales(self, scales: Iterable[float]) -> None:
        """Store the context cache in FP8 with one FP32 scale per draft layer, K and V alike.

        ``scales[l]`` is draft layer ``l``'s scale ``s``: a key or value ``x`` is stored as the
        E4M3 code of ``x / s`` and read as ``code * s``. Requires a drafter whose every read
        path supports FP8 (``fp8_kv_cache_unsupported_reason``) and an FP8 KV-cache
        configuration. The scales are fixed for the drafter's lifetime: a later call must
        repeat them exactly.
        """
        values = tuple(float(s) for s in scales)
        num_layers = getattr(self.config, "num_hidden_layers", None) or len(self.model.layers)
        if len(values) != num_layers or not all(0.0 < s < float("inf") for s in values):
            raise ValueError(
                f"FP8 draft KV cache needs {num_layers} finite positive per-layer scales, "
                f"got {list(values)}"
            )
        read, _ = fp8_kv_scale_pairs(values, "FP8 draft KV cache", device="cpu")
        quant_config = getattr(self.model_config, "quant_config", None)
        if getattr(quant_config, "kv_cache_quant_algo", None) != QuantAlgo.FP8:
            raise ValueError(
                "draft KV-cache scales are given but the draft KV cache is not configured as FP8"
            )
        reason = self.fp8_kv_cache_unsupported_reason()
        if reason is not None:
            raise ValueError(f"this drafter cannot store its KV cache in FP8: {reason}")
        if self._kv_cache_scales is not None and self._configured_kv_scales != values:
            raise ValueError(
                f"the draft KV-cache scales are fixed at {list(self._configured_kv_scales)}; "
                f"got {list(values)}"
            )
        # Keep exact input identity across repeated configuration, but give every
        # read and write the FP32 scale whose reciprocal was validated above.
        self._configured_kv_scales = values
        self._kv_cache_scales = tuple(read.tolist())

    @property
    def kv_cache_scales(self) -> Optional[tuple]:
        """Per-layer FP8 KV-cache scales, or None for a context cache in the activation dtype."""
        return self._kv_cache_scales

    @property
    def kv_cache_storage_dtype(self) -> torch.dtype:
        """Element type of the context cache: FP8 E4M3 with scales, else the activation dtype."""
        if self._kv_cache_scales is not None:
            return torch.float8_e4m3fn
        projection = getattr(self, "fc", None)
        if projection is None:
            return torch.bfloat16
        return getattr(projection, "dtype", projection.weight.dtype)

    def _validate_gqa_shape(self):
        """Reject a backbone the block decode cannot express.

        The hand-written block decode is GQA-shaped throughout: it splits a
        fused ``qkv_proj`` by (num_heads, num_kv_heads, head_dim), fuses K/V
        across layers on one uniform head dim, and shares a single RoPE cache.
        The registry will happily build a backbone that violates any of that --
        an MLA drafter has no per-head K/V at all -- and without this the
        failure surfaces much later inside ``_build_fused_kv_buffers`` or, worse,
        as silently mis-sliced weights. Raise at construction instead.
        """
        layers = getattr(self.model, "layers", None)
        if not layers:
            return
        for idx, layer in enumerate(layers):
            attn = getattr(layer, "self_attn", None)
            if attn is None or not hasattr(attn, "qkv_proj"):
                raise ValueError(
                    f"DFlash block decode requires a fused self_attn.qkv_proj on "
                    f"every draft layer, but layer {idx} of draft backbone "
                    f"{type(self.config).__name__} has none. Backbones that do not "
                    "project per-head Q/K/V (e.g. MLA) need their own block decode."
                )
        num_kv_heads = layers[0].self_attn.num_key_value_heads
        mismatched = [
            idx
            for idx, layer in enumerate(layers[1:], start=1)
            if layer.self_attn.num_key_value_heads != num_kv_heads
        ]
        if mismatched:
            raise ValueError(
                "DFlash fuses draft K/V across layers and needs one uniform "
                f"num_key_value_heads, but layers {mismatched} differ from layer 0 "
                f"({num_kv_heads})."
            )

    @staticmethod
    def _rope_signature(attn):
        """Return the effective RoPE configuration used by an attention layer."""
        if attn.rotary_emb is not None:
            return (
                attn.rotary_emb.rope_params,
                attn.rotary_emb.head_dim,
                attn.rotary_emb.is_neox,
            )
        if attn.pos_embd_params is not None:
            return (
                attn.pos_embd_params.rope,
                attn.head_dim,
                attn.pos_embd_params.is_neox,
            )
        return None

    def _validate_uniform_rope(self):
        """Check that all draft layers can safely share one RoPE cache."""
        if len(self.model.layers) == 0:
            raise ValueError("DFlash requires at least one draft model layer.")

        signatures = [self._rope_signature(layer.self_attn) for layer in self.model.layers]

        mismatched_layers = [
            layer_idx
            for layer_idx, signature in enumerate(signatures[1:], start=1)
            if signature != signatures[0]
        ]
        if mismatched_layers:
            layer_types = getattr(self.config, "layer_types", None)
            raise ValueError(
                "DFlash shares one RoPE cache across draft layers, but layers "
                f"{mismatched_layers} have a different effective RoPE "
                f"configuration from layer 0. layer_types={layer_types}."
            )

    def _init_rope(self):
        """Initialize RoPE from the draft model's attention configuration.

        Reuses the existing RotaryEmbedding infrastructure which correctly
        handles all RoPE variants (standard, YaRN, scaled, etc.).
        """
        # The flattened context-KV path shares layer 0's RoPE cache.
        self._validate_uniform_rope()
        attn0 = self.model.layers[0].self_attn

        if attn0.rotary_emb is not None:
            self._rotary_cos_sin = attn0.rotary_emb.rotary_cos_sin
            self._is_neox = attn0.rotary_emb.is_neox
        elif attn0.pos_embd_params is not None:
            rope_emb = RotaryEmbedding(
                attn0.pos_embd_params.rope,
                head_dim=attn0.head_dim,
                is_neox=attn0.pos_embd_params.is_neox,
            )
            self._rotary_cos_sin = rope_emb.rotary_cos_sin
            self._is_neox = rope_emb.is_neox
        else:
            # Fallback: basic NeoX-style RoPE
            config = self.config
            head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
            rope_theta = getattr(config, "rope_theta", 1000000.0)
            max_pos = getattr(config, "max_position_embeddings", 32768)

            inv_freq = 1.0 / (
                rope_theta
                ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device="cuda") / head_dim)
            )
            positions = torch.arange(max_pos, dtype=torch.float32, device="cuda")
            freqs = torch.outer(positions, inv_freq)
            rope_cos = freqs.cos().to(config.torch_dtype)
            rope_sin = freqs.sin().to(config.torch_dtype)
            # [max_pos, 2, rot_dim//2] to match RotaryEmbedding format
            self._rotary_cos_sin = torch.stack([rope_cos, rope_sin], dim=1)
            self._is_neox = True

        self._rope_initialized = True

    def project_target_hidden(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Project captured target hidden states into the draft hidden space.

        Generic DFlash: fc then hidden_norm. Subclasses (e.g. Laguna) may
        normalize the per-aux features first by overriding this method.
        """
        return self._project_features(hidden_states.to(self.fc.weight.dtype))

    def _project_features(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """``hidden_norm(fc(hidden_states))`` for ``[N, in_features]`` features.

        With the TP fusions (``_tp_split``) every rank holds the same features,
        so each multiplies its slice of them by its slice of the ``fc`` columns
        and one all-reduce sums the partials with ``hidden_norm`` fused in:
        every rank reads ``1 / tp`` of the ``fc`` weight.
        """
        if self._fc_input_slice is None:
            # A target's fc split (DFlashWorker.enable_fc_tp_split) or bitwise column shard, when installed.
            split = self._dflash_fc_split
            if split is not None:
                k0, k1, shard, allreduce = split
                partial = torch.mm(hidden_states[:, k0:k1], shard.t(), out_dtype=torch.float32)
                return self.hidden_norm(allreduce(partial).to(self.fc.weight.dtype))
            shard = self._dflash_fc_shard
            if shard is not None and shard.applies(self.fc, hidden_states.shape[0]):
                return self.hidden_norm(shard(hidden_states))
            return self.hidden_norm(self.fc(hidden_states))
        partial = self.fc(hidden_states[:, self._fc_input_slice])
        return self._fc_all_reduce(
            partial,
            all_reduce_params=AllReduceParams(
                fusion_op=AllReduceFusionOp.RMS_NORM,
                norm_weight=self.hidden_norm.weight,
                eps=self.hidden_norm.eps,
            ),
        )

    def _validate_dflash2_config(self) -> None:
        """Require the full DFlash 2 recipe; a partial one would silently
        degrade to DFlash 1 acceptance instead of failing."""
        required = {
            "conv_kernel_size": self._dflash2_conv_taps,
            "conv_group_size": self._dflash2_conv_group_size,
            "selector_rank": self._dflash2_selector_rank,
            "selector_top_k": self._dflash2_selector_top_k,
        }
        missing = sorted(name for name, value in required.items() if value < 1)
        if missing:
            raise ValueError(
                "DFlash 2 drafter is missing required dflash_config entries "
                f"{missing}; got {required}."
            )
        if self._dflash2_selector_top_k < 2:
            raise ValueError(
                f"DFlash 2 selector_top_k={self._dflash2_selector_top_k} leaves "
                "no candidates to choose between; it must be at least 2."
            )

    @property
    def is_dflash2(self) -> bool:
        return self._is_dflash2

    @property
    def has_block_conv(self) -> bool:
        return self.attention_convs is not None

    @property
    def has_candidate_selector(self) -> bool:
        return self.candidate_selector is not None

    def apply_draft_logit_transform(self, logits: torch.Tensor) -> torch.Tensor:
        """Scale and soft-cap draft logits the way the drafter was trained.

        The target's epilogue (`scale_and_soft_cap_logits`), in FP32 and in
        place. Neither step changes a position's argmax, but the DFlash 2
        selector adds these logits to its pairwise scores and draft sampling
        reads them as a distribution, so both depend on the scale.
        """
        if self.logit_multiplier == 1.0 and self.logit_softcap is None:
            return logits
        return scale_and_soft_cap_logits(logits, self.logit_multiplier, self.logit_softcap)

    def select_candidate_path(
        self,
        block_logits: torch.Tensor,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        block_hidden_states: torch.Tensor,
        anchor_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Restrict each block position's logits to the selector's chosen path.

        Writes ``-inf`` into ``block_logits`` everywhere except each position's
        candidates, which carry the score row the walk realized. Argmax
        therefore reproduces the walk, and sampling a row samples the
        selector's own proposal distribution.

        Args:
            block_logits: ``[B, K, vocab_size]`` full-vocab destination.
            candidate_ids: ``[B, K, top_k]`` full-vocab candidate token ids.
            unary_logits: ``[B, K, top_k]`` drafter logits for those candidates.
            block_hidden_states: ``[B, K, hidden_size]`` at the drafted
                positions, after the drafter's final norm.
            anchor_token_ids: ``[B]`` last accepted token per request.
        """
        edge_scores = self.candidate_selector(
            candidate_ids, unary_logits, block_hidden_states, anchor_token_ids
        )
        realized_scores = dflash2_walk_candidate_paths(candidate_ids, edge_scores)
        block_logits.fill_(float("-inf"))
        block_logits.scatter_(-1, candidate_ids, realized_scores.to(block_logits.dtype))
        return block_logits

    def _post_attention_gate(self, attn_output, gate_input, attn_mod, num_heads, head_dim):
        """Hook applied to the block-attention output before o_proj.

        No-op for generic DFlash; overridden by drafters that gate (e.g. Laguna).
        """
        return attn_output

    def load_weights(self, weights: Dict, weight_mapper=None, **kwargs):
        """Load weights into the DFlash draft model.

        DFlash checkpoints differ from standard HF format:
        - Layer weights lack the 'model.' prefix (e.g., 'layers.0...' not 'model.layers.0...')
        - Extra DFlash-specific weights: 'fc.weight', 'hidden_norm.weight'
        - Missing embed_tokens and lm_head (shared with target model)
        """
        # Laguna DFlash checkpoints may ship a fused self_attn.qkv_proj; the draft
        # loader expects split q/k/v (a fused key is silently dropped otherwise).
        if any(k.endswith("self_attn.qkv_proj.weight") for k in weights):
            for attr in ("num_attention_heads_per_layer", "num_key_value_heads_per_layer"):
                per_layer = getattr(self.config, attr, None)
                if per_layer is not None and len(set(per_layer)) > 1:
                    raise ValueError(
                        "DFlash load_weights() splits the fused qkv_proj using "
                        "the global head count, but the drafter has heterogeneous "
                        f"{attr} {sorted(set(per_layer))}; per-layer qkv splitting "
                        "is required for this checkpoint."
                    )
            head_dim = getattr(
                self.config, "head_dim", self.config.hidden_size // self.config.num_attention_heads
            )
            num_kv_heads = getattr(
                self.config, "num_key_value_heads", self.config.num_attention_heads
            )
            q = self.config.num_attention_heads * head_dim
            kv = num_kv_heads * head_dim
            split = {}
            for k, v in weights.items():
                if k.endswith("self_attn.qkv_proj.weight"):
                    b = k[: -len("qkv_proj.weight")]
                    split[b + "q_proj.weight"] = v[:q]
                    split[b + "k_proj.weight"] = v[q : q + kv]
                    split[b + "v_proj.weight"] = v[q + kv :]
                else:
                    split[k] = v
            weights = split

        # Taken before the backbone remap, which would prefix these with
        # 'model.' and then silently drop them under allow_partial_loading.
        if self._is_dflash2:
            weights = self._load_dflash2_weights(weights)

        # Remap: add 'model.' prefix where needed, and extract DFlash-specific weights
        remapped = {}
        for key, value in weights.items():
            if key.startswith(("fc.", "input_adapter.", "output_adapter.")) or (
                key == "hidden_norm.weight"
            ):
                # DFlash-specific projection weights - store directly
                remapped[key] = value
            elif key == "norm.weight":
                remapped["model.norm.weight"] = value
            elif not key.startswith("model."):
                remapped[f"model.{key}"] = value
            else:
                remapped[key] = value

        # Wrapper-owned and built FROM the checkpoint, so they are never in
        # draft_model_full's module tree for _assert_backbone_complete to walk.
        # Without fc the drafter has no capture projection and drafts from an
        # empty context forever.
        wrapper_missing = [k for k in self.WRAPPER_OWNED_WEIGHTS if k not in remapped]
        if wrapper_missing:
            raise ValueError(
                f"{type(self).__name__}: checkpoint is missing {wrapper_missing}, "
                "which this wrapper owns and builds from the checkpoint."
            )

        self._load_adapters(remapped)
        # Load DFlash-specific weights directly
        self._load_target_projection(remapped)

        if "hidden_norm.weight" in remapped:
            rms_norm_eps = getattr(self.config, "rms_norm_eps", 1e-6)
            self.hidden_norm = nn.RMSNorm(
                remapped["hidden_norm.weight"].shape[0],
                eps=rms_norm_eps,
                device="cuda",
                elementwise_affine=True,
                dtype=remapped["hidden_norm.weight"].dtype,
            )
            self.hidden_norm.weight.data.copy_(remapped["hidden_norm.weight"])
            del remapped["hidden_norm.weight"]

        # allow_partial_loading is what lets the shared modules below be absent.
        # It is also why a truncated checkpoint loads clean, so gate it on the
        # subclass's own declaration of what may legitimately be missing.
        self._assert_backbone_complete(remapped, weight_mapper)
        self.draft_model_full.load_weights(
            weights=remapped, weight_mapper=weight_mapper, allow_partial_loading=True
        )

    def _load_target_projection(self, weights: Dict) -> None:
        if "fc.weight" not in weights:
            return
        weight = weights.pop("fc.weight")
        # A drafter with the TP fusions keeps only its rank's slice of the
        # input features (see _project_features); a width that does not split
        # over tp_size keeps the whole fc.
        mapping = self.model_config.mapping
        if self._tp_split and weight.shape[1] % mapping.tp_size != 0:
            logger.info(
                f"{type(self).__name__}: fc input width {weight.shape[1]} does not split "
                f"over tp_size={mapping.tp_size}; keeping the unsplit context projection."
            )
        elif self._tp_split:
            width = weight.shape[1] // mapping.tp_size
            self._fc_input_slice = slice(mapping.tp_rank * width, (mapping.tp_rank + 1) * width)
            self._fc_all_reduce = AllReduce(
                mapping, strategy=self.model_config.allreduce_strategy, dtype=weight.dtype
            )
            weight = weight[:, self._fc_input_slice]
        self.fc = nn.Linear(
            weight.shape[1], weight.shape[0], bias=False, device="cuda", dtype=weight.dtype
        )
        self.fc.weight.data.copy_(weight)

    def _load_adapters(self, weights: Dict) -> None:
        """Build the bias-free input/output adapters from the checkpoint.

        A drafter of the target's width has neither. One of another width must
        ship both: ``input_adapter.weight`` [hidden_size, target_hidden_size] and
        ``output_adapter.weight`` [target_hidden_size, hidden_size]. It also has
        ``fc.weight`` checked against both widths, before anything is built.
        """
        hidden_size = self.config.hidden_size
        if self.target_hidden_size == hidden_size:
            # The backbone loader ignores keys it has no module for, so adapters
            # shipped with a same-width config would otherwise be dropped.
            extra = sorted(
                k for k in weights if k.startswith(("input_adapter.", "output_adapter."))
            )
            if extra:
                raise ValueError(
                    f"{type(self).__name__}: the checkpoint has {extra}, but the config "
                    f"declares the target's width (hidden_size={hidden_size}, "
                    f"target_hidden_size={self.target_hidden_size}). Set target_hidden_size "
                    "to the target model's hidden_size, or remove the adapters."
                )
            return
        # fc maps the captured target hidden states, one target width per
        # captured layer, to the draft's width.
        fc_weight = weights.get("fc.weight")
        if fc_weight is not None:
            num_capture = len(self.target_layer_ids or ())
            if num_capture:
                input_width = num_capture * self.target_hidden_size
            else:
                input_width = f"a multiple of {self.target_hidden_size}"
            shape_ok = fc_weight.ndim == 2 and fc_weight.shape[0] == hidden_size
            if shape_ok and num_capture:
                shape_ok = fc_weight.shape[1] == input_width
            elif shape_ok:
                shape_ok = fc_weight.shape[1] % self.target_hidden_size == 0
            if not shape_ok:
                raise ValueError(
                    f"{type(self).__name__}: a drafter of another width (hidden_size={hidden_size}, "
                    f"target_hidden_size={self.target_hidden_size}, target_layer_ids="
                    f"{self.target_layer_ids}) needs fc.weight of shape [{hidden_size}, "
                    f"{input_width}]; the checkpoint has {list(fc_weight.shape)}."
                )
        expected = {
            "input_adapter": (hidden_size, self.target_hidden_size),
            "output_adapter": (self.target_hidden_size, hidden_size),
        }
        adapter_weights = {name: weights.pop(f"{name}.weight", None) for name in expected}
        for name, shape in expected.items():
            weight = adapter_weights[name]
            if weight is None or tuple(weight.shape) != shape:
                raise ValueError(
                    f"{type(self).__name__}: a drafter of another width (hidden_size={hidden_size}, "
                    f"target_hidden_size={self.target_hidden_size}) needs {name}.weight "
                    f"of shape {list(shape)}; the checkpoint has "
                    f"{None if weight is None else list(weight.shape)}."
                )
        # The adapters are bias-free, and the backbone loader would drop any
        # other adapter key without a message.
        extra = sorted(k for k in weights if k.startswith(("input_adapter.", "output_adapter.")))
        if extra:
            raise ValueError(
                f"{type(self).__name__}: the adapters are bias-free linear layers with only a "
                f"weight, but the checkpoint also has {extra}."
            )
        # The adapters sit on the draft's activation path, so they take the draft's
        # dtype whatever dtype the checkpoint stores them in.
        dtype = self.model_config.torch_dtype
        for name, weight in adapter_weights.items():
            adapter = nn.Linear(
                weight.shape[1], weight.shape[0], bias=False, device="cuda", dtype=dtype
            )
            adapter.weight.data.copy_(weight)
            setattr(self, name, adapter)

    def _load_dflash2_weights(self, weights: Dict, *, load_selector: bool = True) -> Dict:
        """Build the DFlash 2 convolutions and candidate selector.

        Returns ``weights`` minus the keys consumed here.
        """
        consumed = set()

        def take(key: str) -> torch.Tensor:
            if key not in weights:
                raise ValueError(
                    f"DFlash 2 drafter is missing checkpoint weight '{key}'. "
                    "The draft checkpoint declares DFlash 2 in its config but "
                    "does not ship the corresponding weights."
                )
            consumed.add(key)
            return weights[key].to("cuda")

        hidden_size = self.config.hidden_size
        attention_convs = nn.ModuleList()
        mlp_convs = nn.ModuleList()
        for layer_idx in range(len(self.model.layers)):
            for name, convs in (("attention_conv", attention_convs), ("mlp_conv", mlp_convs)):
                prefix = f"layers.{layer_idx}.{name}."
                convs.append(
                    DFlash2BlockConv(
                        base_kernel=take(prefix + "base_kernel"),
                        kernel_projection_weight=take(prefix + "kernel_projection.weight"),
                        taps=self._dflash2_conv_taps,
                        group_size=self._dflash2_conv_group_size,
                        hidden_size=hidden_size,
                    )
                )

        self.attention_convs = attention_convs
        self.mlp_convs = mlp_convs
        if load_selector:
            self.candidate_selector = DFlash2CandidateSelector(
                predecessor_codebook=take("candidate_selector.predecessor_codebook"),
                successor_codebook=take("candidate_selector.successor_codebook"),
                hidden_projection_weight=take("candidate_selector.hidden_projection.weight"),
                top_k=self._dflash2_selector_top_k,
                vocab_size=self.config.vocab_size,
                rank=self._dflash2_selector_rank,
            )
        return {k: v for k, v in weights.items() if k not in consumed}

    #: Tensors the wrapper itself owns: not in draft_model_full, built from the
    #: checkpoint in load_weights, and required.
    WRAPPER_OWNED_WEIGHTS = ("fc.weight", "hidden_norm.weight")

    #: Parameter-name prefixes this drafter takes from the target instead of its
    #: own checkpoint. Everything else in ``draft_model_full`` must be provided.
    #: GQA DFlash checkpoints ship neither embedding nor head; an MLA drafter
    #: ships its own embedding and overrides this.
    WEIGHTS_SHARED_WITH_TARGET = ("embed_tokens", "lm_head")

    def _assert_backbone_complete(self, weights: Dict, weight_mapper=None) -> None:
        """Fail on a checkpoint missing weights the drafter does not share.

        The truth is the constructed module tree, not a hand-kept list that
        rots as the backbone changes.

        Module granularity. A PLAIN module is the hole `allow_partial_loading`
        cannot close -- the loader skips one whose subtree filters to nothing
        (modeling_utils.py `if module_weights:`). A FUSED module would be caught by
        `allow_partial_loading=False`, but the flag must stay True for the
        target-shared modules, so this requires every component rather than any.

        Missing parameters INSIDE a present component stay tolerated: all three
        weights but only `q_proj.bias` leaves the rest at `torch.empty`.
        """
        provided = set(weights)

        # Whichever fusion table the load below uses, not a third copy:
        # _load_weights_impl_v2 takes the mapper's, _load_weights_impl takes
        # FUSED_MODULE_COMPONENTS. An empty mapping means the mapper has none yet.
        fusion = dict(getattr(weight_mapper, "mapping", None) or FUSED_MODULE_COMPONENTS)

        def _has(prefix: str) -> bool:
            return any(k == prefix or k.startswith(prefix + ".") for k in provided)

        def _supplied(module_name: str) -> bool:
            # A fused module is named once here and stored unfused in the
            # checkpoint. ALL components must be present, not any: the fused
            # load path is happy with a subset under allow_partial_loading
            # (linear.py load_weights_fused_qkv_helper) and leaves the absent
            # shards at torch.empty -- uninitialised device memory, not zeros.
            if _has(module_name):
                return True
            for fused, parts in fusion.items():
                if fused in module_name:
                    return all(_has(module_name.replace(fused, p)) for p in parts)
            return False

        missing = sorted(
            {
                name.rsplit(".", 1)[0]
                for name, _ in self.draft_model_full.named_parameters()
                if not any(part in name for part in self.WEIGHTS_SHARED_WITH_TARGET)
                and not _supplied(name.rsplit(".", 1)[0])
            }
        )
        if missing:
            raise ValueError(
                f"{type(self).__name__}: checkpoint provides no weights for "
                f"{missing[:8]}{' ...' if len(missing) > 8 else ''}. These are "
                f"not in WEIGHTS_SHARED_WITH_TARGET "
                f"({', '.join(self.WEIGHTS_SHARED_WITH_TARGET)}), so loading "
                "would leave them randomly initialized."
            )

    def load_weights_from_target_model(self, target_model: torch.nn.Module) -> None:
        """Share embed_tokens and lm_head from the target, and make or keep the folded LM head.

        For a narrower draft on one GPU, the folded LM head is a new
        [vocab_size, hidden_size] tensor in GPU memory.
        """
        self.draft_model_full.model.embed_tokens = target_model.model.embed_tokens
        self.draft_model_full.lm_head = target_model.lm_head
        self.lm_head = target_model.lm_head
        self._build_folded_lm_head()

    @property
    def draft_lm_head(self) -> nn.Module:
        """The LM head that makes the draft logits from the draft's output."""
        return self.lm_head if self._folded_lm_head is None else self._folded_lm_head

    def _fold_blocker(self) -> Optional[str]:
        """Give the reason why the drafter cannot fold ``output_adapter`` into the LM head, or None.

        The fold supports only a draft narrower than the target on one GPU, a
        dense bfloat16 LM head without a bias, and a bfloat16 ``output_adapter``.
        """
        if self.config.hidden_size >= self.target_hidden_size:
            return "the draft is not narrower than the target"
        world_size = self.model_config.mapping.world_size
        if world_size != 1:
            return f"the model runs on {world_size} GPUs"
        lm_head = self.lm_head
        if not isinstance(lm_head, LMHead):
            return f"the LM head is a {type(lm_head).__name__}, not an LMHead"
        if lm_head.has_any_quant:
            return "the LM head is quantized"
        if lm_head.weight.dtype != torch.bfloat16:
            return f"the LM head is {lm_head.weight.dtype}, not torch.bfloat16"
        if self.output_adapter.weight.dtype != torch.bfloat16:
            return f"output_adapter is {self.output_adapter.weight.dtype}, not torch.bfloat16"
        if lm_head.bias is not None:
            return "the LM head has a bias"
        if lm_head.lora is not None:
            return "the LM head has LoRA"
        if lm_head._locality_domain_weight_shards is not None:
            return "the LM head has locality-domain weight shards"
        return None

    def _build_folded_lm_head(self) -> None:
        """Make or keep the folded LM head of a draft narrower than the target.

        The draft logits are ``lm_head(output_adapter(h)) = (W_head @ W_out) h``.
        A head that holds ``W_head @ W_out`` [vocab, hidden_size] gives them in
        one GEMM, and it reads hidden_size instead of target_hidden_size.
        A new head has an empty weight until cache_derived_state() fills it.
        A head that still fits stays, because captured CUDA graphs read its weight.
        When the fold does not apply, ``_folded_lm_head`` is None and the drafter
        keeps ``output_adapter``.

        ``TRTLLM_DFLASH_FOLD_LM_HEAD=0`` keeps the two GEMMs.
        """
        if self.output_adapter is None or env_switch("TRTLLM_DFLASH_FOLD_LM_HEAD") is False:
            object.__setattr__(self, "_folded_lm_head", None)
            return
        reason = self._fold_blocker()
        if reason is not None:
            logger.info(
                f"{type(self).__name__}: output_adapter is not folded into the LM head, "
                f"because {reason}."
            )
            object.__setattr__(self, "_folded_lm_head", None)
            return
        lm_head = self.lm_head
        shape = (lm_head.num_embeddings, self.config.hidden_size)
        # Keep a folded head that still fits. Captured CUDA graphs read its weight.
        folded = self._folded_lm_head
        if (
            folded is not None
            and tuple(folded.weight.shape) == shape
            and folded.weight.device == lm_head.weight.device
            and folded.use_custom_cublas_mm == lm_head.use_custom_cublas_mm
            and folded.output_dtype == lm_head.output_dtype
        ):
            return
        with torch.device(lm_head.weight.device):
            folded = LMHead(
                *shape,
                dtype=torch.bfloat16,
                use_custom_cublas_mm=lm_head.use_custom_cublas_mm,
                output_dtype=lm_head.output_dtype,
            )
        folded.weight.requires_grad_(False)
        # object.__setattr__ keeps it out of the submodules.
        object.__setattr__(self, "_folded_lm_head", folded)
        logger.info(
            f"{type(self).__name__}: output_adapter is folded into the LM head "
            f"(weight {list(shape)}, {folded.weight.nbytes / 1e6:.0f} MB)."
        )

    # Rows of the LM head that each FP32 product of the fold reads.
    _FOLD_ROWS = 8192

    def cache_derived_state(self) -> None:
        """Fill the folded LM head from the current LM head and output_adapter.

        The product is in FP32 with one rounding to the head's dtype. This
        method writes it in place, so captured CUDA graphs read the new weight
        after a refit.
        """
        folded = self._folded_lm_head
        if folded is None:
            return
        lm_weight = self.lm_head.weight
        out_weight = self.output_adapter.weight.float()
        with torch.no_grad():
            for start in range(0, lm_weight.shape[0], self._FOLD_ROWS):
                rows = lm_weight[start : start + self._FOLD_ROWS].float()
                folded.weight[start : start + self._FOLD_ROWS].copy_(rows @ out_weight)

    def post_load_weights(self) -> None:
        """Refill the folded LM head from the loaded weights."""
        self.cache_derived_state()

    def precompute_context_kv(
        self,
        projected_hidden: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Post-norm / post-RoPE K and V for ALL drafter layers in one fused GEMM.

        Args:
            projected_hidden: [N, hidden_size], already fc + hidden_norm'd.
            positions:        [N] int32/64, RoPE positions for each entry.
        Returns:
            k: [N, L, nkv, hd]  post k_norm and RoPE
            v: [N, L, nkv, hd]  post split only
        """
        if self._fused_kv_weight is None:
            self._build_fused_kv_buffers()
        N = projected_hidden.shape[0]
        L = self._num_attn_layers
        nkv = self._num_kv_heads
        hd = self._head_dim
        weight_dtype = self._fused_kv_weight.dtype
        if getattr(self, "_input_ln_eps", None) is not None:
            ph = projected_hidden.float()
            ph = ph * torch.rsqrt(ph.pow(2).mean(-1, keepdim=True) + self._input_ln_eps)
            projected_hidden = ph.to(weight_dtype)
        elif projected_hidden.dtype != weight_dtype:
            projected_hidden = projected_hidden.to(weight_dtype)

        kv_flat = F.linear(projected_hidden, self._fused_kv_weight, self._fused_kv_bias)
        # Per-layer layout [L0_K|L0_V|L1_K|L1_V|...] keeps K and V contiguous
        # after the select() splits — no extra copy required.
        kv = kv_flat.view(N, L, 2, nkv, hd)
        k = kv[:, :, 0].contiguous()
        # With lean glue V only feeds stride-aware consumers (the paged append, an in-place mask multiply).
        v = kv[:, :, 1] if self._dflash_lean_glue else kv[:, :, 1].contiguous()

        if self._k_norm_stacked is not None:
            # Fuse L per-layer RMSNorms into one. k is [N, L, nkv, hd];
            # each layer has its own weight ([L, hd]) but shares eps.
            k = F.rms_norm(k, (hd,), eps=self._k_norm_eps)
            k = k * self._k_norm_stacked.view(1, L, 1, hd)

        self._fused_rope_inplace(k.view(N * L, nkv * hd), positions, N, L)
        return k, v

    def _decode_max_seq_len(
        self, capacity: int, window_left: int, block_size: int, page_size: int, batch: int
    ) -> int:
        """max_seq_len for the block decode: the slot capacity, or, with the windowed decode cap on for this batch size
        and a finite left window, the window plus 64 rows rounded up to a page (the TRTLLM-Gen autotuner sizes the tile
        and the KV split from it; the attended keys are the window either way)."""
        limit = self._dflash_window_cap_max_batch
        if limit <= 0 or batch > limit or window_left < 0 or block_size > 64:
            return capacity
        capped = -(-(window_left + 1 + 64) // page_size) * page_size
        return min(capacity, capped)

    def _get_cos_sin_cache(self) -> torch.Tensor:
        """Return the flashinfer-style cos/sin cache for the drafter.

        Shape [max_positions, head_dim], fp32 — flashinfer's
        apply_rope_with_cos_sin_cache_inplace requires fp32 regardless of
        the query/key dtype.
        """
        if self._cos_sin_cache_fp32 is not None:
            return self._cos_sin_cache_fp32
        if not self._rope_initialized:
            self._init_rope()
        max_pos = self._rotary_cos_sin.shape[0]
        self._cos_sin_cache_fp32 = (
            self._rotary_cos_sin.view(max_pos, -1).to(torch.float32).contiguous()
        )
        return self._cos_sin_cache_fp32

    def _fused_rope_inplace(
        self,
        k_flat: torch.Tensor,
        positions: torch.Tensor,
        N: int,
        L: int,
    ) -> None:
        """In-place fused RoPE over [N*L, nkv*hd] K values.

        Layout of k_flat: row (i*L + l) holds layer l of position i, so
        positions must be repeat_interleaved by L to match.
        """
        positions_int32 = positions.view(-1).to(torch.int32)
        if L > 1:
            positions_int32 = positions_int32.repeat_interleave(L)

        if _flashinfer_rope is not None:
            # flashinfer requires a non-None query tensor; pass a single-head
            # scratch so the extra rotate is negligible.
            need_rows = k_flat.shape[0]
            dummy_q = self._rope_dummy_q
            if dummy_q is None or dummy_q.dtype != k_flat.dtype or dummy_q.shape[0] < need_rows:
                dummy_q = k_flat.new_empty(need_rows, self._head_dim)
                self._rope_dummy_q = dummy_q
            _flashinfer_rope(
                positions_int32,
                dummy_q[:need_rows],
                k_flat,
                self._head_dim,
                self._get_cos_sin_cache(),
                self._is_neox,
            )
            return

        # Pure-PyTorch fallback (older environments without flashinfer).
        cos, sin = self._get_rope_cos_sin(positions_int32.view(1, -1), dtype=k_flat.dtype)
        k_roped = RotaryEmbedding.apply_rotary_pos_emb(
            k_flat.view(k_flat.shape[0], -1, self._head_dim),
            cos.squeeze(0),
            sin.squeeze(0),
            unsqueeze_dim=1,
            is_neox=self._is_neox,
        )
        k_flat.copy_(k_roped.view_as(k_flat))

    def _build_fused_kv_buffers(self) -> None:
        """Stack per-layer KV projection + k_norm weights for a single fused GEMM.

        Must run after weights are loaded.
        """
        if self._fused_kv_weight is not None:
            return
        layers_attn = [layer.self_attn for layer in self.model.layers]
        attn0 = layers_attn[0]
        q_size = attn0.q_size
        kv_size = attn0.kv_size
        head_dim = attn0.head_dim
        num_heads = attn0.num_heads
        num_kv_heads = attn0.num_key_value_heads
        # Head counts are read from layer 0 here and in dflash_forward; assert
        # uniformity (the target uses per-layer heads, the drafter does not).
        for a in layers_attn[1:]:
            assert (
                a.q_size == q_size
                and a.kv_size == kv_size
                and a.head_dim == head_dim
                and a.num_heads == num_heads
                and a.num_key_value_heads == num_kv_heads
            ), (
                "DFlash fused KV requires all drafter layers to share "
                "q_size / kv_size / head_dim / num_heads / num_kv_heads."
            )

        has_k_norm = [hasattr(a, "k_norm") for a in layers_attn]
        assert all(has_k_norm) or not any(has_k_norm), (
            "DFlash fused KV requires either all or no drafter layers to have k_norm."
        )

        kv_weights = [a.qkv_proj.weight[q_size : q_size + 2 * kv_size] for a in layers_attn]
        # Fold each drafter layer's input_layernorm weight into its KV projection
        # so context K/V match the query path. vLLM laguna_dflash applies
        # layer.input_layernorm to context states before KV; RMSNorm gives
        # (x_hat * w) @ Wkv.T == x_hat @ (Wkv * w).T, and the shared 1/rms(x) is
        # applied to projected_hidden in precompute_context_kv.
        dlayers = self.model.layers
        if self._context_input_layernorm and all(hasattr(dl, "input_layernorm") for dl in dlayers):
            eps_set = {
                getattr(
                    dl.input_layernorm,
                    "variance_epsilon",
                    getattr(self.config, "rms_norm_eps", 1e-6),
                )
                for dl in dlayers
            }
            assert len(eps_set) == 1, (
                "DFlash fused context input_layernorm needs all drafter layers "
                f"to share variance_epsilon; got {sorted(eps_set)}"
            )
            self._input_ln_eps = eps_set.pop()
            folded = []
            for w, dl in zip(kv_weights, dlayers):
                scale = dl.input_layernorm.weight.data
                if getattr(dl.input_layernorm, "use_gemma", False):
                    scale = scale + 1
                folded.append(w * scale[None, :].to(w.dtype))
            kv_weights = folded
        else:
            self._input_ln_eps = None
        fused_kv_weight = torch.cat(kv_weights, dim=0).contiguous()
        if attn0.qkv_proj.bias is not None:
            kv_biases = [a.qkv_proj.bias[q_size : q_size + 2 * kv_size] for a in layers_attn]
            self._fused_kv_bias = torch.cat(kv_biases, dim=0).contiguous()
        else:
            self._fused_kv_bias = None

        if all(has_k_norm):
            k_norm0 = layers_attn[0].k_norm
            eps = k_norm0.variance_epsilon
            eps_set = {a.k_norm.variance_epsilon for a in layers_attn}
            assert len(eps_set) == 1, (
                f"DFlash fused k_norm requires all drafter layers to share "
                f"variance_epsilon; got {sorted(eps_set)}."
            )
            self._k_norm_stacked = torch.stack([a.k_norm.weight.data for a in layers_attn])
            self._k_norm_eps = eps
        else:
            self._k_norm_stacked = None
            self._k_norm_eps = None
        self._num_attn_layers = len(layers_attn)
        self._num_heads = num_heads
        self._head_dim = head_dim
        self._num_kv_heads = num_kv_heads
        self._fused_kv_weight = fused_kv_weight

        # fused_qk_norm_rope derives YaRN / partial-rotary frequencies on
        # the fly, which can disagree with precompute_context_kv's cached
        # cos/sin. Only enable it when the drafter uses plain RoPE.
        self._has_qk_norm = all(has_k_norm) and all(hasattr(a, "q_norm") for a in layers_attn)
        rope_params = getattr(getattr(attn0, "pos_embd_params", None), "rope", None)
        scale_type = getattr(rope_params, "scale_type", None)
        partial_rotary_factor = getattr(
            getattr(attn0, "pretrained_config", None), "partial_rotary_factor", 1.0
        )
        self._use_fused_qk_norm_rope = (
            self._has_qk_norm
            and hasattr(attn0, "apply_qk_norm_rope")
            and rope_params is not None
            and scale_type in (None, RotaryScalingType.none)
            and partial_rotary_factor == 1.0
        )

        logger.debug(
            f"DFlash: fused KV weights built for {self._num_attn_layers} layers "
            f"(fused_kv_weight shape={tuple(self._fused_kv_weight.shape)})"
        )

    def _get_rope_cos_sin(self, positions, dtype=None):
        """Get cos/sin for given positions, suitable for apply_rotary_pos_emb.

        Args:
            positions: [B, seq_len]
            dtype: target dtype for cos/sin (default: keep original)
        Returns:
            rope_cos: [B, seq, rot_dim//2] (broadcastable with unsqueeze_dim=1)
            rope_sin: [B, seq, rot_dim//2]
        """
        if not self._rope_initialized:
            self._init_rope()

        # rotary_cos_sin: [max_pos, 2, rot_dim//2]
        rope_cache = self._rotary_cos_sin[positions]  # [B, seq, 2, rot_dim//2]
        rope_cos = rope_cache[..., 0, :]  # [B, seq, rot_dim//2]
        rope_sin = rope_cache[..., 1, :]
        if dtype is not None:
            rope_cos = rope_cos.to(dtype)
            rope_sin = rope_sin.to(dtype)
        return rope_cos, rope_sin

    def _warn_inferred_attention_windows(self) -> None:
        """Warn once at initialization when checkpoint metadata enables SWA."""
        if getattr(self.config, "use_sliding_window", None) is not None:
            return

        num_hidden_layers = getattr(self.config, "num_hidden_layers", None)
        if num_hidden_layers is None:
            num_hidden_layers = len(self.model.layers)
        layers_by_window = {}
        for layer_idx in range(num_hidden_layers):
            window = get_layer_attention_window(self.config, layer_idx)
            if window is not None:
                layers_by_window.setdefault(window, []).append(layer_idx)

        for window, layer_indices in layers_by_window.items():
            logger.warning(
                "DFlash inferred pooled-context sliding-window attention from "
                f"checkpoint config for draft layers {layer_indices}: "
                f"window={window}. Context attention is truncated to {window} "
                "tokens for these layers; if the drafter expects full context, "
                "acceptance rate may drop. Set use_sliding_window explicitly "
                "to confirm or disable windowing."
            )

    def _get_attention_mask_args(self, layer_idx):
        """Return FlashAttention causal and local-window arguments for a layer."""
        return dflash_attention_mask_args(
            self.config,
            layer_idx,
            is_dflash2=self._is_dflash2,
            uses_lilicorr=self._uses_lilicorr,
            sliding_layers_causal=self._sliding_layers_causal,
        )

    def _resolve_block_attention(self, layer_idx: int) -> tuple[bool, tuple[int, int]]:
        causal, window_size = self._get_attention_mask_args(layer_idx)
        swa_window = (
            self._layer_windows[layer_idx] if layer_idx < len(self._layer_windows) else (-1, -1)
        )
        if swa_window != (-1, -1):
            window_size = swa_window
        return causal, window_size

    def validate_block_attention_windows(self) -> list[str]:
        """Report how the TRTLLM block decode serves each draft layer's mask.

        TRTLLM-Gen only implements sliding windows for causal masks: flashinfer
        rejects ``causal=False`` with any finite ``window_left``. A non-causal
        windowed layer runs the causal windowed decode plus the block keys
        after each query (``dflash_merge_future_block_attention``), which is
        the same attention up to rounding.

        Returns:
            The lowering per draft layer; empty for the other backends, which
            take both window bounds directly.
        """
        if self.dflash_attention_backend != "TRTLLM":
            return []
        num_layers = getattr(self.config, "num_hidden_layers", None)
        if num_layers is None:
            num_layers = len(self.model.layers)
        lowerings = []
        for layer_idx in range(num_layers):
            causal, window_size = self._resolve_block_attention(layer_idx)
            if self._kv_cache_scales is not None:
                reason = self.fp8_kv_cache_unsupported_reason()
                if reason is not None:
                    raise ValueError(f"FP8 draft KV cache is unsupported: {reason}")
                lowering = "scaled FP8 paged-window attention"
            elif causal:
                lowering = "causal decode"
            elif window_size[0] >= 0:
                lowering = "causal decode + future-block merge"
            else:
                lowering = DFLASH_FOLDED_DECODE_LOWERING
            logger.info_once(
                f"DFlash draft layer {layer_idx}: causal={causal}, "
                f"window={window_size}, TRTLLM lowering: {lowering}.",
                key=f"dflash_block_attention_{id(self)}_{layer_idx}",
            )
            lowerings.append(lowering)
        return lowerings

    def _prepare_dflash_trtllm_gen_buffers(
        self,
        dtype: torch.dtype,
        device: torch.device,
        max_batch_size: int,
        block_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
    ) -> None:
        trtllm_gen_ops = self._dflash_trtllm_gen_ops
        shapes = [(max_batch_size * block_size, num_heads)]
        if DFLASH_FOLDED_DECODE_LOWERING in self.validate_block_attention_windows():
            folded_chunk_size = get_dflash_folded_decode_chunk_size(
                block_size, num_heads, num_kv_heads
            )
            shapes.append((max_batch_size, num_heads * folded_chunk_size))
        workspace_bytes = max(
            trtllm_gen_ops.get_workspace_size(
                dtype=dtype,
                num_tokens=tokens,
                num_gen_tokens=tokens,
                num_heads=heads,
                num_kv_heads=num_kv_heads,
                head_size=head_dim,
                max_num_requests=max_batch_size,
                rotary_embedding_dim=0,
                fp8_context_fmha=False,
            )
            for tokens, heads in shapes
        )
        device = torch.device(device)
        is_capturing = torch.cuda.is_current_stream_capturing()
        if self._dflash_trtllm_gen_device != device:
            if is_capturing:
                raise RuntimeError(
                    "DFlash TRTLLM-Gen buffers must be prepared on the current "
                    "device before CUDA graph capture."
                )
            self._dflash_trtllm_gen_device = device
            self._dflash_trtllm_gen_sm_count = torch.cuda.get_device_properties(
                device
            ).multi_processor_count

        workspace = self._dflash_trtllm_gen_workspace
        workspace_needs_allocation = (
            workspace is None
            or workspace.device != device
            or workspace.numel() * workspace.element_size() < workspace_bytes
        )
        if workspace_needs_allocation:
            if is_capturing:
                raise RuntimeError(
                    "The DFlash TRTLLM-Gen workspace must be allocated at the "
                    "required size before CUDA graph capture."
                )
            self._dflash_trtllm_gen_workspace = torch.empty(
                workspace_bytes, dtype=torch.uint8, device=device
            )

        sm_count = self._dflash_trtllm_gen_sm_count
        counter_bytes = trtllm_gen_ops.get_multi_ctas_kv_counter_size(
            max(heads for _, heads in shapes), max_batch_size, sm_count
        )
        counters = self._dflash_trtllm_gen_counters
        counters_need_allocation = (
            counters is None
            or counters.device != device
            or counters.numel() * counters.element_size() < counter_bytes
        )
        if counters_need_allocation:
            if is_capturing:
                raise RuntimeError(
                    "The DFlash TRTLLM-Gen counter buffer must be allocated at "
                    "the required size before CUDA graph capture."
                )
            self._dflash_trtllm_gen_counters = torch.zeros(
                counter_bytes, dtype=torch.uint8, device=device
            )

        self._prepare_dflash_index_buffers(device, max_batch_size, block_size)

    def _prepare_dflash_index_buffers(
        self,
        device: torch.device,
        max_batch_size: int,
        block_size: int,
        need_batch_indices: bool = True,
    ) -> None:
        """Allocate the static indices that place a block's K/V in the cache.

        Both backends need the intra-block column offsets. Only the paged
        backends read the batch-index rows, so VANILLA leaves them unallocated
        """
        append_batch_indices = self._dflash_batch_indices
        block_offsets = self._dflash_block_offsets
        need_offsets = (
            block_offsets is None
            or block_offsets.device != device
            or block_offsets.numel() != block_size
        )
        need_indices = need_batch_indices and (
            append_batch_indices is None
            or append_batch_indices.device != device
            or append_batch_indices.size(0) < max_batch_size
            or append_batch_indices.size(1) != block_size
        )
        if not (need_offsets or need_indices):
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "DFlash index buffers must be allocated at the required "
                "size before CUDA graph capture."
            )
        if need_offsets:
            self._dflash_block_offsets = torch.arange(block_size, dtype=torch.int32, device=device)
        if need_indices:
            self._dflash_batch_indices = (
                torch.arange(max_batch_size, dtype=torch.int32, device=device)
                .view(-1, 1)
                .expand(-1, block_size)
                .contiguous()
            )

    def dflash_forward(
        self,
        noise_embedding: torch.Tensor,
        query_positions: torch.Tensor,
        num_ctx_per_req: torch.Tensor,
        ctx_k_cache: torch.Tensor,
        ctx_v_cache: torch.Tensor,
        ctx_cache_batch_idx: torch.Tensor,
        ctx_kv_cache: Optional[torch.Tensor] = None,
        ctx_page_table: Optional[torch.Tensor] = None,
        block_placement: Optional[DraftBlockPlacement] = None,
    ) -> torch.Tensor:
        """DFlash draft forward with cross-attention over a pooled K/V buffer.

        All shapes are fixed so the forward is CUDA-graph compatible.

        Args:
            noise_embedding: [B, block_size, target_hidden_size]
            query_positions: [B, block_size]
            num_ctx_per_req: [B] — per-batch context length in the pool
            ctx_k_cache: [pool_batch, L, max_ctx+block_size, nkv, hd]
            ctx_v_cache: [pool_batch, L, max_ctx+block_size, nkv, hd]
            ctx_cache_batch_idx: [B] — slot index into the pool per batch entry
            block_placement: where the block's own positions sit in the
                context pages, from the worker's paged single-latent
                preparation; a drafter that appends the block itself ignores it
        Returns:
            [B * block_size, hidden_size] when the folded LM head exists, else
            [B * block_size, target_hidden_size]
        """
        if self.input_adapter is not None:
            noise_embedding = self.input_adapter(
                noise_embedding.to(self.input_adapter.weight.dtype)
            )
        is_paged = self.dflash_attention_backend in ("TRTLLM", "FA4")
        kv_scales = self._kv_cache_scales
        if kv_scales is not None and self.dflash_attention_backend != "TRTLLM":
            raise RuntimeError("FP8 draft KV cache requires the TRTLLM attention backend")
        if is_paged:
            if ctx_kv_cache is None or ctx_page_table is None:
                raise RuntimeError(
                    f"DFlash {self.dflash_attention_backend} requires a paged "
                    "context cache and page table."
                )
            cache_dtype = noise_embedding.dtype if kv_scales is None else torch.float8_e4m3fn
            if any(cache.dtype != cache_dtype for cache in ctx_kv_cache):
                required_dtype = (
                    f"the draft activation dtype {cache_dtype}"
                    if kv_scales is None
                    else str(cache_dtype)
                )
                raise ValueError(
                    f"DFlash paged KV cache must use {required_dtype} on every layer "
                    f"(FP8 scales {'configured' if kv_scales is not None else 'unset'})."
                )
        elif self.dflash_attention_backend != "VANILLA":
            raise ValueError(
                "DFlash attention backend must be VANILLA, TRTLLM or FA4, got "
                f"{self.dflash_attention_backend!r}."
            )

        if self._fused_kv_weight is None:
            self._build_fused_kv_buffers()

        layer0 = self.model.layers[0]
        attn0 = layer0.self_attn
        q_size = attn0.q_size
        kv_size = attn0.kv_size
        head_dim = attn0.head_dim
        # Uniformity across layers is asserted in _build_fused_kv_buffers (above).
        num_heads_per_rank = attn0.num_heads
        num_kv_heads_per_rank = attn0.num_key_value_heads
        gqa_group_size = num_heads_per_rank // num_kv_heads_per_rank

        has_qk_norm = self._has_qk_norm
        is_bf16 = noise_embedding.dtype == torch.bfloat16
        use_fused_qk_norm_rope = self._use_fused_qk_norm_rope and is_bf16
        use_fused_rope = (
            _flashinfer_rope is not None and has_qk_norm and is_bf16 and not use_fused_qk_norm_rope
        )

        B = noise_embedding.shape[0]
        block_size = noise_embedding.shape[1]

        hidden_states = noise_embedding  # [B, block_size, hidden]
        owned_noise = self._dflash_owned_noise  # one call only
        self._dflash_owned_noise = None

        # Precompute RoPE cos/sin for the pure-PyTorch fallback path only.
        # The fused flashinfer path reads self._get_cos_sin_cache() inline.
        rope_dtype = hidden_states.dtype
        q_rope = (
            None if use_fused_rope else self._get_rope_cos_sin(query_positions, dtype=rope_dtype)
        )
        _rope = RotaryEmbedding.apply_rotary_pos_emb

        # cache_seqlens BEFORE the block's K/V are stored.
        paged = None
        fp8_append = None
        paged_indices = (
            self._dflash_fused_indices(
                num_ctx_per_req[:B],
                ctx_cache_batch_idx,
                query_positions,
                block_size,
                ctx_page_table.size(1),
                ctx_kv_cache[0].size(-2),
            )
            if is_paged and self._dflash_fused_indices is not None
            else None
        )
        if is_paged:
            max_batch_size = ctx_page_table.size(0)
            if self.dflash_attention_backend == "TRTLLM":
                self._prepare_dflash_trtllm_gen_buffers(
                    hidden_states.dtype,
                    hidden_states.device,
                    max_batch_size,
                    block_size,
                    num_heads_per_rank,
                    num_kv_heads_per_rank,
                    head_dim,
                )
            else:  # FA4 needs no workspace or counter buffers.
                self._prepare_dflash_index_buffers(hidden_states.device, max_batch_size, block_size)
            if paged_indices is None:
                paged_indices = dflash_paged_indices(
                    num_ctx_per_req[:B],
                    ctx_cache_batch_idx,
                    query_positions,
                    block_size,
                    ctx_page_table.size(1),
                    ctx_kv_cache[0].size(-2),
                    self._dflash_block_offsets,
                )
            (
                cache_seqlens_i32,
                cache_batch_idx_i32,
                seq_lens_after,
                kv_indptr,
                kv_last_page_len,
                append_positions,
                query_positions_flat_i32,
            ) = paged_indices
            rows = self._dflash_cache_rows if self._dflash_lean_glue else None
            if rows is not None:
                block_tables = ctx_page_table[rows[0] : rows[1]]
            else:
                block_tables = ctx_page_table.index_select(0, cache_batch_idx_i32.long())
            # Index the layer first: ctx_kv_cache is an [L, ...] tensor for the
            # private arena but a per-layer list when bound to the draft KV
            # cache manager's pool. page_size sits at -2 either way.
            page_size = ctx_kv_cache[0].size(-2)
            kv_indices = block_tables.flatten()
            paged = (block_tables, page_size, kv_indices, kv_indptr, kv_last_page_len)
            batch_indices = self._dflash_batch_indices
            append_batch_indices = batch_indices[:B].reshape(-1)
            if kv_scales is not None:
                # Where the paged append would put each block row: the row's page from its
                # block table, and the slot within that page.
                block_positions = append_positions.view(B, block_size).long()
                append_pages = (
                    block_tables.long()
                    .gather(1, torch.div(block_positions, page_size, rounding_mode="floor"))
                    .reshape(-1)
                )
                append_slots = append_positions.long() % page_size
                fp8_append = (append_pages, append_slots)
        else:  # VANILLA
            cache_seqlens_i32 = num_ctx_per_req[:B].to(torch.int32)
            cache_batch_idx_i32 = ctx_cache_batch_idx.to(torch.int32)
            seq_lens_after = cache_seqlens_i32 + block_size
            query_positions_flat_i32 = query_positions.reshape(-1).to(torch.int32)
            # Slot and column that each block K/V row occupies
            self._prepare_dflash_index_buffers(
                ctx_k_cache.device,
                ctx_k_cache.size(0),
                block_size,
                need_batch_indices=False,
            )
            append_batch_indices = (
                cache_batch_idx_i32.view(-1, 1).expand(-1, block_size).reshape(-1).long()
            )
            append_positions = (
                (cache_seqlens_i32.view(-1, 1) + self._dflash_block_offsets).reshape(-1).long()
            )

        residual = None
        has_block_conv = self.has_block_conv
        # Non-causal windowed layers share one key addressing per window size.
        window_gathers: dict[int, DFlashWindowGather] = {}
        fuse_ar_norm = self._dflash_fused_ar_norm and not has_block_conv
        # Fused AR + norm: the previous layer's down_proj, whose partial sum is still to be reduced into this layer's
        # input_layernorm (or the final norm).
        pending_ar = None

        for layer_idx, layer in enumerate(self.model.layers):
            attn_mod = layer.self_attn

            # Apply input_layernorm (flatten to 2D for norm, reshape back)
            hs_flat = hidden_states.reshape(-1, hidden_states.shape[-1])
            if residual is None:
                if owned_noise is not None and hidden_states is owned_noise:
                    residual = hidden_states
                    self._dflash_owned_noise_taken = True
                else:
                    residual = hidden_states.clone()
                hs_normed_flat = layer.input_layernorm(hs_flat)
            else:
                res_flat = residual.reshape(-1, residual.shape[-1])
                if pending_ar is not None:
                    hs_normed_flat, res_flat = _dflash_ar_residual_norm(
                        pending_ar,
                        hs_flat,
                        res_flat,
                        layer.input_layernorm,
                        self._dflash_fused_ar_norm_op,
                    )
                    pending_ar = None
                else:
                    hs_normed_flat, res_flat = layer.input_layernorm(hs_flat, res_flat)
                residual = res_flat.reshape(B, block_size, -1)

            # DFlash 2 wraps each sublayer in a block-local convolution; both
            # sides share one projection of the input, hence the coefficients
            # handed forward to finish().
            attn_conv_coefficients = None
            if has_block_conv:
                hs_normed_flat, attn_conv_coefficients = self.attention_convs[layer_idx].prepare(
                    hs_normed_flat, block_size
                )

            # QKV projection on normed query tokens (2D)
            qkv_query = attn_mod.qkv_proj(hs_normed_flat)  # [B*blk, qkv_size]

            # Whether the fused q / k norm + RoPE also wrote this layer's K / V pages (see below).
            kv_appended = False
            if use_fused_qk_norm_rope:
                # One kernel does q_norm + k_norm + RoPE in-place on qkv.
                # Only safe when the drafter's rope params don't use YaRN /
                # long-rope / partial-rotary — otherwise fall back to the
                # shared-cache path below.
                attn_mod.apply_qk_norm_rope(qkv_query, query_positions_flat_i32)
                q_all_2d = qkv_query[:, :q_size]
                k_noise_2d = qkv_query[:, q_size : q_size + kv_size]
                v_noise_2d = qkv_query[:, q_size + kv_size :]
                Q_bshd = q_all_2d.reshape(B, block_size, num_heads_per_rank, head_dim)
                k_noise_bshd = k_noise_2d.reshape(B, block_size, num_kv_heads_per_rank, head_dim)
                v_noise_bshd = v_noise_2d.reshape(B, block_size, num_kv_heads_per_rank, head_dim)
            elif use_fused_rope:
                fused_qk = None
                if (
                    self._dflash_fused_qk_norm_rope_append is not None
                    and paged is not None
                    and kv_scales is None
                    and self.dflash_attention_backend == "TRTLLM"
                ):
                    _, _, kv_indices, kv_indptr, _ = paged
                    fused_qk = self._dflash_fused_qk_norm_rope_append(
                        qkv_query,
                        q_size,
                        kv_size,
                        head_dim,
                        attn_mod.q_norm,
                        attn_mod.k_norm,
                        query_positions_flat_i32,
                        self._get_cos_sin_cache(),
                        self._is_neox,
                        ctx_kv_cache[layer_idx],
                        append_batch_indices,
                        append_positions,
                        kv_indices,
                        kv_indptr,
                    )
                kv_appended = fused_qk is not None
                if fused_qk is None and self._dflash_fused_qk_norm_rope is not None:
                    fused_qk = self._dflash_fused_qk_norm_rope(
                        qkv_query,
                        q_size,
                        kv_size,
                        head_dim,
                        attn_mod.q_norm,
                        attn_mod.k_norm,
                        query_positions_flat_i32,
                        self._get_cos_sin_cache(),
                        self._is_neox,
                    )
                if fused_qk is not None:
                    q, k = fused_qk
                else:
                    q, k = dflash_qk_norm_rope(
                        qkv_query,
                        q_size,
                        kv_size,
                        head_dim,
                        attn_mod.q_norm,
                        attn_mod.k_norm,
                        query_positions_flat_i32,
                        self._get_cos_sin_cache(),
                        self._is_neox,
                    )
                Q_bshd = q.view(B, block_size, num_heads_per_rank, head_dim)
                k_noise_bshd = k.view(B, block_size, num_kv_heads_per_rank, head_dim)
                v_noise_bshd = qkv_query[:, q_size + kv_size :].reshape(
                    B, block_size, num_kv_heads_per_rank, head_dim
                )
            else:
                qkv_query_3d = qkv_query.reshape(B, block_size, -1)
                q_all = qkv_query_3d[..., :q_size]
                k_noise_all = qkv_query_3d[..., q_size : q_size + kv_size]
                v_noise_all = qkv_query_3d[..., q_size + kv_size :]
                if has_qk_norm:
                    q_for_rope = attn_mod.q_norm(q_all.reshape(-1, head_dim)).reshape(
                        B, block_size, q_size
                    )
                    k_noise_for_rope = attn_mod.k_norm(k_noise_all.reshape(-1, head_dim)).reshape(
                        B, block_size, kv_size
                    )
                else:
                    q_for_rope = q_all
                    k_noise_for_rope = k_noise_all
                assert q_rope is not None
                q_rope_cos, q_rope_sin = q_rope
                Q = _rope(
                    q_for_rope.reshape(B, block_size, num_heads_per_rank, head_dim).transpose(1, 2),
                    q_rope_cos,
                    q_rope_sin,
                    unsqueeze_dim=1,
                    is_neox=self._is_neox,
                )
                k_noise_rope = _rope(
                    k_noise_for_rope.reshape(
                        B, block_size, num_kv_heads_per_rank, head_dim
                    ).transpose(1, 2),
                    q_rope_cos,
                    q_rope_sin,
                    unsqueeze_dim=1,
                    is_neox=self._is_neox,
                )
                Q_bshd = Q.transpose(1, 2)
                k_noise_bshd = k_noise_rope.transpose(1, 2)
                v_noise_bshd = v_noise_all.reshape(B, block_size, num_kv_heads_per_rank, head_dim)

            # Per-layer view into the pooled ctx cache.
            causal, window_size = self._resolve_block_attention(layer_idx)
            if self.dflash_attention_backend == "TRTLLM":
                assert paged is not None
                block_tables, page_size, kv_indices, kv_indptr, kv_last_page_len = paged
                trtllm_gen_ops = self._dflash_trtllm_gen_ops
                assert trtllm_gen_ops is not None
                layer_cache = ctx_kv_cache[layer_idx]
                kv_scale = None if kv_scales is None else kv_scales[layer_idx]
                if kv_scale is None and not kv_appended:
                    v_rows = v_noise_bshd.reshape(-1, num_kv_heads_per_rank, head_dim)
                    trtllm_gen_ops.append_paged_kv_cache(
                        append_key=k_noise_bshd.reshape(
                            -1, num_kv_heads_per_rank, head_dim
                        ).contiguous(),
                        append_value=v_rows if self._dflash_lean_glue else v_rows.contiguous(),
                        batch_indices=append_batch_indices,
                        positions=append_positions,
                        paged_kv_cache=layer_cache,
                        kv_indices=kv_indices,
                        kv_indptr=kv_indptr,
                        kv_last_page_len=kv_last_page_len,
                        kv_layout="HND",
                    )
                elif kv_scale is not None:
                    # FP8 pool: the block's K/V are quantized with the layer's scale and
                    # stored at the same pages and slots the paged append would use.
                    assert fp8_append is not None
                    append_pages, append_slots = fp8_append
                    dflash_store_fp8_kv(
                        layer_cache,
                        append_pages,
                        append_slots,
                        k_noise_bshd.reshape(-1, num_kv_heads_per_rank, head_dim),
                        v_noise_bshd.reshape(-1, num_kv_heads_per_rank, head_dim),
                        kv_scale,
                    )
                out = torch.empty_like(Q_bshd)
                q_flat = Q_bshd.reshape(-1, num_heads_per_rank, head_dim)
                out_flat = out.reshape(-1, num_heads_per_rank, head_dim)
                window_left = window_size[0]
                if kv_scale is not None:
                    if causal or window_left < 0 or window_left != window_size[1]:
                        raise RuntimeError(
                            "FP8 draft KV reads require a symmetric non-causal window"
                        )
                    # Preserve scale-aware reads: the native BF16 lowerings below
                    # do not apply the checkpoint's per-layer FP8 KV scale.
                    gather = window_gathers.get(window_left)
                    if gather is None:
                        gather = dflash_window_gather(
                            block_tables, cache_seqlens_i32, block_size, window_left + 1, page_size
                        )
                        window_gathers[window_left] = gather
                    out = dflash_windowed_block_attention(
                        Q_bshd, layer_cache, gather, head_dim**-0.5, kv_scale=kv_scale
                    )
                elif causal or window_left >= 0:
                    dflash_trtllm_windowed_block_attention(
                        trtllm_gen_ops,
                        q_flat.view_as(Q_bshd),
                        k_noise_bshd,
                        v_noise_bshd,
                        layer_cache,
                        block_tables,
                        seq_lens_after,
                        self._decode_max_seq_len(
                            block_tables.size(1) * page_size, window_left, block_size, page_size, B
                        ),
                        causal,
                        window_size,
                        self._dflash_trtllm_gen_workspace,
                        self._dflash_trtllm_gen_counters,
                        out_flat,
                        enable_pdl=self._dflash_attn_pdl,
                        merge_future_op=self._dflash_merge_future_op,
                    )
                else:
                    dflash_trtllm_folded_block_attention(
                        trtllm_gen_ops,
                        q_flat.view(B, block_size, num_heads_per_rank, head_dim),
                        layer_cache,
                        block_tables,
                        seq_lens_after,
                        block_tables.size(1) * page_size,
                        self._dflash_trtllm_gen_workspace,
                        self._dflash_trtllm_gen_counters,
                        out_flat,
                        enable_pdl=self._dflash_attn_pdl,
                    )
            elif self.dflash_attention_backend == "FA4":
                assert paged is not None
                block_tables, page_size, kv_indices, kv_indptr, kv_last_page_len = paged
                layer_cache = ctx_kv_cache[layer_idx]
                v_rows = v_noise_bshd.reshape(-1, num_kv_heads_per_rank, head_dim)
                self._dflash_paged_append(
                    append_key=k_noise_bshd.reshape(
                        -1, num_kv_heads_per_rank, head_dim
                    ).contiguous(),
                    append_value=v_rows if self._dflash_lean_glue else v_rows.contiguous(),
                    batch_indices=append_batch_indices,
                    positions=append_positions,
                    paged_kv_cache=layer_cache,
                    kv_indices=kv_indices,
                    kv_indptr=kv_indptr,
                    kv_last_page_len=kv_last_page_len,
                    kv_layout="HND",
                )
                # FA4 wants NHD pages, [pages, page_size, nkv, hd]. Pool is
                # HND so transpose: stride(-1) == 1, so no copy is materialized.
                k_pages = layer_cache[:, 0].transpose(1, 2)
                v_pages = layer_cache[:, 1].transpose(1, 2)
                window_left, window_right = window_size
                # pack_gqa=None lets FA4 enable packing itself whenever
                # q_heads > kv_heads, including on windowed layers.
                out, *_ = self._dflash_fa4_fwd(
                    Q_bshd,
                    k_pages,
                    v_pages,
                    seqused_k=seq_lens_after,
                    page_table=block_tables,
                    softmax_scale=head_dim**-0.5,
                    causal=causal,
                    window_size_left=None if window_left < 0 else window_left,
                    window_size_right=None if window_right < 0 else window_right,
                    num_splits=1,  # SM90 has no SplitKV kernel
                    pack_gqa=None,
                    return_lse=False,
                )
            else:  # VANILLA, validated before entering the layer loop.
                # Store this layer's block K/V, then attend read-only.
                kv_row_shape = (-1, num_kv_heads_per_rank, head_dim)
                ctx_k_cache[append_batch_indices, layer_idx, append_positions] = (
                    k_noise_bshd.reshape(kv_row_shape)
                )
                ctx_v_cache[append_batch_indices, layer_idx, append_positions] = (
                    v_noise_bshd.reshape(kv_row_shape)
                )
                layer_k_cache = ctx_k_cache[:, layer_idx]
                layer_v_cache = ctx_v_cache[:, layer_idx]

                # Pack gqa_group_size query heads sharing a KV head into the
                # row dimension: [B, blk, h_q, d] -> [B, group*blk, h_kv, d].
                # Each CTA owns a whole query-head group and streams KV head's context once
                # instead of gqa_group_size CTAs each re-reading it.
                # Exact only while every row of the block attends to the same
                # key set, i.e. non-causal, unwindowed layers. Causal or
                # windowed layers mask by row, so they stay unpacked.
                pack_gqa = gqa_group_size > 1 and not causal and window_size == (-1, -1)
                if pack_gqa:
                    q_grouped = Q_bshd.reshape(
                        B, block_size, num_kv_heads_per_rank, gqa_group_size, head_dim
                    )
                    q_packed = q_grouped.permute(0, 3, 1, 2, 4)
                    q_in = q_packed.reshape(
                        B, gqa_group_size * block_size, num_kv_heads_per_rank, head_dim
                    )
                else:
                    q_in = Q_bshd
                out = self._dflash_flash_attention(
                    q=q_in,
                    k_cache=layer_k_cache,
                    v_cache=layer_v_cache,
                    cache_seqlens=seq_lens_after,
                    cache_batch_idx=cache_batch_idx_i32,
                    causal=causal,
                    window_size=window_size,
                )
                if pack_gqa:
                    # Undo the packing: [B, group*blk, h_kv, d] -> [B, blk, h_q, d].
                    out = out.view(
                        B, gqa_group_size, block_size, num_kv_heads_per_rank, head_dim
                    ).permute(0, 2, 3, 1, 4)

            attn_output = out.reshape(B * block_size, q_size)

            # Per-drafter post-attention gate (no-op for generic DFlash; Laguna
            # applies per-head softplus g_proj gating). gate input is the
            # input_layernorm output (the attention input).
            attn_output = self._post_attention_gate(
                attn_output, hs_normed_flat, attn_mod, num_heads_per_rank, head_dim
            )

            if fuse_ar_norm:
                # The all-reduce runs fused with the post-attention add + RMSNorm below.
                hidden_out = attn_mod.o_proj(attn_output, all_reduce_params=_NO_ALLREDUCE)
            else:
                # o_proj (flat 2D, handles all-reduce internally)
                hidden_out = attn_mod.o_proj(attn_output)
            if has_block_conv:
                hidden_out = self.attention_convs[layer_idx].finish(
                    hidden_out, attn_conv_coefficients, block_size
                )

            # Post-attention layernorm + MLP (flat 2D)
            res_flat = residual.reshape(-1, residual.shape[-1])
            if fuse_ar_norm:
                hidden_out, res_flat = _dflash_ar_residual_norm(
                    attn_mod.o_proj,
                    hidden_out,
                    res_flat,
                    layer.post_attention_layernorm,
                    self._dflash_fused_ar_norm_op,
                )
            else:
                hidden_out, res_flat = layer.post_attention_layernorm(hidden_out, res_flat)
            mlp_conv_coefficients = None
            if has_block_conv:
                hidden_out, mlp_conv_coefficients = self.mlp_convs[layer_idx].prepare(
                    hidden_out, block_size
                )
            if fuse_ar_norm:
                # down_proj's partial sum is reduced into the next norm (next layer or the final norm).
                hidden_out = layer.mlp(hidden_out, final_all_reduce_params=_NO_ALLREDUCE)
                pending_ar = layer.mlp.down_proj
            else:
                hidden_out = layer.mlp(hidden_out)
            if has_block_conv:
                hidden_out = self.mlp_convs[layer_idx].finish(
                    hidden_out, mlp_conv_coefficients, block_size
                )

            hidden_states = hidden_out.reshape(B, block_size, -1)
            residual = res_flat.reshape(B, block_size, -1)

        # Final norm
        if pending_ar is not None:
            hidden_states_out, _ = _dflash_ar_residual_norm(
                pending_ar,
                hidden_states.reshape(-1, hidden_states.shape[-1]),
                residual.reshape(-1, residual.shape[-1]),
                self.model.norm,
                self._dflash_fused_ar_norm_op,
            )
        else:
            hidden_states_out, _ = self.model.norm(
                hidden_states.reshape(-1, hidden_states.shape[-1]),
                residual.reshape(-1, residual.shape[-1]),
            )
        # The folded LM head reads the draft's output at hidden_size.
        if self.output_adapter is not None and self._folded_lm_head is None:
            hidden_states_out = self.output_adapter(hidden_states_out)
        return hidden_states_out

    def forward(
        self,
        attn_metadata,
        input_ids: torch.LongTensor = None,
        position_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        return_context_logits: bool = False,
        spec_metadata=None,
        hidden_states: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the draft model and return (hidden_states, hidden_states) for the
        speculative-decoding contract."""
        hidden_states_out = self.model(
            input_ids=input_ids,
            attn_metadata=attn_metadata,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            spec_metadata=spec_metadata,
            **kwargs,
        )

        return hidden_states_out, hidden_states_out


class DFlashLagunaForCausalLM(DFlashForCausalLM):
    """Laguna DFlash drafter.

    The generic block decode lives in DFlashForCausalLM; this subclass supplies
    the Laguna draft-layer specifics: per-head g_proj softplus gating and the
    per-aux fc_norm applied to captured target features before fc.
    """

    @staticmethod
    def _normalize_config(config: PretrainedConfig) -> None:
        """Fill TRT-LLM Laguna defaults missing from dense DFlash drafts."""
        if getattr(config, "num_experts", None) is None:
            config.num_experts = 0
        if getattr(config, "mlp_layer_types", None) is None:
            config.mlp_layer_types = ["dense"] * config.num_hidden_layers
        if getattr(config, "block_size", None) is None:
            dflash_config = getattr(config, "dflash_config", None) or {}
            if isinstance(dflash_config, dict):
                config.block_size = dflash_config.get("block_size", None)

    def __init__(self, draft_config, *, dflash_attention_backend: str = "AUTO"):
        """Pin the Laguna draft-layer class and enable Laguna-specific behaviors
        (context input_layernorm, causal sliding blocks); reject non-per-head
        gating."""
        # The checkpoint labels itself with the vLLM name (model_type "llama");
        # remap to the Laguna architecture so TRT-LLM builds the Laguna layers.
        draft_config.pretrained_config.architectures = ["LagunaForCausalLM"]
        self._normalize_config(draft_config.pretrained_config)
        super().__init__(
            draft_config,
            dflash_attention_backend=dflash_attention_backend,
        )
        self._context_input_layernorm = True
        self._sliding_layers_causal = True
        gating = getattr(self.config, "gating", True)
        if gating not in (True, "per-head"):
            raise NotImplementedError(
                f"Laguna DFlash drafter supports per-head gating only, got gating={gating!r}"
            )

    def load_weights(self, weights, weight_mapper=None, **kwargs):
        """Build the per-aux ``fc_norm`` from the drafter's ``aux_hidden_norms.*``
        weights, then defer the remaining weights to the base loader."""
        aux_keys = sorted(
            (k for k in weights if k.startswith("aux_hidden_norms.")),
            key=lambda k: int(k.split(".")[1]),
        )
        if not aux_keys:
            raise ValueError("Laguna DFlash checkpoint is missing aux_hidden_norms.* weights")
        weights = dict(weights)
        eps = getattr(self.config, "rms_norm_eps", 1e-6)
        norms = []
        for k in aux_keys:
            w = weights.pop(k)
            norm = nn.RMSNorm(
                w.shape[0], eps=eps, device="cuda", elementwise_affine=True, dtype=w.dtype
            )
            norm.weight.data.copy_(w)
            norms.append(norm)
        self.fc_norm = nn.ModuleList(norms)
        super().load_weights(weights, weight_mapper=weight_mapper, **kwargs)

    def project_target_hidden(self, hidden_states):
        """Project captured target features to the draft width: apply the per-aux
        ``fc_norm`` to each hidden chunk, then ``fc`` + ``hidden_norm``."""
        hidden_states = hidden_states.to(self.fc.weight.dtype)
        fc_norm = getattr(self, "fc_norm", None)
        if fc_norm is not None:
            chunks = hidden_states.chunk(len(fc_norm), dim=-1)
            hidden_states = torch.cat([norm(chunk) for norm, chunk in zip(fc_norm, chunks)], dim=-1)
        return self._project_features(hidden_states)

    def _post_attention_gate(self, attn_output, gate_input, attn_mod, num_heads, head_dim):
        """Apply Laguna's per-head softplus output gate (``g_proj``) to the
        attention output; a no-op when the layer has no ``g_proj``."""
        g_proj = getattr(attn_mod, "g_proj", None)
        if g_proj is None:
            return attn_output
        gate = F.softplus(g_proj(gate_input).float()).to(attn_output.dtype)
        return (attn_output.unflatten(-1, (num_heads, head_dim)) * gate.unsqueeze(-1)).flatten(-2)


# Published DSpark drafters spell the head switches four different ways, and a
# reader that knows only one of them degrades silently: the heads are skipped,
# their weights are dropped, and nothing raises. Resolution order matches
# ``TorchLlmArgs.validate_speculative_config`` so the model and the user-visible
# spec_config can never disagree about whether a head is on.
_DSPARK_HEAD_KEY_ALIASES = {
    # RadixArk/Kimi-K3-DSpark ships ``enable_confidence_head`` top-level.
    "use_confidence_head": ("use_confidence_head", "enable_confidence_head"),
}


def resolve_dspark_head_config(pretrained_config, key):
    """Resolve one DSpark head switch across every spelling in the wild.

    Looks in ``dspark_config``, then ``dflash_config``, then the top level as
    ``dspark_<key>`` and as ``<key>``, for each accepted alias of ``key``.
    Returns ``None`` when the drafter declares the switch nowhere.
    """
    dspark_cfg = getattr(pretrained_config, "dspark_config", None) or {}
    dflash_cfg = getattr(pretrained_config, "dflash_config", None) or {}
    for name in _DSPARK_HEAD_KEY_ALIASES.get(key, (key,)):
        for value in (
            dspark_cfg.get(name),
            dflash_cfg.get(name),
            getattr(pretrained_config, f"dspark_{name}", None),
            getattr(pretrained_config, name, None),
        ):
            if value is not None:
                return value
    return None


def declares_dspark_heads(pretrained_config) -> bool:
    """True when a drafter config asks for the DSpark head set.

    Resolved here rather than in the DSpark module: this module must not import
    the DSpark drafters, or the ``modeling_dspark -> modeling_dflash``
    inheritance edge would become a cycle.
    """
    return bool(
        str(resolve_dspark_head_config(pretrained_config, "projector_type") or "").lower()
        == "dspark"
        or resolve_dspark_head_config(pretrained_config, "shift_label")
        or resolve_dspark_head_config(pretrained_config, "use_confidence_head")
        or int(resolve_dspark_head_config(pretrained_config, "markov_rank") or 0) > 0
    )


@register_draft_model(SpeculativeDecodingMode.DFLASH)
def _build_dflash_draft(model_config, draft_config, lm_head, model):
    """Build the DFlash drafter.

    Selects the Laguna variant by detecting its architecture in the draft
    checkpoint's own config. A drafter that declares the DSpark heads is
    rejected rather than silently served without them: DFlash no longer
    implements the Markov / confidence / shift_label semantics, so building one
    here would degrade the drafter with no error and show up only as a lower
    acceptance rate.
    """
    if declares_dspark_heads(draft_config.pretrained_config):
        raise ValueError(
            "This drafter checkpoint declares the DSpark head set "
            "(dflash_config with any of projector_type='dspark', shift_label, "
            "use_confidence_head, markov_rank > 0), which decoding_type "
            "'DFlash' does not implement. Set speculative_config.decoding_type "
            "to 'DSpark' to run it."
        )
    # The drafter reads the target's hidden states and token embeddings, so its
    # target width must be the target's. A multimodal target keeps hidden_size
    # in its text config. The check needs the target's config, which some
    # callers do not pass.
    target_config = getattr(model_config, "pretrained_config", None)
    if hasattr(target_config, "get_text_config"):
        target_config = target_config.get_text_config()
    model_hidden_size = getattr(target_config, "hidden_size", None)
    target_hidden_size = getattr(draft_config.pretrained_config, "target_hidden_size", None)
    if model_hidden_size is not None:
        if target_hidden_size is not None and target_hidden_size != model_hidden_size:
            raise ValueError(
                f"The DFlash drafter was trained for target_hidden_size={target_hidden_size}, "
                f"but the target model's hidden_size is {model_hidden_size}."
            )
        draft_hidden_size = draft_config.pretrained_config.hidden_size
        if target_hidden_size is None and draft_hidden_size != model_hidden_size:
            raise ValueError(
                f"The DFlash drafter's hidden_size={draft_hidden_size} differs from the "
                f"target model's hidden_size={model_hidden_size}, and its config has no "
                "target_hidden_size. A drafter of another width must set target_hidden_size and ship "
                "input_adapter and output_adapter weights."
            )
    draft_arches = getattr(draft_config.pretrained_config, "architectures", None) or []
    dflash_attention_backend = model_config.spec_config.attention_backend
    if declares_lilicorr(draft_config.pretrained_config):
        if any("Laguna" in arch for arch in draft_arches):
            raise NotImplementedError(
                "LiLiCorr currently requires the generic GQA DFlash backbone; "
                "Laguna's draft-layer specialization is not supported."
            )
        from .modeling_lilicorr import LiLiCorrForCausalLM

        return LiLiCorrForCausalLM(draft_config, dflash_attention_backend=dflash_attention_backend)
    if any("Laguna" in arch for arch in draft_arches):
        return DFlashLagunaForCausalLM(
            draft_config,
            dflash_attention_backend=dflash_attention_backend,
        )
    return DFlashForCausalLM(
        draft_config,
        dflash_attention_backend=dflash_attention_backend,
    )

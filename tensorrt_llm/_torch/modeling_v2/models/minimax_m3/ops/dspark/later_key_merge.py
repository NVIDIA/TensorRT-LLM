# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The windowed DSpark block decode's later-key merge in one launch.

A non-causal sliding-window drafter layer runs the trtllm-gen causal decode with its base-2 log-sum-exp and then adds,
for each block query `j`, the block keys `j < k <= j + window_right`. This merge is the sigmoid form:

  logit[k]   = (q . key_k) * scale            for the later keys k (else -inf), q . key summed in fp32
  m          = max_k logit[k]  (0 when no key is later),  s = sum_k exp(logit[k] - m)  (1 when none)
  w          = sigmoid(m + log(s) - lse_log2 * ln 2)  (0 when no key is later)
  out        = out * (1 - w) + sum_k (w / s) * exp(logit[k] - m) * value_k

`reference` below is that expression in PyTorch; inductor compiles it (deterministic mode) to three Triton kernels
whose q . key reduction is one chunk of the 128 columns at eight heads per program and four warps. `_merge_kernel`
evaluates the same fp32 expression graph in the same order with the same reduction layout and the same libdevice
`exp` / `log`, so its output is bit for bit the compiled reference on sm_103. It differs from
`modeling_dflash.dflash_merge_future_block_attention` (logaddexp form) in the last bits; the unit test holds it within
a bound of that stock merge.

Taken for bf16 [B, blk, Hq, 128] queries whose query group per KV head is the eight heads a program covers (the
compiled reference's layout is matched at that group only), with bf16 or FP8 (E4M3) block keys / values. FP8 keys /
values are widened to fp32 as loaded, so the merge of FP8 operands is bit for bit the merge of their (exact) bf16
widening. Anything else is left to the caller's merge.
`pdl` (per call) launches it as a programmatic dependent of the attention: it reads and writes nothing before that
grid completes and releases its own dependents at once.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch._inductor.runtime.triton_helpers import libdevice
from torch._inductor.runtime.triton_helpers import math as tl_math

from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber

HEAD_DIM = 128
# The compiled reference's reduction layout on sm_103: heads per program, warps.
HEADS_PER_PROGRAM = 8
NUM_WARPS = 4
# The block key / value dtypes the kernel widens on load.
_KV_DTYPES = (torch.bfloat16, torch.float8_e4m3fn)


@triton.jit
def _later_logit(
    q_ptr,
    q_rows,
    k_ptr,
    key_offset,
    row_valid,
    j,
    k: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SCALE: tl.constexpr,
    WINDOW_RIGHT: tl.constexpr,
):
    # The masked select keeps each product rounded on its own before the one-chunk sum, as the compiled reduction does.
    cols = tl.arange(0, HEAD_DIM)[None, :]
    q = tl.load(q_ptr + (cols + HEAD_DIM * q_rows), row_valid, other=0.0).to(tl.float32)
    key = tl.load(k_ptr + (key_offset + cols) + 0 * q_rows, row_valid, other=0.0).to(tl.float32)
    logit = tl.sum(tl.where(row_valid, q * key, 0), 1)
    distance = k - j
    later = distance > 0
    if WINDOW_RIGHT >= 0:
        later = later & (distance <= WINDOW_RIGHT)
    scaled = logit * tl.full([1], SCALE, tl.float32)
    return tl.where(later == 0, tl.full([1], float("-inf"), tl.float32), scaled)


@triton.jit
def _merge_kernel(
    out_ptr,
    lse_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    num_rows,
    v_stride_b,
    v_stride_t,
    v_stride_h,
    BLK: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEADS: tl.constexpr,
    SCALE: tl.constexpr,
    WINDOW_RIGHT: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    if USE_PDL:
        # Nothing is read or written before the predecessor grid (the attention, its LSE) completes.
        gdc_wait_with_memory_clobber()
        tl.extra.cuda.gdc_launch_dependents()
    NUM_HEADS: tl.constexpr = NUM_KV_HEADS * GROUP
    HEAD_TILES: tl.constexpr = NUM_HEADS // HEADS
    pid = tl.program_id(0)
    token = pid // HEAD_TILES
    h0 = (pid % HEAD_TILES) * HEADS
    b = token // BLK
    j = token % BLK
    kvh = h0 // GROUP

    heads = token * NUM_HEADS + h0 + tl.arange(0, HEADS)
    q_rows = heads[:, None]
    row_valid = q_rows < num_rows
    key_base = (b * BLK * NUM_KV_HEADS + kvh) * HEAD_DIM
    key_stride: tl.constexpr = NUM_KV_HEADS * HEAD_DIM

    max_logit = _later_logit(
        q_ptr, q_rows, k_ptr, key_base, row_valid, j, 0, HEAD_DIM, SCALE, WINDOW_RIGHT
    )
    for k in tl.static_range(1, BLK):
        logit = _later_logit(
            q_ptr,
            q_rows,
            k_ptr,
            key_base + k * key_stride,
            row_valid,
            j,
            k,
            HEAD_DIM,
            SCALE,
            WINDOW_RIGHT,
        )
        max_logit = tl.maximum(max_logit, logit, tl.PropagateNan.ALL)
    finite = (max_logit == max_logit) & (
        tl_math.abs(max_logit) != tl.full([1], float("inf"), tl.float32)
    )
    zero = tl.full([1], 0.0, tl.float32)
    one = tl.full([1], 1.0, tl.float32)
    max_logit = tl.where(finite, max_logit, zero)

    first = _later_logit(
        q_ptr, q_rows, k_ptr, key_base, row_valid, j, 0, HEAD_DIM, SCALE, WINDOW_RIGHT
    )
    sum_exp = libdevice.exp(first - max_logit)
    for k in tl.static_range(1, BLK):
        logit = _later_logit(
            q_ptr,
            q_rows,
            k_ptr,
            key_base + k * key_stride,
            row_valid,
            j,
            k,
            HEAD_DIM,
            SCALE,
            WINDOW_RIGHT,
        )
        sum_exp = sum_exp + libdevice.exp(logit - max_logit)
    has_later = sum_exp > zero
    sum_safe = tl.where(has_later, sum_exp, one)
    lse = tl.load(lse_ptr + heads, heads < num_rows)
    sig_arg = (max_logit + tl_math.log(sum_safe)) - lse * tl.full(
        [1], 0.6931471805599453, tl.float32
    )
    weight = tl.where(has_later, tl.sigmoid(sig_arg), zero)
    prob_scale = weight / sum_safe

    cols = tl.arange(0, HEAD_DIM)[None, :]
    out_ptrs = out_ptr + (cols + HEAD_DIM * q_rows)
    value_base = v_ptr + (cols + b * v_stride_b + kvh * v_stride_h)
    merged = tl.load(out_ptrs).to(tl.float32) * (one - weight)[:, None]
    for k in tl.static_range(BLK):
        logit = _later_logit(
            q_ptr,
            q_rows,
            k_ptr,
            key_base + k * key_stride,
            row_valid,
            j,
            k,
            HEAD_DIM,
            SCALE,
            WINDOW_RIGHT,
        )
        coef = prob_scale * libdevice.exp(logit - max_logit)
        merged = merged + coef[:, None] * tl.load(value_base + k * v_stride_t).to(tl.float32)
    tl.store(out_ptrs, merged)


def supported(out, lse_log2, query, block_key, block_value) -> bool:
    """Whether the operands are in the layout `_merge_kernel` reads (shapes, dtypes and strides only)."""
    if query.dim() != 4 or block_key.dim() != 4 or block_value.dim() != 4:
        return False
    B, blk, num_heads, head_dim = query.shape
    num_kv_heads = block_key.shape[2]
    kv_dtype = block_key.dtype
    return (
        num_kv_heads > 0
        and query.is_cuda
        and all(t.device == query.device for t in (out, lse_log2, block_key, block_value))
        and num_heads % num_kv_heads == 0
        and num_heads // num_kv_heads == HEADS_PER_PROGRAM
        and head_dim == HEAD_DIM
        and query.dtype == torch.bfloat16
        and kv_dtype in _KV_DTYPES
        and block_value.dtype == kv_dtype
        and out.dtype == torch.bfloat16
        and tuple(block_key.shape) == (B, blk, num_kv_heads, head_dim)
        and tuple(block_value.shape) == (B, blk, num_kv_heads, head_dim)
        and tuple(out.shape) == (B * blk, num_heads, head_dim)
        and query.is_contiguous()
        and block_key.is_contiguous()
        and out.is_contiguous()
        and block_value.stride(3) == 1
        and B * blk > 0
        and lse_log2.dtype == torch.float32
        and lse_log2.numel() == B * blk * num_heads
        and lse_log2.is_contiguous()
    )


def merge_later_keys_(
    out: torch.Tensor,
    lse_log2: torch.Tensor,
    query: torch.Tensor,
    block_key: torch.Tensor,
    block_value: torch.Tensor,
    scale: float,
    window_right: int,
    pdl: bool,
) -> bool:
    """The merge in place in `out` [B * blk, Hq, D] given the causal decode's base-2 log-sum-exp `lse_log2`
    [B * blk, Hq] (fp32), the block queries [B, blk, Hq, D] and the block K / V [B, blk, Hkv, D] (bf16 or FP8), as one
    launch, a programmatic dependent launch when `pdl`; False (nothing written) for operands outside `supported`.
    With `pdl` bound, the signature of `DFlashForCausalLM._dflash_merge_future_op`."""
    if not supported(out, lse_log2, query, block_key, block_value):
        return False
    B, blk, num_heads, head_dim = query.shape
    num_kv_heads = block_key.shape[2]
    _merge_kernel[(B * blk * (num_heads // HEADS_PER_PROGRAM),)](
        out,
        lse_log2,
        query,
        block_key,
        block_value,
        B * blk * num_heads,
        block_value.stride(0),
        block_value.stride(1),
        block_value.stride(2),
        BLK=blk,
        NUM_KV_HEADS=num_kv_heads,
        GROUP=num_heads // num_kv_heads,
        HEAD_DIM=head_dim,
        HEADS=HEADS_PER_PROGRAM,
        SCALE=float(scale),
        WINDOW_RIGHT=int(window_right),
        USE_PDL=bool(pdl),
        num_warps=NUM_WARPS,
        num_stages=1,
        launch_pdl=bool(pdl),
    )
    return True


def reference(
    out: torch.Tensor,
    lse_log2: torch.Tensor,
    query: torch.Tensor,
    block_key: torch.Tensor,
    block_value: torch.Tensor,
    scale: float,
    window_right: int,
) -> None:
    """The merge as PyTorch ops, in place in `out` (compiled with `torch.compile(options={"deterministic": True})`
    it is the bitwise reference of `merge_later_keys_`). The softmax over the few block keys is unrolled."""
    B, blk, num_heads, head_dim = query.shape
    num_kv_heads = block_key.shape[2]
    group = num_heads // num_kv_heads
    q = query.float().reshape(B, blk, num_kv_heads, group, 1, head_dim)
    keys = block_key.float().permute(0, 2, 1, 3)[:, None, :, None]  # [B, 1, Hkv, 1, blk, D]
    logits = (q * keys).sum(-1) * scale  # [B, query j, Hkv, g, key k]
    offsets = torch.arange(blk, device=query.device)
    distance = offsets.view(1, -1) - offsets.view(-1, 1)  # [j, k] = k - j
    later = distance > 0
    if window_right >= 0:
        later &= distance <= window_right
    later_logits = [
        logits[..., k].masked_fill(~later[:, k].view(1, blk, 1, 1), float("-inf"))
        for k in range(blk)
    ]
    max_logit = later_logits[0]
    for logit in later_logits[1:]:
        max_logit = torch.maximum(max_logit, logit)
    max_logit = torch.where(torch.isfinite(max_logit), max_logit, 0.0)
    exp_logits = [torch.exp(logit - max_logit) for logit in later_logits]
    sum_exp = exp_logits[0]
    for exp_logit in exp_logits[1:]:
        sum_exp = sum_exp + exp_logit
    has_later = sum_exp > 0
    sum_exp = torch.where(has_later, sum_exp, 1.0)
    lse_causal = lse_log2.float().reshape(B, blk, num_kv_heads, group) * math.log(2.0)
    weight = torch.where(has_later, torch.sigmoid(max_logit + torch.log(sum_exp) - lse_causal), 0.0)
    merged = out.float().reshape(B, blk, num_kv_heads, group, head_dim) * (1 - weight)[..., None]
    value = block_value.float()
    prob_scale = weight / sum_exp
    for k in range(blk):
        merged = merged + (prob_scale * exp_logits[k])[..., None] * value[:, k, None, :, None]
    out.copy_(merged.reshape(B * blk, num_heads, head_dim))

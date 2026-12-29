# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSpark drafter block's windowed attention as one split-KV decode launch and one combine launch.

The stock block decode (`DFlashForCausalLM.dflash_forward`, TRTLLM backend) runs the TRTLLM-Gen decode over the
left window (causal), returns its log-sum-exp, and merges each row's later block keys in more kernels. Here every row's
key set is attended in one pass, split over the window's keys:

* row `j` of request `b` sits at cache index `q = S_b + j` (`S_b` the request's cached length before the
  block's append) and attends cache indices `max(0, q - window_left) <= t <= hi_j`, where `hi_j` is `q` for a
  causal layer and `min(S_b + blk - 1, q + window_right)` otherwise (`window_right < 0`: the whole block), the
  stock pair's key set (the causal left window, then the later block keys `j < k <= j + window_right`);
* the decode's grid is (request x head group, key chunk); each program attends `CHUNK` keys of its request's window
  for `HPP` heads (`HPP * blk` query rows in one MMA tile) and stores its unnormalized output, running max and
  sum; the combine (one program per output row) merges the chunks in fp32 and writes the bf16 rows.

Same math as the stock pair: bf16 Q / K / V, fp32 logits and softmax statistics, bf16 probabilities into the P.V MMA,
fp32 accumulation. The summation order differs (key chunks, and the later keys inside the same softmax instead of a
separate fp32 merge), so the output is not bitwise the stock one.

The cache is the drafter layer's bf16 HND page pool `[pages, 2, NKV, PS, HD]`, read through the request's block
table; the block's own K / V are appended before the call.

Both launches are programmatic dependents of the launch before them. The decode waits on the grid dependency before it
reads anything and then releases the combine, which waits for the decode before it reads a partial; the combine
releases its own dependent (the o_proj GEMV, which stages its weight before its grid wait) at entry.

`prewait` (one request): the decode is `_draft_swa_decode_prewait_kernel`, which loads the request's cached length,
its key tile's block-table entries and the K / V of every key older than the block before its grid wait, and the query
and the block's own K / V (positions `seq_lens - blk ..`) after it, into the same tiles (a masked load keeps the
earlier values elsewhere). The caller takes it only where every launch before the decode's predecessor has completed
when the decode starts (a predecessor that releases its dependents after its own grid wait) and the predecessor writes
only the query and the block's K / V. Same values in the same operations: same bits as without it.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber

HEAD_DIM = 128  # capacity: fixed: the drafter's head size
MAX_ROWS = 64  # capacity: fixed: query rows per program (heads per program x block size)
LOG2E = 1.4426950408889634

# Tiling: heads per program, keys per program (one key tile), warps. Chosen for one request, 7 rows, 8 heads, 1 KV
# head, window 4096.
HPP = 2
CHUNK = 128
NUM_WARPS = 4


@triton.jit
def _draft_swa_decode_kernel(
    q_ptr,
    q_stride,
    cache_ptr,
    page_stride,
    bt_ptr,
    bt_stride,
    seqlen_ptr,
    part_o_ptr,
    part_ml_ptr,
    scale_log2,
    BLK: tl.constexpr,
    H: tl.constexpr,
    NKV: tl.constexpr,
    HD: tl.constexpr,
    PS: tl.constexpr,
    HPP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    CH: tl.constexpr,
    NSPLIT: tl.constexpr,
    WL: tl.constexpr,
    WR: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    # The predecessor (the K / V append) completes before anything here is read; the combine may launch now and waits
    # for this grid itself.
    gdc_wait_with_memory_clobber()
    tl.extra.cuda.gdc_launch_dependents()
    HG: tl.constexpr = H // HPP
    GROUP: tl.constexpr = H // NKV
    pid_bh = tl.program_id(0)
    split = tl.program_id(1)
    b = pid_bh // HG
    hg = pid_bh % HG
    kvh = (hg * HPP) // GROUP

    end = tl.load(seqlen_ptr + b)  # the request's cached length after the block's append
    S = end - BLK
    r = tl.arange(0, BLOCK_M)
    hl = r // BLK
    j = r % BLK
    row_ok = r < HPP * BLK
    h = hg * HPP + hl
    qpos = S + j
    lo = tl.maximum(qpos - WL, 0)
    if CAUSAL:
        hi = qpos
    elif WR >= 0:
        hi = tl.minimum(qpos + WR, end - 1)
    else:
        hi = qpos * 0 + (end - 1)
    base = tl.maximum(S - WL, 0)
    start = base + split * CH

    d = tl.arange(0, HD)
    q = tl.load(
        q_ptr + (b * BLK + j)[:, None].to(tl.int64) * q_stride + (h * HD)[:, None] + d[None, :],
        mask=row_ok[:, None],
        other=0.0,
    )
    k_off: tl.constexpr = 0
    v_off: tl.constexpr = NKV * PS * HD
    kpos = start + tl.arange(0, CH)
    kv_ok = kpos < end
    page = tl.load(bt_ptr + b * bt_stride + kpos // PS, mask=kv_ok, other=0)
    row = page.to(tl.int64) * page_stride + kvh * PS * HD + (kpos % PS) * HD
    k = tl.load(cache_ptr + k_off + row[:, None] + d[None, :], mask=kv_ok[:, None], other=0.0)
    v = tl.load(cache_ptr + v_off + row[:, None] + d[None, :], mask=kv_ok[:, None], other=0.0)
    _attend_tile(q, k, v, kpos, kv_ok, row_ok, lo, hi, r, d, pid_bh, split, part_o_ptr, part_ml_ptr, scale_log2,
                 BLOCK_M, HD, NSPLIT)  # fmt: skip


@triton.jit
def _attend_tile(
    q,
    k,
    v,
    kpos,
    kv_ok,
    row_ok,
    lo,
    hi,
    r,
    d,
    pid_bh,
    split,
    part_o_ptr,
    part_ml_ptr,
    scale_log2,
    BLOCK_M: tl.constexpr,
    HD: tl.constexpr,
    NSPLIT: tl.constexpr,
):
    """One key tile's unnormalized output, running max and sum of the program's query rows, stored as its partial."""
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HD], tl.float32)
    s = tl.dot(q, tl.trans(k)) * scale_log2
    valid = (
        row_ok[:, None]
        & kv_ok[None, :]
        & (kpos[None, :] >= lo[:, None])
        & (kpos[None, :] <= hi[:, None])
    )
    s = tl.where(valid, s, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(s, 1))
    m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.exp2(m_i - m_use)
    p = tl.exp2(s - m_use[:, None])
    l_i = l_i * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
    m_i = m_new

    part = pid_bh * NSPLIT + split
    tl.store(
        part_o_ptr + part.to(tl.int64) * (BLOCK_M * HD) + r[:, None] * HD + d[None, :],
        acc,
        mask=row_ok[:, None],
    )
    tl.store(part_ml_ptr + part * (2 * BLOCK_M) + r, m_i)
    tl.store(part_ml_ptr + part * (2 * BLOCK_M) + BLOCK_M + r, l_i)


@triton.jit
def _draft_swa_decode_prewait_kernel(
    q_ptr,
    q_stride,
    cache_ptr,
    page_stride,
    bt_ptr,
    bt_stride,
    seqlen_ptr,
    part_o_ptr,
    part_ml_ptr,
    scale_log2,
    BLK: tl.constexpr,
    H: tl.constexpr,
    NKV: tl.constexpr,
    HD: tl.constexpr,
    PS: tl.constexpr,
    HPP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    CH: tl.constexpr,
    NSPLIT: tl.constexpr,
    WL: tl.constexpr,
    WR: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    """`_draft_swa_decode_kernel` with the request's cached length, the tile's block-table entries and the K / V of
    its keys older than the block loaded before the grid wait; the query and the block's own keys after it. The
    attention is the same code on the same values. Every pre-wait load goes through L2 only (`.cg`): their producers
    completed before this grid launched."""
    HG: tl.constexpr = H // HPP
    GROUP: tl.constexpr = H // NKV
    pid_bh = tl.program_id(0)
    split = tl.program_id(1)
    b = pid_bh // HG
    hg = pid_bh % HG
    kvh = (hg * HPP) // GROUP

    end = tl.load(
        seqlen_ptr + b, cache_modifier=".cg"
    )  # the request's cached length after the block's append
    S = end - BLK
    r = tl.arange(0, BLOCK_M)
    hl = r // BLK
    j = r % BLK
    row_ok = r < HPP * BLK
    h = hg * HPP + hl
    qpos = S + j
    lo = tl.maximum(qpos - WL, 0)
    if CAUSAL:
        hi = qpos
    elif WR >= 0:
        hi = tl.minimum(qpos + WR, end - 1)
    else:
        hi = qpos * 0 + (end - 1)
    base = tl.maximum(S - WL, 0)
    start = base + split * CH

    d = tl.arange(0, HD)
    k_off: tl.constexpr = 0
    v_off: tl.constexpr = NKV * PS * HD
    kpos = start + tl.arange(0, CH)
    kv_ok = kpos < end
    page = tl.load(bt_ptr + b * bt_stride + kpos // PS, mask=kv_ok, other=0, cache_modifier=".cg")
    row = page.to(tl.int64) * page_stride + kvh * PS * HD + (kpos % PS) * HD
    k_ptrs = cache_ptr + k_off + row[:, None] + d[None, :]
    v_ptrs = cache_ptr + v_off + row[:, None] + d[None, :]
    # Keys older than the block were written before the predecessor's own grid wait returned.
    cached = kv_ok & (kpos < S)
    k = tl.load(k_ptrs, mask=cached[:, None], other=0.0, cache_modifier=".cg")
    v = tl.load(v_ptrs, mask=cached[:, None], other=0.0, cache_modifier=".cg")
    # The predecessor (the qkv GEMV whose epilogue appends the block's K / V) completes before the query and the
    # block's own keys are read; the combine may launch now and waits for this grid itself.
    gdc_wait_with_memory_clobber()
    tl.extra.cuda.gdc_launch_dependents()
    appended = kv_ok & (kpos >= S)
    k = tl.load(k_ptrs, mask=appended[:, None], other=k)
    v = tl.load(v_ptrs, mask=appended[:, None], other=v)
    q = tl.load(
        q_ptr + (b * BLK + j)[:, None].to(tl.int64) * q_stride + (h * HD)[:, None] + d[None, :],
        mask=row_ok[:, None],
        other=0.0,
    )
    _attend_tile(q, k, v, kpos, kv_ok, row_ok, lo, hi, r, d, pid_bh, split, part_o_ptr, part_ml_ptr, scale_log2,
                 BLOCK_M, HD, NSPLIT)  # fmt: skip


@triton.jit
def _draft_swa_combine_kernel(
    part_o_ptr,
    part_ml_ptr,
    out_ptr,
    out_stride,
    BLK: tl.constexpr,
    H: tl.constexpr,
    HD: tl.constexpr,
    HPP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    NSPLIT: tl.constexpr,
    NS_PAD: tl.constexpr,
):
    """One program per (request, row, head) output: every key chunk's partial in one 2-D load each. Releases the next
    launch at entry and waits for the decode before reading a partial."""
    tl.extra.cuda.gdc_launch_dependents()
    gdc_wait_with_memory_clobber()
    HG: tl.constexpr = H // HPP
    c = tl.arange(0, NS_PAD)
    c_ok = c < NSPLIT
    d = tl.arange(0, HD)
    row_id = tl.program_id(0)  # (b * BLK + j) * H + h
    h = row_id % H
    bj = row_id // H
    b = bj // BLK
    j = bj % BLK
    r = (h % HPP) * BLK + j
    first = (b * HG + h // HPP) * NSPLIT
    m_c = tl.load(part_ml_ptr + (first + c) * (2 * BLOCK_M) + r, mask=c_ok, other=float("-inf"))
    l_c = tl.load(part_ml_ptr + (first + c) * (2 * BLOCK_M) + BLOCK_M + r, mask=c_ok, other=0.0)
    m_all = tl.max(m_c, 0)
    m_all = tl.where(m_all == float("-inf"), 0.0, m_all)
    w = tl.exp2(m_c - m_all)
    l_all = tl.sum(l_c * w, 0)
    o_c = tl.load(
        part_o_ptr + (first + c)[:, None].to(tl.int64) * (BLOCK_M * HD) + r * HD + d[None, :],
        mask=c_ok[:, None],
        other=0.0,
    )
    o = tl.sum(o_c * w[:, None], 0) / tl.where(l_all > 0, l_all, 1.0)
    tl.store(out_ptr + bj.to(tl.int64) * out_stride + h * HD + d, o.to(out_ptr.dtype.element_ty))


class _Workspace:
    """Partial outputs and statistics of one device (grown outside capture only). Outgrown buffers are kept: a CUDA
    graph captured on them replays on their addresses."""

    def __init__(self):
        self.part_o: Optional[torch.Tensor] = None
        self.part_ml: Optional[torch.Tensor] = None
        self._retired: List[Tuple[torch.Tensor, torch.Tensor]] = []

    def get(
        self, programs: int, nsplit: int, block_m: int, device
    ) -> Optional[Tuple[torch.Tensor, ...]]:
        need_o = programs * nsplit * block_m * HEAD_DIM
        need_ml = programs * nsplit * 2 * block_m
        if (
            self.part_o is None
            or self.part_o.device != device
            or self.part_o.numel() < need_o
            or self.part_ml.numel() < need_ml
        ):
            if torch.cuda.is_current_stream_capturing():
                return None
            part_o = torch.empty(need_o, dtype=torch.float32, device=device)
            part_ml = torch.empty(need_ml, dtype=torch.float32, device=device)
            if self.part_o is not None:
                self._retired.append((self.part_o, self.part_ml))
            self.part_o, self.part_ml = part_o, part_ml
        return self.part_o, self.part_ml


_WS: Dict[int, _Workspace] = {}


def _block_m(blk: int) -> int:
    return max(16, triton.next_power_of_2(HPP * blk))


def splits_for(window_left: int, blk: int) -> int:
    """Key chunks of one request's window: the left window plus the block's rows."""
    return -(-(window_left + blk) // CHUNK)


def reserve(num_heads: int, blk: int, window_left: int, max_batch: int, device) -> bool:
    """Allocate the workspace for up to `max_batch` requests now (outside capture), so a first call inside a CUDA
    graph capture does not decline."""
    if window_left < 0 or num_heads % HPP != 0 or HPP * blk > MAX_ROWS:
        return False
    ws = _WS.setdefault(torch.device(device).index, _Workspace())
    return (
        ws.get(
            max_batch * (num_heads // HPP),
            splits_for(window_left, blk),
            _block_m(blk),
            torch.device(device),
        )
        is not None
    )


def supported(
    q, layer_cache, block_tables, seq_lens, blk: int, window_left: int, num_heads: int
) -> bool:
    """Whether the launch takes these operands (shapes / dtypes / layouts only, so every TP rank agrees)."""
    c = layer_cache
    return bool(
        isinstance(c, torch.Tensor)
        and c.dim() == 5
        and c.dtype == torch.bfloat16
        and c.is_contiguous()
        and c.shape[1] == 2
        and c.shape[4] == HEAD_DIM
        and q.dtype == torch.bfloat16
        and q.dim() == 2
        and q.stride(1) == 1
        and q.shape[1] >= num_heads * HEAD_DIM
        and 0 < blk <= MAX_ROWS
        and q.shape[0] % blk == 0
        and num_heads % c.shape[2] == 0
        and (num_heads // c.shape[2]) % HPP == 0
        and HPP * blk <= MAX_ROWS
        and window_left >= 0
        and block_tables.dtype == torch.int32
        and block_tables.dim() == 2
        and block_tables.stride(1) == 1
        and block_tables.shape[0] == q.shape[0] // blk
        and seq_lens.dtype == torch.int32
        and seq_lens.is_contiguous()
        and seq_lens.shape[0] >= q.shape[0] // blk
    )


def m3_draft_swa_decode(
    q: torch.Tensor,
    layer_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    out: torch.Tensor,
    blk: int,
    num_heads: int,
    scale: float,
    window_left: int,
    window_right: int,
    causal: bool,
    prewait: bool = False,
) -> bool:
    """Attend the drafter block `q` [B * blk, >= num_heads * 128] (row-major heads) over its cached window into
    `out` [B * blk, num_heads * 128] (bf16, row stride free); `seq_lens` [B] is each request's cached length after
    the block's append (the block's K / V sit at `seq_lens - blk .. seq_lens - 1`). Returns False (nothing launched)
    when the operands are not taken. `prewait`: the caller's word that the decode may load the length, the block
    table and the older keys before its grid wait (see the module docstring); taken at one request."""
    if not supported(q, layer_cache, block_tables, seq_lens, blk, window_left, num_heads):
        return False
    if out.dtype != torch.bfloat16 or out.stride(-1) != 1 or out.shape[0] != q.shape[0]:
        return False
    batch = q.shape[0] // blk
    nkv, ps = layer_cache.shape[2], layer_cache.shape[3]
    block_m = _block_m(blk)
    nsplit = splits_for(window_left, blk)
    programs = batch * (num_heads // HPP)
    ws = _WS.setdefault(q.device.index, _Workspace()).get(programs, nsplit, block_m, q.device)
    if ws is None:
        return False
    part_o, part_ml = ws
    out2 = out.view(out.shape[0], -1)
    decode = (
        _draft_swa_decode_prewait_kernel if prewait and batch == 1 else _draft_swa_decode_kernel
    )
    decode[(programs, nsplit)](
        q,
        q.stride(0),
        layer_cache,
        layer_cache.stride(0),
        block_tables,
        block_tables.stride(0),
        seq_lens,
        part_o,
        part_ml,
        float(scale) * LOG2E,
        BLK=blk,
        H=num_heads,
        NKV=nkv,
        HD=HEAD_DIM,
        PS=ps,
        HPP=HPP,
        BLOCK_M=block_m,
        CH=CHUNK,
        NSPLIT=nsplit,
        WL=int(window_left),
        WR=int(window_right),
        CAUSAL=bool(causal),
        num_warps=NUM_WARPS,
        launch_pdl=True,
    )
    _draft_swa_combine_kernel[(batch * blk * num_heads,)](
        part_o,
        part_ml,
        out2,
        out2.stride(0),
        BLK=blk,
        H=num_heads,
        HD=HEAD_DIM,
        HPP=HPP,
        BLOCK_M=block_m,
        NSPLIT=nsplit,
        NS_PAD=triton.next_power_of_2(nsplit),
        num_warps=4,
        launch_pdl=True,
    )
    return True


__all__ = ["m3_draft_swa_decode", "reserve", "splits_for", "supported"]

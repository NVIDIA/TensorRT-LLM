# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSpark drafter block's windowed attention as one split-KV launch (DRAFT_FAST).

The stock block decode (``DFlashForCausalLM.dflash_forward``, TRTLLM backend) runs the TRTLLM-Gen decode over the
left window (causal), returns its log-sum-exp, and merges each row's later block keys in three more kernels
(``dflash_merge_later_block_keys_``). At one request the decode gets 9 CTAs over a 4K-key window.

Here every row's key set is attended in one pass, split over the window's keys:

* row ``j`` of request ``b`` sits at cache index ``q = S_b + j`` (``S_b`` the request's cached length before the
  block's append) and attends cache indices ``max(0, q - window_left) <= t <= hi_j``, where ``hi_j`` is ``q`` for a
  causal layer and ``min(S_b + blk - 1, q + window_right)`` otherwise (``window_right < 0``: the whole block) - the
  stock pair's key set (the causal left window, then the later block keys ``j < k <= j + window_right``);
* the program grid is (request x head group, key chunk); each program attends ``CH`` keys of its request's window
  for ``HPP`` heads (``HPP * blk`` query rows in one MMA tile) and stores its unnormalized output, running max and
  sum; a second launch (one program per output row) combines the chunks in fp32 and writes the bf16 rows (or, with
  ``combine=0``, the last program of each (request, head group) to finish does).

Same math: bf16 Q / K / V, fp32 logits and softmax statistics, bf16 probabilities into the P.V MMA, fp32
accumulation. The summation order differs from the stock pair (key chunks, and the later keys inside the same softmax
instead of a separate fp32 merge), so the output is not bitwise the stock one.

The cache is the drafter layer's bf16 HND page pool ``[pages, 2, NKV, PS, HD]``, read through the request's block
table; the block's own K / V must be appended before the call (the fused q / k norm + RoPE append does it).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import triton
import triton.language as tl

HEAD_DIM = 128  # capacity: fixed: the drafter's head size
MAX_ROWS = 64  # capacity: fixed: query rows per request (block size) the kernel takes
LOG2E = 1.4426950408889634

# Tiling: heads per program, keys per program, keys per inner MMA step, warps. Chosen for one request, 7 rows, 8 heads,
# 1 KV head, window 4096.
HPP = 2
CHUNK = 128
BLOCK_N = 128
NUM_WARPS = 4
# Combine: 0 = the last program of each (request, head group) to finish combines its chunks; R > 0 = a second launch
# with one program per R output rows.
COMBINE_ROWS = 1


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
    counter_ptr,
    out_ptr,
    out_stride,
    scale_log2,
    BLK: tl.constexpr,
    H: tl.constexpr,
    NKV: tl.constexpr,
    HD: tl.constexpr,
    PS: tl.constexpr,
    HPP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CH: tl.constexpr,
    NSPLIT: tl.constexpr,
    LAST_COMBINES: tl.constexpr,
    WL: tl.constexpr,
    WR: tl.constexpr,
    CAUSAL: tl.constexpr,
):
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
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HD], tl.float32)
    k_off: tl.constexpr = 0
    v_off: tl.constexpr = NKV * PS * HD
    for n0 in tl.static_range(0, CH, BLOCK_N):
        kpos = start + n0 + tl.arange(0, BLOCK_N)
        kv_ok = kpos < end
        page = tl.load(bt_ptr + b * bt_stride + kpos // PS, mask=kv_ok, other=0)
        row = page.to(tl.int64) * page_stride + kvh * PS * HD + (kpos % PS) * HD
        k = tl.load(cache_ptr + k_off + row[:, None] + d[None, :], mask=kv_ok[:, None], other=0.0)
        v = tl.load(cache_ptr + v_off + row[:, None] + d[None, :], mask=kv_ok[:, None], other=0.0)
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
    if LAST_COMBINES:
        # Every thread's partial stores precede the counter's release; the last arriver's acquire makes them visible.
        tl.debug_barrier()
        arrived = tl.atomic_add(counter_ptr + pid_bh, 1, sem="acq_rel", scope="gpu")
        if arrived == NSPLIT - 1:
            first = pid_bh * NSPLIT
            m_all = tl.full([BLOCK_M], float("-inf"), tl.float32)
            for c in tl.static_range(NSPLIT):
                m_c = tl.load(part_ml_ptr + (first + c) * (2 * BLOCK_M) + r, cache_modifier=".cg")
                m_all = tl.maximum(m_all, m_c)
            m_all = tl.where(m_all == float("-inf"), 0.0, m_all)
            l_all = tl.zeros([BLOCK_M], tl.float32)
            o_all = tl.zeros([BLOCK_M, HD], tl.float32)
            for c in tl.static_range(NSPLIT):
                m_c = tl.load(part_ml_ptr + (first + c) * (2 * BLOCK_M) + r, cache_modifier=".cg")
                l_c = tl.load(
                    part_ml_ptr + (first + c) * (2 * BLOCK_M) + BLOCK_M + r, cache_modifier=".cg"
                )
                o_c = tl.load(
                    part_o_ptr
                    + (first + c).to(tl.int64) * (BLOCK_M * HD)
                    + r[:, None] * HD
                    + d[None, :],
                    mask=row_ok[:, None],
                    other=0.0,
                    cache_modifier=".cg",
                )
                w = tl.exp2(m_c - m_all)
                l_all += l_c * w
                o_all += o_c * w[:, None]
            l_all = tl.where(l_all > 0, l_all, 1.0)
            o = o_all / l_all[:, None]
            tl.store(
                out_ptr
                + (b * BLK + j)[:, None].to(tl.int64) * out_stride
                + (h * HD)[:, None]
                + d[None, :],
                o.to(out_ptr.dtype.element_ty),
                mask=row_ok[:, None],
            )
            tl.atomic_xchg(counter_ptr + pid_bh, 0, sem="relaxed", scope="gpu")


# DRAFT_OD_SEQ (dspark): the combine releases its dependent (the o_proj GEMV, launched with PDL, which stages its weight
# before its grid wait) at entry. Set before capture; False keeps the launch as before.
COMBINE_EARLY_RELEASE = [False]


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
    ROWS: tl.constexpr,
    EARLY_RELEASE: tl.constexpr = False,
):
    """One program per ``ROWS`` (request, row, head) outputs: every key chunk's partial in one 2-D load each.
    ``EARLY_RELEASE``: the next launch (a PDL GEMV that stages its weight, then waits for this grid) may start now."""
    if EARLY_RELEASE:
        tl.extra.cuda.gdc_launch_dependents()
    HG: tl.constexpr = H // HPP
    c = tl.arange(0, NS_PAD)
    c_ok = c < NSPLIT
    d = tl.arange(0, HD)
    for i in tl.static_range(ROWS):
        row_id = tl.program_id(0) * ROWS + i  # (b * BLK + j) * H + h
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
        tl.store(
            out_ptr + bj.to(tl.int64) * out_stride + h * HD + d, o.to(out_ptr.dtype.element_ty)
        )


class _Workspace:
    """Partial outputs / statistics and the per-(request, head group) arrival counters of one device (grown outside
    capture only; the counters return to zero at the end of every call)."""

    def __init__(self):
        self.part_o: Optional[torch.Tensor] = None
        self.part_ml: Optional[torch.Tensor] = None
        self.counter: Optional[torch.Tensor] = None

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
            or self.counter.numel() < programs
        ):
            if torch.cuda.is_current_stream_capturing():
                return None
            self.part_o = torch.empty(need_o, dtype=torch.float32, device=device)
            self.part_ml = torch.empty(need_ml, dtype=torch.float32, device=device)
            self.counter = torch.zeros(max(programs, 64), dtype=torch.int32, device=device)
        return self.part_o, self.part_ml, self.counter


_WS: Dict[int, _Workspace] = {}


def reserve(num_heads: int, blk: int, window_left: int, max_batch: int, device) -> bool:
    """Allocate the workspace for up to ``max_batch`` requests now (outside capture), so a first call inside a CUDA
    graph capture does not decline."""
    if window_left < 0 or num_heads % HPP != 0 or HPP * blk > MAX_ROWS:
        return False
    block_m = max(16, triton.next_power_of_2(HPP * blk))
    ws = _WS.setdefault(torch.device(device).index, _Workspace())
    return (
        ws.get(
            max_batch * (num_heads // HPP),
            splits_for(window_left, blk),
            block_m,
            torch.device(device),
        )
        is not None
    )


def splits_for(window_left: int, blk: int, chunk: int = CHUNK) -> int:
    """Key chunks of one request's window: the left window plus the block's rows."""
    return -(-(window_left + blk) // chunk)


def supported(
    q,
    layer_cache,
    block_tables,
    seq_lens,
    blk: int,
    window_left: int,
    num_heads: int,
    hpp: int = HPP,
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
        and (num_heads // c.shape[2]) % hpp == 0
        and hpp * blk <= MAX_ROWS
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
    hpp: int = HPP,
    chunk: int = CHUNK,
    block_n: int = BLOCK_N,
    num_warps: int = NUM_WARPS,
    combine: int = COMBINE_ROWS,
) -> bool:
    """Attend the drafter block ``q`` [B * blk, >= num_heads * 128] (row-major heads) over its cached window into
    ``out`` [B * blk, num_heads * 128] (bf16, row stride free); ``seq_lens`` [B] is each request's cached length
    after the block's append (the block's K / V sit at ``seq_lens - blk .. seq_lens - 1``; the TRTLLM-Gen decode's
    ``seq_lens``). Returns False
    (nothing launched) when the operands are not taken."""
    if chunk % block_n != 0 or not supported(
        q, layer_cache, block_tables, seq_lens, blk, window_left, num_heads, hpp
    ):
        return False
    if out.dtype != torch.bfloat16 or out.stride(-1) != 1 or out.shape[0] != q.shape[0]:
        return False
    batch = q.shape[0] // blk
    nkv, ps = layer_cache.shape[2], layer_cache.shape[3]
    block_m = max(16, triton.next_power_of_2(hpp * blk))
    nsplit = splits_for(window_left, blk, chunk)
    programs = batch * (num_heads // hpp)
    ws = _WS.setdefault(q.device.index, _Workspace()).get(programs, nsplit, block_m, q.device)
    if ws is None:
        return False
    part_o, part_ml, counter = ws
    out2 = out.view(out.shape[0], -1)
    _draft_swa_decode_kernel[(programs, nsplit)](
        q,
        q.stride(0),
        layer_cache,
        layer_cache.stride(0),
        block_tables,
        block_tables.stride(0),
        seq_lens,
        part_o,
        part_ml,
        counter,
        out2,
        out2.stride(0),
        float(scale) * LOG2E,
        BLK=blk,
        H=num_heads,
        NKV=nkv,
        HD=HEAD_DIM,
        PS=ps,
        HPP=hpp,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        CH=chunk,
        NSPLIT=nsplit,
        LAST_COMBINES=combine == 0,
        WL=int(window_left),
        WR=int(window_right),
        CAUSAL=bool(causal),
        num_warps=num_warps,
    )
    if combine > 0:
        rows = batch * blk * num_heads
        if rows % combine != 0:
            combine = 1
        _draft_swa_combine_kernel[(rows // combine,)](
            part_o,
            part_ml,
            out2,
            out2.stride(0),
            BLK=blk,
            H=num_heads,
            HD=HEAD_DIM,
            HPP=hpp,
            BLOCK_M=block_m,
            NSPLIT=nsplit,
            NS_PAD=triton.next_power_of_2(nsplit),
            ROWS=combine,
            EARLY_RELEASE=COMBINE_EARLY_RELEASE[0],
            num_warps=4,
        )
    return True


def reference(
    q, layer_cache, block_tables, seq_lens, blk, num_heads, scale, window_left, window_right, causal
):
    """float64 attention over the same key sets (for tests and the bench): [B * blk, num_heads * 128] float64."""
    batch = q.shape[0] // blk
    nkv, ps = layer_cache.shape[2], layer_cache.shape[3]
    group = num_heads // nkv
    out = torch.zeros(q.shape[0], num_heads * HEAD_DIM, dtype=torch.float64, device=q.device)
    for b in range(batch):
        end = int(seq_lens[b])
        s = end - blk
        first = max(0, s - window_left)
        t = torch.arange(first, end, device=q.device)
        pages = block_tables[b, t // ps].long()
        keys = layer_cache[pages, 0, :, t % ps].double()  # [T, NKV, HD]
        vals = layer_cache[pages, 1, :, t % ps].double()
        for j in range(blk):
            qp = s + j
            lo = max(0, qp - window_left)
            hi = (
                qp if causal else (end - 1 if window_right < 0 else min(end - 1, qp + window_right))
            )
            sel = (t >= lo) & (t <= hi)
            for h in range(num_heads):
                kv = h // group
                qv = q[b * blk + j, h * HEAD_DIM : (h + 1) * HEAD_DIM].double()
                logits = (keys[sel, kv] @ qv) * scale
                w = torch.softmax(logits, 0)
                out[b * blk + j, h * HEAD_DIM : (h + 1) * HEAD_DIM] = w @ vals[sel, kv]
    return out


__all__ = ["m3_draft_swa_decode", "reference", "reserve", "splits_for", "supported"]

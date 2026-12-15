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
"""Triton paged attention for shared-prefix generation on GPUs without FlashAttention-4 support.

``TritonPrefix`` and ``TritonTail`` take the place of ``Fa4Prefix`` and ``Fa4Tail`` in
``fa4_shared_prefix_attention``: they read the same fixed-address tables and write the same
normalized outputs and natural-log LSEs, so grouping, tables, the query gather and the merge are
shared with the FlashAttention-4 path. One kernel serves both halves: a request is a run of query
tokens over the pages of its table, with an optional causal mask aligned to the end of the
request's keys. It uses ``tl.dot`` (``mma.sync``), so it runs on every GPU Triton supports with
bf16 tensor cores, including SM120. The grid is one program per (request, query tile, head). The
prefix call gets split-KV by cutting each group's pages into runs (``triton_prefix_splits``); the
tail call has none.
"""

import os

import torch
import triton
import triton.language as tl

from tensorrt_llm.logger import logger

from .flash_attn4_kernels import write_kv_paged
from .shared_prefix_fa4 import Fa4Prefix, Fa4Tail

_LOG2E = 1.4426950408889634

PREFIX_SPLITS_ENV = "TLLM_SAMPLING_SHARED_PREFIX_TRITON_SPLITS"
"""Runs the Triton prefix call cuts each group's shared pages into (1 to ``MAX_PREFIX_SPLITS``);
unset or 0 picks them from the grid (``triton_prefix_splits``)."""
MAX_PREFIX_SPLITS = 8


@triton.jit
def _paged_attention_kernel(
    q_ptr,
    q_st,
    q_sh,
    pool_ptr,
    s_page,
    s_kv,
    s_head,
    s_tok,
    table_ptr,
    table_stride,
    cum_q_ptr,
    kv_len_ptr,
    out_ptr,
    out_st,
    out_sh,
    lse_ptr,
    lse_sr,
    lse_sh,
    scale_log2,
    H: tl.constexpr,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    TPB: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CAUSAL: tl.constexpr,
    FIXED_QL: tl.constexpr,
    LSE_BY_REQUEST: tl.constexpr,
):
    # Program (request r, query tile, head h). Request r holds the query tokens
    # [q0, q0 + ql) (FIXED_QL > 0: r * FIXED_QL, FIXED_QL; else the cum_q range) and attends the
    # first kv_len keys of its page table; with CAUSAL, query i sees the keys up to
    # kv_len - ql + i. The LSE (natural log) is written at r * lse_sr + h * lse_sh + i
    # (LSE_BY_REQUEST) or at h * lse_sh + q0 + i (a [heads, tokens] layout).
    r = tl.program_id(0)
    row0 = tl.program_id(1) * BLOCK_M
    h = tl.program_id(2)
    if FIXED_QL > 0:
        q0 = r * FIXED_QL
        ql = FIXED_QL
    else:
        q0 = tl.load(cum_q_ptr + r)
        ql = tl.load(cum_q_ptr + r + 1) - q0
    if row0 >= ql:
        return
    kv_len = tl.load(kv_len_ptr + r)

    offs_m = row0 + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    m_ok = offs_m < ql
    q = tl.load(
        q_ptr + (q0 + offs_m).to(tl.int64)[:, None] * q_st + h * q_sh + offs_d[None, :],
        mask=m_ok[:, None],
        other=0.0,
    )
    kv_head = h // GROUP
    pool_head = pool_ptr + kv_head * s_head

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)

    hi = kv_len
    if CAUSAL:
        hi = tl.minimum(kv_len, kv_len - ql + row0 + BLOCK_M)
    for n0 in range(0, hi, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        n_ok = offs_n < kv_len
        page = tl.load(table_ptr + r * table_stride + offs_n // TPB, mask=n_ok, other=0)
        row_off = page.to(tl.int64) * s_page + (offs_n % TPB) * s_tok
        k = tl.load(pool_head + row_off[:, None] + offs_d[None, :], mask=n_ok[:, None], other=0.0)
        v = tl.load(
            pool_head + s_kv + row_off[:, None] + offs_d[None, :], mask=n_ok[:, None], other=0.0
        )
        s = tl.dot(q, tl.trans(k)) * scale_log2
        valid = n_ok[None, :]
        if CAUSAL:
            valid = valid & (offs_n[None, :] <= (kv_len - ql + offs_m)[:, None])
        s = tl.where(valid, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    out = acc / l_safe[:, None]
    lse = tl.where(l_i == 0.0, float("-inf"), (m_i + tl.log2(l_safe)) * 0.6931471805599453)
    tl.store(
        out_ptr + (q0 + offs_m).to(tl.int64)[:, None] * out_st + h * out_sh + offs_d[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=m_ok[:, None],
    )
    if LSE_BY_REQUEST:
        lse_idx = r * lse_sr + h * lse_sh + offs_m
    else:
        lse_idx = h * lse_sh + q0 + offs_m
    tl.store(lse_ptr + lse_idx, lse, mask=m_ok)


def _launch(
    q: torch.Tensor,
    pool: torch.Tensor,
    table: torch.Tensor,
    cum_q,
    kv_lens: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    lse_strides: tuple,
    sm_scale: float,
    *,
    requests: int,
    max_q: int,
    fixed_ql: int,
    causal: bool,
    lse_by_request: bool,
    block_m: int,
    block_n: int,
    num_warps: int,
    num_stages: int,
) -> None:
    tokens, num_heads, head_dim = q.shape
    assert q.stride(2) == 1 and out.stride(2) == 1 and pool.stride(4) == 1
    kv_heads = pool.shape[2]
    _paged_attention_kernel[(requests, triton.cdiv(max_q, block_m), num_heads)](
        q, q.stride(0), q.stride(1),
        pool, pool.stride(0), pool.stride(1), pool.stride(2), pool.stride(3),
        table, table.stride(0), cum_q if cum_q is not None else table, kv_lens,
        out, out.stride(0), out.stride(1),
        lse, lse_strides[0], lse_strides[1], sm_scale * _LOG2E,
        H=num_heads, GROUP=num_heads // kv_heads, D=head_dim, TPB=pool.shape[3],
        BLOCK_M=block_m, BLOCK_N=block_n, CAUSAL=causal, FIXED_QL=fixed_ql,
        LSE_BY_REQUEST=lse_by_request, num_warps=num_warps, num_stages=num_stages,
    )  # fmt: skip


def prefix_splits_from_env() -> int:
    """The runs ``PREFIX_SPLITS_ENV`` asks for, capped at ``MAX_PREFIX_SPLITS``; 0 when unset or blank.

    Raises:
        ValueError: The value is not a non-negative integer.
    """
    value = os.environ.get(PREFIX_SPLITS_ENV, "").strip()
    if not value:
        return 0
    try:
        fixed = int(value)
    except ValueError:
        raise ValueError(f"{PREFIX_SPLITS_ENV} must be an integer, got {value!r}.") from None
    if fixed < 0:
        raise ValueError(f"{PREFIX_SPLITS_ENV} must not be negative, got {fixed}.")
    if fixed > MAX_PREFIX_SPLITS:
        logger.warning(
            f"{PREFIX_SPLITS_ENV}={fixed} exceeds the maximum of {MAX_PREFIX_SPLITS}; "
            f"using {MAX_PREFIX_SPLITS}."
        )
        return MAX_PREFIX_SPLITS
    return fixed


def triton_prefix_splits(requests: int, num_heads: int, num_sms: int) -> int:
    """Runs a group's shared pages are cut into for the Triton prefix call of a batch size.

    One program attends one (request, head) over its pages with no split-KV, so a long prompt
    keeps its program running after the others have finished. Cutting each group's pages into runs
    (each attended by a copy of the queries, joined by ``_merge_fa4_tail_kernel``) balances the
    programs; the heuristic asks for about eight programs per SM and at most
    ``MAX_PREFIX_SPLITS`` runs.
    """
    fixed = prefix_splits_from_env()
    if fixed > 0:
        return fixed
    return max(1, min(MAX_PREFIX_SPLITS, -(-8 * num_sms // max(requests * num_heads, 1))))


class TritonPrefix(Fa4Prefix):
    """``Fa4Prefix`` through the Triton paged-attention kernel.

    The tables are those of ``Fa4Prefix`` (with ``splits`` > 1 a group's pages are cut into runs,
    each attended by a copy of the queries).
    """

    BLOCK_M = 128
    BLOCK_N = 64
    NUM_WARPS = 8
    NUM_STAGES = 2

    def run(self, pool: torch.Tensor, sm_scale: float) -> None:
        # The LSE is [heads, tokens], indexed by the request's first query token.
        _launch(
            self.q, pool, self.block_tables, self.cum_q, self.seq_lens, self.out, self.lse,
            (0, self.lse.stride(0)), sm_scale,
            requests=self.num_requests, max_q=self.chunk_tokens, fixed_ql=0, causal=False,
            lse_by_request=False,
            block_m=self.BLOCK_M, block_n=self.BLOCK_N,
            num_warps=self.NUM_WARPS, num_stages=self.NUM_STAGES,
        )  # fmt: skip


class TritonTail(Fa4Tail):
    """``Fa4Tail`` through the Triton paged-attention kernel (no split-KV)."""

    BLOCK_M = 16
    BLOCK_N = 64
    NUM_WARPS = 4
    NUM_STAGES = 3

    def __init__(self, *args, splits: int = 1, **kwargs):
        if splits != 1:
            raise ValueError("TritonTail has no split-KV (splits must be 1).")
        super().__init__(*args, splits=1, **kwargs)

    def run(self, pool, q, k, v, sm_scale: float) -> None:
        if k is not None:
            write_kv_paged(pool, k, v, self.table, self.tail_lens, self.q_len)
        # The LSE is [rows, heads, q_len]: request stride heads * q_len, head stride q_len.
        _launch(
            q, pool, self.table, None, self.tail_lens, self.out, self.lse,
            (self.lse.stride(0), self.lse.stride(1)), sm_scale,
            requests=self.rows, max_q=self.q_len, fixed_ql=self.q_len, causal=True,
            lse_by_request=True, block_m=self.BLOCK_M, block_n=self.BLOCK_N,
            num_warps=self.NUM_WARPS, num_stages=self.NUM_STAGES,
        )  # fmt: skip


def triton_supported(head_dim: int, dtype: torch.dtype, device=None) -> bool:
    """Whether the Triton shared-prefix kernels can run: bf16, head size 64 or 128, an NVIDIA
    GPU with bf16 tensor cores (SM80 or newer)."""
    if dtype != torch.bfloat16 or head_dim not in (64, 128) or not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major >= 8


__all__ = ["TritonPrefix", "TritonTail", "triton_prefix_splits", "triton_supported"]

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pool scores of the GLM-5.3-Flash indexer over the paged pool keys, BF16 tensor-core dots, in
one launch.

Row ``r`` scores each of its ``kv_lens[r] // kpool`` complete pools ``j``:

    score[r, j] = sum_h (w[r, h] * w_scale) * relu(q_scale * q[r, h, :] . key_j)

where ``key_j`` is the pool key cached in the last ``head_dim`` columns of the indexer row of the
pool's first member (``kpool_update`` maintains it). BF16 x BF16 products are exact in FP32, so
each dot is an FP32 accumulation of exact products. Columns of pools a row cannot see yet are
unspecified: ``kpool_select`` reads a row's complete pools only.

A program scores tiles of 64 pools at multiples of 64, so every score is the same whatever the
grid; calls of few rows spread a row over more programs. Calls of up to ``_PDL_MAX_ROWS`` rows
launch with programmatic dependent launch (``TRTLLM_ENABLE_PDL``); the kernel reads nothing before
its grid-dependency wait and lets its dependents launch once a program has scored its tiles.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

#: The score of a pool a row cannot see.
FP32_MIN = torch.finfo(torch.float32).min
#: Programs a call of few rows spreads its rows over (at most one per tile of 64 pools).
_LANE_PROGRAMS = 1024
#: Calls of up to this many rows launch with programmatic dependent launch.
_PDL_MAX_ROWS = 32


@triton.jit
def _kpool_score_kernel(
    Q,
    W,
    POOL,
    BT,
    KV_LENS,
    OUT,
    w_row_stride,
    w_head_stride,
    slot_stride,
    row_stride,
    bt_stride,
    tpb,
    num_pools_max,
    q_scale,
    w_scale,
    HD: tl.constexpr,
    KPOOL: tl.constexpr,
    H: tl.constexpr,
    HP: tl.constexpr,
    BP: tl.constexpr,
):
    """Score strided tiles of BP visible pools for row r; the other columns are not written."""
    tl.extra.cuda.gdc_wait()
    r = tl.program_id(0).to(tl.int64)
    lane = tl.program_id(1)
    lanes = tl.num_programs(1)
    out_row = OUT + r * num_pools_max
    num_cand = tl.minimum(tl.load(KV_LENS + r).to(tl.int64) // KPOOL, num_pools_max)
    if lane * BP >= num_cand:
        return
    for j0 in tl.range(lane * BP, num_cand, lanes * BP, num_stages=2):
        j = j0 + tl.arange(0, BP)
        d = tl.arange(0, HD)
        h = tl.arange(0, HP)
        hmask = h < H
        valid = j < num_cand
        pos = j.to(tl.int64) * KPOOL
        page = pos // tpb
        off = pos - page * tpb
        slot = tl.load(BT + r * bt_stride + page, mask=valid, other=0).to(tl.int64)
        kptr = POOL + slot * slot_stride + off * row_stride + 2 * HD
        keys = tl.load(kptr[:, None] + d[None, :], mask=valid[:, None], other=0.0).to(tl.bfloat16)
        q = tl.load(
            Q + r * H * HD + h[:, None] * HD + d[None, :], mask=hmask[:, None], other=0.0
        ).to(tl.bfloat16)
        scores = tl.dot(q, tl.trans(keys), input_precision="ieee")  # [HP, BP]
        scores = tl.maximum(scores * q_scale, 0.0)
        w = tl.load(W + r * w_row_stride + h * w_head_stride, mask=hmask, other=0.0)
        mixed = tl.sum(scores * (w.to(tl.float32) * w_scale)[:, None], axis=0)
        tl.store(out_row + j, mixed, mask=valid)
    # Dependents launch as the last programs finish: a waiting selection CTA holds a whole SM.
    tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _score_windows(
    Q,
    W,
    POOL,
    BT,
    VIS,
    OUT,
    w_row_stride,
    slot_stride,
    bt_stride,
    num_pools_max,
    q_scale,
    w_scale,
    BP: tl.constexpr,
    R: tl.constexpr,
):
    # A verify window reads one set of keys. Each row keeps its own
    # tensor-core dot and 32-head reduction. Selection ignores the suffix
    # between the current row's length and the final row's length.
    r = tl.program_id(0) * R
    j0 = tl.program_id(1) * BP
    tl.extra.cuda.gdc_wait()
    vis = tl.load(VIS + r + R - 1).to(tl.int32)
    num = tl.minimum(vis // 4, num_pools_max)
    if j0 >= num:
        return
    for start in tl.range(j0, num, tl.num_programs(1) * BP, num_stages=2):
        j = start + tl.arange(0, BP)
        d = tl.arange(0, 128)
        h = tl.arange(0, 32)
        valid = j < num
        slots = tl.load(BT + r * bt_stride + j // 8, mask=valid, other=0)
        keys = tl.load(
            POOL + slots[:, None] * slot_stride + (j % 8)[:, None] * (4 * 384) + 256 + d[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        for i in tl.static_range(R):
            q = tl.load(Q + ((r + i) * 32 + h[:, None]) * 128 + d[None, :])
            w = tl.load(W + (r + i) * w_row_stride + h)
            scores = tl.dot(q, tl.trans(keys), input_precision="ieee")
            res = tl.sum(
                tl.maximum(scores * q_scale, 0.0) * (w.to(tl.float32) * w_scale)[:, None], axis=0
            )
            tl.store(OUT + (r + i) * num_pools_max + j, res, mask=valid)
    tl.extra.cuda.gdc_launch_dependents()


class KpoolScore(OpWrapper):
    """``q`` BF16 ``[N, H, head_dim]`` (contiguous), ``weights`` ``[N, H]`` (any strides) ->
    FP32 ``[N, num_pools_max]`` pool scores.

    Row ``r`` reads block table ``r`` and sees ``kv_lens[r]`` positions: columns ``[0,
    kv_lens[r] // kpool)`` are its scores; the other columns are unspecified (the graph reserves
    the width of the longest possible history, and ``kpool_select`` reads no column past a row's
    complete pools). A ``window`` groups consecutive rows of one table in position order.
    The four-row kernel loads the last row's complete pool keys for all four rows.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    # The indexer has 32 heads of 128 and scores pools of 4 over 32-token blocks. The tables
    # are 4,100 pages wide, so the capacity is num_pools_max = 32,800 pools. The cells give the
    # requests' KV length after the step; a verify step scores its rows on per-row copies of
    # the generation tables (`GenerationRows.tables`).
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="MTP-3 verify of one 13K-token request",
            spec=dict(requests=1, tokens=4, kv=13312),
        ),
        Cell(
            why="MTP-3 verify of eight 13K-token requests",
            spec=dict(requests=8, tokens=4, kv=13312),
        ),
        Cell(
            why="MTP-3 verify of 64 requests, the largest CUDA-graph batch",
            spec=dict(requests=64, tokens=4, kv=13312),
        ),
        Cell(
            why="single-token decode of eight 13K-token requests",
            spec=dict(requests=8, tokens=1, kv=13312),
        ),
        Cell(
            why="empty history and a score width smaller than a suffix tile",
            spec=dict(requests=1, tokens=1, kv=0, pages=7, slots=4),
        ),
        Cell(
            why="one row: an MTP draft step of one 13K-token request",
            spec=dict(requests=1, tokens=1, kv=13312),
        ),
    )

    note = """
    The target scores its generation rows here (`MlaLayer.generation_partial`); packed context
    rows are scored by `kpool_score_fp8`.

    Only BF16 queries and BF16 pool keys: the dot reads both as BF16, so an FP32 query would
    be rounded to BF16 silently. `is_valid` refuses it.
    """

    def __call__(
        self,
        q: torch.Tensor,
        weights: torch.Tensor,
        index_pool: torch.Tensor,
        block_tables: torch.Tensor,
        kv_lens: torch.Tensor,
        tokens_per_block: int,
        *,
        num_pools_max: int,
        head_dim: int,
        kpool: int,
        q_scale: float,
        w_scale: float,
        window: int = 1,
    ) -> torch.Tensor:
        n, num_heads, hd = q.shape
        if hd != head_dim:
            raise ValueError(f"kpool_score: q head_dim {hd} != {head_dim}")
        out = torch.empty(n, num_pools_max, dtype=torch.float32, device=q.device)
        if not n or not num_pools_max:
            return out
        bp = 64
        if (
            window == 4
            and 24 < n <= 32
            and n % window == 0
            and num_heads == 32
            and hd == 128
            and tokens_per_block == 32
            and kpool == 4
            and block_tables.dtype == torch.int64
            and index_pool.stride(1) == 384
            and weights.stride(1) == 1
            and num_pools_max >= 128 * bp
        ):
            _score_windows[(n // window, 128)](
                q,
                weights,
                index_pool,
                block_tables,
                kv_lens,
                out,
                weights.stride(0),
                index_pool.stride(0),
                block_tables.stride(0),
                num_pools_max,
                q_scale,
                w_scale,
                bp,
                window,
                num_warps=2,
                launch_pdl=get_env_enable_pdl(),
            )
            return out
        # Small batches need more concurrent tiles per row to fill the GPU.
        lanes = min(
            triton.cdiv(num_pools_max, bp),
            max(64 if n <= 32 else 16, triton.cdiv(_LANE_PROGRAMS, n)),
        )
        _kpool_score_kernel[(n, lanes)](
            q,
            weights,
            index_pool,
            block_tables,
            kv_lens,
            out,
            weights.stride(0),
            weights.stride(1),
            index_pool.stride(0),
            index_pool.stride(1),
            block_tables.stride(0),
            tokens_per_block,
            num_pools_max,
            q_scale,
            w_scale,
            HD=head_dim,
            KPOOL=kpool,
            H=num_heads,
            HP=max(16, triton.next_power_of_2(num_heads)),
            BP=bp,
            num_warps=2,
            launch_pdl=n <= _PDL_MAX_ROWS and get_env_enable_pdl(),
        )
        return out

    def reference(
        self,
        q: torch.Tensor,
        weights: torch.Tensor,
        index_pool: torch.Tensor,
        block_tables: torch.Tensor,
        kv_lens: torch.Tensor,
        tokens_per_block: int,
        *,
        num_pools_max: int,
        head_dim: int,
        kpool: int,
        q_scale: float,
        w_scale: float,
        window: int = 1,
    ) -> torch.Tensor:
        """The scores in FP32 from the BF16 operands; every invisible column (unspecified in the op) is
        the FP32 minimum here."""
        n = q.shape[0]
        dev = q.device
        out = torch.full((n, num_pools_max), FP32_MIN, dtype=torch.float32, device=dev)
        if n == 0:
            return out
        table = torch.arange(n, device=dev)
        pools = (kv_lens.long() // kpool).clamp(max=num_pools_max)
        pool_keys = index_pool[:, :, 2 * head_dim : 3 * head_dim]
        chunk = 32
        for r0 in range(0, n, chunk):
            rows = slice(r0, min(r0 + chunk, n))
            width = int(pools[rows].max())
            if width == 0:
                continue
            first = torch.arange(width, device=dev) * kpool
            slot = block_tables[table[rows, None], (first // tokens_per_block)[None, :]]
            keys = pool_keys[slot.long(), (first % tokens_per_block)[None, :]].float()
            with true_fp32_matmul():
                dots = torch.einsum("rhd,rpd->rhp", q[rows].float(), keys)
            mixed = (dots * q_scale).relu() * (weights[rows].float() * w_scale)[:, :, None]
            scores = mixed.sum(dim=1)
            col = torch.arange(width, device=dev)
            out[rows, :width] = torch.where(col < pools[rows, None], scores, FP32_MIN)
        return out

    def is_valid(
        self,
        q: torch.Tensor,
        weights: torch.Tensor,
        index_pool: torch.Tensor,
        block_tables: torch.Tensor,
        kv_lens: torch.Tensor,
        tokens_per_block: int,
        *,
        num_pools_max: int,
        head_dim: int,
        kpool: int,
        q_scale: float,
        w_scale: float,
        window: int = 1,
    ) -> None:
        if window > 1:
            assert q.shape[0] % window == 0
            tables = block_tables.view(-1, window, block_tables.shape[1])
            assert bool((tables == tables[:, :1]).all())
            assert bool((kv_lens.view(-1, window).diff(dim=1) == 1).all())
        assert q.dtype == torch.bfloat16 and index_pool.dtype == torch.bfloat16, (
            f"the dot reads q and the pool keys as BF16; got {q.dtype}, {index_pool.dtype}"
        )
        # The kernel reads q at r * H * head_dim + h * head_dim + d.
        assert q.dim() == 3 and q.is_contiguous(), f"q must be a contiguous [N, H, D]; {q.stride()}"
        n, num_heads, _ = q.shape
        assert head_dim & (head_dim - 1) == 0, f"head_dim {head_dim} must be a power of two"
        assert weights.shape == (n, num_heads)
        assert index_pool.dim() == 3 and index_pool.stride(2) == 1
        assert index_pool.shape[1] == tokens_per_block and index_pool.shape[2] >= 3 * head_dim
        assert block_tables.dim() == 2 and block_tables.stride(1) == 1
        assert kv_lens.shape == (n,)
        if n == 0:
            return
        # Row r reads table r.
        assert block_tables.stride(0) == 0 or block_tables.shape[0] >= n
        widest = int(kv_lens.max())
        # A row with more pools than num_pools_max loses the rest without a sign.
        assert widest // kpool <= num_pools_max, f"{widest // kpool} pools > {num_pools_max}"
        assert widest <= block_tables.shape[1] * tokens_per_block, (
            f"a visible length of {widest} exceeds the tables' "
            f"{block_tables.shape[1] * tokens_per_block} positions"
        )


kpool_score = KpoolScore()

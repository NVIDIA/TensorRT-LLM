# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ergo's per-head RMS norm of q and k, in place on the fused qkv projection.

A row of the projection's output is this rank's q heads, then its k heads, then its v heads,
each `head_dim` wide. Every q head and every k head is normalized on its own:

    head = weight * head / rms(head)                       (eps), back to the activation dtype

with one fp32 `[head_dim]` weight for all q heads and another for all k heads. v is not read.
One program normalizes a head in one or four rows, or `heads_k` heads in four rows. This
replaces two slices, two norms, two casts and the concatenation that would rebuild the row.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ..residual.ergo_gated_residual import _start_row

# Warps per program. Each row reduces one head independently.
_HEAD_WARPS = 4


@triton.jit
def _append_e4m3(
    value,
    pool,
    table,
    ts,
    vs,
    seq,
    row,
    offs,
    KV: tl.constexpr,
    GEN_Q: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE: tl.constexpr,
):
    """`paged_kv._append_kernel`'s store of one verify row's BF16 head to its unit-scale E4M3 page."""
    request = row // GEN_Q
    length = tl.load(seq + request)
    pos = length - GEN_Q + row % GEN_Q
    # Padding has no writable page.
    if length >= GEN_Q:
        page = tl.load(table + request * ts + KV * vs + pos // PAGE).to(tl.int64)
        tl.store(
            pool + (page * PAGE + pos % PAGE) * HEAD_DIM + offs,
            tl.clamp(value.to(tl.float32), -448.0, 448.0, propagate_nan=tl.PropagateNan.ALL).to(
                tl.float8e4nv, fp_downcast_rounding="rtne"
            ),
        )


@triton.jit
def _append_rows_e4m3(
    value,
    pool,
    table,
    ts,
    vs,
    seq,
    rows,
    valid,
    offs,
    kv_head,
    KV: tl.constexpr,
    HKV: tl.constexpr,
    GEN_Q: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE: tl.constexpr,
):
    """`_append_e4m3` for a tile of verify rows (`rows` [TILE, 1]) of KV head `kv_head` of `HKV`."""
    request = rows // GEN_Q
    length = tl.load(seq + request, mask=valid, other=0)
    pos = length - GEN_Q + rows % GEN_Q
    # Padding has no writable page.
    ok = valid & (length >= GEN_Q)
    page = tl.load(table + request * ts + KV * vs + pos // PAGE, mask=ok, other=0).to(tl.int64)
    tl.store(
        pool + ((page * HKV + kv_head) * PAGE + pos % PAGE) * HEAD_DIM + offs,
        tl.clamp(value.to(tl.float32), -448.0, 448.0, propagate_nan=tl.PropagateNan.ALL).to(
            tl.float8e4nv, fp_downcast_rounding="rtne"
        ),
        mask=ok,
    )


@triton.jit
def _qk_norm_kernel(
    qkv_ptr,  # [T, ROW] activation dtype: q heads, then k heads, then v; q and k normalized in place
    weight_ptr,  # [2, HEAD_DIM] fp32: the q weight, then the k weight
    eps,
    row_stride,
    rows,
    pos_ptr,
    pos_stride,
    base,
    pool,  # APPEND: E4M3 [blocks, HKV, PAGE, HEAD_DIM] global pages
    table,  # APPEND: int32 [requests, 2, pages] K and V page tables
    ts,
    vs,
    seq,  # APPEND: int32 [requests] KV lengths including the verify rows
    TILE: tl.constexpr,
    HEADS_Q: tl.constexpr,
    HEADS: tl.constexpr,  # q heads + k heads
    HEAD_DIM: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,  # HEADS, or HEADS + HKV with APPEND
    USE_PDL: tl.constexpr = False,
    APPEND: tl.constexpr = False,
    GEN_Q: tl.constexpr = 1,
    PAGE: tl.constexpr = 32,
    HKV: tl.constexpr = 1,
):
    """Normalize the same head across a row tile. The reduction order can differ by tile size.
    APPEND: each K head's program and one more program per V head also store the verify append's
    E4M3 bytes."""
    _start_row(USE_PDL)
    pid = tl.program_id(0)
    # 64-bit after the 32-bit division: `row * row_stride` passes 2**31 elements on a long
    # prefill step.
    row = (pid // ROW_PROGRAMS).to(tl.int64)
    head = pid % ROW_PROGRAMS
    offs = tl.arange(0, HEAD_DIM)
    if APPEND and TILE > 1:
        tile_rows = row * TILE + tl.arange(0, TILE)[:, None]
        valid = tile_rows < rows
        if head >= HEADS:
            # A V head: the BF16 values the append reads.
            kv_head = head - HEADS
            value = tl.load(
                qkv_ptr + tile_rows * row_stride + (HEADS + kv_head) * HEAD_DIM + offs,
                mask=valid,
                other=0,
            )
            _append_rows_e4m3(
                value,
                pool,
                table,
                ts,
                vs,
                seq,
                tile_rows,
                valid,
                offs,
                kv_head,
                1,
                HKV,
                GEN_Q,
                HEAD_DIM,
                PAGE,
            )
        else:
            normed = _norm_head(
                qkv_ptr,
                weight_ptr,
                eps,
                row_stride,
                rows,
                pos_ptr,
                pos_stride,
                base,
                row,
                head,
                offs,
                TILE,
                HEADS_Q,
                HEAD_DIM,
            )
            if head >= HEADS_Q:
                # The append converts the BF16 head the norm stored.
                _append_rows_e4m3(
                    normed.to(tl.bfloat16),
                    pool,
                    table,
                    ts,
                    vs,
                    seq,
                    tile_rows,
                    valid,
                    offs,
                    head - HEADS_Q,
                    0,
                    HKV,
                    GEN_Q,
                    HEAD_DIM,
                    PAGE,
                )
    elif APPEND:
        if head == HEADS:
            value = tl.load(qkv_ptr + row * row_stride + HEADS * HEAD_DIM + offs)
            _append_e4m3(value, pool, table, ts, vs, seq, row, offs, 1, GEN_Q, HEAD_DIM, PAGE)
        else:
            normed = _norm_head(
                qkv_ptr,
                weight_ptr,
                eps,
                row_stride,
                rows,
                pos_ptr,
                pos_stride,
                base,
                row,
                head,
                offs,
                TILE,
                HEADS_Q,
                HEAD_DIM,
            )
            if head >= HEADS_Q:
                # The append converts the BF16 head the norm stored.
                key = normed.to(tl.bfloat16)
                _append_e4m3(key, pool, table, ts, vs, seq, row, offs, 0, GEN_Q, HEAD_DIM, PAGE)
    else:
        _norm_head(
            qkv_ptr,
            weight_ptr,
            eps,
            row_stride,
            rows,
            pos_ptr,
            pos_stride,
            base,
            row,
            head,
            offs,
            TILE,
            HEADS_Q,
            HEAD_DIM,
        )


@triton.jit
def _norm_head(
    qkv_ptr,
    weight_ptr,
    eps,
    row_stride,
    rows,
    pos_ptr,
    pos_stride,
    base,
    row,
    head,
    offs,
    TILE: tl.constexpr,
    HEADS_Q: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    STORE: tl.constexpr = True,
):
    if TILE > 1:
        row = row * TILE + tl.arange(0, TILE)[:, None]
    valid = row < rows if TILE > 1 else True
    ptr = qkv_ptr + row * row_stride + head * HEAD_DIM + offs
    x = tl.load(ptr, mask=valid, other=0).to(tl.float32)
    if TILE > 1:
        mean_square = tl.sum(x * x, axis=1)[:, None] / HEAD_DIM
    else:
        mean_square = tl.sum(x * x, axis=0) / HEAD_DIM
    which = tl.where(head < HEADS_Q, 0, HEAD_DIM)
    weight = tl.load(weight_ptr + which + offs)
    normed = x * tl.rsqrt(mean_square + eps) * weight
    if pos_ptr is not None:
        # Rotate the rounded head, as when the norm writes BF16 before RoPE reads it.
        value = normed.to(tl.bfloat16).to(tl.float32)
        if TILE > 1:
            pairs = tl.broadcast_to((offs ^ 1)[None, :], (TILE, HEAD_DIM))
            partner = tl.gather(value, pairs, 1)
        else:
            partner = tl.gather(value, offs ^ 1, 0)
        pair = (offs // 2).to(tl.float32)
        pos = tl.load(pos_ptr + row * pos_stride, mask=valid, other=0).to(tl.float32)
        log_base = tl.inline_asm_elementwise(
            "lg2.approx.f32 $0, $1;", "=f,f", [base], dtype=tl.float32, is_pure=True, pack=1
        )
        exponent = pair * (log_base * (-2.0 / HEAD_DIM))
        freq = tl.inline_asm_elementwise(
            "ex2.approx.f32 $0, $1;", "=f,f", [exponent], dtype=tl.float32, is_pure=True, pack=1
        )
        theta = pos * freq
        cos = tl.inline_asm_elementwise(
            "cos.approx.f32 $0, $1;", "=f,f", [theta], dtype=tl.float32, is_pure=True, pack=1
        )
        sin = tl.inline_asm_elementwise(
            "sin.approx.f32 $0, $1;", "=f,f", [theta], dtype=tl.float32, is_pure=True, pack=1
        )
        # Round the partner product separately; contract only the cosine product and sum.
        ps = tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            [partner, sin],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        normed = tl.fma(value, cos, tl.where((offs & 1) == 1, ps, -ps))
    if STORE:
        tl.store(ptr, normed, mask=valid)
    return normed


@triton.jit
def _qk_norm_group_kernel(
    qkv_ptr,
    weight_ptr,
    eps,
    row_stride,
    rows,
    pos_ptr,
    pos_stride,
    base,
    TILE: tl.constexpr,
    HEADS_Q: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """`_norm_head`'s math for GROUP heads of a TILE-row tile, all q or all k. A program
    computes the rotation angles once and keeps the next heads' loads in flight."""
    _start_row(USE_PDL)
    row = tl.program_id(0).to(tl.int64) * TILE + tl.arange(0, TILE)[:, None]
    first = tl.program_id(1) * GROUP
    valid = row < rows
    offs = tl.arange(0, HEAD_DIM)
    ptr = qkv_ptr + row * row_stride + first * HEAD_DIM + offs
    weight = tl.load(weight_ptr + tl.where(first < HEADS_Q, 0, HEAD_DIM) + offs)
    if pos_ptr is not None:
        pairs = tl.broadcast_to((offs ^ 1)[None, :], (TILE, HEAD_DIM))
        pair = (offs // 2).to(tl.float32)
        pos = tl.load(pos_ptr + row * pos_stride, mask=valid, other=0).to(tl.float32)
        log_base = tl.inline_asm_elementwise(
            "lg2.approx.f32 $0, $1;", "=f,f", [base], dtype=tl.float32, is_pure=True, pack=1
        )
        exponent = pair * (log_base * (-2.0 / HEAD_DIM))
        freq = tl.inline_asm_elementwise(
            "ex2.approx.f32 $0, $1;", "=f,f", [exponent], dtype=tl.float32, is_pure=True, pack=1
        )
        theta = pos * freq
        cos = tl.inline_asm_elementwise(
            "cos.approx.f32 $0, $1;", "=f,f", [theta], dtype=tl.float32, is_pure=True, pack=1
        )
        sin = tl.inline_asm_elementwise(
            "sin.approx.f32 $0, $1;", "=f,f", [theta], dtype=tl.float32, is_pure=True, pack=1
        )
    # Up to three heads ahead: a head's load is otherwise one round trip per head.
    ahead_1 = tl.load(ptr, mask=valid, other=0)
    ahead_2 = tl.load(ptr + HEAD_DIM, mask=valid, other=0) if GROUP > 1 else ahead_1
    ahead_3 = tl.load(ptr + 2 * HEAD_DIM, mask=valid, other=0) if GROUP > 2 else ahead_1
    for head in tl.static_range(GROUP):
        x = ahead_1.to(tl.float32)
        ahead_1 = ahead_2
        ahead_2 = ahead_3
        if head + 3 < GROUP:
            ahead_3 = tl.load(ptr + (head + 3) * HEAD_DIM, mask=valid, other=0)
        mean_square = tl.sum(x * x, axis=1)[:, None] / HEAD_DIM
        normed = x * tl.rsqrt(mean_square + eps) * weight
        if pos_ptr is not None:
            value = normed.to(tl.bfloat16).to(tl.float32)
            partner = tl.gather(value, pairs, 1)
            ps = tl.inline_asm_elementwise(
                "mul.rn.f32 $0, $1, $2;",
                "=f,f,f",
                [partner, sin],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
            normed = tl.fma(value, cos, tl.where((offs & 1) == 1, ps, -ps))
        tl.store(ptr + head * HEAD_DIM, normed, mask=valid)


class ErgoQkNorm(OpWrapper):
    """`qkv` `[T, (heads_q + heads_k + heads_v) * head_dim]` in the activation dtype,
    `qk_weight` `[2, head_dim]` fp32 (the q weight, then the k weight) -> `qkv`, its q and k
    heads normalized in place and, if positions are supplied, rotated in adjacent pairs after BF16 rounding."""

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="a local TP16 layer with a replicated KV head",
            spec=dict(tokens=9, heads_q=4, heads_k=1, heads_v=1, head_dim=128, rotate=True),
        ),
        Cell(
            why="a local attention layer on a TP8 rank: normalize and rotate the verify rows",
            spec=dict(tokens=27, heads_q=8, heads_k=1, heads_v=1, head_dim=128, rotate=True),
        ),
        Cell(
            why="a prefill step on a TP4 rank: 16 q heads and 2 KV heads of 128",
            spec=dict(tokens=257, heads_q=16, heads_k=2, heads_v=2, head_dim=128),
        ),
        Cell(
            why="one decode token under attention DP: all 64 q heads and 8 KV heads",
            spec=dict(tokens=1, heads_q=64, heads_k=8, heads_v=8, head_dim=128),
        ),
        Cell(
            why="a TP8 rank: 8 q heads and one KV head",
            spec=dict(tokens=9, heads_q=8, heads_k=1, heads_v=1, head_dim=128),
        ),
        Cell(
            why="a captured TP8 local layer launched after its projection with PDL",
            spec=dict(
                tokens=36, heads_q=8, heads_k=1, heads_v=1, head_dim=128, rotate=True, pdl=True
            ),
        ),
        Cell(
            why="a partial four-row tile in DEP16 verification",
            spec=dict(
                tokens=45,
                heads_q=64,
                heads_k=8,
                heads_v=8,
                head_dim=128,
                rotate=True,
                group_rows=True,
            ),
        ),
        Cell(
            why="a DEP8 context global layer: one program per four-row tile and k-head group",
            spec=dict(
                tokens=1_026,
                heads_q=64,
                heads_k=8,
                heads_v=8,
                head_dim=128,
                group_rows=True,
                head_groups=True,
            ),
        ),
        Cell(
            why="a DEP8 context local layer: each k-head group of a four-row tile also rotates",
            spec=dict(
                tokens=47,
                heads_q=64,
                heads_k=8,
                heads_v=8,
                head_dim=128,
                rotate=True,
                group_rows=True,
                head_groups=True,
            ),
        ),
    )

    note = """
    In place: the caller's tensor is the result, and the v heads are never touched. `head_dim`
    must be a power of two, which is what a program loads without a mask. `head_groups` (with
    `group_rows`) runs one program per four-row tile and `heads_k` heads. It writes the same
    bits as one program per head and tile.
    """

    def __call__(
        self,
        qkv: torch.Tensor,
        qk_weight: torch.Tensor,
        eps: float,
        heads_q: int,
        heads_k: int,
        head_dim: int,
        *,
        position_ids: torch.Tensor | None = None,
        base: float = 1_000_000.0,
        group_rows: bool = False,
        enable_pdl: bool = False,
        head_groups: bool = False,
    ) -> torch.Tensor:
        heads = heads_q + heads_k
        tile = 4 if group_rows else 1
        if head_groups:
            # The q heads in groups of heads_k, then the k heads.
            _qk_norm_group_kernel[(triton.cdiv(qkv.shape[0], tile), heads // heads_k)](
                qkv,
                qk_weight,
                eps,
                qkv.stride(0),
                qkv.shape[0],
                position_ids,
                position_ids.stride(0) if position_ids is not None else 0,
                base,
                TILE=tile,
                HEADS_Q=heads_q,
                GROUP=heads_k,
                HEAD_DIM=head_dim,
                USE_PDL=enable_pdl,
                launch_pdl=enable_pdl,
                num_warps=_HEAD_WARPS,
            )
            return qkv
        _qk_norm_kernel[(triton.cdiv(qkv.shape[0], tile) * heads,)](
            qkv,
            qk_weight,
            eps,
            qkv.stride(0),
            qkv.shape[0],
            position_ids,
            position_ids.stride(0) if position_ids is not None else 0,
            base,
            None,
            None,
            0,
            0,
            None,
            TILE=tile,
            HEADS_Q=heads_q,
            HEADS=heads,
            HEAD_DIM=head_dim,
            ROW_PROGRAMS=heads,
            USE_PDL=enable_pdl,
            launch_pdl=enable_pdl,
            num_warps=_HEAD_WARPS,
        )
        return qkv

    def reference(
        self,
        qkv: torch.Tensor,
        qk_weight: torch.Tensor,
        eps: float,
        heads_q: int,
        heads_k: int,
        head_dim: int,
        *,
        position_ids: torch.Tensor | None = None,
        base: float = 1_000_000.0,
        group_rows: bool = False,
        enable_pdl: bool = False,
        head_groups: bool = False,
    ) -> torch.Tensor:
        """Normalize each Q and K head in FP64, then round to the input dtype.

        With position IDs, apply RoPE in FP64 to the rounded values and round again.
        Return a new tensor without modifying ``qkv``.
        """
        tokens = qkv.shape[0]
        q_end, k_end = heads_q * head_dim, (heads_q + heads_k) * head_dim

        def norm(block: torch.Tensor, heads: int, weight: torch.Tensor) -> torch.Tensor:
            x = block.reshape(tokens, heads, head_dim).double()
            x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight.double()
            x = x.to(qkv.dtype)
            if position_ids is not None:
                pairs = torch.arange(0, head_dim, 2, device=qkv.device, dtype=torch.float64)
                theta = position_ids.double()[:, None, None] * base ** (-pairs / head_dim)
                even, odd = x.double()[..., 0::2], x.double()[..., 1::2]
                cs, sn = theta.cos(), theta.sin()
                x = torch.stack((even * cs - odd * sn, odd * cs + even * sn), -1).to(qkv.dtype)
            return x.reshape(tokens, heads * head_dim)

        return torch.cat(
            [
                norm(qkv[:, :q_end], heads_q, qk_weight[0]),
                norm(qkv[:, q_end:k_end], heads_k, qk_weight[1]),
                qkv[:, k_end:],
            ],
            dim=1,
        )

    def is_valid(
        self,
        qkv: torch.Tensor,
        qk_weight: torch.Tensor,
        eps: float,
        heads_q: int,
        heads_k: int,
        head_dim: int,
        *,
        position_ids: torch.Tensor | None = None,
        base: float = 1_000_000.0,
        group_rows: bool = False,
        enable_pdl: bool = False,
        head_groups: bool = False,
    ) -> None:
        assert qkv.dim() == 2 and qkv.stride(1) == 1, "qkv is [T, row] with dense rows"
        assert not head_groups or (group_rows and heads_q % heads_k == 0), (
            "head groups keep the four-row tile and never mix q and k heads"
        )
        assert qkv.shape[0] <= 1 or qkv.stride(0) >= qkv.shape[1], (
            "rows do not overlap: a program writes its head while the others read theirs"
        )
        assert qkv.shape[1] >= (heads_q + heads_k) * head_dim, (
            "a row holds the q heads, then the k heads, before anything else"
        )
        assert qk_weight.dtype == torch.float32 and qk_weight.shape == (2, head_dim), (
            "qk_weight is fp32 [2, head_dim]: the q weight, then the k weight"
        )
        assert qk_weight.is_contiguous(), (
            "the kernel reads the k weight head_dim after the q weight"
        )
        assert head_dim & (head_dim - 1) == 0, "head_dim is a power of two"
        if group_rows:
            assert (heads_q, heads_k, head_dim, qkv.dtype) == (64, 8, 128, torch.bfloat16)
        if position_ids is not None:
            assert position_ids.shape == (qkv.shape[0],) and position_ids.device == qkv.device
            assert position_ids.dtype in (torch.int32, torch.int64)
            assert qkv.dtype == torch.bfloat16 and head_dim == 128 and base > 0


class ErgoQkNormAppend(OpWrapper):
    """`ergo_qk_norm` of a global layer's verify rows (no positions) that also appends their K and
    V heads, as unit-scale E4M3, to the pages in the same launch: the values of the norm, then
    `ergo_append_kv`. One KV head normalizes one row per program, eight KV heads four rows."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(why="a TP8 rank: one KV head, one verify block", spec=dict(heads_q=8, lengths=(35,))),
        Cell(
            why="a TP8 rank: single-token rows beside an inactive lane",
            spec=dict(heads_q=8, lengths=(521, 0, 1), width=1),
        ),
        Cell(why="a DEP16 rank: one verify block of eight KV heads", spec=dict(lengths=(9,))),
        Cell(
            why="four-row tiles across requests and a padding request",
            spec=dict(lengths=(100, 4, 33, 40, 9)),
        ),
        Cell(
            why="twelve requests whose rows cross page boundaries",
            spec=dict(lengths=tuple(33 + i for i in range(12))),
        ),
    )

    def __call__(
        self,
        qkv: torch.Tensor,
        qk_weight: torch.Tensor,
        eps: float,
        heads_q: int,
        pool: torch.Tensor,
        table: torch.Tensor,
        lengths: torch.Tensor,
        *,
        width: int,
        enable_pdl: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        heads_kv = pool.shape[1]
        heads = heads_q + heads_kv
        # Several KV heads append from the four-row tiles of `ergo_qk_norm(group_rows=True)`.
        tile = 1 if heads_kv == 1 else 4
        _qk_norm_kernel[(triton.cdiv(qkv.shape[0], tile) * (heads + heads_kv),)](
            qkv,
            qk_weight,
            eps,
            qkv.stride(0),
            qkv.shape[0],
            None,
            0,
            1_000_000.0,
            pool,
            table,
            table.stride(0),
            table.stride(1),
            lengths,
            TILE=tile,
            HEADS_Q=heads_q,
            HEADS=heads,
            HEAD_DIM=pool.shape[-1],
            ROW_PROGRAMS=heads + heads_kv,
            USE_PDL=enable_pdl,
            APPEND=True,
            GEN_Q=width,
            PAGE=pool.shape[2],
            HKV=heads_kv,
            launch_pdl=enable_pdl,
            num_warps=_HEAD_WARPS,
        )
        return qkv, pool

    def reference(
        self,
        qkv: torch.Tensor,
        qk_weight: torch.Tensor,
        eps: float,
        heads_q: int,
        pool: torch.Tensor,
        table: torch.Tensor,
        lengths: torch.Tensor,
        *,
        width: int,
        enable_pdl: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The normalized rows and a new pool with their K and V appended."""
        from .ergo_paged_kv import ergo_append_kv

        normed = ergo_qk_norm.reference(qkv, qk_weight, eps, heads_q, pool.shape[1], pool.shape[-1])
        none = lengths.new_zeros(0)
        appended = ergo_append_kv.reference(
            normed,
            pool,
            table,
            lengths,
            lengths.new_zeros(1),
            none,
            none,
            context_rows=0,
            gen_q=width,
            max_q=width,
        )
        return normed, appended

    def is_valid(
        self,
        qkv: torch.Tensor,
        qk_weight: torch.Tensor,
        eps: float,
        heads_q: int,
        pool: torch.Tensor,
        table: torch.Tensor,
        lengths: torch.Tensor,
        *,
        width: int,
        enable_pdl: bool = False,
    ) -> None:
        from .ergo_paged_kv import ergo_append_kv

        heads_kv, head_dim = pool.shape[1], pool.shape[-1]
        ergo_qk_norm.is_valid(
            qkv, qk_weight, eps, heads_q, heads_kv, head_dim, group_rows=heads_kv > 1
        )
        assert heads_kv in (1, 8) and qkv.shape[1] == (heads_q + 2 * heads_kv) * head_dim
        # The append of `reference`: pool and table layout, page ids and lengths within them.
        none = lengths.new_zeros(0)
        ergo_append_kv.is_valid(
            qkv,
            pool,
            table,
            lengths,
            lengths.new_zeros(1),
            none,
            none,
            context_rows=0,
            gen_q=width,
            max_q=width,
        )


ergo_qk_norm = ErgoQkNorm()
ergo_qk_norm_append = ErgoQkNormAppend()

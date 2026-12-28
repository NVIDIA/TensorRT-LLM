# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CSA2 sparse attention of the SM120 ModelCore: the rows each query attends, dequantized to BF16, then FlashInfer's
FA2 batch prefill over one-row pages, with the attention sink folded in from the returned LSE.

This is the path the V1 code runs on SM120 (`CSA2FlashInfer` in `attention/backends/sparse/csa2/backend.py`, the
compute backend `select_csa2_backend` picks for SM120): selected rows staged to BF16, FA2 prefill (`backend="fa2"`,
a custom mask, split-KV disabled, the non-graph scheduler) over them, and the sink restored by
`out * sigmoid(lse * ln 2 - sink)` (FA2's LSE is base 2; a sink adds `exp(sink)` to the softmax denominator and a
zero value). Every query reads its own rows: the SWA window (`swa_rows`, flat rows of the layer's packed SWA pool,
-1 none) and, on a compressed layer, the index top-k selections (`topk`, compressed positions, -1 none) mapped
through the owner's GLOBAL page table into its packed main pool (as stock's `_map_global_slots`: -1 at or past the
row's visible length or on an unmapped page).

Two entries, one per kind of step:

- `csa2_fa2_decode` (generation steps, CUDA-graph safe): the bank is every row of every query
  (`[n * width, 512]`, `width = 128 + k`), gathered and dequantized in one launch per pool (the engine's SIMT CuTe
  DSL `gather_dequant_rows`), page `i * width + c` is query `i`'s column `c`. No host sync: the plan is fixed per
  step shape and only its page indices and mask are rewritten.
- `csa2_fa2_context` (context chunks, eager): consecutive queries read largely the same rows (overlapping windows,
  one request's compressed prefix), so the bank is the step's distinct rows (`torch.unique`, a host sync) and the
  page indices point into it; a ~8k-row chunk then stages tens of MB instead of `n * 640` KB.

`csa2_fa2_plan` (a setup helper, not an entry) builds the FlashInfer plan of one step geometry `(rows, heads,
width, scale)` eagerly; the caller keeps it (a captured graph replays its buffers) and passes it to every call of
that geometry. The FA2 plan's geometry is fixed (one query per batch entry, `width` one-row pages each); the op
writes each call's page indices into the plan's index buffer and its validity into the plan's packed mask buffer,
in place.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

HEAD_DIM, SWA_ROW, MAIN_ROW, WINDOW = 512, 528, 288, 128
_LN2 = math.log(2.0)
_WORKSPACE_BYTES = 8 << 20  # FA2's float workspace: unused with split-KV disabled (stock's size)


@dataclass
class Csa2Fa2Plan:
    """A planned FlashInfer FA2 paged prefill of `rows` queries of `heads` heads, each over `width` one-row pages.

    `indices` (int32 `[rows * width]`) and `mask` (uint8 `[rows * width // 8]`, FA2's packed little-endian custom
    mask) are the wrapper's own buffers: the op rewrites them before every launch."""

    wrapper: Any
    indices: torch.Tensor
    mask: torch.Tensor
    rows: int
    heads: int
    width: int
    scale: float


def csa2_fa2_workspace(device) -> torch.Tensor:
    """FA2's float workspace (one per device; plans on one stream share it)."""
    return torch.empty(_WORKSPACE_BYTES, dtype=torch.uint8, device=device)


def csa2_fa2_plan(
    rows: int, heads: int, width: int, scale: float, workspace: torch.Tensor
) -> Csa2Fa2Plan:
    """Plan FA2 for `rows` queries of `heads` heads over `width` one-row pages each (a setup helper: host planning,
    eager only). As stock's `CSA2FlashInfer.run_shared`: `backend="fa2"`, no CUDA-graph scheduler (FA2's graph-mode
    scheduler pads CTAs that `disable_split_kv` leaves unmasked), split-KV disabled; the plan's buffers never resize,
    so `run` replays under capture."""
    from flashinfer.prefill import BatchPrefillWithPagedKVCacheWrapper

    assert rows > 0 and width > 0 and width % 8 == 0, (
        "one query per batch entry, a byte-aligned mask row"
    )
    dev = workspace.device
    with torch.cuda.device(dev):
        assert not torch.cuda.is_current_stream_capturing(), (
            "plan an attention geometry on an eager step"
        )
        qo = torch.arange(rows + 1, dtype=torch.int32)
        wrapper = BatchPrefillWithPagedKVCacheWrapper(
            workspace, kv_layout="NHD", backend="fa2", use_cuda_graph=False
        )
        wrapper.plan(
            qo,
            qo * width,
            torch.arange(rows * width, dtype=torch.int32, device=dev),
            torch.ones(rows, dtype=torch.int32),
            heads,
            1,
            HEAD_DIM,
            1,
            head_dim_vo=HEAD_DIM,
            # plan() packs the bool mask into its own byte buffer (with byte offsets per query); the op updates that
            # buffer, as stock does (a pre-packed mask would keep bit offsets)
            custom_mask=torch.ones(rows * width, dtype=torch.bool, device=dev),
            causal=False,
            pos_encoding_mode="NONE",
            sm_scale=scale,
            q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16,
            disable_split_kv=True,
        )
    return Csa2Fa2Plan(
        wrapper,
        wrapper._paged_kv_indices_buf,
        wrapper._custom_mask_buf,
        rows,
        heads,
        width,
        float(scale),
    )


def _pack_mask(valid: torch.Tensor) -> torch.Tensor:
    """bool `[n, width]` -> FA2's little-endian packed rows (bit `j` of byte `b` is column `8 b + j`)."""
    n, width = valid.shape
    bits = valid.view(n, width // 8, 8).to(torch.int32)
    shifts = torch.arange(8, device=valid.device, dtype=torch.int32)
    return (bits << shifts).sum(-1).to(torch.uint8).flatten()


def _main_rows(
    topk: torch.Tensor, table: torch.Tensor, rid: torch.Tensor, visible: torch.Tensor, ratio: int
) -> torch.Tensor:
    """Flat main-pool rows of the selections `topk [n, k]` (compressed positions): `table[rid, p // rpp] * rpp +
    p % rpp` with `rpp = 128 // ratio`; -1 for a -1 selection, at or past the row's visible length, past the table or
    on an unmapped page (stock's `_map_global_slots`)."""
    rpp = WINDOW // ratio
    p = topk.long()
    blk = torch.div(p, rpp, rounding_mode="floor")
    inside = (p >= 0) & (p < visible.long().unsqueeze(-1)) & (blk < table.shape[1])
    page = table[rid.long().unsqueeze(-1).expand_as(p), blk.clamp(0, table.shape[1] - 1)].long()
    return torch.where(inside & (page >= 0), page * rpp + (p - blk * rpp), -1)


def _attend(q, sink, bank, indices, valid, plan: Csa2Fa2Plan) -> torch.Tensor:
    """FA2 over `bank` (bf16 `[pages, 512]`): query `i` reads pages `indices[i]` where `valid[i]`; then the sink."""
    plan.indices.copy_(indices.reshape(-1))
    plan.mask.copy_(_pack_mask(valid))
    pages = bank.view(-1, 1, 1, HEAD_DIM)
    with torch.cuda.device(q.device):
        out, lse = plan.wrapper.run(q.contiguous(), (pages, pages), return_lse=True)
    keep = torch.sigmoid(lse.float() * _LN2 - sink.float()[None, :])
    out = out.float() * keep[..., None]
    # a query without a row reads only the sink, whose value is zero
    return torch.where(valid.any(-1)[:, None, None], out, 0.0).to(torch.bfloat16)


def _reference(
    q, sink, swa_pool, swa_rows, main_pool, main_table, topk, visible, rid, ratio, scale
):
    """fp32 softmax attention over the dequantized rows, the sink in the denominator (a zero value), in row blocks."""
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_pack_rows import (
        csa2_unpack_rows,
    )

    n, heads, _ = q.shape
    out = torch.zeros(n, heads, HEAD_DIM, dtype=torch.bfloat16, device=q.device)
    rows_main = None
    if topk is not None:
        rpp = WINDOW // ratio
        p = topk.long()
        blk = p // rpp
        ok = (p >= 0) & (p < visible.long()[:, None]) & (blk < main_table.shape[1])
        page = main_table.long()[
            rid.long()[:, None].expand_as(p), blk.clamp(0, main_table.shape[1] - 1)
        ]
        rows_main = torch.where(ok & (page >= 0), page * rpp + p % rpp, -1)
    swa_flat = swa_pool.reshape(-1, SWA_ROW)
    main_flat = None if main_pool is None else main_pool.reshape(-1, MAIN_ROW)
    s32 = sink.float()
    for lo in range(0, n, 128):
        hi = min(lo + 128, n)
        r = swa_rows[lo:hi]
        kv = csa2_unpack_rows.reference(swa_flat[r.clamp_min(0)], "swa", torch.float32)
        valid = r >= 0
        if rows_main is not None:
            m = rows_main[lo:hi]
            kv = torch.cat(
                [kv, csa2_unpack_rows.reference(main_flat[m.clamp_min(0)], "main", torch.float32)],
                1,
            )
            valid = torch.cat([valid, m >= 0], 1)
        s = torch.einsum("nhd,nkd->nhk", q[lo:hi].float(), kv) * scale
        s = s.masked_fill(~valid[:, None, :], float("-inf"))
        mx = torch.maximum(s.amax(-1, keepdim=True), s32[None, :, None])
        p = (s - mx).exp()
        den = p.sum(-1, keepdim=True) + (s32[None, :, None] - mx).exp()
        out[lo:hi] = (torch.einsum("nhk,nkd->nhd", p, kv) / den).to(torch.bfloat16)
    return out


def _is_valid(
    q, sink, swa_pool, swa_rows, main_pool, main_table, topk, visible, rid, ratio, scale, plan
):
    assert q.dim() == 3 and q.dtype == torch.bfloat16 and q.shape[2] == HEAD_DIM, (
        "q is bf16 [n, heads, 512]"
    )
    n, heads = q.shape[:2]
    assert sink.shape == (heads,), "one sink per head"
    assert swa_pool.dtype == torch.uint8 and swa_pool.shape[-1] == SWA_ROW, (
        "packed SWA rows [..., 528] uint8"
    )
    assert swa_rows.dtype in (torch.int32, torch.int64) and swa_rows.shape == (n, WINDOW), (
        "swa_rows are the [n, 128] flat SWA rows each query reads (-1 none)"
    )
    assert rid.shape == (n,) and not rid.dtype.is_floating_point
    if topk is None:
        assert main_pool is None and main_table is None, (
            "main rows without selections are silently ignored"
        )
        k = 0
    else:
        assert ratio in (1, 2), "the GLOBAL pool holds 128 // ratio rows a page"
        assert (
            main_pool is not None
            and main_pool.dtype == torch.uint8
            and main_pool.shape[-1] == MAIN_ROW
        ), "packed main rows [..., 288] uint8"
        assert (
            main_table is not None
            and main_table.dim() == 2
            and not main_table.dtype.is_floating_point
        )
        assert topk.dim() == 2 and topk.shape[0] == n and not topk.dtype.is_floating_point
        assert visible is not None and visible.shape == (n,), (
            "each query's visible compressed length"
        )
        k = topk.shape[1]
    if n:
        assert plan is not None, "a plan of the call's geometry (csa2_fa2_plan)"
        assert (plan.rows, plan.heads, plan.width) == (
            n,
            heads,
            WINDOW + k,
        ) and plan.scale == float(scale), (
            "the plan's geometry is the call's: rows, heads, 128 + selections, scale"
        )


class Csa2Fa2Decode(OpWrapper):
    """CSA2 sparse attention of a generation step (CUDA-graph safe): every query's window rows and mapped
    selections, gathered into a BF16 bank, FA2 over one-row pages, sink applied.

    `q` bf16 `[n, h, 512]` (RoPE applied), `sink` fp32 `[h]`, `swa_pool` the layer's packed SWA rows (uint8,
    `[..., 528]`) with `swa_rows` int64 `[n, 128]` (`csa2_swa_slots` reads, -1 none); on a compressed layer
    `main_pool` the owner's packed GLOBAL rows (`[..., 288]`), `main_table` its int32 page table, `topk` int32
    `[n, k]` compressed positions (-1 none), `visible` `[n]` each query's visible compressed length, `rid` its
    page-table row and `ratio` the owner's compression ratio (else those are None / 0). `plan` is
    `csa2_fa2_plan(n, h, 128 + k, scale, ...)`. Returns bf16 `[n, h, 512]`."""

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(
            why="tp4 decode (16 heads), a window-only layer (0, 1): four requests",
            spec=dict(hist=(300, 5, 1000, 127), ratio=0),
        ),
        Cell(
            why="tp4 decode, ratio 2 (layers 2-19): eight requests of 2000-30000 history, 512 selections",
            spec=dict(hist=tuple(2000 + 4000 * i for i in range(8)), ratio=2),
        ),
        Cell(
            why="tp4 decode c1, ratio 1 (layers 20-39): one request at 34k context, 512 selections",
            spec=dict(hist=(34000,), ratio=1),
        ),
        Cell(
            why="tp4 decode at the largest graph size: 128 requests, ratio 1, short and long histories",
            spec=dict(hist=tuple(100 + 260 * i for i in range(128)), ratio=1),
        ),
        Cell(
            why="tp4 decode, ratio 1: fewer visible positions than selections and an unmapped page (-1 rows)",
            spec=dict(hist=(300, 40), ratio=1, hole=True),
        ),
    )
    note = """
    FA2 rounds the probabilities to bf16 and accumulates in its own order; the dequantized rows are exact in bf16
    (an E4M3 or E2M1 value times a power-of-two or E4M3 scale has at most 4 significant bits), so the agreement with
    the fp32 reference is bf16-level (the test states the band). The bank is n * (128 + k) rows: 84 MB at 128 rows.
    """

    def __call__(
        self,
        q: torch.Tensor,
        sink: torch.Tensor,
        swa_pool: torch.Tensor,
        swa_rows: torch.Tensor,
        main_pool: Optional[torch.Tensor],
        main_table: Optional[torch.Tensor],
        topk: Optional[torch.Tensor],
        visible: Optional[torch.Tensor],
        rid: torch.Tensor,
        ratio: int,
        scale: float,
        plan: Optional[Csa2Fa2Plan],
    ) -> torch.Tensor:
        from tensorrt_llm._torch.attention.backends.sparse.csa2.kernel import gather_dequant_rows

        n = q.shape[0]
        if n == 0:
            return torch.empty_like(q)
        rows = swa_rows.long()
        bank = gather_dequant_rows(swa_pool.view(-1, SWA_ROW), rows, HEAD_DIM, "swa")
        if topk is not None:
            main = _main_rows(topk, main_table, rid, visible, ratio)
            bank = torch.cat(
                [bank, gather_dequant_rows(main_pool.view(-1, MAIN_ROW), main, HEAD_DIM, "main")], 1
            )
            rows = torch.cat([rows, main], 1)
        width = rows.shape[1]
        pages = torch.arange(n * width, dtype=torch.int32, device=q.device)
        return _attend(q, sink, bank.view(-1, HEAD_DIM), pages, rows >= 0, plan)

    def reference(
        self,
        q,
        sink,
        swa_pool,
        swa_rows,
        main_pool,
        main_table,
        topk,
        visible,
        rid,
        ratio,
        scale,
        plan,
    ) -> torch.Tensor:
        """fp32 softmax attention (sink in the denominator) over the dequantized rows of each query; `plan` is
        ignored."""
        return _reference(
            q, sink, swa_pool, swa_rows, main_pool, main_table, topk, visible, rid, ratio, scale
        )

    def is_valid(
        self,
        q,
        sink,
        swa_pool,
        swa_rows,
        main_pool,
        main_table,
        topk,
        visible,
        rid,
        ratio,
        scale,
        plan,
    ) -> None:
        _is_valid(
            q,
            sink,
            swa_pool,
            swa_rows,
            main_pool,
            main_table,
            topk,
            visible,
            rid,
            ratio,
            scale,
            plan,
        )


class Csa2Fa2Context(OpWrapper):
    """CSA2 sparse attention of a context chunk (eager): `csa2_fa2_decode`'s computation over a bank of the step's
    distinct rows (`torch.unique` of the window rows and of the mapped selections, a host sync), so a long chunk
    stages each row once. Same arguments and result as `csa2_fa2_decode`."""

    ARCHS = frozenset({Arch.SM_120})
    CELLS = (
        Cell(
            why="tp4 context (16 heads), window-only layer: a 700-row prompt from scratch",
            spec=dict(reqs=((0, 700),), ratio=0),
        ),
        Cell(
            why="tp4 context, ratio 2: two requests, 300 history + 520 rows and a fresh 200",
            spec=dict(reqs=((300, 520), (0, 200)), ratio=2),
        ),
        Cell(
            why="tp4 context, ratio 1: a 2048-row chunk after 32k positions (the ~34k-token prompt's last chunk)",
            spec=dict(reqs=((32000, 2048),), ratio=1),
        ),
        Cell(
            why="tp4 context, ratio 1: bounded-replay floors (-1 window rows), an unmapped page, a row reading nothing",
            spec=dict(reqs=((900, 100), (0, 30)), ratio=1, hole=True, empty=True),
        ),
    )
    note = "As `csa2_fa2_decode` (bf16-level agreement); the bank holds the distinct rows only."

    def __call__(
        self,
        q: torch.Tensor,
        sink: torch.Tensor,
        swa_pool: torch.Tensor,
        swa_rows: torch.Tensor,
        main_pool: Optional[torch.Tensor],
        main_table: Optional[torch.Tensor],
        topk: Optional[torch.Tensor],
        visible: Optional[torch.Tensor],
        rid: torch.Tensor,
        ratio: int,
        scale: float,
        plan: Optional[Csa2Fa2Plan],
    ) -> torch.Tensor:
        from tensorrt_llm._torch.attention.backends.sparse.csa2.kernel import gather_dequant_rows

        if q.shape[0] == 0:
            return torch.empty_like(q)
        rows = swa_rows.long()
        uniq, pages = torch.unique(rows, return_inverse=True)
        bank = gather_dequant_rows(swa_pool.view(-1, SWA_ROW), uniq, HEAD_DIM, "swa")
        if topk is not None:
            main = _main_rows(topk, main_table, rid, visible, ratio)
            uniq_m, pages_m = torch.unique(main, return_inverse=True)
            bank_m = gather_dequant_rows(main_pool.view(-1, MAIN_ROW), uniq_m, HEAD_DIM, "main")
            pages = torch.cat([pages, pages_m + bank.shape[0]], 1)
            bank = torch.cat([bank, bank_m], 0)
            rows = torch.cat([rows, main], 1)
        return _attend(q, sink, bank, pages.int(), rows >= 0, plan)

    def reference(
        self,
        q,
        sink,
        swa_pool,
        swa_rows,
        main_pool,
        main_table,
        topk,
        visible,
        rid,
        ratio,
        scale,
        plan,
    ) -> torch.Tensor:
        """`csa2_fa2_decode.reference` (the same attention); `plan` is ignored."""
        return _reference(
            q, sink, swa_pool, swa_rows, main_pool, main_table, topk, visible, rid, ratio, scale
        )

    def is_valid(
        self,
        q,
        sink,
        swa_pool,
        swa_rows,
        main_pool,
        main_table,
        topk,
        visible,
        rid,
        ratio,
        scale,
        plan,
    ) -> None:
        _is_valid(
            q,
            sink,
            swa_pool,
            swa_rows,
            main_pool,
            main_table,
            topk,
            visible,
            rid,
            ratio,
            scale,
            plan,
        )
        assert not torch.cuda.is_current_stream_capturing(), (
            "the context form syncs on its distinct rows: generation steps take csa2_fa2_decode"
        )


csa2_fa2_decode = Csa2Fa2Decode()
csa2_fa2_context = Csa2Fa2Context()

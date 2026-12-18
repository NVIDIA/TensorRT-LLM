# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Chunked-context attention of the global (NoPE) layers on the owned kernel "FUSE".

A context step of this workload is a chunk of new tokens per request on a long cached prefix
(five requests of 1,600 new tokens on 139,008 cached ones). The kernel (``_fuse_fmha``) is a
persistent, warp-specialized tcgen05 kernel: each CTA runs a static list of work units -- one
request, one KV head, 32 new tokens, i.e. the 8 query heads of the KV head x 32 tokens = 256
query rows in two 128-row warpgroups -- over the request's paged FP8 K/V in 128-key tiles 1, 2,
..., the last, then tile 0. The served context route hands it the engine preprocess's e4m3 queries
``e4m3(Q)`` -- the built-in kernel's own -- and scale words ``bmm1 = {s, c}``, ``c = s * log2 e``; the
served build (``SM32 1``) computes the softmax in FP32 as the stock sm_103a context kernel does:
exponent argument ``S * c + (POFF - m c)`` in f32 (one FFMA), one ``ex2.approx.ftz.f32`` per element,
f32 row sum. (Queries folded to ``e4m3(Q * c)`` with ``bmm1 = {s / c, 1}``, as served earlier, give
the same scores up to their rounding; the f16 build ``SM32 0`` needs ``bmm1[1] == 1``.)

Numerics (not bitwise to the trtllm-gen context or generation kernels; same formats): the queries
are the built-in's ``e4m3(Q)``, the exponent argument and 2^x are f32, P is
``e4m3(2^(x - m + log2 448))`` (the stock kernel's P scale), the row sum is f32, O is rescaled
lazily. (The former build ``SM32 0`` rounded the exponent argument toward zero to f16, used
``ex2.approx.f16x2`` and f16 row-sum partials with P ``e4m3(2^(x - m + 8))``: a narrower softmax
than the reference kernel, kept only as an A/B build flag.) P is rounded against the
running max of the tiles processed so far, so the tile order decides which keys a dominant key
coarsens (their P falls into e4m3's subnormal range or to zero): tiles 1 .. last run in the
production kernel's order, so a dominant key late in the visible range coarsens no more keys than
there, and tile 0, where an attention sink lives, runs last. The order is accuracy only; the
results are not bitwise to another order. The per-set accuracy gates live with the stage that
serves it.

``mma_k`` selects the library build: 32 = the K = 32 FP8 MMA instructions every earlier kernel
used; 64 = the sm_107a FP8 MMA with K = 64 per instruction (one QK and two PV instructions per
128-key tile). Same products, another accumulation grouping inside the tensor core: the two
builds are not bitwise equal; their errors agree to about five digits.
"""

from __future__ import annotations

import math
from typing import Sequence, Tuple

import numpy as np
import torch

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: Query heads, KV heads, head width and KV page width the kernel is built for.
HEADS, KV_HEADS, HEAD_DIM, PAGE = 128, 16, 64, 32
#: New tokens of one work unit (two 16-token Q boxes of 8 heads: 256 query rows).
UNIT_TOKENS = 32
#: Keys per KV tile.
KEY_TILE = 128
LN2 = math.log(2.0)


def tables(q_lens: Sequence[int], kv_lens: Sequence[int]) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(reqs [B, 4], units [U, 4])`` int32 on the host for requests with ``q_lens`` new tokens and
    ``kv_lens`` KV lengths (new included), queries back to back in request order.

    ``reqs[r] = (first query row, new tokens, KV length, 0)``; ``units`` are ``(request, KV head,
    first new token, 0)`` in the kernel's static order (request-major, then KV head, then 32-token
    block): CTA ``b`` of a grid of ``G`` runs units ``b, b + G, ...``. Built with numpy (once per length tuple on the
    served path: the host cost of a context step).
    """
    q = np.asarray([int(n) for n in q_lens], dtype=np.int64)
    kv = np.asarray([int(k) for k in kv_lens], dtype=np.int64)
    first = np.zeros_like(q)
    first[1:] = np.cumsum(q)[:-1]
    reqs = np.stack([first, q, kv, np.zeros_like(q)], axis=1)
    blocks = (q + UNIT_TOKENS - 1) // UNIT_TOKENS
    units = np.zeros((int(blocks.sum()) * KV_HEADS, 4), dtype=np.int64)
    units[:, 0] = np.repeat(np.arange(len(q)), blocks * KV_HEADS)
    if len(units):
        units[:, 1] = np.concatenate([np.repeat(np.arange(KV_HEADS), b) for b in blocks])
        units[:, 2] = np.concatenate(
            [np.tile(np.arange(b) * UNIT_TOKENS, KV_HEADS) for b in blocks]
        )
    return (
        torch.from_numpy(reqs.astype(np.int32)).reshape(-1, 4),
        torch.from_numpy(units.astype(np.int32)).reshape(-1, 4),
    )


class ContextFuseFmha(OpWrapper):
    """``out[t] = softmax2(q_t K_r^T * bmm1[1]) V_r * bmm2`` over request ``r``'s first
    ``kv_len_r - new_r + 1 + i`` keys, for row ``t`` = the ``i``-th new token of request ``r``;
    ``softmax2`` is the base-2 softmax (weights ``2^s`` normalized).

    ``q`` is ``[tokens, H, D]`` e4m3 (the engine preprocess's queries; scores are scaled by ``bmm1[1]``, the log2-form
    softmax scale ``c``), requests back to back; ``kv_pool`` the layer's ``[sub-pages, G, page, D]`` e4m3 pool view,
    read as K and as V through ``block_tables`` ``[B, 2, max pages]`` int32 (row 0 K sub-pages, row 1 V sub-pages);
    ``reqs`` / ``units`` the device tables of ``tables`` (int32, ``[B, 4]`` / ``[U, 4]``); ``bmm1`` ``[2]`` fp32 ``{s,
    c}`` (``bmm1[0]`` is not read; the f16 build ``SM32 0`` needs ``bmm1[1] == 1``, i.e. queries folded by ``fold_q8``);
    ``bmm2`` ``[1]`` fp32; ``out`` BF16 rows of ``H * D`` contiguous values (``[>= tokens, H * D]`` or ``[>= tokens, H,
    D]``), the call's rows written in place and returned; ``mma_k`` 32 or 64 (the library build).

    Fusion boundary: the K/V append, the e4m3 queries, the page table and the scale words (the
    engine's context preprocess) are outside.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = tuple(
        Cell(why=f"{why} (MMA K {k})", spec=dict(case=case, mma_k=k))
        for case, why in (
            ("5x1600@139008", "the workload's context step: 5 chunks of 1,600 on 139,008 cached"),
            ("1x1600@139008", "one request: 800 units, 3.8 per SM"),
            ("2x1600@139008", "two requests"),
            ("5x1664@139008", "1,664 rows: 52 units per head"),
            (
                "5x16@139008",
                "a 16-token last chunk: 80 units, half the rows of each unit past the chunk",
            ),
            ("5x64@139008", "a 64-token chunk: 160 units, fewer than the SMs"),
            ("5x1600@16384", "a shorter prefix"),
            ("5x480@16000", "a short chunk on a short prefix"),
            (
                "1600:139008+700:2000+1:500+333:64+1024:0",
                "mixed requests: one long prefix, short and zero prefixes, a 1-token chunk",
            ),
            ("3x1001@4097", "chunks that are not a multiple of 32 and a prefix not on a page edge"),
            ("1x8192@0", "no prefix: the causal diagonal is the whole call"),
            ("2x40@64", "two units per head and request, KV inside two pages"),
        )
        for k in (64, 32)
    )

    note = """
    Not bitwise to the trtllm-gen context kernel it replaces (another query rounding point,
    another FP32 summation order; FP32 softmax, e4m3 P as the stock kernel). \
The test gates the op against the reference of its own
    inputs within a band, the mask exactly (a key past a row's causal limit and a stale page
    tail past a request's KV length change no output bit, NaN bytes there included), repeat
    calls bitwise, and a CUDA-graph replay bitwise to the eager call.

    Called by the dep8 target's ``context_fuse_fmha`` fast path on the 16 global layers' pure
    context steps where its cost model predicts a gain over the context route's other choices.
    """

    def __call__(
        self,
        q: torch.Tensor,
        kv_pool: torch.Tensor,
        block_tables: torch.Tensor,
        reqs: torch.Tensor,
        units: torch.Tensor,
        bmm1: torch.Tensor,
        bmm2: torch.Tensor,
        out: torch.Tensor,
        mma_k: int,
    ) -> torch.Tensor:
        from ._fuse_fmha.library import library

        loaded = library(mma_k)
        nunits = int(units.shape[0])
        sms = torch.cuda.get_device_properties(q.device).multi_processor_count
        # head split (compact receive buffers): q [tokens, 8 x kvh, 64], pool [sub-pages, kvh, 32, 64]; the served
        # layout (128, 16) takes the same entry with the same maps
        qheads, kvheads = int(q.shape[1]) if q.dim() == 3 else HEADS, int(kv_pool.shape[1])
        rc = loaded.lib.dep8_fuse_attn_heads(
            q.data_ptr(),
            int(q.shape[0]),
            kv_pool.data_ptr(),
            int(kv_pool.shape[0]),
            block_tables.data_ptr(),
            int(block_tables.shape[-1]),
            reqs.data_ptr(),
            units.data_ptr(),
            nunits,
            bmm1.data_ptr(),
            bmm2.data_ptr(),
            out.data_ptr(),
            int(out.stride(0)),
            None,
            min(sms, max(nunits, 1)),
            torch.cuda.current_stream(q.device).cuda_stream,
            qheads,
            kvheads,
        )
        if rc:
            raise RuntimeError(f"context_fuse_fmha: launch failed ({rc}): {loaded.error()}")
        return out

    def reference(
        self,
        q: torch.Tensor,
        kv_pool: torch.Tensor,
        block_tables: torch.Tensor,
        reqs: torch.Tensor,
        units: torch.Tensor,
        bmm1: torch.Tensor,
        bmm2: torch.Tensor,
        out: torch.Tensor,
        mma_k: int,
    ) -> torch.Tensor:
        """Base-2 softmax attention of every new row over its request's visible keys, the e4m3
        queries and cache values as given, true fp32 products (no TF32) accumulated over at most
        32 rows at a time, rounded once to BF16. ``units``, ``out`` and ``mma_k`` are ignored;
        returns a fresh ``[tokens, H, D]`` tensor."""
        from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import true_fp32_matmul

        tokens, heads, dim = q.shape
        kv_heads, page = kv_pool.shape[1], kv_pool.shape[2]
        group = heads // kv_heads
        s1 = float(bmm1.reshape(-1)[1]) * LN2
        s2 = float(bmm2.reshape(-1)[0])
        rows = [[int(x) for x in row] for row in reqs.tolist()]
        result = torch.zeros(tokens, heads, dim, dtype=torch.bfloat16, device=q.device)
        with true_fp32_matmul():
            for r, (first, new, length, _) in enumerate(rows):
                if new == 0:
                    continue
                pages = -(-length // page)
                k_ids = block_tables[r, 0, :pages].long()
                v_ids = block_tables[r, 1, :pages].long()
                pool = (
                    kv_pool.view(torch.float8_e4m3fn) if kv_pool.dtype == torch.uint8 else kv_pool
                )
                k = (
                    pool[k_ids]
                    .float()
                    .permute(1, 0, 2, 3)
                    .reshape(kv_heads, pages * page, dim)[:, :length]
                )
                v = (
                    pool[v_ids]
                    .float()
                    .permute(1, 0, 2, 3)
                    .reshape(kv_heads, pages * page, dim)[:, :length]
                )
                keys = torch.arange(length, device=q.device)
                for start in range(0, new, 32):
                    stop = min(new, start + 32)
                    count = stop - start
                    qq = (
                        q[first + start : first + stop].float().reshape(count, kv_heads, group, dim)
                    )
                    qq = qq.permute(1, 0, 2, 3).reshape(kv_heads, count * group, dim)
                    scores = torch.bmm(qq, k.transpose(1, 2)) * s1
                    limit = length - new + torch.arange(start, stop, device=q.device)
                    mask = keys[None, :] > limit[:, None]
                    mask = (
                        mask[:, None, :].expand(count, group, length).reshape(count * group, length)
                    )
                    scores = scores.masked_fill(mask[None], float("-inf"))
                    probs = torch.softmax(scores, dim=-1)
                    o = torch.bmm(probs, v) * s2
                    o = o.reshape(kv_heads, count, group, dim).permute(1, 0, 2, 3)
                    result[first + start : first + stop] = o.reshape(count, heads, dim).to(
                        torch.bfloat16
                    )
                del k, v
        return result

    def is_valid(
        self,
        q: torch.Tensor,
        kv_pool: torch.Tensor,
        block_tables: torch.Tensor,
        reqs: torch.Tensor,
        units: torch.Tensor,
        bmm1: torch.Tensor,
        bmm2: torch.Tensor,
        out: torch.Tensor,
        mma_k: int,
    ) -> None:
        """Inputs the launch takes and answers wrongly, none raising on its own:

        * a layout the tensor maps and the epilogue do not describe: ``q`` not contiguous e4m3
          ``[tokens, 128, 64]``, a pool not contiguous ``[sub-pages, 16, 32, 64]`` of one-byte
          values, a page table not contiguous int32 ``[B, 2, pages]``, output rows that are not
          8,192 contiguous BF16 values or fewer than the call's tokens;
        * request rows that are not back to back from 0, more new tokens than KV length, a page
          table too short for a request's KV length or naming a sub-page outside the pool;
        * units that do not cover each (request, KV head, 32-token block) exactly once -- rows
          left unwritten -- or a table that is not int32 ``[n, 4]``;
        * an MMA K other than 32 or 64.
        """
        if mma_k not in (32, 64):
            raise ValueError(f"context_fuse_fmha: MMA K {mma_k}, not 32 or 64")
        if (
            q.dtype != torch.float8_e4m3fn
            or q.dim() != 3
            or tuple(q.shape[1:]) != (HEADS, HEAD_DIM)
            or not q.is_contiguous()
        ):
            raise ValueError("context_fuse_fmha: q must be contiguous e4m3 [tokens, 128, 64]")
        if (
            kv_pool.element_size() != 1
            or kv_pool.dim() != 4
            or tuple(kv_pool.shape[1:]) != (KV_HEADS, PAGE, HEAD_DIM)
            or not kv_pool.is_contiguous()
        ):
            raise ValueError(
                "context_fuse_fmha: kv_pool must be a contiguous one-byte [sub-pages, 16, 32, 64]"
            )
        if (
            block_tables.dtype != torch.int32
            or block_tables.dim() != 3
            or block_tables.shape[1] != 2
            or not block_tables.is_contiguous()
        ):
            raise ValueError(
                "context_fuse_fmha: block_tables must be contiguous int32 [B, 2, pages]"
            )
        width = out.stride(0)
        inner_ok = out.dim() == 2 and out.shape[1] == HEADS * HEAD_DIM and out.stride(1) == 1
        inner_ok = inner_ok or (
            out.dim() == 3
            and tuple(out.shape[1:]) == (HEADS, HEAD_DIM)
            and out.stride(2) == 1
            and out.stride(1) == HEAD_DIM
        )
        if (
            out.dtype != torch.bfloat16
            or not inner_ok
            or width < HEADS * HEAD_DIM
            or width % 8
            or out.shape[0] < q.shape[0]
        ):
            raise ValueError(
                "context_fuse_fmha: out must hold the call's rows as 8,192 contiguous BF16 values each"
            )
        for name, table in (("reqs", reqs), ("units", units)):
            if (
                table.dtype != torch.int32
                or table.dim() != 2
                or table.shape[1] != 4
                or not table.is_contiguous()
            ):
                raise ValueError(f"context_fuse_fmha: {name} must be contiguous int32 [n, 4]")
        rows = [[int(x) for x in row] for row in reqs.tolist()]
        if len(rows) != block_tables.shape[0]:
            raise ValueError("context_fuse_fmha: one page-table row per request")
        offset = 0
        pool_pages = int(kv_pool.shape[0])
        for r, (first, new, length, _) in enumerate(rows):
            if first != offset or new < 0 or new > length:
                raise ValueError(
                    f"context_fuse_fmha: request {r} rows ({first}, {new}) on KV length {length}"
                )
            offset += new
            pages = -(-length // PAGE)
            if pages > block_tables.shape[-1]:
                raise ValueError(
                    f"context_fuse_fmha: request {r}'s page table is shorter than its KV length"
                )
            if pages:
                used = block_tables[r, :, :pages]
                if int(used.min()) < 0 or int(used.max()) >= pool_pages:
                    raise ValueError(
                        f"context_fuse_fmha: request {r}'s page table names a sub-page outside the pool"
                    )
        if offset > q.shape[0]:
            raise ValueError("context_fuse_fmha: the requests hold more rows than q")
        want = sorted(
            (r, h, t0)
            for r, (_, new, _, _) in enumerate(rows)
            for h in range(KV_HEADS)
            for t0 in range(0, new, UNIT_TOKENS)
        )
        have = sorted(tuple(u[:3]) for u in units.tolist())
        if want != have:
            raise ValueError(
                "context_fuse_fmha: the units do not cover every (request, KV head, 32-token block) once"
            )


context_fuse_fmha = ContextFuseFmha()

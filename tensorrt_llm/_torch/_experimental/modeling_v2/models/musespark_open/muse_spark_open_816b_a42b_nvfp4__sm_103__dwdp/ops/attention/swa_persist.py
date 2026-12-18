# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A sliding-window layer's whole decode attention in one launch: prep, K/V append, window attention, norm-gate.

``k_swaf`` (``_swa_persist/swaf.cu``) takes the layer's raw QKV projection and writes the input of its
output projection:

1. the pre-attention prep of every request's row -- weightless Q and K RMSNorm, the query pre-scale,
   the GPT-J rotation at the request's position, the e4m3 cast of Q -- with the statements of the
   catalog ``preattn_prep`` (its summation order, ``rsqrt.approx.ftz``, the flush-to-zero RoPE), so the
   e4m3 Q and the K/V bytes are the ones the served chain (``preattn_prep`` then the attention op's
   ``applyBiasRopeUpdateKVCacheV2``) produces;
2. the K/V append of token ``L - 1`` into the paged FP8 cache (the bytes the attention op writes);
3. attention over the request's window ``[max(L - W, 0), L)``: units (request, KV head, window page)
   split evenly over a persistent grid of one CTA per SM, ``mma.sync`` f16 with the e4m3 K/V converted
   exactly, an f32 online softmax in the log2 domain, P = 2^(s c - m c + 8) in f16 (not the e4m3 P of
   the served trtllm-gen kernel: not bitwise, error vs FP64 below it), a (request, KV head) split over
   two CTAs merged deterministically by the second arriver in page order;
4. the output per-head RMSNorm and BF16 sigmoid gate with ``norm_gate_retiled``'s statements on the
   attention rounded to BF16 (as an FMHA stores it).

The KV loads of cached tokens are issued before ``griddepcontrol.wait`` (only the KV pool, the block
table and the sequence lengths are read there; nothing is written); slot ``L - 1`` is patched in shared
memory with the appended bytes. Fusion boundary: the QKV projection before and the output projection
after are outside.
"""

from __future__ import annotations

import functools
from typing import List, Optional, Sequence

import torch

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: The layer geometry the kernel is written for.
HEADS, KV_HEADS, HEAD_DIM, PAGE = 128, 16, 64, 32
#: The projection's width: [q0 | gate0 | ... | q127 | gate127 | k0..k15 | v0..v15], BF16.
WIDTH = 2 * (HEADS + KV_HEADS) * HEAD_DIM
#: The checkpoint's sliding window.
WINDOW = 2048
#: Most requests one launch serves (the kernel's request table holds 64; DEP8 decodes at most 32 per rank).
MAX_BATCH = 32
#: Floats of one cross-CTA partial (O[8][64], m[8], l[8]).
PARTIAL_FLOATS = 8 * 64 + 8 + 8
#: The study kernel's piece table: a CTA whose units form more pieces was refused (rows unwritten).
STUDY_MAX_PIECES = 8


def max_pages(window: int) -> int:
    """The kernel's ``maxpages``: the most pages a window can touch, + 1 (65 at 2,048)."""
    return -(-window // PAGE) + 1


def workspace_floats(batch: int) -> int:
    """fp32 elements of the cross-CTA partial workspace for ``batch`` requests."""
    return batch * KV_HEADS * 2 * PARTIAL_FLOATS


@functools.lru_cache(maxsize=None)
def grid_for(device_index: int) -> int:
    """The persistent grid: one CTA per SM of the device."""
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


def pieces_per_cta(seq_lens: Sequence[int], window: int, grid: int) -> List[int]:
    """The kernel's work split, replayed on the host: the number of pieces (runs of one (request, KV
    head) item) in each CTA's unit range, CTA by CTA, for requests of KV lengths ``seq_lens``.

    The same integer arithmetic as the kernel (``s_np``, ``s_cu``, ``G'``, ``[cta * N / G', (cta + 1)
    * N / G')``); exact, so it says which batches the study kernel (``STUDY_MAX_PIECES``) refused.
    """
    counts = []
    for length in seq_lens:
        lo = max(length - window, 0)
        counts.append(((length - 1) >> 5) - (lo >> 5) + 1 if length > 0 else 0)
    starts = [0]
    for n in counts:
        starts.append(starts[-1] + n * KV_HEADS)
    units = starts[-1]
    ctas = min(grid, max(1, units // max_pages(window)))
    if units == 0:
        return []
    pieces = []
    for cta in range(ctas):
        u0, u1 = cta * units // ctas, (cta + 1) * units // ctas
        u, b, n = u0, 0, 0
        while u < u1:
            while starts[b + 1] <= u:
                b += 1
            npg = counts[b]
            head = (u - starts[b]) // npg
            end = starts[b] + (head + 1) * npg
            u = min(end, u1)
            n += 1
        pieces.append(n)
    return pieces


def _fp64_window_attention(
    q8: torch.Tensor,
    cache: torch.Tensor,
    block_offsets: torch.Tensor,
    seq_lens: Sequence[int],
    window: int,
    sm_scale: float,
) -> torch.Tensor:
    """FP64 softmax attention of the e4m3 queries ``q8`` [B, 128, 64] over each request's window of the
    cache (e4m3 view [entries, 16, 32, 64]); [B, 8192] float64."""
    batch = len(seq_lens)
    attn = torch.empty(batch, HEADS, HEAD_DIM, dtype=torch.float64, device=q8.device)
    fp8 = cache.view(torch.float8_e4m3fn)
    for b, length in enumerate(seq_lens):
        lo = max(length - window, 0)
        first, last = lo // PAGE, (length - 1) // PAGE
        rows = block_offsets[b]
        span = slice(lo - first * PAGE, length - first * PAGE)
        k = (
            fp8[rows[0, first : last + 1].long()]
            .double()
            .permute(1, 0, 2, 3)
            .reshape(KV_HEADS, -1, HEAD_DIM)[:, span]
        )
        v = (
            fp8[rows[1, first : last + 1].long()]
            .double()
            .permute(1, 0, 2, 3)
            .reshape(KV_HEADS, -1, HEAD_DIM)[:, span]
        )
        q = q8[b].view(torch.float8_e4m3fn).double().view(KV_HEADS, HEADS // KV_HEADS, HEAD_DIM)
        p = torch.softmax(torch.einsum("hgd,hnd->hgn", q, k) * sm_scale, dim=-1)
        attn[b] = torch.einsum("hgn,hnd->hgd", p, v).reshape(HEADS, HEAD_DIM)
    return attn.reshape(batch, HEADS * HEAD_DIM)


def fp64_norm_gate(attn: torch.Tensor, gate: torch.Tensor, eps_o: float) -> torch.Tensor:
    """The output per-head RMSNorm and sigmoid gate in float64 ([B, 8192] each)."""
    a = attn.double().view(attn.shape[0], HEADS, HEAD_DIM)
    normed = a / torch.sqrt(a.square().mean(-1, keepdim=True) + eps_o)
    return (normed * torch.sigmoid(gate.double().view_as(normed))).reshape(
        attn.shape[0], HEADS * HEAD_DIM
    )


def _e4m3(x: torch.Tensor) -> torch.Tensor:
    """The attention op's cast to e4m3 (saturating to +-448; NaN stays NaN), as bytes."""
    return x.float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)


class SwaPersist(OpWrapper):
    """One sliding-window decode layer: projection in, the output projection's input out.

    ``qkv`` is the raw BF16 projection ``[B, 18432]`` (one row per request; unit last stride);
    ``cos_sin`` the layer's RoPE table ``[positions, 2, 32]`` fp32; ``positions`` the requests' int32
    positions; ``seq_lens`` the int32 device KV lengths including this step's token; ``block_offsets``
    the requests' ``[B, 2, max_blocks]`` int32 rows of the layer's pool (row 0 the K entries, row 1 the
    V entries; the shared page index of the KV cache manager V2); ``cache`` the layer's pool view
    ``[entries, 16, 32, 64]`` of e4m3 bytes (entry ``e`` at ``cache.data_ptr() + e * 32 KiB``). Writes the
    cache at each request's slot ``L - 1`` and ``out`` ``[B, 8192]`` BF16; ``ws`` (fp32,
    ``workspace_floats(batch)``) and ``cnt`` (int32, ``batch * 16``, all zero: the kernel leaves it zero)
    are the cross-CTA merge's; ``launches`` (int64, one element) or None counts the launches on the
    device. ``window`` is the layer's sliding window, ``eps_qk`` the Q/K norm epsilon, ``q_scale`` the
    query pre-scale, ``sm_scale`` the softmax scale, ``eps_o`` the output norm epsilon; the FP8 KV scale
    is 1 (the kernel applies none). ``pdl``: launched as a programmatic dependent. Returns ``out``.
    """

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="the served shape: 32 requests at the workload's ~141.6k-token KV (every window 64-65 pages)",
            spec=dict(lens=tuple(141616 + i for i in range(32))),
        ),
        Cell(
            why="one request, L a multiple of the page (the window starts on a page boundary)",
            spec=dict(lens=(141632,)),
        ),
        Cell(
            why="7 requests with L mod 32 in {0, 1, 31}: the appended slot first, second and last on its page",
            spec=dict(lens=(141632, 141633, 141663, 141600, 141601, 141631, 141634)),
        ),
        Cell(
            why="31 requests, odd unit count",
            spec=dict(lens=tuple(141616 + 3 * i for i in range(31))),
        ),
        Cell(
            why="windows starting exactly on a page boundary and one token past it, interleaved",
            spec=dict(lens=tuple(141632 + 32 * (i % 3) - (i % 2) for i in range(32))),
        ),
        Cell(
            why="one short request (L = 100) among 31 long ones: 11 pieces on one CTA (the study kernel refused it)",
            spec=dict(lens=tuple(100 if i == 7 else 141616 + i for i in range(32))),
        ),
        Cell(
            why="one L = 512 request among 31 long ones: 10 pieces on one CTA (the study kernel refused it)",
            spec=dict(lens=tuple(512 if i == 20 else 141616 + i for i in range(32))),
        ),
        Cell(
            why="four short requests among long ones: 19 pieces on one CTA (the study kernel refused it)",
            spec=dict(
                lens=tuple(
                    (40, 77, 300, 1500)[i // 8] if i % 8 == 3 else 141616 + i for i in range(32)
                )
            ),
        ),
        Cell(
            why="32 one-page windows (L = 1..32): 74 pieces on one CTA, 7 CTAs",
            spec=dict(lens=tuple(range(1, 33))),
        ),
        Cell(
            why="a fresh sequence: one token (L = 1), 16 one-unit pieces on one CTA",
            spec=dict(lens=(1,)),
        ),
        Cell(
            why="windows that just fill (L = 2048, 2049) and just pass a page (2080, 2081), next "
            "to short ones: 26 pieces",
            spec=dict(lens=(2048, 2049, 2080, 2081, 33, 64, 65, 1000)),
        ),
    )

    note = """
    Not bitwise to the served chain (preattn_prep + trtllm-gen SWA FMHA + norm_gate_retiled): the
    softmax probabilities are f16 here, e4m3 there, and the accumulation order differs; the e4m3 Q and
    the appended K/V bytes are bitwise the chain's. The merge of a split (request, KV head) is in page
    order whichever CTA arrives second, so the output is deterministic. ``cnt`` must be all zero before
    a launch: every launch leaves it zero (no batch is refused: the piece table holds the most pieces
    one CTA's range can have, ``library.pieces_bound``), and a non-zero entry would merge a stale
    partial. ``ws`` and ``cnt`` may be shared by launches on one stream (each launch reads them after
    its ``griddepcontrol.wait``). V rows outside the window are zeroed before the PV product, so NaN
    bytes outside it do not reach the output.
    """

    def __call__(
        self,
        qkv: torch.Tensor,
        cos_sin: torch.Tensor,
        positions: torch.Tensor,
        seq_lens: torch.Tensor,
        block_offsets: torch.Tensor,
        cache: torch.Tensor,
        out: torch.Tensor,
        ws: torch.Tensor,
        cnt: torch.Tensor,
        launches: Optional[torch.Tensor],
        batch: int,
        window: int,
        eps_qk: float,
        q_scale: float,
        sm_scale: float,
        eps_o: float,
        pdl: bool,
    ) -> torch.Tensor:
        from ._swa_persist import library as _library

        device = qkv.device.index if qkv.device.index is not None else torch.cuda.current_device()
        _library.launch(
            _library.library(),
            qkv,
            cos_sin,
            positions,
            seq_lens,
            block_offsets,
            cache,
            out,
            ws,
            cnt,
            launches,
            batch,
            window,
            eps_qk,
            q_scale,
            sm_scale,
            eps_o,
            pdl,
            grid_for(device),
        )
        return out

    def reference(
        self,
        qkv: torch.Tensor,
        cos_sin: torch.Tensor,
        positions: torch.Tensor,
        seq_lens: torch.Tensor,
        block_offsets: torch.Tensor,
        cache: torch.Tensor,
        out: torch.Tensor,
        ws: torch.Tensor,
        cnt: torch.Tensor,
        launches: Optional[torch.Tensor],
        batch: int,
        window: int,
        eps_qk: float,
        q_scale: float,
        sm_scale: float,
        eps_o: float,
        pdl: bool,
    ) -> torch.Tensor:
        """The served chain's bytes, then float64: the catalog ``preattn_prep`` (the bytes the served
        prep writes), Q/K/V cast to e4m3 as the attention op casts them, the K/V append, FP64 softmax
        attention over each window, the FP64 norm-gate, rounded once to BF16 into ``out``. ``ws``,
        ``cnt``, ``launches`` and ``pdl`` are ignored."""
        from tensorrt_llm._torch._experimental.modeling_v2.catalog.attention.preattn_prep import (
            preattn_prep,
        )

        rows = qkv[:batch]
        prepped, gate = preattn_prep(
            rows, cos_sin, positions[:batch], HEADS, KV_HEADS, eps_qk, q_scale, False
        )
        q8 = _e4m3(prepped[:, : HEADS * HEAD_DIM]).view(batch, HEADS, HEAD_DIM)
        k8 = _e4m3(prepped[:, HEADS * HEAD_DIM : (HEADS + KV_HEADS) * HEAD_DIM]).view(
            batch, KV_HEADS, HEAD_DIM
        )
        v8 = _e4m3(prepped[:, (HEADS + KV_HEADS) * HEAD_DIM :]).view(batch, KV_HEADS, HEAD_DIM)
        lens = [int(x) for x in seq_lens[:batch].tolist()]
        flat = cache.view(torch.uint8)
        for b, length in enumerate(lens):
            page, slot = (length - 1) // PAGE, (length - 1) % PAGE
            flat[int(block_offsets[b, 0, page]), :, slot, :] = k8[b]
            flat[int(block_offsets[b, 1, page]), :, slot, :] = v8[b]
        attn = _fp64_window_attention(q8, flat, block_offsets, lens, window, sm_scale)
        out[:batch] = fp64_norm_gate(attn, gate, eps_o).to(out.dtype)
        return out

    def is_valid(
        self,
        qkv: torch.Tensor,
        cos_sin: torch.Tensor,
        positions: torch.Tensor,
        seq_lens: torch.Tensor,
        block_offsets: torch.Tensor,
        cache: torch.Tensor,
        out: torch.Tensor,
        ws: torch.Tensor,
        cnt: torch.Tensor,
        launches: Optional[torch.Tensor],
        batch: int,
        window: int,
        eps_qk: float,
        q_scale: float,
        sm_scale: float,
        eps_o: float,
        pdl: bool,
    ) -> None:
        """Inputs the kernel takes and answers wrongly without an error: a projection that is not BF16
        ``[B, 18432]``; a cache view that is not 1-byte ``[entries, 16, 32, 64]``; block-offset rows that
        are not the shared page index ``[B, 2, max_blocks]`` int32, or a used offset outside the view; a
        KV length outside the row's pages; a position outside the RoPE table; a workspace too small for
        the batch, or a counter that is not all zero (a stale cross-CTA counter merges a stale partial);
        an output that is not contiguous BF16 ``[>= B, 8192]``; more than ``MAX_BATCH`` requests."""
        if not 1 <= batch <= MAX_BATCH:
            raise ValueError(f"swa_persist serves 1..{MAX_BATCH} requests, got {batch}")
        if (
            qkv.dtype != torch.bfloat16
            or qkv.dim() != 2
            or qkv.shape[1] != WIDTH
            or qkv.stride(1) != 1
        ):
            raise ValueError(
                f"swa_persist takes a BF16 [B, {WIDTH}] projection, got {qkv.dtype} {tuple(qkv.shape)}"
            )
        if cache.element_size() != 1 or tuple(cache.shape[1:]) != (KV_HEADS, PAGE, HEAD_DIM):
            raise ValueError(
                f"swa_persist takes a 1-byte [entries, 16, 32, 64] cache view, got {tuple(cache.shape)}"
            )
        if (
            block_offsets.dtype != torch.int32
            or block_offsets.dim() != 3
            or block_offsets.shape[1] != 2
        ):
            raise ValueError(
                f"swa_persist takes [B, 2, max_blocks] int32 block-offset rows, got {block_offsets.dtype} "
                f"{tuple(block_offsets.shape)}"
            )
        lens = seq_lens[:batch].long()
        if bool((lens < 1).any()) or bool((lens > block_offsets.shape[2] * PAGE).any()):
            raise ValueError("swa_persist: a KV length outside the request's pages")
        for b, length in enumerate(lens.tolist()):
            first, last = max(length - window, 0) // PAGE, (length - 1) // PAGE
            used = block_offsets[b, :, first : last + 1].long()
            if bool((used < 0).any()) or bool((used >= cache.shape[0]).any()):
                raise ValueError(
                    f"swa_persist: request {b} has a used block offset outside the cache view"
                )
        pos = positions.reshape(-1)[:batch].long()
        if bool((pos < 0).any()) or bool((pos >= cos_sin.shape[0]).any()):
            raise ValueError("swa_persist: a position outside the RoPE table")
        if ws.dtype != torch.float32 or ws.numel() < workspace_floats(batch):
            raise ValueError(
                f"swa_persist: the workspace needs {workspace_floats(batch)} fp32 elements"
            )
        if (
            cnt.dtype != torch.int32
            or cnt.numel() < batch * KV_HEADS
            or bool(cnt[: batch * KV_HEADS].any())
        ):
            raise ValueError(
                "swa_persist: the cross-CTA counters must be int32, batch x 16, all zero"
            )
        if (
            out.dtype != torch.bfloat16
            or not out.is_contiguous()
            or out.shape[0] < batch
            or out.shape[-1] != HEADS * HEAD_DIM
        ):
            raise ValueError(f"swa_persist writes a contiguous BF16 [B, {HEADS * HEAD_DIM}] output")


swa_persist = SwaPersist()

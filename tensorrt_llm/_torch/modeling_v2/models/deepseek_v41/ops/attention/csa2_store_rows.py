# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused quantize + store of a layer's cache rows, and in-place rope of latent heads.

Wraps the engine's one-launch quantize/scatter kernels (`row_job`, `footer_job`, `split_job`,
`quantize_scatter_jobs` of the CSA2 CuTe kernels; up to four jobs per launch) and
`torch.ops.trtllm.mla_rope_inplace`. One launch publishes the SWA rows (optionally RMS-normalised and
rotated on the way), the compressed main rows, the index-key rows in native footer pages, and quantizes
the index queries into separate data / scale bytes. The byte formats are the ones of `csa2_pack_rows`.
Static shapes, device-side slots: safe under CUDA-graph capture after one eager call (kernel JIT).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 -- registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from .csa2_pack_rows import csa2_pack_rows
from .csa2_rope import csa2_rope_tail
from .csa2_rows_io import csa2_scatter_rows, csa2_scatter_rows_footer

_FOOTER_PAGE_ROWS = 64
# `index_q_pad = L`: the index queries of each request's L rows quantized straight into the padded (L + 1)-row layout
# through a destination-row map, built on an eager step outside a capture (graphs replay it).
_PAD_SLOTS: dict = {}
# Maps a longer eager step replaced with one of doubled rows: the graphs captured before it still read them.
_PAD_SLOTS_REPLACED: list = []
_PAD_SLOTS_MIN_ROWS = (
    2048  # one map serves every smaller step: the map of n rows is the prefix of any longer one's
)


def _dev_index(device) -> int:
    d = torch.device(device)
    return d.index if d.index is not None else torch.cuda.current_device()


def k4_pad_slots_ready(n: int, heads: int, rows_per_request: int, device) -> bool:
    """Whether a destination-row map covering `n` rows of `heads` heads (`rows_per_request` rows each) exists on
    `device`."""
    t = _PAD_SLOTS.get((int(heads), int(rows_per_request), _dev_index(device)))
    return t is not None and t.numel() >= int(n) * int(heads)


def k4_pad_slots(n: int, heads: int, rows_per_request: int, device) -> torch.Tensor:
    """int64 `[n * heads]`: flat (row, head) `r * heads + i` -> `((r // L) * (L + 1) + r % L) * heads + i`, its row in
    the padded buffer; a prefix of the newest map of (heads, L, device), whose rows double from 2,048 (eager steps)."""
    # MV2-EXCEPTION(op): each map is built on an eager step and never changes; a longer eager step adds one of doubled
    # rows, and every map stays alive for the graphs that captured it
    dev = torch.device(device)
    key = (int(heads), int(rows_per_request), _dev_index(dev))
    t = _PAD_SLOTS.get(key)
    if t is None or t.numel() < int(n) * int(heads):
        assert not torch.cuda.is_current_stream_capturing(), (
            "the padded index-query map is built on an eager step (the graph warm-up), not in a capture"
        )
        if t is not None:
            _PAD_SLOTS_REPLACED.append(t)
        L = int(rows_per_request)
        # doubling keeps the replaced maps, together, smaller than the new one
        rows = -(-(1 << (max(int(n), _PAD_SLOTS_MIN_ROWS) - 1).bit_length()) // L) * L
        r = torch.arange(rows, dtype=torch.int64, device=dev)
        dst = (r // L) * (L + 1) + r % L
        t = (
            (dst[:, None] * heads + torch.arange(heads, dtype=torch.int64, device=dev)[None, :])
            .reshape(-1)
            .contiguous()
        )
        _PAD_SLOTS[key] = t
    return t[: int(n) * int(heads)]


def _split_job_padded(
    values: torch.Tensor,
    data: torch.Tensor,
    scales: torch.Tensor,
    slots: torch.Tensor,
    rope=None,
):
    """`split_job` with a destination-row map: value row `j` quantizes into `data[slots[j]]` / `scales[slots[j]]` (the
    split kernels' non-identity specialization: the same quantization, only the destination row differs)."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import kernel as K

    rows, head_dim = values.shape
    _, data_bytes, scale_bytes = K._format_geometry("index", head_dim)
    if rows == 0:
        return None
    K._check(values.dtype == torch.bfloat16 and values.stride(1) == 1, "values")
    K._check(
        data.dtype == torch.uint8 and data.is_contiguous() and data.shape[1] == data_bytes, "data"
    )
    K._check(
        scales.dtype == torch.uint8
        and scales.is_contiguous()
        and scales.shape == (data.shape[0], scale_bytes),
        "scale",
    )
    K._check(slots.ndim == 1 and slots.dtype == torch.int64 and slots.numel() == rows, "slots")
    _, rope_dim, _, positions_ptr, cos_sin_ptr, _, fused = K._fusion_args(values, None, rope)
    values_ptr = K._ptr(values, align=2)
    return K.QuantizeJob(
        K._job_spec("index", head_dim, "split", False, rope_dim=rope_dim),
        (
            K._ptr(data, align=1),
            K._ptr(scales, align=1),
            K._ptr(slots, align=8),
            values_ptr,
            values_ptr,
            positions_ptr,
            cos_sin_ptr,
        ),
        int(rows),
        int(data.shape[0]),
        0,
        int(slots.stride(0)),
        int(values.stride(0)),
        1,
        0.0,
        values.device,
        K._vec_rows(values) and data.data_ptr() % 8 == 0 and data_bytes % 8 == 0,
        (data, scales, values, slots, *fused),
        packed_scales_ok=K._vec_rows(values)
        and data.data_ptr() % 8 == 0
        and data_bytes % 8 == 0
        and scales.data_ptr() % 4 == 0
        and scale_bytes % 4 == 0,
    )


# The stock layout of a target-owned rope table, kept on the table itself (this attribute): a 1M-position table's is
# hundreds of MB, so it is built once per table, not once per call, and is released with the table.
_STOCK_LAYOUT_ATTR = "_csa2_stock_layout"


def csa2_stock_rope_table(table: torch.Tensor) -> torch.Tensor:
    """`[P, rd/2, 2]` (cos, sin) -> the engine's `[P, rd]` float32 (all cos, then all sin) layout.

    A setup helper, not an entry: a target converts its tables once and keeps only the result (a table already in
    the engine's layout is returned as is), and passes it to `csa2_rope_inplace` / `csa2_store_rows`.
    """
    if table.dim() == 2:  # already the engine's layout (what a target keeps)
        return table
    stock = getattr(table, _STOCK_LAYOUT_ATTR, None)
    if stock is None:
        stock = torch.cat([table[..., 0], table[..., 1]], dim=-1).contiguous()
        setattr(table, _STOCK_LAYOUT_ATTR, stock)
    return stock


def _table_of(cos_sin: torch.Tensor) -> torch.Tensor:
    """The `[P, rd/2, 2]` table `csa2_rope_tail` takes, from the engine's `[P, rd]` layout."""
    half = cos_sin.shape[-1] // 2
    return torch.stack([cos_sin[:, :half], cos_sin[:, half:]], dim=-1)


# `pdl`: the in-place RoPE as a programmatic dependent (the C++ `mlaRoPEInplaceKernel` launches without PDL), with that
# kernel's arithmetic rounding for rounding (the FMAs its SASS shows, no other fusion); it waits before its first load
# (with a memory clobber) and releases its dependents once its pairs are loaded.
_ROPE_FMA_FORWARD, _ROPE_FMA_INVERSE = 1, 0
_ROPE_PDL_MAX_ELEMENTS = 8192  # heads x rope dims of one token in one program


def _rope_pdl_kernel_def():
    import triton
    import triton.language as tl

    from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber

    @triton.jit
    def _rope_pdl_kernel(
        X,
        POS,
        CS,
        H: tl.constexpr,
        D: tl.constexpr,
        NOPE: tl.constexpr,
        HALF: tl.constexpr,
        HP: tl.constexpr,
        INVERSE: tl.constexpr,
        FMA: tl.constexpr,
    ):
        t = tl.program_id(0)
        heads = tl.arange(0, HP)
        cols = tl.arange(0, 2 * HALF)
        pairs = tl.arange(0, HALF)
        gdc_wait_with_memory_clobber()
        pos = tl.load(POS + t).to(tl.int64)
        c = tl.load(CS + pos * (2 * HALF) + pairs)
        s = tl.load(CS + pos * (2 * HALF) + HALF + pairs)
        if INVERSE:
            s = -s
        ptr = X + (t.to(tl.int64) * H + heads[:, None]) * D + NOPE + cols[None, :]
        mask = (heads[:, None] < H) & (cols[None, :] < 2 * HALF)
        v = tl.load(ptr, mask, other=0.0)
        tl.extra.cuda.gdc_launch_dependents()
        x, y = tl.split(tl.reshape(v, (HP, HALF, 2)))
        x = x.to(tl.float32)
        y = y.to(tl.float32)
        c = c[None, :]
        s = s[None, :]
        # FMA = 3 * (x' form) + (y' form); x': 0 fma(c, x, -(s * y)); y': 0 fma(c, y, s * x), 1 fma(s, x, c * y)
        xo = tl.fma(c, x, -(s * y))
        if FMA % 3 == 0:
            yo = tl.fma(c, y, s * x)
        else:
            yo = tl.fma(s, x, c * y)
        out = tl.reshape(tl.join(xo.to(tl.bfloat16), yo.to(tl.bfloat16)), (HP, 2 * HALF))
        tl.store(ptr, out, mask)

    return _rope_pdl_kernel


_ROPE_PDL_KERNEL = []


def csa2_rope_pdl_fits(x: torch.Tensor, rd: int) -> bool:
    """Whether the PDL launch serves `x [n, h, D]` with `rd` rope dims (bf16, contiguous, a power-of-two half)."""
    n, h, d = x.shape
    half = rd // 2
    hp = 1 << max(0, (h - 1).bit_length())
    return (
        x.dtype == torch.bfloat16
        and x.is_contiguous()
        and rd % 2 == 0
        and 0 < half
        and half & (half - 1) == 0
        and d >= rd
        and hp * rd <= _ROPE_PDL_MAX_ELEMENTS
    )


def _rope_inplace_pdl(
    x: torch.Tensor, pos: torch.Tensor, cos_sin: torch.Tensor, inverse: bool
) -> torch.Tensor:
    """`torch.ops.trtllm.mla_rope_inplace(x, pos, cos_sin [P, 2, rd/2], h, D - rd, rd, inverse, False)` as one PDL
    Triton launch with the same bits; `cos_sin` is the engine's `[P, rd]` float32 layout."""
    n, h, d = x.shape
    rd = cos_sin.shape[-1]
    if not _ROPE_PDL_KERNEL:
        _ROPE_PDL_KERNEL.append(_rope_pdl_kernel_def())
    hp = 1 << max(0, (h - 1).bit_length())
    _ROPE_PDL_KERNEL[0][(n,)](
        x,
        pos,
        cos_sin,
        h,
        d,
        d - rd,
        rd // 2,
        hp,
        bool(inverse),
        _ROPE_FMA_INVERSE if inverse else _ROPE_FMA_FORWARD,
        num_warps=4 if hp * rd >= 2048 else 2,
        enable_fp_fusion=False,
        launch_pdl=True,
    )
    return x


class Csa2RopeInplace(OpWrapper):
    """Rotate the trailing rope dims (interleaved pairs) of `x [n, h, D]` at `pos [n]`, in place.

    `x` is bf16 and contiguous, `pos` int32, `cos_sin` the engine's `[P, rd]` float32 layout
    (`csa2_stock_rope_table`); `inverse` rotates back. Returns `x`. `pdl` (the caller's load-time choice): one
    programmatic-dependent launch with the same bits, where `csa2_rope_pdl_fits`.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_120})
    CELLS = tuple(
        Cell(why=why, spec=dict(n=300, heads=h, dim=d, inverse=inv))
        for h, d, what in (
            (64, 512, "all 64 query heads"),
            (32, 128, "32 index heads"),
            (8, 512, "8 heads of a tp8 rank"),
            (16, 512, "16 heads of an sm120 tp4 rank"),
        )
        for inv, why in ((False, f"{what}: forward rotation"), (True, f"{what}: inverse rotation"))
    ) + tuple(
        Cell(
            why=f"dep16 decode of 1,020 rows, {what}: the PDL launch",
            spec=dict(n=1020, heads=h, dim=d, pdl=True),
        )
        for h, d, what in ((32, 128, "32 index heads"), (64, 512, "64 query heads"))
    )
    note = "rd is 64 at every cell (the checkpoint's `qk_rope_head_dim`)."

    def __call__(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        cos_sin: torch.Tensor,
        inverse: bool = False,
        pdl: bool = False,
    ) -> torch.Tensor:
        n, h, d = x.shape
        rd = cos_sin.shape[-1]
        if n and pdl and csa2_rope_pdl_fits(x, rd):
            return _rope_inplace_pdl(x, pos, cos_sin, inverse)
        if n:
            torch.ops.trtllm.mla_rope_inplace(
                x, pos, cos_sin.view(-1, 2, rd // 2), h, d - rd, rd, inverse, False
            )
        return x

    def reference(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        cos_sin: torch.Tensor,
        inverse: bool = False,
        pdl: bool = False,
    ) -> torch.Tensor:
        """`csa2_rope_tail.reference` (the checkpoint's complex-exponential form) on the same table;
        returns a new tensor and leaves `x` alone."""
        return csa2_rope_tail.reference(x, _table_of(cos_sin), pos, cos_sin.shape[-1], inverse)

    def is_valid(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        cos_sin: torch.Tensor,
        inverse: bool = False,
        pdl: bool = False,
    ) -> None:
        assert x.dim() == 3 and x.dtype == torch.bfloat16 and x.is_contiguous(), (
            "x must be a contiguous bf16 [n, h, D]: the kernel rotates it in place through raw pointers"
        )
        assert pos.dtype == torch.int32 and pos.shape == (x.shape[0],), "pos is int32 [n]"
        assert cos_sin.dtype == torch.float32 and cos_sin.dim() == 2 and cos_sin.is_contiguous(), (
            "cos_sin is the engine layout [P, rd] float32 (csa2_stock_rope_table), all cos then all sin"
        )
        assert cos_sin.shape[-1] % 2 == 0 and x.shape[-1] >= cos_sin.shape[-1]


# `packed_scale_stores` (the caller's load-time choice, SM107): steps of at least this many rows run the engine's
# packed-scale vector quantize kernel (`QuantizeScatterVecPackedScaleKernel`, the same bytes); below it neither kernel
# wins consistently.
_PACKED_SCALE_STORE_MIN_ROWS = 40


class Csa2StoreRows(OpWrapper):
    """One launch that normalises / rotates / quantizes rows and writes them into the cache pools.

    Each of `swa` / `main` / `index` is `(pool, slots, values, norm, rope)` (`swa` may be None when only the
    compressed rows are published, e.g. the boundary layer of a bounded decoder replay):

    - `pool`: SWA `[rows, 528]` / main `[rows, 288]` uint8 view of the pool, or the native index pages
      (uint8, any shape);
    - `slots` int64 `[n]`: flat row of each value row (`-1` skips it); `values` bf16 `[n, 512]`
      (index: `[n, 128]`);
    - `norm = (weight bf16, eps)` and `rope = (pos int32 [n], csa2_stock_rope_table, 64)` are applied
      to `values` first, or None.

    `index_q` bf16 `[n, heads, 128]` is quantized in the same launch; the op then returns
    `(data int8 [n, heads, 64], scales uint8 [n, heads, 4])`, else None. With `index_q_pad = L` (requests of L rows)
    they land in an `(n / L) * (L + 1)`-row layout instead, row L of each request unwritten (the padded split-row
    logits' input). `index_q_rope = (pos int32 [n * heads], csa2_stock_rope_table, 64)` (each query row's position
    repeated per head) rotates the queries first, with `csa2_rope_inplace`'s bits. `release_after_wait` releases the
    next launch from this one's dependency wait on, for a next launch that reads these rows only after its own wait
    (the same bytes). `release_at_exit` releases it only once every CTA has fenced its stores, for a next launch that
    reads these rows before its own wait (the same bytes). `packed_scale_stores` (SM107): steps of
    `_PACKED_SCALE_STORE_MIN_ROWS` rows or more quantize with the engine's packed-scale vector kernel, the same
    bytes. `rows_ready` (timing only): the rows' slots and positions (and the norm weights and rope tables) were final
    before the launch's producers started, so the launch reads them before its dependency wait and only the values
    after it (the same bytes).
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107, Arch.SM_120})
    CELLS = (
        Cell(
            why="a 1280-row decode step of dep8 (batch 320 x 4 tokens): all four jobs",
            spec=dict(n=1280, main=True, index=True, index_q=True),
        ),
        Cell(
            why="a layer without compression: SWA rows and the index queries only",
            spec=dict(n=96, main=False, index=False, index_q=True),
        ),
        Cell(
            why="a 4096-row prefill chunk: SWA, main and index rows, no index queries",
            spec=dict(n=4096, main=True, index=True, index_q=False),
        ),
        Cell(
            why="boundary layer of a bounded decoder replay: only the main and index rows of 4096 rows, no SWA",
            spec=dict(n=4096, main=True, index=True, index_q=False, swa=False),
        ),
        Cell(
            why="dep16 SM107 MID decode (51 requests x 5 rows): index queries into the six-row padded layout",
            spec=dict(n=255, main=True, index=True, index_q=True, index_q_pad=5),
        ),
        Cell(
            why="dep16 SM107 MID decode: the index queries rotated in the launch, padded layout",
            spec=dict(n=255, main=True, index=True, index_q=True, index_q_pad=5, index_q_rope=True),
        ),
        Cell(
            why="dep16 SM107 MID decode of a candidate consumer: the index queries rotated in the launch",
            spec=dict(n=255, main=False, index=False, index_q=True, index_q_rope=True),
        ),
        Cell(
            why="tep8 SM107 LL decode (one request of six rows): an index source's SWA rows and index queries",
            spec=dict(n=6, main=False, index=False, index_q=True),
        ),
        Cell(
            why="tep16 SM107 LL candidate consumer: six SWA rows alone, released at exit after fenced stores",
            spec=dict(n=6, main=False, index=False, index_q=False, release_at_exit=True),
        ),
        Cell(
            why="dep16 SM107 MID decode with the packed-scale vector store, padded layout, queries rotated at 300x",
            spec=dict(
                n=255,
                main=True,
                index=True,
                index_q=True,
                index_q_pad=5,
                index_q_rope=True,
                q_scale=300.0,
                packed_scale_stores=True,
            ),
        ),
        Cell(
            why="dep16 SM107 consumer with the packed-scale vector store: SWA rows, queries rotated at 300x",
            spec=dict(
                n=255,
                main=False,
                index=False,
                index_q=True,
                index_q_rope=True,
                q_scale=300.0,
                packed_scale_stores=True,
            ),
        ),
        Cell(
            why="packed-scale vector store at 448 rows (seven 64-row blocks), all four jobs",
            spec=dict(n=448, main=True, index=True, index_q=True, packed_scale_stores=True),
        ),
        Cell(
            why="packed-scale vector store at 1020 rows (204 requests x 5), all four jobs",
            spec=dict(n=1020, main=True, index=True, index_q=True, packed_scale_stores=True),
        ),
        Cell(
            why="packed-scale vector store at 1279 rows: a ragged last block",
            spec=dict(n=1279, main=True, index=True, index_q=True, packed_scale_stores=True),
        ),
        Cell(
            why="12 rows, below the packed-scale threshold: the queries rotated in the launch",
            spec=dict(
                n=12,
                main=True,
                index=True,
                index_q=True,
                index_q_rope=True,
                packed_scale_stores=True,
            ),
        ),
    )
    note = """
    The fused kernel and the reference may differ by one quantization step on rare ties, so the
    test compares decoded values and the share of differing bytes, not bytes.
    """

    def __call__(
        self,
        swa: Optional[
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[tuple], Optional[tuple]]
        ],
        main: Optional[tuple] = None,
        index: Optional[tuple] = None,
        index_q: Optional[torch.Tensor] = None,
        index_q_pad: int = 0,
        release_after_wait: bool = False,
        packed_scale_stores: bool = False,
        index_q_rope: Optional[Tuple[torch.Tensor, torch.Tensor, int]] = None,
        rows_ready: bool = False,
        release_at_exit: bool = False,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        from tensorrt_llm._torch.attention.backends.sparse.csa2.kernel import (
            footer_job,
            quantize_scatter_jobs,
            row_job,
            split_job,
        )

        jobs = [] if swa is None else [row_job(swa[0], swa[1], swa[2], "swa", swa[3], swa[4])]
        if main is not None:
            jobs.append(row_job(main[0], main[1], main[2], "main", main[3], main[4]))
        if index is not None:
            jobs.append(
                footer_job(index[0], index[1], index[2], _FOOTER_PAGE_ROWS, index[3], index[4])
            )
        packed = None
        if index_q is not None and index_q_pad:
            # the index queries into the (L + 1)-row layout, row L of each request unwritten
            n, h, d = index_q.shape
            L = int(index_q_pad)
            b = n // L
            data = torch.empty(b * (L + 1), h, 64, dtype=torch.uint8, device=index_q.device)
            scales = torch.empty(b * (L + 1), h, 4, dtype=torch.uint8, device=index_q.device)
            jobs.append(
                _split_job_padded(
                    index_q.reshape(n * h, d).contiguous(),
                    data.view(-1, 64),
                    scales.view(-1, 4),
                    k4_pad_slots(n, h, L, index_q.device),
                    index_q_rope,
                )
            )
            packed = (data.view(torch.int8), scales)
        elif index_q is not None:
            n, h, d = index_q.shape
            data = torch.empty(n, h, 64, dtype=torch.uint8, device=index_q.device)
            scales = torch.empty(n, h, 4, dtype=torch.uint8, device=index_q.device)
            jobs.append(
                split_job(
                    index_q.reshape(n * h, d).contiguous(),
                    data.view(n * h, 64),
                    scales.view(n * h, 4),
                    index_q_rope,
                )
            )
            packed = (data.view(torch.int8), scales)
        first = next(t for t in (swa, main, index) if t is not None)
        step_rows = (swa if swa is not None else first)[2].shape[0]
        with torch.cuda.device(first[2].device):
            # `release_after_wait`: the launch releases its PDL dependents from its own dependency wait on (a caller
            # whose next launch reads these rows only after its own wait; timing only).
            quantize_scatter_jobs(
                jobs,
                release_after_wait=release_after_wait,
                packed_scale_stores=packed_scale_stores
                and step_rows >= _PACKED_SCALE_STORE_MIN_ROWS,
                rows_ready=rows_ready,
                release_at_exit=release_at_exit,
            )
        return packed

    def reference(
        self,
        swa: Optional[
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[tuple], Optional[tuple]]
        ],
        main: Optional[tuple] = None,
        index: Optional[tuple] = None,
        index_q: Optional[torch.Tensor] = None,
        index_q_pad: int = 0,
        release_after_wait: bool = False,
        packed_scale_stores: bool = False,
        index_q_rope: Optional[Tuple[torch.Tensor, torch.Tensor, int]] = None,
        rows_ready: bool = False,
        release_at_exit: bool = False,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """RMS-norm, rope (the checkpoint's complex form), `csa2_pack_rows`, then the masked scatter,
        written into the pools passed in (pass copies) exactly like the op (the `index_q_pad` padding rows zero)."""

        def prep(values, norm, rope):
            x = values
            if norm is not None:
                v = x.float()
                x = (
                    v * torch.rsqrt(v.square().mean(-1, keepdim=True) + norm[1]) * norm[0].float()
                ).to(torch.bfloat16)
            if rope is not None:
                x = csa2_rope_tail.reference(x, _table_of(rope[1]), rope[0], rope[2])
            return x

        def store(spec, kind, scatter):
            pool, slots, values, norm, rope = spec
            if not bool((slots >= 0).any()):
                return
            rows = csa2_pack_rows.reference(prep(values, norm, rope), kind)
            scatter(pool, slots, rows, torch.ones_like(slots, dtype=torch.bool))

        if swa is not None:
            store(swa, "swa", csa2_scatter_rows)
        if main is not None:
            store(main, "main", csa2_scatter_rows)
        if index is not None:
            store(index, "index", csa2_scatter_rows_footer)
        if index_q is None:
            return None
        n, h, _ = index_q.shape
        if index_q_rope is not None:
            pos = index_q_rope[0].view(n, h)[:, 0]
            index_q = csa2_rope_tail.reference(
                index_q, _table_of(index_q_rope[1]), pos, index_q_rope[2]
            )
        packed = csa2_pack_rows.reference(index_q.reshape(-1, 128), "index")
        data, scales = (
            packed[:, :64].contiguous().view(torch.int8).view(n, h, 64),
            packed[:, 64:].contiguous().view(n, h, 4),
        )
        if not index_q_pad:
            return data, scales
        L = int(index_q_pad)
        b = n // L
        d6 = torch.zeros(b, L + 1, h, 64, dtype=torch.int8, device=data.device)
        s6 = torch.zeros(b, L + 1, h, 4, dtype=torch.uint8, device=data.device)
        d6[:, :L] = data.view(b, L, h, 64)
        s6[:, :L] = scales.view(b, L, h, 4)
        return d6.view(b * (L + 1), h, 64), s6.view(b * (L + 1), h, 4)

    def is_valid(
        self,
        swa: Optional[
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[tuple], Optional[tuple]]
        ],
        main: Optional[tuple] = None,
        index: Optional[tuple] = None,
        index_q: Optional[torch.Tensor] = None,
        index_q_pad: int = 0,
        release_after_wait: bool = False,
        packed_scale_stores: bool = False,
        index_q_rope: Optional[Tuple[torch.Tensor, torch.Tensor, int]] = None,
        rows_ready: bool = False,
        release_at_exit: bool = False,
    ) -> None:
        assert any(t is not None for t in (swa, main, index)), "nothing to store"
        if index_q_rope is not None:
            # one position per query row and head: a [n] tensor would rotate head i with row i's position
            assert (
                index_q is not None
                and index_q_rope[0].numel() == index_q.shape[0] * index_q.shape[1]
            ), "index_q_rope: one int32 position per index-query row and head"
        if index_q_pad:
            assert index_q is not None and index_q.shape[0] % int(index_q_pad) == 0, (
                "index_q_pad: whole requests of index_q_pad rows"
            )
        for name, spec, width in (("swa", swa, 512), ("main", main, 512), ("index", index, 128)):
            if spec is None:
                continue
            pool, slots, values, norm, rope = spec
            assert pool.dtype == torch.uint8, f"{name}: the pool is uint8 bytes"
            assert values.dtype == torch.bfloat16 and values.shape[1:] == (width,), (
                f"{name}: values are bf16 [n, {width}]"
            )
            assert slots.dtype == torch.int64 and slots.shape == (values.shape[0],), (
                f"{name}: slots are int64 [n] flat rows (-1 skips a row)"
            )
        if index_q is not None:
            assert (
                index_q.dtype == torch.bfloat16 and index_q.dim() == 3 and index_q.shape[-1] == 128
            )


csa2_rope_inplace = Csa2RopeInplace()
csa2_store_rows = Csa2StoreRows()

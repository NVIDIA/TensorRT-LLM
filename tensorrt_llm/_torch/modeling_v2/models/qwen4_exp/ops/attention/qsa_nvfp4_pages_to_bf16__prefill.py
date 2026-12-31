# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A batch's pages of an NVFP4 paged K/V pool, widened into a bf16 scratch pool, and the block
table that addresses them there: the context launches over a kv_nvfp4 pool read their requests'
pages through this scratch with the bf16 row-tile kernel, as the fp8 pool's launches do
(`qsa_fp8_pages_to_bf16__prefill`).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.archs import SERVED_ARCHS

# MV2-EXCEPTION(kernel): kept separate from ops/attention/qsa_nvfp4_pages_to_bf16.py so the
# Qwen3.8 NVFP4 and Qwen4 BF16 ModelCores retain their existing compiled JIT variants.

#: Values per e4m3 block scale; e2m1 values per byte; tokens per V scale group.
_SF_VEC = 16
_PER_BYTE = 2
_V_SF_QUAD = 4
#: e2m1 codes 0..7 -> magnitude; bit 3 is the sign.
_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
#: Requests the kernel's page -> request search reads per step (any count: it loops).
_REQUEST_BLOCK = 16
#: Warps of a program (one scratch page: both heads of K and V, 64 KiB written).
_WARPS = 8

#: This checkpoint's K/V geometry and the engine's QSA table at max_seq_len 262144 (8196
#: columns); `slot_pages` role pages a slot hold the layer's two planes among others. With
#: `all_rows` every table row is listed as a request, those without context with no pages (the
#: row-tile pass's listing), and `gen_rows` other rows hold generation pages nothing lists.
_CHECKPOINT = dict(
    kv_heads=2,
    head_dim=256,
    tokens_per_block=32,
    width=8196,
    slots=32,
    slot_pages=2,
    layer=0,
    holes=False,
    global_k=1.0,
    global_v=1.0,
    all_rows=False,
    gen_rows=0,
)


def _spec(kv_lens, **overrides) -> dict:
    """`kv_lens` is one KV length per listed request, in order."""
    return {**_CHECKPOINT, "kv_lens": tuple(kv_lens), **overrides}


@triton.jit
def _e2m1_bytes_times_scale_bf16x2(packed, scale):
    """Four bytes of packed e2m1 (element `j` of the pack is byte `j`) and their four fp32
    scales -> per byte one bf16x2 word: its low nibble (the even element) in the low half,
    each half `RN_bf16(RN_f32(e2m1 x scale))`.

    `cvt.rn.f16x2.e2m1x2` decodes a byte's two codes exactly (f16 holds every e2m1 value,
    -0 included) and `cvt.f32.f16` widens them exactly, so the fp32 operand is the one the
    previous kernel built with integer arithmetic per nibble; `mul.rn.f32` (no FTZ, as
    Triton's `*`) and `cvt.rn.bf16x2.f32` are that kernel's product and rounding. One 32-bit
    load carries eight elements and one scale serves all of them."""
    return tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b8 b0, b1, b2, b3;
        .reg .b32 h0, h1, h2, h3;
        .reg .b16 l0, l1, l2, l3, u0, u1, u2, u3;
        .reg .f32 x0, x1, x2, x3, y0, y1, y2, y3;
        mov.b32 {b0, b1, b2, b3}, $4;
        cvt.rn.f16x2.e2m1x2 h0, b0;
        cvt.rn.f16x2.e2m1x2 h1, b1;
        cvt.rn.f16x2.e2m1x2 h2, b2;
        cvt.rn.f16x2.e2m1x2 h3, b3;
        mov.b32 {l0, u0}, h0;
        mov.b32 {l1, u1}, h1;
        mov.b32 {l2, u2}, h2;
        mov.b32 {l3, u3}, h3;
        cvt.f32.f16 x0, l0;
        cvt.f32.f16 y0, u0;
        cvt.f32.f16 x1, l1;
        cvt.f32.f16 y1, u1;
        cvt.f32.f16 x2, l2;
        cvt.f32.f16 y2, u2;
        cvt.f32.f16 x3, l3;
        cvt.f32.f16 y3, u3;
        mul.rn.f32 x0, x0, $5;
        mul.rn.f32 y0, y0, $5;
        mul.rn.f32 x1, x1, $6;
        mul.rn.f32 y1, y1, $6;
        mul.rn.f32 x2, x2, $7;
        mul.rn.f32 y2, y2, $7;
        mul.rn.f32 x3, x3, $8;
        mul.rn.f32 y3, y3, $8;
        cvt.rn.bf16x2.f32 $0, y0, x0;
        cvt.rn.bf16x2.f32 $1, y1, x1;
        cvt.rn.bf16x2.f32 $2, y2, x2;
        cvt.rn.bf16x2.f32 $3, y3, x3;
        }
        """,
        constraints="=r,=r,=r,=r,r,f,f,f,f",
        args=[packed, scale],
        dtype=tl.int32,
        is_pure=True,
        pack=4,
    )


@triton.jit
def _load_role_page(
    page_bytes,
    scales,
    src,
    resident,
    s_stride_page,
    s_stride_head,
    NUM_KV_HEADS: tl.constexpr,
    TOKENS_PER_BLOCK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    GROUPED: tl.constexpr,
):
    """One role's pool page: `[Hkv * tpb * D / 8, 4]` packed bytes from `page_bytes` (the
    page's first byte; its heads, tokens and bytes are contiguous) and each quad's e4m3 scale
    byte. Bytes come four at a time (a quad is half a 16-value scale group), so the scale
    index is formed once per quad, not once per element."""
    ROW_BYTES: tl.constexpr = HEAD_DIM // 2
    GROUPS: tl.constexpr = HEAD_DIM // 16
    HEAD_QUADS: tl.constexpr = TOKENS_PER_BLOCK * ROW_BYTES // 4
    quad = tl.arange(0, NUM_KV_HEADS * HEAD_QUADS)[:, None]
    lane = tl.arange(0, 4)[None, :]
    head = quad // HEAD_QUADS
    token = (quad // (ROW_BYTES // 4)) % TOKENS_PER_BLOCK
    group = (quad % (ROW_BYTES // 4)) // 2
    packed = tl.load(page_bytes + quad * 4 + lane, mask=resident, other=0)
    if GROUPED:
        # V: four-token scale groups `[tpb / 4, D / 16, 4]` per head page.
        sf_index = (token // 4) * (4 * GROUPS) + group * 4 + token % 4
    else:
        # K: token-major `[tpb, D / 16]` per head page.
        sf_index = token * GROUPS + group
    sf = tl.load(
        scales + src * s_stride_page + head * s_stride_head + sf_index, mask=resident, other=0
    )
    return packed, sf


@triton.jit
def _store_role_page(
    packed,
    sf,
    global_scale,
    out_words,
    NUM_KV_HEADS: tl.constexpr,
    TOKENS_PER_BLOCK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """`_load_role_page`'s bytes widened to bf16 at `out_words` (the scratch page, as int32
    words: one bf16x2 word per packed byte). The scale is the previous kernel's expression."""
    QUADS: tl.constexpr = NUM_KV_HEADS * TOKENS_PER_BLOCK * HEAD_DIM // 8
    quad = tl.arange(0, QUADS)[:, None]
    lane = tl.arange(0, 4)[None, :]
    scale = sf.to(tl.float8e4nv, bitcast=True).to(tl.float32) * tl.load(global_scale)
    words = _e2m1_bytes_times_scale_bf16x2(packed, tl.broadcast_to(scale, [QUADS, 4]))
    tl.store(out_words + quad * 4 + lane, words)


# Per-step and per-engine sizes are not specialized on (none feeds a vector access). The page
# stride is: the engine's is a multiple of 16, which keeps every page base 16-byte aligned.
@triton.jit(
    do_not_specialize=[
        "num_pool_pages",
        "requests",
        "bt_stride",
        "bt_width",
        "table_stride",
        "ks_stride_page",
        "ks_stride_head",
        "vs_stride_page",
        "vs_stride_head",
    ]
)
def _nvfp4_pages_to_bf16_kernel(
    k_cache,
    v_cache,
    k_scale_cache,
    v_scale_cache,
    kv_scale_quant_orig,
    block_table,
    slots,
    counts,
    offsets,
    table,
    k_out,
    v_out,
    num_pool_pages,
    requests,
    stride_page,
    ks_stride_page,
    ks_stride_head,
    vs_stride_page,
    vs_stride_head,
    bt_stride,
    bt_width,
    table_stride,
    NUM_KV_HEADS: tl.constexpr,
    TOKENS_PER_BLOCK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    REQUEST_BLOCK: tl.constexpr,
):
    # One program per scratch page `dst`: its request is the number of requests whose pages
    # end at or before `dst` (`offsets` is the exclusive prefix sum of `counts`).
    dst = tl.program_id(0).to(tl.int64)
    request = 0
    for first in range(0, requests, REQUEST_BLOCK):
        ids = first + tl.arange(0, REQUEST_BLOCK)
        known = ids < requests
        starts = tl.load(offsets + ids, mask=known, other=0)
        ends = starts + tl.load(counts + ids, mask=known, other=0)
        request += tl.sum((known & (ends <= dst)).to(tl.int32), axis=0)
    if request < requests:
        page = dst - tl.load(offsets + request)
        if page < bt_width:
            slot = tl.load(slots + request).to(tl.int64)
            src = tl.load(block_table + slot * bt_stride + page).to(tl.int64)
            resident = (src >= 0) & (src < num_pool_pages)
            src = tl.where(resident, src, 0)
            # Both roles' bytes and scales are loaded before anything is stored: 18 KiB in
            # flight a program, against 64 KiB it writes.
            k_packed, k_sf = _load_role_page(
                k_cache + src * stride_page,
                k_scale_cache,
                src,
                resident,
                ks_stride_page,
                ks_stride_head,
                NUM_KV_HEADS,
                TOKENS_PER_BLOCK,
                HEAD_DIM,
                False,
            )
            v_packed, v_sf = _load_role_page(
                v_cache + src * stride_page,
                v_scale_cache,
                src,
                resident,
                vs_stride_page,
                vs_stride_head,
                NUM_KV_HEADS,
                TOKENS_PER_BLOCK,
                HEAD_DIM,
                True,
            )
            tl.store(table + slot * table_stride + page, tl.where(resident, dst, -1).to(tl.int32))
            PAGE_WORDS: tl.constexpr = NUM_KV_HEADS * TOKENS_PER_BLOCK * HEAD_DIM // 2
            _store_role_page(
                k_packed,
                k_sf,
                kv_scale_quant_orig + 1,
                k_out.to(tl.pointer_type(tl.int32)) + dst * PAGE_WORDS,
                NUM_KV_HEADS,
                TOKENS_PER_BLOCK,
                HEAD_DIM,
            )
            _store_role_page(
                v_packed,
                v_sf,
                kv_scale_quant_orig + 2,
                v_out.to(tl.pointer_type(tl.int32)) + dst * PAGE_WORDS,
                NUM_KV_HEADS,
                TOKENS_PER_BLOCK,
                HEAD_DIM,
            )


class QsaNvfp4PagesToBf16(OpWrapper):
    """K and V of listed requests' pages of an NVFP4 HND paged pool, as bf16 scratch pools,
    and the block table that addresses them there.

    Request `r` lists its first `counts[r]` table pages, `block_table[slots[r], j]` for `j <
    counts[r]`, at scratch pages `offsets[r] + j` (those below `listed`, the scratch's page
    count)::

        k_out[offsets[r] + j][h, t, d] = bf16(e2m1(k_cache[p][h, t, d // 2] nibble d % 2)
                                              * e4m3(k_scale_cache[p][h, t, d // 16])
                                              * kv_scale_quant_orig[1])

    with `p = block_table[slots[r], j]`; V likewise with `kv_scale_quant_orig[2]` and V's
    four-token scale groups (`v_scale_cache[p][h]` laid out `[tpb / 4, D / 16, 4]`). The low
    nibble of a byte is the even element. An e2m1 value times an e4m3 scale has at most six
    significant bits, so with unit (or power-of-two) global scales each value widens exactly to
    bf16 and a bf16 kernel over the scratch reads the values `qsa_paged_sparse_gqa_nvfp4` reads.
    `table[slots[r], j]` becomes `offsets[r] + j`, or -1 where the pool's entry is unmapped or
    out of the pool (whose scratch page is then zeros); the call writes no other entry of
    `table`, which the caller fills with -1. `offsets` is the exclusive prefix sum of `counts`.
    Returns `(k_out, v_out, table)`.

    Bitwise the kernel it replaced, which formed the same fp32 values: `RN_bf16(RN_f32(e2m1 x
    RN_f32(e4m3 x g)))`, the same two IEEE multiplies in the same order, no flush to zero.
    With the engine's unit second-level scales the product is exact (at most 2 x 4 significant
    bits, magnitudes in `[2^-10, 2688]`), so neither rounding fires and the scratch holds the
    values the per-row NVFP4 kernel dequantizes.
    """

    ARCHS = SERVED_ARCHS

    CELLS: tuple[Cell, ...] = (
        Cell(why="one request, one page", spec=_spec((17,))),
        Cell(
            why="three requests, a chunked continuation and two short ones",
            spec=_spec((40000 + 3192, 3000, 900)),
        ),
        Cell(why="holes: unmapped and out-of-pool entries", spec=_spec((4000, 2000), holes=True)),
        Cell(
            why="a tp4 / tep4 rank's single KV head, [128, 8196] table",
            spec=_spec((9000, 2100), kv_heads=1, slots=128),
        ),
        Cell(
            why="the engine's interleaved role planes (26 a slot, the draft layer's last)",
            spec=_spec((12000, 700), slot_pages=26, layer=12),
        ),
        Cell(
            why="non-unit power-of-two global scales",
            spec=_spec((5000,), global_k=0.5, global_v=2.0),
        ),
        Cell(
            why="AgentX deep chunk: one request at 198160 tokens (6193 pages)",
            spec=_spec((198160,), large=True),
        ),
        Cell(
            why="a context server's row-tile listing: all 16 table rows, two with context "
            "(a 100000-token prefix's 8192-token chunk), six generation rows",
            spec=_spec((100000 + 8192, 4000), slots=16, all_rows=True, gen_rows=6),
        ),
        Cell(
            why="an aggregated server's row-tile listing: all 192 table rows, five with "
            "context, 150 generation rows",
            spec=_spec((60000, 30000, 9000, 2100, 700), slots=192, all_rows=True, gen_rows=150),
        ),
    )

    note = """
    Source: one Triton kernel (`_nvfp4_pages_to_bf16_kernel`), one program per scratch page
    (`listed` programs): it finds its request from `offsets` and `counts`, then widens both
    heads of K and V of that pool page. Page ids are widened to int64 before the stride
    products.

    Why this shape. The row-tile pass lists every block-table row as a request (`slots` is
    `arange(rows)`, `counts` zero for rows without context), so a grid over requests launched
    `rows x 1024` programs that nearly all exited at once; a grid over the listed pages
    launches only the work there is. Within a page the packed bytes are read four at a time
    and one scale byte serves eight values; the decode is `cvt.rn.f16x2.e2m1x2` (exact),
    then the fp32 multiply and `cvt.rn.bf16x2.f32` the previous kernel used, so the bytes it
    writes do not change.

    Preconditions: uint8 role planes `[pages, Hkv, tpb, D / 2]` with a page's heads, tokens and
    bytes contiguous (`stride(1) == tpb * D / 2`, `stride(2) == D / 2`, unit last stride; any
    page stride), K's and V's at equal strides; uint8 (e4m3 bits) scale planes `[pages, Hkv,
    tpb, D / 16]` with each head page contiguous (`stride(2) == D / 16`, unit last stride; any
    page and head strides), V's in four-token groups; `tpb % 4 == 0`; `kv_scale_quant_orig` a
    contiguous fp32 `[3]`; `k_out` / `v_out` contiguous bf16 `[listed, Hkv, tpb, D]`; `table`
    int32 of `block_table`'s shape; `offsets` the exclusive prefix sum of `counts` (counts
    non-negative); `Hkv * tpb * D / 8` a power of two (one program holds a page) and the
    scratch 4-byte aligned (written as int32 words). Bitwise deterministic (an exact
    widening). Needs `cvt.rn.f16x2.e2m1x2` (sm_100 and later: every served GPU).
    """

    def __call__(
        self,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        k_scale_cache: torch.Tensor,
        v_scale_cache: torch.Tensor,
        kv_scale_quant_orig: torch.Tensor,
        block_table: torch.Tensor,
        slots: torch.Tensor,
        counts: torch.Tensor,
        offsets: torch.Tensor,
        table: torch.Tensor,
        k_out: torch.Tensor,
        v_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        requests, listed = slots.shape[0], k_out.shape[0]
        pages, heads, tpb, half = k_cache.shape
        dim = half * _PER_BYTE
        groups = dim // _SF_VEC
        if k_cache.dtype != torch.uint8 or v_cache.dtype != torch.uint8:
            raise ValueError("the widening copy reads packed e2m1 (uint8) K/V planes")
        if k_cache.stride() != v_cache.stride() or k_cache.stride()[1:] != (tpb * half, half, 1):
            raise ValueError("K/V planes must share strides with contiguous head pages")
        if tpb % _V_SF_QUAD or dim % _SF_VEC:
            raise ValueError("tokens_per_block must be a multiple of 4 and head_dim of 16")
        for name, plane in (("k_scale_cache", k_scale_cache), ("v_scale_cache", v_scale_cache)):
            if (
                plane.dtype != torch.uint8
                or tuple(plane.shape) != (pages, heads, tpb, groups)
                or plane.stride()[2:] != (groups, 1)
            ):
                raise ValueError(
                    f"{name} must be uint8 [pages, Hkv, tpb, D/16], head pages contiguous"
                )
        if (
            kv_scale_quant_orig.dtype != torch.float32
            or kv_scale_quant_orig.shape != (3,)
            or not kv_scale_quant_orig.is_contiguous()
        ):
            raise ValueError("kv_scale_quant_orig must be a contiguous fp32 [3]")
        if not (k_out.is_contiguous() and v_out.is_contiguous()):
            raise ValueError("the bf16 scratch pools must be contiguous")
        if k_out.data_ptr() % 4 or v_out.data_ptr() % 4:
            raise ValueError("the bf16 scratch pools are written as int32 words: 4-byte aligned")
        if k_out.dtype != torch.bfloat16 or tuple(k_out.shape[1:]) != (heads, tpb, dim):
            raise ValueError("the scratch pools must be bf16 pages of the pool's geometry")
        if (heads * tpb * half // 4) & (heads * tpb * half // 4 - 1):
            raise ValueError("a page's packed bytes must be a power-of-two number of 4-byte words")
        if requests and listed:
            # The page -> request search reads `REQUEST_BLOCK` requests a step: the whole
            # table (16 rows at a context server, up to a few hundred aggregated) in one or two.
            block = max(_REQUEST_BLOCK, min(triton.next_power_of_2(requests), 256))
            _nvfp4_pages_to_bf16_kernel[(listed,)](
                k_cache,
                v_cache,
                k_scale_cache,
                v_scale_cache,
                kv_scale_quant_orig,
                block_table,
                slots,
                counts,
                offsets,
                table,
                k_out,
                v_out,
                pages,
                requests,
                k_cache.stride(0),
                k_scale_cache.stride(0),
                k_scale_cache.stride(1),
                v_scale_cache.stride(0),
                v_scale_cache.stride(1),
                block_table.stride(0),
                block_table.shape[1],
                table.stride(0),
                NUM_KV_HEADS=heads,
                TOKENS_PER_BLOCK=tpb,
                HEAD_DIM=dim,
                REQUEST_BLOCK=block,
                num_warps=_WARPS,
            )
        return k_out, v_out, table

    def reference(
        self,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        k_scale_cache: torch.Tensor,
        v_scale_cache: torch.Tensor,
        kv_scale_quant_orig: torch.Tensor,
        block_table: torch.Tensor,
        slots: torch.Tensor,
        counts: torch.Tensor,
        offsets: torch.Tensor,
        table: torch.Tensor,
        k_out: torch.Tensor,
        v_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        k_ref, v_ref, table_ref = k_out.clone(), v_out.clone(), table.clone()
        listed, pool_pages = k_out.shape[0], k_cache.shape[0]
        _, heads, tpb, half = k_cache.shape
        groups = half * _PER_BYTE // _SF_VEC
        lut = torch.tensor(
            [*_E2M1_VALUES, *(-v for v in _E2M1_VALUES)], dtype=torch.float64, device=k_cache.device
        )
        global_k, global_v = (float(x) for x in kv_scale_quant_orig[1:].tolist())

        def widen(packed, scales, global_scale):
            # packed [n, H, tpb, D/2] uint8, scales [n, H, tpb, D/16] f64 in token order.
            lo = lut[(packed & 15).long()]
            hi = lut[(packed >> 4).long()]
            values = torch.stack([lo, hi], dim=-1).reshape(*packed.shape[:-1], 2 * half)
            return values * scales.repeat_interleave(_SF_VEC, dim=-1) * global_scale

        for r in range(slots.shape[0]):
            slot, base = int(slots[r]), int(offsets[r])
            count = max(0, min(int(counts[r]), block_table.shape[1], listed - base))
            if count == 0:
                continue
            src = block_table[slot, :count].long()
            resident = (src >= 0) & (src < pool_pages)
            dst = torch.arange(base, base + count, device=src.device)
            table_ref[slot, :count] = torch.where(resident, dst, -1).to(table.dtype)
            safe = torch.where(resident, src, 0)
            keep = resident[:, None, None, None]
            k_sf = k_scale_cache[safe].view(torch.float8_e4m3fn).double()
            v_sf = (
                v_scale_cache[safe]
                .view(torch.float8_e4m3fn)
                .double()
                .reshape(count, heads, tpb // _V_SF_QUAD, groups, _V_SF_QUAD)
                .permute(0, 1, 2, 4, 3)
                .reshape(count, heads, tpb, groups)
            )
            k_vals = widen(k_cache[safe], k_sf, global_k)
            v_vals = widen(v_cache[safe], v_sf, global_v)
            k_ref[base : base + count] = torch.where(keep, k_vals, 0.0).to(k_out.dtype)
            v_ref[base : base + count] = torch.where(keep, v_vals, 0.0).to(v_out.dtype)
        return k_ref, v_ref, table_ref


qsa_nvfp4_pages_to_bf16 = QsaNvfp4PagesToBf16()

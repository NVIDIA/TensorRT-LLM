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

#: Values per e4m3 block scale; e2m1 values per byte; tokens per V scale group.
_SF_VEC = 16
_PER_BYTE = 2
_V_SF_QUAD = 4
#: Packed bytes a program widens per loop step (twice as many bf16 values).
_CHUNK = 2048
#: e2m1 codes 0..7 -> magnitude; bit 3 is the sign.
_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

#: This checkpoint's K/V geometry and the engine's QSA table at max_seq_len 262144 (8196
#: columns); `slot_pages` role pages a slot hold the layer's two planes among others.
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
)


def _spec(kv_lens, **overrides) -> dict:
    """`kv_lens` is one KV length per listed request, in order."""
    return {**_CHECKPOINT, "kv_lens": tuple(kv_lens), **overrides}


@triton.jit
def _e2m1_to_f32(code):
    """e2m1 code (0..15, bit 3 the sign) -> its value, exactly."""
    code = code.to(tl.int32)
    magnitude_code = code & 7
    exponent = magnitude_code >> 1
    mantissa = (magnitude_code & 1).to(tl.float32)
    magnitude = tl.where(
        exponent == 0,
        0.5 * mantissa,
        (2.0 + mantissa) * (1 << exponent).to(tl.float32) * 0.25,
    )
    return tl.where((code & 8) != 0, -magnitude, magnitude)


# Per-step and per-engine sizes are not specialized on (none feeds a vector access).
@triton.jit(
    do_not_specialize=[
        "num_pool_pages",
        "listed",
        "bt_stride",
        "table_stride",
        "stride_page",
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
    listed,
    stride_page,
    ks_stride_page,
    ks_stride_head,
    vs_stride_page,
    vs_stride_head,
    bt_stride,
    table_stride,
    TOKENS_PER_BLOCK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE_BYTES: tl.constexpr,
    CHUNK: tl.constexpr,
):
    HALF: tl.constexpr = HEAD_DIM // 2
    GROUPS: tl.constexpr = HEAD_DIM // 16
    request = tl.program_id(0)
    count = tl.load(counts + request)
    base = tl.load(offsets + request).to(tl.int64)
    slot = tl.load(slots + request).to(tl.int64)
    global_k = tl.load(kv_scale_quant_orig + 1)
    global_v = tl.load(kv_scale_quant_orig + 2)
    for page in range(tl.program_id(1), count, tl.num_programs(1)):
        dst = base + page
        if dst < listed:
            src = tl.load(block_table + slot * bt_stride + page).to(tl.int64)
            resident = (src >= 0) & (src < num_pool_pages)
            tl.store(table + slot * table_stride + page, tl.where(resident, dst, -1).to(tl.int32))
            safe = tl.where(resident, src, 0)
            for start in tl.static_range(0, PAGE_BYTES, CHUNK):
                # Byte `e` of the page is head `e // (tpb * D/2)`, token `(e // (D/2)) % tpb`,
                # columns `2 c` (low nibble) and `2 c + 1` (high nibble) of `c = e % (D/2)`.
                e = start + tl.arange(0, CHUNK)
                head = e // (TOKENS_PER_BLOCK * HALF)
                token = (e // HALF) % TOKENS_PER_BLOCK
                group = (e % HALF) // (16 // 2)
                k_bytes = tl.load(k_cache + safe * stride_page + e, mask=resident, other=0)
                v_bytes = tl.load(v_cache + safe * stride_page + e, mask=resident, other=0)
                k_sf = tl.load(
                    k_scale_cache
                    + safe * ks_stride_page
                    + head * ks_stride_head
                    + token * GROUPS
                    + group,
                    mask=resident,
                    other=0,
                )
                v_sf = tl.load(
                    v_scale_cache
                    + safe * vs_stride_page
                    + head * vs_stride_head
                    + (token // 4) * (4 * GROUPS)
                    + group * 4
                    + token % 4,
                    mask=resident,
                    other=0,
                )
                k_scale = k_sf.to(tl.float8e4nv, bitcast=True).to(tl.float32) * global_k
                v_scale = v_sf.to(tl.float8e4nv, bitcast=True).to(tl.float32) * global_v
                k_lo = _e2m1_to_f32(k_bytes & 15) * k_scale
                k_hi = _e2m1_to_f32(k_bytes >> 4) * k_scale
                v_lo = _e2m1_to_f32(v_bytes & 15) * v_scale
                v_hi = _e2m1_to_f32(v_bytes >> 4) * v_scale
                dst_elems = dst * (2 * PAGE_BYTES) + 2 * start + tl.arange(0, 2 * CHUNK)
                tl.store(
                    k_out + dst_elems, tl.reshape(tl.join(k_lo, k_hi), [2 * CHUNK]).to(tl.bfloat16)
                )
                tl.store(
                    v_out + dst_elems, tl.reshape(tl.join(v_lo, v_hi), [2 * CHUNK]).to(tl.bfloat16)
                )


#: Programs per request; each strides the request's pages.
_PAGE_PROGRAMS = 1024  # capacity: fixed: a launch width; a request may list any page count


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
    )

    note = """
    Source: one Triton kernel (`_nvfp4_pages_to_bf16_kernel`), `(requests, min(width, 1024))`
    programs, each striding its request's pages. Page ids are widened to int64 before the
    stride products.

    Preconditions: uint8 role planes `[pages, Hkv, tpb, D / 2]` with a page's heads, tokens and
    bytes contiguous (`stride(1) == tpb * D / 2`, `stride(2) == D / 2`, unit last stride; any
    page stride), K's and V's at equal strides; uint8 (e4m3 bits) scale planes `[pages, Hkv,
    tpb, D / 16]` with each head page contiguous (`stride(2) == D / 16`, unit last stride; any
    page and head strides), V's in four-token groups; `tpb % 4 == 0`; `kv_scale_quant_orig` a
    contiguous fp32 `[3]`; `k_out` / `v_out` contiguous bf16 `[listed, Hkv, tpb, D]`; `table`
    int32 of `block_table`'s shape. Bitwise deterministic (an exact widening).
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
        if k_out.dtype != torch.bfloat16 or tuple(k_out.shape[1:]) != (heads, tpb, dim):
            raise ValueError("the scratch pools must be bf16 pages of the pool's geometry")
        page_bytes = heads * tpb * half
        if requests and listed:
            _nvfp4_pages_to_bf16_kernel[(requests, min(block_table.shape[1], _PAGE_PROGRAMS))](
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
                listed,
                k_cache.stride(0),
                k_scale_cache.stride(0),
                k_scale_cache.stride(1),
                v_scale_cache.stride(0),
                v_scale_cache.stride(1),
                block_table.stride(0),
                table.stride(0),
                TOKENS_PER_BLOCK=tpb,
                HEAD_DIM=dim,
                PAGE_BYTES=page_bytes,
                CHUNK=min(_CHUNK, page_bytes),
                num_warps=8,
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

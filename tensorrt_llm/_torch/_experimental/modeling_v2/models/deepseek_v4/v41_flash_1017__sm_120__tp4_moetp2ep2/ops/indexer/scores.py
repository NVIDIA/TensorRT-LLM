# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CSA2 indexer scores over packed FP4 index rows, with cz-inference-engine's roundings (Triton).

Ported from cz-inference-engine 04989526 (recipes/deepseek_v41/fast_ops.py ``_index_paged_kernel`` /
``_index_scores_kernel`` with ``PACKED``, kernels/fp4_rows.py ``fp4_rows_tile``). Per (query row, key) and head h:

    s_h = bf16(q_h . k)        FP32 dot of the decoded rows (tl.dot over the full 128 dims)
    s_h = relu(s_h)
    p_h = bf16(s_h * w_h)      w in FP32 (TensorRT-LLM's index weights are bf16 * 2^-6, exact in FP32)
    acc += p_h                 FP32, head order 0..H-1
    score = bf16(acc)

Rows are TensorRT-LLM's CSA2 index format (quantization.py, ``"index"``): 64 bytes of E2M1 codes (element 2j in the
low nibble of byte j) and four UE8M0 scale bytes, one per 32 elements. A row decodes to
``bf16(e2m1(code) * 2^(byte - 127))`` in FP32 (byte 0 decodes to scale 0.0, as in czie; the CSA2 writers clamp the
block amax so they never emit byte 0), bitwise the BF16 value of the qdq. Queries arrive packed the same way
(``index_q`` int8 [n, H, 64] + UE8M0 [n, H, 4] from the QuantizeScatter kernel) and decode in-kernel to the same
BF16 values czie's ``rope_qdq_fp4`` produced.

``paged_decode_scores`` (czie ``index_scores_paged_fp4`` / ``_cand_fp4``) reads the keys in place from the
native page-footer index pages (``CSA2CacheManager.get_index_pages``: ``[pages, 64, 1, 68]`` views whose 64-row
pages hold 64 x 64 code bytes then 64 x 4 scale bytes), resolving logical position -> owner page table -> slot ->
(page, row) the way ``IndexKeyGatherKernel`` does. Columns are logical positions ``[0, width)`` or, for candidate
consumers, the published candidate positions. Positions that are negative, not visible, past ``max_positions``,
unmapped or past the pool score -inf, and a tile with no valid column reads no keys (the decode width is the
static ``max_seq_len / ratio``; the visible prefix is usually far shorter).

``prefill_scores`` (czie ``index_scores_fp4``) scores query rows against one request's gathered key prefix
(``gather_owner_index_keys``: int8 [C, 64] codes + int32 [C] scale words), -inf where the shared logical position
is unbacked or not visible to the row.

Every product is exact (E2M1 values times powers of two), so the FP32 dot is the reference's whenever the exact sum
fits FP32's 24-bit significand (the usual case; czie's claim and its checks). Each wrapper returns ``None`` when the
route does not apply (no Triton / CUDA, other dtypes or layouts), so callers keep their path.
"""

from __future__ import annotations

from typing import Optional

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None
    tl = None

INDEX_DIM = 128
INDEX_CODE_BYTES = INDEX_DIM // 2
INDEX_PAGE_ROWS = 64
# Byte offset of a native index page's scale footer (64 rows x 64 code bytes).
INDEX_FOOTER_OFFSET = INDEX_PAGE_ROWS * INDEX_CODE_BYTES

# czie's packed decode config (experiments/czeo/packed_index_k_bench.py, job 3196: BC 64 / 2 warps / cvt decode best
# or within noise at m = 8 / 32 x c = 36864) and prefill config (BM 32 / BN 128 / 4 warps / 2 stages, integer decode).
DECODE_CFG = {"BC": 64, "num_warps": 2}
PREFILL_CFG = {"BM": 32, "BN": 128, "num_warps": 4, "num_stages": 2, "DEC": 0}
UNPACK_ROWS = 32

_DEC: dict = {}

if triton is not None:

    @triton.jit
    def _e2m1x2_f32(b):
        """uint8 b -> (low nibble, high nibble) as exact FP32 E2M1 values (incl. -0.0): one
        cvt.rn.f16x2.e2m1x2 per byte (sm_100a / sm_120a) and two exact cvt.f32.f16."""
        return tl.inline_asm_elementwise(
            asm="""
            {
            .reg .b8 q0, q1, q2, q3;
            .reg .b32 d0, d1, d2, d3;
            .reg .b16 l0, l1, l2, l3, h0, h1, h2, h3;
            mov.b32 {q0, q1, q2, q3}, $8;
            cvt.rn.f16x2.e2m1x2 d0, q0;
            cvt.rn.f16x2.e2m1x2 d1, q1;
            cvt.rn.f16x2.e2m1x2 d2, q2;
            cvt.rn.f16x2.e2m1x2 d3, q3;
            mov.b32 {l0, h0}, d0;
            mov.b32 {l1, h1}, d1;
            mov.b32 {l2, h2}, d2;
            mov.b32 {l3, h3}, d3;
            cvt.f32.f16 $0, l0;
            cvt.f32.f16 $1, l1;
            cvt.f32.f16 $2, l2;
            cvt.f32.f16 $3, l3;
            cvt.f32.f16 $4, h0;
            cvt.f32.f16 $5, h1;
            cvt.f32.f16 $6, h2;
            cvt.f32.f16 $7, h3;
            }
            """,
            constraints="=r,=r,=r,=r,=r,=r,=r,=r,r",
            args=[b],
            dtype=(tl.float32, tl.float32),
            is_pure=True,
            pack=4,
        )

    @triton.jit
    def _fp4_rows(p_ptr, code_off, scale_word, rmask, D: tl.constexpr, DEC: tl.constexpr,
                  ALIGN: tl.constexpr):
        """R packed index rows -> [R, D] BF16. ``code_off`` [R] int64: byte offsets (from ``p_ptr``, multiples of
        ALIGN >= 4) of each row's D/2 code bytes; ``scale_word`` [R] int32: its four UE8M0 bytes (block b in bits
        8b..8b+7). Rows where ``rmask`` is False read no codes and decode to +0.0.
        DEC 1: cvt.rn.f16x2.e2m1x2; DEC 0: integer bit decode. Both give the exact FP32 E2M1 value times the
        FP32 scale 2^(byte - 127) (bits byte << 23), one BF16 rounding (czie fp4_rows_tile, UE8M0, 1 x 32)."""
        code_off = tl.multiple_of(code_off, ALIGN)
        m2 = rmask[:, None]
        if DEC == 1:
            j = tl.arange(0, D // 2)
            cb = tl.load(p_ptr + code_off[:, None] + j[None, :], mask=m2, other=0)
            lo, hi = _e2m1x2_f32(cb)
            sb = (scale_word[:, None] >> ((j // 16) * 8)[None, :]) & 0xFF
            s = (sb << 23).to(tl.float32, bitcast=True)
            v = tl.reshape(tl.join((lo * s).to(tl.bfloat16), (hi * s).to(tl.bfloat16)),
                           [code_off.shape[0], D])
        else:
            d = tl.arange(0, D)
            w_ptr = p_ptr.to(tl.pointer_type(tl.int32))
            cw = tl.load(w_ptr + (code_off // 4)[:, None] + (d // 8)[None, :], mask=m2, other=0)
            code = (cw >> ((d % 8) * 4)[None, :]) & 0xF
            sb = (scale_word[:, None] >> ((d // 32) * 8)[None, :]) & 0xFF
            mag = code & 7
            bits = tl.where(mag > 1, (mag << 22) + 0x3F000000, mag * 0x3F000000) | ((code & 8) << 28)
            s = (sb << 23).to(tl.float32, bitcast=True)
            v = (bits.to(tl.float32, bitcast=True) * s).to(tl.bfloat16)
        return v

    @triton.jit
    def _head_sum(s, wv, hh, H: tl.constexpr, BR: tl.constexpr):
        """[BR, HP] FP32 dots -> [BR] FP32: relu(bf16(s)) * w_h rounded to BF16, summed in head order."""
        s = tl.maximum(s.to(tl.bfloat16).to(tl.float32), 0.0)
        p = (s * wv[None, :]).to(tl.bfloat16).to(tl.float32)
        acc = tl.zeros([BR], dtype=tl.float32)
        for h in tl.static_range(H):
            acc += tl.sum(tl.where(hh[None, :] == h, p, 0.0), axis=1)
        return acc

    @triton.jit
    def _paged_tile(q_ptr, qs_ptr, w_ptr, pages_ptr, slot, valid, g, w_stride, page_bytes,
                    H: tl.constexpr, HP: tl.constexpr, D: tl.constexpr, BC: tl.constexpr, DEC: tl.constexpr,
                    ALIGN: tl.constexpr, QALIGN: tl.constexpr):
        slot = tl.where(valid, slot, 0)
        page = slot // 64
        row = slot - page * 64
        base = page * page_bytes
        code_off = base + row * (D // 2)
        sw = tl.load(pages_ptr.to(tl.pointer_type(tl.int32)) + (base + 64 * (D // 2) + row * 4) // 4,
                     mask=valid, other=0)
        kt = _fp4_rows(pages_ptr, code_off, sw, valid, D, DEC, ALIGN)  # [BC, D]
        hh = tl.arange(0, HP)
        hm = hh < H
        qrow = g * H + hh
        qsw = tl.load(qs_ptr + qrow, mask=hm, other=0)
        qt = _fp4_rows(q_ptr, qrow * (D // 2), qsw, hm, D, DEC, QALIGN)  # [HP, D]
        s = tl.dot(kt, tl.trans(qt))  # [BC, HP] fp32
        wv = tl.load(w_ptr + g * w_stride + hh, mask=hm, other=0.0).to(tl.float32)
        return _head_sum(s, wv, hh, H, BC)

    @triton.jit(do_not_specialize=["row0", "row_end", "table_rows", "table_cols", "table_stride", "capacity",
                                   "table_ptr", "req_ptr", "vis_ptr"])
    def _paged_decode_scores_kernel(
        q_ptr, qs_ptr, w_ptr, pages_ptr, table_ptr, req_ptr, vis_ptr, pos_ptr, out_ptr,
        row0, row_end, width, w_stride, out_stride, pos_stride,
        page_bytes, capacity, table_rows, table_cols, table_stride, page_size, max_positions,
        H: tl.constexpr, HP: tl.constexpr, D: tl.constexpr, BC: tl.constexpr, HAS_POS: tl.constexpr,
        DEC: tl.constexpr, ALIGN: tl.constexpr, QALIGN: tl.constexpr, SKIP_EMPTY: tl.constexpr,
    ):
        """One program per (local row i, tile of BC columns). Local row i scores batch row
        g = min(row0 + i, row_end - 1) (the row-parallel split pads the last rank with copies of the last row)."""
        i = tl.program_id(0)
        cb = tl.program_id(1)
        g = tl.minimum(row0 + i, row_end - 1).to(tl.int64)
        c = cb * BC + tl.arange(0, BC)
        cm = c < width
        if HAS_POS:
            pos = tl.load(pos_ptr + g * pos_stride + c, mask=cm, other=-1).to(tl.int64)
        else:
            pos = c.to(tl.int64)
        req = tl.load(req_ptr + g).to(tl.int64)
        vis = tl.load(vis_ptr + g).to(tl.int64)
        safe = tl.maximum(pos, 0)
        col = safe // page_size
        valid = cm & (pos >= 0) & (pos < vis) & (pos < max_positions) & (col < table_cols)
        valid = valid & (req >= 0) & (req < table_rows)
        req_c = tl.minimum(tl.maximum(req, 0), table_rows - 1)
        phys = tl.load(table_ptr + req_c * table_stride + col, mask=valid, other=-1).to(tl.int64)
        slot = phys * page_size + (safe - col * page_size)
        valid = valid & (phys >= 0) & (slot < capacity)
        optr = out_ptr + i.to(tl.int64) * out_stride + c
        if SKIP_EMPTY:
            if tl.max(valid.to(tl.int32), axis=0) > 0:
                acc = _paged_tile(q_ptr, qs_ptr, w_ptr, pages_ptr, slot, valid, g, w_stride, page_bytes,
                                  H, HP, D, BC, DEC, ALIGN, QALIGN)
                tl.store(optr, tl.where(valid, acc, float("-inf")).to(tl.bfloat16), mask=cm)
            else:
                tl.store(optr, tl.full([BC], float("-inf"), tl.float32).to(tl.bfloat16), mask=cm)
        else:
            acc = _paged_tile(q_ptr, qs_ptr, w_ptr, pages_ptr, slot, valid, g, w_stride, page_bytes,
                              H, HP, D, BC, DEC, ALIGN, QALIGN)
            tl.store(optr, tl.where(valid, acc, float("-inf")).to(tl.bfloat16), mask=cm)

    @triton.jit
    def _prefill_tile(q_ptr, w_ptr, kd_ptr, ks_ptr, m64, mm, c, cm, w_stride,
                      H: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                      DEC: tl.constexpr, ALIGN: tl.constexpr):
        c64 = c.to(tl.int64)
        sw = tl.load(ks_ptr + c64, mask=cm, other=0)
        kt = tl.trans(_fp4_rows(kd_ptr, c64 * (D // 2), sw, cm, D, DEC, ALIGN))  # [D, BN]
        d = tl.arange(0, D)
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        for h in tl.static_range(H):
            qh = tl.load(q_ptr + m64[:, None] * (H * D) + h * D + d[None, :], mask=mm[:, None], other=0.0)
            s = tl.dot(qh, kt)
            s = tl.maximum(s.to(tl.bfloat16).to(tl.float32), 0.0)
            wv = tl.load(w_ptr + m64 * w_stride + h, mask=mm, other=0.0).to(tl.float32)
            acc += (s * wv[:, None]).to(tl.bfloat16).to(tl.float32)
        return acc

    @triton.jit(do_not_specialize=["n", "C", "vis_ptr"])
    def _prefill_scores_kernel(
        q_ptr, w_ptr, kd_ptr, ks_ptr, lp_ptr, vis_ptr, out_ptr, n, C, w_stride, out_stride,
        H: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, HAS_LP: tl.constexpr,
        DEC: tl.constexpr, ALIGN: tl.constexpr, SKIP_EMPTY: tl.constexpr,
    ):
        """One program per [BM queries x BN keys] tile; the key tile is decoded once for all heads."""
        pn = tl.program_id(0)
        pm = tl.program_id(1)
        m = pm * BM + tl.arange(0, BM)
        mm = m < n
        m64 = m.to(tl.int64)
        c = pn * BN + tl.arange(0, BN)
        cm = c < C
        vis = tl.load(vis_ptr + m64, mask=mm, other=0).to(tl.int64)
        if HAS_LP:
            lp = tl.load(lp_ptr + c, mask=cm, other=-1).to(tl.int64)
        else:
            lp = c.to(tl.int64)
        valid = mm[:, None] & cm[None, :] & (lp[None, :] >= 0) & (lp[None, :] < vis[:, None])
        optrs = out_ptr + m64[:, None] * out_stride + c[None, :]
        smask = mm[:, None] & cm[None, :]
        if SKIP_EMPTY:
            if tl.max(tl.max(valid.to(tl.int32), axis=1), axis=0) > 0:
                acc = _prefill_tile(q_ptr, w_ptr, kd_ptr, ks_ptr, m64, mm, c, cm, w_stride, H, D, BM, BN, DEC,
                                    ALIGN)
                tl.store(optrs, tl.where(valid, acc, float("-inf")).to(tl.bfloat16), mask=smask)
            else:
                tl.store(optrs, tl.full([BM, BN], float("-inf"), tl.float32).to(tl.bfloat16), mask=smask)
        else:
            acc = _prefill_tile(q_ptr, w_ptr, kd_ptr, ks_ptr, m64, mm, c, cm, w_stride, H, D, BM, BN, DEC, ALIGN)
            tl.store(optrs, tl.where(valid, acc, float("-inf")).to(tl.bfloat16), mask=smask)

    @triton.jit
    def _unpack_rows_kernel(d_ptr, s_ptr, out_ptr, n_rows, D: tl.constexpr, BR: tl.constexpr,
                            DEC: tl.constexpr, ALIGN: tl.constexpr):
        r = tl.program_id(0).to(tl.int64) * BR + tl.arange(0, BR)
        rm = r < n_rows
        sw = tl.load(s_ptr + r, mask=rm, other=0)
        v = _fp4_rows(d_ptr, r * (D // 2), sw, rm, D, DEC, ALIGN)
        d = tl.arange(0, D)
        tl.store(out_ptr + r[:, None] * D + d[None, :], v, mask=rm[:, None])


def triton_available() -> bool:
    return triton is not None


def _align(t: torch.Tensor, *strides: int) -> int:
    """The largest of 16 / 8 / 4 dividing the data pointer and every byte stride (0 when not 4-byte aligned)."""
    a = t.data_ptr()
    for s in strides:
        a |= int(s)
    a |= 16
    for v in (16, 8, 4):
        if a % v == 0:
            return v
    return 0


def _scale_words(q_scale: torch.Tensor, rows: int) -> Optional[torch.Tensor]:
    """UE8M0 query scales (uint8 [..., 4] or int32 words) as contiguous int32 [rows]."""
    if q_scale.dtype not in (torch.uint8, torch.int8, torch.int32):
        return None
    words = q_scale.contiguous().view(torch.int32).reshape(-1)
    return words if words.numel() == rows else None


def _unpack(data: torch.Tensor, words: torch.Tensor, rows: int, dec: int) -> torch.Tensor:
    out = torch.empty((rows, INDEX_DIM), dtype=torch.bfloat16, device=data.device)
    if rows:
        _unpack_rows_kernel[(triton.cdiv(rows, UNPACK_ROWS),)](
            data, words, out, rows, D=INDEX_DIM, BR=UNPACK_ROWS, DEC=dec, ALIGN=_align(data, INDEX_CODE_BYTES),
            num_warps=4)
    return out


def dec_mode(device: torch.device) -> int:
    """1 (cvt.rn.f16x2.e2m1x2) when this Triton build compiles it for the device and it decodes bitwise like the
    integer path, else 0. Probed once per device outside graph capture (call ``warmup`` before capturing)."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    mode = _DEC.get(idx)
    if mode is not None:
        return mode
    if torch.cuda.is_current_stream_capturing():
        return 0
    mode = 0
    if torch.cuda.get_device_capability(idx)[0] >= 10:
        try:
            gen = torch.Generator(device="cpu").manual_seed(0)
            data = torch.randint(0, 256, (256, INDEX_CODE_BYTES), dtype=torch.uint8, generator=gen).to(device)
            sbytes = torch.randint(100, 150, (256, 4), dtype=torch.uint8, generator=gen).to(device)
            words = sbytes.view(torch.int32).reshape(-1)
            a = _unpack(data, words, 256, 1)
            b = _unpack(data, words, 256, 0)
            mode = 1 if torch.equal(a.view(torch.int16), b.view(torch.int16)) else 0
        except Exception:  # noqa: BLE001 - a Triton without the e2m1x2 conversion for this target
            mode = 0
    _DEC[idx] = mode
    return mode


def unpack_index_rows(data: torch.Tensor, scale: torch.Tensor) -> Optional[torch.Tensor]:
    """Packed index rows (int8/uint8 [..., 64] codes, UE8M0 [..., 4] bytes or int32 [...] words) -> BF16 [..., 128]."""
    if triton is None or not data.is_cuda or data.shape[-1] != INDEX_CODE_BYTES:
        return None
    lead = data.shape[:-1]
    rows = data.numel() // INDEX_CODE_BYTES
    words = _scale_words(scale, rows)
    if words is None:
        return None
    data = data.contiguous().view(torch.uint8)
    if _align(data, INDEX_CODE_BYTES) < 4:
        data = data.clone()
    return _unpack(data, words, rows, dec_mode(data.device)).view(*lead, INDEX_DIM)


def paged_decode_scores(
    q_data: torch.Tensor,
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    pages: torch.Tensor,
    table: torch.Tensor,
    requests: torch.Tensor,
    visible: torch.Tensor,
    page_size: int,
    max_positions: int,
    width: int,
    row0: int,
    rows: int,
    row_end: int,
    positions: Optional[torch.Tensor] = None,
    skip_empty: bool = True,
) -> Optional[torch.Tensor]:
    """BF16 ``[rows, width]`` scores of batch rows ``min(row0 + i, row_end - 1)`` over packed paged index keys.

    ``q_data`` int8/uint8 [count, H, 64] and ``q_scale`` UE8M0 [count, H, 4] (or int32 [count, H]): the packed
    index queries; ``weights`` [count, H] FP32 or BF16 (the scaled index weights); ``pages`` the
    ``[P, 64, 1, 68]`` native index pages; ``table`` int32 [requests, cols] the owner's page table (GLOBAL pages of
    ``page_size`` logical positions); ``requests`` [count] the token -> request row; ``visible`` [count] the
    visible key counts. Column ``j`` of row i is logical position ``j`` or ``positions[g, j]`` (int32/int64
    [count, width]: published candidates, -1 padded). Every column that is not a valid visible backed position
    scores -inf. ``None`` when the route does not apply.
    """
    if triton is None or not q_data.is_cuda or rows <= 0 or width <= 0:
        return None
    if q_data.dim() != 3 or q_data.shape[2] != INDEX_CODE_BYTES or q_data.dtype not in (torch.int8, torch.uint8):
        return None
    count, heads = q_data.shape[0], q_data.shape[1]
    if not (1 <= heads <= 64) or not (1 <= row_end <= count) or row0 < 0:
        return None
    words = _scale_words(q_scale, count * heads)
    if words is None or weights.shape != (count, heads) or weights.dtype not in (torch.float32, torch.bfloat16):
        return None
    if weights.stride(1) != 1 or not q_data.is_contiguous():
        return None
    if (pages.dtype != torch.uint8 or pages.dim() != 4 or tuple(pages.shape[1:]) != (64, 1, 68)
            or pages.stride(3) != 1 or pages.stride(1) != 68 or pages.shape[0] == 0):
        return None
    page_bytes = pages.stride(0)
    align = _align(pages, page_bytes, INDEX_CODE_BYTES)
    qalign = _align(q_data, INDEX_CODE_BYTES)
    if align < 4 or qalign < 4 or page_bytes < 64 * 68:
        return None
    if table.dtype != torch.int32 or table.dim() != 2 or (table.shape[1] > 1 and table.stride(1) != 1):
        return None
    if requests.dim() != 1 or requests.shape[0] < row_end or requests.dtype not in (torch.int32, torch.int64):
        return None
    if visible.dim() != 1 or visible.shape[0] < row_end or visible.dtype not in (torch.int32, torch.int64):
        return None
    if requests.stride(0) != 1 or visible.stride(0) != 1:
        return None
    if positions is not None and (
        positions.dim() != 2 or positions.shape[1] != width or positions.shape[0] < row_end
        or positions.dtype not in (torch.int32, torch.int64) or (width > 1 and positions.stride(1) != 1)
    ):
        return None
    out = torch.empty((rows, width), dtype=torch.bfloat16, device=q_data.device)
    cfg = DECODE_CFG
    hp = max(16, triton.next_power_of_2(heads))
    table_rows, table_cols = int(table.shape[0]), int(table.shape[1])
    _paged_decode_scores_kernel[(rows, triton.cdiv(width, cfg["BC"]))](
        q_data.view(torch.uint8), words, weights, pages, table, requests, visible,
        positions if positions is not None else requests, out,
        int(row0), int(row_end), int(width), int(weights.stride(0)), int(out.stride(0)),
        int(positions.stride(0)) if positions is not None else 0,
        int(page_bytes), int(pages.shape[0]) * 64, table_rows, table_cols,
        int(table.stride(0)) if table_rows > 1 else table_cols, int(page_size), int(max_positions),
        H=heads, HP=hp, D=INDEX_DIM, BC=cfg["BC"], HAS_POS=positions is not None,
        DEC=dec_mode(q_data.device), ALIGN=align, QALIGN=qalign, SKIP_EMPTY=skip_empty,
        num_warps=cfg["num_warps"],
    )
    return out


def prefill_scores(
    q_data: torch.Tensor,
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    k_data: torch.Tensor,
    k_scale: torch.Tensor,
    visible: torch.Tensor,
    positions: Optional[torch.Tensor] = None,
    skip_empty: bool = True,
) -> Optional[torch.Tensor]:
    """BF16 ``[n, C]`` scores of packed queries against one request's gathered key prefix.

    ``k_data`` int8/uint8 [C, 64] and ``k_scale`` int32 [C] / [C, 1] (or uint8 [C, 4]) as
    ``gather_owner_index_keys`` returns them; ``positions`` the shared logical position of each key column
    ([C], or an expanded [n, C] view of one row; -1 = unbacked); ``visible`` [n]. Column j of row r scores -inf
    unless ``positions[j] >= 0`` and ``positions[j] < visible[r]``. The queries are decoded once to BF16 (exact),
    then scored like czie's prefill kernel. ``None`` when the route does not apply.
    """
    if triton is None or not q_data.is_cuda or q_data.dim() != 3 or q_data.shape[2] != INDEX_CODE_BYTES:
        return None
    if q_data.dtype not in (torch.int8, torch.uint8) or k_data.dtype not in (torch.int8, torch.uint8):
        return None
    n, heads = q_data.shape[0], q_data.shape[1]
    keys = k_data.shape[0] if k_data.dim() == 2 else -1
    if keys <= 0 or n <= 0 or k_data.shape[1] != INDEX_CODE_BYTES or not (1 <= heads <= 64):
        return None
    if weights.shape != (n, heads) or weights.dtype not in (torch.float32, torch.bfloat16) or weights.stride(1) != 1:
        return None
    if visible.shape != (n,) or visible.dtype not in (torch.int32, torch.int64):
        return None
    shared = None
    if positions is not None:
        if positions.dim() == 2:
            if positions.shape[1] != keys or (positions.shape[0] > 1 and positions.stride(0) != 0):
                return None
            positions = positions[0]
        if positions.shape != (keys,) or positions.dtype not in (torch.int32, torch.int64):
            return None
        shared = positions.contiguous()
    words = _scale_words(q_scale, n * heads)
    kwords = _scale_words(k_scale, keys)
    if words is None or kwords is None:
        return None
    k_data = k_data.contiguous().view(torch.uint8)
    align = _align(k_data, INDEX_CODE_BYTES)
    if align < 4:
        return None
    q_data = q_data.contiguous().view(torch.uint8)
    if _align(q_data, INDEX_CODE_BYTES) < 4:
        q_data = q_data.clone()
    q = _unpack(q_data, words, n * heads, dec_mode(q_data.device)).view(n, heads, INDEX_DIM)
    visible = visible.contiguous()
    out = torch.empty((n, keys), dtype=torch.bfloat16, device=q_data.device)
    cfg = PREFILL_CFG
    grid = (triton.cdiv(keys, cfg["BN"]), triton.cdiv(n, cfg["BM"]))
    _prefill_scores_kernel[grid](
        q, weights, k_data, kwords, shared if shared is not None else visible, visible, out,
        int(n), int(keys), int(weights.stride(0)), int(out.stride(0)),
        H=heads, D=INDEX_DIM, BM=cfg["BM"], BN=cfg["BN"], HAS_LP=shared is not None, DEC=cfg["DEC"],
        ALIGN=align, SKIP_EMPTY=skip_empty, num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
    )
    return out

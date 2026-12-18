# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The catalog ``preattn_prep`` with its many-row kernel on 16-byte memory accesses (the ctx lever ``prep_vec``).

The call is the catalog op's, argument for argument, so it replaces that op wherever ``install_preattn_prep`` put it
(``Dep8Attention._d8_prep``). Above the op's kernel switch (``row_kernel_min_rows``, 512 by default: the context
steps) it launches ``_preattn_prep_rows_vec_kernel``; at or below it, and for the low-latency weight layout, it is the
catalog op itself.

The catalog's ``_preattn_prep_rows_kernel`` gives each of a head's eight lanes eight consecutive elements and moves
them as eight separate 2-byte loads and stores at a 16-byte stride (the RoPE table as eight 4-byte loads). Here each
lane's eight elements are one 16-byte load and one 16-byte store: the head is loaded as a contiguous [rows, 64] tile,
``tl.reshape`` + ``tl.split`` hand every lane its eight values in order, and ``tl.join`` + ``tl.reshape`` put them back
for the store; the table's cos and sin halves are [rows, 32] tiles split the same way. Every per-element operation is
the catalog kernel's, in its order (its helpers are imported): the fp32 squares, the in-order ``add_rn`` chain within a
lane, the three size-2 sums over lane bits 0, 1, 2, ``rsqrt.approx.ftz``, the two BF16 roundings, the FTZ RoPE. So the
result is the catalog op's bit for bit; rows are independent, so the 32 rows per program change no value.

The rows per program and warps of a launch come from ``PREP_VEC_BANDS`` by the call's row count (a selection only: rows
are independent, so every band computes the same bits).

``gate_inplace`` (the ctx lever ``prep_gate_inplace``; above the kernel switch only): the gate is not copied. The
catalog op's gate output is a pure copy of the projection's gate columns (head ``h``'s 64 values at ``h * 128 + 64``),
so the call returns that view of the projection itself, ``qkv[:, :2 * q_size].view(rows, heads, 128)[:, :, 64:]``
(strides ``(row stride, 128, 1)``; the norm-gate reads a 3-D gate by its strides), and the kernel's q programs skip the
gate load and store (``WRITE_GATE`` off: nothing else changes). The BF16 operand is bit for bit the same; the gate
values are the projection's own. The projection stays alive while the view does (until the norm-gate); the served
attention forward holds it in a local until it returns anyway (``Attention.forward``: ``qkv = self.qkv_proj(...)``), so
no block lives longer than before, captured or eager. Nothing between the prep and the norm-gate writes the projection:
the prep and the attention backend read ``q`` (the prep's BF16 operand), not the projection. The image RmsNormGate
on the view is bitwise the same as on the copy.

Checked (128 / 16 heads):
* the context band: 448 of 448 cells bitwise the catalog op (rows 513
  to 32,768, RoPE and NoPE, positions from 0 and 141,600, random heads over six decades and a special-value set;
  NaN-poisoned outputs; two runs equal);
* the DFlash verify band: 2,112 of 2,112 records bitwise
  (rows 48 to 256 at switch 32 and 512, PDL on and off).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch._experimental.modeling_v2.catalog.attention.preattn_prep import (
    HEAD_DIM,
    ROW_KERNEL_MIN_ROWS,
    VERIFY_ROW_KERNEL_MIN_ROWS,
    _normalize,
    _rotate,
    _rsqrt_approx_ftz,
    is_rope_table,
    preattn_prep,
)

try:
    from triton.language.extra import libdevice
except ImportError:  # the pre-3.2 layout
    from triton.language.extra.cuda import libdevice

#: ``(first row, rows per program, warps)``, ascending: a call above the kernel switch launches with the last band whose
#: first row is at most its rows (the first band below that). 33: DFlash verify steps under the gen lever prep_rows
#: (switch 32; 16 x 2 the fastest bitwise shape at 48..256 rows); 513: context steps (32 x 4 the fastest
#: bitwise candidate at 8,000 rows, 16 x 4 ran 82-85 us).
PREP_VEC_BANDS: Tuple[Tuple[int, int, int], ...] = ((33, 16, 2), (513, 32, 4))


def band_for(
    rows: int, bands: Tuple[Tuple[int, int, int], ...] = PREP_VEC_BANDS
) -> Tuple[int, int]:
    """``(rows per program, warps)`` of a ``rows``-row launch."""
    ordered = sorted(bands)
    pick = ordered[0][1:]
    for first, block, warps in ordered:
        if rows >= first:
            pick = (block, warps)
    return pick


@triton.jit(do_not_specialize=["rows"])
def _preattn_prep_rows_vec_kernel(
    qkv_ptr,
    qkv_out_ptr,
    gate_out_ptr,
    cos_sin_ptr,
    positions_ptr,
    rows,
    qkv_stride,
    qkv_out_stride,
    gate_out_stride,
    eps,
    q_scale,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
    LAUNCH_WITH_PDL: tl.constexpr,
    BLOCK: tl.constexpr,
    TRIGGER_AT_ENTRY: tl.constexpr = False,
    WRITE_GATE: tl.constexpr = True,
):
    """The catalog ``_preattn_prep_rows_kernel`` (checkpoint QKV layout) over ``BLOCK`` rows of one head, with each
    lane's eight elements moved as one 16-byte access."""
    D: tl.constexpr = 64
    HALF: tl.constexpr = 32
    if LAUNCH_WITH_PDL:
        if TRIGGER_AT_ENTRY:
            tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = row < rows
    row = row.to(tl.int64)
    head = tl.program_id(1)
    is_q = head < NUM_Q_HEADS
    kv_head = head - NUM_Q_HEADS
    in_row = qkv_ptr + row * qkv_stride
    out_row = qkv_out_ptr + row * qkv_out_stride
    d = tl.arange(0, D)[None, :]
    valid2 = valid[:, None]
    if WRITE_GATE:
        if is_q:
            gate_in = head * 2 * D + D
            gate = tl.load(in_row[:, None] + gate_in + d, mask=valid2)
            tl.store(
                gate_out_ptr + row[:, None] * gate_out_stride + head * D + d, gate, mask=valid2
            )
        else:
            v_in = 2 * NUM_Q_HEADS * D + NUM_KV_HEADS * D + kv_head * D
            value = tl.load(in_row[:, None] + v_in + d, mask=valid2)
            tl.store(
                out_row[:, None] + (NUM_Q_HEADS + NUM_KV_HEADS) * D + kv_head * D + d,
                value,
                mask=valid2,
            )
    else:
        # prep_gate_inplace: no gate copy (the caller reads the gate from the projection); the V copy as above.
        if head >= NUM_Q_HEADS:
            v_in = 2 * NUM_Q_HEADS * D + NUM_KV_HEADS * D + kv_head * D
            value = tl.load(in_row[:, None] + v_in + d, mask=valid2)
            tl.store(
                out_row[:, None] + (NUM_Q_HEADS + NUM_KV_HEADS) * D + kv_head * D + d,
                value,
                mask=valid2,
            )
    in_off = tl.where(is_q, head * 2 * D, 2 * NUM_Q_HEADS * D + kv_head * D)
    out_off = tl.where(is_q, head * D, NUM_Q_HEADS * D + kv_head * D)
    scale = tl.where(is_q, q_scale, 1.0)

    # [row, a, b, c, i, j, k]: head element 8 * (4a + 2b + c) + 4i + 2j + k, i.e. lane 4a + 2b + c (the catalog's lane
    # axis order) and its element 4i + 2j + k; three splits hand each lane its elements 0..7.
    x = tl.load(in_row[:, None] + in_off + d, mask=valid2, other=0.0)
    x = tl.reshape(x, (BLOCK, 2, 2, 2, 2, 2, 2))
    ev, od = tl.split(x)
    e0, e1 = tl.split(ev)
    o0, o1 = tl.split(od)
    x0, x4 = tl.split(e0)
    x2, x6 = tl.split(e1)
    x1, x5 = tl.split(o0)
    x3, x7 = tl.split(o1)
    x0 = x0.to(tl.float32)
    x1 = x1.to(tl.float32)
    x2 = x2.to(tl.float32)
    x3 = x3.to(tl.float32)
    x4 = x4.to(tl.float32)
    x5 = x5.to(tl.float32)
    x6 = x6.to(tl.float32)
    x7 = x7.to(tl.float32)
    s = libdevice.add_rn(x0 * x0, x1 * x1)
    s = libdevice.add_rn(s, x2 * x2)
    s = libdevice.add_rn(s, x3 * x3)
    s = libdevice.add_rn(s, x4 * x4)
    s = libdevice.add_rn(s, x5 * x5)
    s = libdevice.add_rn(s, x6 * x6)
    s = libdevice.add_rn(s, x7 * x7)
    total = tl.sum(tl.sum(tl.sum(s, axis=3), axis=2), axis=1)
    inverse_rms = _rsqrt_approx_ftz(total / 64.0 + eps)[:, None, None, None]
    y0 = _normalize(x0, inverse_rms, scale)
    y1 = _normalize(x1, inverse_rms, scale)
    y2 = _normalize(x2, inverse_rms, scale)
    y3 = _normalize(x3, inverse_rms, scale)
    y4 = _normalize(x4, inverse_rms, scale)
    y5 = _normalize(x5, inverse_rms, scale)
    y6 = _normalize(x6, inverse_rms, scale)
    y7 = _normalize(x7, inverse_rms, scale)
    if APPLY_ROPE:
        position = tl.load(positions_ptr + row, mask=valid, other=0).to(tl.int64)
        table = cos_sin_ptr + position[:, None] * D + tl.arange(0, HALF)[None, :]
        # [row, a, b, c, i1, i0]: pair 4 * lane + 2 * i1 + i0 of the [cos(32) | sin(32)] table row
        cos = tl.reshape(tl.load(table, mask=valid2, other=0.0), (BLOCK, 2, 2, 2, 2, 2))
        sin = tl.reshape(tl.load(table + HALF, mask=valid2, other=0.0), (BLOCK, 2, 2, 2, 2, 2))
        ce, co = tl.split(cos)
        c0, c2 = tl.split(ce)
        c1, c3 = tl.split(co)
        se, so = tl.split(sin)
        s0, s2 = tl.split(se)
        s1, s3 = tl.split(so)
        y0, y1 = _rotate(y0, y1, c0, s0)
        y2, y3 = _rotate(y2, y3, c1, s1)
        y4, y5 = _rotate(y4, y5, c2, s2)
        y6, y7 = _rotate(y6, y7, c3, s3)
    ev = tl.join(
        tl.join(y0.to(tl.bfloat16), y4.to(tl.bfloat16)),
        tl.join(y2.to(tl.bfloat16), y6.to(tl.bfloat16)),
    )
    od = tl.join(
        tl.join(y1.to(tl.bfloat16), y5.to(tl.bfloat16)),
        tl.join(y3.to(tl.bfloat16), y7.to(tl.bfloat16)),
    )
    y = tl.reshape(tl.join(ev, od), (BLOCK, D))
    tl.store(out_row[:, None] + out_off + d, y, mask=valid2)


class PreattnPrepVec(OpWrapper):
    """The catalog ``preattn_prep`` (same arguments, same bits) with the many-row kernel on 16-byte accesses."""

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})

    #: ``spec``: RoPE or NoPE, rows, the first row's position, and the kernel switch when not the default.
    CELLS: tuple[Cell, ...] = (
        tuple(
            Cell(
                why=f"DEP8 128/16 heads, {'RoPE' if rope else 'NoPE'}, {rows} rows from position {base}"
                + {
                    513: " (the first row count above the switch)",
                    1600: " (a 1,600-token chunk)",
                    2304: " (the largest captured prefill bucket)",
                    8000: " (the 8,000-token context step)",
                    8192: " (the 8,192-row step)",
                }[rows],
                spec=dict(rope=rope, rows=rows, base=base),
            )
            for rope in (False, True)
            for rows in (513, 1600, 2304, 8000, 8192)
            for base in (0, 141600)
        )
        + tuple(
            Cell(
                why=f"DEP8 128/16 heads, "
                f"{'RoPE' if rope else 'NoPE'}, "
                f"{rows} "
                f"rows "
                f"from "
                f"position "
                f"141,600, gate in place "
                "(ctx lever prep_gate_inplace)",
                spec=dict(rope=rope, rows=rows, base=141600, gate_inplace=True),
            )
            for rope in (False, True)
            for rows in (513, 8000, 8192)
        )
        + tuple(
            Cell(
                why=f"DEP8 128/16 heads, "
                f"{'RoPE' if rope else 'NoPE'}, "
                f"a "
                f"{rows}-row "
                f"DFlash "
                f"verify "
                f"step under the gen lever "
                f"prep_rows (switch {VERIFY_ROW_KERNEL_MIN_ROWS}; the verify band)",
                spec=dict(
                    rope=rope,
                    rows=rows,
                    base=141600,
                    row_kernel_min_rows=VERIFY_ROW_KERNEL_MIN_ROWS,
                ),
            )
            for rope in (False, True)
            for rows in (48, 128, 192, 208, 256)
        )
    )

    note = """
    The catalog preattn_prep's contract (its note), with the rows above the kernel switch on
    _preattn_prep_rows_vec_kernel (every lane's eight elements one 16-byte load and one 16-byte store) at the rows per
    program and warps PREP_VEC_BANDS names: 16 x 2 from 33 rows (DFlash verify steps under prep_rows), 32 x 4 from 513
    (context steps). Bitwise the catalog op (the reference is the catalog op itself).
    """

    def __call__(
        self,
        qkv: torch.Tensor,
        cos_sin: Optional[torch.Tensor],
        position_ids: Optional[torch.Tensor],
        num_q_heads: int,
        num_kv_heads: int,
        eps: float,
        q_scale: float,
        qkv_permuted: bool,
        enable_pdl: bool = False,
        trigger_at_entry: bool = False,
        row_kernel_min_rows: int = ROW_KERNEL_MIN_ROWS,
        gate_inplace: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """``gate_inplace``: above the kernel switch the gate is returned as a view of ``qkv`` (no copy; see the module
        note); at or below it the call is the catalog op's (its gate copy), whatever the flag."""
        if qkv_permuted or qkv.dim() != 2 or qkv.shape[0] <= row_kernel_min_rows:
            return preattn_prep(
                qkv,
                cos_sin,
                position_ids,
                num_q_heads,
                num_kv_heads,
                eps,
                q_scale,
                qkv_permuted,
                enable_pdl,
                trigger_at_entry,
                row_kernel_min_rows,
            )
        rows, width = qkv.shape
        if (
            qkv.dtype != torch.bfloat16
            or qkv.stride(-1) != 1
            or width != 2 * (num_q_heads + num_kv_heads) * HEAD_DIM
        ):
            raise ValueError(
                f"preattn_prep takes a BF16 [rows, {2 * (num_q_heads + num_kv_heads) * HEAD_DIM}] "
                f"projection with unit last stride, got {qkv.dtype} {tuple(qkv.shape)} "
                f"strides {qkv.stride()}"
            )
        positions = None
        if cos_sin is not None:
            positions = position_ids.reshape(-1)
            if positions.numel() != rows or not is_rope_table(cos_sin):
                raise ValueError(
                    f"preattn_prep RoPE needs one position per row and a contiguous fp32 "
                    f"[max_positions, 2, {HEAD_DIM // 2}] table, got {positions.numel()} "
                    f"positions for {rows} rows and a {cos_sin.dtype} {tuple(cos_sin.shape)} table"
                )
        elif position_ids is not None:
            raise ValueError("preattn_prep: position_ids without a cos/sin table")
        qkv_out = torch.empty(
            (rows, (num_q_heads + 2 * num_kv_heads) * HEAD_DIM), dtype=qkv.dtype, device=qkv.device
        )
        if gate_inplace:
            # the gate columns of the projection (head h: h * 128 + 64 .. + 128); the kernel writes no gate
            gate_out = qkv[:, : 2 * num_q_heads * HEAD_DIM].view(rows, num_q_heads, 2 * HEAD_DIM)[
                :, :, HEAD_DIM:
            ]
        else:
            gate_out = torch.empty(
                (rows, num_q_heads * HEAD_DIM), dtype=qkv.dtype, device=qkv.device
            )
        block, warps = band_for(rows)
        _preattn_prep_rows_vec_kernel[(triton.cdiv(rows, block), num_q_heads + num_kv_heads)](
            qkv,
            qkv_out,
            qkv_out if gate_inplace else gate_out,
            cos_sin,
            positions,
            rows,
            qkv.stride(0),
            qkv_out.stride(0),
            qkv_out.stride(0) if gate_inplace else gate_out.stride(0),
            eps,
            q_scale,
            NUM_Q_HEADS=num_q_heads,
            NUM_KV_HEADS=num_kv_heads,
            APPLY_ROPE=cos_sin is not None,
            LAUNCH_WITH_PDL=enable_pdl,
            BLOCK=block,
            num_warps=warps,
            launch_pdl=enable_pdl,
            **({"TRIGGER_AT_ENTRY": True} if enable_pdl and trigger_at_entry else {}),
            **({"WRITE_GATE": False} if gate_inplace else {}),
        )
        return qkv_out, gate_out

    def reference(
        self,
        qkv,
        cos_sin,
        position_ids,
        num_q_heads,
        num_kv_heads,
        eps,
        q_scale,
        qkv_permuted,
        enable_pdl=False,
        trigger_at_entry=False,
        row_kernel_min_rows=ROW_KERNEL_MIN_ROWS,
        gate_inplace=False,
    ):
        """The catalog ``preattn_prep`` itself (the bitwise contract), at the same kernel switch. ``gate_inplace`` does
        not change the contract: the gate's values (a view instead of a copy) are the catalog gate's."""
        return preattn_prep(
            qkv,
            cos_sin,
            position_ids,
            num_q_heads,
            num_kv_heads,
            eps,
            q_scale,
            qkv_permuted,
            False,
            False,
            row_kernel_min_rows,
        )

    def is_valid(
        self,
        qkv,
        cos_sin,
        position_ids,
        num_q_heads,
        num_kv_heads,
        eps,
        q_scale,
        qkv_permuted,
        enable_pdl=False,
        trigger_at_entry=False,
        row_kernel_min_rows=ROW_KERNEL_MIN_ROWS,
        gate_inplace=False,
    ) -> None:
        preattn_prep.is_valid(
            qkv,
            cos_sin,
            position_ids,
            num_q_heads,
            num_kv_heads,
            eps,
            q_scale,
            qkv_permuted,
            enable_pdl,
            trigger_at_entry,
            row_kernel_min_rows,
        )


preattn_prep_vec = PreattnPrepVec()

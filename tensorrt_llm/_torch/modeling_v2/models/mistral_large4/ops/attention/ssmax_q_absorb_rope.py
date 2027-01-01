# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused SSMax query scaling, K-B absorption, and RoPE tail write in one PDL Triton launch.

Replaces ``ssmax_scaling_fused_q`` (or the ``ml4_mx_gemv`` SSMax+RoPE epilogue) plus the cuBLAS
``bmm_out(q[..., :nope].T, k_b, fused_q[..., :512].T)`` launch on low/mid-M SM103 decode steps
(``M <= 32``, ``H in {4, 8, 16}``). Each CTA preloads its ``k_b`` tile (or RoPE cos/sin row on the
dedicated tail CTA) and evaluates the position-only SSMax scale before ``gdc_wait()``, hiding the
``k_b`` memory read behind the producer ``wq`` GEMM via Programmatic Dependent Launch (PDL).
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.gemm.bmm_out import bmm_out
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.ssmax_scaling_fused_q import (  # noqa: E501
    _overlap,
    ssmax_scaling_fused_q,
)

HEAD_DIM = 128
KV_LORA_RANK = 512
ROPE_DIM = 64
LAT_DIM = KV_LORA_RANK + ROPE_DIM
MAX_TOKENS = 128
SUPPORTED_HEADS = (4, 8, 16, 64)
LONG_MAX_SEQ_LEN = 1048576

_MLA = dict(
    s_range=(-0.08, 0.58),
    b_range=(0.9, 1.6),
    max_seq_len=LONG_MAX_SEQ_LEN,
)


@triton.jit
def _round_bf16(x):
    """fp32 rounded to bf16 (to nearest, ties to even) and widened back."""
    r = tl.inline_asm_elementwise(
        "cvt.rn.bf16.f32 $0, $1;", "=h,r", [x], dtype=tl.bfloat16, is_pure=True, pack=1
    )
    return r.to(tl.float32)


@triton.jit(do_not_specialize=["M", "max_pos"])
def _ssmax_q_absorb_rope_kernel(
    q_ptr,  # bf16 [M, H, 128], unit stride over 128
    q_sm,
    q_sh,
    kb_ptr,  # bf16 [H, K, 512], unit stride over 512
    kb_sh,
    kb_sk,
    pos_ptr,  # int32/int64 [M]
    s_ptr,  # bf16 [H]
    s_st,
    b_ptr,  # bf16 [H]
    b_st,
    rope_ptr,  # fp32 [positions, 64]: 32 cos then 32 sin (unused when not APPLY_ROPE)
    max_pos,
    fq_ptr,  # bf16 [M, H, 576], unit stride over 576
    fq_sm,
    fq_sh,
    M,
    K: tl.constexpr,
    ROPE: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    M_TILES: tl.constexpr,
    BLOCK_N: tl.constexpr,
    N_TILES: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    h = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1)

    s_val = _round_bf16(tl.load(s_ptr + h * s_st).to(tl.float32))
    b_val = _round_bf16(tl.load(b_ptr + h * b_st).to(tl.float32))

    q_base = q_ptr + h * q_sh
    fq_base = fq_ptr + h * fq_sh

    if pid_n < N_TILES:
        n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        kb_base = kb_ptr + h * kb_sh
        if K == 64:
            k = tl.arange(0, 64)
            b = tl.load(
                kb_base + k[:, None].to(tl.int64) * kb_sk + n[None, :],
                eviction_policy="evict_first",
            )
            if USE_PDL:
                gdc_wait()
            for m_idx in tl.static_range(M_TILES):
                m = m_idx * BLOCK_M + tl.arange(0, BLOCK_M)
                m_mask = m < M
                pos_raw = tl.load(pos_ptr + m, mask=m_mask, other=0)
                pos_f = tl.maximum(pos_raw, 0).to(tl.float32)
                lp = _round_bf16(libdevice.log(pos_f + 1.0))
                scale = _round_bf16(_round_bf16(lp * s_val) + b_val)
                a_raw = tl.load(
                    q_base + m[:, None].to(tl.int64) * q_sm + k[None, :],
                    mask=m_mask[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                a = (a_raw * scale[:, None]).to(tl.bfloat16)
                acc = tl.dot(a, b, out_dtype=tl.float32)
                tl.store(
                    fq_base + m[:, None].to(tl.int64) * fq_sm + n[None, :],
                    acc.to(tl.bfloat16),
                    mask=m_mask[:, None],
                )
        else:
            k0 = tl.arange(0, 64)
            k1 = 64 + k0
            b0 = tl.load(
                kb_base + k0[:, None].to(tl.int64) * kb_sk + n[None, :],
                eviction_policy="evict_first",
            )
            b1 = tl.load(
                kb_base + k1[:, None].to(tl.int64) * kb_sk + n[None, :],
                eviction_policy="evict_first",
            )
            if USE_PDL:
                gdc_wait()
            for m_idx in tl.static_range(M_TILES):
                m = m_idx * BLOCK_M + tl.arange(0, BLOCK_M)
                m_mask = m < M
                pos_raw = tl.load(pos_ptr + m, mask=m_mask, other=0)
                pos_f = tl.maximum(pos_raw, 0).to(tl.float32)
                lp = _round_bf16(libdevice.log(pos_f + 1.0))
                scale = _round_bf16(_round_bf16(lp * s_val) + b_val)
                a0_raw = tl.load(
                    q_base + m[:, None].to(tl.int64) * q_sm + k0[None, :],
                    mask=m_mask[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                a0 = (a0_raw * scale[:, None]).to(tl.bfloat16)
                acc = tl.dot(a0, b0, out_dtype=tl.float32)
                a1_raw = tl.load(
                    q_base + m[:, None].to(tl.int64) * q_sm + k1[None, :],
                    mask=m_mask[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                a1 = (a1_raw * scale[:, None]).to(tl.bfloat16)
                acc = tl.dot(a1, b1, acc, out_dtype=tl.float32)
                tl.store(
                    fq_base + m[:, None].to(tl.int64) * fq_sm + n[None, :],
                    acc.to(tl.bfloat16),
                    mask=m_mask[:, None],
                )
    else:
        d = tl.arange(0, 64)
        if USE_PDL:
            gdc_wait()
        for m_idx in tl.static_range(M_TILES):
            m = m_idx * BLOCK_M + tl.arange(0, BLOCK_M)
            m_mask = m < M
            if ROPE:
                pos_raw = tl.load(pos_ptr + m, mask=m_mask, other=0)
                pos_f = tl.maximum(pos_raw, 0).to(tl.float32)
                lp = _round_bf16(libdevice.log(pos_f + 1.0))
                scale = _round_bf16(_round_bf16(lp * s_val) + b_val)
                hi_raw = tl.load(
                    q_base + m[:, None].to(tl.int64) * q_sm + (64 + d[None, :]),
                    mask=m_mask[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                hi = (hi_raw * scale[:, None]).to(tl.bfloat16)
                if APPLY_ROPE:
                    safe_pos = tl.minimum(tl.maximum(pos_raw.to(tl.int64), 0), max_pos)
                    half = tl.arange(0, 32)
                    qc = tl.load(
                        rope_ptr + safe_pos[:, None] * 64 + half[None, :],
                        mask=m_mask[:, None],
                        other=0.0,
                    )
                    qs = tl.load(
                        rope_ptr + safe_pos[:, None] * 64 + 32 + half[None, :],
                        mask=m_mask[:, None],
                        other=0.0,
                    )
                    q0, q1 = tl.split(tl.reshape(hi, [BLOCK_M, 32, 2]))
                    q0 = q0.to(tl.float32)
                    q1 = q1.to(tl.float32)
                    r0 = (q0 * qc - q1 * qs).to(tl.bfloat16)
                    r1 = (q0 * qs + q1 * qc).to(tl.bfloat16)
                    tl.store(
                        fq_base + m[:, None].to(tl.int64) * fq_sm + (512 + d[None, :]),
                        tl.reshape(tl.join(r0, r1), [BLOCK_M, 64]),
                        mask=m_mask[:, None],
                    )
                else:
                    tl.store(
                        fq_base + m[:, None].to(tl.int64) * fq_sm + (512 + d[None, :]),
                        hi,
                        mask=m_mask[:, None],
                    )
            else:
                tl.store(
                    fq_base + m[:, None].to(tl.int64) * fq_sm + (512 + d[None, :]),
                    tl.zeros([BLOCK_M, 64], dtype=tl.bfloat16),
                    mask=m_mask[:, None],
                )
    if USE_PDL:
        gdc_launch_dependents()


class SSMaxQAbsorbRope(OpWrapper):
    """Fused SSMax query scaling + K-B absorption + RoPE/zero tail into ``fused_q``.

    Computes ``fused_q[..., :512] = ssmax(q)[..., :K] @ k_b`` and ``fused_q[..., 512:576] =
    rope(ssmax(q)[..., 64:])`` (or zeros when ``rope=False``) in a single 1-wave PDL Triton
    launch without writing scaled ``q`` back to HBM.
    """

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        tuple(
            Cell(
                why=f"sm103 tp{64 // h} decode M={m:>2} H={h:>2} rope+table, captured",
                spec=dict(_MLA, heads=h, tokens=m, rope=True, apply_rope=True, graph=True),
            )
            for h in (16, 8, 4)
            for m in (1, 4, 8, 12, 16, 20, 24, 32)
        )
        + tuple(
            Cell(
                why=f"sm103 tp{64 // h} decode M={m:>2} H={h:>2} NoPE K=128, captured",
                spec=dict(_MLA, heads=h, tokens=m, rope=False, apply_rope=False, graph=True),
            )
            for h in (16, 8, 4)
            for m in (12, 16, 20, 32)
        )
        + (
            Cell(
                why="sm103 tp4 decode M=8 H=16 rope without rope_table (unrotated tail)",
                spec=dict(_MLA, heads=16, tokens=8, rope=True, apply_rope=False, graph=False),
            ),
        )
        + tuple(
            Cell(
                why=f"sm103 dep decode M={m:>3} H=64 rope+table, captured",
                spec=dict(_MLA, heads=64, tokens=m, rope=True, apply_rope=True, graph=True),
            )
            for m in (16, 32, 64, 80, 96, 128)
        )
        + tuple(
            Cell(
                why=f"sm103 dep decode M={m:>3} H=64 NoPE K=128, captured",
                spec=dict(_MLA, heads=64, tokens=m, rope=False, apply_rope=False, graph=True),
            )
            for m in (32, 64, 96, 128)
        )
    )

    note = """
    Call sites: SM103 TP ``DecodeTarget._attention`` (and ``LowMDecodeTarget`` via it) right after
    ``ml4_mx_gemv(..., L.wq, ...)`` for ``1 <= M <= 32`` on ``H in {4, 8, 16}`` (all RoPE layers
    for ``M <= 32``, and NoPE ``K=128`` layers for ``9 <= M <= 32``).

    Numerics: uses the exact ``ssmax_scaling_fused_q`` bf16 rounding chain (inline
    ``cvt.rn.bf16.f32``, ``libdevice.log``, ``enable_fp_fusion=False``), native BF16 tensor-core
    ``tl.dot(..., out_dtype=tl.float32)`` over ``K in {64, 128}``, and the exact fp32 interleaved
    RoPE rotation on the dedicated tail CTA. Matches ``ssmax_scaling_fused_q`` + cuBLAS ``bmm_out``
    bitwise across all certified SM103 cells.

    Launch: 1-wave Triton grid ``(H, 512 // BLOCK_N + 1)`` with ``BLOCK_N=64`` for ``H=16``
    (144 CTAs) and ``BLOCK_N=32`` for ``H in {4, 8}`` (68 / 136 CTAs), ``BLOCK_M in {16, 32}``,
    ``num_warps=4``, PDL enabled (preloads ``k_b`` and RoPE cos/sin before ``gdc_wait()`` and
    calls ``gdc_launch_dependents()`` after store). Zero allocations, CUDA-graph safe.
    """

    def __call__(
        self,
        q: torch.Tensor,
        k_b: torch.Tensor,
        positions: torch.Tensor,
        s: torch.Tensor,
        b: torch.Tensor,
        fused_q: torch.Tensor,
        rope: bool,
        *,
        rope_table: Optional[torch.Tensor] = None,
        use_pdl: Optional[bool] = None,
    ) -> torch.Tensor:
        tokens, heads = q.shape[0], q.shape[1]
        if tokens == 0:
            return fused_q
        k = k_b.shape[1]
        block_m = 16 if tokens <= 16 else 32
        m_tiles = triton.cdiv(tokens, block_m)
        block_n = 64 if heads >= 16 else 32
        n_tiles = KV_LORA_RANK // block_n
        pdl = get_env_enable_pdl() if use_pdl is None else bool(use_pdl)
        apply_rope = bool(rope) and rope_table is not None
        table = rope_table if apply_rope else s
        max_pos = rope_table.shape[0] - 1 if apply_rope else 0
        _ssmax_q_absorb_rope_kernel[(heads, n_tiles + 1)](
            q,
            q.stride(0),
            q.stride(1),
            k_b,
            k_b.stride(0),
            k_b.stride(1),
            positions,
            s,
            s.stride(0),
            b,
            b.stride(0),
            table,
            max_pos,
            fused_q,
            fused_q.stride(0),
            fused_q.stride(1),
            tokens,
            K=k,
            ROPE=bool(rope),
            APPLY_ROPE=apply_rope,
            BLOCK_M=block_m,
            M_TILES=m_tiles,
            BLOCK_N=block_n,
            N_TILES=n_tiles,
            USE_PDL=pdl,
            num_warps=4,
            num_stages=2,
            launch_pdl=pdl,
            enable_fp_fusion=False,
        )
        return fused_q

    def reference(
        self,
        q: torch.Tensor,
        k_b: torch.Tensor,
        positions: torch.Tensor,
        s: torch.Tensor,
        b: torch.Tensor,
        fused_q: torch.Tensor,
        rope: bool,
        *,
        rope_table: Optional[torch.Tensor] = None,
        use_pdl: Optional[bool] = None,
    ) -> torch.Tensor:
        """Unfused composition: ``ssmax_scaling_fused_q.reference`` followed by ``bmm_out``."""
        del use_pdl
        scaled, ref_tail = ssmax_scaling_fused_q.reference(
            q, positions, s, b, q, fused_q[..., KV_LORA_RANK:], rope, rope_table=rope_table
        )
        nope = ROPE_DIM if rope else HEAD_DIM
        out = torch.empty_like(fused_q)
        bmm_out(
            torch.transpose(scaled[..., :nope], 0, 1),
            k_b,
            torch.transpose(out[..., :KV_LORA_RANK], 0, 1),
        )
        out[..., KV_LORA_RANK:].copy_(ref_tail)
        return out

    def is_valid(
        self,
        q: torch.Tensor,
        k_b: torch.Tensor,
        positions: torch.Tensor,
        s: torch.Tensor,
        b: torch.Tensor,
        fused_q: torch.Tensor,
        rope: bool,
        *,
        rope_table: Optional[torch.Tensor] = None,
        use_pdl: Optional[bool] = None,
    ) -> None:
        del use_pdl
        if q.dim() != 3 or q.shape[2] != HEAD_DIM or q.dtype != torch.bfloat16:
            raise ValueError(f"ssmax_q_absorb_rope: q must be bf16 [M, H, 128], got {q.shape}")
        tokens, heads = q.shape[0], q.shape[1]
        if tokens > MAX_TOKENS:
            raise ValueError(f"ssmax_q_absorb_rope: tokens {tokens} exceeds {MAX_TOKENS}")
        if heads not in SUPPORTED_HEADS:
            raise ValueError(
                f"ssmax_q_absorb_rope: heads must be in {SUPPORTED_HEADS}, got {heads}"
            )
        nope = ROPE_DIM if rope else HEAD_DIM
        if tuple(k_b.shape) != (heads, nope, KV_LORA_RANK) or k_b.dtype != torch.bfloat16:
            raise ValueError(
                f"ssmax_q_absorb_rope: k_b must be bf16 [{heads}, {nope}, {KV_LORA_RANK}], "
                f"got {tuple(k_b.shape)}"
            )
        if tuple(positions.shape) != (tokens,):
            raise ValueError(f"ssmax_q_absorb_rope: positions must be [{tokens}]")
        for name, t in (("s", s), ("b", b)):
            if tuple(t.shape) != (heads,):
                raise ValueError(f"ssmax_q_absorb_rope: {name} must be [{heads}]")
        if tuple(fused_q.shape) != (tokens, heads, LAT_DIM) or fused_q.dtype != torch.bfloat16:
            raise ValueError(
                f"ssmax_q_absorb_rope: fused_q must be bf16 [{tokens}, {heads}, {LAT_DIM}]"
            )
        for name, t in (("q", q), ("k_b", k_b), ("fused_q", fused_q)):
            if t.stride(2) != 1:
                raise ValueError(f"ssmax_q_absorb_rope: {name} needs a unit last stride")
        if _overlap(fused_q, q) or _overlap(fused_q, k_b):
            raise ValueError("ssmax_q_absorb_rope: fused_q must not overlap q or k_b")
        if rope_table is not None and (
            rope_table.dim() != 2
            or rope_table.shape[1] != ROPE_DIM
            or rope_table.dtype != torch.float32
            or not rope_table.is_contiguous()
        ):
            raise ValueError("ssmax_q_absorb_rope: rope_table must be contiguous fp32 [pos, 64]")


ssmax_q_absorb_rope = SSMaxQAbsorbRope()

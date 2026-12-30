# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM107 TP4 fused post-Wq SSMax scaling, K-B absorption, and RoPE/zero tail in one Triton launch.

Computes SSMax query scaling, K-B latent absorption, and query-tail RoPE rotation (or zeroing on
NoPE layers) in one Triton launch for pure-generation SM107 TP4 decode steps (``H=16``,
``9 <= M <= 64``), consuming ``ml4_mx_gemv`` Wq output and writing ``fused_q`` in place.
"""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.gemm.bmm_out import bmm_out
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.ssmax_scaling import (
    ssmax_scaling,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.ssmax_scaling_fused_q import (  # noqa: E501
    _overlap,
)

from ...kernels.attention._ssmax_q_absorb_rope_kernel import sm107_tp4_postwq_absorb_rope_kernel

__all__ = [
    "HEAD_DIM",
    "KV_LORA_RANK",
    "LAT_DIM",
    "MAX_TOKENS",
    "MIN_TOKENS",
    "ROPE_DIM",
    "SM107_DEFAULT_NUM_STAGES",
    "SM107_DEFAULT_NUM_WARPS",
    "SUPPORTED_HEADS",
    "SUPPORTED_POS_DTYPES",
    "SUPPORTED_SCALE_DTYPES",
    "Sm107Tp4PostWqAbsorbRope",
    "can_use_postwq_fusion",
    "can_use_postwq_static",
    "launch_geometry",
    "prewarm_postwq_fusion",
    "sm107_tp4_postwq_absorb_rope",
]

HEAD_DIM = 128
KV_LORA_RANK = 512
ROPE_DIM = 64
LAT_DIM = KV_LORA_RANK + ROPE_DIM
MIN_TOKENS = 9
MAX_TOKENS = 64
SUPPORTED_HEADS: tuple[int, ...] = (16,)
SUPPORTED_POS_DTYPES: tuple[torch.dtype, ...] = (torch.int32, torch.int64)
SUPPORTED_SCALE_DTYPES: tuple[torch.dtype, ...] = (
    torch.bfloat16,
    torch.float16,
    torch.float32,
)
LONG_MAX_SEQ_LEN = 1048576

SM107_DEFAULT_NUM_WARPS = 4
SM107_DEFAULT_NUM_STAGES = 2

_MLA = dict(
    s_range=(-0.08, 0.58),
    b_range=(0.9, 1.6),
    max_seq_len=LONG_MAX_SEQ_LEN,
)


def _has_non_negative_strides(t: torch.Tensor) -> bool:
    """Return whether every tensor stride is non-negative (required by ``_overlap`` / ``_span``)."""
    return all(st >= 0 for st in t.stride())


def can_use_postwq_static(
    *,
    tp_size: int,
    heads: int,
    qk_dim: int,
    kv_lora: int,
    rope_dim: int,
    layers,
    rope_table: Optional[torch.Tensor],
) -> bool:
    """Validate all load-fixed SM107 TP4 post-Wq invariants once at Target construction."""
    if (
        tp_size != 4
        or heads not in SUPPORTED_HEADS
        or qk_dim != HEAD_DIM
        or kv_lora != KV_LORA_RANK
        or rope_dim != ROPE_DIM
        or not layers
    ):
        return False
    dev = layers[0].k_b.device
    if dev.type != "cuda":
        return False
    for L in layers:
        expected_nope = ROPE_DIM if L.rope else HEAD_DIM
        if L.nope != expected_nope:
            return False
        if (
            L.k_b.device != dev
            or L.k_b.dtype != torch.bfloat16
            or tuple(L.k_b.shape) != (heads, expected_nope, KV_LORA_RANK)
            or L.k_b.stride(2) != 1
            or not _has_non_negative_strides(L.k_b)
        ):
            return False
        for scale in (L.ssmax_s, L.ssmax_b):
            if (
                scale.device != dev
                or scale.dim() != 1
                or tuple(scale.shape) != (heads,)
                or scale.dtype not in SUPPORTED_SCALE_DTYPES
                or not _has_non_negative_strides(scale)
            ):
                return False
        if L.rope and (
            rope_table is None
            or rope_table.device != dev
            or rope_table.dim() != 2
            or rope_table.shape[0] <= 0
            or rope_table.shape[1] != ROPE_DIM
            or rope_table.dtype != torch.float32
            or not rope_table.is_contiguous()
        ):
            return False
    return True


def launch_geometry(tokens: int, heads: int) -> tuple[int, int, int, int]:
    """Return ``(block_m, m_tiles, block_n, n_tiles)`` for the 2-D Triton grid ``(H, n_tiles + 1)``.

    For ``H=16`` and ``KV_LORA_RANK=512``, ``block_n=64`` gives ``n_tiles=8`` and 144 CTAs total
    (8 K-B tiles + 1 RoPE/zero tail CTA per head), fitting in a single wave on 212-SM SM107.
    ``block_m=16`` for ``tokens <= 16`` (1 row tile) and ``block_m=32`` for ``17 <= tokens <= 64``
    (1 row tile for ``17..32``, 2 row tiles for ``33..64``).
    """
    block_m = 16 if tokens <= 16 else 32
    m_tiles = (tokens + block_m - 1) // block_m
    block_n = 64 if heads >= 16 else 32
    n_tiles = KV_LORA_RANK // block_n
    return block_m, m_tiles, block_n, n_tiles


def can_use_postwq_fusion(
    *,
    tp_size: int,
    rows: int,
    heads: int,
    qk_dim: int,
    kv_lora: int,
    rope_dim: int,
    nope: int,
    rope: bool,
    q: torch.Tensor,
    k_b: torch.Tensor,
    pos: torch.Tensor,
    s: torch.Tensor,
    b: torch.Tensor,
    fused_q: torch.Tensor,
    rope_table: Optional[torch.Tensor],
) -> bool:
    """Return whether a pure-generation SM107 TP4 decode call satisfies every post-Wq invariant.

    Pure host-metadata check: reads only tensor shapes, dtypes, strides, devices, and pointers so
    it never triggers a device-to-host synchronization during CUDA-graph capture or replay.
    """
    if tp_size != 4:
        return False
    if not (MIN_TOKENS <= rows <= MAX_TOKENS):
        return False
    if heads not in SUPPORTED_HEADS:
        return False
    if qk_dim != HEAD_DIM or kv_lora != KV_LORA_RANK or rope_dim != ROPE_DIM:
        return False
    expected_nope = ROPE_DIM if rope else HEAD_DIM
    if nope != expected_nope:
        return False
    if not q.is_cuda:
        return False
    dev = q.device
    if (
        k_b.device != dev
        or pos.device != dev
        or s.device != dev
        or b.device != dev
        or fused_q.device != dev
    ):
        return False
    if (
        q.dtype != torch.bfloat16
        or tuple(q.shape) != (rows, heads, HEAD_DIM)
        or q.stride(2) != 1
        or not _has_non_negative_strides(q)
    ):
        return False
    if (
        k_b.dtype != torch.bfloat16
        or tuple(k_b.shape) != (heads, expected_nope, KV_LORA_RANK)
        or k_b.stride(2) != 1
        or not _has_non_negative_strides(k_b)
    ):
        return False
    if (
        pos.dim() != 1
        or tuple(pos.shape) != (rows,)
        or pos.dtype not in SUPPORTED_POS_DTYPES
        or not pos.is_contiguous()
    ):
        return False
    if (
        s.dim() != 1
        or tuple(s.shape) != (heads,)
        or s.dtype not in SUPPORTED_SCALE_DTYPES
        or not _has_non_negative_strides(s)
        or b.dim() != 1
        or tuple(b.shape) != (heads,)
        or b.dtype not in SUPPORTED_SCALE_DTYPES
        or not _has_non_negative_strides(b)
    ):
        return False
    if (
        fused_q.dtype != torch.bfloat16
        or tuple(fused_q.shape) != (rows, heads, LAT_DIM)
        or fused_q.stride(2) != 1
        or not _has_non_negative_strides(fused_q)
    ):
        return False
    if (
        _overlap(fused_q, q)
        or _overlap(fused_q, k_b)
        or _overlap(fused_q, pos)
        or _overlap(fused_q, s)
        or _overlap(fused_q, b)
    ):
        return False
    if rope:
        if (
            rope_table is None
            or rope_table.device != dev
            or rope_table.dim() != 2
            or rope_table.shape[0] <= 0
            or rope_table.shape[1] != ROPE_DIM
            or rope_table.dtype != torch.float32
            or not rope_table.is_contiguous()
            or _overlap(fused_q, rope_table)
        ):
            return False
    return True


def prewarm_postwq_fusion(
    heads: int,
    device: torch.device,
    *,
    max_num_tokens: int,
    s: torch.Tensor,
    b: torch.Tensor,
    use_pdl: bool = False,
) -> None:
    """Precompile every reachable SM107 TP4 post-Wq specialization ahead of CUDA-graph capture."""
    if (
        device.type != "cuda"
        or heads not in SUPPORTED_HEADS
        or max_num_tokens < MIN_TOKENS
        or torch.cuda.is_current_stream_capturing()
    ):
        return
    upper = min(max_num_tokens, MAX_TOKENS)
    regimes = [9]
    if upper >= 16:
        regimes.append(16)
    if upper > 16:
        regimes.append(17)
    if upper >= 32:
        regimes.append(32)
    if upper > 32:
        regimes.append(33)
    if upper >= 64:
        regimes.append(64)
    dummy_rope_odd = torch.zeros((2, ROPE_DIM), dtype=torch.float32, device=device)
    dummy_rope_even = torch.zeros((17, ROPE_DIM), dtype=torch.float32, device=device)
    dummy_kb_64 = torch.zeros((heads, ROPE_DIM, KV_LORA_RANK), dtype=torch.bfloat16, device=device)
    dummy_kb_128 = torch.zeros((heads, HEAD_DIM, KV_LORA_RANK), dtype=torch.bfloat16, device=device)
    for m_warm in regimes:
        dummy_q = torch.zeros((m_warm, heads, HEAD_DIM), dtype=torch.bfloat16, device=device)
        dummy_fq = torch.empty((m_warm, heads, LAT_DIM), dtype=torch.bfloat16, device=device)
        for pos_dtype in SUPPORTED_POS_DTYPES:
            dummy_pos = torch.zeros((m_warm,), dtype=pos_dtype, device=device)
            for dummy_rope in (dummy_rope_odd, dummy_rope_even):
                sm107_tp4_postwq_absorb_rope(
                    dummy_q,
                    dummy_kb_64,
                    dummy_pos,
                    s,
                    b,
                    dummy_fq,
                    True,
                    rope_table=dummy_rope,
                    use_pdl=use_pdl,
                )
            sm107_tp4_postwq_absorb_rope(
                dummy_q,
                dummy_kb_128,
                dummy_pos,
                s,
                b,
                dummy_fq,
                False,
                rope_table=None,
                use_pdl=use_pdl,
            )


class Sm107Tp4PostWqAbsorbRope(OpWrapper):
    """Fused post-Wq SSMax scaling + K-B absorption + RoPE/zero tail into ``fused_q``.

    Computes ``fused_q[..., :512] = ssmax(q)[..., :K] @ k_b`` and ``fused_q[..., 512:576] =
    rope(ssmax(q)[..., 64:])`` on RoPE layers (``K=64``) or zeros on NoPE layers (``K=128``) in a
    single Triton launch without writing scaled ``q`` to HBM. Does not mutate ``q``.
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        tuple(
            Cell(
                why=f"sm107 tp4 decode M={m:>2} H=16 RoPE+table, captured",
                spec=dict(_MLA, heads=16, tokens=m, rope=True, apply_rope=True, graph=True),
            )
            for m in (9, 16, 17, 32, 33, 64)
        )
        + tuple(
            Cell(
                why=f"sm107 tp4 decode M={m:>2} H=16 NoPE K=128, captured",
                spec=dict(_MLA, heads=16, tokens=m, rope=False, apply_rope=False, graph=True),
            )
            for m in (9, 16, 17, 32, 33, 64)
        )
        + (
            Cell(
                why="sm107 tp4 decode M=16 H=16 RoPE without rope_table (unrotated tail)",
                spec=dict(_MLA, heads=16, tokens=16, rope=True, apply_rope=False, graph=False),
            ),
        )
    )

    note = """
    Call site: SM107 TP4 ``DecodeTarget._attention`` (pure generation, ``H=16``, ``9 <= M <= 64``).
    Leaves prefill, drafts, non-TP4, ``M <= 8``, and ``M > 64`` on ``ssmax_scaling_fused_q`` +
    ``bmm_out`` + ``ds_mla_rope_append``.

    Numerics: matches ``ssmax_scaling_fused_q``'s five bf16 rounding points via inline
    ``cvt.rn.bf16.f32`` with ``enable_fp_fusion=False``, accumulates K-B dots in fp32 over
    ``K in {64, 128}``, and applies once-only fp32 interleaved RoPE rotation into
    ``fused_q[..., 512:576]`` (passing ``q=None`` to owner ``ds_mla_rope_append``).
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
        use_pdl: bool = False,
        num_warps: int = SM107_DEFAULT_NUM_WARPS,
        num_stages: int = SM107_DEFAULT_NUM_STAGES,
    ) -> torch.Tensor:
        tokens, heads = q.shape[0], q.shape[1]
        if tokens == 0:
            return fused_q
        k = k_b.shape[1]
        block_m, m_tiles, block_n, n_tiles = launch_geometry(tokens, heads)
        apply_rope = bool(rope) and rope_table is not None
        table = rope_table if apply_rope else s
        max_pos = rope_table.shape[0] - 1 if apply_rope else 0
        pdl = bool(use_pdl)
        sm107_tp4_postwq_absorb_rope_kernel[(heads, n_tiles + 1)](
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
            num_warps=num_warps,
            num_stages=num_stages,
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
        use_pdl: bool = False,
        num_warps: int = SM107_DEFAULT_NUM_WARPS,
        num_stages: int = SM107_DEFAULT_NUM_STAGES,
    ) -> torch.Tensor:
        """Plain-torch reference: clamped SSMax bf16 chain, fp32-accumulated K-B absorption, and
        interleaved RoPE (or zero) tail."""
        del use_pdl, num_warps, num_stages
        clamped_pos = positions.clamp_min(0)
        scaled = ssmax_scaling.reference(q, clamped_pos, s, b)
        nope = ROPE_DIM if rope else HEAD_DIM
        out = torch.empty_like(fused_q)
        out[..., :KV_LORA_RANK].copy_(
            bmm_out.reference(
                torch.transpose(scaled[..., :nope], 0, 1),
                k_b,
                torch.transpose(out[..., :KV_LORA_RANK], 0, 1),
            ).transpose(0, 1)
        )
        if rope:
            tail = scaled[..., ROPE_DIM:]
            if rope_table is not None:
                safe_pos = clamped_pos.long().clamp_max(rope_table.shape[0] - 1)
                pair = tail.float().reshape(*tail.shape[:-1], ROPE_DIM // 2, 2)
                cos = rope_table[safe_pos, : ROPE_DIM // 2][:, None, :]
                sin = rope_table[safe_pos, ROPE_DIM // 2 :][:, None, :]
                rotated = torch.stack(
                    [
                        pair[..., 0] * cos - pair[..., 1] * sin,
                        pair[..., 0] * sin + pair[..., 1] * cos,
                    ],
                    dim=-1,
                )
                out[..., KV_LORA_RANK:].copy_(rotated.reshape(tail.shape).to(torch.bfloat16))
            else:
                out[..., KV_LORA_RANK:].copy_(tail)
        else:
            out[..., KV_LORA_RANK:].zero_()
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
        use_pdl: bool = False,
        num_warps: int = SM107_DEFAULT_NUM_WARPS,
        num_stages: int = SM107_DEFAULT_NUM_STAGES,
    ) -> None:
        del use_pdl
        if not q.is_cuda:
            raise ValueError(f"sm107_tp4_postwq_absorb_rope: q must be on CUDA, got {q.device}")
        dev = q.device
        for name, t in (
            ("k_b", k_b),
            ("positions", positions),
            ("s", s),
            ("b", b),
            ("fused_q", fused_q),
        ):
            if t.device != dev:
                raise ValueError(
                    f"sm107_tp4_postwq_absorb_rope: {name} must be on {dev}, got {t.device}"
                )
        if rope_table is not None and rope_table.device != dev:
            raise ValueError(
                f"sm107_tp4_postwq_absorb_rope: rope_table must be on {dev}, "
                f"got {rope_table.device}"
            )
        if q.dim() != 3 or q.shape[2] != HEAD_DIM or q.dtype != torch.bfloat16:
            raise ValueError(
                f"sm107_tp4_postwq_absorb_rope: q must be bf16 [M, H, {HEAD_DIM}], "
                f"got {q.dtype} {tuple(q.shape)}"
            )
        tokens, heads = q.shape[0], q.shape[1]
        if tokens > MAX_TOKENS or (tokens > 0 and tokens < MIN_TOKENS):
            raise ValueError(
                f"sm107_tp4_postwq_absorb_rope: tokens {tokens} outside "
                f"[{MIN_TOKENS}, {MAX_TOKENS}]"
            )
        if heads not in SUPPORTED_HEADS:
            raise ValueError(
                f"sm107_tp4_postwq_absorb_rope: heads must be in {SUPPORTED_HEADS}, got {heads}"
            )
        nope = ROPE_DIM if rope else HEAD_DIM
        if tuple(k_b.shape) != (heads, nope, KV_LORA_RANK) or k_b.dtype != torch.bfloat16:
            raise ValueError(
                f"sm107_tp4_postwq_absorb_rope: k_b must be bf16 [{heads}, {nope}, "
                f"{KV_LORA_RANK}], got {k_b.dtype} {tuple(k_b.shape)}"
            )
        if (
            positions.dim() != 1
            or tuple(positions.shape) != (tokens,)
            or positions.dtype not in SUPPORTED_POS_DTYPES
            or not positions.is_contiguous()
        ):
            raise ValueError(
                f"sm107_tp4_postwq_absorb_rope: positions must be contiguous int32/int64 "
                f"[{tokens}], got {positions.dtype} {tuple(positions.shape)} "
                f"stride={positions.stride()}"
            )
        for name, t in (("s", s), ("b", b)):
            if t.dim() != 1 or tuple(t.shape) != (heads,) or t.dtype not in SUPPORTED_SCALE_DTYPES:
                raise ValueError(
                    f"sm107_tp4_postwq_absorb_rope: {name} must be floating/bf16 [{heads}], "
                    f"got {t.dtype} {tuple(t.shape)}"
                )
            if not _has_non_negative_strides(t):
                raise ValueError(
                    f"sm107_tp4_postwq_absorb_rope: {name} must have non-negative strides, "
                    f"got {t.stride()}"
                )
        if tuple(fused_q.shape) != (tokens, heads, LAT_DIM) or fused_q.dtype != torch.bfloat16:
            raise ValueError(
                f"sm107_tp4_postwq_absorb_rope: fused_q must be bf16 [{tokens}, {heads}, "
                f"{LAT_DIM}], got {fused_q.dtype} {tuple(fused_q.shape)}"
            )
        for name, t in (("q", q), ("k_b", k_b), ("fused_q", fused_q)):
            if t.stride(2) != 1 or not _has_non_negative_strides(t):
                raise ValueError(
                    f"sm107_tp4_postwq_absorb_rope: {name} needs unit last stride and "
                    f"non-negative strides, got {t.stride()}"
                )
        for name, t in (
            ("q", q),
            ("k_b", k_b),
            ("positions", positions),
            ("s", s),
            ("b", b),
        ):
            if _overlap(fused_q, t):
                raise ValueError(f"sm107_tp4_postwq_absorb_rope: fused_q must not overlap {name}")
        if rope_table is not None:
            if (
                rope_table.dim() != 2
                or rope_table.shape[0] <= 0
                or rope_table.shape[1] != ROPE_DIM
                or rope_table.dtype != torch.float32
                or not rope_table.is_contiguous()
            ):
                raise ValueError(
                    "sm107_tp4_postwq_absorb_rope: rope_table must be contiguous non-empty fp32 "
                    f"[pos, {ROPE_DIM}]"
                )
            if _overlap(fused_q, rope_table):
                raise ValueError(
                    "sm107_tp4_postwq_absorb_rope: fused_q must not overlap rope_table"
                )
        if num_warps <= 0 or num_stages <= 0:
            raise ValueError(
                f"sm107_tp4_postwq_absorb_rope: num_warps={num_warps} and num_stages={num_stages} "
                "must be positive"
            )


sm107_tp4_postwq_absorb_rope = Sm107Tp4PostWqAbsorbRope()

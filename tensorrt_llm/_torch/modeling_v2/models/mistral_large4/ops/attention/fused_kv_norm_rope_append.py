# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused RMSNorm(c_kv) + MLA RoPE + fp8_ds_mla paged latent append + q_tail RoPE (SM103)."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._fused_kv_norm_rope_append_sm103 import (  # noqa: E501
    ds_mla_kv_norm_rope_append_sm103,
)

DIM_NOPE = 512
DIM_ROPE = 64
ROW_BYTES = 656
MIN_DECODE_TOKENS = 16


class FusedKvNormRopeAppend(OpWrapper):
    """Single-launch decode ``RMSNorm(c_kv) + RoPE + fp8_ds_mla append`` with parallel ``q_tail`` RoPE."""

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode RoPE owner layer, batch 32, TP4 16 heads (with q_tail RoPE)",
            spec=dict(tokens=32, heads=16, rope=True, owners=63, blocks=128, tpb=32, row=0),
        ),
        Cell(
            why="decode NoPE owner layer, batch 32, TP4 16 heads (zeroed rope key)",
            spec=dict(tokens=32, heads=16, rope=False, owners=63, blocks=128, tpb=32, row=35),
        ),
        Cell(
            why="decode RoPE owner layer, batch 64, DEP4 64 heads (fq=None)",
            spec=dict(
                tokens=64, heads=64, rope=True, owners=63, blocks=256, tpb=32, row=62, with_q=False
            ),
        ),
        Cell(
            why="decode RoPE owner layer, batch 160, DEP4 64 heads (with q_tail RoPE)",
            spec=dict(tokens=160, heads=64, rope=True, owners=63, blocks=256, tpb=32, row=62),
        ),
    )

    note = """
    Call sites: SM103 TP, TEP, and DEP decode targets for resident latent-pool owner layers
    with ``rows > 16`` (above the low-M single-launch BF16 GEMV+append crossover, leaving
    sparse-offloaded DEP arena layers on ``ds_mla_rope_append_arena``).
    Accuracy: exact FP8 codes and UE8M0 tile scales against ``reference``; RoPE BF16 tail
    within 1e-2. Launch: Triton, grid ``(tokens, 2 if (fq is not None and has_rope) else 1)``,
    4 warps; CUDA-graph safe (padded rows with sentinel block/req/pos skip pool writes and clamp
    ``rope_table`` lookups).

    Hard limits (sm_103):
      kv          2-D bf16, stride(1) == 1, width >= 576 (RoPE) or >= 512 (NoPE)
      kv_norm     contiguous bf16 [512]
      pool        contiguous uint8 [blocks, owners, tpb, 656]; int64 byte addressing
      fq          None or 3-D bf16 [tokens, heads, >= 576] with stride(2) == 1
    """

    def __call__(
        self,
        kv: torch.Tensor,
        kv_norm: torch.Tensor,
        eps: float,
        fq: torch.Tensor | None,
        positions: torch.Tensor,
        rope_table: torch.Tensor,
        req_idx: torch.Tensor,
        block_table: torch.Tensor,
        pool: torch.Tensor,
        owner_row: int,
        has_rope: bool,
    ) -> None:
        ds_mla_kv_norm_rope_append_sm103(
            kv,
            kv_norm,
            eps,
            fq,
            positions,
            rope_table,
            req_idx,
            block_table,
            pool,
            owner_row,
            has_rope,
        )

    def reference(
        self,
        kv: torch.Tensor,
        kv_norm: torch.Tensor,
        eps: float,
        fq: torch.Tensor | None,
        positions: torch.Tensor,
        rope_table: torch.Tensor,
        req_idx: torch.Tensor,
        block_table: torch.Tensor,
        pool: torch.Tensor,
        owner_row: int,
        has_rope: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return ``(pool_ref, fq_ref)`` computed via torch RMSNorm, interleaved RoPE, and UE8M0 quantization."""
        pool_ref = pool.clone()
        fq_ref = fq.clone() if fq is not None else None
        t = kv.shape[0]
        if t == 0:
            return pool_ref, fq_ref

        c_kv = kv[:, :DIM_NOPE].float()
        inv_rms = torch.rsqrt(c_kv.pow(2).mean(-1, keepdim=True) + eps)
        normed = (c_kv * inv_rms * kv_norm.float()).to(torch.bfloat16).float()
        tiles = normed.view(t, 4, 128)
        amax = tiles.abs().amax(dim=-1)
        ratio = (amax / 448.0).clamp(min=1e-4)
        mantissa, exponent = torch.frexp(ratio)
        scales = torch.exp2((exponent - (mantissa == 0.5).to(exponent.dtype)).float())
        codes = (
            (tiles / scales.unsqueeze(-1))
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
            .view(t, DIM_NOPE)
        )

        pos = positions.long()
        safe_pos = pos.clamp(0, rope_table.shape[0] - 1)
        half = DIM_ROPE // 2
        cos = rope_table[safe_pos, :half]
        sin = rope_table[safe_pos, half:]

        def _rope_interleaved(src: torch.Tensor) -> torch.Tensor:
            pairs = src.float().view(*src.shape[:-1], half, 2)
            even, odd = pairs[..., 0], pairs[..., 1]
            c = cos.unsqueeze(1) if src.dim() == 3 else cos
            s = sin.unsqueeze(1) if src.dim() == 3 else sin
            out_e = even * c - odd * s
            out_o = even * s + odd * c
            return torch.stack((out_e, out_o), dim=-1).reshape_as(src).to(torch.bfloat16)

        if has_rope:
            k_pe = _rope_interleaved(kv[:, DIM_NOPE : DIM_NOPE + DIM_ROPE])
            if fq_ref is not None:
                fq_ref[..., DIM_NOPE : DIM_NOPE + DIM_ROPE].copy_(
                    _rope_interleaved(fq_ref[..., DIM_NOPE : DIM_NOPE + DIM_ROPE])
                )
        else:
            k_pe = torch.zeros((t, DIM_ROPE), dtype=torch.bfloat16, device=kv.device)

        tpb = pool_ref.shape[2]
        req = req_idx.long()
        page_idx = pos // tpb
        in_bt = (
            (req >= 0)
            & (req < block_table.shape[0])
            & (pos >= 0)
            & (page_idx < block_table.shape[1])
        )
        safe_req = req.clamp(0, max(block_table.shape[0] - 1, 0))
        safe_page = page_idx.clamp(0, max(block_table.shape[1] - 1, 0))
        blk = torch.where(
            in_bt,
            block_table[safe_req, safe_page].long(),
            torch.full_like(req, -1),
        )
        valid = in_bt & (blk >= 0) & (blk < pool_ref.shape[0])
        if valid.any():
            vb = blk[valid]
            vo = (pos[valid] % tpb).long()
            pool_ref[vb, owner_row, vo, :DIM_NOPE] = codes[valid]
            pool_ref[vb, owner_row, vo, DIM_NOPE : DIM_NOPE + 16] = (
                scales[valid].contiguous().view(torch.uint8).view(-1, 16)
            )
            pool_ref[vb, owner_row, vo, DIM_NOPE + 16 :] = k_pe[valid].view(torch.uint8)
        return pool_ref, fq_ref

    def is_valid(
        self,
        kv: torch.Tensor,
        kv_norm: torch.Tensor,
        eps: float,
        fq: torch.Tensor | None,
        positions: torch.Tensor,
        rope_table: torch.Tensor,
        req_idx: torch.Tensor,
        block_table: torch.Tensor,
        pool: torch.Tensor,
        owner_row: int,
        has_rope: bool,
    ) -> None:
        del eps
        if kv.dtype != torch.bfloat16 or kv.dim() != 2 or kv.stride(1) != 1:
            raise ValueError("kv must be 2-D bfloat16 with contiguous rows")
        if (
            kv_norm.shape != (DIM_NOPE,)
            or kv_norm.dtype != torch.bfloat16
            or not kv_norm.is_contiguous()
        ):
            raise ValueError("kv_norm must be contiguous [512] bfloat16")
        if kv.shape[1] < (DIM_NOPE + DIM_ROPE if has_rope else DIM_NOPE):
            raise ValueError("kv width too narrow")
        if (
            pool.dtype != torch.uint8
            or pool.dim() != 4
            or pool.shape[-1] != ROW_BYTES
            or not pool.is_contiguous()
        ):
            raise ValueError("pool must be contiguous uint8 [blocks, owners, tpb, 656]")
        if not (0 <= owner_row < pool.shape[1]):
            raise ValueError("owner_row out of pool owner range")
        if positions.numel() != kv.shape[0] or req_idx.numel() != kv.shape[0]:
            raise ValueError("positions and req_idx must match kv token count")
        if fq is not None and (
            fq.dtype != torch.bfloat16
            or fq.dim() != 3
            or fq.stride(2) != 1
            or fq.shape[0] != kv.shape[0]
            or fq.shape[-1] < DIM_NOPE + DIM_ROPE
        ):
            raise ValueError("fq must be 3-D [tokens, heads, >= 576] bfloat16 with stride(2) == 1")
        if block_table.dim() != 2 or rope_table.dim() != 2 or rope_table.shape[-1] != DIM_ROPE:
            raise ValueError("invalid block_table or rope_table shape")


fused_kv_norm_rope_append = FusedKvNormRopeAppend()

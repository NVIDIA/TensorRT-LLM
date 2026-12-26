# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 fused NoPE MLA generation query chain in one 4-role PDL CuTe DSL kernel."""

from __future__ import annotations

import math
import os
from typing import NamedTuple, Optional

import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

if IS_CUTLASS_DSL_AVAILABLE:
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention import (
        mla_nope_query_chain as _nope_qc,
    )
else:  # pragma: no cover - SM10x + CuTe DSL only
    _nope_qc = None

#: Specialized MLA query-chain dimensions and low-M row bound.
KV_LORA_RANK = 512
QK_NOPE_HEAD_DIM = 128
QK_ROPE_HEAD_DIM = 64
QUERY_HEAD_DIM = KV_LORA_RANK + QK_ROPE_HEAD_DIM
MAX_ROWS = 64
LOG2E = 1.4426950408889634074
_FP8_E4M3_MAX = 448.0
_ENV_ENABLE = "TRTLLM_K31_MLA_NOPE_QUERY_CHAIN"


def mla_nope_query_chain_enabled() -> bool:
    """Whether the fused NoPE MLA query-chain kernel is enabled (opt-out via env)."""
    return os.environ.get(_ENV_ENABLE, "1").strip().lower() not in ("0", "false", "no", "off")


class MlaNopeQueryChainOutputs(NamedTuple):
    """Reference outputs of :class:`K31MlaNopeQueryChain`."""

    quant_q_buffer: torch.Tensor
    kv_fp8: torch.Tensor
    cu_q_seqlens: torch.Tensor
    cu_kv_seqlens: torch.Tensor
    fmha_scheduler_counter: torch.Tensor
    mla_bmm1_scale: torch.Tensor
    mla_bmm2_scale: torch.Tensor
    kv_pool: Optional[torch.Tensor]


def _cell(rows: int, num_gens: int, heads: int, tokens_per_block: int, why: str) -> Cell:
    return Cell(
        why=why,
        spec=dict(
            rows=rows,
            num_gens=num_gens,
            heads=heads,
            tokens_per_block=tokens_per_block,
        ),
    )


def _to_fp8_e4m3_u8(x: torch.Tensor) -> torch.Tensor:
    return x.float().clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn).view(torch.uint8)


class K31MlaNopeQueryChain(OpWrapper):
    """Fused NoPE MLA generation query absorption, FP8 quantization, paged KV append, and metadata.

    Replaces ``bmm_out(q_nope^T, k_b_proj_trans^T)`` and ``mla_rope_generation`` with a single
    4-role programmatic-dependent-launch CuTe DSL kernel on NoPE FP8-KV-cache generation steps
    (``1 <= M <= 64``). Role 1 computes ``q_nope @ k_b_proj_trans^T`` in IEEE FP32 with
    double-rounding ``FP32 -> BF16 -> FP8 E4M3`` straight into ``quant_q_buffer[..., :512]``,
    Role 2 quantizes ``q_pe`` into ``quant_q_buffer[..., 512:576]``, Role 3 appends quantized
    ``latent_cache`` into the paged FP8 KV pool (overlapped with ``q_b_proj`` when
    ``preload_latent=True``), and Role 4 populates ``fmha_scheduler_counter``,
    ``mla_bmm1_scale``, ``mla_bmm2_scale``, ``cu_q_seqlens``, and ``cu_kv_seqlens``.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        _cell(1, 1, 6, 64, "TEP16 single-token decode (M=1, G=1, S=1, H=6, tpb=64)"),
        _cell(6, 1, 6, 64, "TEP16 C1 verify (M=6, G=1, S=6, H=6, tpb=64)"),
        _cell(8, 2, 12, 64, "TEP8 single-chunk verify (M=8, G=2, S=4, H=12, tpb=64)"),
        _cell(24, 4, 3, 32, "TEP32 multi-chunk verify (M=24, G=4, S=6, H=3, tpb=32)"),
        _cell(
            40,
            40,
            6,
            128,
            "TEP16 decode crossing 32-lane warp scan carry (M=40, G=40, S=1, H=6, tpb=128)",
        ),
        _cell(64, 8, 12, 64, "TEP8 max-row verify (M=64, G=8, S=8, H=12, tpb=64)"),
    )

    note = """
    Precision-agnostic NoPE MLA query chain for FP8 E4M3 paged KV caches (scale 1.0,
    ``rope_append=True``, ``beam_width=1``, no helix, no ragged verify, primary pool only).
    Matches ``bmm_out`` + ``mla_rope_generation`` across ``quant_q_buffer``, the appended paged
    KV-cache rows, ``cu_q_seqlens``, ``cu_kv_seqlens``, ``fmha_scheduler_counter``,
    ``mla_bmm1_scale``, and ``mla_bmm2_scale``.
    """

    def __call__(
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        k_b_proj_trans: torch.Tensor,
        latent_cache: torch.Tensor,
        kv_lens: torch.Tensor,
        block_offsets: torch.Tensor,
        quant_q_buffer: torch.Tensor,
        cu_q_seqlens: torch.Tensor,
        cu_kv_seqlens: torch.Tensor,
        fmha_scheduler_counter: torch.Tensor,
        mla_bmm1_scale: torch.Tensor,
        mla_bmm2_scale: torch.Tensor,
        *,
        layer_pool_ptr: int,
        tokens_per_block: int,
        bmm1_scale: float,
        preload_latent: bool = False,
    ) -> torch.Tensor:
        if _nope_qc is None:
            raise RuntimeError("k31_mla_nope_query_chain requires CuTe DSL (nvidia-cutlass-dsl)")
        _nope_qc.mla_nope_query_chain_into(
            q_nope,
            q_pe,
            k_b_proj_trans,
            latent_cache,
            kv_lens,
            block_offsets,
            quant_q_buffer,
            cu_q_seqlens,
            cu_kv_seqlens,
            fmha_scheduler_counter,
            mla_bmm1_scale,
            mla_bmm2_scale,
            layer_pool_ptr=layer_pool_ptr,
            tokens_per_block=tokens_per_block,
            bmm1_scale=bmm1_scale,
            preload_latent=preload_latent,
        )
        return quant_q_buffer

    def reference(
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        k_b_proj_trans: torch.Tensor,
        latent_cache: torch.Tensor,
        kv_lens: torch.Tensor,
        block_offsets: Optional[torch.Tensor] = None,
        *,
        tokens_per_block: Optional[int] = None,
        bmm1_scale: float,
        kv_pool: Optional[torch.Tensor] = None,
    ) -> MlaNopeQueryChainOutputs:
        """Pure-PyTorch reference matching all outputs of the fused NoPE query-chain kernel."""
        m, h, _ = q_nope.shape
        g = kv_lens.shape[0]
        seq_len = m // g
        with true_fp32_matmul():
            q_latent = torch.bmm(
                q_nope.transpose(0, 1).float(),
                k_b_proj_trans.transpose(1, 2).float(),
            )
        # Double rounding: FP32 -> BF16 -> FP8 E4M3 (matching bmm_out + mla_rope_generation).
        q_nope_bf16 = q_latent.transpose(0, 1).contiguous().to(torch.bfloat16)
        q_nope_u8 = _to_fp8_e4m3_u8(q_nope_bf16)
        q_pe_u8 = _to_fp8_e4m3_u8(q_pe)
        quant_q = torch.cat([q_nope_u8, q_pe_u8], dim=-1).contiguous()

        kv_fp8 = _to_fp8_e4m3_u8(latent_cache).contiguous()

        dev = q_nope.device
        cu_q = torch.arange(g + 1, dtype=torch.int32, device=dev) * (h * seq_len)
        cu_kv = torch.zeros(g + 1, dtype=torch.int32, device=dev)
        cu_kv[1:] = torch.cumsum(kv_lens.to(torch.int64), dim=0).to(torch.int32)
        counter = torch.zeros(1, dtype=torch.uint32, device=dev)

        bmm1_f32 = torch.tensor([bmm1_scale], dtype=torch.float32, device=dev)
        log2e_f32 = torch.tensor([LOG2E], dtype=torch.float32, device=dev)
        mla_bmm1 = torch.cat([bmm1_f32, bmm1_f32 * log2e_f32])
        mla_bmm2 = torch.ones(1, dtype=torch.float32, device=dev)

        pool_out: Optional[torch.Tensor] = None
        if kv_pool is not None and block_offsets is not None and tokens_per_block is not None:
            pool_out = kv_pool.clone()
            tpb_log2 = tokens_per_block.bit_length() - 1
            tpb_mask = tokens_per_block - 1
            kv_lens_cpu = kv_lens.detach().cpu().tolist()
            bo_cpu = block_offsets.detach().cpu()
            for tok in range(m):
                req = tok // seq_len
                local_t = tok - req * seq_len
                pos = int(kv_lens_cpu[req]) - seq_len + local_t
                blk_idx = pos >> tpb_log2
                blk_id = int(bo_cpu[req, blk_idx].item()) & 0x7FFFFFFF
                slot = pos & tpb_mask
                pool_out[blk_id, slot, :] = kv_fp8[tok]

        return MlaNopeQueryChainOutputs(
            quant_q_buffer=quant_q,
            kv_fp8=kv_fp8,
            cu_q_seqlens=cu_q,
            cu_kv_seqlens=cu_kv,
            fmha_scheduler_counter=counter,
            mla_bmm1_scale=mla_bmm1,
            mla_bmm2_scale=mla_bmm2,
            kv_pool=pool_out,
        )

    def is_valid(
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        k_b_proj_trans: torch.Tensor,
        latent_cache: torch.Tensor,
        kv_lens: torch.Tensor,
        block_offsets: torch.Tensor,
        quant_q_buffer: torch.Tensor,
        cu_q_seqlens: torch.Tensor,
        cu_kv_seqlens: torch.Tensor,
        fmha_scheduler_counter: torch.Tensor,
        mla_bmm1_scale: torch.Tensor,
        mla_bmm2_scale: torch.Tensor,
        *,
        layer_pool_ptr: int,
        tokens_per_block: int,
        bmm1_scale: float,
        preload_latent: bool = False,
    ) -> None:
        del preload_latent
        assert q_nope.dim() == 3 and q_nope.shape[2] == QK_NOPE_HEAD_DIM
        m, h, _ = q_nope.shape
        assert 1 <= m <= MAX_ROWS and h >= 1
        assert q_pe.shape == (m, h, QK_ROPE_HEAD_DIM)
        assert k_b_proj_trans.shape == (h, KV_LORA_RANK, QK_NOPE_HEAD_DIM)
        assert latent_cache.shape == (m, QUERY_HEAD_DIM)
        assert quant_q_buffer.shape == (m, h, QUERY_HEAD_DIM)
        assert kv_lens.dim() == 1 and kv_lens.shape[0] >= 1 and m % kv_lens.shape[0] == 0
        g = kv_lens.shape[0]
        assert block_offsets.dim() == 2 and block_offsets.shape[0] >= g
        assert cu_q_seqlens.dim() == 1 and cu_q_seqlens.shape[0] >= g + 1
        assert cu_kv_seqlens.dim() == 1 and cu_kv_seqlens.shape[0] >= g + 1
        assert fmha_scheduler_counter.numel() >= 1
        assert mla_bmm1_scale.numel() >= 2
        assert mla_bmm2_scale.numel() >= 1
        assert tokens_per_block > 0 and (tokens_per_block & (tokens_per_block - 1)) == 0
        assert layer_pool_ptr > 0 and layer_pool_ptr % 16 == 0
        assert math.isfinite(bmm1_scale) and bmm1_scale > 0.0


def can_run_mla_nope_query_chain(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    k_b_proj_trans: torch.Tensor,
    latent_cache: torch.Tensor,
    kv_lens: torch.Tensor,
    block_offsets: torch.Tensor,
    quant_q_buffer: torch.Tensor,
    cu_q_seqlens: torch.Tensor,
    cu_kv_seqlens: torch.Tensor,
    fmha_scheduler_counter: torch.Tensor,
    mla_bmm1_scale: torch.Tensor,
    mla_bmm2_scale: torch.Tensor,
    *,
    layer_pool_ptr: int,
    tokens_per_block: int,
) -> bool:
    """Whether the fused CuTe DSL NoPE MLA query-chain kernel serves these operands."""
    return _nope_qc is not None and _nope_qc.can_run(
        q_nope,
        q_pe,
        k_b_proj_trans,
        latent_cache,
        kv_lens,
        block_offsets,
        quant_q_buffer,
        cu_q_seqlens,
        cu_kv_seqlens,
        fmha_scheduler_counter,
        mla_bmm1_scale,
        mla_bmm2_scale,
        layer_pool_ptr=layer_pool_ptr,
        tokens_per_block=tokens_per_block,
    )


def is_mla_nope_query_chain_compiled(num_tokens: int, *, preload_latent: bool = False) -> bool:
    """Whether the kernel variant for ``num_tokens`` is compiled and safe for CUDA-graph capture."""
    return _nope_qc is not None and _nope_qc.is_compiled(num_tokens, preload_latent=preload_latent)


def k31_mla_nope_query_chain_into(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    k_b_proj_trans: torch.Tensor,
    latent_cache: torch.Tensor,
    kv_lens: torch.Tensor,
    block_offsets: torch.Tensor,
    quant_q_buffer: torch.Tensor,
    cu_q_seqlens: torch.Tensor,
    cu_kv_seqlens: torch.Tensor,
    fmha_scheduler_counter: torch.Tensor,
    mla_bmm1_scale: torch.Tensor,
    mla_bmm2_scale: torch.Tensor,
    *,
    layer_pool_ptr: int,
    tokens_per_block: int,
    bmm1_scale: float,
    preload_latent: bool = False,
) -> None:
    """Write fused NoPE MLA query-chain outputs and paged FP8 KV append in-place."""
    if _nope_qc is None:
        raise RuntimeError("k31_mla_nope_query_chain_into requires CuTe DSL (nvidia-cutlass-dsl)")
    _nope_qc.mla_nope_query_chain_into(
        q_nope,
        q_pe,
        k_b_proj_trans,
        latent_cache,
        kv_lens,
        block_offsets,
        quant_q_buffer,
        cu_q_seqlens,
        cu_kv_seqlens,
        fmha_scheduler_counter,
        mla_bmm1_scale,
        mla_bmm2_scale,
        layer_pool_ptr=layer_pool_ptr,
        tokens_per_block=tokens_per_block,
        bmm1_scale=bmm1_scale,
        preload_latent=preload_latent,
    )


k31_mla_nope_query_chain = K31MlaNopeQueryChain()

__all__ = [
    "K31MlaNopeQueryChain",
    "KV_LORA_RANK",
    "LOG2E",
    "MAX_ROWS",
    "MlaNopeQueryChainOutputs",
    "QK_NOPE_HEAD_DIM",
    "QK_ROPE_HEAD_DIM",
    "QUERY_HEAD_DIM",
    "can_run_mla_nope_query_chain",
    "is_mla_nope_query_chain_compiled",
    "k31_mla_nope_query_chain",
    "k31_mla_nope_query_chain_into",
    "mla_nope_query_chain_enabled",
]

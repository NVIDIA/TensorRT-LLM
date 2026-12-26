# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless family OpWrapper for fused 8-token FP8 index + BF16 MLA query preparation on SM103."""

from __future__ import annotations

import functools
from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.attention.dsa_fp8_decode_prologue import supports_cache_layout
from ...kernels.attention.index_front import is_available as index_front_available
from ...kernels.attention.index_front import pack_weight, pack_weight_into, unpack_weight
from ...kernels.attention.index_front import run as run_index_front
from .fused_cat_fp8 import fused_cat_fp8
from .indexer_k_cache_scatter_op import indexer_k_cache_scatter_op

PACKED_WEIGHT_SHAPE = (41, 4, 24, 8, 8, 4, 2, 2, 2)


@functools.lru_cache(maxsize=16)
def is_sm103_device(device_index: Optional[int]) -> bool:
    """Cached SM103 capability check to keep hot decode dispatch off CUDA driver queries."""
    return torch.cuda.is_available() and torch.cuda.get_device_capability(device_index) == (10, 3)


def _spec(
    *,
    data: str = "randn",
    page_stride_pad: int = 0,
    tokens_per_block: int = 64,
    num_pages: int = 16,
    negative_slots: str = "none",
    last_page: bool = False,
) -> dict:
    return dict(
        data=data,
        page_stride_pad=page_stride_pad,
        tokens_per_block=tokens_per_block,
        num_pages=num_pages,
        negative_slots=negative_slots,
        last_page=last_page,
    )


class K31IndexFront(OpWrapper):
    """Fused 8-token TP16 FP8 index + BF16 MLA query front-end on SM103.

    Combines ``q_a`` RMSNorm, ``[wq_b; q_b_proj]`` linear projection, FP8 E4M3 index query
    quantization + head-weight scaling, affine FP32 index-key LayerNorm + E4M3 quantization +
    paged cache scatter, and ``kv_a`` RMSNorm + unmodified rotary copy into a single PDL-enabled
    ``[4, 41, 1]`` cluster kernel.

    Args:
        projected: ``[8, 3040]`` contiguous BF16 fused projection output
            (``q_a[0:1536] | kv_a[1536:2048] | k_pe[2048:2112] | index_k[2112:2240] | weights[2240:2272]``).
        packed_weight: ``[41, 4, 24, 8, 8, 4, 2, 2, 2]`` contiguous BF16 packed ``[wq_b; q_b]``.
        q_norm_weight: ``[1536]`` contiguous BF16 ``q_a_layernorm`` weight.
        kv_norm_weight: ``[512]`` contiguous BF16 ``kv_a_layernorm`` weight.
        k_norm_weight: ``[128]`` contiguous FP32 16-byte aligned indexer key LayerNorm weight.
        k_norm_bias: ``[128]`` contiguous FP32 16-byte aligned indexer key LayerNorm bias.
        k_cache: ``[num_pages, tokens_per_block, 1, 132]`` uint8 paged FP8 index-key cache (mutated in place).
        slot_mapping_fp8: ``[>= 8]`` contiguous int64 flat byte offsets for key writes (negative skips).
        slot_mapping_scale: ``[>= 8]`` contiguous int64 flat byte offsets for scale writes (negative skips).
        q_eps: ``q_a_layernorm`` epsilon.
        kv_eps: ``kv_a_layernorm`` epsilon.
        k_eps: indexer key LayerNorm epsilon.
        weight_scale: scalar factor applied to head weights (``softmax_scale * n_heads**-0.5``).

    Returns:
        ``([q_fp8, k_fp8, k_scale, head_weights], mla_query, latent)`` with shapes
        ``([8, 32, 128], [8, 128], [8, 1], [8, 32])``, ``[8, 1152]``, and ``[8, 576]``.
    """

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="TP16 verify-8 random weights/activations, standard 64-token pages",
            spec=_spec(data="randn"),
        ),
        Cell(
            why="TP16 verify-8 basis weights across index/MLA head boundary (heads 31..32)",
            spec=_spec(data="basis"),
        ),
        Cell(
            why="TP16 verify-8 zero rows (1e-12 amax floor) and 4-byte padded page stride",
            spec=_spec(data="zeros_row", page_stride_pad=4),
        ),
        Cell(
            why="TP16 verify-8 negative key-only, scale-only and paired slots on last page",
            spec=_spec(data="randn", negative_slots="mixed", last_page=True),
        ),
        Cell(
            why="TP16 verify-8 all-dummy negative slot batch (cache untouched)",
            spec=_spec(data="randn", negative_slots="all"),
        ),
    )

    note = """
    Kernel: ``kernels/attention/index_front.py`` (``K31IndexFrontKernel``).
    Pre-packed model-owned ``packed_weight`` must be populated outside PDL overlap (in
    ``transform_weights`` / ``post_load_weights`` and refreshed in place on refit so retained
    CUDA graphs preserve the weight address).
    """

    def __call__(
        self,
        projected: torch.Tensor,
        packed_weight: torch.Tensor,
        q_norm_weight: torch.Tensor,
        kv_norm_weight: torch.Tensor,
        k_norm_weight: torch.Tensor,
        k_norm_bias: torch.Tensor,
        k_cache: torch.Tensor,
        slot_mapping_fp8: torch.Tensor,
        slot_mapping_scale: torch.Tensor,
        *,
        q_eps: float,
        kv_eps: float,
        k_eps: float,
        weight_scale: float,
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        return run_index_front(
            projected,
            packed_weight,
            q_norm_weight,
            k_norm_weight,
            k_norm_bias,
            k_cache,
            slot_mapping_fp8,
            slot_mapping_scale,
            q_eps,
            k_eps,
            weight_scale,
            kv_norm_weight,
            kv_eps,
        )

    def reference(
        self,
        projected: torch.Tensor,
        packed_weight: torch.Tensor,
        q_norm_weight: torch.Tensor,
        kv_norm_weight: torch.Tensor,
        k_norm_weight: torch.Tensor,
        k_norm_bias: torch.Tensor,
        k_cache: torch.Tensor,
        slot_mapping_fp8: torch.Tensor,
        slot_mapping_scale: torch.Tensor,
        *,
        q_eps: float,
        kv_eps: float,
        k_eps: float,
        weight_scale: float,
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        """PyTorch reference matching FP32 RMSNorm/LayerNorm, BF16 rounding points, UE8M0 FP8 quant, and scatter."""
        q_raw = projected[:, :1536].float()
        q_inv = torch.rsqrt(q_raw.pow(2).mean(dim=-1, keepdim=True) + float(q_eps))
        q_normed = (q_raw * q_inv * q_norm_weight.float()).to(torch.bfloat16)

        w_full = unpack_weight(packed_weight)
        proj_out = torch.matmul(q_normed.float(), w_full.float().t()).to(torch.bfloat16)
        index_q_bf16 = proj_out[:, :4096].contiguous().view(8, 32, 128)
        mla_query = proj_out[:, 4096:].contiguous()

        q_flat = index_q_bf16.reshape(8 * 32, 128)
        q_fp8_flat, q_scale_flat = fused_cat_fp8.reference(q_flat[:, :64], q_flat[:, 64:])
        q_fp8 = q_fp8_flat.view(8, 32, 128)
        q_scale = q_scale_flat.view(8, 32)
        raw_weights = projected[:, 2240:2272].float()
        head_weights = (raw_weights * q_scale) * float(weight_scale)

        k_raw = projected[:, 2112:2240].float()
        k_mean = k_raw.mean(dim=-1, keepdim=True)
        k_var = (k_raw - k_mean).pow(2).mean(dim=-1, keepdim=True)
        k_normed = (
            (k_raw - k_mean) * torch.rsqrt(k_var + float(k_eps)) * k_norm_weight.float()
            + k_norm_bias.float()
        ).to(torch.bfloat16)
        k_fp8, k_scale = fused_cat_fp8.reference(k_normed[:, :64], k_normed[:, 64:])
        fp8_slots = slot_mapping_fp8[:8]
        scale_slots = slot_mapping_scale[:8]
        valid = (fp8_slots >= 0) & (scale_slots >= 0)
        if bool(valid.any()):
            n_valid = int(valid.sum().item())
            indexer_k_cache_scatter_op.reference(
                k_fp8[valid],
                k_scale[valid],
                k_cache,
                fp8_slots[valid],
                scale_slots[valid],
                n_valid,
            )

        kv_raw = projected[:, 1536:2048].float()
        kv_inv = torch.rsqrt(kv_raw.pow(2).mean(dim=-1, keepdim=True) + float(kv_eps))
        kv_normed = (kv_raw * kv_inv * kv_norm_weight.float()).to(torch.bfloat16)
        k_pe = projected[:, 2048:2112].contiguous()
        latent = torch.cat((kv_normed, k_pe), dim=-1).contiguous()

        return ([q_fp8, k_fp8, k_scale, head_weights], mla_query, latent)

    def is_valid(
        self,
        projected: torch.Tensor,
        packed_weight: torch.Tensor,
        q_norm_weight: torch.Tensor,
        kv_norm_weight: torch.Tensor,
        k_norm_weight: torch.Tensor,
        k_norm_bias: torch.Tensor,
        k_cache: torch.Tensor,
        slot_mapping_fp8: torch.Tensor,
        slot_mapping_scale: torch.Tensor,
        *,
        q_eps: float,
        kv_eps: float,
        k_eps: float,
        weight_scale: float,
    ) -> None:
        del q_eps, kv_eps, k_eps, weight_scale
        assert index_front_available(), "IndexFront requires FlashInfer CuTe reduction helpers"
        assert projected.is_cuda and is_sm103_device(projected.device.index), "requires SM103 CUDA"
        dev = projected.device
        assert projected.shape == (8, 3040) and projected.dtype == torch.bfloat16
        assert projected.is_contiguous() and projected.data_ptr() % 16 == 0
        assert packed_weight.shape == PACKED_WEIGHT_SHAPE and packed_weight.dtype == torch.bfloat16
        assert packed_weight.is_contiguous() and packed_weight.data_ptr() % 16 == 0
        assert packed_weight.device == dev
        assert q_norm_weight.shape == (1536,) and q_norm_weight.dtype == torch.bfloat16
        assert q_norm_weight.is_contiguous() and q_norm_weight.data_ptr() % 16 == 0
        assert q_norm_weight.device == dev
        assert kv_norm_weight.shape == (512,) and kv_norm_weight.dtype == torch.bfloat16
        assert kv_norm_weight.is_contiguous() and kv_norm_weight.data_ptr() % 16 == 0
        assert kv_norm_weight.device == dev
        assert k_norm_weight.shape == (128,) and k_norm_weight.dtype == torch.float32
        assert k_norm_weight.is_contiguous() and k_norm_weight.data_ptr() % 16 == 0
        assert k_norm_weight.device == dev
        assert k_norm_bias.shape == (128,) and k_norm_bias.dtype == torch.float32
        assert k_norm_bias.is_contiguous() and k_norm_bias.data_ptr() % 16 == 0
        assert k_norm_bias.device == dev
        assert k_cache.device == dev and supports_cache_layout(k_cache)
        assert slot_mapping_fp8.device == dev and slot_mapping_fp8.dtype == torch.int64
        assert slot_mapping_fp8.is_contiguous() and slot_mapping_fp8.numel() >= 8
        assert slot_mapping_scale.device == dev and slot_mapping_scale.dtype == torch.int64
        assert slot_mapping_scale.is_contiguous() and slot_mapping_scale.numel() >= 8
        if not torch.cuda.is_current_stream_capturing():
            fp8_vals = slot_mapping_fp8[:8].tolist()
            scale_vals = slot_mapping_scale[:8].tolist()
            logical = int(k_cache.shape[1]) * 132
            total_logical = int(k_cache.shape[0]) * logical
            seen_fp8: set[int] = set()
            seen_scale: set[int] = set()
            for ks, ss in zip(fp8_vals, scale_vals, strict=True):
                if ks >= 0 and ss >= 0:
                    assert ks + 128 <= total_logical and (ks % logical) + 128 <= logical
                    assert ss + 4 <= total_logical and (ss % logical) + 4 <= logical
                    assert ks not in seen_fp8 and ss not in seen_scale
                    seen_fp8.add(ks)
                    seen_scale.add(ss)


k31_index_front = K31IndexFront()

__all__ = [
    "PACKED_WEIGHT_SHAPE",
    "K31IndexFront",
    "index_front_available",
    "is_sm103_device",
    "k31_index_front",
    "pack_weight",
    "pack_weight_into",
    "unpack_weight",
]

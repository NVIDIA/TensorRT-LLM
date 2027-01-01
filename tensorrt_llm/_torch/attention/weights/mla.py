# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Shared MLA attention weight bundles, packing helpers, and layout checks."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True, eq=False, slots=True)
class MlaAttentionWeights:
    """Rank-local MLA attention weights and absorption views.

    The 2D projection operands (``q_a_proj``, ``q_b_proj``,
    ``kv_a_proj_with_mqa``, ``kv_b_proj``, ``o_proj``) are column-major
    ``[K, N]`` views (``weight.t()``) for cuBLAS GEMMs. ``kv_b_proj`` holds
    rows regrouped from per-head ``[k_nope | v]`` into
    ``[all k_nope ; all v]`` so context FMHA reads a contiguous V block and
    ``k_b_proj_trans`` / ``v_b_proj_trans`` form zero-copy per-head views for
    generation BMMs.

    ``layout`` optionally carries the ``MlaWeightLayout`` contract these
    weights were packed against so step-contract checks and validators can
    verify the layout fingerprint without touching the hot path.
    """

    q_a_proj: torch.Tensor | None
    q_a_layernorm: torch.Tensor | None
    q_b_proj: torch.Tensor
    kv_a_proj_with_mqa: torch.Tensor
    kv_a_layernorm: torch.Tensor
    kv_b_proj: torch.Tensor
    k_b_proj_trans: torch.Tensor
    v_b_proj_trans: torch.Tensor
    o_proj: torch.Tensor
    hidden_size: int
    num_heads: int
    q_lora_rank: int | None
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    layout: object | None = None


def pack_mla_kv_b_proj(
    kv_b_weight: torch.Tensor,
    *,
    num_heads: int,
    qk_nope_head_dim: int,
    v_head_dim: int,
    kv_lora_rank: int,
) -> torch.Tensor:
    """Regroup ``[H * (nope + v), kv_lora]`` per-head ``[k_nope | v]`` rows into
    ``[H * nope ; H * v, kv_lora]``."""
    if min(num_heads, qk_nope_head_dim, v_head_dim, kv_lora_rank) <= 0:
        raise ValueError(
            "Expected positive (num_heads, qk_nope_head_dim, v_head_dim, kv_lora_rank), got "
            f"({num_heads}, {qk_nope_head_dim}, {v_head_dim}, {kv_lora_rank})"
        )
    expected_shape = (num_heads * (qk_nope_head_dim + v_head_dim), kv_lora_rank)
    if kv_b_weight.ndim != 2 or tuple(kv_b_weight.shape) != expected_shape:
        raise ValueError(
            f"kv_b_proj must have shape {expected_shape}, got {tuple(kv_b_weight.shape)}"
        )
    t3 = kv_b_weight.reshape(num_heads, qk_nope_head_dim + v_head_dim, kv_lora_rank)
    return torch.cat(
        [
            t3[:, :qk_nope_head_dim, :].reshape(num_heads * qk_nope_head_dim, kv_lora_rank),
            t3[:, qk_nope_head_dim:, :].reshape(num_heads * v_head_dim, kv_lora_rank),
        ],
        dim=0,
    ).contiguous()


def derive_mla_absorption_views(
    kv_b_regrouped: torch.Tensor,
    *,
    num_heads: int,
    qk_nope_head_dim: int,
    v_head_dim: int,
    kv_lora_rank: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Derive ``(k_b_proj_trans, v_b_proj_trans)`` zero-copy views from regrouped
    ``[H * nope ; H * v, kv_lora]`` storage."""
    if min(num_heads, qk_nope_head_dim, v_head_dim, kv_lora_rank) <= 0:
        raise ValueError(
            "Expected positive (num_heads, qk_nope_head_dim, v_head_dim, kv_lora_rank), got "
            f"({num_heads}, {qk_nope_head_dim}, {v_head_dim}, {kv_lora_rank})"
        )
    expected_shape = (num_heads * (qk_nope_head_dim + v_head_dim), kv_lora_rank)
    if (
        kv_b_regrouped.ndim != 2
        or not kv_b_regrouped.is_contiguous()
        or tuple(kv_b_regrouped.shape) != expected_shape
    ):
        raise ValueError(
            f"kv_b_regrouped must be contiguous with shape {expected_shape}, "
            f"got {tuple(kv_b_regrouped.shape)} (contiguous={kv_b_regrouped.is_contiguous()})"
        )
    hn = num_heads * qk_nope_head_dim
    k_b = kv_b_regrouped[:hn].reshape(num_heads, qk_nope_head_dim, kv_lora_rank)
    v_b_t = torch.transpose(kv_b_regrouped[hn:].reshape(num_heads, v_head_dim, kv_lora_rank), 1, 2)
    return k_b, v_b_t


def bind_mla_attention_weights(
    *,
    q_a_proj: torch.Tensor | None,
    q_a_layernorm: torch.Tensor | None,
    q_b_proj: torch.Tensor,
    kv_a_proj_with_mqa: torch.Tensor,
    kv_a_layernorm: torch.Tensor,
    kv_b_regrouped: torch.Tensor,
    o_proj: torch.Tensor,
    hidden_size: int,
    num_heads: int,
    q_lora_rank: int | None,
    kv_lora_rank: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    v_head_dim: int,
    layout: object | None = None,
) -> MlaAttentionWeights:
    """Bind stored row-major MLA parameters into runtime GEMM and absorption views."""
    k_b_proj_trans, v_b_proj_trans = derive_mla_absorption_views(
        kv_b_regrouped,
        num_heads=num_heads,
        qk_nope_head_dim=qk_nope_head_dim,
        v_head_dim=v_head_dim,
        kv_lora_rank=kv_lora_rank,
    )
    weights = MlaAttentionWeights(
        q_a_proj=None if q_a_proj is None else q_a_proj.t(),
        q_a_layernorm=q_a_layernorm,
        q_b_proj=q_b_proj.t(),
        kv_a_proj_with_mqa=kv_a_proj_with_mqa.t(),
        kv_a_layernorm=kv_a_layernorm,
        kv_b_proj=kv_b_regrouped.t(),
        k_b_proj_trans=k_b_proj_trans,
        v_b_proj_trans=v_b_proj_trans,
        o_proj=o_proj.t(),
        hidden_size=hidden_size,
        num_heads=num_heads,
        q_lora_rank=q_lora_rank,
        kv_lora_rank=kv_lora_rank,
        qk_nope_head_dim=qk_nope_head_dim,
        qk_rope_head_dim=qk_rope_head_dim,
        v_head_dim=v_head_dim,
        layout=layout,
    )
    validate_mla_attention_packed_layout(weights)
    return weights


def _is_dense_col_major_2d(tensor: torch.Tensor) -> bool:
    return tensor.ndim == 2 and tensor.stride(0) == 1 and tensor.stride(1) == tensor.shape[0]


def validate_mla_attention_packed_layout(weights: MlaAttentionWeights) -> None:
    """Check MLA bundle types, contiguity/column-major strides, dtypes, and shapes."""
    assert isinstance(weights, MlaAttentionWeights), (
        f"weights must be MlaAttentionWeights, got {type(weights).__name__}"
    )
    hidden = weights.hidden_size
    heads = weights.num_heads
    q_lora = weights.q_lora_rank
    kv_lora = weights.kv_lora_rank
    nope = weights.qk_nope_head_dim
    rope = weights.qk_rope_head_dim
    v_dim = weights.v_head_dim
    assert min(hidden, heads, kv_lora, nope, rope, v_dim) > 0, (
        "Expected positive MLA dimensions, got "
        f"hidden={hidden}, heads={heads}, kv_lora={kv_lora}, nope={nope}, rope={rope}, v_dim={v_dim}"
    )
    if q_lora is not None:
        assert q_lora > 0, f"q_lora_rank must be positive when set, got {q_lora}"
    assert (weights.q_a_proj is not None) == (q_lora is not None), (
        "q_a_proj presence must match q_lora_rank"
    )
    assert (weights.q_a_layernorm is not None) == (q_lora is not None), (
        "q_a_layernorm presence must match q_lora_rank"
    )

    dtype = weights.o_proj.dtype
    assert dtype in (torch.bfloat16, torch.float16, torch.float32), (
        f"MLA weights must use floating high-precision dtype, got {dtype}"
    )

    q_in = q_lora if q_lora is not None else hidden
    qk_dim = nope + rope
    lat_dim = kv_lora + rope

    col_major_checks: list[tuple[str, torch.Tensor, tuple[int, int]]] = [
        ("q_b_proj", weights.q_b_proj, (q_in, heads * qk_dim)),
        ("kv_a_proj_with_mqa", weights.kv_a_proj_with_mqa, (hidden, lat_dim)),
        ("kv_b_proj", weights.kv_b_proj, (kv_lora, heads * (nope + v_dim))),
        ("o_proj", weights.o_proj, (heads * v_dim, hidden)),
    ]
    if weights.q_a_proj is not None and q_lora is not None:
        col_major_checks.insert(0, ("q_a_proj", weights.q_a_proj, (hidden, q_lora)))

    for name, tensor, expected_shape in col_major_checks:
        assert tensor.dtype == dtype and tuple(tensor.shape) == expected_shape, (
            f"{name} must be {dtype} with shape {expected_shape}, "
            f"got {tensor.dtype} {tuple(tensor.shape)}"
        )
        assert _is_dense_col_major_2d(tensor), (
            f"{name} must be dense column-major [K, N] (e.g. weight.t()), "
            f"got shape {tuple(tensor.shape)} stride {tensor.stride()}"
        )

    norm_checks: list[tuple[str, torch.Tensor, tuple[int, ...]]] = [
        ("kv_a_layernorm", weights.kv_a_layernorm, (kv_lora,)),
    ]
    if weights.q_a_layernorm is not None and q_lora is not None:
        norm_checks.insert(0, ("q_a_layernorm", weights.q_a_layernorm, (q_lora,)))

    for name, tensor, expected_shape in norm_checks:
        assert tensor.dtype == dtype and tuple(tensor.shape) == expected_shape, (
            f"{name} must be {dtype} with shape {expected_shape}, "
            f"got {tensor.dtype} {tuple(tensor.shape)}"
        )
        assert tensor.is_contiguous(), f"{name} must be contiguous"

    kvb = weights.kv_b_proj
    kvb_storage_ptr = kvb.untyped_storage().data_ptr()
    kvb_offset = kvb.storage_offset()

    kb = weights.k_b_proj_trans
    assert kb.dtype == dtype and tuple(kb.shape) == (heads, nope, kv_lora), (
        f"k_b_proj_trans must be {dtype} with shape {(heads, nope, kv_lora)}, "
        f"got {kb.dtype} {tuple(kb.shape)}"
    )
    assert kb.is_contiguous(), "k_b_proj_trans must be contiguous"
    assert (
        kb.untyped_storage().data_ptr() == kvb_storage_ptr and kb.storage_offset() == kvb_offset
    ), "k_b_proj_trans must alias the leading K block of kv_b_proj"

    vb = weights.v_b_proj_trans
    assert vb.dtype == dtype and tuple(vb.shape) == (heads, kv_lora, v_dim), (
        f"v_b_proj_trans must be {dtype} with shape {(heads, kv_lora, v_dim)}, "
        f"got {vb.dtype} {tuple(vb.shape)}"
    )
    assert vb.transpose(1, 2).is_contiguous(), (
        "v_b_proj_trans must be a transposed contiguous [H, v_dim, kv_lora] view"
    )
    assert (
        vb.untyped_storage().data_ptr() == kvb_storage_ptr
        and vb.storage_offset() == kvb_offset + kb.numel()
    ), "v_b_proj_trans must alias the trailing V block of kv_b_proj"


__all__ = [
    "MlaAttentionWeights",
    "bind_mla_attention_weights",
    "derive_mla_absorption_views",
    "pack_mla_kv_b_proj",
    "validate_mla_attention_packed_layout",
]

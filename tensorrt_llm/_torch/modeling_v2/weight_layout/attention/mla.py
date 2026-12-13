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
"""MLA attention weight layout builders and bundle verification."""

from __future__ import annotations

from typing import Literal

import torch

from tensorrt_llm._torch.attention.core.mla import (
    MlaAttentionWeights,
    validate_mla_attention_packed_layout,
)

from .. import transform as wt
from ..common import ROW_MAJOR_2D
from .spec import MlaWeightLayout, RegroupMlaKvB

__all__ = [
    "assert_mla_attention_weights_match_layout",
    "build_mla_attention_weight_layout",
]

_COL_MAJOR_2D_VIEW = wt.StridedView("transpose_2d")


def _col_major_transform(dtype: torch.dtype) -> wt.WeightTransform:
    return wt.WeightTransform(dtype, (ROW_MAJOR_2D, _COL_MAJOR_2D_VIEW), dtype)


def _identity_1d_transform(dtype: torch.dtype) -> wt.WeightTransform:
    return wt.WeightTransform(dtype, (), dtype)


def build_mla_attention_weight_layout(
    *,
    hidden_size: int,
    num_heads: int,
    q_lora_rank: int | None,
    kv_lora_rank: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    v_head_dim: int,
    dtype: torch.dtype = torch.bfloat16,
    kv_b_group_order: Literal["k_then_v", "interleaved"] = "k_then_v",
) -> MlaWeightLayout:
    """Build the post-TP ``MlaWeightLayout`` contract for rank-local MLA weights."""
    if (
        min(hidden_size, num_heads, kv_lora_rank, qk_nope_head_dim, qk_rope_head_dim, v_head_dim)
        <= 0
    ):
        raise ValueError(
            "Expected positive MLA dimensions, got "
            f"hidden={hidden_size}, heads={num_heads}, kv_lora={kv_lora_rank}, "
            f"nope={qk_nope_head_dim}, rope={qk_rope_head_dim}, v={v_head_dim}"
        )
    if q_lora_rank is not None and q_lora_rank <= 0:
        raise ValueError(f"q_lora_rank must be positive when set, got {q_lora_rank}")
    if dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError(f"MLA attention layout requires bfloat16, float16, or float32, got {dtype}")
    if kv_b_group_order not in ("k_then_v", "interleaved"):
        raise ValueError(f"Unsupported kv_b_group_order {kv_b_group_order!r}")

    regroup_steps: tuple[wt.TransformPrimitive, ...] = (
        (RegroupMlaKvB(num_heads, qk_nope_head_dim, v_head_dim),)
        if kv_b_group_order == "k_then_v"
        else (ROW_MAJOR_2D,)
    )
    return MlaWeightLayout(
        kv_b_group_order=kv_b_group_order,
        dtype=dtype,
        q_lora_rank=q_lora_rank,
        kv_lora_rank=kv_lora_rank,
        qk_nope_head_dim=qk_nope_head_dim,
        qk_rope_head_dim=qk_rope_head_dim,
        v_head_dim=v_head_dim,
        q_a_proj=_col_major_transform(dtype) if q_lora_rank is not None else None,
        q_a_layernorm=_identity_1d_transform(dtype) if q_lora_rank is not None else None,
        q_b_proj=_col_major_transform(dtype),
        kv_a_proj_with_mqa=_col_major_transform(dtype),
        kv_a_layernorm=_identity_1d_transform(dtype),
        kv_b_storage=wt.WeightTransform(dtype, regroup_steps, dtype),
        kv_b_proj=wt.WeightTransform(dtype, (*regroup_steps, _COL_MAJOR_2D_VIEW), dtype),
        k_b_proj_trans=wt.WeightTransform(
            dtype,
            (wt.StridedView("reshape", (num_heads, qk_nope_head_dim, kv_lora_rank)),),
            dtype,
        ),
        v_b_proj_trans=wt.WeightTransform(
            dtype,
            (wt.StridedView("reshape", (num_heads, v_head_dim, kv_lora_rank)), _COL_MAJOR_2D_VIEW),
            dtype,
        ),
        o_proj=_col_major_transform(dtype),
    )


def assert_mla_attention_weights_match_layout(
    weights: MlaAttentionWeights, layout: MlaWeightLayout
) -> None:
    """Assert that an ``MlaAttentionWeights`` bundle matches ``layout``'s contract."""
    validate_mla_attention_packed_layout(weights)
    assert isinstance(layout, MlaWeightLayout), (
        f"layout must be MlaWeightLayout, got {type(layout).__name__}"
    )

    if weights.layout is not None:
        assert isinstance(weights.layout, MlaWeightLayout), (
            f"weights.layout must be MlaWeightLayout, got {type(weights.layout).__name__}"
        )
        if weights.layout.fingerprint() != layout.fingerprint():
            raise AssertionError(
                f"MLA attention weight layout mismatch:\n{weights.layout.diff_summary(layout)}"
            )

    assert weights.q_lora_rank == layout.q_lora_rank, (
        f"q_lora_rank {weights.q_lora_rank} does not match layout {layout.q_lora_rank}"
    )
    assert weights.kv_lora_rank == layout.kv_lora_rank, (
        f"kv_lora_rank {weights.kv_lora_rank} does not match layout {layout.kv_lora_rank}"
    )
    assert weights.qk_nope_head_dim == layout.qk_nope_head_dim, (
        f"qk_nope_head_dim {weights.qk_nope_head_dim} does not match layout {layout.qk_nope_head_dim}"
    )
    assert weights.qk_rope_head_dim == layout.qk_rope_head_dim, (
        f"qk_rope_head_dim {weights.qk_rope_head_dim} does not match layout {layout.qk_rope_head_dim}"
    )
    assert weights.v_head_dim == layout.v_head_dim, (
        f"v_head_dim {weights.v_head_dim} does not match layout {layout.v_head_dim}"
    )

    hidden = weights.hidden_size
    heads = weights.num_heads
    q_lora = weights.q_lora_rank
    kv_lora = weights.kv_lora_rank
    nope = weights.qk_nope_head_dim
    rope = weights.qk_rope_head_dim
    v_dim = weights.v_head_dim
    q_in = q_lora if q_lora is not None else hidden

    checks: list[tuple[str, torch.Tensor, wt.WeightTransform, tuple[int, ...]]] = [
        ("q_b_proj", weights.q_b_proj, layout.q_b_proj, (heads * (nope + rope), q_in)),
        (
            "kv_a_proj_with_mqa",
            weights.kv_a_proj_with_mqa,
            layout.kv_a_proj_with_mqa,
            (kv_lora + rope, hidden),
        ),
        ("kv_a_layernorm", weights.kv_a_layernorm, layout.kv_a_layernorm, (kv_lora,)),
        (
            "kv_b_proj",
            weights.kv_b_proj,
            layout.kv_b_proj,
            (heads * (nope + v_dim), kv_lora),
        ),
        (
            "k_b_proj_trans",
            weights.k_b_proj_trans,
            layout.k_b_proj_trans,
            (heads * nope, kv_lora),
        ),
        (
            "v_b_proj_trans",
            weights.v_b_proj_trans,
            layout.v_b_proj_trans,
            (heads * v_dim, kv_lora),
        ),
        ("o_proj", weights.o_proj, layout.o_proj, (hidden, heads * v_dim)),
    ]
    if q_lora is not None:
        assert weights.q_a_proj is not None and layout.q_a_proj is not None
        assert weights.q_a_layernorm is not None and layout.q_a_layernorm is not None
        checks.insert(0, ("q_a_layernorm", weights.q_a_layernorm, layout.q_a_layernorm, (q_lora,)))
        checks.insert(0, ("q_a_proj", weights.q_a_proj, layout.q_a_proj, (q_lora, hidden)))

    for name, actual, transform, logical_shape in checks:
        probe = transform.apply(
            torch.empty(logical_shape, dtype=transform.input_dtype, device="meta")
        )
        assert actual.dtype == probe.dtype, (
            f"{name} dtype {actual.dtype} does not match expected {probe.dtype}"
        )
        assert actual.shape == probe.shape, (
            f"{name} shape {tuple(actual.shape)} does not match expected {tuple(probe.shape)}"
        )
        assert actual.stride() == probe.stride(), (
            f"{name} stride {actual.stride()} does not match expected {probe.stride()}"
        )

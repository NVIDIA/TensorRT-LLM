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
"""MegaMoE routed-expert and shared-expert weight layouts (``fused_moe/mega_moe/``)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from tensorrt_llm._torch.moe.core.mega_moe.cutedsl import (
    MegaMoECuteDslWeightView,
    MegaMoEUgpuWeightLayout,
    validate_megamoe_nvfp4_packed_layout,
)

from .. import transform as wt
from ..common import (
    COL_MAJOR_2D,
    ROW_MAJOR_2D,
    SWIZZLE_128X4,
    UTCCP_4X32_TO_32X4,
    cutedsl_k128_to_mxfp8_scale_steps,
)
from .spec import (
    _FP8,
    _FP32,
    _I8,
    _I32,
    _U8,
    MoEAlignments,
    MoEWeightLayout,
    _interleave,
    _LayoutParams,
    _transform,
)

__all__ = [
    "build_megamoe_cutedsl_nvfp4_launch_layout",
    "assert_megamoe_nvfp4_weights_match_layout",
    "build_megamoe_shared_expert_weight_layout",
]

_NVFP4_SF_GROUP = 16


@dataclass(frozen=True, kw_only=True)
class _MegaMoECuteDslNvfp4Layout(MoEWeightLayout):
    """Per-expert (N, K) dimensions in unpacked values, before any placement."""

    local_experts: int
    fc1_nk: tuple[int, int]
    fc2_nk: tuple[int, int]

    def to_dict(self) -> dict[str, object]:
        return {
            **super().to_dict(),
            "local_experts": self.local_experts,
            "fc1_nk": list(self.fc1_nk),
            "fc2_nk": list(self.fc2_nk),
        }

    def packed_meta(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Infer the four packed tensors in packer order without materializing their data."""

        def inputs(
            nk: tuple[int, int], weight: wt.WeightTransform, scale: wt.WeightTransform | None
        ) -> tuple[torch.Tensor, torch.Tensor]:
            assert scale is not None, "MegaMoE NVFP4 requires block scale transforms"
            n, k = nk
            weight_shape = (self.local_experts, n, k // 2)
            scale_shape = (self.local_experts, n, k // _NVFP4_SF_GROUP)
            return (
                torch.empty(weight_shape, device="meta", dtype=weight.input_dtype),
                torch.empty(scale_shape, device="meta", dtype=scale.input_dtype),
            )

        fc1, fc1_sf, _ = self.apply_fc1(*inputs(self.fc1_nk, self.fc1_weight, self.fc1_scale))
        fc2, fc2_sf, _ = self.apply_fc2(*inputs(self.fc2_nk, self.fc2_weight, self.fc2_scale))
        assert fc1_sf is not None and fc2_sf is not None
        return fc1, fc1_sf, fc2, fc2_sf


def _megamoe_cutedsl_nvfp4(params: _LayoutParams) -> _MegaMoECuteDslNvfp4Layout:
    if not params.is_gated:
        raise ValueError("NVFP4 MegaMoE requires a gated FC1")
    if params.with_bias:
        raise ValueError("NVFP4 MegaMoE does not consume bias")
    if params.hidden_size % _NVFP4_SF_GROUP or params.inter_part % _NVFP4_SF_GROUP:
        raise ValueError(
            f"NVFP4 MegaMoE requires hidden_size and inter_part divisible by {_NVFP4_SF_GROUP}"
        )

    def scale_transform(nk: tuple[int, int], *steps: wt.TransformPrimitive) -> wt.WeightTransform:
        n, k = nk
        # Explicit per-slot extents are required when an EPLB rank stages zero experts.
        flat_size = wt.round_up(n, 128) * wt.round_up(k // _NVFP4_SF_GROUP, 4)
        return _transform(
            _FP8,
            wt.DtypeView(_U8),
            *steps,
            wt.Pad(aligns=((-2, 128), (-1, 4))),
            SWIZZLE_128X4,
            wt.StridedView("reshape", (params.num_experts, flat_size)),
            output_dtype=_U8,
        )

    fc1_nk = (params.fc1_rows, params.hidden_size)
    fc2_nk = (params.hidden_size, params.inter_part)
    interleave = (wt.swap_halves(), wt.interleave_rows(16))
    return _MegaMoECuteDslNvfp4Layout(
        params.up_gate,
        MoEAlignments(16, 16, 1, 16),
        _transform(_U8, *interleave),
        _transform(_U8, ROW_MAJOR_2D),
        scale_transform(fc1_nk, *interleave),
        scale_transform(fc2_nk),
        local_experts=params.num_experts,
        fc1_nk=fc1_nk,
        fc2_nk=fc2_nk,
    )


def _megamoe_deepgemm_mxfp4_mxfp8(params: _LayoutParams) -> MoEWeightLayout:
    if not params.is_gated:
        raise ValueError("DeepGEMM MegaMoE requires a gated FC1")
    interleave = _interleave(params, 8)
    scale_head = (wt.Pad(aligns=((-1, 4),)), wt.DtypeView(_I32))
    scale_tail = (UTCCP_4X32_TO_32X4, COL_MAJOR_2D)
    return MoEWeightLayout(
        params.gate_up,
        MoEAlignments(128, 128, 128, 128),
        _transform(_U8, wt.DtypeView(_I8), *interleave, output_dtype=_I8),
        _transform(_U8, wt.DtypeView(_I8), output_dtype=_I8),
        _transform(_U8, *scale_head, *interleave, *scale_tail, output_dtype=_I32),
        _transform(_U8, *scale_head, *scale_tail, output_dtype=_I32),
    )


@dataclass(frozen=True)
class _MegaMoESharedScaleEncode:
    """Extract K128 exponent bytes from an FP32 block grid or DeepGEMM's per-row int32 words."""

    rows: int
    cols: int

    def apply(
        self, x: torch.Tensor, ctx: Mapping[str, float | torch.Tensor] | None = None
    ) -> torch.Tensor:
        if x.dtype == _I32:
            blocks = self.cols // 128
            shape = (self.rows, (blocks + 3) // 4)
            if x.shape != shape:
                raise ValueError(f"Packed MegaMoE shared expert scale shape must be {shape}")
            exponents = wt.DtypeView(_U8).apply(x)[:, :blocks]
            if not x.is_meta and bool(((exponents == 0) | (exponents == 255)).any()):
                raise ValueError("MegaMoE shared expert requires positive normal UE8M0 scales")
            return exponents
        grid = (self.rows // 128, self.cols // 128)
        if x.shape != grid:
            raise ValueError(
                f"MegaMoE shared expert scale grid must be {grid}, got {tuple(x.shape)}"
            )
        if x.is_meta:
            return torch.empty(grid, dtype=_U8, device="meta")
        bits = x.contiguous().view(_I32)
        exponent = (bits >> 23) & 0xFF
        is_power_of_two = (bits >= 0) & ((bits & 0x7FFFFF) == 0) & (exponent > 0) & (exponent < 255)
        if not bool(is_power_of_two.all()):
            raise ValueError(
                "MegaMoE shared expert scales must be positive normal FP32 powers of two"
            )
        return exponent.to(_U8)

    def to_dict(self) -> dict[str, object]:
        return {"op": "MegaMoESharedScaleEncode", "rows": self.rows, "cols": self.cols}


def _megamoe_shared_expert_scale(
    rows: int, cols: int, scale_dtype: torch.dtype, *, interleave_fc1: bool
) -> wt.WeightTransform:
    return _transform(
        scale_dtype,
        _MegaMoESharedScaleEncode(rows, cols),
        *cutedsl_k128_to_mxfp8_scale_steps(
            rows, interleave_tile=16 if interleave_fc1 else None, per_row=scale_dtype == _I32
        ),
        output_dtype=_U8,
    )


def build_megamoe_shared_expert_weight_layout(
    hidden_size: int = 512,
    inter_part: int = 256,
    *,
    scale_dtype: torch.dtype | tuple[torch.dtype, torch.dtype] = _FP32,
) -> MoEWeightLayout:
    """Build the layout for MegaMoE's fused FP8 block-scale shared expert.

    FP32 inputs are 128x128 positive normal power-of-two block scales. Int32
    inputs are DeepGEMM packed per-row UE8M0 scales for 128-wide K blocks.
    Supply one ``scale_dtype`` for both projections, or an ``(FC1, FC2)`` pair.
    Both formats become per-row, per-32 UE8M0 scales in 128x4 atoms, with FC1
    ``[gate | up]`` rows interleaved in groups of 16.
    """
    if hidden_size <= 0 or inter_part <= 0:
        raise ValueError("MegaMoE shared expert dimensions must be positive")
    fc1_dtype, fc2_dtype = (
        scale_dtype if isinstance(scale_dtype, tuple) else (scale_dtype, scale_dtype)
    )
    if fc1_dtype not in (_FP32, _I32) or fc2_dtype not in (_FP32, _I32):
        raise ValueError("MegaMoE shared expert scale dtype must be float32 or int32")
    if hidden_size % 512 or (2 * inter_part) % 512:
        raise ValueError(
            "MegaMoE shared expert requires hidden_size and 2 * inter_part divisible by 512"
        )
    return MoEWeightLayout(
        "gate_up",
        MoEAlignments(),
        _transform(_FP8, wt.interleave_rows(16)),
        _transform(_FP8, ROW_MAJOR_2D),
        _megamoe_shared_expert_scale(2 * inter_part, hidden_size, fc1_dtype, interleave_fc1=True),
        _megamoe_shared_expert_scale(hidden_size, inter_part, fc2_dtype, interleave_fc1=False),
    )


def build_megamoe_cutedsl_nvfp4_launch_layout(
    hidden: int,
    intermediate: int,
    local_experts: int,
    *,
    ugpu_weight_layout: MegaMoEUgpuWeightLayout = "none",
) -> _MegaMoECuteDslNvfp4Layout:
    """Describe a V2 launch bank with one contiguous set of planes per expert."""
    from .registry import build_moe_weight_layout

    if ugpu_weight_layout not in ("none", "expert_half"):
        raise ValueError(f"V2 MegaMoE does not support weight placement {ugpu_weight_layout!r}")
    layout = build_moe_weight_layout(
        "megamoe_cutedsl_nvfp4",
        hidden_size=hidden,
        inter_part=intermediate,
        num_experts=local_experts,
    )
    assert isinstance(layout, _MegaMoECuteDslNvfp4Layout), (
        "Expected the CuTe DSL NVFP4 layout for MegaMoE"
    )
    return layout


def assert_megamoe_nvfp4_weights_match_layout(
    weights: MegaMoECuteDslWeightView, layout: _MegaMoECuteDslNvfp4Layout
) -> None:
    """Check the recipe as well as the physical operands the kernel will actually receive."""
    if weights.layout is None:
        raise ValueError("MegaMoE weights must carry their launch layout")
    if weights.layout is not layout and weights.layout.fingerprint() != layout.fingerprint():
        raise ValueError("MegaMoE layout fingerprint mismatch")
    validate_megamoe_nvfp4_packed_layout(
        weights, packed_meta=layout.packed_meta(), local_experts=layout.local_experts
    )

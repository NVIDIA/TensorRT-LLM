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
"""Nickname-based registry mapping MoE impls and V1 methods to MoEWeightLayout recipes."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Literal, get_args

import torch

from .cutedsl import (
    CUTEDSL_FUSED_FC12_NVFP4_ID,
    CUTEDSL_GROUPED_GEMM_NVFP4_ID,
    _cutedsl_bf16,
    _cutedsl_mxfp8,
    _cutedsl_nvfp4,
    _cutedsl_nvfp4_b12x,
    _cutedsl_nvfp4_plus,
)
from .cutlass import (
    _cutlass_fp8_qdq,
    _cutlass_int8_woq,
    _cutlass_mxfp4,
    _cutlass_mxfp8,
    _cutlass_nvfp4,
    _cutlass_unquantized,
    _cutlass_wfp4_a16,
    _cutlass_wint4_afp8,
)
from .deepgemm import _deepgemm_fp8_block_scales, _deepseek_fp8_block_scales
from .marlin import _marlin_nvfp4
from .mega_moe import _megamoe_cutedsl_nvfp4, _megamoe_deepgemm_mxfp4_mxfp8
from .spec import _BF16, _FP8, _U8, MoEWeightLayout, _LayoutParams
from .triton import _triton_dense_layout, _triton_mxfp4
from .trtllm_gen import _bf16_trtllm_gen, _trtllm_gen_mxfp4_layout, _trtllm_gen_nvfp4

__all__ = [
    "MOE_IMPL_TO_NICKNAME",
    "MOE_LAYOUT_NICKNAMES",
    "MOE_METHOD_TO_NICKNAME",
    "MOE_WEIGHT_LAYOUT_METHODS",
    "MoELayoutNickname",
    "build_moe_weight_layout",
    "resolve_moe_layout_nickname",
]

MoELayoutNickname = Literal[
    # CUTLASS (fused_moe/cutlass/)
    "cutlass_unquantized",
    "cutlass_fp8_qdq",
    "cutlass_int8_woq",
    "cutlass_wint4_afp8",
    "cutlass_wfp4_a16",
    "cutlass_nvfp4",
    "cutlass_w4a16_nvfp4",
    "cutlass_mxfp4",
    "cutlass_mxfp8",
    # CuTe DSL (fused_moe/cutedsl/ + fused_moe_cute_dsl_b12x.py)
    "cutedsl_bf16",
    "cutedsl_nvfp4",
    "cutedsl_nvfp4_sm107",
    "cutedsl_nvfp4_plus",
    "cutedsl_nvfp4_b12x",
    "cutedsl_w4a16_nvfp4_b12x",
    "cutedsl_mxfp8",
    # TRTLLM-Gen (fused_moe/trtllm_gen/)
    "trtllm_gen_bf16",
    "trtllm_gen_nvfp4_unpadded",
    "trtllm_gen_nvfp4",
    "trtllm_gen_w4a8_nvfp4_fp8",
    "trtllm_gen_mxfp4",
    "trtllm_gen_w4a8_mxfp4_fp8",
    # DeepGEMM & DeepSeek FP8 block scales
    "deepseek_fp8_block_scales",
    "deepgemm_fp8_block_scales",
    # MegaMoE (fused_moe/mega_moe/)
    "megamoe_cutedsl_nvfp4",
    "megamoe_deepgemm_mxfp4_mxfp8",
    # Marlin (fused_moe/marlin/)
    "marlin_nvfp4",
    # Triton (fused_moe_triton.py)
    "triton_bf16",
    "triton_fp8_qdq",
    "triton_mxfp4",
    "triton_mxfp4_v1",
]

_NICKNAME_BUILDERS: dict[MoELayoutNickname, Callable[[_LayoutParams], MoEWeightLayout]] = {
    # CUTLASS
    "cutlass_unquantized": _cutlass_unquantized,
    "cutlass_fp8_qdq": _cutlass_fp8_qdq,
    "cutlass_int8_woq": _cutlass_int8_woq,
    "cutlass_wint4_afp8": _cutlass_wint4_afp8,
    "cutlass_wfp4_a16": _cutlass_wfp4_a16,
    "cutlass_nvfp4": _cutlass_nvfp4,
    "cutlass_w4a16_nvfp4": partial(_cutlass_nvfp4, swizzle=False),
    "cutlass_mxfp4": _cutlass_mxfp4,
    "cutlass_mxfp8": _cutlass_mxfp8,
    # CuTe DSL
    "cutedsl_bf16": _cutedsl_bf16,
    "cutedsl_nvfp4": _cutedsl_nvfp4,
    "cutedsl_nvfp4_sm107": _cutedsl_nvfp4,
    "cutedsl_nvfp4_plus": _cutedsl_nvfp4_plus,
    "cutedsl_nvfp4_b12x": _cutedsl_nvfp4_b12x,
    "cutedsl_w4a16_nvfp4_b12x": partial(_cutedsl_nvfp4_b12x, force_w4a16=True),
    "cutedsl_mxfp8": _cutedsl_mxfp8,
    # TRTLLM-Gen
    "trtllm_gen_bf16": _bf16_trtllm_gen,
    "trtllm_gen_nvfp4_unpadded": partial(_trtllm_gen_nvfp4, variant="base"),
    "trtllm_gen_nvfp4": _trtllm_gen_nvfp4,
    "trtllm_gen_w4a8_nvfp4_fp8": partial(_trtllm_gen_nvfp4, variant="w4a8"),
    "trtllm_gen_mxfp4": _trtllm_gen_mxfp4_layout,
    "trtllm_gen_w4a8_mxfp4_fp8": partial(_trtllm_gen_mxfp4_layout, fp8_act=True),
    # DeepGEMM & DeepSeek FP8 block scales
    "deepseek_fp8_block_scales": _deepseek_fp8_block_scales,
    "deepgemm_fp8_block_scales": _deepgemm_fp8_block_scales,
    # MegaMoE
    "megamoe_cutedsl_nvfp4": _megamoe_cutedsl_nvfp4,
    "megamoe_deepgemm_mxfp4_mxfp8": _megamoe_deepgemm_mxfp4_mxfp8,
    # Marlin
    "marlin_nvfp4": _marlin_nvfp4,
    # Triton
    "triton_bf16": partial(_triton_dense_layout, dtype=_BF16),
    "triton_fp8_qdq": partial(_triton_dense_layout, dtype=_FP8),
    "triton_mxfp4": _triton_mxfp4,
    "triton_mxfp4_v1": partial(_triton_mxfp4, default_sm=90),
}
assert set(_NICKNAME_BUILDERS) == set(get_args(MoELayoutNickname))
MOE_LAYOUT_NICKNAMES: tuple[MoELayoutNickname, ...] = tuple(_NICKNAME_BUILDERS)

# V1 FusedMoEMethod class names -> canonical layout nickname.
# Multiple methods that share the exact same physical layout point to the same nickname.
MOE_METHOD_TO_NICKNAME: dict[str, MoELayoutNickname] = {
    "UnquantizedFusedMoEMethod": "cutlass_unquantized",
    "BF16CuteDslFusedMoEMethod": "cutedsl_bf16",
    "BF16TRTLLMGenFusedMoEMethod": "trtllm_gen_bf16",
    "FP8QDQFusedMoEMethod": "cutlass_fp8_qdq",
    "DeepSeekFP8BlockScalesFusedMoEMethod": "deepseek_fp8_block_scales",
    "DeepSeekFP8BlockScalesFusedMoEMethodDeepGemm": "deepgemm_fp8_block_scales",
    "INT8WoqPerChannelFusedMoEMethod": "cutlass_int8_woq",
    "WInt4AFP8FusedMoEMethod": "cutlass_wint4_afp8",
    "WFP4A16FusedMoEMethod": "cutlass_wfp4_a16",
    "NVFP4FusedMoEMethod": "cutlass_nvfp4",
    "NVFP4CutlassFusedMoEMethod": "cutlass_nvfp4",
    "W4A16NVFP4CutlassFusedMoEMethod": "cutlass_w4a16_nvfp4",
    "NVFP4MarlinFusedMoEMethod": "marlin_nvfp4",
    "NVFP4CuteDslFusedMoEMethod": "cutedsl_nvfp4",
    "NVFP4PlusCuteDslFusedMoEMethod": "cutedsl_nvfp4_plus",
    "NVFP4CuteDslB12xFusedMoEMethod": "cutedsl_nvfp4_b12x",
    "NVFP4MegaMoECuteDslMethod": "megamoe_cutedsl_nvfp4",
    "NVFP4TRTLLMGenFusedMoEBaseMethod": "trtllm_gen_nvfp4_unpadded",
    "NVFP4TRTLLMGenFusedMoEMethod": "trtllm_gen_nvfp4",
    "W4A8NVFP4FP8TRTLLMGenFusedMoEMethod": "trtllm_gen_w4a8_nvfp4_fp8",
    "MXFP4WeightFusedMoEMethod": "cutlass_mxfp4",
    "MXFP4WeightCutlassFusedMoEMethod": "cutlass_mxfp4",
    "W4A16MXFP4CutlassFusedMoEMethod": "cutlass_mxfp4",
    "W4A8MXFP4MXFP8CutlassFusedMoEMethod": "cutlass_mxfp4",
    "W4A8MXFP4FP8CutlassFusedMoEMethod": "cutlass_mxfp4",
    "MXFP8CutlassFusedMoEMethod": "cutlass_mxfp8",
    "MXFP8CuteDslFusedMoEMethod": "cutedsl_mxfp8",
    "MXFP4WeightTRTLLMGenFusedMoEMethod": "trtllm_gen_mxfp4",
    "W4A16MXFP4TRTLLMGenFusedMoEMethod": "trtllm_gen_mxfp4",
    "W4A8MXFP4FP8TRTLLMGenFusedMoEMethod": "trtllm_gen_w4a8_mxfp4_fp8",
    "W4A8MXFP4MXFP8TRTLLMGenFusedMoEMethod": "trtllm_gen_mxfp4",
    "W4A8MXFP4MXFP8MegaMoEDeepGemmMethod": "megamoe_deepgemm_mxfp4_mxfp8",
    "TritonUnquantizedFusedMoEMethod": "triton_bf16",
    "TritonFP8QDQFusedMoEMethod": "triton_fp8_qdq",
    "TritonMXFP4FusedMoEMethod": "triton_mxfp4_v1",
}
MOE_WEIGHT_LAYOUT_METHODS: tuple[str, ...] = tuple(MOE_METHOD_TO_NICKNAME)

# Canonical MoEImplId -> layout nickname for registered leaves with a static layout.
# Impls that select padded vs unpadded at construction (trtllm.trtllm_gen.fused_moe.nvfp4 ->
# build_trtllm_gen_nvfp4_weight_layout) or apply post-method transposes
# (trtllm.cutedsl.dense_gemm.nvfp4) are intentionally omitted so callers pass explicit parameters.
MOE_IMPL_TO_NICKNAME: dict[str, MoELayoutNickname] = {
    # CUTLASS leaves
    "trtllm.cutlass.grouped_gemm.none": "cutlass_unquantized",
    "trtllm.cutlass.grouped_gemm.fp8": "cutlass_fp8_qdq",
    "trtllm.cutlass.grouped_gemm.w8a16": "cutlass_int8_woq",
    "trtllm.cutlass.grouped_gemm.w4a8_awq": "cutlass_wint4_afp8",
    "trtllm.cutlass.grouped_gemm.w4a16_mxfp4": "cutlass_wfp4_a16",
    "trtllm.cutlass.grouped_gemm.nvfp4": "cutlass_nvfp4",
    "trtllm.cutlass.grouped_gemm.w4a16_nvfp4": "cutlass_w4a16_nvfp4",
    "trtllm.cutlass.grouped_gemm.w4a8_mxfp4_fp8": "cutlass_mxfp4",
    "trtllm.cutlass.grouped_gemm.w4a8_mxfp4_mxfp8": "cutlass_mxfp4",
    "trtllm.cutlass.grouped_gemm.mxfp8": "cutlass_mxfp8",
    "deepgemm.cuda.hopper_grouped_gemm.fp8_block_scales": "deepseek_fp8_block_scales",
    "trtllm.triton.fp8_act_grouped_gemm.fp8_block_scales": "deepseek_fp8_block_scales",
    "trtllm.triton.grouped_gemm.fp8_block_scales": "deepseek_fp8_block_scales",
    # CuTe DSL leaves
    "trtllm.cutedsl.grouped_gemm.none": "cutedsl_bf16",
    CUTEDSL_GROUPED_GEMM_NVFP4_ID: "cutedsl_nvfp4",
    CUTEDSL_FUSED_FC12_NVFP4_ID: "cutedsl_nvfp4_sm107",
    "trtllm.cutedsl.grouped_gemm.nvfp4_plus": "cutedsl_nvfp4_plus",
    "flashinfer.cutedsl.b12x.nvfp4": "cutedsl_nvfp4_b12x",
    "flashinfer.cutedsl.b12x.w4a16_nvfp4": "cutedsl_w4a16_nvfp4_b12x",
    "trtllm.cutedsl.fused_fc12.mxfp8": "cutedsl_mxfp8",
    # TRTLLM-Gen leaves (excluding dynamic padded/base nvfp4)
    "trtllm.trtllm_gen.fused_moe.none": "trtllm_gen_bf16",
    "trtllm.trtllm_gen.fused_moe.fp8_block_scales": "deepseek_fp8_block_scales",
    "trtllm.trtllm_gen.fused_moe.w4a8_nvfp4_fp8": "trtllm_gen_w4a8_nvfp4_fp8",
    "trtllm.trtllm_gen.fused_moe.w4a16_mxfp4": "trtllm_gen_mxfp4",
    "trtllm.trtllm_gen.fused_moe.w4a8_mxfp4_mxfp8": "trtllm_gen_mxfp4",
    "trtllm.trtllm_gen.fused_moe.w4a8_mxfp4_fp8": "trtllm_gen_w4a8_mxfp4_fp8",
    # DeepGEMM leaf
    "deepgemm.cuda.grouped_gemm.fp8_block_scales": "deepgemm_fp8_block_scales",
    # MegaMoE leaves
    "trtllm.cutedsl.mega_moe.nvfp4": "megamoe_cutedsl_nvfp4",
    "deepgemm.cuda.mega_moe.w4a8_mxfp4_mxfp8": "megamoe_deepgemm_mxfp4_mxfp8",
    # Marlin leaves
    "marlin.cuda.fused_moe.nvfp4": "marlin_nvfp4",
    "marlin.cuda.fused_moe.w4a16_nvfp4": "marlin_nvfp4",
}

# The layout nicknames whose recipe reads each option of build_moe_weight_layout.
_NICKNAME_OPTIONS: dict[str, set[MoELayoutNickname]] = {
    "w4a16": {"cutedsl_nvfp4_b12x"},
    "wint4_custom": {"cutlass_wint4_afp8"},
    "fused_gate_up": {
        "deepseek_fp8_block_scales",
        "deepgemm_fp8_block_scales",
    },
    "fp8_qdq_cutlass": {"cutlass_fp8_qdq"},
    "mxfp8_scale_dtype": {"cutlass_mxfp8", "cutedsl_mxfp8"},
    "triton_swizzle": {"triton_mxfp4", "triton_mxfp4_v1"},
    "triton_num_warps": {"triton_mxfp4", "triton_mxfp4_v1"},
}


_NAME_TO_NICKNAME: dict[str, MoELayoutNickname] = {
    **{nickname: nickname for nickname in _NICKNAME_BUILDERS},
    **MOE_METHOD_TO_NICKNAME,
    **MOE_IMPL_TO_NICKNAME,
}
assert len(_NAME_TO_NICKNAME) == (
    len(_NICKNAME_BUILDERS) + len(MOE_METHOD_TO_NICKNAME) + len(MOE_IMPL_TO_NICKNAME)
)


def resolve_moe_layout_nickname(name: str) -> MoELayoutNickname:
    """Resolve a layout nickname, V1 ``FusedMoEMethod`` name, or ``MoEImplId`` to its nickname."""
    try:
        return _NAME_TO_NICKNAME[name]
    except KeyError as exc:
        raise KeyError(f"Unknown MoE weight layout identifier {name!r}") from exc


def build_moe_weight_layout(
    method: str,
    *,
    hidden_size: int = 512,
    inter_part: int | None = None,
    tp_size: int = 1,
    intermediate_size: int | None = None,
    sm: int | None = None,
    is_gated: bool = True,
    with_bias: bool = False,
    num_experts: int = 1,
    w4a16: bool = False,
    wint4_custom: bool = False,
    fused_gate_up: bool = False,
    fp8_qdq_cutlass: bool = True,
    act_dtype: torch.dtype = _BF16,
    mxfp8_scale_dtype: torch.dtype = _U8,
    triton_swizzle: bool = True,
    triton_num_warps: int = 4,
) -> MoEWeightLayout:
    """Build an independent reference for one MoE packing recipe.

    Args:
        method: Canonical ``MoELayoutNickname``, V1 ``FusedMoEMethod`` class name,
            or static ``MoEImplId`` string. The hybrid B12x NVFP4 ID selects
            the decode layout. Use ``cutlass_nvfp4`` for its CUTLASS prefill operands.
        hidden_size: Unpadded hidden dimension.
        inter_part: Unpadded intermediate dimension of a single local TP shard.
            Defaults to intermediate_size // tp_size when a global size is supplied,
            and to 256 otherwise.
        tp_size: Expert tensor parallel size, used for rank-local FC2 bias.
        intermediate_size: Global unpadded intermediate width. Supply it when
            TP shards have a remainder, which cannot be inferred from inter_part.
        sm: GPU SM for format-specific packing. WInt4, WFP4A16 and the V1
            Triton MXFP4 method default to SM90. NVFP4_PLUS and Rubin fused
            FC12 NVFP4 use SM107. Other architecture-dependent recipes,
            including generic triton_mxfp4, default to SM100.
        is_gated: Whether FC1 holds two projections.
        with_bias: Include the kernel's bias packing. For gated TRTLLM-Gen NVFP4,
            ``fc31_alpha`` is the gate bias divisor. Pass ``fc31_up_alpha`` when the
            up projection uses a different dequant scale.
        num_experts: Number of local experts in batched layout transforms.
        w4a16: B12x uses normalized block scales for W4A16.
        wint4_custom: Select W4A8_CUSTOM checkpoint weights and scales.
        fused_gate_up: Describe FC1 scales prepared from a fused DeepSeek gate/up checkpoint.
        fp8_qdq_cutlass: Use the CUTLASS FP8 QDQ slot alignment.
        act_dtype: Activation dtype for BF16/FP16 conversion and requantization.
        mxfp8_scale_dtype: Checkpoint representation of the UE8M0 MXFP8 scale bytes.
        triton_swizzle: Enable the Triton MXFP4 hardware-specific layout.
        triton_num_warps: Select the Hopper Triton MXFP4 scale layout.
    """
    nickname = resolve_moe_layout_nickname(method)
    if tp_size < 1:
        raise ValueError("TP size must be positive")
    if inter_part is None:
        inter_part = 256 if intermediate_size is None else intermediate_size // tp_size
    if hidden_size <= 0 or inter_part <= 0:
        raise ValueError("MoE dimensions must be positive")
    if num_experts < 0 or (
        num_experts == 0 and nickname not in ("megamoe_cutedsl_nvfp4", "trtllm_gen_bf16")
    ):
        raise ValueError("Expected a positive local expert count")
    if intermediate_size is not None and intermediate_size // tp_size != inter_part:
        raise ValueError("inter_part must equal intermediate_size // tp_size")
    if nickname == "cutedsl_nvfp4_sm107":
        if sm not in (None, 107):
            raise ValueError(f"{method} requires SM107, got SM{sm}")
        if not is_gated:
            raise ValueError(f"{method} requires a gated FC1")
        sm = 107
    if method == "flashinfer.cutedsl.b12x.nvfp4" and w4a16:
        raise ValueError(f"{method} uses NVFP4 scales; select the W4A16 implementation instead")
    unread = [
        name
        for name, value, default in (
            ("w4a16", w4a16, False),
            ("wint4_custom", wint4_custom, False),
            ("fused_gate_up", fused_gate_up, False),
            ("fp8_qdq_cutlass", fp8_qdq_cutlass, True),
            ("mxfp8_scale_dtype", mxfp8_scale_dtype, _U8),
            ("triton_swizzle", triton_swizzle, True),
            ("triton_num_warps", triton_num_warps, 4),
        )
        if value != default and nickname not in _NICKNAME_OPTIONS[name]
    ]
    if unread:
        raise ValueError(f"{method} does not read {', '.join(unread)}")
    if triton_num_warps not in (4, 8):
        raise ValueError("Triton MXFP4 scale layout requires four or eight warps")
    return _NICKNAME_BUILDERS[nickname](
        _LayoutParams(
            hidden_size=hidden_size,
            inter_part=inter_part,
            sm=sm,
            is_gated=is_gated,
            with_bias=with_bias,
            num_experts=num_experts,
            w4a16=w4a16,
            wint4_custom=wint4_custom,
            fused_gate_up=fused_gate_up,
            fp8_qdq_cutlass=fp8_qdq_cutlass,
            act_dtype=act_dtype,
            mxfp8_scale_dtype=mxfp8_scale_dtype,
            triton_swizzle=triton_swizzle,
            triton_num_warps=triton_num_warps,
            tp_size=tp_size,
            intermediate_size=intermediate_size,
        )
    )

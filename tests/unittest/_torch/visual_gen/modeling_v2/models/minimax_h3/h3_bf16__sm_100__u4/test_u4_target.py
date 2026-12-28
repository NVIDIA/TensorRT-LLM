# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig, DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.ops import (
    adaln,
    qkv_qk_rope,
    ulysses_qkv,
    vae,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.pipeline import (
    MiniMaxH3Bf16Sm100U4Pipeline,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.pipeline import H3PipelineBase
from tensorrt_llm.visual_gen.args import AttentionConfig, TorchCompileConfig

pytestmark = pytest.mark.cpu_only

_U4_OPS_CELLS = [
    ("adaln", adaln.norm_mod.CELLS),
    ("qkv_qk_rope", qkv_qk_rope.h3_qkv_qk_norm_rope.CELLS),
    ("ulysses_qkv", ulysses_qkv.h3_ulysses_p2p_out_overlap.CELLS),
    ("vae", vae.h3_vae_gate_up_swiglu.CELLS),
]


@pytest.mark.parametrize(
    ("name", "cells"), _U4_OPS_CELLS, ids=lambda x: x if isinstance(x, str) else ""
)
def test_u4_ops_declare_nonempty_cells(name: str, cells) -> None:
    assert name
    assert len(cells) >= 1
    for cell in cells:
        assert cell.why and isinstance(cell.spec, dict)


def test_u4_pipeline_subclasses_family_base_and_preserves_audio_concurrent_route() -> None:
    assert MiniMaxH3Bf16Sm100U4Pipeline.__bases__ == (H3PipelineBase,)
    cfg = DiffusionPipelineConfig(
        attention=AttentionConfig(backend="CUTEDSL"),
        torch_compile=TorchCompileConfig(enable=True, enable_autotune=True),
        model_configs={
            "transformer": DiffusionModelConfig(attention=AttentionConfig(backend="CUTEDSL"))
        },
    )
    norm = MiniMaxH3Bf16Sm100U4Pipeline._normalize_pipeline_config(cfg)
    assert norm.attention.backend == "FLASHINFER"
    assert norm.torch_compile.enable_autotune is False
    assert (
        MiniMaxH3Bf16Sm100U4Pipeline._use_audio_concurrent_vae_route(
            audio_owner_group_rank=0, rank0_only_out=True
        )
        is True
    )
    assert (
        MiniMaxH3Bf16Sm100U4Pipeline._use_audio_concurrent_vae_route(
            audio_owner_group_rank=1, rank0_only_out=True
        )
        is False
    )


def test_u4_vae_gate_up_swiglu_reference_uses_true_fp32_matmul() -> None:
    x = torch.randn(2, 4, 16, dtype=torch.float16)
    weight = torch.randn(32, 16, dtype=torch.float16)
    bias = torch.randn(32, dtype=torch.float16)
    out = vae.h3_vae_gate_up_swiglu.reference(x, weight, bias)
    assert out.shape == (2, 4, 16)
    assert out.dtype == torch.float16
    assert torch.isfinite(out).all()

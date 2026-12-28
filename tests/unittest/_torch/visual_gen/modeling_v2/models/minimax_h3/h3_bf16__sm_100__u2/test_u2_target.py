# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig, DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.ops import (
    adaln,
    dit_attn,
    dit_attn_online_sfu,
    qkv_qk_rope,
    ulysses_qkv,
    vae,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.pipeline import (
    MiniMaxH3Bf16Sm100U2Pipeline,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.pipeline import H3PipelineBase
from tensorrt_llm.visual_gen.args import AttentionConfig, TorchCompileConfig

pytestmark = pytest.mark.cpu_only

_U2_OPS_CELLS = [
    ("adaln", adaln.norm_mod.CELLS),
    ("dit_attn", dit_attn.h3_dit_attn_cute.CELLS),
    ("dit_attn_online_sfu", dit_attn_online_sfu.h3_dit_attn_online_sfu.CELLS),
    ("qkv_qk_rope", qkv_qk_rope.h3_qkv_qk_norm_rope_u2_ce.CELLS),
    ("ulysses_qkv", ulysses_qkv.ulysses_out_all_to_all.CELLS),
    ("vae", vae.h3_vae_rmsnorm.CELLS),
]


@pytest.mark.parametrize(
    ("name", "cells"), _U2_OPS_CELLS, ids=lambda x: x if isinstance(x, str) else ""
)
def test_u2_ops_declare_nonempty_cells(name: str, cells) -> None:
    assert name
    assert len(cells) >= 1
    for cell in cells:
        assert cell.why and isinstance(cell.spec, dict)


def test_u2_pipeline_subclasses_family_base_and_normalizes_config() -> None:
    assert MiniMaxH3Bf16Sm100U2Pipeline.__bases__ == (H3PipelineBase,)
    cfg = DiffusionPipelineConfig(
        attention=AttentionConfig(backend="CUTEDSL"),
        torch_compile=TorchCompileConfig(enable=True, enable_autotune=True),
        model_configs={
            "transformer": DiffusionModelConfig(attention=AttentionConfig(backend="CUTEDSL"))
        },
    )
    norm = MiniMaxH3Bf16Sm100U2Pipeline._normalize_pipeline_config(cfg)
    assert norm.attention.backend == "FA4"
    assert norm.torch_compile.enable_autotune is False
    assert cfg.attention.backend == "CUTEDSL"


def test_u2_adaln_cpu_reference_and_is_valid() -> None:
    x = torch.randn(1, 8, 12, dtype=torch.bfloat16)
    w = torch.ones(12, dtype=torch.bfloat16)
    mod = torch.zeros(2, 6 * 12, dtype=torch.bfloat16)
    idx = torch.zeros(8, dtype=torch.long)
    adaln.norm_mod.is_valid(x, w, mod, idx, 1e-6, 1, 0, out_dtype=torch.bfloat16)
    out = adaln.norm_mod.reference(x, w, mod, idx, 1e-6, 1, 0)
    assert out.shape == x.shape and torch.isfinite(out).all()

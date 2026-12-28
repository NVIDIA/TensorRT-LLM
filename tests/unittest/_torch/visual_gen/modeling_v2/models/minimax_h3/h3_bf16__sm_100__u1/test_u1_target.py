# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig, DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u1.ops import (
    dit_attn_cute,
    qkv_qk_rope,
    vae,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u1.pipeline import (
    MiniMaxH3Bf16Sm100U1Pipeline,
    _validate_step_check_flags,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.packing import (
    build_t2va_timestep_plan_specs,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.pipeline import H3PipelineBase
from tensorrt_llm.visual_gen.args import AttentionConfig, TorchCompileConfig

pytestmark = pytest.mark.cpu_only

_U1_OPS_CELLS = [
    ("dit_attn_cute", dit_attn_cute.h3_dit_attn_cute.CELLS),
    ("qkv_qk_rope", qkv_qk_rope.h3_qkv_qk_norm_rope.CELLS),
    ("vae", vae.h3_vae_qkv_qk_rope.CELLS),
]


@pytest.mark.parametrize(
    ("name", "cells"), _U1_OPS_CELLS, ids=lambda x: x if isinstance(x, str) else ""
)
def test_u1_ops_declare_nonempty_cells(name: str, cells) -> None:
    assert name
    assert len(cells) >= 1
    for cell in cells:
        assert cell.why and isinstance(cell.spec, dict)


def test_u1_pipeline_subclasses_family_base_directly() -> None:
    assert MiniMaxH3Bf16Sm100U1Pipeline.__bases__ == (H3PipelineBase,)
    cfg = DiffusionPipelineConfig(
        attention=AttentionConfig(backend="CUTEDSL"),
        torch_compile=TorchCompileConfig(enable=True, enable_autotune=True),
        model_configs={
            "transformer": DiffusionModelConfig(attention=AttentionConfig(backend="CUTEDSL"))
        },
    )
    norm = MiniMaxH3Bf16Sm100U1Pipeline._normalize_pipeline_config(cfg)
    assert norm.attention.backend == "VANILLA"
    assert norm.torch_compile.enable_autotune is False
    assert cfg.attention.backend == "CUTEDSL"


def test_u1_t2va_timestep_plan_specs_and_step_check_flags() -> None:
    specs = build_t2va_timestep_plan_specs(
        [1.0, 0.5], [1.0, 0.25], has_default_rows=True, has_audio_rows=True
    )
    assert specs is not None and len(specs) == 2
    assert specs[0] == ([1.0], 0, 0)
    assert specs[1] == ([0.25, 0.5], 1, 0)

    # Zero-velocity flag must raise
    with pytest.raises(RuntimeError, match="all zeros"):
        _validate_step_check_flags([[0, 2]], [0])

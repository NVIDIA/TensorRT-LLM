# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json

import pytest
import torch

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig, DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.ops import (
    adaln,
    dit_attn_cute,
    qkv_qk_rope,
    ulysses_qkv,
    vae,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.ops.target_policy import (
    DEFAULT_TARGET_POLICY,
    get_target_policy,
    target_policy_context,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.pipeline import (
    H3Bf16Sm100U8Pipeline,
    matches_u8_config,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.policy import (
    TARGET_POLICY,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.pipeline import H3PipelineBase
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.visual_gen.args import (
    AttentionConfig,
    CudaGraphConfig,
    ParallelConfig,
    TorchCompileConfig,
)

pytestmark = pytest.mark.cpu_only

_U8_OPS_CELLS = [
    ("adaln", adaln.gate_res_norm_mod_final.CELLS),
    ("dit_attn_cute", dit_attn_cute.h3_dit_attn_cute.CELLS),
    ("qkv_qk_rope", qkv_qk_rope.h3_qkv_qk_norm_rope.CELLS),
    ("ulysses_qkv", ulysses_qkv.ulysses_qkv_all_to_all.CELLS),
    ("vae", vae.h3_vae_attention.CELLS),
]


@pytest.mark.parametrize(
    ("name", "cells"), _U8_OPS_CELLS, ids=lambda x: x if isinstance(x, str) else ""
)
def test_u8_ops_declare_nonempty_cells(name: str, cells) -> None:
    assert name
    assert len(cells) >= 1
    for cell in cells:
        assert cell.why and isinstance(cell.spec, dict)


def test_u8_pipeline_subclasses_family_base_and_matches_real_pydantic_config() -> None:
    assert H3Bf16Sm100U8Pipeline.__bases__ == (H3PipelineBase,)
    cfg = DiffusionPipelineConfig(
        device="cuda",
        attention=AttentionConfig(backend="CUTEDSL"),
        cuda_graph=CudaGraphConfig(enable=False),
        torch_compile=TorchCompileConfig(enable=True, enable_autotune=True),
        parallel=ParallelConfig(
            ulysses_size=8,
            parallel_vae_size=8,
            parallel_vae_split_dim="width",
            text_encoder_tp_size=4,
        ),
        mapping=Mapping(world_size=8, tp_size=1, cp_size=8, rank=0),
        model_configs={
            "transformer": DiffusionModelConfig(
                torch_dtype=torch.bfloat16,
                attention=AttentionConfig(backend="CUTEDSL"),
            )
        },
    )
    assert matches_u8_config(cfg) is True

    bad_split = cfg.model_copy(
        update={
            "parallel": ParallelConfig(
                ulysses_size=8,
                parallel_vae_size=8,
                parallel_vae_split_dim="height",
                text_encoder_tp_size=4,
            )
        }
    )
    assert matches_u8_config(bad_split) is False

    norm = H3Bf16Sm100U8Pipeline._normalize_pipeline_config(cfg)
    assert norm.attention.backend == "FLASHINFER"
    assert norm.torch_compile.enable_autotune is False


def test_u8_target_policy_isolation_and_v9_lut() -> None:
    assert get_target_policy() == DEFAULT_TARGET_POLICY
    with target_policy_context(TARGET_POLICY):
        assert get_target_policy() == TARGET_POLICY
    assert get_target_policy() == DEFAULT_TARGET_POLICY

    assert TARGET_POLICY.seg1_lut_v9_path is not None and TARGET_POLICY.seg1_lut_v9_path.is_file()
    lut = json.loads(TARGET_POLICY.seg1_lut_v9_path.read_text())
    assert lut


def test_u8_te_cpp_runner_accepts_encoder_without_p2p_ar() -> None:
    from types import SimpleNamespace

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8._te_cpp_ext import (
        ConsolidatedTextEncoderRunner,
    )

    fake_layer = SimpleNamespace(
        n_q=32,
        n_kv=8,
        dim=128,
        rotary_dim=128,
        eps=1e-6,
        theta=1e6,
        rope_factor=1.0,
        rope_low=1.0,
        rope_high=4.0,
        rope_attention_factor=1.0,
        ff_slice=slice(0, 3072),
        _fp32_tp_partials=True,
        _attn_replicated=True,
    )
    fake_encoder = SimpleNamespace(
        layers=[fake_layer],
        embedding=SimpleNamespace(device=torch.device("cuda", 0)),
        hidden_size=4096,
        mapping=SimpleNamespace(tp_size=1),
        reduce=None,
    )
    with pytest.raises(RuntimeError, match="fp32_partials requires tp_size > 1"):
        ConsolidatedTextEncoderRunner(fake_encoder)

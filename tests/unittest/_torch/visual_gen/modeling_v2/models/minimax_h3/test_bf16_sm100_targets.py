# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3 import pipeline_registry as reg
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u1.pipeline import (
    MiniMaxH3Bf16Sm100U1Pipeline,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.pipeline import (
    MiniMaxH3Bf16Sm100U2Pipeline,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.pipeline import (
    MiniMaxH3Bf16Sm100U4Pipeline,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.pipeline import (
    H3Bf16Sm100U8Pipeline,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_pipeline.pipeline import (
    MiniMaxH3Pipeline,
)
from tensorrt_llm.visual_gen.args import AttentionConfig, TorchCompileConfig

pytestmark = pytest.mark.cpu_only


def _make_config(
    *,
    world_size: int = 1,
    ulysses_size: int = 1,
    parallel_vae_size: int = 1,
    text_encoder_tp_size: int = 1,
    backend: str = "CUTEDSL",
    cuda_graph: bool = False,
    torch_compile: bool = True,
    enable_autotune: bool = True,
    dtype: torch.dtype = torch.bfloat16,
    quant_algo: object = None,
    workflow: str = "fl2va",
    device: str = "cuda",
):
    attn = AttentionConfig(backend=backend)
    tc = TorchCompileConfig(enable=torch_compile, enable_autotune=enable_autotune)
    vgm = SimpleNamespace(
        world_size=world_size,
        ulysses_size=ulysses_size,
        tp_size=1,
        cfg_size=1,
        cp_size=1,
        ring_size=1,
        attn2d_row_size=1,
        attn2d_col_size=1,
    )
    parallel = SimpleNamespace(
        ulysses_size=ulysses_size,
        parallel_vae_size=parallel_vae_size,
        parallel_vae_split_dim="width",
        text_encoder_tp_size=text_encoder_tp_size,
        tp_size=1,
        cfg_size=1,
        cp_size=1,
        ring_size=1,
        async_ulysses=False,
        attn2d_size=(1, 1),
        tp_layout=None,
        token_sharded_tp=False,
    )
    qcfg = SimpleNamespace(quant_algo=quant_algo) if quant_algo is not None else None
    return SimpleNamespace(
        device=device,
        torch_dtype=dtype,
        attention=attn,
        cuda_graph=SimpleNamespace(enable=cuda_graph),
        torch_compile=tc,
        parallel=parallel,
        visual_gen_mapping=vgm,
        mapping=SimpleNamespace(world_size=world_size, tp_size=1),
        quant_config=qcfg,
        quant_config_dict=None,
        vae_conv_quant_config=None,
        vae_conv_dynamic_weight_quant=False,
        vae_conv_dynamic_activation_quant=False,
        dynamic_weight_quant=False,
        force_dynamic_quantization=False,
        runtime_lora=None,
        cache=None,
        cpu_offload_config=SimpleNamespace(enable=False),
        cpu_offload=False,
        extra_attrs={"workflow": workflow},
        model_configs={},
        primary_model_config=SimpleNamespace(
            torch_dtype=dtype,
            attention=attn,
            quant_config=qcfg,
            quant_config_dict=None,
            cache=None,
            dynamic_weight_quant=False,
            force_dynamic_quantization=False,
        ),
    )


@pytest.mark.parametrize(
    ("world", "pvae", "te_tp", "expected_cls"),
    [
        (1, 1, 1, MiniMaxH3Bf16Sm100U1Pipeline),
        (2, 2, 1, MiniMaxH3Bf16Sm100U2Pipeline),
        (4, 4, 1, MiniMaxH3Bf16Sm100U4Pipeline),
    ],
)
def test_route_selects_bf16_sm100_cutedsl_targets(world, pvae, te_tp, expected_cls) -> None:
    cfg = _make_config(
        world_size=world,
        ulysses_size=world,
        parallel_vae_size=pvae,
        text_encoder_tp_size=te_tp,
        backend="CUTEDSL",
        enable_autotune=True,
    )
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(reg, "IS_CUTLASS_DSL_AVAILABLE", True),
        patch.object(reg, "get_sm_version", return_value=100),
    ):
        assert reg.route(cfg, checkpoint_dir=None) is expected_cls


def test_route_selects_u8_on_unanimous_sm100_cutedsl() -> None:
    cfg = _make_config(
        world_size=8,
        ulysses_size=8,
        parallel_vae_size=8,
        text_encoder_tp_size=4,
        backend="CUTEDSL",
        enable_autotune=True,
    )
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(reg, "IS_CUTLASS_DSL_AVAILABLE", True),
        patch.object(reg, "get_sm_version", return_value=100),
        patch.object(reg, "matches_h3_bf16_sm100_u8", return_value=True),
    ):
        assert reg.route(cfg, checkpoint_dir=None) is H3Bf16Sm100U8Pipeline


@pytest.mark.parametrize(
    "overrides",
    [
        {"backend": "VANILLA"},
        {"backend": "FA4"},
        {"backend": "FLASHINFER"},
        {"cuda_graph": True},
        {"torch_compile": False},
        {"dtype": torch.float16},
        {"quant_algo": "FP8"},
        {"workflow": "ref2va"},
        {"device": "cpu"},
    ],
)
def test_route_falls_back_to_default_for_non_target_configs(overrides) -> None:
    for world, pvae in ((1, 1), (2, 2), (4, 4)):
        cfg = _make_config(
            world_size=world,
            ulysses_size=world,
            parallel_vae_size=pvae,
            **overrides,
        )
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(reg, "IS_CUTLASS_DSL_AVAILABLE", True),
            patch.object(reg, "get_sm_version", return_value=100),
            patch.object(reg, "matches_h3_bf16_sm100_u8", return_value=False),
        ):
            assert reg.route(cfg, checkpoint_dir=None) is MiniMaxH3Pipeline


def test_normalize_pipeline_config_preserves_caller_config() -> None:
    from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig

    for cls, expected_internal in (
        (MiniMaxH3Bf16Sm100U1Pipeline, "VANILLA"),
        (MiniMaxH3Bf16Sm100U2Pipeline, "FA4"),
        (MiniMaxH3Bf16Sm100U4Pipeline, "FLASHINFER"),
        (H3Bf16Sm100U8Pipeline, "FLASHINFER"),
    ):
        cfg = _make_config(backend="CUTEDSL", enable_autotune=True)
        cfg.model_configs = {
            "transformer": DiffusionModelConfig(attention=AttentionConfig(backend="CUTEDSL")),
        }
        norm = cls._normalize_pipeline_config(cfg)
        assert cfg.attention.backend == "CUTEDSL"
        assert cfg.model_configs["transformer"].attention.backend == "CUTEDSL"
        assert cfg.torch_compile.enable_autotune is True
        assert norm.attention.backend == expected_internal
        assert norm.model_configs["transformer"].attention.backend == expected_internal
        assert norm.torch_compile.enable_autotune is False

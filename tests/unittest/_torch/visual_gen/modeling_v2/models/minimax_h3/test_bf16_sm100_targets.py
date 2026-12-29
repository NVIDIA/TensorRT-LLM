# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig, DiffusionPipelineConfig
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
    matches_u8_config,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_pipeline.pipeline import (
    MiniMaxH3Pipeline,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.packing import (
    MINIMAX_H3_TEXT_TAG,
    adaln_schedule_key_from_cpu_tensors,
    build_packed_sequence,
    build_packed_sequence_cached,
    build_row_timestep_plan_batched,
    build_row_timestep_plan_from_schedule,
    build_row_timestep_plan_on_device,
    build_row_timestep_plan_u1,
    build_row_timestep_plan_with_schedule_key,
    build_row_timesteps,
    build_schedule_unique_timesteps,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.visual_gen.args import (
    AttentionConfig,
    CudaGraphConfig,
    ParallelConfig,
    TorchCompileConfig,
)

pytestmark = pytest.mark.cpu_only


def _make_config(
    *,
    world_size: int = 1,
    ulysses_size: int = 1,
    parallel_vae_size: int = 1,
    parallel_vae_split_dim: str = "width",
    text_encoder_tp_size: int = 1,
    backend: str = "CUTEDSL",
    cuda_graph: bool = False,
    torch_compile: bool = True,
    enable_autotune: bool = True,
    enable_fullgraph: bool = False,
    ulysses_head_plan: str | None = None,
    ulysses_peer_write: bool | None = None,
    dtype: torch.dtype = torch.bfloat16,
    quant_algo: QuantAlgo | None = None,
    workflow: str = "fl2va",
    device: str = "cuda",
) -> DiffusionPipelineConfig:
    attn = AttentionConfig(backend=backend)
    qcfg = QuantConfig(quant_algo=quant_algo)
    extra_attrs: dict[str, object] = {"workflow": workflow}
    if ulysses_peer_write is not None:
        extra_attrs["ulysses_peer_write"] = ulysses_peer_write
    return DiffusionPipelineConfig(
        device=device,
        attention=attn,
        cuda_graph=CudaGraphConfig(enable=cuda_graph),
        torch_compile=TorchCompileConfig(
            enable=torch_compile,
            enable_autotune=enable_autotune,
            enable_fullgraph=enable_fullgraph,
        ),
        parallel=ParallelConfig(
            ulysses_size=ulysses_size,
            ulysses_head_plan=ulysses_head_plan,
            parallel_vae_size=parallel_vae_size,
            parallel_vae_split_dim=parallel_vae_split_dim,
            text_encoder_tp_size=text_encoder_tp_size,
        ),
        mapping=Mapping(world_size=world_size, tp_size=1, cp_size=world_size, rank=0),
        quant_config=qcfg,
        extra_attrs=extra_attrs,
        model_configs={
            "transformer": DiffusionModelConfig(
                pretrained_config=SimpleNamespace(torch_dtype=dtype),
                attention=attn,
                quant_config=qcfg,
            ),
        },
    )


@pytest.mark.parametrize(
    ("world", "pvae", "te_tp", "expected_cls"),
    [
        (1, 1, 1, MiniMaxH3Bf16Sm100U1Pipeline),
        (2, 2, 1, MiniMaxH3Bf16Sm100U2Pipeline),
        (4, 4, 1, MiniMaxH3Bf16Sm100U4Pipeline),
        (8, 8, 4, H3Bf16Sm100U8Pipeline),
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
    assert matches_u8_config(cfg) is True
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(reg, "IS_CUTLASS_DSL_AVAILABLE", True),
        patch.object(reg, "get_sm_version", return_value=100),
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
        {"quant_algo": QuantAlgo.FP8},
        {"workflow": "ref2va"},
        {"ulysses_peer_write": False},
        {"enable_fullgraph": True},
        {"device": "cpu"},
    ],
)
def test_route_falls_back_to_default_for_non_target_configs(overrides) -> None:
    for world, pvae, te_tp in ((1, 1, 1), (2, 2, 1), (4, 4, 1), (8, 8, 4)):
        cfg = _make_config(
            world_size=world,
            ulysses_size=world,
            parallel_vae_size=pvae,
            text_encoder_tp_size=te_tp,
            **overrides,
        )
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(reg, "IS_CUTLASS_DSL_AVAILABLE", True),
            patch.object(reg, "get_sm_version", return_value=100),
        ):
            assert reg.route(cfg, checkpoint_dir=None) is MiniMaxH3Pipeline


@pytest.mark.parametrize(("world", "pvae"), [(2, 2), (4, 4)])
def test_route_rejects_height_parallel_vae_split(world: int, pvae: int) -> None:
    cfg = _make_config(
        world_size=world,
        ulysses_size=world,
        parallel_vae_size=pvae,
        parallel_vae_split_dim="height",
    )
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(reg, "IS_CUTLASS_DSL_AVAILABLE", True),
        patch.object(reg, "get_sm_version", return_value=100),
    ):
        assert reg.route(cfg, checkpoint_dir=None) is MiniMaxH3Pipeline


def test_normalize_pipeline_config_preserves_caller_config() -> None:
    for cls, expected_internal in (
        (MiniMaxH3Bf16Sm100U1Pipeline, "VANILLA"),
        (MiniMaxH3Bf16Sm100U2Pipeline, "FA4"),
        (MiniMaxH3Bf16Sm100U4Pipeline, "FLASHINFER"),
        (H3Bf16Sm100U8Pipeline, "FLASHINFER"),
    ):
        cfg = _make_config(backend="CUTEDSL", enable_autotune=True)
        norm = cls._normalize_pipeline_config(cfg)
        assert cfg.attention.backend == "CUTEDSL"
        assert cfg.model_configs["transformer"].attention.backend == "CUTEDSL"
        assert cfg.torch_compile.enable_autotune is True
        assert norm.attention.backend == expected_internal
        assert norm.model_configs["transformer"].attention.backend == expected_internal
        assert norm.torch_compile.enable_autotune is False


def test_family_fast_packing_helpers_match_stock_bit_for_bit() -> None:
    text_tags = torch.full((12,), MINIMAX_H3_TEXT_TAG, dtype=torch.long)
    stock_layout = build_packed_sequence(
        text_tags,
        num_latent_frames=4,
        latent_height=8,
        latent_width=12,
        num_audio_latents=6,
        patch_size=(1, 2, 2),
        keyframe_anchors=("first",),
    )
    cached_layout = build_packed_sequence_cached(
        text_tags,
        num_latent_frames=4,
        latent_height=8,
        latent_width=12,
        num_audio_latents=6,
        patch_size=(1, 2, 2),
        keyframe_anchors=("first",),
    )
    assert torch.equal(stock_layout.position_ids, cached_layout.position_ids)
    assert torch.equal(stock_layout.token_tags, cached_layout.token_tags)
    assert torch.equal(stock_layout.video_indices, cached_layout.video_indices)
    assert torch.equal(stock_layout.audio_indices, cached_layout.audio_indices)

    t2va_layout = build_packed_sequence(
        text_tags,
        num_latent_frames=4,
        latent_height=8,
        latent_width=12,
        num_audio_latents=6,
        patch_size=(1, 2, 2),
    )
    v_ts = [1.0, 0.75, 0.25]
    a_ts = [1.0, 0.5, 0.1]
    cv_ts = [max(0.05, v) for v in v_ts]
    ca_ts = [1.0, 1.0, 1.0]
    ref = [build_row_timesteps(t2va_layout, v, a, cv, 1.0) for v, a, cv in zip(v_ts, a_ts, cv_ts)]

    u1_plan = build_row_timestep_plan_u1(t2va_layout, v_ts, a_ts, cv_ts, ca_ts)
    u2_plan, _, _, _, _ = build_row_timestep_plan_batched(
        t2va_layout, torch.tensor(v_ts), torch.tensor(a_ts), cv_ts, 1.0
    )
    sched = build_schedule_unique_timesteps(torch.tensor(v_ts), torch.tensor(a_ts), cv_ts, 1.0)
    u2_sched = build_row_timestep_plan_from_schedule(t2va_layout, sched)
    assert u2_sched is not None
    u4_plan, _ = build_row_timestep_plan_on_device(
        t2va_layout, v_ts, a_ts, condition_video_noise_aug=0.05, device="cpu"
    )
    u8_plan, _, u8_key = build_row_timestep_plan_with_schedule_key(
        t2va_layout, v_ts, a_ts, condition_video_noise_aug=0.05, device="cpu"
    )
    assert u8_key == adaln_schedule_key_from_cpu_tensors([u for u, _ in ref])
    for cand in (u1_plan, u2_plan, u2_sched[0], u4_plan, u8_plan):
        assert len(cand) == len(ref)
        for (cu, ci), (ru, ri) in zip(cand, ref, strict=True):
            assert torch.equal(cu, ru)
            assert torch.equal(ci, ri)


@pytest.mark.parametrize(("world", "pvae", "te_tp"), [(2, 2, 1), (4, 4, 1), (8, 8, 4)])
def test_route_rejects_ulysses_head_plan_and_disabled_peer_write(
    world: int, pvae: int, te_tp: int
) -> None:
    for overrides in ({"ulysses_head_plan": "whole"}, {"ulysses_peer_write": False}):
        cfg = _make_config(
            world_size=world,
            ulysses_size=world,
            parallel_vae_size=pvae,
            text_encoder_tp_size=te_tp,
            **overrides,
        )
        if world == 8:
            assert matches_u8_config(cfg) is False
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(reg, "IS_CUTLASS_DSL_AVAILABLE", True),
            patch.object(reg, "get_sm_version", return_value=100),
        ):
            assert reg.route(cfg, checkpoint_dir=None) is MiniMaxH3Pipeline


@pytest.mark.parametrize(
    "overrides",
    [
        {"enable_fullgraph": True},
        {"workflow": "ref2va"},
        {"ulysses_head_plan": "whole"},
        {"ulysses_peer_write": False},
    ],
)
def test_matches_u8_config_mirrors_router_guards(overrides) -> None:
    cfg = _make_config(
        world_size=8,
        ulysses_size=8,
        parallel_vae_size=8,
        text_encoder_tp_size=4,
        **overrides,
    )
    assert matches_u8_config(cfg) is False


def test_matches_u8_config_rejects_token_sharded_tp_layout() -> None:
    cfg = _make_config(
        world_size=8,
        ulysses_size=8,
        parallel_vae_size=8,
        text_encoder_tp_size=4,
    )
    object.__setattr__(cfg.parallel, "tp_layout", "token_sharded")
    assert matches_u8_config(cfg) is False


@pytest.mark.parametrize(("world", "pvae", "te_tp"), [(1, 1, 1), (2, 2, 1), (4, 4, 1), (8, 8, 4)])
def test_route_rejects_sm103_for_all_sm100_targets(world: int, pvae: int, te_tp: int) -> None:
    cfg = _make_config(
        world_size=world,
        ulysses_size=world,
        parallel_vae_size=pvae,
        text_encoder_tp_size=te_tp,
    )
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(reg, "IS_CUTLASS_DSL_AVAILABLE", True),
        patch.object(reg, "get_sm_version", return_value=103),
    ):
        assert reg.route(cfg, checkpoint_dir=None) is MiniMaxH3Pipeline

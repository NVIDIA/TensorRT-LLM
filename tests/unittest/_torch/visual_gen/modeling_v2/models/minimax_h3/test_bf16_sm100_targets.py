# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import weakref
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig, DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3 import pipeline_registry as reg
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u1.pipeline import (
    MiniMaxH3Bf16Sm100U1Pipeline,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2 import (
    pipeline as u2_pipe_mod,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.pipeline import (
    MiniMaxH3Bf16Sm100U2Pipeline,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4 import (
    pipeline as u4_pipe_mod,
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
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops import (
    text_attention as text_attn_mod,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.packing import (
    MINIMAX_H3_TEXT_TAG,
    build_packed_sequence,
    build_packed_sequence_cached,
    build_row_timestep_plan_batched,
    build_row_timestep_plan_from_schedule,
    build_row_timestep_plan_on_device,
    build_row_timestep_plan_u1,
    build_row_timesteps,
    build_schedule_unique_timesteps,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.pipeline import H3PipelineBase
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


@pytest.mark.parametrize(("world", "pvae"), [(2, 2), (4, 4), (8, 8)])
def test_route_rejects_height_parallel_vae_split(world: int, pvae: int) -> None:
    cfg = _make_config(
        world_size=world,
        ulysses_size=world,
        parallel_vae_size=pvae,
        parallel_vae_split_dim="height",
        text_encoder_tp_size=4 if world == 8 else 1,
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
    dev_plan, _ = build_row_timestep_plan_on_device(
        t2va_layout, v_ts, a_ts, condition_video_noise_aug=0.05, device="cpu"
    )
    for cand in (u1_plan, u2_plan, u2_sched[0], dev_plan):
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
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(reg, "IS_CUTLASS_DSL_AVAILABLE", True),
            patch.object(reg, "get_sm_version", return_value=100),
        ):
            assert reg.route(cfg, checkpoint_dir=None) is MiniMaxH3Pipeline


def test_route_rejects_token_sharded_tp_layout_for_u8() -> None:
    cfg = _make_config(
        world_size=8,
        ulysses_size=8,
        parallel_vae_size=8,
        text_encoder_tp_size=4,
    )
    object.__setattr__(cfg.parallel, "tp_layout", "token_sharded")
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(reg, "IS_CUTLASS_DSL_AVAILABLE", True),
        patch.object(reg, "get_sm_version", return_value=100),
    ):
        assert reg.route(cfg, checkpoint_dir=None) is MiniMaxH3Pipeline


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


@pytest.mark.parametrize(
    "pipe_cls",
    [MiniMaxH3Bf16Sm100U4Pipeline, H3Bf16Sm100U8Pipeline],
)
def test_u4_and_u8_validate_output_type_contract(pipe_cls) -> None:
    pipe = pipe_cls.__new__(pipe_cls)
    with pytest.raises(ValueError, match="output_type must be 'pt' or 'latent'"):
        pipe._forward(
            prompt="p",
            seed=0,
            height=64,
            width=64,
            num_frames=1,
            frame_rate=24.0,
            num_inference_steps=1,
            output_type="invalid",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("pipe_cls", "pipe_mod"),
    [
        (MiniMaxH3Bf16Sm100U2Pipeline, u2_pipe_mod),
        (MiniMaxH3Bf16Sm100U4Pipeline, u4_pipe_mod),
    ],
)
def test_u2_and_u4_load_text_encoder_checks_fa2_availability(pipe_cls, pipe_mod) -> None:
    text_attn_mod.text_causal_attention_available.cache_clear()
    try:
        with patch.object(text_attn_mod, "_resolve_flash_attn", return_value=(None, None)):
            assert text_attn_mod.text_causal_attention_available() is False
    finally:
        text_attn_mod.text_causal_attention_available.cache_clear()

    hf_sentinel = object()
    fused_sentinel = object()
    world = 2 if pipe_cls is MiniMaxH3Bf16Sm100U2Pipeline else 4
    cfg = _make_config(world_size=world, ulysses_size=world, parallel_vae_size=world)

    def _make_pipe():
        p = pipe_cls.__new__(pipe_cls)
        p.model_config = cfg
        p.pipeline_config = cfg
        p.text_encoder_tp_size = 1
        p._text_encoder_is_fused = False
        p.workflow = "t2va"
        if pipe_cls is MiniMaxH3Bf16Sm100U2Pipeline:
            p._is_sm100_target = True
        return p

    # When FA2 is unavailable, _load_text_encoder takes the HF loader with _text_encoder_is_fused=False.
    pipe_no_fa2 = _make_pipe()
    with (
        patch.object(pipe_mod, "text_causal_attention_available", return_value=False),
        patch.object(H3PipelineBase, "_load_text_encoder", return_value=hf_sentinel) as mock_hf,
        patch.object(
            pipe_cls, "_load_tensor_parallel_text_encoder", return_value=fused_sentinel
        ) as mock_fused,
        patch.object(u4_pipe_mod.AutoConfig, "from_pretrained", side_effect=OSError("no ckpt")),
    ):
        loaded = pipe_no_fa2._load_text_encoder("/tmp/ckpt", torch.device("cuda", 0), set())
    assert loaded is hf_sentinel
    assert pipe_no_fa2._text_encoder_is_fused is False
    mock_hf.assert_called_once()
    mock_fused.assert_not_called()

    # Control: when FA2 is available, the fused encoder loads with _text_encoder_is_fused=True.
    pipe_fa2 = _make_pipe()
    with (
        patch.object(pipe_mod, "text_causal_attention_available", return_value=True),
        patch.object(H3PipelineBase, "_load_text_encoder", return_value=hf_sentinel) as mock_hf,
        patch.object(
            pipe_cls, "_load_tensor_parallel_text_encoder", return_value=fused_sentinel
        ) as mock_fused,
        patch.object(u4_pipe_mod.AutoConfig, "from_pretrained", side_effect=OSError("no ckpt")),
    ):
        loaded = pipe_fa2._load_text_encoder("/tmp/ckpt", torch.device("cuda", 0), set())
    assert loaded is fused_sentinel
    assert pipe_fa2._text_encoder_is_fused is True
    mock_fused.assert_called_once()
    mock_hf.assert_not_called()


@pytest.mark.parametrize(
    ("pipe_cls", "pipe_mod"),
    [
        (MiniMaxH3Bf16Sm100U2Pipeline, u2_pipe_mod),
        (MiniMaxH3Bf16Sm100U4Pipeline, u4_pipe_mod),
    ],
)
def test_u2_and_u4_vision_fallback_rolls_back_on_encode_failure(pipe_cls, pipe_mod) -> None:
    class _FakeEncoder:
        def __init__(self) -> None:
            self.devices: list[object] = []

        def to(self, dev: object) -> _FakeEncoder:
            self.devices.append(dev)
            return self

    import traceback

    cand_refs: list[weakref.ref[_FakeEncoder]] = []
    cand_dead_at_restore: list[bool] = []

    class _TrackedOldEncoder(_FakeEncoder):
        def to(self, dev: object) -> _TrackedOldEncoder:
            super().to(dev)
            if dev == torch.device("cpu") and cand_refs:
                cand_dead_at_restore.append(cand_refs[-1]() is None)
            return self

    old_enc = _TrackedOldEncoder()

    def _load_candidate(*_args, **_kwargs) -> _FakeEncoder:
        cand = _FakeEncoder()
        cand_refs.append(weakref.ref(cand))
        return cand

    def _fail_encode(*_args, **_kwargs):
        raise RuntimeError("vision boom")

    pipe = pipe_cls.__new__(pipe_cls)
    pipe._device = torch.device("cpu")
    pipe.pipeline_config = SimpleNamespace(torch_dtype=torch.bfloat16)
    pipe.text_encoder_tp_size = 1
    pipe.processor = object()
    pipe.text_encoder = old_enc
    pipe._text_encoder_is_fused = True
    pipe._text_encoder_checkpoint_dir = "/tmp/ckpt"
    pipe.offloader = SimpleNamespace(
        requested_components=lambda: set(),
        release_call_traceback=lambda err: traceback.clear_frames(err.__traceback__),
    )

    with (
        patch.object(H3PipelineBase, "_load_text_encoder", new=_load_candidate),
        patch.object(pipe_mod, "encode_text_tokens", new=_fail_encode),
    ):
        with pytest.raises(RuntimeError, match="vision boom"):
            pipe._encode_text_tokens([1, 2], {"pixel_values": torch.zeros(1)})

    assert len(cand_refs) == 1 and cand_refs[0]() is None
    assert cand_dead_at_restore == [True]
    assert pipe.text_encoder is old_enc
    assert pipe._text_encoder_is_fused is True
    assert old_enc.devices == ["cpu", torch.device("cpu")]

    # Failed HF load also restores the fused encoder.
    old_enc.devices.clear()
    with patch.object(H3PipelineBase, "_load_text_encoder", side_effect=RuntimeError("load oom")):
        with pytest.raises(RuntimeError, match="load oom"):
            pipe._encode_text_tokens([1, 2], {"pixel_values": torch.zeros(1)})
    assert pipe.text_encoder is old_enc
    assert pipe._text_encoder_is_fused is True
    assert old_enc.devices == ["cpu", torch.device("cpu")]

    # Successful swap installs the HF candidate and clears _text_encoder_is_fused.
    ok_cand = _FakeEncoder()
    sentinel_embeds = torch.zeros((1, 2, 4), dtype=torch.bfloat16)
    with (
        patch.object(H3PipelineBase, "_load_text_encoder", return_value=ok_cand),
        patch.object(pipe_mod, "encode_text_tokens", return_value=sentinel_embeds),
    ):
        got = pipe._encode_text_tokens([1, 2], {"pixel_values": torch.zeros(1)})
    assert got is sentinel_embeds
    assert pipe.text_encoder is ok_cand
    assert pipe._text_encoder_is_fused is False

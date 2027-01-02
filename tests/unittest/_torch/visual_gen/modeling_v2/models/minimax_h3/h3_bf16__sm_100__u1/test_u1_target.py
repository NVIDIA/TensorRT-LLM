# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import weakref
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig, DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u1 import (
    pipeline as u1_pipe_mod,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u1.pipeline import (
    MiniMaxH3Bf16Sm100U1Pipeline,
    _validate_step_check_flags,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u1.runtime_state import (
    U1RuntimeState,
    get_u1_runtime_state,
    u1_runtime_state_context,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.packing import (
    build_t2va_timestep_plan_specs,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.pipeline import H3PipelineBase
from tensorrt_llm.visual_gen.args import AttentionConfig, TorchCompileConfig

pytestmark = pytest.mark.cpu_only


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

    with pytest.raises(RuntimeError, match="all zeros"):
        _validate_step_check_flags([[0, 2]], [0])


def test_u1_runtime_state_isolation_lifecycle_and_cleanup() -> None:
    assert get_u1_runtime_state() is None
    st_a, st_b = U1RuntimeState(), U1RuntimeState()
    st_a.t2va_unique_ts_dev_cache[("k",)] = (torch.zeros(1), (torch.zeros(1),))
    with u1_runtime_state_context(st_a):
        assert get_u1_runtime_state() is st_a
        with u1_runtime_state_context(st_b):
            assert get_u1_runtime_state() is st_b
        assert get_u1_runtime_state() is st_a
    assert get_u1_runtime_state() is None
    st_a.cleanup()
    assert not st_a.t2va_unique_ts_dev_cache

    seen: list[object] = []
    pipe = MiniMaxH3Bf16Sm100U1Pipeline.__new__(MiniMaxH3Bf16Sm100U1Pipeline)
    pipe._runtime_state = st_b
    with patch.object(H3PipelineBase, "wake_up", lambda _self: seen.append(get_u1_runtime_state())):
        pipe.wake_up()
    with patch.object(
        MiniMaxH3Bf16Sm100U1Pipeline,
        "_forward_impl",
        lambda _self, **_kw: seen.append(get_u1_runtime_state()),
    ):
        pipe._forward(
            prompt="p",
            seed=0,
            height=64,
            width=64,
            num_frames=1,
            frame_rate=24.0,
            num_inference_steps=1,
        )
    assert seen == [st_b, st_b]
    assert get_u1_runtime_state() is None


def test_u1_vision_fallback_releases_failed_candidate_before_restore() -> None:
    import traceback
    from contextlib import nullcontext

    cand_refs: list[weakref.ref] = []
    restore_saw_candidate_dead: list[bool] = []

    class _FakeEncoder:
        def __init__(self) -> None:
            self.devices: list[object] = []
            self._text_encoder_is_fused: bool = False

        def to(self, dev: object) -> _FakeEncoder:
            self.devices.append(dev)
            if cand_refs and dev == torch.device("cpu"):
                restore_saw_candidate_dead.append(cand_refs[0]() is None)
            return self

    old_enc = _FakeEncoder()
    old_enc._text_encoder_is_fused = True

    def _load_candidate(*_args, **_kwargs) -> _FakeEncoder:
        cand = _FakeEncoder()
        cand_refs.append(weakref.ref(cand))
        return cand

    pipe = MiniMaxH3Bf16Sm100U1Pipeline.__new__(MiniMaxH3Bf16Sm100U1Pipeline)
    pipe._runtime_state = U1RuntimeState()
    pipe._device = torch.device("cpu")
    pipe.pipeline_config = SimpleNamespace(torch_dtype=torch.bfloat16)
    pipe.processor = object()
    pipe.text_encoder = old_enc
    pipe._text_encoder_is_fused = True
    pipe._text_encoder_checkpoint_dir = "/tmp/ckpt"
    pipe.offloader = SimpleNamespace(
        offload_pipeline=None,
        requested_components=lambda: set(),
        replacing_component=lambda _name, _comp: nullcontext(),
        release_call_traceback=lambda err: traceback.clear_frames(err.__traceback__),
    )

    def _fail_encode(*_args, **_kwargs):
        raise RuntimeError("encode boom")

    with (
        patch.object(H3PipelineBase, "_load_text_encoder", new=_load_candidate),
        patch.object(u1_pipe_mod, "encode_text_tokens", new=_fail_encode),
    ):
        with pytest.raises(RuntimeError, match="encode boom"):
            pipe._encode_text_tokens([1, 2], {"pixel_values": torch.zeros(1)})

    assert len(cand_refs) == 1 and cand_refs[0]() is None
    assert restore_saw_candidate_dead == [True]
    assert pipe.text_encoder is old_enc
    assert pipe._text_encoder_is_fused is True
    assert old_enc.devices == ["cpu", torch.device("cpu")]


def test_u1_sleep_clears_caches_only_after_drain() -> None:
    pipe = MiniMaxH3Bf16Sm100U1Pipeline.__new__(MiniMaxH3Bf16Sm100U1Pipeline)
    pipe._runtime_state = U1RuntimeState()
    pipe._pinned_latent_cache = {"k": torch.zeros(4)}
    pipe._pinned_step_check_cache = {"s": torch.zeros(4)}
    pipe.vae = SimpleNamespace(
        decoder=SimpleNamespace(_cached_rope_tables={"a": 1}, _cached_rope_tables_2d={"b": 2})
    )
    pipe._sleep_manager = None

    with pytest.raises(RuntimeError):
        pipe.sleep()
    assert "k" in pipe._pinned_latent_cache
    assert pipe.vae.decoder._cached_rope_tables == {"a": 1}

    observed: list[bool] = []

    class _FakeSleepMgr:
        def sleep(self, *, on_drained=None):
            observed.append("k" in pipe._pinned_latent_cache)
            if on_drained is not None:
                on_drained()
            observed.append(len(pipe._pinned_latent_cache) == 0)

    pipe._sleep_manager = _FakeSleepMgr()
    pipe._check_sleep_world_size = lambda: None  # type: ignore[method-assign]
    pipe._iter_attention_runtimes = lambda: iter(())  # type: ignore[method-assign]
    pipe.sleep()
    assert observed == [True, True]
    assert not pipe._pinned_latent_cache
    assert not pipe._pinned_step_check_cache
    assert not pipe.vae.decoder._cached_rope_tables
    assert not pipe.vae.decoder._cached_rope_tables_2d

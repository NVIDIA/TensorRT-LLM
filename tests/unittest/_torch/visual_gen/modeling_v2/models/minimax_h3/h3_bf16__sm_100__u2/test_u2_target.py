# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import inspect
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig, DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2 import (
    pipeline as u2_pipe_mod,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.components import (
    vae as u2_vae_comp,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.components.tiled_vae import (
    TiledAutoencoderKLMiniMaxH3,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.pipeline import (
    MiniMaxH3Bf16Sm100U2Pipeline,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.runtime_state import (
    U2RuntimeState,
    get_u2_runtime_state,
    u2_runtime_state_context,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.text_encoder_tp import (
    MiniMaxH3TensorParallelTextEncoder,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.pipeline import H3PipelineBase
from tensorrt_llm.visual_gen.args import AttentionConfig, TorchCompileConfig

pytestmark = pytest.mark.cpu_only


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


def test_u2_video_vae_defaults_to_fp16_deg3_prescaled() -> None:
    assert "cute_1cta_pers_v2_deg3_prescaled" in u2_vae_comp._CUTE_ATTN_BACKEND_ALIASES
    assert "cute_1cta_pers_v2_deg2_prescaled" not in u2_vae_comp._CUTE_ATTN_BACKEND_ALIASES
    assert all(entry[4] == "v2_deg3" for entry in u2_vae_comp._CUTE_ATTN_BACKEND_ALIASES.values())
    src = inspect.getsource(MiniMaxH3Bf16Sm100U2Pipeline.post_load_weights)
    assert "compute_dtype=torch.float16" in src
    assert 'attn_backend="cute_1cta_pers_v2_deg3_prescaled"' in src
    assert "bfloat16" not in src


def test_u2_runtime_state_isolation_lifecycle_and_cleanup() -> None:
    assert get_u2_runtime_state() is None
    st_a, st_b = U2RuntimeState(), U2RuntimeState()
    st_a.tail_attn_layer_policies[0] = {"mode": "hybrid"}
    with u2_runtime_state_context(st_a):
        assert get_u2_runtime_state() is st_a
        with u2_runtime_state_context(st_b):
            assert get_u2_runtime_state() is st_b
        assert get_u2_runtime_state() is st_a
    assert get_u2_runtime_state() is None
    st_a.cleanup()
    assert not st_a.tail_attn_layer_policies

    seen: list[object] = []
    pipe = MiniMaxH3Bf16Sm100U2Pipeline.__new__(MiniMaxH3Bf16Sm100U2Pipeline)
    pipe._runtime_state = st_b
    with patch.object(
        MiniMaxH3Bf16Sm100U2Pipeline,
        "_forward_impl",
        lambda _self, **_kw: seen.append(get_u2_runtime_state()),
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
    with patch.object(
        MiniMaxH3Bf16Sm100U2Pipeline,
        "_decode_latents_impl",
        lambda _self, *_a, **_kw: seen.append(get_u2_runtime_state()),
    ):
        pipe.decode_latents(torch.zeros(1), lambda x: x)
    assert seen == [st_b, st_b]
    assert get_u2_runtime_state() is None


def test_u2_sleep_drains_before_clearing_caches_and_frees_vae_out_buf() -> None:
    pipe = MiniMaxH3Bf16Sm100U2Pipeline.__new__(MiniMaxH3Bf16Sm100U2Pipeline)
    pipe._runtime_state = U2RuntimeState()
    pipe._runtime_state.ulysses_process_groups["g"] = object()  # type: ignore[assignment]
    pipe._pinned_staging = {"k": torch.zeros(4)}
    pipe.vae = SimpleNamespace(
        _w5_out_buf=torch.zeros(4),
        _w5_out_buf_key=("k",),
        decoder=SimpleNamespace(_cached_rope_tables={"a": 1}, _cached_rope_tables_2d={"b": 2}),
        reset_w8_adaptive_state=MagicMock(),
    )
    pipe.transformer = SimpleNamespace(reset_online_rebalancer=MagicMock())
    pipe._sleep_manager = None

    with pytest.raises(RuntimeError):
        pipe.sleep()
    assert pipe.vae._w5_out_buf is not None
    assert "k" in pipe._pinned_staging

    observed: list[bool] = []

    class _FakeSleepMgr:
        def sleep(self, *, on_drained=None):
            observed.append(pipe.vae._w5_out_buf is not None)
            if on_drained is not None:
                on_drained()
            observed.append(pipe.vae._w5_out_buf is None)

    pipe._sleep_manager = _FakeSleepMgr()
    pipe._check_sleep_world_size = lambda: None  # type: ignore[method-assign]
    pipe._iter_attention_runtimes = lambda: iter(())  # type: ignore[method-assign]
    pipe.sleep()
    assert observed == [True, True]
    assert pipe.vae._w5_out_buf is None
    assert pipe.vae._w5_out_buf_key is None
    assert not pipe.vae.decoder._cached_rope_tables
    assert not pipe.vae.decoder._cached_rope_tables_2d
    assert "g" in pipe._runtime_state.ulysses_process_groups


def test_u2_tiled_vae_and_text_encoder_cleanup_clears_caches() -> None:
    vae_mod = TiledAutoencoderKLMiniMaxH3.__new__(TiledAutoencoderKLMiniMaxH3)
    vae_mod._w5_stitch_streams = {torch.device("cpu"): MagicMock()}
    vae_mod._w5_blend_weight_cache = {("k",): (torch.zeros(1), torch.zeros(1))}
    vae_mod._w5_stitch_plan_cache = {("k",): object()}
    vae_mod._w5_tile_map_cache = {("k",): torch.zeros(1)}
    vae_mod._w5_recv_ring_cache = {("k",): (torch.zeros(1), torch.zeros(1))}
    vae_mod._w5_overlap_ring_cache = {("k",): (torch.zeros(1), torch.zeros(1))}
    vae_mod._w5_out_buf = torch.zeros(4)
    vae_mod._w5_out_buf_key = ("k",)
    vae_mod._w8_telem_bufs = (torch.zeros(4), torch.zeros(2, 4))
    vae_mod._w6_last_clip_events = [(object(), object())]
    vae_mod._w6_last_decode_events = (object(), object())
    vae_mod._w8_last_r0_wait_events = [object()]
    vae_mod._modules = {
        "decoder": SimpleNamespace(_cached_rope_tables={"a": 1}, _cached_rope_tables_2d={"b": 2})
    }

    enc = MiniMaxH3TensorParallelTextEncoder.__new__(MiniMaxH3TensorParallelTextEncoder)
    enc._positions_buf = torch.zeros(8, dtype=torch.int32)
    enc._offsets_cache = {8: torch.zeros(2, dtype=torch.int32)}
    enc._prewarmed_modes = {"eager"}

    pipe = MiniMaxH3Bf16Sm100U2Pipeline.__new__(MiniMaxH3Bf16Sm100U2Pipeline)
    torch.nn.Module.__init__(pipe)
    pipe._runtime_state = U2RuntimeState()
    pipe.vae = vae_mod
    pipe.text_encoder = enc
    pipe.transformer = None
    pipe._clear_u2_runtime_caches(preserve_topology=True)

    assert not vae_mod._w5_stitch_streams
    assert not vae_mod._w5_blend_weight_cache
    assert not vae_mod._w5_stitch_plan_cache
    assert not vae_mod._w5_tile_map_cache
    assert not vae_mod._w5_recv_ring_cache
    assert not vae_mod._w5_overlap_ring_cache
    assert vae_mod._w5_out_buf is None
    assert vae_mod._w5_out_buf_key is None
    assert vae_mod._w8_telem_bufs is None
    assert vae_mod._w6_last_clip_events is None
    assert vae_mod._w6_last_decode_events is None
    assert vae_mod._w8_last_r0_wait_events is None
    assert not vae_mod.decoder._cached_rope_tables
    assert not vae_mod.decoder._cached_rope_tables_2d
    assert enc._positions_buf is None
    assert not enc._offsets_cache
    assert not enc._prewarmed_modes

    pipe._device = torch.device("cpu")
    pipe.audio_vae = object()  # type: ignore[assignment]
    pipe.offloader = object()  # type: ignore[assignment]
    sentinel_audio = torch.zeros(1)
    with patch.object(u2_pipe_mod, "decode_audio", return_value=sentinel_audio) as mock_da:
        out_audio = pipe._decode_audio(torch.zeros(2, 4), 2)
    assert out_audio is sentinel_audio
    mock_da.assert_called_once()

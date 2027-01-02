# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import gc
import weakref
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.distributed as dist

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig, DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3 import packing
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.tiled_vae import (
    estimate_distributed_vae_wave_peak_bytes,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4 import (
    pipeline as u4_pipe_mod,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.components import (
    sequence_sharder as u4_sharder,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.kernels import (
    ulysses_p2p_scatter,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.ops.dit_attn import (
    OVERLAP_MIN_LOCAL_ROWS,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.pipeline import (
    MiniMaxH3Bf16Sm100U4Pipeline,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.runtime_state import (
    U4RuntimeState,
    get_u4_runtime_state,
    u4_runtime_state_context,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.text_encoder import (
    MiniMaxH3TensorParallelTextEncoder,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels.sdpa_flashinfer_cute import (
    get_active_flashinfer_cute_state,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.pipeline import H3PipelineBase
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.target_utils import (
    single_thread_cpu_ops,
)
from tensorrt_llm.visual_gen.args import AttentionConfig, TorchCompileConfig

pytestmark = pytest.mark.cpu_only


def test_u4_pipeline_subclasses_family_base_and_preserves_audio_concurrent_route() -> None:
    assert MiniMaxH3Bf16Sm100U4Pipeline.__bases__ == (H3PipelineBase,)
    assert MiniMaxH3Bf16Sm100U4Pipeline._prepare_latents is H3PipelineBase._prepare_latents
    assert MiniMaxH3Bf16Sm100U4Pipeline._set_timesteps is not H3PipelineBase._set_timesteps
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


def test_u4_single_thread_cpu_ops_and_cached_packing() -> None:
    assert u4_pipe_mod.build_packed_sequence is packing.build_packed_sequence_cached

    orig = torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        with single_thread_cpu_ops(False):
            assert torch.get_num_threads() == 4
        with single_thread_cpu_ops(True):
            assert torch.get_num_threads() == 1
        assert torch.get_num_threads() == 4
        with pytest.raises(RuntimeError, match="boom"):
            with single_thread_cpu_ops(True):
                assert torch.get_num_threads() == 1
                raise RuntimeError("boom")
        assert torch.get_num_threads() == 4
    finally:
        torch.set_num_threads(orig)


def test_u4_runtime_state_isolation_lifecycle_and_finalizer_gc() -> None:
    assert get_u4_runtime_state() is None
    st_a, st_b = U4RuntimeState(), U4RuntimeState()
    st_a.enabled_hetero_token_groups.add("ulysses")
    with u4_runtime_state_context(st_a):
        assert get_u4_runtime_state() is st_a
        assert get_active_flashinfer_cute_state() is st_a.flashinfer_state
        with u4_runtime_state_context(st_b):
            assert get_u4_runtime_state() is st_b
            assert get_active_flashinfer_cute_state() is st_b.flashinfer_state
        assert get_u4_runtime_state() is st_a
    assert get_u4_runtime_state() is None
    st_a.cleanup()
    assert not st_a.enabled_hetero_token_groups

    ref_a = weakref.ref(st_a)
    del st_a
    gc.collect()
    assert ref_a() is None

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.runtime_state import (
        ensure_u4_runtime_state,
    )

    assert get_u4_runtime_state() is None
    eph = ensure_u4_runtime_state()
    ws_ref = eph.workspaces
    ws_ref["k"] = object()
    eph_ref = weakref.ref(eph)
    del eph
    gc.collect()
    assert eph_ref() is None
    assert not ws_ref

    seen: list[object] = []
    pipe = MiniMaxH3Bf16Sm100U4Pipeline.__new__(MiniMaxH3Bf16Sm100U4Pipeline)
    pipe._runtime_state = st_b
    with patch.object(H3PipelineBase, "wake_up", lambda _self: seen.append(get_u4_runtime_state())):
        pipe.wake_up()
    with patch.object(
        MiniMaxH3Bf16Sm100U4Pipeline,
        "_decode_latents_impl",
        lambda _self, *_a, **_kw: seen.append(get_u4_runtime_state()),
    ):
        pipe.decode_latents(torch.zeros(1), lambda x: x)
    assert seen == [st_b, st_b]
    assert get_u4_runtime_state() is None


def test_u4_plan_hetero_token_rows_respects_overlap_floor() -> None:
    rows, meta = u4_sharder.plan_hetero_token_rows(1344, 4, [10.3, 10.3, 10.0, 12.0], damping=1.0)
    assert rows == (336, 336, 336, 336)
    assert meta["reason"] == "below_overlap_min_local_rows"
    assert min(rows) >= OVERLAP_MIN_LOCAL_ROWS


def test_u4_distributed_vae_peak_bytes_estimate() -> None:
    base_kwargs = dict(
        per_tile_peak_bytes=1e8,
        batch=1,
        out_channels=3,
        kept_frames=16,
        tile_out_h=512,
        tile_out_w=512,
        out_frames=124,
        out_h=768,
        out_w=1344,
        dtype_bytes=2,
        output_dtype_bytes=1,
    )
    # Multi-wave (48, 48, 4) across 4 ranks: slots=100, gathered_flat holds 400 tiles on rank 0.
    tile_out = 1 * 3 * 16 * 512 * 512 * 2
    peak_r0_p2p = estimate_distributed_vae_wave_peak_bytes(
        max_wave_tiles=48,
        gather_tiles=4 * 100,
        send_tiles=0,
        last_wave_kept_tiles=4,
        allocates_output=True,
        **base_kwargs,
    )
    peak_r1_p2p = estimate_distributed_vae_wave_peak_bytes(
        max_wave_tiles=48,
        gather_tiles=0,
        send_tiles=100,
        last_wave_kept_tiles=4,
        allocates_output=False,
        **base_kwargs,
    )
    peak_r1_allgather = estimate_distributed_vae_wave_peak_bytes(
        max_wave_tiles=48,
        gather_tiles=4 * 100,
        send_tiles=100,
        last_wave_kept_tiles=4,
        allocates_output=True,
        **base_kwargs,
    )
    # Must charge all 400 retained gather slots, not just 48*4=192 from one wave.
    assert peak_r0_p2p >= 400 * tile_out + int(48 * 1e8)
    assert peak_r0_p2p > peak_r1_p2p
    assert peak_r1_allgather > peak_r0_p2p


def test_u4_runtime_state_sleep_preserves_topology_and_restores_tunable() -> None:
    class _FakePinnedMod:
        def __init__(self) -> None:
            self.cleared = 0

        def clear_plans(self) -> None:
            self.cleared += 1

    st = U4RuntimeState()
    pinned_mod = _FakePinnedMod()
    st.groups["ulysses"] = object()  # type: ignore[assignment]
    st.pinned_modules[1] = pinned_mod
    st.tracked_pinned_linears.add(pinned_mod)
    st.enabled_hetero_token_groups.add("ulysses")
    st.runtime_fmha_plans["ulysses"] = {0: object()}
    st.workspaces["ulysses"] = object()
    st.prev_tunable_state = (False, False, "orig.csv")

    fake_tun = MagicMock()
    with patch.object(torch.cuda, "tunable", fake_tun, create=True):
        st.cleanup(preserve_topology=True)
    assert "ulysses" in st.groups
    assert pinned_mod.cleared == 1
    assert st.pinned_modules.get(1) is pinned_mod
    assert pinned_mod in st.tracked_pinned_linears
    assert "ulysses" in st.enabled_hetero_token_groups
    assert "ulysses" in st.runtime_fmha_plans
    assert not st.workspaces
    assert st.prev_tunable_state is None
    fake_tun.enable.assert_called_once_with(False)
    fake_tun.tuning_enable.assert_called_once_with(False)
    fake_tun.set_filename.assert_called_once_with("orig.csv", False)

    st.cleanup(preserve_topology=False)
    assert pinned_mod.cleared == 2
    assert not st.groups
    assert not st.pinned_modules
    assert not st.tracked_pinned_linears
    assert not st.enabled_hetero_token_groups
    assert not st.runtime_fmha_plans


def test_u4_pipeline_cleanup_barriers_before_workspace_clear_and_sleep_keeps_compiled() -> None:
    cleanup_ulysses_workspaces = ulysses_p2p_scatter.cleanup_ulysses_workspaces

    grp = object()
    st = U4RuntimeState()
    st.groups["ulysses"] = grp  # type: ignore[assignment]
    st.workspaces["ulysses"] = SimpleNamespace(device=torch.device("cpu"), ce_stream=None)

    vae_cleanup_calls: list[bool] = []
    fake_vae = SimpleNamespace(
        cleanup=lambda *, clear_compiled=True: vae_cleanup_calls.append(bool(clear_compiled)),
        decoder=SimpleNamespace(_cached_rope_tables={"a": 1}, _cached_rope_tables_2d={"b": 2}),
    )

    pipe = MiniMaxH3Bf16Sm100U4Pipeline.__new__(MiniMaxH3Bf16Sm100U4Pipeline)
    pipe._runtime_state = st
    pipe._device = torch.device("cpu")
    pipe.vae = fake_vae
    pipe.audio_vae = None
    pipe.text_encoder = None
    pipe.transformer = None
    pipe._iter_attention_runtimes = lambda: iter(())  # type: ignore[method-assign]
    pipe._release_h2d_staging_buffers = MagicMock()  # type: ignore[method-assign]
    pipe._release_randn_buffers = MagicMock()  # type: ignore[method-assign]

    barrier_events: list[tuple[object, bool]] = []

    def _record_barrier(*, group=None):
        barrier_events.append((group, "ulysses" in st.workspaces))

    with (
        patch.object(dist, "is_available", return_value=True),
        patch.object(dist, "is_initialized", return_value=True),
        patch.object(dist, "barrier", side_effect=_record_barrier),
    ):
        pipe._release_attention_runtimes()

    assert barrier_events == [(grp, True)]
    assert vae_cleanup_calls == [False]
    assert not fake_vae.decoder._cached_rope_tables
    assert not fake_vae.decoder._cached_rope_tables_2d
    assert "ulysses" in st.groups
    assert not st.workspaces

    st.workspaces["ulysses"] = SimpleNamespace(device=torch.device("cpu"), ce_stream=None)
    fake_vae.decoder._cached_rope_tables["a"] = 1
    barrier_events.clear()
    with (
        patch.object(dist, "is_available", return_value=True),
        patch.object(dist, "is_initialized", return_value=True),
        patch.object(dist, "barrier", side_effect=_record_barrier),
        patch.object(MiniMaxH3Bf16Sm100U4Pipeline.__mro__[1], "cleanup", return_value=None),
    ):
        pipe.cleanup()

    assert barrier_events == [(grp, True)]
    assert vae_cleanup_calls == [False, True]
    assert not st.workspaces
    assert not st.groups
    assert not fake_vae.decoder._cached_rope_tables

    st.groups["ulysses"] = grp  # type: ignore[assignment]
    st.workspaces["ulysses"] = SimpleNamespace(device=torch.device("cpu"))
    order: list[str] = []
    st.ce_scatter_cache[(0, 4, 56)] = SimpleNamespace(synchronize=lambda: order.append("ce_sync"))
    barrier_events.clear()

    def _record_standalone_barrier(*, group=None):
        order.append("barrier")
        barrier_events.append((group, "ulysses" in st.workspaces))

    with (
        u4_runtime_state_context(st),
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "is_initialized", return_value=True),
        patch.object(dist, "is_available", return_value=True),
        patch.object(dist, "is_initialized", return_value=True),
        patch.object(dist, "barrier", side_effect=_record_standalone_barrier),
    ):
        cleanup_ulysses_workspaces()
    assert barrier_events == [(grp, True)]
    assert order[:2] == ["ce_sync", "barrier"]
    assert not st.workspaces
    assert not st.groups

    fake_non_rank0_vae = SimpleNamespace(
        config=SimpleNamespace(latents_mean=[0.0], latents_std=[1.0], latent_channels=1),
        decode=lambda latents, return_dict=False: (None,),
    )
    pipe.vae = fake_non_rank0_vae
    pipe.offloader = SimpleNamespace(context_if_requested=lambda _name: nullcontext())
    pipe.transformer = SimpleNamespace(config=SimpleNamespace(patch_size=(1, 1, 1)))
    with u4_runtime_state_context(st):
        assert pipe._decode_video(torch.zeros(1, 1), 0, 1, 1, 1) is None

    sentinel_audio = torch.zeros(1)
    pipe.audio_vae = object()
    with patch.object(u4_pipe_mod, "decode_audio", return_value=sentinel_audio) as mock_da:
        assert pipe._decode_audio(torch.zeros(2, 4), 2) is sentinel_audio
    mock_da.assert_called_once()


def test_u4_text_encoder_graph_off_paths_have_no_removed_graph_attrs() -> None:
    enc = MiniMaxH3TensorParallelTextEncoder.__new__(MiniMaxH3TensorParallelTextEncoder)
    enc._compiled_tp1_enabled = True
    enc._compiled_tp1_failed = False
    enc.mapping = SimpleNamespace(tp_size=1)
    enc.device = torch.device("cpu")
    assert enc._ensure_compiled_tp1() is None

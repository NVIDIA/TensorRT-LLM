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
import torch._inductor.config as inductor_cfg
import torch.distributed as dist

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig, DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3 import pipeline_registry as reg
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8 import (
    pipeline as u8_pipe_mod,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.components import (
    sequence_sharder as u8_sharder,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.configs.seg1_lut import (
    SEG1_LUT_DATA,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.kernels import (
    ulysses_p2p_scatter as u8_scatter,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.kernels.fmha_delegation import (
    fmha_delegation_warmup_cal_enabled,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.ops.graph_off_policy import (
    graph_off_execution_context,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.ops.target_policy import (
    DEFAULT_TARGET_POLICY,
    get_target_policy,
    target_policy_context,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.pipeline import (
    H3Bf16Sm100U8Pipeline,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.policy import (
    TARGET_POLICY,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.runtime_state import (
    U8RuntimeState,
    get_u8_runtime_state,
    u8_runtime_state_context,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.text_encoder_tp import (
    MiniMaxH3TensorParallelTextEncoder,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_pipeline.pipeline import (
    MiniMaxH3Pipeline,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels.sdpa_flashinfer_cute import (
    get_active_flashinfer_cute_state,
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


def test_u8_pipeline_subclasses_family_base_and_routes_real_pydantic_config() -> None:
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
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(reg, "IS_CUTLASS_DSL_AVAILABLE", True),
        patch.object(reg, "get_sm_version", return_value=100),
    ):
        assert reg.route(cfg, checkpoint_dir=None) is H3Bf16Sm100U8Pipeline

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
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(reg, "IS_CUTLASS_DSL_AVAILABLE", True),
        patch.object(reg, "get_sm_version", return_value=100),
    ):
        assert reg.route(bad_split, checkpoint_dir=None) is MiniMaxH3Pipeline

    norm = H3Bf16Sm100U8Pipeline._normalize_pipeline_config(cfg)
    assert norm.attention.backend == "FLASHINFER"
    assert norm.torch_compile.enable_autotune is False


def test_u8_target_policy_isolation_builtin_lut_and_startup_locked_cal() -> None:
    assert get_target_policy() == DEFAULT_TARGET_POLICY
    with target_policy_context(TARGET_POLICY):
        assert get_target_policy() == TARGET_POLICY
        assert u8_sharder.warmup_cal_enabled() is False
        assert fmha_delegation_warmup_cal_enabled() is False
        lut, _gaps = u8_sharder._load_builtin_seg1_lut_and_gaps()
        assert lut is not None and len(lut) > 0
    assert get_target_policy() == DEFAULT_TARGET_POLICY
    assert SEG1_LUT_DATA

    seen: list[object] = []
    pipe = H3Bf16Sm100U8Pipeline.__new__(H3Bf16Sm100U8Pipeline)
    with patch.object(H3PipelineBase, "wake_up", lambda _self: seen.append(get_target_policy())):
        pipe.wake_up()
    assert seen == [TARGET_POLICY]
    assert get_target_policy() == DEFAULT_TARGET_POLICY


def test_u8_runtime_state_graph_off_context_and_finalizer_gc() -> None:
    assert get_u8_runtime_state() is None
    st_a, st_b = U8RuntimeState(), U8RuntimeState()
    st_a.registered_to_out_rows.add(1024)
    with u8_runtime_state_context(st_a):
        assert get_u8_runtime_state() is st_a
        assert get_active_flashinfer_cute_state() is st_a.flashinfer_state
        with u8_runtime_state_context(st_b):
            assert get_u8_runtime_state() is st_b
        assert get_u8_runtime_state() is st_a
    assert get_u8_runtime_state() is None
    st_a.cleanup()
    assert not st_a.registered_to_out_rows

    ref_a = weakref.ref(st_a)
    del st_a
    gc.collect()
    assert ref_a() is None

    orig_cg = inductor_cfg.triton.cudagraphs
    with graph_off_execution_context():
        assert inductor_cfg.triton.cudagraphs is False
        assert inductor_cfg.cudagraph_policy is None
    assert inductor_cfg.triton.cudagraphs == orig_cg

    pipe = H3Bf16Sm100U8Pipeline.__new__(H3Bf16Sm100U8Pipeline)
    pipe._runtime_state = st_b
    with pipe._execution_context():
        assert get_u8_runtime_state() is st_b
        assert get_target_policy() == TARGET_POLICY
    assert get_u8_runtime_state() is None


def test_u8_runtime_state_cleanup_handles_tuple_workspace_keys_and_tunable_restore() -> None:
    st = U8RuntimeState()
    st.groups["ulysses"] = object()  # type: ignore[assignment]
    st.cublaslt_workspaces[(0, 4096)] = torch.empty(4096, dtype=torch.uint8)
    st.prev_tunable_state = (False, False, "orig.csv")
    fake_cache = MagicMock()
    st.dit_attn_cache = fake_cache
    fake_stream = MagicMock()
    fake_tun = MagicMock()

    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "is_initialized", return_value=True),
        patch.object(torch.cuda, "current_stream", return_value=fake_stream) as mock_stream,
        patch.object(torch.cuda, "tunable", fake_tun, create=True),
    ):
        st.cleanup(preserve_topology=True)

    mock_stream.assert_called_once_with(0)
    fake_stream.synchronize.assert_called_once()
    fake_cache.cleanup.assert_called_once()
    fake_tun.enable.assert_called_once_with(False)
    fake_tun.tuning_enable.assert_called_once_with(False)
    fake_tun.set_filename.assert_called_once_with("orig.csv", False)
    assert "ulysses" in st.groups
    assert not st.cublaslt_workspaces
    assert st.dit_attn_cache is None

    st.cleanup(preserve_topology=False)
    assert not st.groups


def test_u8_text_encoder_cleanup_and_sleep_drains_first() -> None:
    enc = MiniMaxH3TensorParallelTextEncoder.__new__(MiniMaxH3TensorParallelTextEncoder)
    enc.embedding = torch.zeros(1)
    enc._graphs = {}
    enc._graph_pool = None
    enc._graph_stream = None
    enc._graph_weight_ptr = None
    layer = SimpleNamespace(_invalidate_fast_cache=MagicMock())
    enc.layers = [layer]  # type: ignore[assignment]
    enc._positions_cache = None
    enc._offsets_cache = {}
    enc._offsets_pinned_pool = torch.zeros((4, 2), dtype=torch.int32)
    enc._fast_workspaces = {}

    enc.cleanup()
    assert enc._offsets_pinned_pool is None
    layer._invalidate_fast_cache.assert_called_once()

    pipe = H3Bf16Sm100U8Pipeline.__new__(H3Bf16Sm100U8Pipeline)
    pipe._runtime_state = U8RuntimeState()
    pipe._runtime_state.workspaces["g"] = object()
    pipe.vae = None
    pipe.audio_vae = None
    pipe.text_encoder = None
    pipe.transformer = None
    pipe._sleep_manager = None
    with pytest.raises(RuntimeError):
        pipe.sleep()
    assert "g" in pipe._runtime_state.workspaces

    observed: list[bool] = []

    class _FakeSleepMgr:
        def sleep(self, *, on_drained=None):
            observed.append("g" in pipe._runtime_state.workspaces)
            if on_drained is not None:
                on_drained()
            observed.append(len(pipe._runtime_state.workspaces) == 0)

    pipe._sleep_manager = _FakeSleepMgr()
    pipe._check_sleep_world_size = lambda: None  # type: ignore[method-assign]
    pipe._iter_attention_runtimes = lambda: iter(())  # type: ignore[method-assign]
    pipe.sleep()
    assert observed == [True, True]


def test_u8_pipeline_cleanup_barriers_before_workspace_clear_and_clears_bookend_buffers() -> None:
    grp = object()
    st = U8RuntimeState()
    st.groups["ulysses"] = grp  # type: ignore[assignment]
    st.workspaces["ulysses"] = SimpleNamespace(device=torch.device("cpu"), ce_stream=None)
    st.ce_states[0] = SimpleNamespace(synchronize=MagicMock())

    vae_cleanup_calls: list[bool] = []
    fake_vae = SimpleNamespace(
        cleanup=lambda *, clear_compiled=True: vae_cleanup_calls.append(bool(clear_compiled)),
        decoder=SimpleNamespace(_cached_rope_tables={"a": 1}, _cached_rope_tables_2d={"b": 2}),
    )

    pipe = H3Bf16Sm100U8Pipeline.__new__(H3Bf16Sm100U8Pipeline)
    pipe._runtime_state = st
    pipe._device = torch.device("cpu")
    pipe.vae = fake_vae
    pipe.audio_vae = None
    pipe.text_encoder = None
    pipe.transformer = None
    pipe._pre_meta_dev = torch.zeros(12, dtype=torch.int64)
    pipe._pre_meta_host = torch.zeros(12, dtype=torch.int64)
    pipe._pre_token_ids_host = torch.zeros(16, dtype=torch.int64)
    pipe._pre_token_ids_ring = [torch.zeros(16, dtype=torch.int64)]
    pipe._iter_attention_runtimes = lambda: iter(())  # type: ignore[method-assign]
    pipe._release_randn_buffers = MagicMock()  # type: ignore[method-assign]

    barrier_events: list[tuple[object, bool, bool]] = []

    def _record_barrier(*, group=None):
        barrier_events.append((group, "ulysses" in st.workspaces, 0 in st.ce_states))

    with (
        patch.object(dist, "is_available", return_value=True),
        patch.object(dist, "is_initialized", return_value=True),
        patch.object(dist, "barrier", side_effect=_record_barrier),
    ):
        pipe._release_attention_runtimes()

    assert barrier_events == [(grp, True, True)]
    assert vae_cleanup_calls == [False]
    assert not fake_vae.decoder._cached_rope_tables
    assert not fake_vae.decoder._cached_rope_tables_2d
    assert pipe._pre_meta_dev is None
    assert pipe._pre_meta_host is None
    assert pipe._pre_token_ids_host is None
    assert pipe._pre_token_ids_ring is None
    assert "ulysses" in st.groups
    assert not st.workspaces

    st.workspaces["ulysses"] = SimpleNamespace(device=torch.device("cpu"), ce_stream=None)
    st.ce_states[0] = SimpleNamespace(synchronize=MagicMock())
    pipe._pre_meta_dev = torch.zeros(12, dtype=torch.int64)
    fake_vae.decoder._cached_rope_tables["a"] = 1
    barrier_events.clear()
    with (
        patch.object(dist, "is_available", return_value=True),
        patch.object(dist, "is_initialized", return_value=True),
        patch.object(dist, "barrier", side_effect=_record_barrier),
        patch.object(H3Bf16Sm100U8Pipeline.__mro__[1], "cleanup", return_value=None),
    ):
        pipe.cleanup()

    assert barrier_events == [(grp, True, True)]
    assert vae_cleanup_calls == [False, True]
    assert not st.workspaces
    assert not st.groups
    assert not st.ce_states
    assert pipe._pre_meta_dev is None
    assert not fake_vae.decoder._cached_rope_tables

    st.groups["ulysses"] = grp  # type: ignore[assignment]
    st.workspaces["ulysses"] = SimpleNamespace(device=torch.device("cpu"))
    order: list[str] = []
    st.ce_states[0] = SimpleNamespace(
        ce_stream=SimpleNamespace(synchronize=lambda: order.append("ce_sync"))
    )
    barrier_events.clear()

    def _record_standalone_barrier(*, group=None):
        order.append("barrier")
        barrier_events.append((group, "ulysses" in st.workspaces, 0 in st.ce_states))

    with (
        u8_runtime_state_context(st),
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "is_initialized", return_value=True),
        patch.object(dist, "is_available", return_value=True),
        patch.object(dist, "is_initialized", return_value=True),
        patch.object(dist, "barrier", side_effect=_record_standalone_barrier),
    ):
        u8_scatter.cleanup_ulysses_workspaces()
    assert barrier_events == [(grp, True, True)]
    assert order == ["ce_sync", "barrier"]
    assert not st.workspaces
    assert not st.groups

    fake_non_rank0_vae = SimpleNamespace(
        config=SimpleNamespace(latents_mean=[0.0], latents_std=[1.0], latent_channels=1),
        decode=lambda latents, return_dict=False: (None,),
    )
    pipe.vae = fake_non_rank0_vae
    pipe.offloader = SimpleNamespace(context_if_requested=lambda _name: nullcontext())
    pipe.transformer = SimpleNamespace(config=SimpleNamespace(patch_size=(1, 1, 1)))
    with u8_runtime_state_context(st):
        assert pipe._decode_video(torch.zeros(1, 1), 0, 1, 1, 1) is None

    sentinel_audio = torch.zeros(1)
    pipe.audio_vae = object()
    with patch.object(u8_pipe_mod, "decode_audio", return_value=sentinel_audio) as mock_da:
        assert pipe._decode_audio(torch.zeros(2, 4), 2) is sentinel_audio
    mock_da.assert_called_once()


def test_u8_text_encoder_graph_off_forward_no_removed_graph_attrs() -> None:
    enc = MiniMaxH3TensorParallelTextEncoder.__new__(MiniMaxH3TensorParallelTextEncoder)
    torch.nn.Module.__init__(enc)
    enc.mapping = SimpleNamespace(tp_size=1, tp_rank=0)
    enc.embedding = torch.nn.Parameter(
        torch.zeros((8, 4), dtype=torch.bfloat16), requires_grad=False
    )
    enc.layers = torch.nn.ModuleList()
    enc._active_dispatch_mode = "incumbent"
    enc._positions_cache = None
    enc._offsets_cache = {}
    enc._offsets_pinned_pool = None
    enc._offsets_pinned_slot = 0
    out = enc.encode(torch.tensor([[1, 2]], dtype=torch.long))
    assert out.shape == (1, 2, 4)


def test_u8_ensure_runtime_state_ephemeral_gc_finalizer() -> None:
    import gc
    import weakref

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.runtime_state import (
        ensure_u8_runtime_state,
        get_u8_runtime_state,
    )

    assert get_u8_runtime_state() is None
    st = ensure_u8_runtime_state()
    destroyed: list[str] = []
    st.cublaslt_plan_cache["k"] = SimpleNamespace(destroy=lambda: destroyed.append("plan"))
    st.workspaces["w"] = object()
    ref = weakref.ref(st)
    del st
    gc.collect()
    assert ref() is None
    assert destroyed == ["plan"]


def test_u8_fmha_delegation_auto_calibrates_and_arms() -> None:
    from unittest.mock import MagicMock

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.kernels import (
        fmha_delegation as deleg_mod,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.ops.target_policy import (
        target_policy_context,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.policy import (
        TARGET_POLICY,
    )

    st = U8RuntimeState()
    fake_group = MagicMock(name="pg_u8")
    cal_calls: list[int] = []
    fake_times = (3.35, 3.40, 3.42, 3.30, 3.45, 3.34, 3.46, 3.62)

    def _fake_cal(group, device, *, group_name="", heads_per_rank=7, head_dim=128, **_kw):
        cal_calls.append(1)
        st.calibrated_fmha_times[(group_name or f"pg_{id(group)}", 8)] = fake_times
        return fake_times

    fake_dev = SimpleNamespace(type="cuda", index=0)

    def _fake_build_plan(**kw):
        return SimpleNamespace(
            cta_allocation=kw["cta_allocation"],
            valid_seq_len=kw["valid_seq_len"],
            delegated_heads=(),
            predicted_gain_frac=0.01,
        )

    with (
        target_policy_context(TARGET_POLICY),
        u8_runtime_state_context(st),
        deleg_mod.fmha_delegation_request_scope(),
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        patch.object(deleg_mod.dist, "get_world_size", return_value=8),
        patch.object(deleg_mod.dist, "get_rank", return_value=0),
        patch.object(deleg_mod, "_get_agreed_group_sm_count", return_value=152),
        patch.object(deleg_mod, "calibrate_powercap_fmha_rates", side_effect=_fake_cal),
        patch.object(deleg_mod, "build_fmha_delegation_plan", side_effect=_fake_build_plan),
    ):
        plan1 = deleg_mod.resolve_dit_attn_2cta_delegation_plan(
            fake_group,
            fake_dev,  # type: ignore[arg-type]
            valid_seq_len=37912,
            num_heads=56,
            head_dim=128,
            group_name="g0",
            ce_tail_heads=2,
        )
        plan2 = deleg_mod.resolve_dit_attn_2cta_delegation_plan(
            fake_group,
            fake_dev,  # type: ignore[arg-type]
            valid_seq_len=37912,
            num_heads=56,
            head_dim=128,
            group_name="g0",
            ce_tail_heads=2,
        )
    assert len(cal_calls) == 1
    assert plan1 is not None and plan1 is plan2
    assert plan1.cta_allocation[7] < plan1.cta_allocation[3]

    build_calls: list[int] = []

    def _counting_build_plan(**kw):
        build_calls.append(int(kw["valid_seq_len"]))
        return _fake_build_plan(**kw)

    st.fmha_plan_cache.clear()
    with (
        target_policy_context(TARGET_POLICY),
        u8_runtime_state_context(st),
        patch.object(deleg_mod, "_MAX_FMHA_PLAN_CACHE_ENTRIES", 2),
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        patch.object(deleg_mod.dist, "get_world_size", return_value=8),
        patch.object(deleg_mod.dist, "get_rank", return_value=0),
        patch.object(deleg_mod, "_get_agreed_group_sm_count", return_value=152),
        patch.object(deleg_mod, "build_fmha_delegation_plan", side_effect=_counting_build_plan),
    ):
        plans = []
        for seq_len in (37912, 38000, 38100):
            with deleg_mod.fmha_delegation_request_scope():
                p = deleg_mod.resolve_dit_attn_2cta_delegation_plan(
                    fake_group,
                    fake_dev,  # type: ignore[arg-type]
                    valid_seq_len=seq_len,
                    num_heads=56,
                    head_dim=128,
                    group_name="g0",
                    ce_tail_heads=2,
                )
                assert p is not None
                assert len(st.fmha_plan_cache) <= 2
                plans.append(p)
        with deleg_mod.fmha_delegation_request_scope():
            p_hit = deleg_mod.resolve_dit_attn_2cta_delegation_plan(
                fake_group,
                fake_dev,  # type: ignore[arg-type]
                valid_seq_len=38100,
                num_heads=56,
                head_dim=128,
                group_name="g0",
                ce_tail_heads=2,
            )
            assert p_hit is plans[-1]
    assert build_calls == [37912, 38000, 38100]
    st.cleanup()


def test_u8_standalone_cublaslt_plan_keeps_ephemeral_owner_alive() -> None:
    import ctypes
    import gc
    import weakref

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.kernels import (
        cublaslt_pinned_bf16 as pinned_mod,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.runtime_state import (
        get_u8_runtime_state,
    )

    assert get_u8_runtime_state() is None
    spec = pinned_mod.AlgoSpec(algo_id=66, tile_id=232, stages_id=20, splitk_num=1)

    def _fake_algo_check(_h, _md, _ad, _bd, _cd1, _cd2, _algo_p, res_p):
        res_p._obj.state = pinned_mod.CUBLAS_STATUS_SUCCESS
        res_p._obj.workspaceSize = 0
        res_p._obj.wavesCount = 1.0
        return pinned_mod.CUBLAS_STATUS_SUCCESS

    fake_cdll = SimpleNamespace(cublasLtMatmulAlgoCheck=_fake_algo_check)
    fake_lib = SimpleNamespace(
        version=131000,
        cdll=fake_cdll,
        init_algo_from_spec=lambda _h, _s: pinned_mod.CublasLtMatmulAlgo(),
        read_algo_spec=lambda _a: spec,
    )
    fake_descs = (
        ctypes.c_void_p(11),
        ctypes.c_void_p(12),
        ctypes.c_void_p(13),
        ctypes.c_void_p(14),
    )
    with (
        patch.object(pinned_mod, "get_cublaslt_lib", new=lambda: fake_lib),
        patch.object(pinned_mod, "_get_device_handle", new=lambda *_a, **_kw: ctypes.c_void_p(1)),
        patch.object(pinned_mod, "_create_tn_bf16_descriptors", new=lambda *_a, **_kw: fake_descs),
        patch.object(pinned_mod, "_destroy_descriptors", new=lambda *_a, **_kw: None),
        patch.object(pinned_mod, "_get_device_workspace", new=lambda *_a, **_kw: (0, 0)),
    ):
        plan, reason = pinned_mod.build_plan_for_spec_with_reason(
            m=4480, n=3584, k=3584, spec=spec, device=0
        )
        assert plan is not None and reason is None
        owner_ref = weakref.ref(plan._owner_state)
        gc.collect()
        assert owner_ref() is not None
        plan.destroy()
        gc.collect()
        assert owner_ref() is None

        explicit = U8RuntimeState()
        plan_explicit, reason_explicit = pinned_mod.build_plan_for_spec_with_reason(
            m=4480, n=3584, k=3584, spec=spec, device=0, state=explicit
        )
        assert plan_explicit is not None and reason_explicit is None
        assert plan_explicit._owner_state is None
        plan_explicit.destroy()
        explicit.cleanup()


def test_u8_distributed_vae_multiwave_memory_estimator() -> None:
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.tiled_vae import (
        estimate_distributed_vae_wave_peak_bytes,
    )

    base = dict(
        max_wave_tiles=14,
        per_tile_peak_bytes=1e8,
        batch=1,
        out_channels=3,
        kept_frames=16,
        tile_out_h=512,
        tile_out_w=512,
        out_frames=248,
        out_h=768,
        out_w=1344,
        dtype_bytes=2,
        output_dtype_bytes=1,
        last_wave_kept_tiles=4,
    )
    tile_out = 1 * 3 * 16 * 512 * 512 * 2
    r0_rank0_only = estimate_distributed_vae_wave_peak_bytes(
        gather_tiles=256, send_tiles=0, allocates_output=True, **base
    )
    peer_rank0_only = estimate_distributed_vae_wave_peak_bytes(
        gather_tiles=0, send_tiles=32, allocates_output=False, **base
    )
    peer_allgather = estimate_distributed_vae_wave_peak_bytes(
        gather_tiles=256, send_tiles=32, allocates_output=True, **base
    )
    assert r0_rank0_only >= 256 * tile_out + int(14 * 1e8)
    assert peer_rank0_only < r0_rank0_only
    assert peer_allgather > r0_rank0_only


def test_u8_rank0_stitch_failure_aborts_calibration_collectively() -> None:
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.components.tiled_vae import (
        TiledAutoencoderKLMiniMaxH3,
    )

    vae = TiledAutoencoderKLMiniMaxH3.__new__(TiledAutoencoderKLMiniMaxH3)
    vae._decode_bytes_per_latent = None
    vae._silicon_tile_plans = {}
    vae._pending_tile_calib = {
        "device": torch.device("cpu"),
        "group": object(),
        "world_size": 2,
        "rank": 0,
        "plan_key": ("k",),
        "total_tiles": 8,
        "n_local": 4,
        "baseline_counts": (4, 4),
        "audio_owner_rank": 0,
        "ev_vid_start": SimpleNamespace(elapsed_time=lambda _end: 10.0),
        "ev_vid_end": SimpleNamespace(elapsed_time=lambda _end: 2.0),
        "ev_ag_start": SimpleNamespace(elapsed_time=lambda _end: 1.0),
        "ev_ag_end": SimpleNamespace(elapsed_time=lambda _end: 3.0),
        "ev_stitch_end": object(),
        "rank0_only": True,
        "aborted": True,
        "stitch_exc": RuntimeError("stitch boom"),
    }
    gathered_seen: list[list[float]] = []

    def _fake_all_gather(dst, src, group=None):
        gathered_seen.append(src.tolist())
        dst[0].copy_(src)
        dst[1].copy_(torch.tensor([2.5, 1.0, 0.0, 0.0, 0.0, 0.0]))

    fake_stream = SimpleNamespace(synchronize=lambda: None)
    with (
        patch.object(torch.cuda, "current_stream", return_value=fake_stream),
        patch("torch.distributed.all_gather_into_tensor", side_effect=_fake_all_gather),
    ):
        out = vae.finalize_pending_tile_calibration(audio_events=None, aborted=False)
    assert out is None
    assert len(gathered_seen) == 1 and gathered_seen[0][3] < 0.0
    assert vae._silicon_tile_plans == {}

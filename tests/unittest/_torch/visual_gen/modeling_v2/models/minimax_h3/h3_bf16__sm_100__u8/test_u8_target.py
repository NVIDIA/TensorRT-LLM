# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig, DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8._te_cpp_ext import (
    ConsolidatedTextEncoderRunner,
)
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
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.runtime_state import (
    U8RuntimeState,
    u8_runtime_state_context,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels.qkv_qk_rope_cute import (
    HEAD_DIM,
    K_DIM,
    N_QKV,
    ROT,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.pipeline import H3PipelineBase
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.visual_gen.args import (
    AttentionConfig,
    CudaGraphConfig,
    ParallelConfig,
    TorchCompileConfig,
)


def _is_sm100() -> bool:
    return torch.cuda.is_available() and get_sm_version() == 100


@pytest.mark.cpu_only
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


@pytest.mark.cpu_only
def test_u8_target_policy_isolation_wake_up_and_ext_lut() -> None:
    assert get_target_policy() == DEFAULT_TARGET_POLICY
    with target_policy_context(TARGET_POLICY):
        assert get_target_policy() == TARGET_POLICY
    assert get_target_policy() == DEFAULT_TARGET_POLICY

    seen: list[object] = []
    pipe = H3Bf16Sm100U8Pipeline.__new__(H3Bf16Sm100U8Pipeline)
    with patch.object(H3PipelineBase, "wake_up", lambda _self: seen.append(get_target_policy())):
        pipe.wake_up()
    assert seen == [TARGET_POLICY]
    assert get_target_policy() == DEFAULT_TARGET_POLICY

    assert TARGET_POLICY.seg1_lut_path is not None and TARGET_POLICY.seg1_lut_path.is_file()
    lut = json.loads(TARGET_POLICY.seg1_lut_path.read_text())
    assert lut


@pytest.mark.cpu_only
def test_u8_te_cpp_runner_accepts_encoder_without_p2p_ar() -> None:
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


@pytest.mark.cpu_only
def test_u8_ops_contracts_and_cpu_references() -> None:
    assert adaln.gate_res_norm_mod_final.CELLS
    assert dit_attn_cute.h3_dit_attn_cute.CELLS
    assert qkv_qk_rope.h3_qkv_qk_norm_rope.CELLS
    assert ulysses_qkv.ulysses_qkv_all_to_all.CELLS
    assert vae.h3_vae_attention.CELLS

    # AdaLN final validation & reference
    x = torch.randn(1, 8, 16, dtype=torch.bfloat16)
    a = torch.randn(1, 8, 16, dtype=torch.bfloat16)
    gate = torch.randn(2, 16, dtype=torch.bfloat16) * 0.1
    w = torch.ones(16, dtype=torch.bfloat16)
    mod = torch.randn(2, 2 * 16, dtype=torch.bfloat16) * 0.1
    idx = torch.zeros(8, dtype=torch.long)
    adaln.gate_res_norm_mod_final.is_valid(x, a, gate, w, mod, idx, idx, 1e-5, 1, 0)
    with pytest.raises(AssertionError):
        adaln.gate_res_norm_mod_final.is_valid(x, a[:, :4, :], gate, w, mod, idx, idx, 1e-5, 1, 0)
    out_fin = adaln.gate_res_norm_mod_final.reference(x, a, gate, w, mod, idx, idx, 1e-5, 1, 0)
    assert out_fin.shape == x.shape and torch.isfinite(out_fin).all()

    # DiT attention reference
    q = torch.randn(1, 16, 7, 128, dtype=torch.bfloat16) * 0.2
    k = torch.randn(1, 16, 7, 128, dtype=torch.bfloat16) * 0.2
    v = torch.randn(1, 16, 7, 128, dtype=torch.bfloat16) * 0.2
    da_ref = dit_attn_cute.h3_dit_attn_cute.reference(q, k, v)
    assert da_ref.shape == q.shape and da_ref.dtype == torch.bfloat16

    # 8-rank Ulysses QKV gather -> P2P out scatter round-trip reference
    per_rank = [
        tuple(torch.randn(1, 2, 8, 4, dtype=torch.bfloat16) for _ in range(3)) for _ in range(8)
    ]
    gathered = [
        ulysses_qkv.ulysses_qkv_all_to_all.reference(per_rank, rank=r, hnd=False)[0]
        for r in range(8)
    ]
    for r in range(8):
        assert gathered[r].shape == (1, 16, 1, 4)
        scattered = ulysses_qkv.h3_ulysses_p2p_out.reference(
            gathered, rank=r, heads_first=False, local_rows=2
        )
        assert torch.equal(scattered, per_rank[r][0])

    # VAE partial-sum-sq RMSNorm reference matches exact FP32 RMSNorm
    x1 = torch.randn(1, 8, 2048, dtype=torch.float32)
    vw = torch.ones(2048, dtype=torch.float16)
    ss = (x1.reshape(-1, 2, 1024) ** 2).sum(dim=-1)
    rn_ref = vae.h3_vae_rmsnorm_from_partial_sq.reference(x1, ss, vw, 1e-6)
    expected = (x1 * torch.rsqrt((x1 * x1).mean(dim=-1, keepdim=True) + 1e-6) * vw.float()).to(
        torch.float16
    )
    torch.testing.assert_close(rn_ref, expected, atol=1e-3, rtol=1e-3)
    assert (
        vae.h3_vae_attention.can_use(q.to(torch.float16), k.to(torch.float16), v.to(torch.float16))
        is False
    )


@pytest.mark.cpu_only
def test_u8_runtime_state_and_graph_off_context_isolation() -> None:
    import torch._inductor.config as inductor_cfg

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.ops.graph_off_policy import (
        graph_off_execution_context,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.runtime_state import (
        U8RuntimeState,
        get_u8_runtime_state,
        u8_runtime_state_context,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels.sdpa_flashinfer_cute import (
        get_active_flashinfer_cute_state,
    )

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


@pytest.mark.cpu_only
def test_u8_runtime_state_cleanup_handles_tuple_workspace_keys_and_tunable_restore() -> None:
    from unittest.mock import MagicMock, patch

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


@pytest.mark.cpu_only
def test_u8_text_encoder_cleanup_drops_cpp_runner_and_sleep_drains_first() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.text_encoder_tp import (
        MiniMaxH3TensorParallelTextEncoder,
    )

    enc = MiniMaxH3TensorParallelTextEncoder.__new__(MiniMaxH3TensorParallelTextEncoder)
    enc.embedding = torch.zeros(1)
    enc._graphs = {}
    enc._graph_pool = None
    enc._graph_stream = None
    enc._graph_weight_ptr = None
    runner = MagicMock()
    enc._cpp_runner = runner
    layer = SimpleNamespace(_invalidate_fast_cache=MagicMock())
    enc.layers = [layer]  # type: ignore[assignment]
    enc._positions_cache = None
    enc._offsets_cache = {}
    enc._offsets_pinned_pool = torch.zeros((4, 2), dtype=torch.int32)
    enc._fast_workspaces = {}

    enc.cleanup()
    runner.reset_workspaces.assert_called_once()
    assert enc._cpp_runner is None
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


@pytest.mark.cpu_only
def test_u8_pipeline_cleanup_barriers_before_workspace_clear_and_clears_r5_buffers() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    import torch.distributed as dist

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

    # Full cleanup must barrier while workspaces and ce_states are still populated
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

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.kernels import (
        ulysses_p2p_scatter as u8_scatter,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.ops import (
        dit_attn_cute as u8_dit_attn,
    )

    # Standalone cleanup_ulysses_workspaces syncs CE streams and barriers before clearing workspaces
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

    # H3DitAttnCute.is_valid enforces CUDA BF16 shape contract and matches SM100/SM103 ARCHS
    q_cpu = torch.zeros(1, 16, 7, 128, dtype=torch.bfloat16)
    with pytest.raises(AssertionError):
        u8_dit_attn.h3_dit_attn_cute.is_valid(q_cpu, q_cpu, q_cpu)

    from contextlib import nullcontext

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8 import (
        pipeline as u8_pipe_mod,
    )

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


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
def test_u8_sm100_cuda_ops_parity_against_reference() -> None:
    torch.manual_seed(3)
    dev = torch.device("cuda")

    # 1. AdaLN norm_mod & gate_res_norm_mod_final
    x = torch.randn(1, 64, 5376, device=dev, dtype=torch.bfloat16) * 0.2
    a = torch.randn(1, 64, 5376, device=dev, dtype=torch.bfloat16) * 0.2
    w = torch.ones(5376, device=dev, dtype=torch.bfloat16)
    mod6 = torch.randn(2, 6 * 5376, device=dev, dtype=torch.bfloat16) * 0.05
    mod2 = torch.randn(2, 2 * 5376, device=dev, dtype=torch.bfloat16) * 0.05
    gate = torch.randn(2, 5376, device=dev, dtype=torch.bfloat16) * 0.05
    idx = torch.zeros(64, device=dev, dtype=torch.long)
    torch.testing.assert_close(
        adaln.norm_mod(x, w, mod6, idx, 1e-5, 1, 0).float(),
        adaln.norm_mod.reference(x, w, mod6, idx, 1e-5, 1, 0).float(),
        atol=2.5e-2,
        rtol=2.5e-2,
    )
    torch.testing.assert_close(
        adaln.gate_res_norm_mod_final(x, a, gate, w, mod2, idx, idx, 1e-5, 1, 0).float(),
        adaln.gate_res_norm_mod_final.reference(x, a, gate, w, mod2, idx, idx, 1e-5, 1, 0).float(),
        atol=2.5e-2,
        rtol=2.5e-2,
    )

    # 2. DiT attention (7 heads per rank for U8)
    q = torch.randn(1, 256, 7, 128, device=dev, dtype=torch.bfloat16) * 0.25
    k = torch.randn(1, 256, 7, 128, device=dev, dtype=torch.bfloat16) * 0.25
    v = torch.randn(1, 256, 7, 128, device=dev, dtype=torch.bfloat16) * 0.25
    torch.testing.assert_close(
        dit_attn_cute.h3_dit_attn_cute(q, k, v),
        dit_attn_cute.h3_dit_attn_cute.reference(q, k, v),
        atol=2.5e-2,
        rtol=2.5e-2,
    )

    # 3. Fused QKV + QK-Norm + RoPE
    qx = torch.randn(128, K_DIM, device=dev, dtype=torch.bfloat16) * 0.1
    qw = torch.randn(N_QKV, K_DIM, device=dev, dtype=torch.bfloat16) * 0.02
    nq = torch.ones(HEAD_DIM, device=dev, dtype=torch.bfloat16)
    nk = torch.ones(HEAD_DIM, device=dev, dtype=torch.bfloat16)
    ang = torch.linspace(0.0, 1.0, 128 * ROT, device=dev, dtype=torch.float32).view(128, ROT)
    cos, sin = torch.cos(ang), torch.sin(ang)
    qkv_qk_rope.h3_qkv_qk_norm_rope.is_valid(qx, qw, nq, nk, cos, sin)
    q_o, k_o, v_o = qkv_qk_rope.h3_qkv_qk_norm_rope(qx, qw, nq, nk, cos, sin)
    q_r, k_r, v_r = qkv_qk_rope.h3_qkv_qk_norm_rope.reference(qx, qw, nq, nk, cos, sin)
    torch.testing.assert_close(q_o, q_r, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(k_o, k_r, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(v_o, v_r, atol=3e-2, rtol=3e-2)

    # 4. VAE Attention & VideoToUint8
    aq = torch.randn(1, 256, 32, 64, device=dev, dtype=torch.float16) * 0.2
    ak = torch.randn(1, 256, 32, 64, device=dev, dtype=torch.float16) * 0.2
    av = torch.randn(1, 256, 32, 64, device=dev, dtype=torch.float16) * 0.2
    vae.h3_vae_attention.is_valid(aq, ak, av)
    torch.testing.assert_close(
        vae.h3_vae_attention(aq, ak, av),
        vae.h3_vae_attention.reference(aq, ak, av),
        atol=2e-2,
        rtol=2e-2,
    )
    vid = torch.randn(1, 3, 4, 32, 32, device=dev, dtype=torch.float16)
    vae.h3_vae_video_to_uint8.is_valid(vid, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    u8_o = vae.h3_vae_video_to_uint8(vid, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    u8_r = vae.h3_vae_video_to_uint8.reference(vid, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    assert (u8_o.int() - u8_r.int()).abs().max().item() <= 1

    # 5. U8 VAE Proj+Res+SumSq + RMSNormFromPartialSq, VAE ScaleResRmsNorm, and cuBLASLt pinned BF16 linear
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.kernels import (
        cublaslt_pinned_bf16 as pinned_mod,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.kernels import (
        vae_proj_res_cute as vae_proj_k,
    )

    st_u8 = U8RuntimeState()
    with target_policy_context(TARGET_POLICY), u8_runtime_state_context(st_u8):
        pa = torch.randn(1, 256, 8192, device=dev, dtype=torch.float16) * 0.1
        pw = torch.randn(2048, 8192, device=dev, dtype=torch.float16) * 0.02
        pb = torch.randn(2048, device=dev, dtype=torch.float16) * 0.01
        px_res = torch.randn(1, 256, 2048, device=dev, dtype=torch.float32) * 0.1
        pscale = torch.ones(2048, device=dev, dtype=torch.float32) * 0.5
        pnorm_w = torch.ones(2048, device=dev, dtype=torch.float32)
        proj_lin = torch.nn.Linear(8192, 2048, bias=True, device=dev, dtype=torch.float16)
        proj_lin.weight.data.copy_(pw)
        proj_lin.bias.data.copy_(pb)
        assert vae.h3_vae_proj_res_sumsq.can_use(pa, proj_lin, px_res, pscale, min_rows=1)
        vae_proj_k._compiled_proj.clear()
        vae.h3_vae_proj_res_sumsq.is_valid(pa, pw, pb, px_res, pscale)
        x1_o, ss_o = vae.h3_vae_proj_res_sumsq(pa, pw, pb, px_res, pscale)
        assert len(vae_proj_k._compiled_proj) > 0
        x1_r, ss_r = vae.h3_vae_proj_res_sumsq.reference(pa, pw, pb, px_res, pscale)
        torch.testing.assert_close(x1_o, x1_r, atol=3e-2, rtol=3e-2)
        torch.testing.assert_close(ss_o, ss_r, atol=1e-1, rtol=3e-2)
        assert vae.h3_vae_rmsnorm_from_partial_sq.can_use(x1_o, ss_o, pnorm_w)
        vae_proj_k._compiled_norm.clear()
        m_o = vae.h3_vae_rmsnorm_from_partial_sq(x1_o, ss_o, pnorm_w, 1e-6)
        assert len(vae_proj_k._compiled_norm) > 0
        m_r = vae.h3_vae_rmsnorm_from_partial_sq.reference(x1_o, ss_o, pnorm_w, 1e-6)
        torch.testing.assert_close(m_o, m_r, atol=2e-2, rtol=2e-2)

        pa_2048 = torch.randn(1, 256, 2048, device=dev, dtype=torch.float16) * 0.1
        vae.h3_vae_scale_res_rmsnorm.is_valid(px_res, pa_2048, pscale, pnorm_w, 1e-6)
        sx1_o, sm_o = vae.h3_vae_scale_res_rmsnorm(px_res, pa_2048, pscale, pnorm_w, 1e-6)
        sx1_r, sm_r = vae.h3_vae_scale_res_rmsnorm.reference(px_res, pa_2048, pscale, pnorm_w, 1e-6)
        torch.testing.assert_close(sx1_o, sx1_r, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(sm_o, sm_r, atol=2e-2, rtol=2e-2)

        assert pinned_mod.cublaslt_pinned_bf16_available()
        assert pinned_mod.h3_cublaslt_pin_active(pinned_mod.H3_OUT_PROJ_K, pinned_mod.H3_OUT_PROJ_N)
        pinned_m = 4480
        lx = torch.randn(pinned_m, pinned_mod.H3_OUT_PROJ_K, device=dev, dtype=torch.bfloat16) * 0.1
        lw = (
            torch.randn(
                pinned_mod.H3_OUT_PROJ_N,
                pinned_mod.H3_OUT_PROJ_K,
                device=dev,
                dtype=torch.bfloat16,
            )
            * 0.02
        )
        lo = pinned_mod.cublaslt_pinned_bf16_linear(lx, lw)
        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
        plan = st_u8.cublaslt_plan_cache.get(
            (dev_idx, pinned_m, pinned_mod.H3_OUT_PROJ_N, pinned_mod.H3_OUT_PROJ_K)
        )
        assert plan is not None and not plan.fallback_to_stock, (
            "Expected active pinned cuBLASLt plan for M=4480 out_proj, not F.linear fallback"
        )
        lr = torch.nn.functional.linear(lx.float(), lw.float()).to(torch.bfloat16)
        torch.testing.assert_close(lo, lr, atol=3e-2, rtol=3e-2)
    st_u8.cleanup()


@pytest.mark.cpu_only
def test_u8_text_encoder_graph_off_forward_no_removed_graph_attrs() -> None:
    from types import SimpleNamespace

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u8.text_encoder_tp import (
        MiniMaxH3TensorParallelTextEncoder,
    )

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

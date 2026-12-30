# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig, DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.kernels.vae_swiglu_cute import (
    VAE_SWIGLU_K_DIM,
    VAE_SWIGLU_N_DIM,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.ops import (
    adaln,
    qkv_qk_rope,
    ulysses_qkv,
    vae,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.pipeline import (
    MiniMaxH3Bf16Sm100U4Pipeline,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.runtime_state import (
    U4RuntimeState,
    u4_runtime_state_context,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels.qkv_qk_rope_cute import (
    HEAD_DIM,
    K_DIM,
    N_QKV,
    ROT,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.pipeline import H3PipelineBase
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.visual_gen.args import AttentionConfig, TorchCompileConfig


def _is_sm100() -> bool:
    return torch.cuda.is_available() and get_sm_version() == 100


@pytest.mark.cpu_only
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


@pytest.mark.cpu_only
def test_u4_adaln_qkv_ulysses_and_vae_contracts_and_references() -> None:
    assert adaln.norm_mod.CELLS
    assert qkv_qk_rope.h3_qkv_qk_norm_rope.CELLS
    assert ulysses_qkv.h3_ulysses_p2p_out_overlap.CELLS
    assert vae.h3_vae_gate_up_swiglu.CELLS
    assert vae.h3_vae_attention.CELLS

    # AdaLN FP32-in validation & reference
    x_f32 = torch.randn(1, 8, 16, dtype=torch.float32)
    w = torch.ones(16, dtype=torch.bfloat16)
    mod = torch.zeros(2, 6 * 16, dtype=torch.bfloat16)
    idx = torch.zeros(8, dtype=torch.long)
    adaln.norm_mod_fp32_in.is_valid(x_f32, w, mod, idx, 1e-5, 1, 0)
    with pytest.raises(AssertionError):
        adaln.norm_mod_fp32_in.is_valid(x_f32.to(torch.bfloat16), w, mod, idx, 1e-5, 1, 0)
    x_bf16, norm_out = adaln.norm_mod_fp32_in.reference(x_f32, w, mod, idx, 1e-5, 1, 0)
    assert x_bf16.dtype == torch.bfloat16 and norm_out.shape == x_f32.shape

    # 4-rank Ulysses QKV gather -> out scatter round-trip reference
    per_rank = [
        tuple(torch.randn(1, 3, 8, 4, dtype=torch.bfloat16) for _ in range(3)) for _ in range(4)
    ]
    gathered = [
        ulysses_qkv.ulysses_qkv_all_to_all.reference(per_rank, rank=r, hnd=False)[0]
        for r in range(4)
    ]
    for r in range(4):
        assert gathered[r].shape == (1, 12, 2, 4)
        scattered = ulysses_qkv.h3_ulysses_p2p_out.reference(
            gathered, rank=r, heads_first=False, local_rows=3
        )
        assert torch.equal(scattered, per_rank[r][0])

    # VAE SwiGLU reference uses true FP32 matmul and [up; gate] split
    x = torch.randn(2, 4, 16, dtype=torch.float16)
    weight = torch.randn(32, 16, dtype=torch.float16)
    bias = torch.randn(32, dtype=torch.float16)
    out = vae.h3_vae_gate_up_swiglu.reference(x, weight, bias)
    lin = F.linear(x.float(), weight.float(), bias.float())
    up, gate = lin.chunk(2, dim=-1)
    torch.testing.assert_close(out, (up * F.silu(gate)).to(torch.float16), atol=1e-3, rtol=1e-3)
    with pytest.raises(AssertionError):
        vae.h3_vae_gate_up_swiglu.is_valid(x, weight, bias)

    # VAE unpatchify & uint8 postprocess references
    u_in = torch.randn(1, 4, 3 * 2 * 2 * 2, dtype=torch.float16)
    u_out = vae.h3_vae_unpatchify_fp16.reference(u_in, 1, 2, 2, 3, 2, 2, 2)
    assert u_out.shape == (1, 3, 2, 4, 4) and u_out.dtype == torch.float16
    assert vae.h3_vae_video_to_uint8.can_use(u_out) is False  # CPU rejected


@pytest.mark.cpu_only
def test_u4_single_thread_cpu_ops_and_cached_packing() -> None:
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3 import packing
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4 import (
        pipeline as u4_pipeline,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.target_utils import (
        single_thread_cpu_ops,
    )

    assert u4_pipeline.build_packed_sequence is packing.build_packed_sequence_cached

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


@pytest.mark.cpu_only
def test_u4_runtime_state_isolation_lifecycle_and_cleanup() -> None:
    from unittest.mock import patch

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.runtime_state import (
        U4RuntimeState,
        get_u4_runtime_state,
        u4_runtime_state_context,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels.sdpa_flashinfer_cute import (
        get_active_flashinfer_cute_state,
    )

    assert get_u4_runtime_state() is None
    st_a, st_b = U4RuntimeState(), U4RuntimeState()
    st_a.layer_force_flashinfer.add(3)
    with u4_runtime_state_context(st_a):
        assert get_u4_runtime_state() is st_a
        assert get_active_flashinfer_cute_state() is st_a.flashinfer_state
        with u4_runtime_state_context(st_b):
            assert get_u4_runtime_state() is st_b
            assert get_active_flashinfer_cute_state() is st_b.flashinfer_state
        assert get_u4_runtime_state() is st_a
    assert get_u4_runtime_state() is None
    st_a.cleanup()
    assert not st_a.layer_force_flashinfer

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


@pytest.mark.cpu_only
def test_u4_runtime_state_sleep_preserves_topology_and_restores_tunable() -> None:
    from unittest.mock import MagicMock, patch

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.kernels.dit_attn_cute import (
        _MAX_STATIC_PASS2_SKIP_KV_LEN,
        _can_skip_pass2_for_layer,
    )

    class _FakePinnedMod:
        def __init__(self) -> None:
            self.cleared = 0

        def clear_plans(self) -> None:
            self.cleared += 1

    st = U4RuntimeState()
    pinned_mod = _FakePinnedMod()
    st.groups["ulysses"] = object()  # type: ignore[assignment]
    st.layer_norm_prod_bounds[0] = 100.0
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
    assert st.layer_norm_prod_bounds[0] == 100.0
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

    with u4_runtime_state_context(st):
        assert _can_skip_pass2_for_layer(0, 38144) is True
        assert _can_skip_pass2_for_layer(0, _MAX_STATIC_PASS2_SKIP_KV_LEN + 1) is False
        assert _can_skip_pass2_for_layer(-1, 38144) is False

    st.cleanup(preserve_topology=False)
    assert pinned_mod.cleared == 2
    assert not st.groups
    assert not st.layer_norm_prod_bounds
    assert not st.pinned_modules
    assert not st.tracked_pinned_linears
    assert not st.enabled_hetero_token_groups
    assert not st.runtime_fmha_plans


@pytest.mark.cpu_only
def test_u4_pipeline_cleanup_barriers_before_workspace_clear_and_sleep_keeps_compiled() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    import torch.distributed as dist

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.kernels import (
        ulysses_p2p_scatter,
    )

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

    # Full cleanup must barrier while workspaces and groups are still populated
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

    # Standalone cleanup_ulysses_workspaces syncs CE streams and barriers before clearing workspaces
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

    from contextlib import nullcontext

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4 import (
        pipeline as u4_pipe_mod,
    )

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


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
def test_u4_sm100_cuda_ops_parity_against_reference() -> None:
    torch.manual_seed(2)
    dev = torch.device("cuda")

    # 1. AdaLN norm_mod & norm_mod_fp32_in
    x_f32 = torch.randn(1, 64, 5376, device=dev, dtype=torch.float32) * 0.2
    w = torch.ones(5376, device=dev, dtype=torch.bfloat16)
    mod = torch.randn(2, 6 * 5376, device=dev, dtype=torch.bfloat16) * 0.05
    idx = torch.zeros(64, device=dev, dtype=torch.long)
    x_b, n_o = adaln.norm_mod_fp32_in(x_f32, w, mod, idx, 1e-5, 1, 0)
    x_br, n_r = adaln.norm_mod_fp32_in.reference(x_f32, w, mod, idx, 1e-5, 1, 0)
    assert torch.equal(x_b, x_br)
    torch.testing.assert_close(n_o.float(), n_r.float(), atol=2.5e-2, rtol=2.5e-2)

    # 2. Fused QKV + QK-Norm + RoPE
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

    # 3. VAE Gate+Up+SwiGLU & VAE Attention & VideoToUint8
    vx = torch.randn(1, 256, VAE_SWIGLU_K_DIM, device=dev, dtype=torch.float16) * 0.1
    vw = torch.randn(VAE_SWIGLU_N_DIM, VAE_SWIGLU_K_DIM, device=dev, dtype=torch.float16) * 0.02
    vb = torch.randn(VAE_SWIGLU_N_DIM, device=dev, dtype=torch.float16) * 0.01
    vae.h3_vae_gate_up_swiglu.is_valid(vx, vw, vb)
    sw_o = vae.h3_vae_gate_up_swiglu(vx, vw, vb)
    sw_r = vae.h3_vae_gate_up_swiglu.reference(vx, vw, vb)
    torch.testing.assert_close(sw_o, sw_r, atol=3e-2, rtol=3e-2)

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

    # 4. U4 DiT attention (14 heads per rank), VAE RMSNorm, KF D=64 SDPA, and VAE QKV+QK-Norm+RoPE
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.kernels import (
        dit_attn_cute as u4_dit_attn_k,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.kernels import (
        vae_qkv_qk_rope_cute as u4_vae_qkv_k,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.kernels import (
        vae_sdpa_d64_cute as u4_vae_d64_k,
    )

    st_u4 = U4RuntimeState()
    with u4_runtime_state_context(st_u4):
        dq = torch.randn(1, 2048, 14, 128, device=dev, dtype=torch.bfloat16) * 0.2
        dk = torch.randn(1, 2048, 14, 128, device=dev, dtype=torch.bfloat16) * 0.2
        dv = torch.randn(1, 2048, 14, 128, device=dev, dtype=torch.bfloat16) * 0.2
        assert u4_dit_attn_k.can_use_dit_attn_cute(dq, dk, dv)
        u4_dit_attn_k._compiled.clear()
        do = u4_dit_attn_k.run_dit_attn_cute(dq, dk, dv)
        assert len(u4_dit_attn_k._compiled) > 0
        dr = (
            torch.nn.functional.scaled_dot_product_attention(
                dq.transpose(1, 2).float(),
                dk.transpose(1, 2).float(),
                dv.transpose(1, 2).float(),
            )
            .transpose(1, 2)
            .to(torch.bfloat16)
        )
        torch.testing.assert_close(do, dr, atol=2.5e-2, rtol=2.5e-2)

        rx = torch.randn(1, 256, 2048, device=dev, dtype=torch.float32) * 0.2
        ra = torch.randn(1, 256, 2048, device=dev, dtype=torch.float16) * 0.2
        rs = torch.ones(2048, device=dev, dtype=torch.float32) * 0.5
        rw = torch.ones(2048, device=dev, dtype=torch.float32)
        vae.h3_vae_scale_res_rmsnorm.is_valid(rx, ra, rs, rw, 1e-6)
        x1_o, m_o = vae.h3_vae_scale_res_rmsnorm(rx, ra, rs, rw, 1e-6)
        x1_r, m_r = vae.h3_vae_scale_res_rmsnorm.reference(rx, ra, rs, rw, 1e-6)
        torch.testing.assert_close(x1_o, x1_r, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(m_o, m_r, atol=2e-2, rtol=2e-2)

        assert vae.h3_vae_attention_d64_cute.can_use(aq, ak, av)
        u4_vae_d64_k._VAE_SDPA_D64_COMPILED.clear()
        vae.h3_vae_attention_d64_cute.is_valid(aq, ak, av)
        torch.testing.assert_close(
            vae.h3_vae_attention_d64_cute(aq, ak, av),
            vae.h3_vae_attention_d64_cute.reference(aq, ak, av),
            atol=2e-2,
            rtol=2e-2,
        )
        assert len(u4_vae_d64_k._VAE_SDPA_D64_COMPILED) > 0

        vqx = (
            torch.randn(
                1, vae.VAE_QKV_SEQ_LEN, vae.VAE_QKV_HIDDEN_DIM, device=dev, dtype=torch.float16
            )
            * 0.1
        )
        vqw = (
            torch.randn(
                vae.VAE_QKV_QKV_DIM, vae.VAE_QKV_HIDDEN_DIM, device=dev, dtype=torch.float16
            )
            * 0.02
        )
        vqb = torch.randn(vae.VAE_QKV_QKV_DIM, device=dev, dtype=torch.float16) * 0.01
        vang = torch.linspace(
            0.0, 1.0, vae.VAE_QKV_SEQ_LEN * vae.VAE_QKV_ROTARY_DIM, device=dev, dtype=torch.float32
        ).view(1, vae.VAE_QKV_SEQ_LEN, vae.VAE_QKV_ROTARY_DIM)
        vcos, vsin = torch.cos(vang), torch.sin(vang)
        assert vae.h3_vae_qkv_qk_rope.can_use(
            enabled=True, weight_device=vqw.device, hidden_states=vqx, rotary_emb=(vcos, vsin)
        )
        u4_vae_qkv_k._compiled.clear()
        vae.h3_vae_qkv_qk_rope.is_valid(vqx, vqw, vqb, vcos, vsin)
        vq_o, vk_o, vv_o = vae.h3_vae_qkv_qk_rope(vqx, vqw, vqb, vcos, vsin)
        assert len(u4_vae_qkv_k._compiled) > 0
        vq_r, vk_r, vv_r = vae.h3_vae_qkv_qk_rope.reference(vqx, vqw, vqb, vcos, vsin)
        torch.testing.assert_close(vq_o, vq_r, atol=3e-2, rtol=3e-2)
        torch.testing.assert_close(vk_o, vk_r, atol=3e-2, rtol=3e-2)
        torch.testing.assert_close(vv_o, vv_r, atol=3e-2, rtol=3e-2)
    st_u4.cleanup()


@pytest.mark.cpu_only
def test_u4_text_encoder_graph_off_paths_have_no_removed_graph_attrs() -> None:
    from types import SimpleNamespace

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.text_encoder import (
        MiniMaxH3TensorParallelTextEncoder,
    )

    enc = MiniMaxH3TensorParallelTextEncoder.__new__(MiniMaxH3TensorParallelTextEncoder)
    enc._compiled_tp1_enabled = True
    enc._compiled_tp1_failed = False
    enc.mapping = SimpleNamespace(tp_size=1)
    enc.device = torch.device("cpu")
    assert enc._ensure_compiled_tp1() is None

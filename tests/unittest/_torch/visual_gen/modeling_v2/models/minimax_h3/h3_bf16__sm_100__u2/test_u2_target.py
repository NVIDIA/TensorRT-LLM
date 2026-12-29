# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math

import pytest
import torch

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig, DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.ops import (
    adaln,
    dit_attn,
    dit_attn_online_sfu,
    qkv_qk_rope,
    ulysses_qkv,
    vae,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.pipeline import (
    MiniMaxH3Bf16Sm100U2Pipeline,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.pipeline import H3PipelineBase
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.visual_gen.args import AttentionConfig, TorchCompileConfig


def _is_sm100() -> bool:
    return torch.cuda.is_available() and get_sm_version() == 100


@pytest.mark.cpu_only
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


@pytest.mark.cpu_only
def test_u2_adaln_valid_invalid_and_reference() -> None:
    assert adaln.norm_mod.CELLS
    assert adaln.gate_res_norm_mod.CELLS
    x = torch.randn(1, 8, 16, dtype=torch.bfloat16)
    a = torch.randn(1, 8, 16, dtype=torch.bfloat16)
    w = torch.ones(16, dtype=torch.bfloat16)
    mod = torch.randn(2, 6 * 16, dtype=torch.bfloat16) * 0.1
    idx = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.long)

    adaln.norm_mod.is_valid(x, w, mod, idx, 1e-6, 1, 0, out_dtype=torch.bfloat16)
    with pytest.raises(AssertionError):
        adaln.norm_mod.is_valid(x.float(), w, mod, idx, 1e-6, 1, 0)

    out_nm = adaln.norm_mod.reference(x, w, mod, idx, 1e-6, 1, 0)
    assert out_nm.shape == x.shape and torch.isfinite(out_nm).all()

    adaln.gate_res_norm_mod.is_valid(x, a, w, mod, idx, 1e-6, 2, 4, 3)
    with pytest.raises(AssertionError):
        adaln.gate_res_norm_mod.is_valid(x, a[:, :4, :], w, mod, idx, 1e-6, 2, 4, 3)
    x_new, norm_out = adaln.gate_res_norm_mod.reference(x, a, w, mod, idx, 1e-6, 2, 4, 3)
    assert x_new.shape == x.shape and norm_out.shape == x.shape


@pytest.mark.cpu_only
def test_u2_attention_ulysses_and_vae_contracts_and_references() -> None:
    assert dit_attn.h3_dit_attn_cute.CELLS
    assert dit_attn_online_sfu.h3_dit_attn_online_sfu.CELLS
    assert qkv_qk_rope.h3_qkv_qk_norm_rope_u2_ce.CELLS
    assert ulysses_qkv.ulysses_out_all_to_all.CELLS
    assert vae.h3_vae_rmsnorm.CELLS
    assert vae.h3_vae_attn_cute.CELLS

    q = torch.randn(1, 16, 4, 128, dtype=torch.bfloat16)
    k = torch.randn(1, 16, 4, 128, dtype=torch.bfloat16)
    v = torch.randn(1, 16, 4, 128, dtype=torch.bfloat16)
    assert dit_attn.h3_dit_attn_cute.can_use(q, k, v, enabled=False) is False
    assert dit_attn.h3_dit_attn_cute.can_use(q, k, v, causal=True) is False
    with pytest.raises(AssertionError):
        dit_attn_online_sfu.h3_dit_attn_online_sfu.is_valid(q, k, v)
    with pytest.raises(AssertionError):
        dit_attn_online_sfu.h3_dit_attn_hybrid_poly_sfu.is_valid(q, k, v)
    ref_da = dit_attn.h3_dit_attn_cute.reference(q, k, v, valid_seq_len=12)
    ref_sfu = dit_attn_online_sfu.h3_dit_attn_online_sfu.reference(q, k, v, valid_seq_len=12)
    torch.testing.assert_close(ref_da, ref_sfu, atol=1e-2, rtol=1e-2)

    # Ulysses 2-rank QKV gather -> out scatter round-trip reference
    r0_qkv = tuple(torch.randn(1, 4, 6, 8, dtype=torch.bfloat16) for _ in range(3))
    r1_qkv = tuple(torch.randn(1, 4, 6, 8, dtype=torch.bfloat16) for _ in range(3))
    g0 = ulysses_qkv.ulysses_qkv_all_to_all.reference([r0_qkv, r1_qkv], rank=0, hnd=False)
    g1 = ulysses_qkv.ulysses_qkv_all_to_all.reference([r0_qkv, r1_qkv], rank=1, hnd=False)
    assert g0[0].shape == (1, 8, 3, 8) and g1[0].shape == (1, 8, 3, 8)
    s0 = ulysses_qkv.ulysses_out_all_to_all.reference([g0[0], g1[0]], rank=0)
    s1 = ulysses_qkv.ulysses_out_all_to_all.reference([g0[0], g1[0]], rank=1)
    assert torch.equal(s0, r0_qkv[0]) and torch.equal(s1, r1_qkv[0])

    # VAE attention prescaled_q equivalence
    vq = torch.randn(1, 16, 4, vae.VAE_QKV_HEAD_DIM, dtype=torch.bfloat16) * 0.2
    vk = torch.randn(1, 16, 4, vae.VAE_QKV_HEAD_DIM, dtype=torch.bfloat16) * 0.2
    vv = torch.randn(1, 16, 4, vae.VAE_QKV_HEAD_DIM, dtype=torch.bfloat16) * 0.2
    assert vae.h3_vae_attn_cute.can_use(vq, vk, vv, enabled=False) is False
    with pytest.raises(AssertionError):
        vae.h3_vae_attn_cute.is_valid(vq, vk, vv)
    scale = 1.0 / math.sqrt(vae.VAE_QKV_HEAD_DIM)
    out_plain = vae.h3_vae_attn_cute.reference(vq, vk, vv, softmax_scale=scale, prescaled_q=False)
    out_pre = vae.h3_vae_attn_cute.reference(
        (vq.float() * (scale * math.log2(math.e))).to(torch.bfloat16),
        vk,
        vv,
        prescaled_q=True,
    )
    torch.testing.assert_close(out_plain, out_pre, atol=2e-2, rtol=2e-2)


@pytest.mark.cpu_only
def test_u2_video_vae_defaults_to_fp16_deg3_prescaled() -> None:
    import inspect

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.components import (
        vae as u2_vae_comp,
    )

    assert "cute_1cta_pers_v2_deg3_prescaled" in u2_vae_comp._CUTE_ATTN_BACKEND_ALIASES
    assert "cute_1cta_pers_v2_deg2_prescaled" not in u2_vae_comp._CUTE_ATTN_BACKEND_ALIASES
    assert all(entry[4] == "v2_deg3" for entry in u2_vae_comp._CUTE_ATTN_BACKEND_ALIASES.values())
    src = inspect.getsource(MiniMaxH3Bf16Sm100U2Pipeline.post_load_weights)
    assert "compute_dtype=torch.float16" in src
    assert 'attn_backend="cute_1cta_pers_v2_deg3_prescaled"' in src
    assert "bfloat16" not in src


@pytest.mark.cpu_only
def test_u2_runtime_state_isolation_lifecycle_and_cleanup() -> None:
    from unittest.mock import patch

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.runtime_state import (
        U2RuntimeState,
        get_u2_runtime_state,
        u2_runtime_state_context,
    )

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


@pytest.mark.cpu_only
def test_u2_sleep_drains_before_clearing_caches_and_frees_vae_out_buf() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.pipeline import (
        MiniMaxH3Bf16Sm100U2Pipeline,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.runtime_state import (
        U2RuntimeState,
    )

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

    # Rejected sleep (not enabled) must NOT touch live caches or VAE buffer
    with pytest.raises(RuntimeError):
        pipe.sleep()
    assert pipe.vae._w5_out_buf is not None
    assert "k" in pipe._pinned_staging

    # Valid sleep must clear caches only inside on_drained (not before)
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


@pytest.mark.cpu_only
def test_u2_tiled_vae_and_text_encoder_cleanup_clears_caches() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.components.tiled_vae import (
        TiledAutoencoderKLMiniMaxH3,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.pipeline import (
        MiniMaxH3Bf16Sm100U2Pipeline,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.runtime_state import (
        U2RuntimeState,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.text_encoder_tp import (
        MiniMaxH3TensorParallelTextEncoder,
    )

    vae = TiledAutoencoderKLMiniMaxH3.__new__(TiledAutoencoderKLMiniMaxH3)
    vae._w5_stitch_streams = {torch.device("cpu"): MagicMock()}
    vae._w5_blend_weight_cache = {("k",): (torch.zeros(1), torch.zeros(1))}
    vae._w5_stitch_plan_cache = {("k",): object()}
    vae._w5_tile_map_cache = {("k",): torch.zeros(1)}
    vae._w5_recv_ring_cache = {("k",): (torch.zeros(1), torch.zeros(1))}
    vae._w5_overlap_ring_cache = {("k",): (torch.zeros(1), torch.zeros(1))}
    vae._w5_out_buf = torch.zeros(4)
    vae._w5_out_buf_key = ("k",)
    vae._w8_telem_bufs = (torch.zeros(4), torch.zeros(2, 4))
    vae._w6_last_clip_events = [(object(), object())]
    vae._w6_last_decode_events = (object(), object())
    vae._w8_last_r0_wait_events = [object()]
    vae._modules = {
        "decoder": SimpleNamespace(_cached_rope_tables={"a": 1}, _cached_rope_tables_2d={"b": 2})
    }

    enc = MiniMaxH3TensorParallelTextEncoder.__new__(MiniMaxH3TensorParallelTextEncoder)
    enc._positions_buf = torch.zeros(8, dtype=torch.int32)
    enc._offsets_cache = {8: torch.zeros(2, dtype=torch.int32)}
    enc._prewarmed_modes = {"eager"}

    pipe = MiniMaxH3Bf16Sm100U2Pipeline.__new__(MiniMaxH3Bf16Sm100U2Pipeline)
    torch.nn.Module.__init__(pipe)
    pipe._runtime_state = U2RuntimeState()
    pipe.vae = vae
    pipe.text_encoder = enc
    pipe.transformer = None
    pipe._clear_u2_runtime_caches(preserve_topology=True)

    assert not vae._w5_stitch_streams
    assert not vae._w5_blend_weight_cache
    assert not vae._w5_stitch_plan_cache
    assert not vae._w5_tile_map_cache
    assert not vae._w5_recv_ring_cache
    assert not vae._w5_overlap_ring_cache
    assert vae._w5_out_buf is None
    assert vae._w5_out_buf_key is None
    assert vae._w8_telem_bufs is None
    assert vae._w6_last_clip_events is None
    assert vae._w6_last_decode_events is None
    assert vae._w8_last_r0_wait_events is None
    assert not vae.decoder._cached_rope_tables
    assert not vae.decoder._cached_rope_tables_2d
    assert enc._positions_buf is None
    assert not enc._offsets_cache
    assert not enc._prewarmed_modes

    from unittest.mock import patch

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2 import (
        pipeline as u2_pipe_mod,
    )

    pipe._device = torch.device("cpu")
    pipe.audio_vae = object()  # type: ignore[assignment]
    pipe.offloader = object()  # type: ignore[assignment]
    sentinel_audio = torch.zeros(1)
    with patch.object(u2_pipe_mod, "decode_audio", return_value=sentinel_audio) as mock_da:
        out_audio = pipe._decode_audio(torch.zeros(2, 4), 2)
    assert out_audio is sentinel_audio
    mock_da.assert_called_once()


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
def test_u2_sm100_cuda_ops_parity_against_reference() -> None:
    torch.manual_seed(1)
    dev = torch.device("cuda")

    # 1. AdaLN norm_mod & gate_res_norm_mod
    x = torch.randn(1, 64, 5376, device=dev, dtype=torch.bfloat16) * 0.2
    a = torch.randn(1, 64, 5376, device=dev, dtype=torch.bfloat16) * 0.2
    w = torch.ones(5376, device=dev, dtype=torch.bfloat16)
    mod = torch.randn(2, 6 * 5376, device=dev, dtype=torch.bfloat16) * 0.05
    idx = torch.zeros(64, device=dev, dtype=torch.long)
    out_nm = adaln.norm_mod(x, w, mod, idx, 1e-5, 1, 0)
    ref_nm = adaln.norm_mod.reference(x, w, mod, idx, 1e-5, 1, 0)
    torch.testing.assert_close(out_nm.float(), ref_nm.float(), atol=2.5e-2, rtol=2.5e-2)

    xn, yn = adaln.gate_res_norm_mod(x, a, w, mod, idx, 1e-5, 2, 4, 3)
    xnr, ynr = adaln.gate_res_norm_mod.reference(x, a, w, mod, idx, 1e-5, 2, 4, 3)
    torch.testing.assert_close(xn.float(), xnr.float(), atol=2.5e-2, rtol=2.5e-2)
    torch.testing.assert_close(yn.float(), ynr.float(), atol=2.5e-2, rtol=2.5e-2)

    # 2. DiT attention (28 heads per rank for U2)
    q = torch.randn(1, 256, 28, 128, device=dev, dtype=torch.bfloat16) * 0.25
    k = torch.randn(1, 256, 28, 128, device=dev, dtype=torch.bfloat16) * 0.25
    v = torch.randn(1, 256, 28, 128, device=dev, dtype=torch.bfloat16) * 0.25
    dit_attn.h3_dit_attn_cute.is_valid(q, k, v)
    torch.testing.assert_close(
        dit_attn.h3_dit_attn_cute(q, k, v),
        dit_attn.h3_dit_attn_cute.reference(q, k, v),
        atol=2.5e-2,
        rtol=2.5e-2,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.kernels import (
        dit_attn_online_sfu_cute as sfu_k,
    )

    sfu_k._compiled_sfu.clear()
    sfu_k._compiled_hybrid.clear()
    torch.testing.assert_close(
        dit_attn_online_sfu.h3_dit_attn_online_sfu(q, k, v),
        dit_attn_online_sfu.h3_dit_attn_online_sfu.reference(q, k, v),
        atol=2.5e-2,
        rtol=2.5e-2,
    )
    assert len(sfu_k._compiled_sfu) > 0, (
        "Expected SM100 CuTe Online-SFU kernel dispatch, not SDPA fallback"
    )

    # 3. VAE QKV + persistent CuTe-DSL D=64 attention in stock FP16 (v2_deg3 + prescaled_q)
    dtype = torch.float16
    vx = torch.randn(1, vae.VAE_QKV_SEQ_LEN, vae.VAE_QKV_HIDDEN_DIM, device=dev, dtype=dtype) * 0.1
    vw = torch.randn(vae.VAE_QKV_QKV_DIM, vae.VAE_QKV_HIDDEN_DIM, device=dev, dtype=dtype) * 0.02
    vb = torch.randn(vae.VAE_QKV_QKV_DIM, device=dev, dtype=dtype) * 0.01
    vang = torch.linspace(
        0.0, 1.0, vae.VAE_QKV_SEQ_LEN * vae.VAE_QKV_ROTARY_DIM, device=dev, dtype=torch.float32
    ).view(1, vae.VAE_QKV_SEQ_LEN, vae.VAE_QKV_ROTARY_DIM)
    vcos, vsin = torch.cos(vang), torch.sin(vang)
    vae.h3_vae_qkv_qk_rope.is_valid(vx, vw, vb, vcos, vsin)
    vq, vk, vv = vae.h3_vae_qkv_qk_rope(vx, vw, vb, vcos, vsin)
    vqr, vkr, vvr = vae.h3_vae_qkv_qk_rope.reference(vx, vw, vb, vcos, vsin)
    torch.testing.assert_close(vq, vqr, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(vk, vkr, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(vv, vvr, atol=3e-2, rtol=3e-2)

    vae.h3_vae_attn_cute.is_valid(vq, vk, vv, persistent=True, poly_mode="v2_deg3")
    va = vae.h3_vae_attn_cute(vq, vk, vv, persistent=True, poly_mode="v2_deg3")
    var = vae.h3_vae_attn_cute.reference(vq, vk, vv)
    torch.testing.assert_close(va, var, atol=2.5e-2, rtol=2.5e-2)

    scale = 1.0 / math.sqrt(vae.VAE_QKV_HEAD_DIM)
    vq_pre = (vq.float() * (scale * math.log2(math.e))).to(dtype)
    va_pre = vae.h3_vae_attn_cute(
        vq_pre, vk, vv, persistent=True, poly_mode="v2_deg3", prescaled_q=True
    )
    torch.testing.assert_close(va_pre, var, atol=2.5e-2, rtol=2.5e-2)

    # 4. Hybrid poly+SFU DiT attention (normal + extreme-norm heads, exercising compiled CuTe hybrid kernel)
    def _make_qk_max(qt: torch.Tensor, kt: torch.Tensor) -> torch.Tensor:
        qn = qt.float().norm(dim=-1).amax(dim=(0, 1))
        kn = kt.float().norm(dim=-1).amax(dim=(0, 1))
        q_inf = qt.float().abs().amax(dim=(0, 1, 3))
        k_inf = kt.float().abs().amax(dim=(0, 1, 3))
        return torch.stack((torch.stack((qn, kn)), torch.stack((q_inf, k_inf)))).contiguous()

    qk_max_norm = _make_qk_max(q, k)
    torch.testing.assert_close(
        dit_attn_online_sfu.h3_dit_attn_hybrid_poly_sfu(q, k, v, precomputed_qk_max=qk_max_norm),
        dit_attn_online_sfu.h3_dit_attn_hybrid_poly_sfu.reference(q, k, v),
        atol=2.5e-2,
        rtol=2.5e-2,
    )
    assert len(sfu_k._compiled_hybrid) > 0, (
        "Expected SM100 CuTe Hybrid-Poly+SFU kernel dispatch, not SDPA fallback"
    )
    qh = q.clone()
    kh = k.clone()
    qh[:, :, 0, :] *= 40.0
    kh[:, :, 0, :] *= 40.0
    qk_max_ext = _make_qk_max(qh, kh)
    torch.testing.assert_close(
        dit_attn_online_sfu.h3_dit_attn_hybrid_poly_sfu(qh, kh, v, precomputed_qk_max=qk_max_ext),
        dit_attn_online_sfu.h3_dit_attn_hybrid_poly_sfu.reference(qh, kh, v),
        atol=3e-2,
        rtol=3e-2,
    )

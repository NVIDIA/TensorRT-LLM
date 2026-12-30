# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig, DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u1.ops import (
    dit_attn_cute,
    qkv_qk_rope,
    vae,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u1.pipeline import (
    MiniMaxH3Bf16Sm100U1Pipeline,
    _validate_step_check_flags,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels.qkv_qk_rope_cute import (
    HEAD_DIM,
    K_DIM,
    N_QKV,
    NUM_HEADS,
    ROT,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.packing import (
    build_t2va_timestep_plan_specs,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.pipeline import H3PipelineBase
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.visual_gen.args import AttentionConfig, TorchCompileConfig


def _is_sm100() -> bool:
    return torch.cuda.is_available() and get_sm_version() == 100


@pytest.mark.cpu_only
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


@pytest.mark.cpu_only
def test_u1_t2va_timestep_plan_specs_and_step_check_flags() -> None:
    specs = build_t2va_timestep_plan_specs(
        [1.0, 0.5], [1.0, 0.25], has_default_rows=True, has_audio_rows=True
    )
    assert specs is not None and len(specs) == 2
    assert specs[0] == ([1.0], 0, 0)
    assert specs[1] == ([0.25, 0.5], 1, 0)

    with pytest.raises(RuntimeError, match="all zeros"):
        _validate_step_check_flags([[0, 2]], [0])


@pytest.mark.cpu_only
def test_u1_dit_attn_cute_cells_valid_can_use_and_reference() -> None:
    op = dit_attn_cute.h3_dit_attn_cute
    assert op.CELLS
    q = torch.randn(1, 16, 4, 128, dtype=torch.bfloat16)
    k = torch.randn(1, 12, 4, 128, dtype=torch.bfloat16)
    v = torch.randn(1, 12, 4, 128, dtype=torch.bfloat16)

    with pytest.raises(AssertionError):
        op.is_valid(q, k, v)  # CPU tensors rejected
    with pytest.raises(AssertionError):
        op.is_valid(q.float(), k.float(), v.float())
    with pytest.raises(AssertionError):
        op.is_valid(q, k[:, :, :2, :], v[:, :, :2, :])

    assert op.can_use(enabled=False, q=q, k=k, v=v) is False
    assert (
        op.can_use(
            enabled=True,
            q=q,
            k=k,
            v=v,
            key_padding_mask=torch.ones(1, 12, dtype=torch.bool),
        )
        is False
    )
    assert op.can_use(enabled=True, q=q, k=k, v=v) is False  # CPU tensors rejected

    ref = op.reference(q, k, v)
    expected = (
        F.scaled_dot_product_attention(
            q.transpose(1, 2).float(),
            k.transpose(1, 2).float(),
            v.transpose(1, 2).float(),
        )
        .transpose(1, 2)
        .to(torch.bfloat16)
    )
    torch.testing.assert_close(ref, expected, atol=2e-2, rtol=2e-2)


@pytest.mark.cpu_only
def test_u1_qkv_qk_rope_and_vae_ops_contracts_and_references() -> None:
    qkv_op = qkv_qk_rope.h3_qkv_qk_norm_rope
    assert qkv_op.CELLS
    x = torch.randn(2, K_DIM, dtype=torch.bfloat16)
    w = torch.randn(N_QKV, K_DIM, dtype=torch.bfloat16) * 0.02
    nq = torch.ones(HEAD_DIM, dtype=torch.bfloat16)
    nk = torch.ones(HEAD_DIM, dtype=torch.bfloat16)
    cos = torch.ones(2, ROT, dtype=torch.float32)
    sin = torch.zeros(2, ROT, dtype=torch.float32)

    assert (
        qkv_op.can_use(
            enabled=False,
            weight=w,
            norm_q_weight=nq,
            norm_k_weight=nk,
            hidden_states=x.unsqueeze(0),
            rotary_emb=(cos, sin),
        )
        is False
    )
    assert (
        qkv_op.can_use(
            enabled=True,
            weight=w,
            norm_q_weight=nq,
            norm_k_weight=nk,
            hidden_states=x.unsqueeze(0),
            rotary_emb=None,
        )
        is False
    )
    with pytest.raises(AssertionError):
        qkv_op.is_valid(x, w, nq, nk, cos, sin)
    q_ref, k_ref, v_ref = qkv_op.reference(x, w, nq, nk, cos, sin)
    assert q_ref.shape == (2, NUM_HEADS * HEAD_DIM)
    assert k_ref.shape == q_ref.shape and v_ref.shape == q_ref.shape
    assert torch.isfinite(q_ref).all() and torch.isfinite(v_ref).all()

    assert vae.h3_vae_qkv_qk_rope.CELLS
    assert vae.h3_vae_attn.CELLS
    assert vae.h3_vae_rmsnorm.CELLS
    assert vae.h3_vae_swiglu.CELLS
    assert vae.h3_vae_pixel_to_uint8.CELLS
    assert (
        vae.h3_vae_qkv_qk_rope.can_use(
            enabled=False,
            weight_device=torch.device("cpu"),
            hidden_states=torch.zeros(1, 4, vae.VAE_QKV_HIDDEN_DIM, dtype=torch.float16),
            rotary_emb=None,
        )
        is False
    )
    with pytest.raises(AssertionError):
        vae.h3_vae_rmsnorm.is_valid(torch.ones(2, 16, dtype=torch.float16), torch.ones(16), 1e-6)

    video = torch.tensor([0.0, 0.5, -1.0], dtype=torch.float16).view(1, 3, 1, 1, 1)
    out_u8 = vae.h3_vae_pixel_to_uint8.reference(video, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    assert out_u8.dtype == torch.uint8 and out_u8.shape == (1, 1, 1, 1, 3)
    assert out_u8[0, 0, 0, 0].tolist() == [128, 191, 0]

    y = torch.randn(2, 8, 16, dtype=torch.float16)
    sw = vae.h3_vae_swiglu.reference(y)
    up, gate = y.float().chunk(2, dim=-1)
    torch.testing.assert_close(sw, (up * F.silu(gate)).to(torch.float16), atol=1e-3, rtol=1e-3)


@pytest.mark.cpu_only
def test_u1_runtime_state_isolation_lifecycle_and_cleanup() -> None:
    from unittest.mock import patch

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u1.runtime_state import (
        U1RuntimeState,
        get_u1_runtime_state,
        u1_runtime_state_context,
    )

    assert get_u1_runtime_state() is None
    st_a, st_b = U1RuntimeState(), U1RuntimeState()
    st_a.adaln_plan_cache[("k",)] = ["v"]
    with u1_runtime_state_context(st_a):
        assert get_u1_runtime_state() is st_a
        with u1_runtime_state_context(st_b):
            assert get_u1_runtime_state() is st_b
        assert get_u1_runtime_state() is st_a
    assert get_u1_runtime_state() is None
    st_a.cleanup()
    assert not st_a.adaln_plan_cache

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


@pytest.mark.cpu_only
def test_u1_sleep_clears_caches_only_after_drain() -> None:
    from types import SimpleNamespace

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u1.runtime_state import (
        U1RuntimeState,
    )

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


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
def test_u1_sm100_cuda_ops_parity_against_reference() -> None:
    torch.manual_seed(0)
    dev = torch.device("cuda")

    # 1. DiT attention
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u1.kernels import (
        dit_attn_cute as dit_attn_k,
    )

    q = torch.randn(1, 256, 56, 128, device=dev, dtype=torch.bfloat16) * 0.25
    k = torch.randn(1, 256, 56, 128, device=dev, dtype=torch.bfloat16) * 0.25
    v = torch.randn(1, 256, 56, 128, device=dev, dtype=torch.bfloat16) * 0.25
    dit_attn_k._compiled.clear()
    dit_attn_cute.h3_dit_attn_cute.is_valid(q, k, v)
    out = dit_attn_cute.h3_dit_attn_cute(q, k, v)
    assert len(dit_attn_k._compiled) > 0, (
        "Expected SM100 u1 CuTe DiT attention kernel dispatch, not SDPA fallback"
    )
    ref = dit_attn_cute.h3_dit_attn_cute.reference(q, k, v)
    torch.testing.assert_close(out, ref, atol=2.5e-2, rtol=2.5e-2)

    # 2. Fused QKV + QK-Norm + RoPE
    x = torch.randn(128, K_DIM, device=dev, dtype=torch.bfloat16) * 0.1
    w = torch.randn(N_QKV, K_DIM, device=dev, dtype=torch.bfloat16) * 0.02
    nq = torch.ones(HEAD_DIM, device=dev, dtype=torch.bfloat16)
    nk = torch.ones(HEAD_DIM, device=dev, dtype=torch.bfloat16)
    ang = torch.linspace(0.0, 1.0, 128 * ROT, device=dev, dtype=torch.float32).view(128, ROT)
    cos, sin = torch.cos(ang), torch.sin(ang)
    qkv_qk_rope.h3_qkv_qk_norm_rope.is_valid(x, w, nq, nk, cos, sin)
    q_o, k_o, v_o = qkv_qk_rope.h3_qkv_qk_norm_rope(x, w, nq, nk, cos, sin)
    q_r, k_r, v_r = qkv_qk_rope.h3_qkv_qk_norm_rope.reference(x, w, nq, nk, cos, sin)
    torch.testing.assert_close(q_o, q_r, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(k_o, k_r, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(v_o, v_r, atol=3e-2, rtol=3e-2)

    # 3. VAE QKV + RoPE, RMSNorm, SwiGLU, pixel_to_uint8
    vx = (
        torch.randn(1, vae.VAE_QKV_SEQ_LEN, vae.VAE_QKV_HIDDEN_DIM, device=dev, dtype=torch.float16)
        * 0.1
    )
    vw = (
        torch.randn(vae.VAE_QKV_QKV_DIM, vae.VAE_QKV_HIDDEN_DIM, device=dev, dtype=torch.float16)
        * 0.02
    )
    vb = torch.randn(vae.VAE_QKV_QKV_DIM, device=dev, dtype=torch.float16) * 0.01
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

    vae.h3_vae_attn.is_valid(vq, vk, vv)
    va_o = vae.h3_vae_attn(vq, vk, vv)
    va_r = vae.h3_vae_attn.reference(vq, vk, vv)
    torch.testing.assert_close(va_o, va_r, atol=2e-2, rtol=2e-2)

    vid = torch.randn(1, 3, 4, 32, 32, device=dev, dtype=torch.float16)
    vae.h3_vae_pixel_to_uint8.is_valid(vid, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    u8_o = vae.h3_vae_pixel_to_uint8(vid, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    u8_r = vae.h3_vae_pixel_to_uint8.reference(vid, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    assert (u8_o.int() - u8_r.int()).abs().max().item() <= 1

    # 4. DiT FFN SwiGLU, GEMM+Gated-Residual persistent, and Video VAE FFN CuTe
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u1.kernels import (
        ffn_swiglu_cute as ffn_mod,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u1.kernels import (
        gemm_gated_res_cute as ggr_cute_mod,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u1.kernels import (
        gemm_gated_res_persistent as persistent_mod,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u1.kernels import (
        vae_ffn_cute as vffn_mod,
    )

    assert ffn_mod.ffn_swiglu_cute_available()
    ffn_mod._compiled.clear()
    fx = torch.randn(256, 5376, device=dev, dtype=torch.bfloat16) * 0.1
    fw = torch.randn(28672, 5376, device=dev, dtype=torch.bfloat16) * 0.02
    ffn_out = ffn_mod.ffn_swiglu_cute_fast(fx, fw)
    assert len(ffn_mod._compiled) > 0, (
        "Expected SM100 u1 CuTe FFN SwiGLU fast kernel dispatch, not fallback"
    )
    f_lin = torch.nn.functional.linear(fx.float(), fw.float())
    f_g, f_u = f_lin.chunk(2, dim=-1)
    fr = (torch.nn.functional.silu(f_g) * f_u).to(torch.bfloat16)
    torch.testing.assert_close(ffn_out, fr, atol=4e-2, rtol=4e-2)

    assert persistent_mod.gemm_gated_res_persistent_available(dev)
    persistent_mod._COMPILED_PERSISTENT.clear()
    for k_dim in (persistent_mod.TO_OUT_K_DIM, persistent_mod.DOWN_PROJ_K_DIM):
        gx = torch.randn(256, k_dim, device=dev, dtype=torch.bfloat16) * 0.1
        gw = torch.randn(persistent_mod.N_DIM, k_dim, device=dev, dtype=torch.bfloat16) * 0.02
        gres = torch.randn(256, persistent_mod.N_DIM, device=dev, dtype=torch.bfloat16) * 0.1
        ggate = torch.randn(2, persistent_mod.N_DIM, device=dev, dtype=torch.bfloat16) * 0.1
        gidx = torch.zeros(256, device=dev, dtype=torch.int32)
        go = persistent_mod.h3_gemm_gated_res_persistent(gx, gw, gres, ggate, gidx)
        gr = (
            gres.float() + ggate[gidx].float() * torch.nn.functional.linear(gx.float(), gw.float())
        ).to(torch.bfloat16)
        torch.testing.assert_close(go, gr, atol=4e-2, rtol=4e-2)
    assert len(persistent_mod._COMPILED_PERSISTENT) > 0

    # 4b. DiT down_proj GEMM+Gated-Residual CuTe (K=14336)
    assert ggr_cute_mod.gemm_gated_res_cute_available()
    ggr_cute_mod._compiled.clear()
    dx = torch.randn(256, 14336, device=dev, dtype=torch.bfloat16) * 0.1
    dw = torch.randn(5376, 14336, device=dev, dtype=torch.bfloat16) * 0.02
    dres = torch.randn(256, 5376, device=dev, dtype=torch.bfloat16) * 0.1
    dgate = torch.randn(2, 5376, device=dev, dtype=torch.bfloat16) * 0.1
    didx = torch.zeros(256, device=dev, dtype=torch.int32)
    do_c = ggr_cute_mod.gemm_gated_res_cute(dx, dw, dres, dgate, didx)
    assert len(ggr_cute_mod._compiled) > 0, (
        "Expected SM100 u1 CuTe gemm_gated_res_cute dispatch at K=14336, not fallback"
    )
    dr_c = (
        dres.float() + dgate[didx].float() * torch.nn.functional.linear(dx.float(), dw.float())
    ).to(torch.bfloat16)
    torch.testing.assert_close(do_c, dr_c, atol=4e-2, rtol=4e-2)

    assert vffn_mod.vae_ffn_cute_available()
    vffn_mod._compiled.clear()
    vfx = torch.randn(1, 256, vffn_mod.VAE_FFN_K_DIM, device=dev, dtype=torch.float16) * 0.1
    vfw = (
        torch.randn(vffn_mod.VAE_FFN_N_DIM, vffn_mod.VAE_FFN_K_DIM, device=dev, dtype=torch.float16)
        * 0.02
    )
    vfb = torch.randn(vffn_mod.VAE_FFN_N_DIM, device=dev, dtype=torch.float16) * 0.01
    vfo = vffn_mod.apply_vae_ffn_cute(vfx, vfw, vfb, gate_first=False)
    assert len(vffn_mod._compiled) > 0
    vf_lin = torch.nn.functional.linear(vfx.float(), vfw.float(), vfb.float())
    vf_u, vf_g = vf_lin.chunk(2, dim=-1)
    vfr = (vf_u * torch.nn.functional.silu(vf_g)).to(torch.float16)
    torch.testing.assert_close(vfo, vfr, atol=3e-2, rtol=3e-2)

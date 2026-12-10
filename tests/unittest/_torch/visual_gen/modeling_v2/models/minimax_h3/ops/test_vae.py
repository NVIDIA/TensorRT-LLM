# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig, DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.vae import (
    _prepare_audio_vae_decoder,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_pipeline import (
    pipeline as h3_pipeline,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_pipeline.pipeline import (
    MiniMaxH3Pipeline,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels import (
    vae_qkv_qk_rope_cute as vae_qkv_cute_module,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels.vae_qkv_qk_rope_cute import (
    VAE_QKV_EPS,
    VAE_QKV_HEAD_DIM,
    VAE_QKV_HIDDEN_DIM,
    VAE_QKV_NUM_HEADS,
    VAE_QKV_QKV_DIM,
    VAE_QKV_ROTARY_DIM,
    VAE_QKV_SEQ_LEN,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.vae import (
    h3_vae_qk_norm_rope,
    h3_vae_qkv_qk_rope,
    h3_vae_rmsnorm,
    h3_vae_scale_res_add,
    h3_vae_scale_res_rmsnorm,
    h3_vae_swiglu,
)
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.visual_gen.args import AttentionConfig, CpuOffloadConfig


@pytest.mark.cpu_only
def test_prepare_audio_vae_decoder_folds_weight_norm_bit_exact():
    conv = torch.nn.utils.weight_norm(torch.nn.Conv1d(4, 4, kernel_size=3, padding=1))
    x = torch.randn(1, 4, 16)
    expected = conv(x).detach()
    removed = _prepare_audio_vae_decoder(conv)
    assert removed == 1
    assert not hasattr(conv, "weight_g") and not hasattr(conv, "weight_v")
    actual = conv(x).detach()
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("modern", [False, True], ids=["legacy", "parametrizations"])
def test_post_load_audio_offload_preserves_cuda_weight_norm(
    monkeypatch: pytest.MonkeyPatch, modern: bool
) -> None:
    torch.manual_seed(67)
    normalize = (
        torch.nn.utils.parametrizations.weight_norm if modern else torch.nn.utils.weight_norm
    )
    audio = normalize(torch.nn.Conv1d(17, 64, kernel_size=7, bias=False))
    reference = normalize(torch.nn.Conv1d(17, 64, kernel_size=7, bias=False).cuda())
    reference.load_state_dict(audio.state_dict())
    inputs = torch.randn(1, 17, 16, device="cuda")
    with torch.no_grad():
        expected = reference(inputs)
        expected_weight = reference.weight.detach().clone()
    monkeypatch.setattr(
        h3_pipeline,
        "MiniMaxH3Transformer3DModel",
        lambda *args, **kwargs: torch.nn.Linear(2, 2, bias=False),
    )
    config = DiffusionPipelineConfig(
        model_configs={"transformer": DiffusionModelConfig(pretrained_config=SimpleNamespace())},
        device="cuda",
        attention=AttentionConfig(backend="VANILLA"),
        cpu_offload_config=CpuOffloadConfig(enable=True, stages=["audio_vae"]),
    )
    pipeline = MiniMaxH3Pipeline(config)
    pipeline.audio_vae = audio
    transfer = torch.Tensor.to
    transferred = 0
    parameters = list(audio.parameters())

    def reject_later_transfer(
        tensor: torch.Tensor, *args: object, **kwargs: object
    ) -> torch.Tensor:
        nonlocal transferred
        if (
            any(tensor is parameter for parameter in parameters)
            and tensor.device.type == "cpu"
            and args
            and isinstance(args[0], torch.device)
            and args[0].type == "cuda"
        ):
            transferred += 1
            if transferred == 2:
                raise RuntimeError("audio transfer interrupted")
        return transfer(tensor, *args, **kwargs)

    with monkeypatch.context() as partial:
        partial.setattr(torch.Tensor, "to", reject_later_transfer)
        with pytest.raises(RuntimeError, match="audio transfer interrupted"):
            pipeline.post_load_weights()
    assert transferred == 2
    assert all(parameter.device.type == "cpu" for parameter in audio.parameters())
    pipeline.post_load_weights()
    assert not torch.nn.utils.parametrize.is_parametrized(audio, "weight")
    assert audio.weight.device.type == "cpu"
    audio.cuda()
    torch.testing.assert_close(audio.weight, expected_weight, rtol=0, atol=0)
    with torch.no_grad():
        torch.testing.assert_close(audio(inputs), expected, rtol=0, atol=0)


@pytest.mark.cpu_only
def test_h3_vae_qkv_qk_rope_guards_reject_invalid_module_or_inputs(monkeypatch):
    monkeypatch.setattr(h3_vae_qkv_qk_rope, "available", lambda: True)
    bad_attn = SimpleNamespace(
        heads=VAE_QKV_NUM_HEADS - 1,
        dim_head=VAE_QKV_HEAD_DIM,
        to_qkv=SimpleNamespace(
            weight=torch.empty((VAE_QKV_QKV_DIM, VAE_QKV_HIDDEN_DIM), dtype=torch.float16),
            bias=torch.empty((VAE_QKV_QKV_DIM,), dtype=torch.float16),
        ),
        norm_q=SimpleNamespace(eps=VAE_QKV_EPS),
        norm_k=SimpleNamespace(eps=VAE_QKV_EPS),
    )
    assert not h3_vae_qkv_qk_rope.supports_module(bad_attn)
    x = torch.empty((1, VAE_QKV_SEQ_LEN, VAE_QKV_HIDDEN_DIM), dtype=torch.float16)
    cos = torch.empty((1, VAE_QKV_SEQ_LEN, VAE_QKV_ROTARY_DIM), dtype=torch.float32)
    assert not h3_vae_qkv_qk_rope.can_use(
        enabled=True,
        weight_device=torch.device("cpu"),
        hidden_states=x,
        rotary_emb=(cos, cos),
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 100,
    reason="MiniMax-H3 Video VAE CuTe-DSL QKV requires SM100",
)
@pytest.mark.parametrize("cell", h3_vae_qkv_qk_rope.CELLS, ids=lambda cell: cell.why)
def test_h3_vae_qkv_qk_rope_matches_reference(cell, monkeypatch):
    batch = cell.spec["batch"]
    gen = torch.Generator(device="cuda").manual_seed(17)
    x = torch.randn(
        (batch, VAE_QKV_SEQ_LEN, VAE_QKV_HIDDEN_DIM),
        dtype=torch.float16,
        device="cuda",
        generator=gen,
    )
    w = (
        torch.randn(
            (VAE_QKV_QKV_DIM, VAE_QKV_HIDDEN_DIM),
            dtype=torch.float16,
            device="cuda",
            generator=gen,
        )
        * VAE_QKV_HIDDEN_DIM**-0.5
    )
    b = torch.randn((VAE_QKV_QKV_DIM,), dtype=torch.float16, device="cuda", generator=gen) * 0.1
    ang = torch.randn(
        (batch, VAE_QKV_SEQ_LEN, VAE_QKV_ROTARY_DIM),
        dtype=torch.float32,
        device="cuda",
        generator=gen,
    )
    cos, sin = torch.cos(ang).contiguous(), torch.sin(ang).contiguous()
    cute_calls = 0
    orig_run = vae_qkv_cute_module._run_vae_qkv_qk_rope_cute

    def _spy_run(*args, **kwargs):
        nonlocal cute_calls
        result = orig_run(*args, **kwargs)
        cute_calls += 1
        return result

    monkeypatch.setattr(vae_qkv_cute_module, "_run_vae_qkv_qk_rope_cute", _spy_run)
    assert h3_vae_qkv_qk_rope.available(x.device)
    h3_vae_qkv_qk_rope.is_valid(x, w, b, cos, sin)
    q, k, v = h3_vae_qkv_qk_rope(x, w, b, cos, sin)
    assert cute_calls == 1
    q_ref, k_ref, v_ref = h3_vae_qkv_qk_rope.reference(x, w, b, cos, sin)
    torch.testing.assert_close(q, q_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(k, k_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(v, v_ref, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton VAE ops")
@pytest.mark.parametrize("cell", h3_vae_qk_norm_rope.CELLS, ids=lambda cell: cell.why)
def test_h3_vae_qk_norm_rope_matches_reference(cell):
    batch, seq_len, num_heads = (
        cell.spec["batch"],
        cell.spec["seq_len"],
        cell.spec["num_heads"],
    )
    gen = torch.Generator(device="cuda").manual_seed(19)
    qkv = torch.randn(
        (batch, seq_len, 3 * num_heads * VAE_QKV_HEAD_DIM),
        dtype=torch.float16,
        device="cuda",
        generator=gen,
    )
    ang = torch.randn(
        (seq_len, VAE_QKV_ROTARY_DIM), dtype=torch.float32, device="cuda", generator=gen
    )
    cos, sin = torch.cos(ang).contiguous(), torch.sin(ang).contiguous()
    h3_vae_qk_norm_rope.is_valid(qkv, cos, sin, VAE_QKV_EPS, num_heads, VAE_QKV_HEAD_DIM)
    q, k = h3_vae_qk_norm_rope(qkv, cos, sin, VAE_QKV_EPS, num_heads, VAE_QKV_HEAD_DIM)
    q_ref, k_ref = h3_vae_qk_norm_rope.reference(
        qkv, cos, sin, VAE_QKV_EPS, num_heads, VAE_QKV_HEAD_DIM
    )
    torch.testing.assert_close(q, q_ref, rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(k, k_ref, rtol=2e-3, atol=2e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton VAE norms")
@pytest.mark.parametrize("cell", h3_vae_scale_res_rmsnorm.CELLS, ids=lambda cell: cell.why)
def test_h3_vae_scale_res_rmsnorm_add_and_rmsnorm_match_reference(cell):
    rows, hidden = cell.spec["rows"], cell.spec["hidden"]
    gen = torch.Generator(device="cuda").manual_seed(23)
    x = torch.randn((rows, hidden), dtype=torch.float32, device="cuda", generator=gen)
    a = torch.randn((rows, hidden), dtype=torch.float16, device="cuda", generator=gen)
    scale = torch.randn((hidden,), dtype=torch.float32, device="cuda", generator=gen) * 0.1
    w = 1.0 + 0.25 * torch.randn((hidden,), dtype=torch.float32, device="cuda", generator=gen)
    h3_vae_scale_res_rmsnorm.is_valid(x, a, scale, w, 1e-6)
    x1, norm = h3_vae_scale_res_rmsnorm(x, a, scale, w, 1e-6)
    x1_ref, norm_ref = h3_vae_scale_res_rmsnorm.reference(x, a, scale, w, 1e-6)
    torch.testing.assert_close(x1, x1_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(norm, norm_ref, rtol=2e-3, atol=2e-3)

    h3_vae_scale_res_add.is_valid(x, a, scale)
    add_out = h3_vae_scale_res_add(x, a, scale)
    add_ref = h3_vae_scale_res_add.reference(x, a, scale)
    torch.testing.assert_close(add_out, add_ref, rtol=1e-4, atol=1e-4)

    h3_vae_rmsnorm.is_valid(x, w, 1e-6)
    n_only = h3_vae_rmsnorm(x, w, 1e-6)
    n_ref = h3_vae_rmsnorm.reference(x, w, 1e-6)
    torch.testing.assert_close(n_only, n_ref, rtol=2e-3, atol=2e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton VAE SwiGLU")
@pytest.mark.parametrize("cell", h3_vae_swiglu.CELLS, ids=lambda cell: cell.why)
def test_h3_vae_swiglu_matches_reference(cell):
    rows, intermediate = cell.spec["rows"], cell.spec["intermediate"]
    y = torch.randn((rows, 2 * intermediate), dtype=torch.float16, device="cuda")
    h3_vae_swiglu.is_valid(y)
    actual = h3_vae_swiglu(y)
    expected = h3_vae_swiglu.reference(y)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)

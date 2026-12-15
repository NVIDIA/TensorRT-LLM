# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""cuBLASLt block-scaled MXFP8 ctx GEMM tests for Kimi K3.1 SM103 DEP NVFP4."""

from importlib import import_module
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm.mapping import Mapping

_PKG = "tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep"
nvm = import_module(f"{_PKG}.modeling")
cm = import_module(f"{_PKG}.ops.gemm.ctx_cublas_mxfp8")


def _sm103():
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)


@pytest.mark.cpu_only
@pytest.mark.parametrize("ep", [2, 4, 5])
def test_frozen_context_attention_scope(monkeypatch: pytest.MonkeyPatch, ep: int) -> None:
    pp_prefill = nvm.pp_prefill
    config = dict(
        mapping=Mapping(
            world_size=4 * ep, tp_size=ep, pp_size=4, moe_ep_size=ep, enable_attention_dp=True
        ),
        sparse_attention_config=SimpleNamespace(indexer_k_dtype="fp8"),
        moe_load_balancer=None,
        use_cuda_graph=False,
        max_num_tokens=8192,
    )
    monkeypatch.setattr(pp_prefill, "disagg_role", lambda: "context")
    if ep == 5:
        monkeypatch.delenv("TRTLLM_K31_PP_EP5_ATTENTION", raising=False)
        assert not pp_prefill.uses_pp4_attention(SimpleNamespace(**config))
        monkeypatch.setenv("TRTLLM_K31_PP_EP5_ATTENTION", "1")
    assert pp_prefill.uses_pp4_attention(SimpleNamespace(**config))
    for change in (
        {"max_num_tokens": 4096},
        {"use_cuda_graph": True},
        {"moe_load_balancer": object()},
        {"sparse_attention_config": None},
        {"sparse_attention_config": SimpleNamespace()},
        {"sparse_attention_config": SimpleNamespace(indexer_k_dtype="fp4")},
        {"mapping": Mapping(world_size=ep, tp_size=ep, moe_ep_size=ep, enable_attention_dp=True)},
    ):
        assert not pp_prefill.uses_pp4_attention(SimpleNamespace(**(config | change)))
    monkeypatch.setattr(pp_prefill, "disagg_role", lambda: "generation")
    assert not pp_prefill.uses_pp4_attention(SimpleNamespace(**config))


def test_kda_prefill_mxfp8_packed_gate() -> None:
    if not _sm103():
        pytest.skip("requires SM103")
    tokens, heads, width = 257, 96, 128
    layer = SimpleNamespace(
        _k31_fz1_gnq_step=True,
        _tray_rows=None,
        _tray_o_weight=None,
        _o_allreduce=None,
        _fz1_gnq_logged=True,
        _pp_packed_gnq=False,
        num_heads=heads,
        head_dim=width,
        proj_size=heads * width,
        o_norm=SimpleNamespace(
            weight=torch.linspace(0.5, 1.5, width, device="cuda", dtype=torch.bfloat16),
            variance_epsilon=1e-5,
        ),
    )
    gen = torch.Generator(device="cuda").manual_seed(393)
    packed = torch.randn(tokens, 4 * layer.proj_size, generator=gen, device="cuda").bfloat16()
    gate = packed[:, 3 * layer.proj_size :].unsqueeze(0)
    core = packed[:, : layer.proj_size].contiguous().view(1, tokens, heads, width)
    kda = nvm.K31Nvfp4DepKDALinearAttention
    assert kda._fz1_gnq_applies(layer, core, gate)
    assert not kda._fz1_gnq_applies(layer, core, packed[:, ::4].unsqueeze(0))
    actual = kda._fz1_output_gate_mxfp8(layer, core, gate)
    normal = nvm.rms_norm_gated_token_major(
        core.view(-1, width),
        gate.view(tokens, heads, width),
        layer.o_norm.weight,
        layer.o_norm.variance_epsilon,
        gate_activation="sigmoid",
        large_context=True,
    )
    expected = cm.mxfp8_quantize_activation(normal.view(tokens, -1))
    for result, ref in zip(actual, expected, strict=True):
        assert torch.equal(result.view(torch.uint8), ref.view(torch.uint8))


@pytest.mark.cpu_only
def test_pp4_ep5_context_post_load_prewarms_all_stage_kernels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import Mock

    ep5 = Mapping(
        world_size=20, rank=15, tp_size=5, pp_size=4, moe_ep_size=5, enable_attention_dp=True
    )
    cfg = SimpleNamespace(
        mapping=ep5,
        moe_load_balancer=None,
        max_num_tokens=8192,
        use_cuda_graph=False,
        sparse_attention_config=SimpleNamespace(indexer_k_dtype="fp8"),
    )
    model = torch.nn.Module()
    model._hidden_size = 7168
    model._pp_layer_indices = list(range(72, 93))
    model._attn_res_block_size = 12
    model._pp_prefill_mix = False
    model._pp_shared_mx = False

    mla = object.__new__(nvm.K31MLA)
    torch.nn.Module.__init__(mla)
    mla._fuse_pp4_prefill_query = False
    model.mla = mla

    situ = object.__new__(nvm.K31Nvfp4Mxfp8SituMLP)
    torch.nn.Module.__init__(situ)
    situ._situ_table = torch.empty(16, dtype=torch.float32)
    model.situ = situ

    worker = object.__new__(nvm.K31Nvfp4DepDSparkWorker)
    worker.spec_config = SimpleNamespace(max_draft_len=5)
    worker.force_num_accepted_tokens = 2.81

    monkeypatch.delenv("TRTLLM_K31_PP_EP5_ATTENTION", raising=False)
    monkeypatch.setattr(nvm, "disagg_role", lambda: "context")
    monkeypatch.setattr(nvm.pp_prefill, "disagg_role", lambda: "context")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert not nvm.pp_prefill.is_pp4_context(ep5)
    assert not nvm.pp_prefill.uses_pp4_attention(cfg)

    m_accept = Mock()
    m_ar = Mock()
    m_pers = Mock()
    m_mla = Mock()
    m_topk = Mock()
    m_situ = Mock()
    m_ctx = Mock()
    monkeypatch.setattr(nvm.jit_prewarm, "prewarm_pp_dspark_accept", m_accept)
    monkeypatch.setattr(nvm.jit_prewarm, "prewarm_pp_attn_res", m_ar)
    monkeypatch.setattr(nvm.jit_prewarm, "prewarm_pp_persistent_post_add", m_pers)
    monkeypatch.setattr(nvm.jit_prewarm, "prewarm_pp_single_row_mla", m_mla)
    monkeypatch.setattr(nvm.jit_prewarm, "prewarm_pp_indexer_topk", m_topk)
    monkeypatch.setattr(nvm.jit_prewarm, "prewarm_pp_shared_situ", m_situ)
    monkeypatch.setattr(nvm.pp_runtime, "prewarm_pp_context_kernels", m_ctx)

    target = SimpleNamespace(model_config=cfg, model=model, spec_worker=worker)
    nvm.ModelingV2KimiK31ProNvfp4Sm103Dep.post_load_weights(target)

    m_accept.assert_called_once_with(5, 2.81)
    m_ar.assert_called_once_with(model._pp_layer_indices, 12, warm_coefficients=True)
    m_pers.assert_called_once_with(model._pp_layer_indices, 12)
    m_mla.assert_called_once_with(mla)
    m_topk.assert_called_once()
    m_situ.assert_called_once_with(situ._situ_table, warm_bf16=True)
    assert m_ctx.call_args.kwargs["pp4_prefill_max_rows"] == 8192


@pytest.mark.parametrize(("draft_len", "forced", "base"), [(5, 2.81, 3), (7, 3.16, 4)])
def test_pp_dspark_fractional_accept_prewarm(
    monkeypatch: pytest.MonkeyPatch, draft_len: int, forced: float, base: int
) -> None:
    if not _sm103():
        pytest.skip("requires SM103")
    from tensorrt_llm._torch.speculative import fused_accept

    strict_accept = fused_accept.fused_strict_accept
    dtypes = []

    def check(target, draft, num_contexts, batch_size, force):
        dtypes.append(target.dtype)
        assert draft.shape == (0, draft_len)
        assert force[:2] == (base, draft_len + 1)
        assert force[2] == pytest.approx(forced - (base - 1))
        tokens, counts = strict_accept(target, draft, num_contexts, batch_size, force)
        assert counts.item() == 1 and tokens[0, 0].item() == target.item()
        return tokens, counts

    monkeypatch.setattr(fused_accept, "fused_strict_accept", check)
    rng = torch.cuda.get_rng_state()
    for value in (None, 0.0, float(base), float(draft_len), forced):
        nvm.jit_prewarm.prewarm_pp_dspark_accept(draft_len, value)
    assert dtypes == [torch.int32, torch.int64]
    assert torch.equal(rng, torch.cuda.get_rng_state())


def test_bf16_situ_table_matches_direct_quantization() -> None:
    if not _sm103():
        pytest.skip("requires SM103")
    device = torch.device("cuda", torch.cuda.current_device())
    # Cover every BF16 operand, including signed zero, subnormals, infinities and NaNs.
    bits = torch.arange(129 * 512, device=device, dtype=torch.int32)
    gate = bits.to(torch.int16).view(torch.bfloat16).view(129, 512)
    up = (bits * 40503 + 17).to(torch.int16).view(torch.bfloat16).view_as(gate)
    x = torch.cat((gate, up), dim=1)
    table = cm.prepare_bf16_situ_table(device, 4.0, 25.0)
    ref = cm.situ_and_mul_mxfp8(x, 4.0, 25.0)
    actual = cm.situ_and_mul_mxfp8(x, 4.0, 25.0, table=table)
    for expected, result in zip(ref, actual, strict=True):
        assert torch.equal(expected.view(torch.uint8), result.view(torch.uint8))


def _wide(rows, cols, span, gen):
    dev = torch.device("cuda")
    base = torch.randn(rows, cols, device=dev, generator=gen)
    re = torch.randint(-span, span + 1, (rows, 1), device=dev, generator=gen).float()
    be = torch.randint(-span, span + 1, (1, cols // 32), device=dev, generator=gen).float()
    return (base * torch.exp2(re + be.repeat_interleave(32, 1))).to(torch.bfloat16)


@pytest.mark.parametrize(
    "n,k", [(49152, 7168), (224, 7168), (7168, 12288), (12288, 7168), (7168, 6144)]
)
@pytest.mark.parametrize("m", [2048, 4097, 11000, 12288])
def test_gpu_cublas_mxfp8_gemm_matches_fp64_and_cutlass(n, k, m):
    if not _sm103():
        pytest.skip("requires SM103")
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.rubin_mxfp8_gemm import (
        dequantize_mxfp8,
        mxfp8_scales_to_r128c4,
        quantize_mxfp8_reference,
    )

    gen = torch.Generator(device="cuda").manual_seed(n + k + m)
    wq, wsf = quantize_mxfp8_reference(_wide(n, k, 6, gen))
    ws = mxfp8_scales_to_r128c4(wsf)
    act, sf = cm.mxfp8_quantize_activation(_wide(m, k, 6, gen))
    cub = cm.cublas_mxfp8_gemm(act, sf, wq, ws)
    cut = nvm.mxfp8_gemm_prequantized(act, sf, wq, ws)
    rows = torch.cat([torch.arange(0, 128), torch.arange(m - 128, m)]).cuda()
    ref = dequantize_mxfp8(act, sf)[rows].double() @ dequantize_mxfp8(wq, ws).double().t()

    def rel(a, b):
        return ((a.double() - b).norm() / b.norm()).item()

    assert cub.shape == (m, n) and cub.dtype == torch.bfloat16
    assert torch.isfinite(cub.float()).all()
    assert rel(cub[rows], ref) < 4e-3
    assert rel(cub[rows], ref) < 1.5 * rel(cut[rows], ref) + 1e-4
    assert rel(cut[rows], ref) < 4e-3
    destination = torch.empty_like(cub)
    repeated = cm.cublas_mxfp8_gemm(act, sf, wq, ws, out=destination)
    assert repeated.data_ptr() == destination.data_ptr()
    assert torch.equal(cub, destination), "cuBLAS MXFP8 not run-to-run deterministic"

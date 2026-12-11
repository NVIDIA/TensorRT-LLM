# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU parity and CUDA-graph tests for fused DSpark SWA attention and ChunkedSplitK SwiGLU."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm import splitk_chunked as sc
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.spec import (
    k31_dspark_gqa_ops as gqa_ops,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.spec import (
    k31_dspark_swa_attn as swa_mod,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__tep import modeling
from tensorrt_llm._torch.modules.swiglu import swiglu
from tensorrt_llm._torch.speculative.dflash_attention import get_dflash_trtllm_gen_ops


def _require_sm100() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    major, _ = torch.cuda.get_device_capability(0)
    if major < 10:
        pytest.skip(f"requires SM100+, got SM{major}x")
    return torch.device("cuda:0")


def _make_cos_sin_cache(max_pos: int, head_dim: int, device: torch.device) -> torch.Tensor:
    inv_freq = 1.0 / (
        10_000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
    )
    pos = torch.arange(max_pos, dtype=torch.float32, device=device)
    angles = torch.outer(pos, inv_freq)
    return torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1).contiguous()


@pytest.mark.parametrize(
    "b,n,hq,hkv,hd,ctx_lens",
    [
        (1, 7, 6, 1, 64, [3000]),
        (2, 8, 6, 1, 64, [0, 3500]),
        (1, 8, 3, 1, 64, [2048]),
        (8, 6, 12, 2, 64, [0, 17, 512, 2047, 2048, 2500, 3200, 4096]),
        (1, 8, 4, 1, 128, [3000]),
    ],
)
def test_k31_dspark_swa_attn_gpu_parity_and_cg(b, n, hq, hkv, hd, ctx_lens) -> None:
    dev = _require_sm100()
    ops = get_dflash_trtllm_gen_ops()
    gen = torch.Generator(device=dev).manual_seed(101 + b * 17 + hq * 7 + hd)
    page_size, window_left = 64, 2047
    max_seq = max(max(ctx_lens) + n, page_size)
    pages_per_slot = (max_seq + page_size - 1) // page_size
    num_pages = b * pages_per_slot + 4
    num_tokens = b * n
    qkv_cols = (hq + 2 * hkv) * hd

    qkv = (torch.randn((num_tokens, qkv_cols), generator=gen, device=dev) * 0.5).to(torch.bfloat16)
    qw = (torch.randn((hd,), generator=gen, device=dev) * 0.2 + 1.0).to(torch.bfloat16)
    kw = (torch.randn((hd,), generator=gen, device=dev) * 0.2 + 1.0).to(torch.bfloat16)
    cos_sin = _make_cos_sin_cache(max(max_seq + 64, 8192), hd, dev)
    block_tables = (
        torch.randperm(num_pages, generator=gen, device=dev, dtype=torch.int32)[
            : b * pages_per_slot
        ]
        .reshape(b, pages_per_slot)
        .contiguous()
    )
    base_kv = (torch.randn((num_pages, 2, hkv, page_size, hd), generator=gen, device=dev) * 0.4).to(
        torch.bfloat16
    )

    ctx_t = torch.tensor(ctx_lens, dtype=torch.int32, device=dev)
    seq_lens = (ctx_t + n).contiguous()
    append_pos = ctx_t.view(-1, 1) + torch.arange(n, dtype=torch.int32, device=dev).view(1, -1)
    block_pages = (
        block_tables.gather(1, (append_pos // page_size).long())
        .reshape(-1)
        .to(torch.int32)
        .contiguous()
    )
    block_offsets = (append_pos % page_size).reshape(-1).to(torch.int32).contiguous()
    positions = append_pos.reshape(-1).to(torch.int32).contiguous()

    kv_ref = base_kv.clone()
    kv_tgen = base_kv.clone()
    kv_fused = base_kv.clone()

    out_ref = swa_mod.reference_dspark_swa_attn(
        qkv,
        qw,
        kw,
        cos_sin,
        positions,
        kv_ref,
        block_tables,
        seq_lens,
        block_pages,
        block_offsets,
        num_heads=hq,
        num_kv_heads=hkv,
        head_dim=hd,
        block_size=n,
        window_left=window_left,
        eps=1e-5,
    )

    q_flat = gqa_ops.k31_gqa_qk_norm_rope_append(
        qkv,
        qw,
        kw,
        cos_sin,
        positions,
        block_pages,
        block_offsets,
        kv_tgen,
        num_heads=hq,
        num_kv_heads=hkv,
        head_dim=hd,
        eps=1e-5,
        folded_layout=False,
    )
    out_tgen = torch.empty_like(out_ref)
    ops.batch_decode_with_kv_cache(
        query=q_flat,
        kv_cache=(kv_tgen[:, 0], kv_tgen[:, 1]),
        workspace_buffer=torch.zeros(64 << 20, dtype=torch.uint8, device=dev),
        block_tables=block_tables,
        seq_lens=seq_lens,
        max_seq_len=pages_per_slot * page_size,
        bmm1_scale=hd**-0.5,
        bmm2_scale=1.0,
        window_left=window_left,
        out=out_tgen,
        sinks=None,
        enable_pdl=True,
        kv_layout="HND",
        backend="trtllm-gen",
        q_len_per_req=n,
        max_q_len=None,
        cum_seq_lens_q=None,
        kv_cache_sf=None,
        uses_shared_paged_kv_idx=True,
        bmm1_scale_log2=None,
        return_lse=False,
        multi_ctas_kv_counter_buffer=torch.zeros(1 << 20, dtype=torch.uint8, device=dev),
    )

    scratch = swa_mod.K31DSparkSwaScratch(b, hq, hd, 32, dev)
    out_fused = torch.empty_like(out_ref)
    swa_mod.k31_dspark_swa_attn(
        qkv,
        qw,
        kw,
        cos_sin,
        positions,
        kv_fused,
        block_tables,
        seq_lens,
        block_pages,
        block_offsets,
        num_heads=hq,
        num_kv_heads=hkv,
        head_dim=hd,
        block_size=n,
        window_left=window_left,
        eps=1e-5,
        out=out_fused,
        scratch=scratch,
        use_pdl=True,
    )
    torch.cuda.synchronize()

    assert not torch.isnan(out_fused).any()
    assert int((scratch.cnt != 0).sum().item()) == 0
    assert float((kv_fused.float() - kv_tgen.float()).abs().max().item()) <= 1e-2
    assert float((out_fused.float() - out_ref.float()).abs().max().item()) <= 1e-2
    assert float((out_fused.float() - out_tgen.float()).abs().max().item()) <= 1e-2

    # CUDA-graph capture & 5x replay stability
    expected = out_fused.clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        swa_mod.k31_dspark_swa_attn(
            qkv,
            qw,
            kw,
            cos_sin,
            positions,
            kv_fused,
            block_tables,
            seq_lens,
            block_pages,
            block_offsets,
            num_heads=hq,
            num_kv_heads=hkv,
            head_dim=hd,
            block_size=n,
            window_left=window_left,
            eps=1e-5,
            out=out_fused,
            scratch=scratch,
            use_pdl=True,
        )
    for _ in range(5):
        out_fused.zero_()
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_fused, expected)
        assert int((scratch.cnt != 0).sum().item()) == 0


@pytest.mark.parametrize(
    "m,n_gu",
    [
        (7, 896),
        (8, 896),
        (7, 1792),
        (8, 1792),
        (16, 1792),
        (6, 3584),
        (48, 3584),
        (8, 1024),
        (48, 2048),
    ],
)
def test_chunked_splitk_swiglu_gpu_parity_and_cg(m: int, n_gu: int) -> None:
    dev = _require_sm100()
    k = 7168
    cfg = sc.dspark_gate_up_swiglu_config(m, n_gu, k)
    assert cfg is not None
    gen = torch.Generator(device=dev).manual_seed(500 + m * 13 + n_gu)
    x = (torch.randn((m, k), generator=gen, device=dev) * 0.5).to(torch.bfloat16).contiguous()
    w = (
        (torch.randn((n_gu, k), generator=gen, device=dev) / math.sqrt(k))
        .to(torch.bfloat16)
        .contiguous()
    )
    w_perm = sc.permute_gate_up_weight(w, cfg[0])

    gu_fp32 = x.float() @ w.float().t()
    g_ref, u_ref = gu_fp32.chunk(2, dim=-1)
    ref = (F.silu(g_ref) * u_ref).to(torch.bfloat16)
    unfused = swiglu(F.linear(x, w))

    out = torch.empty((m, n_gu // 2), dtype=torch.bfloat16, device=dev)
    sc.run_chunked_splitk_swiglu(x, w_perm.t(), out, True, cfg)
    torch.cuda.synchronize()

    assert not torch.isnan(out).any()
    assert float((out.float() - ref.float()).abs().max().item()) <= 1e-2
    torch.testing.assert_close(out.float(), unfused.float(), atol=1e-2, rtol=1.6e-2)

    expected = out.clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        sc.run_chunked_splitk_swiglu(x, w_perm.t(), out, True, cfg)
    for _ in range(5):
        out.zero_()
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, expected)


def test_k31_gqa_dspark_5layer_dflash_forward_fused_vs_optout_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end 5-layer K31GqaDSparkForCausalLM.dflash_forward matches opt-out on GPU + CG."""
    dev = _require_sm100()
    ops = get_dflash_trtllm_gen_ops()

    class _RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-5):
            super().__init__()
            self.weight = nn.Parameter(
                torch.ones(dim, dtype=torch.bfloat16, device=dev), requires_grad=False
            )
            self.variance_epsilon = eps

        def forward(self, x: torch.Tensor, residual=None):
            if residual is not None:
                h = x.float() + residual.float()
                res = h.to(residual.dtype)
                out = (
                    h
                    * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
                    * self.weight.float()
                ).to(x.dtype)
                return out, res
            h = x.float()
            return (
                h
                * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
                * self.weight.float()
            ).to(x.dtype)

    class _Linear(nn.Module):
        def __init__(self, in_f: int, out_f: int, gen: torch.Generator):
            super().__init__()
            self.weight = nn.Parameter(
                (torch.randn((out_f, in_f), generator=gen, device=dev) / math.sqrt(in_f)).to(
                    torch.bfloat16
                ),
                requires_grad=False,
            )
            self.bias = None
            self.all_reduce = None
            self.tp_size = 1
            self.reduce_output = True

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.linear(x, self.weight)

    class _MLP(nn.Module):
        def __init__(self, hidden: int, inter: int, gen: torch.Generator):
            super().__init__()
            self.split_gate_up = False
            self.activation = F.silu
            self.swiglu_limit = None
            self.swiglu_alpha = None
            self.swiglu_beta = None
            self.gate_up_proj = _Linear(hidden, 2 * inter, gen)
            self.down_proj = _Linear(inter, hidden, gen)

        def _apply_activation(self, x: torch.Tensor) -> torch.Tensor:
            return swiglu(x)

    class _Attn(nn.Module):
        def __init__(self, hidden: int, hq: int, hkv: int, hd: int, gen: torch.Generator):
            super().__init__()
            self.num_heads = hq
            self.num_key_value_heads = hkv
            self.head_dim = hd
            self.q_size = hq * hd
            self.kv_size = hkv * hd
            self.qkv_proj = _Linear(hidden, self.q_size + 2 * self.kv_size, gen)
            self.q_norm = _RMSNorm(hd)
            self.k_norm = _RMSNorm(hd)
            self.o_proj = _Linear(self.q_size, hidden, gen)

    class _Layer(nn.Module):
        def __init__(
            self, hidden: int, inter: int, hq: int, hkv: int, hd: int, gen: torch.Generator
        ):
            super().__init__()
            self.input_layernorm = _RMSNorm(hidden)
            self.self_attn = _Attn(hidden, hq, hkv, hd, gen)
            self.post_attention_layernorm = _RMSNorm(hidden)
            self.mlp = _MLP(hidden, inter, gen)

    hidden, inter, hq, hkv, hd = 7168, 896, 6, 1, 64
    B, blk, page_size, pages_per_slot = 2, 7, 64, 48
    gen = torch.Generator(device=dev).manual_seed(909)

    drafter = object.__new__(modeling.K31GqaDSparkForCausalLM)
    nn.Module.__init__(drafter)
    drafter.model = SimpleNamespace(
        layers=nn.ModuleList([_Layer(hidden, inter, hq, hkv, hd, gen) for _ in range(5)]),
        norm=_RMSNorm(hidden),
    )
    drafter.dflash_attention_backend = "TRTLLM"
    drafter.attention_convs = None
    drafter._is_neox = True
    drafter._has_qk_norm = True
    drafter._fused_kv_weight = torch.empty((1,), device=dev, dtype=torch.bfloat16)
    drafter._rope_initialized = True
    drafter._cos_sin_cache_fp32 = _make_cos_sin_cache(4096, hd, dev)
    drafter._dflash_trtllm_gen_ops = ops
    drafter._dflash_trtllm_gen_workspace = torch.zeros(64 << 20, dtype=torch.uint8, device=dev)
    drafter._dflash_trtllm_gen_counters = torch.zeros(1 << 20, dtype=torch.uint8, device=dev)
    drafter._dflash_block_offsets = torch.arange(blk, dtype=torch.int32, device=dev)
    drafter._k31_low_m_plan = None
    drafter._k31_swa_scratch = None
    drafter._k31_gate_up_perm_weights = {}
    drafter._resolve_block_attention = lambda _l: (True, (2047, 0))
    drafter._prepare_dflash_trtllm_gen_buffers = lambda *a, **k: None
    drafter._get_cos_sin_cache = lambda: drafter._cos_sin_cache_fp32

    num_pages = B * pages_per_slot + 2
    base_caches = [
        (torch.randn((num_pages, 2, hkv, page_size, hd), generator=gen, device=dev) * 0.2).to(
            torch.bfloat16
        )
        for _ in range(5)
    ]
    page_table = torch.arange(B * pages_per_slot, dtype=torch.int32, device=dev).reshape(
        B, pages_per_slot
    )
    noise = (torch.randn((B, blk, hidden), generator=gen, device=dev) * 0.5).to(torch.bfloat16)
    num_ctx = torch.tensor([1500, 2600], dtype=torch.int32, device=dev)
    qpos = num_ctx.unsqueeze(1) + torch.arange(blk, dtype=torch.int32, device=dev).unsqueeze(0)
    batch_idx = torch.arange(B, dtype=torch.int32, device=dev)

    # 1) Opt-out baseline
    monkeypatch.setenv("TRTLLM_K31_DSPARK_SWA_ATTN", "0")
    monkeypatch.setenv("TRTLLM_K31_DSPARK_FUSED_GATE_UP_SILU", "0")
    caches_base = [c.clone() for c in base_caches]
    out_base = drafter.dflash_forward(
        noise,
        qpos,
        num_ctx,
        ctx_k_cache=None,
        ctx_v_cache=None,
        ctx_cache_batch_idx=batch_idx,
        ctx_kv_cache=caches_base,
        ctx_page_table=page_table,
    )

    # 2) Fused both
    monkeypatch.setenv("TRTLLM_K31_DSPARK_SWA_ATTN", "1")
    monkeypatch.setenv("TRTLLM_K31_DSPARK_FUSED_GATE_UP_SILU", "1")
    caches_fused = [c.clone() for c in base_caches]
    out_fused = drafter.dflash_forward(
        noise,
        qpos,
        num_ctx,
        ctx_k_cache=None,
        ctx_v_cache=None,
        ctx_cache_batch_idx=batch_idx,
        ctx_kv_cache=caches_fused,
        ctx_page_table=page_table,
    )
    torch.cuda.synchronize()

    assert drafter._k31_swa_scratch is not None
    assert len(drafter._k31_gate_up_perm_weights) == 5
    assert not torch.isnan(out_fused).any()
    cos_sim = float(
        F.cosine_similarity(
            out_fused.float().reshape(-1), out_base.float().reshape(-1), dim=0
        ).item()
    )
    assert cos_sim >= 0.9999, f"5-layer cosine similarity too low: {cos_sim}"
    torch.testing.assert_close(out_fused.float(), out_base.float(), atol=6e-2, rtol=3e-2)
    assert float((caches_fused[0].float() - caches_base[0].float()).abs().max().item()) <= 1e-2

    # 3) CUDA-graph capture & replay with zero allocations
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_cg = drafter.dflash_forward(
            noise,
            qpos,
            num_ctx,
            ctx_k_cache=None,
            ctx_v_cache=None,
            ctx_cache_batch_idx=batch_idx,
            ctx_kv_cache=caches_fused,
            ctx_page_table=page_table,
        )
    for _ in range(3):
        g.replay()
        torch.cuda.synchronize()
    assert torch.equal(out_cg, out_fused)

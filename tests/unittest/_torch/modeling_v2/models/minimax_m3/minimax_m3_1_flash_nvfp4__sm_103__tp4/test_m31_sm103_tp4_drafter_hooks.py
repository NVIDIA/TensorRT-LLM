# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSpark drafter hooks of the MiniMax-M3.1-Flash sm_103 tp4 ModelCore against the stock lines they replace, bit
for bit, on one sm_100-family GPU:

* `silu_and_mul_pdl` (`DFlashWorker.enable_drafter_mlp`'s activation) against `torch.ops.trtllm.silu_and_mul`,
  plain SwiGLU and SwiGLU-OAI;
* `drafter_mlp` against a bf16 `GatedMLP`'s own forward;
* `pdl_clone` (`DFlashWorker.enable_residual_clone`) against `Tensor.clone`;
* the family's `dspark_qkv_epilogue.qkv_norm_rope_append` (`DFlashWorker.enable_fused_qkv_norm_rope_append`: the
  qkv GEMV with the q / k norm + RoPE + K / V append epilogue) against this ModelCore's MXFP8 GEMV followed by
  flashinfer's rmsnorm, RoPE and paged K / V append, at the drafter's qkv shape (16 q heads + 1 KV head, K 6144).
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="the drafter kernels launch with PDL on SM100-family GPUs",
)


@pytest.fixture(scope="module")
def mods():
    from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

    try:
        from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__tp4.ops.activation import (  # noqa: E501
            m31_drafter_mlp,
        )
    except NoTarget as exc:
        pytest.skip(str(exc))
    import tensorrt_llm._torch.custom_ops  # noqa: F401  (registers trtllm::silu_and_mul)
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops import step_copy
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.activation import (
        m31_silu_and_mul_pdl,
    )

    return step_copy, m31_silu_and_mul_pdl, m31_drafter_mlp


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and torch.equal(a.view(torch.int16), b.view(torch.int16))


@pytest.mark.parametrize("rows", [7, 16])
@pytest.mark.parametrize("oai", [False, True])
def test_silu_and_mul_pdl_equals_the_stock_op(mods, rows, oai):
    _, act, _ = mods
    g = torch.Generator(device="cpu").manual_seed(rows)
    x = (torch.randn(rows, 2 * 4608, generator=g) * 4).to(torch.bfloat16).cuda()
    params = dict(swiglu_limit=7.0, swiglu_alpha=1.702, swiglu_beta=1.0) if oai else {}
    assert _same(act.silu_and_mul_pdl(x, **params), torch.ops.trtllm.silu_and_mul(x, **params))


def test_drafter_mlp_equals_the_gated_mlp(mods):
    from tensorrt_llm._torch.modules.gated_mlp import GatedMLP

    rows = 14
    _, _, mlp_mod = mods
    torch.manual_seed(rows)
    mlp = GatedMLP(
        hidden_size=6144, intermediate_size=4608, bias=False, dtype=torch.bfloat16
    ).cuda()
    with torch.no_grad():
        for p in mlp.parameters():
            p.normal_(0, 0.02)
    x = torch.randn(rows, 6144, device="cuda").to(torch.bfloat16)
    got = mlp_mod.drafter_mlp(mlp, x, None)
    assert got is not None
    assert _same(got, mlp(x))


def test_pdl_clone_equals_clone(mods):
    step_copy, _, _ = mods
    x = torch.randn(14, 6144, device="cuda").to(torch.bfloat16)
    got = step_copy.pdl_clone(x)
    assert got is not None and got.data_ptr() != x.data_ptr()
    assert _same(got, x.clone())


@pytest.mark.parametrize("rows", [7, 8])
def test_qkv_norm_rope_append_equals_the_stock_lines(mods, rows):
    from types import SimpleNamespace

    flashinfer = pytest.importorskip("flashinfer")
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__tp4.ops.comm.m3_mc_allreduce_norm import (  # noqa: E501
        swizzle_sf,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__tp4.ops.mx_gemv import (  # noqa: E501
        op as gemv,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.dspark import dspark_qkv_epilogue

    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(rows)
    hq, hkv, k_dim = 16, 1, 6144
    qs, kvs = hq * 128, hkv * 128
    n = qs + 2 * kvs
    codes = (torch.randn(n, k_dim, generator=g, device=dev) * 2).to(torch.float8_e4m3fn)
    sf = swizzle_sf(
        torch.randint(118, 124, (n, k_dim // 32), generator=g, dtype=torch.uint8, device=dev)
    )
    gemv.precompile(codes, sf, rows, True)
    qkv_proj = SimpleNamespace(bias=None, _m31_mxdraft=(codes, sf, (rows,)))
    attn = SimpleNamespace(qkv_proj=qkv_proj, q_size=qs, kv_size=kvs)
    assert dspark_qkv_epilogue.route_mx_qk_norm_rope(
        SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(self_attn=attn)])), gemv
    )

    def norm():
        w = (1 + 0.1 * torch.randn(128, generator=g, device=dev)).to(torch.bfloat16)
        return SimpleNamespace(weight=w, variance_epsilon=1e-6, use_gemma=False)

    qn, kn = norm(), norm()
    inv = 1.0 / (1e6 ** (torch.arange(0, 64, 2, device=dev).float() / 64))
    ang = torch.arange(4096, device=dev).float()[:, None] * inv[None]
    cos_sin = torch.cat([ang.cos(), ang.sin()], 1).contiguous()
    start, page, pages = 1000, 32, 64
    x = torch.randn(rows, k_dim, generator=g, device=dev).to(torch.bfloat16)
    pos = torch.arange(start, start + rows, device=dev, dtype=torch.int32)
    used = (start + rows + page - 1) // page
    kv_indices = torch.randperm(pages, generator=g, device=dev).to(torch.int32)[:used].contiguous()
    kv_indptr = torch.tensor([0, used], dtype=torch.int32, device=dev)
    bidx = torch.zeros(rows, dtype=torch.int32, device=dev)
    cache = torch.randn(pages, 2, hkv, page, 128, generator=g, device=dev).to(torch.bfloat16)
    got_cache, want_cache = cache.clone(), cache.clone()
    out = dspark_qkv_epilogue.qkv_norm_rope_append(
        qkv_proj,
        x,
        qs,
        kvs,
        128,
        qn,
        kn,
        pos,
        cos_sin,
        True,
        got_cache,
        bidx,
        pos.clone(),
        kv_indices,
        kv_indptr,
    )
    assert out is not None
    qkv, q, k = out
    ref = gemv.m3_mx_gemv_bf16(x, codes, sf)
    rq = flashinfer.norm.rmsnorm(ref[:, :qs].reshape(-1, 128), qn.weight, 1e-6).view(-1, qs)
    rk = flashinfer.norm.rmsnorm(ref[:, qs : qs + kvs].reshape(-1, 128), kn.weight, 1e-6).view(
        -1, kvs
    )
    flashinfer.rope.apply_rope_with_cos_sin_cache_inplace(pos, rq, rk, 128, cos_sin, True)
    last = torch.tensor([(start + rows - 1) % page + 1], dtype=torch.int32, device=dev)
    flashinfer.page.append_paged_kv_cache(
        rk.view(-1, hkv, 128).contiguous(), ref[:, qs + kvs :].reshape(-1, hkv, 128).contiguous(), bidx,
        pos.clone(), want_cache, kv_indices, kv_indptr, last, kv_layout="HND",
    )  # fmt: skip
    for a, b in ((qkv, ref), (q, rq), (k, rk), (got_cache, want_cache)):
        assert _same(a, b)

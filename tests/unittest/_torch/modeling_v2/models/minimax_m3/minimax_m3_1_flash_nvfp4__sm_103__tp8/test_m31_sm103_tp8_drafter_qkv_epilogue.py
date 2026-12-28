# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The drafter's q | k | v GEMV with the q / k norm + RoPE + K / V append epilogue (the family op
`m31_mx_gemv_qk_norm_rope`, routed on the tp8 MXFP8 GEMV by the family's `dspark_qkv_epilogue` and installed by the
tp8 `dspark_drafter_attn`) against the stock lines it replaces, bit for
bit, on one sm_103 GPU: the tp8 MXFP8 GEMV the drafter's qkv_proj is routed to, then flashinfer's RMSNorm on the q and
k heads, flashinfer's in-place RoPE and flashinfer's append_paged_kv_cache (`dflash_qk_norm_rope` and the TRTLLM
backend's append in `DFlashForCausalLM.dflash_forward`). Also the op against its fp32 reference.
"""

import importlib
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="the MXFP8 GEMV and its epilogue are built for sm_103",
)

_FAM = "tensorrt_llm._torch.modeling_v2.models.minimax_m3"
_TP8 = f"{_FAM}.minimax_m3_1_flash_nvfp4__sm_103__tp8"

# The tp8 drafter layer's per-rank projection: 8 q heads and 1 KV head of 128, hidden 6144.
Q_HEADS, KV_HEADS, HIDDEN, HD = 8, 1, 6144, 128
PAGE, PAGES, EPS = 32, 64, 1e-6


@pytest.fixture(scope="module")
def mods():
    flashinfer = pytest.importorskip("flashinfer")
    return SimpleNamespace(
        op=importlib.import_module(f"{_FAM}.ops.gemm.m31_mx_gemv_qk_norm_rope"),
        gemv=importlib.import_module(f"{_TP8}.ops.mx_gemv.op"),
        epi=importlib.import_module(f"{_FAM}.ops.dspark.dspark_qkv_epilogue"),
        swizzle_sf=importlib.import_module(f"{_TP8}.ops.comm.m3_mc_allreduce_norm").swizzle_sf,
        fi=flashinfer,
    )


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and torch.equal(a.view(torch.int16), b.view(torch.int16))


def _inputs(mods, m: int, seed: int):
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(seed)
    qs, kvs = Q_HEADS * HD, KV_HEADS * HD
    n = qs + 2 * kvs
    weight = (torch.randn(n, HIDDEN, device=dev, generator=g) * 2).to(torch.float8_e4m3fn)
    sf = mods.swizzle_sf(
        torch.randint(118, 124, (n, HIDDEN // 32), dtype=torch.uint8, device=dev, generator=g)
    )
    x = torch.randn(m, HIDDEN, device=dev, generator=g).to(torch.bfloat16)
    qw = (1 + 0.1 * torch.randn(HD, device=dev, generator=g)).to(torch.bfloat16)
    kw = (1 + 0.1 * torch.randn(HD, device=dev, generator=g)).to(torch.bfloat16)
    inv = 1.0 / (1e6 ** (torch.arange(0, 64, 2, device=dev).float() / 64))
    ang = torch.arange(4096, device=dev).float()[:, None] * inv[None]
    cos_sin = torch.cat([ang.cos(), ang.sin()], 1).contiguous()
    # The rows straddle a page boundary (32-token pages), so the append writes two physical pages.
    start = 1021
    pos = torch.arange(start, start + m, device=dev, dtype=torch.int32)
    cache = torch.randn(PAGES, 2, KV_HEADS, PAGE, HD, device=dev, generator=g).to(torch.bfloat16)
    pages = torch.randperm(PAGES, device=dev, generator=g)[:48].to(torch.int32)
    kv_indptr = torch.tensor([0, 48], dtype=torch.int32, device=dev)
    bidx = torch.zeros(m, dtype=torch.int32, device=dev)
    return SimpleNamespace(
        qs=qs, kvs=kvs, weight=weight, sf=sf, x=x, qw=qw, kw=kw, cos_sin=cos_sin, pos=pos, cache=cache,
        kv_indices=pages.contiguous(), kv_indptr=kv_indptr, bidx=bidx, apos=pos.clone(),
        seq_lens=torch.tensor([start + m], dtype=torch.int32, device=dev),
    )  # fmt: skip


def _stock(mods, t, cache):
    """The routed qkv_proj, then the stock q / k RMSNorm + RoPE and K / V append."""
    fi = mods.fi
    qkv = mods.gemv.m3_mx_gemv_bf16(t.x, t.weight, t.sf)
    assert qkv is not None
    q = fi.norm.rmsnorm(qkv[:, : t.qs].reshape(-1, HD), t.qw, EPS).view(-1, t.qs)
    k = fi.norm.rmsnorm(qkv[:, t.qs : t.qs + t.kvs].reshape(-1, HD), t.kw, EPS).view(-1, t.kvs)
    fi.rope.apply_rope_with_cos_sin_cache_inplace(t.pos, q, k, HD, t.cos_sin, True)
    fi.page.append_paged_kv_cache(
        k.view(-1, KV_HEADS, HD).contiguous(),
        qkv[:, t.qs + t.kvs :].reshape(-1, KV_HEADS, HD).contiguous(),
        t.bidx,
        t.apos,
        cache,
        t.kv_indices,
        t.kv_indptr,
        ((t.seq_lens - 1) % PAGE) + 1,
        kv_layout="HND",
    )
    return qkv, q, k


@pytest.mark.parametrize("cell", range(2))
def test_epilogue_gemv_equals_the_stock_lines(mods, cell):
    spec = mods.op.M31MxGemvQkNormRope.CELLS[cell].spec
    t = _inputs(mods, spec["m"], seed=cell)
    got_cache, ref_cache = t.cache.clone(), t.cache.clone()
    append = (got_cache, t.bidx, t.apos, t.kv_indices, t.kv_indptr) if spec["append"] else None
    got = mods.op.m31_mx_gemv_qk_norm_rope(
        t.x, t.weight, t.sf, t.qs, t.kvs, EPS, t.qw, t.kw, t.pos, t.cos_sin, append
    )
    assert got is not None
    ref = _stock(mods, t, ref_cache)
    for a, b in zip(got, ref):
        assert _same(a, b)
    assert _same(got_cache, ref_cache if spec["append"] else t.cache)


@pytest.mark.parametrize("cell", range(2))
def test_epilogue_gemv_matches_its_reference(mods, cell):
    spec = mods.op.M31MxGemvQkNormRope.CELLS[cell].spec
    t = _inputs(mods, spec["m"], seed=5)
    got_cache, ref_cache = t.cache.clone(), t.cache.clone()
    args = (t.x, t.weight, t.sf, t.qs, t.kvs, EPS, t.qw, t.kw, t.pos, t.cos_sin)
    op = mods.op.m31_mx_gemv_qk_norm_rope

    def append(cache):
        return (cache, t.bidx, t.apos, t.kv_indices, t.kv_indptr) if spec["append"] else None

    got = op(*args, append(got_cache))
    ref = op.reference(*args, append(ref_cache))
    for a, b in zip(got, ref):
        torch.testing.assert_close(a.float(), b.float(), atol=0.06, rtol=0.02)
    if spec["append"]:
        torch.testing.assert_close(got_cache.float(), ref_cache.float(), atol=0.06, rtol=0.02)
    else:
        assert _same(got_cache, t.cache) and _same(ref_cache, t.cache)


def test_tp8_drafter_hook_equals_the_stock_lines(mods):
    """`dspark_qkv_epilogue.qkv_norm_rope_append` (the hook's callable) on a drafter qkv_proj routed on the tp8
    GEMV as the tp8 drafter does."""
    t = _inputs(mods, 7, seed=9)
    norm = lambda w: SimpleNamespace(  # noqa: E731
        use_gemma=False,
        weight=w,
        variance_epsilon=EPS,
        use_cuda_tile=False,
        is_nvfp4=False,
        return_hp_output=False,
    )
    qkv_proj = SimpleNamespace(_m31_mxdraft=(t.weight, t.sf, (7,)), bias=None)
    layer = SimpleNamespace(
        self_attn=SimpleNamespace(qkv_proj=qkv_proj, q_size=t.qs, kv_size=t.kvs)
    )
    assert (
        mods.epi.route_mx_qk_norm_rope(
            SimpleNamespace(model=SimpleNamespace(layers=[layer])), mods.gemv
        )
        == 1
    )
    got_cache, ref_cache = t.cache.clone(), t.cache.clone()
    got = mods.epi.qkv_norm_rope_append(
        qkv_proj, t.x, t.qs, t.kvs, HD, norm(t.qw), norm(t.kw), t.pos, t.cos_sin, True, got_cache, t.bidx, t.apos,
        t.kv_indices, t.kv_indptr,
    )  # fmt: skip
    assert got is not None
    for a, b in zip(got, _stock(mods, t, ref_cache)):
        assert _same(a, b)
    assert _same(got_cache, ref_cache)
    # Unequal q / k epsilons: the hook declines and writes nothing.
    k_norm = norm(t.kw)
    k_norm.variance_epsilon = 2 * EPS
    cache = t.cache.clone()
    declined = mods.epi.qkv_norm_rope_append(
        qkv_proj, t.x, t.qs, t.kvs, HD, norm(t.qw), k_norm, t.pos, t.cos_sin, True, cache, t.bidx, t.apos,
        t.kv_indices, t.kv_indptr,
    )  # fmt: skip
    assert declined is None
    assert _same(cache, t.cache)

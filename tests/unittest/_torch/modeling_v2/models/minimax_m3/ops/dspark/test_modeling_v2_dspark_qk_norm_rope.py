# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ops/dspark/dspark_qk_norm_rope: the drafter block's q / k RMSNorm + partial NeoX RoPE in one launch is within a
bf16 rounding of DFlashForCausalLM.dflash_forward's flashinfer-RoPE branch (q_norm, k_norm, then
flashinfer_apply_rope_with_cos_sin_cache_inplace), at the drafter's per-rank head counts, 16 seeds, rows 3..56,
real-scale activations with tiny / huge / all-zero heads, eager and in a CUDA graph. The append form
(``qk_norm_rope_append``): the same launch's K / V pages are bit for bit flashinfer.page.append_paged_kv_cache's
(HND), with blocks crossing page boundaries, slots re-written, int32 / int64 indices. The launch is the family op
minimax_m31_dspark_qk_norm_rope (no Triton)."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.dspark.dspark_qk_norm_rope import (
    append_supported,
    qk_norm_rope,
    qk_norm_rope_append,
)
from tensorrt_llm._torch.models.modeling_dflash import dflash_qk_norm_rope
from tensorrt_llm._torch.modules.rms_norm import RMSNorm

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="the DSpark glue ops run on sm_107 (Rubin) only",
)

HD, ROT, EPS, MAX_POS = 128, 64, 1e-6, 1 << 20


def _cache():
    inv = 1.0 / (1e7 ** (torch.arange(0, ROT, 2, device="cuda", dtype=torch.float32) / ROT))
    ang = torch.arange(MAX_POS, device="cuda", dtype=torch.float32)[:, None] * inv[None, :]
    return torch.cat([ang.cos(), ang.sin()], dim=1).contiguous()


_CS = None


def _cs():
    global _CS
    if _CS is None:
        _CS = _cache()
    return _CS


def _norms(seed):
    g = torch.Generator(device="cuda").manual_seed(1000 + seed)
    qn = RMSNorm(hidden_size=HD, eps=EPS, dtype=torch.bfloat16, device="cuda")
    kn = RMSNorm(hidden_size=HD, eps=EPS, dtype=torch.bfloat16, device="cuda")
    with torch.no_grad():
        qn.weight.copy_((torch.randn(HD, generator=g, device="cuda") * 0.3 + 1).bfloat16())
        kn.weight.copy_((torch.randn(HD, generator=g, device="cuda") * 0.3 + 1).bfloat16())
    return qn, kn


def _qkv(T, hq, hkv, seed):
    """Real-scale qkv rows: per-head scales spanning 1e-3..3e2, some all-zero heads, a few outlier channels."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    width = (hq + 2 * hkv) * HD
    x = torch.randn(T, hq + 2 * hkv, HD, generator=g, device="cuda")
    scale = torch.exp(
        torch.empty(T, hq + 2 * hkv, 1, device="cuda").uniform_(-7.0, 5.7, generator=g)
    )
    x = x * scale
    x[:, :, :4] *= 20.0  # outlier channels
    if T > 1:
        x[1, 0] = 0.0  # an all-zero q head
        x[T - 1, hq] = 0.0  # an all-zero k head
    pos = torch.randint(0, MAX_POS, (T,), generator=g, device="cuda", dtype=torch.int32)
    return x.reshape(T, width).bfloat16(), pos


def _stock(qkv, hq, hkv, qn, kn, pos):
    return dflash_qk_norm_rope(qkv, hq * HD, hkv * HD, HD, qn, kn, pos, _cs(), True)


# Within one bf16 rounding of the stock lines: at most one bf16 step (unit in the last place) apart, wherever the value
# sits, zeros and signs included. The op repeats flashinfer's arithmetic in the same order, so it is expected to match
# bit for bit; the bound only admits one rounding of slack.
MAX_ULPS = 1


def _bf16_ordinal(x):
    """bf16 values as integers that step by one per representable value (-0.0 and +0.0 both map to 0)."""
    bits = x.contiguous().view(torch.int16).to(torch.int32)
    return torch.where(bits < 0, -(bits & 0x7FFF), bits)


def _assert_within_ulps(got, ref, what=""):
    assert got.dtype == ref.dtype == torch.bfloat16 and got.shape == ref.shape, what
    assert not got.isnan().any() and not ref.isnan().any(), what
    dist = (_bf16_ordinal(got) - _bf16_ordinal(ref)).abs()
    assert int(dist.max()) <= MAX_ULPS, (
        f"{what}: {int(dist.max())} bf16 steps apart (max {MAX_ULPS})"
    )


def test_the_ulp_bound_rejects_a_near_zero_eight_step_error():
    """An absolute tolerance near zero would let this pass; the bf16 step count does not."""
    ref = torch.tensor([2.0**-10], dtype=torch.bfloat16)
    got = torch.tensor([2.0**-10 + 8 * 2.0**-17], dtype=torch.bfloat16)
    assert int((_bf16_ordinal(got) - _bf16_ordinal(ref)).abs().max()) == 8
    with pytest.raises(AssertionError, match="8 bf16 steps"):
        _assert_within_ulps(got, ref)
    _assert_within_ulps(
        torch.tensor([-0.0, 1.0], dtype=torch.bfloat16),
        torch.tensor([0.0, 1.0], dtype=torch.bfloat16),
    )


def _eager(hq, hkv):
    for seed in range(16):
        qn, kn = _norms(seed)
        for T in (3, 4, 7, 8, 12, 24, 28, 32, 56):
            qkv, pos = _qkv(T, hq, hkv, 100 * seed + T)
            rq, rk = _stock(qkv, hq, hkv, qn, kn, pos)
            got = qk_norm_rope(qkv, hq * HD, hkv * HD, HD, qn, kn, pos, _cs(), True)
            assert got is not None
            _assert_within_ulps(got[0], rq, f"q {seed} {T}")
            _assert_within_ulps(got[1], rk, f"k {seed} {T}")


def _in_a_cuda_graph(hq, hkv):
    qn, kn = _norms(0)
    qkv, pos = _qkv(32, hq, hkv, 1)
    qk_norm_rope(qkv, hq * HD, hkv * HD, HD, qn, kn, pos, _cs(), True)  # compile outside capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s):
            got = qk_norm_rope(qkv, hq * HD, hkv * HD, HD, qn, kn, pos, _cs(), True)
    torch.cuda.current_stream().wait_stream(s)
    q2, p2 = _qkv(32, hq, hkv, 2)
    qkv.copy_(q2), pos.copy_(p2)
    g.replay()
    rq, rk = _stock(qkv, hq, hkv, qn, kn, pos)
    torch.cuda.synchronize()
    _assert_within_ulps(got[0], rq, "q")
    _assert_within_ulps(got[1], rk, "k")


# The drafter's per-rank head counts eagerly over 16 seeds and rows 3..56, and one CUDA-graph replay on new values.
CELLS = [
    ("hq8", _eager, (8, 1)),
    ("hq16", _eager, (16, 1)),
    ("graph_hq8", _in_a_cuda_graph, (8, 1)),
]


@pytest.mark.parametrize("check, args", [c[1:] for c in CELLS], ids=[c[0] for c in CELLS])
def test_matches_the_stock_lines(check, args):
    check(*args)


PS = 32  # the draft pool's page size


def _paged(B, K, hkv, pps, ctx, seed, idx_dtype=torch.int32):
    """A random-filled HND cache [pages, 2, hkv, PS, HD], per-request block tables, and the append rows of a K-token
    block per request at ctx[b] .. ctx[b] + K - 1 (as dflash_forward builds them)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    pages = B * pps + 3
    cache = torch.randn(pages, 2, hkv, PS, HD, generator=g, device="cuda").bfloat16()
    perm = torch.randperm(pages, generator=g, device="cuda")[: B * pps]
    kv_indices = perm.to(idx_dtype).contiguous()
    kv_indptr = torch.arange(0, (B + 1) * pps, pps, device="cuda", dtype=torch.int32)
    bidx = torch.arange(B, device="cuda", dtype=idx_dtype).repeat_interleave(K).contiguous()
    apos = (torch.tensor(ctx, device="cuda", dtype=torch.int64).view(-1, 1)
            + torch.arange(K, device="cuda")).reshape(-1).to(idx_dtype).contiguous()  # fmt: skip
    return cache, bidx, apos, kv_indices, kv_indptr


def _stock_append(qkv, hq, hkv, qn, kn, pos, cache, bidx, apos, kv_indices, kv_indptr):
    import flashinfer

    q, k = _stock(qkv, hq, hkv, qn, kn, pos)
    qs, ks = hq * HD, hkv * HD
    v = qkv[:, qs + ks : qs + 2 * ks].reshape(-1, hkv, HD)
    seq = torch.bincount(bidx.long(), minlength=kv_indptr.numel() - 1)
    last = ((apos.view(seq.numel(), -1)[:, -1].long() % PS) + 1).to(torch.int32)
    i32 = lambda t: t.to(torch.int32).contiguous()  # noqa: E731 -- flashinfer takes int32 index tensors
    flashinfer.page.append_paged_kv_cache(k.reshape(-1, hkv, HD).contiguous(), v, i32(bidx), i32(apos), cache,
                                          i32(kv_indices), kv_indptr, last, kv_layout="HND")  # fmt: skip
    return q, k


@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64], ids=["i32", "i64"])
@pytest.mark.parametrize("hq,hkv", [(8, 1), (16, 1)], ids=["hq8", "hq16"])
def test_append_pages_bitwise_to_flashinfer(hq, hkv, idx_dtype):
    K, pps = 7, 4
    for seed in range(6):
        qn, kn = _norms(seed)
        for B, ctx in (
            (1, [29]),
            (1, [0]),
            (2, [30, 61]),
            (3, [5, 95, 31]),
        ):  # blocks crossing pages, page 0, ...
            T = B * K
            qkv, pos = _qkv(T, hq, hkv, 500 * seed + 10 * B + ctx[0])
            cache, bidx, apos, kvi, kvp = _paged(B, K, hkv, pps, ctx, seed, idx_dtype)
            ref_cache = cache.clone()
            rq, rk = _stock_append(qkv, hq, hkv, qn, kn, pos, ref_cache, bidx, apos, kvi, kvp)
            assert append_supported(qkv, hkv * HD, cache, bidx, apos, kvi, kvp)
            got = qk_norm_rope_append(qkv, hq * HD, hkv * HD, HD, qn, kn, pos, _cs(), True, cache, bidx, apos, kvi,
                                      kvp)  # fmt: skip
            assert got is not None
            torch.cuda.synchronize()
            assert torch.equal(got[0], rq) and torch.equal(got[1], rk), (seed, B, ctx)
            assert torch.equal(cache.view(torch.int16), ref_cache.view(torch.int16)), (seed, B, ctx)
            # Slot reuse: the same rows written again with new values (a rejected draft's slots are re-appended).
            qkv2, _ = _qkv(T, hq, hkv, 777 + seed)
            _stock_append(qkv2, hq, hkv, qn, kn, pos, ref_cache, bidx, apos, kvi, kvp)
            qk_norm_rope_append(
                qkv2, hq * HD, hkv * HD, HD, qn, kn, pos, _cs(), True, cache, bidx, apos, kvi, kvp
            )
            torch.cuda.synchronize()
            assert torch.equal(cache.view(torch.int16), ref_cache.view(torch.int16)), (
                "reuse",
                seed,
                B,
                ctx,
            )

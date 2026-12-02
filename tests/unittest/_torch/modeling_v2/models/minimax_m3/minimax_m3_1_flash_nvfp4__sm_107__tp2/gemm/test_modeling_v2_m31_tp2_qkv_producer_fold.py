# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""QKV_PRODUCER_FOLD on the sm_107 TP2 target: the sparse QKV + index GEMV with the producer in its owner epilogue
(mx_gemv ``m3_mx_gemv_producer``) writes q, index-q and the cache bytes of every token (NVFP4 K / V data and scales of
both KV heads, FP8 index-K). It has no op wrapper (a rule-4 issue in the model code), so the test holds it to a plain
torch reference of what it computes: the MXFP8 operands dequantized, the GEMV in float64 rounded once to the packed
BF16 row, then the producer's fp32 reference (``m3_producer.reference``: RMSNorm, RoPE) before quantization."""

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2._native import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2 import (
        modeling,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2.kernels.mx_gemv import (  # noqa: E501
        op as gemv,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2.ops.attention.m3_producer import (  # noqa: E501
        FP4_BLOCK,
        decode_nvfp4_token,
        m3_producer,
        scale_index,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA device",
)

N, K = 39 * 128, 6144
HEADS_Q, HEADS_KV, HEADS_INDEX = 32, 2, 2
PAGE = 128
PAGES = 512
MAX_POSITIONS = 262144
EPS = 1e-6
KV_QUANT = (1.0, 0.37, 0.61)
CFG = modeling.mx_gemv_cfg(N, K, 8)  # the in-model split-8 override


def _randn(rows, cols, g, scale=1.0):
    return (torch.randn(rows, cols, device="cuda", generator=g) * scale).to(torch.bfloat16)


def _side(tokens, g, bad_slots=False):
    rotary = torch.randn(MAX_POSITIONS, 2, 32, device="cuda", generator=g)
    norms = [(torch.randn(128, device="cuda", generator=g) * 0.3).bfloat16() for _ in range(4)]
    slots = torch.randperm(PAGES * PAGE, device="cuda", generator=g)[:tokens].int()
    if bad_slots and tokens >= 3:
        slots[1] = -1
        slots[2] = PAGES * PAGE + 5
    positions = torch.randint(
        0, MAX_POSITIONS, (tokens,), device="cuda", dtype=torch.int32, generator=g
    )
    return slots, torch.tensor(KV_QUANT, device="cuda"), norms, rotary, positions


def _case(tokens, seed, scale=1.0, bad_slots=False):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = _randn(N, K, g, scale / K**0.5)
    x = _randn(tokens, K, g)
    wq, wsf = torch.ops.trtllm.mxfp8_quantize(w, True)
    xq, xsf = torch.ops.trtllm.mxfp8_quantize(x, True)
    return (xq.view(tokens, K), xsf, wq.view(N, K), wsf, *_side(tokens, g, bad_slots))


def _caches():
    return (
        torch.zeros(PAGES, 2, HEADS_KV, PAGE, 64, dtype=torch.uint8, device="cuda"),
        torch.zeros(PAGES, 2, HEADS_KV, PAGE, 8, dtype=torch.uint8, device="cuda"),
        torch.zeros(PAGES, 1, PAGE, 128, dtype=torch.float8_e4m3fn, device="cuda"),
    )


def _dequant(q: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    """fp32 [rows, cols] of MXFP8 codes ``q`` under the 128x4-swizzled UE8M0 scales of ``mxfp8_quantize(.., True)``."""
    rows, cols = q.shape
    kb = cols // 32
    r = torch.arange(rows, device=q.device).view(-1, 1)
    c = torch.arange(kb, device=q.device).view(1, -1)
    index = (
        (r // 128) * (kb // 4) * 512
        + (c // 4) * 512
        + (r % 32) * 16
        + ((r % 128) // 32) * 4
        + c % 4
    )
    e = sf.contiguous().view(torch.uint8).reshape(-1)[index].float()
    codes = q.contiguous().view(torch.float8_e4m3fn).float().view(rows, kb, 32)
    return (codes * torch.exp2(e - 127.0)[..., None]).view(rows, cols)


def _reference(case, eps=EPS):
    """The fp32 values the fold quantizes, from plain torch: the packed BF16 row of the float64 GEMV of the dequantized
    operands, then the producer's reference on it."""
    xq, xsf, wq, wsf, slots, quant, norms, rotary, positions = case
    packed = (_dequant(xq, xsf).double() @ _dequant(wq, wsf).double().T).to(torch.bfloat16)
    kv_data, kv_scale, index_k = _caches()
    q_weight, k_weight, index_q_weight, index_k_weight = norms
    return m3_producer.reference(
        packed, kv_data, kv_scale, index_k, slots, quant, eps,
        q_weight, k_weight, index_q_weight, index_k_weight, rotary, positions, HEADS_Q,
    )  # fmt: skip


# Tolerance (every comparison below): the kernel accumulates the exact MXFP8 products in fp32 and rounds the packed row
# to BF16 once, as the reference does from float64; a 6144-term fp32 sum of random-sign products sits far below a BF16
# ulp of its result, so the two packed rows differ by at most one BF16 ulp (2^-8 relative, 2^-7 at a binade edge). The
# RMSNorm's statistic then moves by at most that, and RoPE (a rotation) keeps the pair's magnitude, so before
# quantization the kernel's value is within delta = 2^-7 * (1 + 2^-3) < 2^-6 of the head row's largest magnitude
# (rounded up to 2^-6 for the approximate rsqrt). The quantization then adds one code step: E4M3 2^-3 relative or the
# subnormal step 2^-9; NVFP4 the producer test's E2M1 bound under the block's E4M3 scale. A wrong head mapping, norm
# weight or RoPE row is O(1) relative.
_DELTA = 2.0**-6


def _rowmax(x: torch.Tensor) -> torch.Tensor:
    return x.abs().amax(dim=-1, keepdim=True)


def _within_fp8(got: torch.Tensor, ref: torch.Tensor, name: str) -> None:
    got = got.float().reshape(ref.shape)
    err = (got - ref).abs()
    bound = ref.abs() * 2.0**-3 + 2.0**-9 + _DELTA * _rowmax(ref)
    assert bool((err <= bound).all()), (name, float((err - bound).max()))


def _check(case, q, iq, caches, eps=EPS) -> None:
    ref = _reference(case, eps)
    _within_fp8(q, ref["q"], "q")
    _within_fp8(iq, ref["index_q"], "index_q")
    kv_data, kv_scale, index_k = caches
    slots = case[4]
    for t in range(q.shape[0]):
        slot = int(slots[t])
        if slot < 0 or slot >= PAGES * PAGE:
            continue
        page, within = divmod(slot, PAGE)
        _within_fp8(index_k[page, 0, within], ref["index_k"][t], f"index_k token {t}")
        for (plane, name), head in ((p, h) for p in ((0, "k"), (1, "v")) for h in range(HEADS_KV)):
            scales = kv_scale[page, plane, head].reshape(-1)[scale_index(within, plane).cuda()]
            dq = decode_nvfp4_token(kv_data[page, plane, head, within], scales, KV_QUANT[1 + plane])
            r = (
                ref[name][t, head].bfloat16().float()
            )  # the kernel rounds K / V to BF16 before NVFP4
            # The producer test's NVFP4 bound (round to nearest E2M1 under the block's E4M3-rounded scale, the clip
            # at 6 units when that scale rounded down, one E4M3 step of slack), plus delta.
            qs = KV_QUANT[1 + plane]
            amax = r.view(-1, FP4_BLOCK).abs().amax(dim=1)
            unit = (qs * amax / 6.0).to(torch.float8_e4m3fn).float() / qs
            bound = torch.where(
                unit > 0, 1.15 * unit + (amax - 6.0 * unit / 1.15).clamp_min(0.0), amax
            )
            bound = bound.repeat_interleave(FP4_BLOCK) + _DELTA * float(r.abs().max()) + 1e-12
            assert bool(((dq - r).abs() <= bound).all()), (name, t, head)
    # Exact: a padded row (slot -1) or a slot past the pool writes nothing (a store, no arithmetic).
    owned = torch.zeros(PAGES * PAGE, dtype=torch.bool, device="cuda")
    owned[slots[(slots >= 0) & (slots < PAGES * PAGE)].long()] = True
    owned = owned.view(PAGES, PAGE)
    assert not bool(kv_data.permute(0, 3, 1, 2, 4)[~owned].any()), (
        "a K / V byte outside the owned slots"
    )
    assert not bool(index_k[:, 0].view(torch.uint8)[~owned].any()), (
        "an index-K byte outside the owned slots"
    )


def _fused(case, caches, eps=EPS, cfg=CFG):
    xq, xsf, wq, wsf, slots, quant, norms, rotary, positions = case
    tokens = xq.shape[0]
    q = torch.zeros(tokens, HEADS_Q, 128, dtype=torch.float8_e4m3fn, device="cuda")
    iq = torch.zeros(tokens, HEADS_INDEX, 128, dtype=torch.float8_e4m3fn, device="cuda")
    kv_data, kv_scale, index_k = caches
    q_weight, k_weight, index_q_weight, index_k_weight = norms
    ok = gemv.m3_mx_gemv_producer(
        xq, xsf, wq, wsf, q, iq, kv_data, kv_scale, index_k, slots, quant, eps,
        q_weight, k_weight, index_q_weight, index_k_weight, rotary, positions,
        cfg=cfg, use_pdl=True,
    )  # fmt: skip
    torch.cuda.synchronize()
    return ok, q, iq


# Tokens 1..8 (the decode / verify rows the fold serves), small and large projections, padded rows (slot -1) and a
# slot past the pool.
CASES = [
    (1, 21, 1.0, False),
    (2, 22, 1.0, False),
    (4, 23, 1.0, False),
    (4, 24, 40.0, False),
    (8, 25, 1.0, False),
    (8, 26, 0.01, False),
    (8, 27, 1.0, True),
]


@pytest.mark.parametrize(
    "tokens, seed, scale, bad_slots",
    CASES,
    ids=["t1", "t2", "t4", "t4-large", "t8", "t8-tiny", "t8-bad-slots"],
)
def test_fold_against_reference(tokens, seed, scale, bad_slots) -> None:
    """q, index-q (all heads) and every written cache value (both KV heads' NVFP4 K / V, index-K) against the plain
    torch reference, within the tolerance derived above."""
    case = _case(tokens, seed, scale, bad_slots)
    caches = _caches()
    ok, q, iq = _fused(case, caches)
    assert ok, (
        "the producer GEMV must serve the sparse QKV shape at <= 8 tokens on the split-8 config"
    )
    _check(case, q, iq, caches)

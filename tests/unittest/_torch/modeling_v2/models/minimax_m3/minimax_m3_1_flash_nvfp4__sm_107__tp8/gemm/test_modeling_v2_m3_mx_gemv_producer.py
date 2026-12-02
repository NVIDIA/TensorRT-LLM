# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Oracle for #117, the sparse QKV + index GEMV with the producer in its owner epilogue (mx_gemv
``m3_mx_gemv_producer``): q, index-q, the NVFP4 K / V cache (dequantized) and the FP8 index-K cache match today's chain
(the GEMV storing the packed BF16 row, then the producer kernel on it) within the tolerances derived at the comparison.
The fused kernel has no ``reference`` of its own: the chain of certified ops is its reference, with both producer
builds: the library's ``minimax_m3_producer_pw`` and, when the target's extension is loaded, its own
``minimax_m3_sm107_tp8_producer_pw`` (the copy the target dispatches, with its pre-wait step-input reads)."""

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp8.kernels.mx_gemv import (  # noqa: E501
    op as gemv,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops, has_op

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA device",
)

N, K = 12 * 128, 6144
HEADS_Q = 8
PAGE = 128
PAGES = 512
MAX_POSITIONS = 262144
EPS = 1e-6
KV_QUANT = (1.0, 0.37, 0.61)


def _case(tokens, seed, scale=1.0, bad_slots=False):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = (torch.randn(N, K, generator=g, device="cuda") * (scale / K**0.5)).to(torch.bfloat16)
    x = torch.randn(tokens, K, generator=g, device="cuda").to(torch.bfloat16)
    wq, wsf = torch.ops.trtllm.mxfp8_quantize(w, True)
    xq, xsf = torch.ops.trtllm.mxfp8_quantize(x, True)
    rotary = torch.randn(MAX_POSITIONS, 2, 32, device="cuda", generator=g)
    norms = [(torch.randn(128, device="cuda", generator=g) * 0.3).bfloat16() for _ in range(4)]
    slots = torch.randperm(PAGES * PAGE, device="cuda", generator=g)[:tokens].int()
    if bad_slots and tokens >= 3:
        slots[1] = -1
        slots[2] = PAGES * PAGE + 5
    positions = torch.randint(
        0, MAX_POSITIONS, (tokens,), device="cuda", dtype=torch.int32, generator=g
    )
    quant = torch.tensor(KV_QUANT, device="cuda")
    return xq.view(tokens, K), xsf, wq.view(N, K), wsf, slots, quant, norms, rotary, positions


def _caches():
    return (
        torch.zeros(PAGES, 2, 1, PAGE, 64, dtype=torch.uint8, device="cuda"),
        torch.zeros(PAGES, 2, 1, PAGE, 8, dtype=torch.uint8, device="cuda"),
        torch.zeros(PAGES, 1, PAGE, 128, dtype=torch.float8_e4m3fn, device="cuda"),
    )


def _chain(case, caches, producer, eps=EPS):
    xq, xsf, wq, wsf, slots, quant, norms, rotary, positions = case
    packed = gemv.m3_mx_gemv(xq, xsf, wq, wsf, use_pdl=True)
    assert packed is not None, "the sparse QKV shape must be served"
    if producer == "lib":
        q, iq = family_ops().minimax_m3_producer_pw(
            packed, *caches, slots, quant, eps, *norms, rotary, positions, HEADS_Q, True, True
        )
    else:
        q, iq = family_ops().minimax_m3_sm107_tp8_producer_pw(
            packed, *caches, slots, quant, eps, *norms, rotary, positions, True, True, True
        )
    torch.cuda.synchronize()
    return q, iq


def _fused(case, caches, eps=EPS):
    xq, xsf, wq, wsf, slots, quant, norms, rotary, positions = case
    tokens = xq.shape[0]
    q = torch.zeros(tokens, HEADS_Q, 128, dtype=torch.float8_e4m3fn, device="cuda")
    iq = torch.zeros(tokens, 1, 128, dtype=torch.float8_e4m3fn, device="cuda")
    kv_data, kv_scale, index_k = caches
    q_weight, k_weight, index_q_weight, index_k_weight = norms
    ok = gemv.m3_mx_gemv_producer(
        xq, xsf, wq, wsf, q, iq, kv_data, kv_scale, index_k, slots, quant, eps,
        q_weight, k_weight, index_q_weight, index_k_weight, rotary, positions,
        use_pdl=True,
    )  # fmt: skip
    assert ok, "the producer GEMV must serve the sparse QKV shape at <= 8 tokens"
    torch.cuda.synchronize()
    return q, iq


def _producers():
    out = ["lib"]
    if has_op("minimax_m3_sm107_tp8_producer_pw"):
        out.append("tp8")
    return out


_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _nvfp4_values(data, scale):
    """The NVFP4 cache [..., 128, 64] bytes (two E2M1 codes each) with its E4M3 scales [..., 128, 8] (one per 16
    values) -> fp32 [..., 128, 128] in units of the global KV scale, and the per-value block scale. Both sides are
    decoded the same way, so the nibble order does not matter for the comparison."""
    grid = torch.tensor(_E2M1, device=data.device)
    codes = torch.stack((data & 0xF, data >> 4), dim=-1).flatten(-2).long()
    vals = grid[codes & 0x7] * torch.where(codes >= 8, -1.0, 1.0)
    s = scale.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)
    return vals * s, s


#: (id, operands): random rows (t1 .. t8, out-of-range slots at t8).
CASES = [
    ("t1", lambda: _case(1, 21, 1.0, False)),
    ("t4-large", lambda: _case(4, 24, 40.0, False)),
    ("t8-tiny", lambda: _case(8, 26, 0.01, False)),
    ("t8-bad-slots", lambda: _case(8, 27, 1.0, True)),
]


@pytest.mark.parametrize("build", [c[1] for c in CASES], ids=[c[0] for c in CASES])
@pytest.mark.parametrize("producer", _producers())
def test_producer_gemv_matches_the_chain(build, producer) -> None:
    """Random rows at three magnitudes, and skipped / out-of-pool slots: the fused producer's outputs and cache writes
    against the chain's."""
    case = build()
    ref_caches = _caches()
    rq, riq = _chain(case, ref_caches, producer, EPS)
    caches = _caches()
    q, iq = _fused(case, caches, EPS)
    for name, a in zip(("q", "index_q", "kv_data", "kv_scale", "index_k"), (rq, riq, *ref_caches)):
        assert bool(a.contiguous().view(torch.uint8).any()), f"reference {name} is all zero"
    # Tolerance (q, index_q, index-K cache; E4M3 compared as fp32): atol=2**-9, rtol=2**-3 (one E4M3 code): the
    # fused GEMV and the chain's both accumulate the K=6144 MXFP8 products in fp32 and round once to BF16; their sums
    # differ only in order (relative 6144 * 2**-24 < 2**-11), moving the BF16 row by at most one ulp, which moves the
    # per-head RMSNorm / RoPE output across an E4M3 rounding boundary by at most one code (3 mantissa bits: 2**-3 of
    # the value; 2**-9 is the code step in the subnormal range).
    for name, a, b in (("q", q, rq), ("index_q", iq, riq), ("index_k", caches[2], ref_caches[2])):
        assert_close_to_reference(a.float(), b.float(), atol=2**-9, rtol=2**-3, what=name)
    v_f, s_f = _nvfp4_values(caches[0], caches[1])
    v_s, s_s = _nvfp4_values(ref_caches[0], ref_caches[1])
    # Tolerance (NVFP4 K / V block scales, E4M3): atol=2**-9, rtol=2**-3 (one E4M3 code): each is the block amax / 6
    # rounded to E4M3; an amax one BF16 ulp apart crosses at most one E4M3 rounding boundary (2**-9 is the code step
    # in the subnormal range, which the t8-tiny rows' scales reach).
    assert_close_to_reference(s_f, s_s, atol=2**-9, rtol=2**-3, what="kv_scale")
    # Tolerance (NVFP4 K / V values, in units of the reference block scale): atol=1.25, rtol=0.5: one E2M1 code step
    # on the grid {0, .5, 1, 1.5, 2, 3, 4, 6} is at most max(0.5, 0.5 * |value|), and a block scale one E4M3 code off
    # moves a code of at most 6 by 6 * 2**-3 = 0.75. A wrong layout, rope or dropped norm moves most values by several
    # codes and their block scales by more than one code.
    unit = s_s.clamp_min(torch.finfo(torch.float32).tiny)
    assert_close_to_reference(v_f / unit, v_s / unit, atol=1.25, rtol=0.5, what="kv_data")

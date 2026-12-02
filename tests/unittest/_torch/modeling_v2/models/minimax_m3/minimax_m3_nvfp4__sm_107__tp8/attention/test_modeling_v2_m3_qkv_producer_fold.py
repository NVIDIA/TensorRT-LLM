# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for this target's QKV producer fold (ops/attention/m3_qkv_producer_fold): the sparse QKV + index GEMV with
the producer in its epilogue, against the producer's fp32 reference on the dequantized product: the FP8 outputs and
the index-K cache within one E4M3 step, the decoded NVFP4 K / V cache within one E2M1 step of their block scale, and
cache pages no live slot maps to left untouched."""

import zlib

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8.ops.attention.m3_qkv_producer_fold import (  # noqa: E501
    m3_qkv_producer_fold as op,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m3_producer_sm107 import (  # noqa: E501
    FP4_BLOCK,
    decode_nvfp4_token,
    scale_index,
)

__extra_import_path__ = ["../../../.."]
from _validating import validating  # noqa: E402 — needs the path declared above

if not torch.cuda.is_available():
    pytest.skip("requires a CUDA device", allow_module_level=True)

N, K = 12 * 128, 6144
HEADS_Q = 8
PAGE = 128
PAGES = 512
MAX_POSITIONS = 262144
EPS = 1e-6
KV_QUANT = (1.0, 0.37, 0.61)


def _case(tokens: int, seed: int, scale: float, bad_slots: bool):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = (torch.randn(N, K, generator=g, device="cuda") * (scale / K**0.5)).to(torch.bfloat16)
    x = torch.randn(tokens, K, generator=g, device="cuda").to(torch.bfloat16)
    wq, wsf = torch.ops.trtllm.mxfp8_quantize(w, True)
    xq, xsf = torch.ops.trtllm.mxfp8_quantize(x, True)
    rotary = torch.randn(MAX_POSITIONS, 2, 32, device="cuda", generator=g)
    norms = [(torch.randn(128, device="cuda", generator=g) * 0.3).bfloat16() for _ in range(4)]
    slots = torch.randperm(PAGES * PAGE, device="cuda", generator=g)[:tokens].int()
    if bad_slots:
        # CUDA-graph padding rows: slots outside the pool are skipped.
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


def _args(case, caches, require: bool = True):
    xq, xsf, wq, wsf, slots, quant, norms, rotary, positions = case
    return (xq, xsf, wq, wsf, *caches, slots, quant, EPS, *norms, rotary, positions, True, require)


def _within_fp8(out: torch.Tensor, ref: torch.Tensor, name: str) -> None:
    # One E4M3 step (3 mantissa bits) of the value, or its smallest subnormal step (the producer test's band).
    err = (out.float() - ref).abs()
    assert bool((err <= ref.abs() * 2.0**-3 + 2.0**-9).all()), (name, float(err.max()))


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell) -> None:
    spec = cell.spec
    tokens = spec["tokens"]
    case = _case(
        tokens, zlib.crc32(cell.why.encode()) % 2**31, spec["scale"], spec.get("bad_slots", False)
    )
    caches = _caches()
    args = _args(case, caches)
    with validating(op):
        q, index_q = op(*args)
    torch.cuda.synchronize()
    assert q.shape == (tokens, HEADS_Q * 128) and index_q.shape == (tokens, 128)
    ref = op.reference(*args)
    _within_fp8(q.view(tokens, HEADS_Q, 128), ref["q"], "q")
    _within_fp8(index_q, ref["index_q"], "index_q")

    kv_data, kv_scale, index_k = caches
    slots = case[4]
    live = torch.zeros(PAGES, dtype=torch.bool, device="cuda")
    checked = 0
    for t in range(tokens):
        slot = int(slots[t])
        if slot < 0 or slot >= PAGES * PAGE:
            continue
        page, within = divmod(slot, PAGE)
        live[page] = True
        _within_fp8(index_k[page, 0, within], ref["index_k"][t], f"index_k token {t}")
        for plane, name in ((0, "k"), (1, "v")):
            scales = kv_scale[page, plane, 0].reshape(-1)[scale_index(within, plane).cuda()]
            dq = decode_nvfp4_token(kv_data[page, plane, 0, within], scales, KV_QUANT[1 + plane])
            r = ref[name][t].bfloat16().float()
            # Tolerance: the producer test's NVFP4 band (round to nearest E2M1 under the block's E4M3-rounded scale:
            # half the widest E2M1 step, one unit s / quant_scale, plus the clipping at 6 units when s rounded down;
            # 1.15 covers a scale one E4M3 code up from the kernel's approximate reciprocals), plus 2**-7 |r|: the
            # fused GEMV's BF16 packed row may sit one BF16 ulp (2**-8) off the reference's (its K = 6144 sum order),
            # which the per-head RMSNorm passes on at most doubled.
            qs = KV_QUANT[1 + plane]
            amax = r.view(-1, FP4_BLOCK).abs().amax(dim=1)
            unit = (qs * amax / 6.0).to(torch.float8_e4m3fn).float() / qs
            bound = torch.where(
                unit > 0, 1.15 * unit + (amax - 6.0 * unit / 1.15).clamp_min(0.0), amax
            )
            bound = bound.repeat_interleave(FP4_BLOCK) + 2.0**-7 * r.abs() + 1e-12
            assert bool(((dq - r).abs() <= bound).all()), (name, t, float((dq - r).abs().max()))
        checked += 1
    assert checked >= tokens - 2
    # Tolerance: exact; pages no live slot maps to are not written (no arithmetic: padding rows' slots are skipped).
    for name, cache in zip(("kv_data", "kv_scale", "index_k"), caches):
        assert not bool(cache[~live].view(torch.uint8).any()), (
            f"{name}: a page no live slot maps to was written"
        )

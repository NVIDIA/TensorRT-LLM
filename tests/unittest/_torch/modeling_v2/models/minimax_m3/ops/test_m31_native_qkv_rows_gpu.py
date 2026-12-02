# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TP2CTX_QKV_ROWS: the rows producer against its reference, the per-token NVFP4 QKV + indexer producer.

minimax_m31_nvfp4_qkv_indexer_producer_rows (one warp per head slot and 4 consecutive tokens) against
minimax_m3_nvfp4_qkv_indexer_norm_rope_kv_insert on the same inputs, at the tp2ctx per-rank geometry (32 query heads, 2
KV heads, 2 index heads): FP8 q / index-q and the written slots of every paged cache (NVFP4 K/V data and scales, FP8
index-K) within the tolerances derived at ``_assert_like_reference``, the untouched slots exactly, for chunk lengths on
and off the 4-token warp boundary.
GPU: SM107, where the family library carries the op.

(A family native op, run by the MiniMax-M3.1-Flash tp2ctx and dep2ctx targets; moved here from the tp2ctx test
directory.)
"""

import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402

HQ, HKV, HIDX, D, PAGE = 32, 2, 2, 128, 128
_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _inputs(num_tokens, num_pages, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"
    packed = torch.randn(num_tokens, (HQ + 2 * HKV + HIDX + 1) * D, generator=g, device=dev).to(
        torch.bfloat16
    )
    kv_data = torch.randint(
        0, 256, (num_pages, 2, HKV, PAGE, D // 2), generator=g, device=dev, dtype=torch.uint8
    )
    kv_scale = torch.randint(
        0, 256, (num_pages, 2, HKV, PAGE, D // 16), generator=g, device=dev, dtype=torch.uint8
    )
    index_k = torch.randint(
        0, 256, (num_pages, 1, PAGE, D), generator=g, device=dev, dtype=torch.uint8
    ).view(torch.float8_e4m3fn)
    slots = torch.randperm(num_pages * PAGE, generator=g, device=dev)[:num_tokens].to(torch.int32)
    quant = torch.tensor([1.0, 0.75, 1.25], device=dev, dtype=torch.float32)
    weights = [torch.randn(D, generator=g, device=dev).to(torch.bfloat16) * 0.1 for _ in range(4)]
    max_pos = 65536
    inv = 1.0 / (5_000_000.0 ** (torch.arange(0, 64, 2, device=dev, dtype=torch.float32) / 64))
    freq = torch.outer(torch.arange(max_pos, device=dev, dtype=torch.float32), inv)
    rope = torch.stack((freq.cos(), freq.sin()), dim=1).contiguous()
    positions = torch.randint(0, max_pos, (num_tokens,), generator=g, device=dev, dtype=torch.int32)
    return packed, kv_data, kv_scale, index_k, slots, quant, weights, rope, positions


def _run(op, inputs):
    packed, kv_data, kv_scale, index_k, slots, quant, weights, rope, positions = inputs
    kv_data, kv_scale, index_k = kv_data.clone(), kv_scale.clone(), index_k.clone()
    q, index_q = op(
        packed,
        kv_data,
        kv_scale,
        index_k,
        slots,
        quant,
        HQ,
        HKV,
        HIDX,
        D,
        64,
        1e-6,
        *weights,
        rope,
        positions,
    )
    torch.cuda.synchronize()
    return q, index_q, kv_data, kv_scale, index_k


def _e2m1(packed: torch.Tensor) -> torch.Tensor:
    """Values of packed E2M1 bytes [..., n / 2] -> [..., n] (both sides unpack alike)."""
    b = packed.long()
    codes = torch.stack([b & 0xF, b >> 4], dim=-1).flatten(-2)
    vals = torch.tensor(_E2M1, device=packed.device)[codes & 7]
    return torch.where(codes >= 8, -vals, vals)


def _assert_like_reference(ref, got, slots, num_pages, what) -> None:
    """Hold the rows producer's outputs to the per-token producer's.

    Both norm and rope the same bf16 rows in fp32 (sums of squares over D=128 in another order: relative
    128 * 2**-24; RoPE products from the same cos / sin table) and round to bf16 before quantizing, so a value moves by
    at most one bf16 ulp (2**-8 relative) before its quantization:
    - FP8 q, index-q and index-K: one E4M3 code (rtol 2**-3; atol 2**-9, the subnormal step), in stored units (the
      same per-tensor scale on both sides);
    - NVFP4 K / V: the E4M3 block scale (amax / 6 at the global scale) within one E4M3 code (rtol 2**-3, atol 2**-9);
      the E2M1 values in units of the reference's block scale within one E2M1 step of the grid
      {0, .5, 1, 1.5, 2, 3, 4, 6} (atol 0.5 below 2, rtol 0.5 above) plus the scale's code (2**-3 of the value);
    - every slot no token writes: exact (nothing writes it; both start from the same bytes).
    A wrong head, slot or layout, or a dropped norm / rotation, is many codes off."""
    q, index_q, kv_data, kv_scale, index_k = got
    rq, rindex_q, rkv_data, rkv_scale, rindex_k = ref
    for name, a, b in (("q", q, rq), ("index_q", index_q, rindex_q)):
        assert_close_to_reference(
            a.float(), b.float(), atol=2**-9, rtol=2**-3, what=f"{what} {name}"
        )
    written = torch.zeros(num_pages, PAGE, dtype=torch.bool, device=slots.device)
    written.view(-1)[slots.long()] = True
    # [pages, PAGE, ...]: the slot axis first, so a mask over (page, offset) selects whole slots.
    kd, rkd = (t.permute(0, 3, 1, 2, 4) for t in (kv_data, rkv_data))
    ks, rks = (t.permute(0, 3, 1, 2, 4) for t in (kv_scale, rkv_scale))
    ik, rik = (t.view(torch.uint8).permute(0, 2, 1, 3) for t in (index_k, rindex_k))
    for name, a, b in (("kv_data", kd, rkd), ("kv_scale", ks, rks), ("index_k", ik, rik)):
        # Tolerance: exact; nothing writes these slots.
        assert torch.equal(a[~written], b[~written]), f"{what} {name}: an untouched slot changed"
    sf, rsf = (t[written].view(torch.float8_e4m3fn).float() for t in (ks, rks))
    # A written slot's scale byte that decodes to NaN is one the producer leaves as the cache held it (both start from
    # the same random bytes): exact there, data and scale bytes alike.
    nan = torch.isnan(rsf)
    assert torch.equal(torch.isnan(sf), nan), f"{what} kv_scale: NaN scale bytes in other blocks"
    kept = nan.unsqueeze(-1).expand(*nan.shape, 8)
    kdw, rkdw = kd[written].view(*sf.shape, 8), rkd[written].view(*sf.shape, 8)
    assert torch.equal(kdw[kept], rkdw[kept]), (
        f"{what} kv_data: a block left as the cache held it changed"
    )
    sf, rsf = sf[~nan], rsf[~nan]
    assert_close_to_reference(sf, rsf, atol=2**-9, rtol=2**-3, what=f"{what} kv_scale")
    ratio = torch.where(rsf > 0, sf / rsf.clamp_min(2**-9), torch.ones_like(sf))
    v = _e2m1(kdw[~nan].reshape(-1, 8)).view(*sf.shape, 16) * ratio.unsqueeze(-1)
    rv = _e2m1(rkdw[~nan].reshape(-1, 8)).view(*sf.shape, 16)
    assert_close_to_reference(v, rv, atol=0.5, rtol=0.5 + 2**-3, what=f"{what} kv_data")
    a, b = (t[written].view(torch.float8_e4m3fn).float() for t in (ik, rik))
    assert_close_to_reference(a, b, atol=2**-9, rtol=2**-3, what=f"{what} index_k")


@pytest.mark.parametrize("num_tokens", [1029, 8192])
def test_rows_producer(num_tokens):
    if not torch.cuda.is_available() or get_sm_version() != 107:
        pytest.skip("SM107 (Rubin) only")
    rows_op = getattr(family_ops(), "minimax_m31_nvfp4_qkv_indexer_producer_rows", None)
    assert rows_op is not None, (
        "the family library lacks minimax_m31_nvfp4_qkv_indexer_producer_rows"
    )
    num_pages = num_tokens // PAGE + 8
    inputs = _inputs(num_tokens, num_pages=num_pages, seed=num_tokens)
    ref = _run(torch.ops.trtllm.minimax_m3_nvfp4_qkv_indexer_norm_rope_kv_insert, inputs)
    rows = _run(rows_op, inputs)
    # Tolerances: derived at _assert_like_reference.
    _assert_like_reference(ref, rows, inputs[4], num_pages, f"{num_tokens} tokens")

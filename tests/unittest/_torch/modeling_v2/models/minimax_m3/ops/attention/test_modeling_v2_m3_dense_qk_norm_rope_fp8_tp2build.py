# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the family's dense FP8 q/k/v entry on the TP2 build of the kernel
(ops/attention/m3_dense_qk_norm_rope_fp8_tp2build), at every cell's heads (M3 sm_107 TP2: 32 Q / 2 KV; M3 sm_107 TP8
and M3.1 TP8: 8 Q / 1 KV): the FP8 copy within one E4M3 code of the reference (the BF16 ``fused_qk_norm_rope`` output
cast to E4M3), and with ``kv_write`` the fused insert stores exactly the op's own K / V rows of the live rows into the
layer's HND view of the pool and every row's Q into ``q_compact`` (copies: exact)."""

import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers the trtllm ops)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m3_dense_qk_norm_rope_fp8_tp2build import (  # noqa: E501
    m3_dense_qk_norm_rope_fp8_tp2build as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
    pytest.skip("this entry runs on SM107 only", allow_module_level=True)

D, ROT = 128, 64
PAGES, LAYERS, LAYER, TPB = 64, 3, 1, 128


def _inputs(m: int, hq: int, hk: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    qkv = (torch.randn(m, (hq + 2 * hk) * D, device="cuda", generator=g) * 2).to(torch.bfloat16)
    pos = torch.randint(0, 1 << 20, (m,), device="cuda", generator=g, dtype=torch.int32)
    qw = (1 + 0.1 * torch.randn(D, device="cuda", generator=g)).to(torch.bfloat16)
    kw = (1 + 0.1 * torch.randn(D, device="cuda", generator=g)).to(torch.bfloat16)
    raw = torch.randint(
        0, 256, (PAGES, LAYERS, 2, hk * TPB * D), device="cuda", generator=g, dtype=torch.uint8
    )
    return (qkv, hq, hk, hk, ROT, 1e-6, qw, kw, 5e6, True, pos, True), raw, g


def _layer(raw: torch.Tensor, hk: int, dtype=torch.uint8) -> torch.Tensor:
    """The layer's HND view [pages, 2, kv heads, TPB, 128] of a multi-layer pool, strided as get_buffers returns it."""
    return raw.view(dtype)[:, LAYER].view(PAGES, 2, hk, TPB, D)


def _check_fp8(out: torch.Tensor, ref: torch.Tensor, why: str) -> None:
    # Tolerance: atol=2**-9, rtol=2**-3 (one E4M3 code), compared after dequantization: the kernel and the reference
    # (the catalog's BF16 fused_qk_norm_rope, then the cast) both norm and rope Q and K in fp32, round to BF16 and then
    # to E4M3; their fp32 values differ only in the order of the 128-term sum of squares and the rsqrt / sincos
    # rounding (a few fp32 ulps), which moves the BF16 rounding by at most one ulp and so the E4M3 rounding by at most
    # one code: 2**-3 of the value for normals, 2**-9 (the smallest subnormal step) below. V is a plain cast. A wrong
    # head, a missed norm or rope is many codes on most elements.
    assert_close_to_reference(out.float(), ref.float(), atol=2**-9, rtol=2**-3, what=why[:40])


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell) -> None:
    spec = cell.spec
    m, hq, hk = spec["m"], spec["q"], spec["kv"]
    args, raw, g = _inputs(m, hq, hk, seed=m * 7 + hq)
    ref = op.reference(*args)
    if not spec.get("kv_write"):
        _check_fp8(op(*args), ref, cell.why)
        return
    slots = torch.randperm(PAGES * TPB, device="cuda", generator=g)[:m].to(torch.int32)
    q_compact = torch.empty(m, hq, D, device="cuda", dtype=torch.float8_e4m3fn)
    ours_raw = raw.clone()
    out = op(*args, _layer(ours_raw, hk, torch.float8_e4m3fn), slots, m, q_compact)
    _check_fp8(out, ref, cell.why)
    # Tolerance: exact; the insert and the Q compaction copy the op's own E4M3 bytes (no floating point arithmetic).
    assert torch.equal(
        q_compact.view(m, hq * D).view(torch.uint8), out[:, : hq * D].view(torch.uint8)
    ), cell.why
    k = out.view(torch.uint8)[:, hq * D : (hq + hk) * D].reshape(m, hk, D)
    v = out.view(torch.uint8)[:, (hq + hk) * D :].reshape(m, hk, D)
    s = slots.long()
    want = raw.clone()
    pool = _layer(want, hk)
    pool[s // TPB, 0, :, s % TPB] = k
    pool[s // TPB, 1, :, s % TPB] = v
    assert torch.equal(ours_raw, want), cell.why

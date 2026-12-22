# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the ergo_qk_norm entry."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.attention.fused_qk_norm_rope import fused_qk_norm_rope
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.ergo_qk_norm import (
    ergo_qk_norm as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "ergo_qk_norm requires a CUDA device"
pytestmark = pytest.mark.skipif(
    torch.cuda.get_device_capability() != (10, 3),
    reason="certified on sm_103",
)

# Ergo's rms_norm_eps.
EPS = 1e-12
BF16 = torch.bfloat16

# A normalized head rounded to bf16 against the fp64 result rounded to bf16, per head. The two
# agree to the bit unless the kernel's fp32 value sits within its own error of a bf16 rounding
# boundary, where they land one bf16 step apart: at most 2 ulp of the head's largest value.
# Such elements are a few in ten thousand, so the RMS of the difference is far below one ulp.
# A head normalized with the other weight, or with a neighbour's RMS, is off by tens of percent.
ELEMENT_ULP = 2.0
RMS_ULP = 0.5


def _seed(text: str) -> int:
    return zlib.crc32(text.encode()) % 2**31


def _inputs(spec, seed):
    """`qkv` `[T, row]` bf16 whose heads have very different scales, and the two fp32 weights."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    t, hd = spec["tokens"], spec["head_dim"]
    heads = spec["heads_q"] + spec["heads_k"] + spec["heads_v"]
    x = torch.randn(t, heads, hd, generator=g, device="cuda")
    x = x * torch.exp(2.0 * torch.randn(t, heads, 1, generator=g, device="cuda"))
    qk_weight = (1.0 + 0.2 * torch.randn(2, hd, generator=g, device="cuda")).contiguous()
    return x.reshape(t, heads * hd).to(BF16), qk_weight


def _heads(qkv: torch.Tensor, spec) -> torch.Tensor:
    """The q and k heads as `[T * (heads_q + heads_k), head_dim]`, one row a head."""
    hd = spec["head_dim"]
    return qkv[:, : (spec["heads_q"] + spec["heads_k"]) * hd].reshape(-1, hd)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    spec = cell.spec
    qkv, qk_weight = _inputs(spec, _seed(cell.why))
    args = (qk_weight, EPS, spec["heads_q"], spec["heads_k"], spec["head_dim"])
    positions = (
        torch.arange(len(qkv), device=qkv.device, dtype=torch.int32) if spec.get("rotate") else None
    )
    ref = op.reference(qkv, *args, position_ids=positions)
    before = qkv.clone()
    out = op(qkv, *args, position_ids=positions)
    assert out is qkv, "the entry works in place and returns its argument"
    k_end = (spec["heads_q"] + spec["heads_k"]) * spec["head_dim"]
    assert torch.equal(out[:, k_end:], before[:, k_end:]), "the v heads are not written"
    assert_within_ulp(
        _heads(out, spec), _heads(ref, spec), element_ulp=ELEMENT_ULP, rms_ulp=RMS_ULP
    )
    if positions is not None:
        return  # RoPE mixes pairs with different channel weights after normalization.
    # Dividing a normalized head by its weight leaves `head / sqrt(mean_square + eps)`, whose
    # mean square is `mean_square / (mean_square + eps)`: 1 for all but the smallest heads.
    hq, hd = spec["heads_q"], spec["head_dim"]
    q = out[:, : hq * hd].reshape(-1, hq, hd).float() / qk_weight[0]
    mean_square = before[:, : hq * hd].reshape(-1, hq, hd).float().square().mean(-1)
    torch.testing.assert_close(
        q.square().mean(-1), mean_square / (mean_square + EPS), rtol=2e-2, atol=0.0
    )


def test_a_zero_head_stays_zero() -> None:
    """eps keeps an all-zero head finite: it normalizes to zero, not NaN."""
    qkv = torch.zeros(2, 20 * 128, dtype=BF16, device="cuda")
    out = op(qkv, torch.ones(2, 128, device="cuda"), EPS, 16, 2, 128)
    assert torch.count_nonzero(out) == 0 and torch.isfinite(out.float()).all()


@pytest.mark.parametrize(
    "case", ["bf16_weight", "one_weight_row", "expanded_row", "head_dim_not_a_power_of_two"]
)
def test_guard(case) -> None:
    spec = dict(tokens=3, heads_q=4, heads_k=1, heads_v=1, head_dim=64)
    qkv, qk_weight = _inputs(spec, 3)
    args = [qkv, qk_weight, EPS, 4, 1, 64]
    op.is_valid(*args)
    match = None
    if case == "bf16_weight":
        args[1], match = qk_weight.to(BF16), "fp32"
    elif case == "one_weight_row":
        args[1], match = qk_weight[:1].contiguous(), "fp32"
    elif case == "expanded_row":
        # One row as three: the programs of a head would all write the same addresses.
        args[0], match = qkv[:1].expand(3, -1), "overlap"
    else:
        args[0] = torch.zeros(3, 6 * 48, dtype=BF16, device="cuda")
        args[1] = torch.ones(2, 48, device="cuda")
        args[5], match = 48, "power of two"
    with pytest.raises(AssertionError, match=match):
        op.is_valid(*args)


@pytest.mark.parametrize("queries", [4, 8])
def test_local_rope_matches_native_at_long_positions_on_graph_replay(queries):
    spec = dict(tokens=36, heads_q=queries, heads_k=1, heads_v=1, head_dim=128)
    x, weight = _inputs(spec, 825)
    work = x.clone()
    storage = torch.zeros(2 * len(x), device=x.device, dtype=torch.int32)
    pos = storage[::2]
    eps = 1e-12
    args = (weight, eps, queries, 1, 128)
    op(work, *args, position_ids=pos)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op(work, *args, position_ids=pos)
    work.copy_(x)
    pos.copy_(torch.tensor([0, 511, 8191, 65535, 1048574, 1048575], device=x.device).repeat(6))
    graph.replay()
    ref = op(x.clone(), *args)
    unused = torch.zeros(128, device=x.device, dtype=BF16)
    fused_qk_norm_rope(
        ref,
        num_heads_q=queries,
        num_heads_k=1,
        num_heads_v=1,
        head_dim=128,
        rotary_dim=128,
        eps=eps,
        q_weight=unused,
        k_weight=unused,
        base=1_000_000.0,
        is_neox=False,
        position_ids=pos.contiguous(),
        is_qk_norm=False,
    )
    assert torch.equal(work.view(torch.uint8), ref.view(torch.uint8))

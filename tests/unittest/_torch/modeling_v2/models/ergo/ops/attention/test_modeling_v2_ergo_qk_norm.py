# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the ergo_qk_norm entry."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.ergo_paged_kv import ergo_append_kv
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.ergo_qk_norm import (
    ergo_qk_norm as op,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.ergo_qk_norm import (
    ergo_qk_norm_append as append_op,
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
    kwargs = dict(
        group_rows=spec.get("group_rows", False),
        enable_pdl=spec.get("pdl", False),
        head_groups=spec.get("head_groups", False),
    )
    ref = op.reference(qkv, *args, position_ids=positions, **kwargs)
    before = qkv.clone()
    out = op(qkv, *args, position_ids=positions, **kwargs)
    assert out is qkv, "the entry works in place and returns its argument"
    k_end = (spec["heads_q"] + spec["heads_k"]) * spec["head_dim"]
    assert torch.equal(out[:, k_end:], before[:, k_end:]), "the v heads are not written"
    assert_within_ulp(
        _heads(out, spec), _heads(ref, spec), element_ulp=ELEMENT_ULP, rms_ulp=RMS_ULP
    )
    if positions is not None:
        return  # RoPE mixes channels after weighting, so division cannot recover the normalized head.
    # Dividing a normalized head by its weight leaves `head / sqrt(mean_square + eps)`, whose
    # mean square is `mean_square / (mean_square + eps)`: 1 for all but the smallest heads.
    hq, hd = spec["heads_q"], spec["head_dim"]
    q = out[:, : hq * hd].reshape(-1, hq, hd).float() / qk_weight[0]
    mean_square = before[:, : hq * hd].reshape(-1, hq, hd).float().square().mean(-1)
    torch.testing.assert_close(
        q.square().mean(-1), mean_square / (mean_square + EPS), rtol=2e-2, atol=0.0
    )


# MV2-EXCEPTION(unit-test): head groups promise the per-head programs' bits, not only the ULP band
@pytest.mark.parametrize("rotate", [False, True], ids=["global", "local"])
def test_head_groups_match_per_head_programs(rotate) -> None:
    """A 16K-row DEP8 context step: head-group programs write the per-head programs' bits."""
    spec = dict(tokens=16_383, heads_q=64, heads_k=8, heads_v=8, head_dim=128)
    qkv, qk_weight = _inputs(spec, _seed(f"head groups {rotate}"))
    positions = None
    if rotate:
        g = torch.Generator(device="cuda").manual_seed(_seed("positions"))
        positions = torch.randint(
            0, 1 << 19, (len(qkv),), generator=g, device="cuda", dtype=torch.int32
        )
    args = (qk_weight, EPS, spec["heads_q"], spec["heads_k"], spec["head_dim"])
    per_head = op(qkv.clone(), *args, position_ids=positions, group_rows=True)
    grouped = op(qkv.clone(), *args, position_ids=positions, group_rows=True, head_groups=True)
    assert torch.equal(grouped.view(torch.int16), per_head.view(torch.int16))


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


def _pages(lengths: tuple[int, ...], heads_kv: int, seed: int):
    """Shuffled K and V page tables of each request and an E4M3 pool of stale values."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    per_request = max(-(-max(lengths) // 32), 1)
    blocks = 2 * per_request * len(lengths) + 1
    table = (
        torch.randperm(blocks, generator=g, device="cuda")[: blocks - 1]
        .view(len(lengths), 2, per_request)
        .int()
    )
    pool = (torch.randn(blocks, heads_kv, 32, 128, generator=g, device="cuda") * 4).to(
        torch.float8_e4m3fn
    )
    return table, pool


def _appended(qkv, pool, table, seq, width):
    """`ergo_append_kv`'s pool after a verify step that appends the rows of `qkv`."""
    none = seq.new_zeros(0)
    return ergo_append_kv.reference(
        qkv,
        pool,
        table,
        seq,
        seq.new_zeros(1),
        none,
        none,
        context_rows=0,
        gen_q=width,
        max_q=width,
    )


@pytest.mark.parametrize("cell", append_op.CELLS, ids=[c.why[:48] for c in append_op.CELLS])
def test_append_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(append_op)
    spec = cell.spec
    lengths, width, heads_q = spec["lengths"], spec.get("width", 9), spec.get("heads_q", 64)
    heads_kv = 1 if heads_q == 8 else 8
    shape = dict(
        tokens=width * len(lengths),
        heads_q=heads_q,
        heads_k=heads_kv,
        heads_v=heads_kv,
        head_dim=128,
    )
    qkv, qk_weight = _inputs(shape, cell.seed_base())
    table, pool = _pages(lengths, heads_kv, cell.seed_base())
    seq = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    args = (qk_weight, EPS, heads_q, pool.clone(), table, seq)
    ref, _ = append_op.reference(qkv, *args, width=width)
    before = qkv.clone()
    out, pages = append_op(qkv, *args, width=width)
    k_end = (heads_q + heads_kv) * 128
    assert torch.equal(out[:, k_end:], before[:, k_end:]), "the v heads are not written"
    assert_within_ulp(
        _heads(out, shape), _heads(ref, shape), element_ulp=ELEMENT_ULP, rms_ulp=RMS_ULP
    )
    # The append stores the BF16 k heads the norm wrote, and the v heads as they are.
    expected = _appended(out, pool, table, seq, width)
    assert torch.equal(pages.view(torch.uint8), expected.view(torch.uint8))


# MV2-EXCEPTION(unit-test): the DEP16 fold promises the bits of the two launches it replaces
@pytest.mark.parametrize("lengths", [(9,), (100, 4, 33, 40, 9), tuple(33 + i for i in range(12))])
def test_dep16_append_matches_norm_then_append(lengths: tuple[int, ...]) -> None:
    """A DEP16 global layer's verify rows: the folded launch writes the bits of the four-row q/k
    norm, then of `ergo_append_kv`."""
    shape = dict(tokens=9 * len(lengths), heads_q=64, heads_k=8, heads_v=8, head_dim=128)
    qkv, qk_weight = _inputs(shape, _seed(f"fold {lengths}"))
    table, pool = _pages(lengths, 8, _seed(f"pages {lengths}"))
    seq = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    plain_qkv, plain_pool = qkv.clone(), pool.clone()
    op(plain_qkv, qk_weight, EPS, 64, 8, 128, group_rows=True)
    none = seq.new_zeros(0)
    ergo_append_kv(
        plain_qkv,
        plain_pool,
        table,
        seq,
        seq.new_zeros(1),
        none,
        none,
        context_rows=0,
        gen_q=9,
        max_q=9,
    )
    append_op(qkv, qk_weight, EPS, 64, pool, table, seq, width=9)
    torch.cuda.synchronize()
    assert torch.equal(qkv.view(torch.int16), plain_qkv.view(torch.int16))
    assert torch.equal(pool.view(torch.uint8), plain_pool.view(torch.uint8))

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 reference cells for Ergo's packed queries, paged KV and causal attention."""

import functools
from collections.abc import Callable
from itertools import accumulate

import pytest
import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.ergo.kernels.paged_verify import PagedVerifyPlan
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.ergo_cudnn_prefill import (
    ergo_cudnn_prefill,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.ergo_head_prefill import (
    SPLIT_ROWS,
    SplitWorkspace,
    ergo_head_prefill,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.ergo_paged_kv import (
    ergo_append_kv,
    ergo_stage_kv,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.ergo_paged_prefill import (
    ergo_paged_prefill,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.ergo_paged_verify import (
    ergo_paged_verify,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.ergo_qk_norm import ergo_qk_norm
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.ergo_qkv import (
    QkvProjectionPlan,
    ergo_qkv,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.ergo_ragged_prefill import (
    RaggedOffsets,
    RaggedWorkspace,
    ergo_ragged_prefill,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.ergo_sliding_attention import (
    SlidingAttention,
    ergo_sliding_attention,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.ergo_split_context import (
    ContextWorkspace,
    SplitContextBatch,
    ergo_split_context,
)

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103",
)

BF16 = torch.bfloat16
E4M3 = torch.float8_e4m3fn


def _i32(values) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int32, device="cuda")


def _check_attention(op: OpWrapper, *args, **kwargs) -> None:
    expected = op.reference(*args, **kwargs)
    # The kernels round attention probabilities to BF16 before the value product.
    torch.testing.assert_close(op(*args, **kwargs), expected, atol=0.012, rtol=0.017)


def _probe(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
    # Rounding the query to E4M3 would tie the two scores and produce zero.
    q.zero_()
    q[..., 0] = 1.03125
    q[..., 1] = 1.0
    k.zero_()
    k[..., :2, :2] = torch.tensor([[128.0, -128.0], [-128.0, 128.0]], device=k.device).to(k.dtype)
    v[..., 0, :].fill_(1)
    v[..., 1, :].fill_(-1)


def _append(cell: Cell, rng: torch.Generator) -> None:
    s = cell.spec
    h, ctx = s.get("kv_heads", 1), s["ctx"]
    width = 9 if ctx else 1
    kv = tuple(n + 25 for n in ctx)
    lengths = (*kv, 34, 0)
    qkv = (
        400
        * torch.randn(
            sum(ctx) + 2 * width, (s.get("group", 8) + 2) * h * 128, device="cuda", generator=rng
        )
    ).bfloat16()
    table = torch.randperm(4 * len(lengths), device="cuda", dtype=torch.int32, generator=rng).view(
        -1, 2, 2
    )
    pool = torch.ones(table.numel() + 1, h, 32, 128, device="cuda").to(E4M3)
    args = (
        qkv,
        pool,
        table,
        _i32(lengths),
        _i32(tuple(accumulate(ctx, initial=0))),
        _i32(ctx),
        _i32(kv),
    )
    kw = dict(context_rows=sum(ctx), gen_q=width, max_q=max((*ctx, width)))
    expected = ergo_append_kv.reference(*args, **kw)
    actual = ergo_append_kv(*args, **kw)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


def _stage(cell: Cell, rng: torch.Generator) -> None:
    s = cell.spec
    h, pages = s.get("kv_heads", 1), s["pages"]
    width = max(pages)
    table = torch.randperm(
        (len(pages) + 1) * 2 * width, device="cuda", generator=rng, dtype=torch.int32
    ).view(-1, 2, width)
    pool = torch.randn(table.numel(), h, 32, 128, device="cuda", generator=rng).to(E4M3)
    if s.get("packed"):
        first = s.get("first_head", 0)
        if s.get("pair"):
            # One sent head gathers its pages into a separate K and V plane.
            pool = pool[:, first : first + 1]
            buf = torch.zeros((2, sum(pages) + 2, 32, 128), device="cuda", dtype=E4M3)
            k, v = buf[:, 1:].unsqueeze(2).unbind()
        else:
            # An owner sends the heads from `first` on.
            pool = pool[:, first:]
            buf = torch.zeros((pool.size(1), 2, sum(pages) + 2, 32, 128), device="cuda", dtype=E4M3)
            k, v = buf[:, :, 1:].permute(1, 2, 0, 3, 4).unbind()
    else:
        k = torch.full((sum(pages) + 1, h, 32, 128), -701.0, device="cuda", dtype=BF16)
        v = -k
    args = (
        pool,
        table,
        _i32(list(range(len(pages), 0, -1))),
        _i32(pages),
        _i32(tuple(accumulate(pages, initial=0))[:-1]),
        k,
        v,
    )
    lengths = s.get("lengths")
    compact = (_i32(tuple(accumulate(lengths, initial=3))[:-1]), _i32(lengths)) if lengths else None
    expected = ergo_stage_kv.reference(*args, max_pages=width, compact=compact)
    actual = ergo_stage_kv(*args, max_pages=width, compact=compact)
    for a, b in zip(actual, expected, strict=True):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.fixture(scope="module")
def qkv_plan() -> QkvProjectionPlan:
    return QkvProjectionPlan(
        torch.device("cuda", torch.cuda.current_device()),
        eps=1e-12,
        theta=1_000_000.0,
        enable_pdl=get_env_enable_pdl(),
    )


@pytest.mark.parametrize("cell", ergo_qkv.CELLS, ids=lambda c: c.why)
def test_qkv(
    cell: Cell,
    qkv_plan: QkvProjectionPlan,
    certifying: Callable[[OpWrapper], None],  # noqa: F811
) -> None:
    certifying(ergo_qkv)
    rng = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    # Small integers keep the split-K partial sums exact.
    x = torch.randint(-5, 6, (9, 8192), generator=rng, device="cuda", dtype=BF16)
    weight = torch.randint(-5, 6, (768, 8192), generator=rng, device="cuda", dtype=BF16).t()
    args = x, weight, 1 + 0.2 * torch.randn((2, 128), device="cuda", generator=rng), qkv_plan
    if cell.spec.get("local"):
        pos = torch.arange(9, device="cuda", dtype=torch.int32)
        expected = ergo_qkv.reference(*args, positions=pos)
        actual = ergo_qkv(*args, positions=pos)
    else:
        table = _i32([[[3, 1, -1], [0, 2, -1]]])[:, :, :2]
        if not cell.spec["length"]:
            table.fill_(-1)
        kw = dict(table=table, lengths=_i32([cell.spec["length"]]))
        pool = torch.ones((5, 1, 32, 128), device="cuda").to(E4M3)
        expected = ergo_qkv.reference(*args)
        before = pool.clone()
        actual = ergo_qkv(*args, pool=pool, **kw)
        # Check the cast and page addresses using the rounded K that the projection returned.
        # The separate ULP check below compares the normalization with FP64.
        empty = kw["lengths"][:0]
        ref_pool = ergo_append_kv.reference(
            actual,
            before,
            table,
            kw["lengths"],
            empty,
            empty,
            empty,
            context_rows=0,
            gen_q=9,
            max_q=9,
        )
        assert torch.equal(pool.view(torch.uint8), ref_pool.view(torch.uint8))
    assert torch.equal(actual[:, -128:], expected[:, -128:])
    assert_within_ulp(
        actual[:, :-128].reshape(-1, 128),
        expected[:, :-128].reshape(-1, 128),
        element_ulp=2.0,
        rms_ulp=0.5,
    )


@pytest.fixture(scope="module")
def sliding_plan() -> SlidingAttention:
    return SlidingAttention(
        torch.device("cuda", torch.cuda.current_device()), enable_pdl=get_env_enable_pdl()
    )


@pytest.mark.parametrize("cell", ergo_sliding_attention.CELLS, ids=lambda c: c.why)
def test_sliding(
    cell: Cell,
    sliding_plan: SlidingAttention,
    certifying: Callable[[OpWrapper], None],  # noqa: F811
) -> None:
    certifying(ergo_sliding_attention)
    rng = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    n = cell.spec["length"]
    batch = cell.spec.get("batch", 1)
    fused = cell.spec.get("fused", False)
    lengths = [n] * batch
    if batch > 1 or "kv_heads" in cell.spec:
        sliding_plan = SlidingAttention(
            sliding_plan.device,
            get_env_enable_pdl(),
            kv_heads=cell.spec.get("kv_heads", 8),
            splits=cell.spec.get("splits", 6 if batch == 5 else 5),
            heads_per_kv=8,
            fused=fused,
        )
        if batch > 1:
            lengths[-1] = 0
    start, end = max(0, n - 512 - 8) // 32, (n + 31) // 32
    live = end - start
    table = torch.full((batch, 2, end + 3), -1, device="cuda", dtype=torch.int32)
    pages = 2 * live * batch
    table[:, :, start:end] = torch.randperm(
        pages, device="cuda", generator=rng, dtype=torch.int32
    ).view(batch, 2, live)
    pool = torch.randn(
        pages + 2, sliding_plan.kv_heads, 32, 128, device="cuda", generator=rng
    ).bfloat16()
    if n % 32:
        pool[table[0, 1, end - 1], :, n % 32 :].fill_(torch.nan)
    width = sliding_plan.heads * 128
    packed = width + 2 * sliding_plan.kv_heads * 128
    qkv = torch.randn(9 * batch, packed + 8, device="cuda", generator=rng).bfloat16()[:, :packed]
    out = torch.full((9 * batch, width + 8), torch.nan, device="cuda", dtype=BF16)
    args = sliding_plan, qkv, pool, table, _i32(lengths), out[:, :width]
    extra = _sliding_norm(lengths, rng) if fused else {}
    raw = qkv.clone()
    expected, pages = ergo_sliding_attention.reference(*args, **extra)
    actual, written = ergo_sliding_attention(*args, **extra)
    if fused:
        # Normalized keys round to BF16 next to the FP64 norm's; values are copied.
        assert torch.equal(qkv.view(torch.int16), raw.view(torch.int16))
        diff = written.view(torch.int16) != pages.view(torch.int16)
        changed = diff.flatten(1).any(1).nonzero().flatten()
        values = table[:, 1].flatten()
        assert not torch.isin(changed, values[values >= 0]).any()
        if changed.numel():
            assert_within_ulp(
                written[changed].reshape(-1, 128),
                pages[changed].reshape(-1, 128),
                element_ulp=2.0,
                rms_ulp=0.5,
            )
    else:
        assert torch.equal(written.view(torch.uint8), pages.view(torch.uint8))
    assert out[:, width:].isnan().all()
    torch.testing.assert_close(actual, expected, atol=0.012, rtol=0.017)


def _sliding_norm(lengths: list[int], rng: torch.Generator) -> dict:
    """Ergo's q/k norm weights and eps, and the verify rows' RoPE positions."""
    weight = (1.0 + 0.2 * torch.randn(2, 128, device="cuda", generator=rng)).contiguous()
    rows = torch.arange(9, dtype=torch.int32, device="cuda")
    positions = torch.cat([(n - 9 + rows).clamp(min=0) for n in lengths]).contiguous()
    return dict(qk_norm=(weight, 1e-12), rope=(positions, 1_000_000.0))


@pytest.fixture(scope="module")
def tep8_sliding_plans() -> tuple[SlidingAttention, SlidingAttention]:
    """The plain and the fused TEP8 sliding plans."""
    device = torch.device("cuda", torch.cuda.current_device())
    plain, fused = (
        SlidingAttention(
            device, get_env_enable_pdl(), kv_heads=1, splits=7, heads_per_kv=8, fused=f
        )
        for f in (False, True)
    )
    return plain, fused


# MV2-EXCEPTION(unit-test): the fused plan promises the bits of ergo_qk_norm plus the plain plan
@pytest.mark.parametrize(
    "lengths",
    [
        [545],
        [150000],
        [83],
        [9],
        [548, 0],
        [150000, 545, 9000],
        [519, 83, 150000, 0],
        [150000] * 10,
        [545] * 15 + [0],
    ],
    ids=lambda v: f"{len(v)}x{v[0]}",
)
def test_sliding_fused_matches_norm_then_plain(
    lengths: list[int], tep8_sliding_plans: tuple[SlidingAttention, SlidingAttention]
) -> None:
    """The fused plan on raw rows equals ergo_qk_norm's in-place norm + RoPE followed by the plain
    plan, bit for bit: attention output and appended pool rows."""
    plain, fused = tep8_sliding_plans
    rng = torch.Generator(device="cuda").manual_seed(sum(lengths) + len(lengths))
    batch = len(lengths)
    end = (max(lengths) + 31) // 32
    table = torch.full((batch, 2, end + 3), -1, device="cuda", dtype=torch.int32)
    spans = [(max(0, n - 512 - 8) // 32, (n + 31) // 32) for n in lengths]
    pages = sum(2 * (hi - lo) for lo, hi in spans)
    perm = torch.randperm(max(pages, 1), device="cuda", generator=rng, dtype=torch.int32)
    k = 0
    for r, (lo, hi) in enumerate(spans):
        for kv in range(2):
            table[r, kv, lo:hi] = perm[k : k + hi - lo]
            k += hi - lo
    pool = torch.randn(max(pages, 1) + 2, 1, 32, 128, device="cuda", generator=rng).bfloat16()
    qkv = (2 * torch.randn(9 * batch, 10 * 128, device="cuda", generator=rng)).bfloat16()
    extra = _sliding_norm(lengths, rng)
    weight, eps = extra["qk_norm"]
    positions, theta = extra["rope"]
    normed, raw = qkv.clone(), qkv.clone()
    pool_a, pool_b = pool.clone(), pool.clone()
    out_a = torch.zeros(9 * batch, 1024, device="cuda", dtype=BF16)
    out_b = torch.zeros_like(out_a)
    ergo_qk_norm(normed, weight, eps, 8, 1, 128, position_ids=positions, base=theta)
    ergo_sliding_attention(plain, normed, pool_a, table, _i32(lengths), out_a)
    ergo_sliding_attention(fused, raw, pool_b, table, _i32(lengths), out_b, **extra)
    assert torch.equal(raw.view(torch.int16), qkv.view(torch.int16))
    assert torch.equal(out_b.view(torch.int16), out_a.view(torch.int16))
    assert torch.equal(pool_b.view(torch.int16), pool_a.view(torch.int16))


def _verify(cell: Cell, rng: torch.Generator) -> None:
    s = cell.spec
    b, r, h, group = s["batch"], s["rows"], s["kv_heads"], s.get("group", 8)
    device = torch.device("cuda", torch.cuda.current_device())
    plan = PagedVerifyPlan.build(
        device, r, h, group, single_tep16=s.get("single_tep16", False) and get_env_enable_pdl()
    )
    q = torch.randn(b * r, h * (group + 2), 128, device="cuda", dtype=BF16, generator=rng)[
        :, : h * group
    ]
    pages = (max(s["lengths"]) + 31) // 32 if "lengths" in s else 17
    pool = torch.randn(2 * pages, h, 32, 128, device="cuda", generator=rng).to(E4M3)
    table = torch.stack(
        [
            torch.randperm(2 * pages, device="cuda", dtype=torch.int32, generator=rng)
            for _ in range(b)
        ]
    ).view(b, 2, pages)
    lengths = torch.randint(r, 545, (b,), device="cuda", dtype=torch.int32, generator=rng)
    if b == 1 and r == 1:
        lengths.fill_(2)
        key, value = table[0, :, 0].tolist()
        _probe(q, pool[key], pool[value])
    elif b > 1:
        # Exercise a full page, a padded lane and a partial page on the batched single-row path.
        lengths[0], lengths[1], lengths[-1] = 32, 0, 33
    original = pool.view(torch.uint8).clone()
    out = torch.full(q.shape, torch.nan, device="cuda", dtype=BF16)
    for length in s.get("lengths", (None,)):
        if length is not None:
            lengths.fill_(length)
        out.fill_(torch.nan)
        _check_attention(ergo_paged_verify, q, pool, table, lengths, out, plan)
    if (h, r) == (8, 9):
        generation = PagedVerifyPlan.for_dp_generation(q.device, enable_pdl=get_env_enable_pdl())
        for live in (lengths.repeat_interleave(2)[::2], torch.zeros_like(lengths)):
            out.fill_(torch.nan)
            _check_attention(ergo_paged_verify, q, pool, table, live, out, generation)
    assert torch.equal(original, pool.view(torch.uint8))


def _prefill(cell: Cell, rng: torch.Generator) -> None:
    s = cell.spec
    h, qs, kvs = s.get("kv_heads", 1), s["q"], s["kv"]
    heads = s.get("group", 8) * h
    q = torch.randn(sum(qs), heads + 2 * h, 128, device="cuda", dtype=BF16, generator=rng)[
        :, :heads
    ]
    width = (max(kvs) + 31) // 32
    count = width if s.get("shared") else len(qs) * width
    table = torch.randperm(count, device="cuda", dtype=torch.int32, generator=rng).view(-1, width)
    if s.get("shared"):
        table = table.repeat(len(qs), 1)
    cols = torch.arange(4 * ((width + 3) // 4), device="cuda")
    last = (_i32(kvs) - 1) // 32
    table = table.gather(1, torch.minimum(cols, last[:, None]))
    k, v = torch.randn(2, count, h, 32, 128, device="cuda", generator=rng).to(E4M3).bfloat16()
    if qs == (1,):
        _probe(q, k[0], v[0])
    _check_attention(
        ergo_paged_prefill,
        q,
        k,
        v,
        table,
        _i32(kvs),
        _i32(tuple(accumulate(qs, initial=0))),
        _i32(tuple(accumulate(kvs, initial=0))),
        torch.empty(q.shape, dtype=BF16, device="cuda"),
        torch.zeros(128 << 20, dtype=torch.uint8, device="cuda"),
        torch.zeros(1 << 20, dtype=torch.uint8, device="cuda"),
        max_q=max(qs),
        max_kv=max(kvs),
        enable_pdl=False,
    )


def _cudnn(cell: Cell, rng: torch.Generator) -> None:
    s = cell.spec
    h, qs, kvs = s["kv_heads"], s["q"], s["kv"]
    heads = 8 * h
    # A packed cell reads Q from QKV rows that also carry K and V.
    width = heads + 2 * h if s.get("packed") else heads
    q = torch.randn(sum(qs), width, 128, device="cuda", dtype=BF16, generator=rng)[:, :heads]
    # Staged histories hold E4M3 values widened to BF16.
    k, v = torch.randn(2, sum(kvs), h, 128, device="cuda", generator=rng).to(E4M3).bfloat16()
    _check_attention(
        ergo_cudnn_prefill,
        q,
        k,
        v,
        _i32(tuple(accumulate(qs, initial=0))),
        _i32(tuple(accumulate(kvs, initial=0))),
        torch.empty((sum(qs), heads, 128), dtype=BF16, device="cuda"),
        torch.zeros(64 << 20, dtype=torch.uint8, device="cuda"),
        max_q=max(qs),
        max_kv=max(kvs),
    )


def _ragged(cell: Cell, rng: torch.Generator) -> None:
    qs, kvs = cell.spec["q"], cell.spec["kv"]
    q = torch.randn(sum(qs), 10, 128, device="cuda", dtype=BF16, generator=rng)[:, :8]
    k, v = torch.randn(2, sum(kvs), 1, 128, device="cuda", dtype=BF16, generator=rng)
    offsets = RaggedOffsets(tuple(accumulate(qs, initial=0)), tuple(accumulate(kvs, initial=0)))
    ws = RaggedWorkspace(rng.device, len(qs), slots=1)
    _check_attention(
        ergo_ragged_prefill, q, k, v, offsets, ws, torch.empty(q.shape, dtype=BF16, device="cuda")
    )


def _split(cell: Cell, rng: torch.Generator) -> None:
    qs, kvs, splits = cell.spec["q"], cell.spec["kv"], cell.spec["splits"]
    pages = sum((n + 31) // 32 for n in kvs)
    k, v = (
        torch.randn(2, pages, 1, 32, 128, device="cuda", generator=rng, dtype=BF16)
        .to(E4M3)
        .bfloat16()
    )
    q = torch.randn(sum(qs) + len(qs), 10, 128, device="cuda", generator=rng, dtype=BF16)[:, :8]
    block = 2 if max(qs) <= 2 else 4 if max(qs) <= 16 else 8 if max(qs) <= 64 else 16
    first = keys = 0
    tiles, idx = [], []
    for rows, visible in zip(qs, kvs, strict=True):
        first += 1
        tiles.extend((off, rows, visible, keys, first, len(idx)) for off in range(0, rows, block))
        idx.extend(range(first, first + rows))
        first += rows
        keys += (visible + 31) // 32 * 32
    if qs == (1,):
        _probe(q, k[0], v[0])
    batch = SplitContextBatch(_i32(tiles), _i32(idx), splits, block)
    ws = ContextWorkspace.build(k, v, sum(qs) * splits)
    _check_attention(
        ergo_split_context, q, ws, batch, torch.full(q.shape, 29.0, device="cuda", dtype=BF16)
    )


@functools.cache
def _split_workspace(device: torch.device) -> SplitWorkspace:
    return SplitWorkspace(device, SPLIT_ROWS)


def _head_prefill(cell: Cell, rng: torch.Generator) -> None:
    qs, kvs = cell.spec["q"], cell.spec["kv"]
    # Staged histories hold E4M3 values widened to BF16.
    k, v = torch.randn(2, sum(kvs), 1, 128, device="cuda", generator=rng).to(E4M3).bfloat16()
    q = torch.randn(sum(qs), 8, 128, device="cuda", dtype=BF16, generator=rng)
    args = (
        q,
        k,
        v,
        _i32(tuple(accumulate(qs, initial=0))),
        _i32(tuple(accumulate(kvs, initial=0))),
        torch.full_like(q, torch.nan),
        torch.zeros(64 << 20, dtype=torch.uint8, device="cuda"),
        _split_workspace(q.device),
    )
    kw = dict(max_q=max(qs), max_kv=max(kvs))
    expected = ergo_head_prefill.reference(*args, **kw)
    # An average over many keys is small, so the gate scales errors by each row. BF16 P and the
    # BF16 rounding of both results stay within 4 ulp of a row's scale and 2 ulp RMS.
    assert_within_ulp(ergo_head_prefill(*args, **kw), expected, element_ulp=4.0, rms_ulp=2.0)


@pytest.mark.parametrize(
    "op,cell,check",
    [
        pytest.param(op, cell, check, id=f"{type(op).__name__}-{cell.why}")
        for op, check in (
            (ergo_append_kv, _append),
            (ergo_stage_kv, _stage),
            (ergo_paged_verify, _verify),
            (ergo_paged_prefill, _prefill),
            (ergo_cudnn_prefill, _cudnn),
            (ergo_ragged_prefill, _ragged),
            (ergo_split_context, _split),
            (ergo_head_prefill, _head_prefill),
        )
        for cell in op.CELLS
    ],
)
def test_paged_attention(
    op: OpWrapper,
    cell: Cell,
    check: Callable[[Cell, torch.Generator], None],
    certifying: Callable[[OpWrapper], None],  # noqa: F811
) -> None:
    certifying(op)
    check(cell, torch.Generator(device="cuda").manual_seed(cell.seed_base()))

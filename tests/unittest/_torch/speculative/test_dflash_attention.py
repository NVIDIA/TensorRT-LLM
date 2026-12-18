# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the TRTLLM-Gen window and future-block merge against independent references."""

from __future__ import annotations

from functools import lru_cache

import pytest
import torch

from tensorrt_llm._torch.models.modeling_dflash import dflash_trtllm_windowed_block_attention
from tensorrt_llm._torch.speculative.dflash_attention import get_dflash_trtllm_gen_ops

WINDOW = 4096
BLOCK = 8
PAGE = 32
HQ, HKV, D = 10, 2, 128
SCALE = D**-0.5

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


@lru_cache(maxsize=1)
def _buffers(device) -> tuple[torch.Tensor, torch.Tensor]:
    """Size for the largest test batch and reuse across graph capture and replay."""
    ops = get_dflash_trtllm_gen_ops()
    size = ops.get_workspace_size(
        dtype=torch.bfloat16,
        num_tokens=4 * BLOCK,
        num_gen_tokens=4 * BLOCK,
        num_heads=HQ,
        num_kv_heads=HKV,
        head_size=D,
        max_num_requests=4,
        rotary_embedding_dim=0,
        fp8_context_fmha=False,
    )
    sm = torch.cuda.get_device_properties(device).multi_processor_count
    counters = ops.get_multi_ctas_kv_counter_size(HQ, 4, sm)
    return (
        torch.empty(size, dtype=torch.uint8, device=device),
        torch.zeros(counters, dtype=torch.uint8, device=device),
    )


def read_window(q, pool, tables, num_ctx):
    """Read the prefilled pool, providing just the current block for the merge."""
    if torch.cuda.get_device_capability(q.device) not in ((10, 0), (10, 3)):
        pytest.skip("TRTLLM-Gen requires SM100 or SM103")
    pos = num_ctx.long()[:, None] + torch.arange(BLOCK, device=q.device)
    pages = tables.gather(1, pos // PAGE).long()
    slots = pos % PAGE
    k = pool[pages, 0, :, slots]
    v = pool[pages, 1, :, slots]
    out = torch.empty_like(q)
    dflash_trtllm_windowed_block_attention(
        get_dflash_trtllm_gen_ops(),
        q,
        k,
        v,
        pool,
        tables,
        num_ctx.int() + BLOCK,
        tables.shape[1] * PAGE,
        False,
        (WINDOW - 1, WINDOW - 1),
        *_buffers(q.device),
        out.view(-1, HQ, D),
    )
    return out


def _pool(ctx_lens, *, poison: float = 0.0):
    """A paged HND pool with each request on its own pages and an identity-free block table.

    Pages are dealt out interleaved across requests (request r owns pages r, r + R, ...), so a
    request's pages are not contiguous and a wrong row of the table reads another request.
    Returns ``(pool [pages, 2, HKV, PAGE, D], block_tables [R, pages_per_row])``.
    """
    rows = len(ctx_lens)
    pages_per_row = (max(ctx_lens) + BLOCK + PAGE - 1) // PAGE + 1
    total = rows * pages_per_row
    pool = torch.full((total, 2, HKV, PAGE, D), poison, dtype=torch.bfloat16, device="cuda")
    tables = torch.arange(total, dtype=torch.int32, device="cuda").view(pages_per_row, rows).t()
    return pool, tables.contiguous()


def _write(pool, tables, row, position, k=None, v=None):
    page = int(tables[row, position // PAGE])
    if k is not None:
        pool[page, 0, :, position % PAGE] = k
    if v is not None:
        pool[page, 1, :, position % PAGE] = v


def _one_hot(column: int) -> torch.Tensor:
    v = torch.zeros(HKV, D, dtype=torch.bfloat16, device="cuda")
    v[:, column] = 1.0
    return v


def _sentinel_query(rows: int) -> torch.Tensor:
    """Queries along e_0 scaled so that a key ``e_0`` scores 40 and a zero key scores 0."""
    q = torch.zeros(rows, BLOCK, HQ, D, dtype=torch.float32, device="cuda")
    q[..., 0] = 40.0 / SCALE
    return q.to(torch.bfloat16)


def _place_sentinels(pool, tables, row: int, ctx: int, *, stale: int = 0) -> None:
    """Keys of request ``row`` at ``ctx - 4096 + m`` (m = 0..8) score 40 with value ``e_m``;
    ``stale`` keys past its block (a rejected tail it no longer owns) score 80 with ``e_9``."""
    key = _one_hot(0)
    for m in range(BLOCK + 1):
        position = ctx - WINDOW + m
        if position >= 0:
            _write(pool, tables, row, position, k=key, v=_one_hot(m))
    for s in range(stale):
        _write(pool, tables, row, ctx + BLOCK + s, k=2 * key, v=_one_hot(9))


def _boundary_inputs(ctx: int):
    pool, tables = _pool([ctx])
    _place_sentinels(pool, tables, 0, ctx)
    return _sentinel_query(1), pool, tables


@pytest.mark.parametrize("ctx", [4095, 4096, 4097, 4103, 6000])
def test_window_boundary_sentinels(ctx):
    """Query j sees the sentinel keys at distance <= 4095 and none at distance 4096.

    The visible sentinels share the softmax almost evenly (each scores ~40 against ~4000
    zero-score keys), so column m of query j's output is ~1/(#visible) exactly for the
    visible m and ~0 for the others; one extra or missing boundary key moves a whole column.
    """
    q, pool, tables = _boundary_inputs(ctx)
    num_ctx = torch.tensor([ctx], dtype=torch.int32, device="cuda")
    out = read_window(q, pool, tables, num_ctx).float()[0]
    for j in range(BLOCK):
        visible = [m for m in range(BLOCK + 1) if ctx - WINDOW + m >= 0 and m >= j + 1]
        expected = torch.zeros(BLOCK + 1, device="cuda")
        if visible:
            expected[visible] = 1.0 / len(visible)
        got = out[j, :, : BLOCK + 1]
        assert torch.allclose(got, expected.expand_as(got), atol=2e-2), (ctx, j, got[0])


@pytest.mark.parametrize("stale", [1, 8])
def test_stale_tail_and_foreign_pages_contribute_nothing(stale):
    """Poisoned keys past request 0's block (a rewound tail still in its pages) and every slot
    of request 1's interleaved pages outscore all valid keys, so any leak would dominate:
    request 0's output must carry none of their value columns."""
    ctx = 4100
    pool, tables = _pool([ctx + stale, ctx + stale])
    _place_sentinels(pool, tables, 0, ctx, stale=stale)
    for page in tables[1].tolist():
        pool[page, 0, :, :, 0] = 2.0
        pool[page, 1] = _one_hot(10).unsqueeze(1).expand(HKV, PAGE, D)
    num_ctx = torch.tensor([ctx, ctx], dtype=torch.int32, device="cuda")
    out = read_window(_sentinel_query(2), pool, tables, num_ctx).float()
    assert float(out[0, :, :, 9].abs().max()) < 1e-3, "a key past the block leaked"
    assert float(out[0, :, :, 10].abs().max()) < 1e-3, "another request's page leaked"
    for j in range(BLOCK):
        assert abs(float(out[0, j, 0, j + 1 : BLOCK + 1].sum()) - 1.0) < 2e-2, j
    # Request 1's keys within its window are all poison: it sees only them.
    assert float((out[1, :, :, 10] - 1.0).abs().max()) < 2e-2


def _rewound_block(num_ctx: int):
    """A block appended at 4092..4099, then a rejection that committed context 4095, plus a
    far stale row at 4103..4107 (key scoring 80, value e_9); the next block is gathered at
    context ``num_ctx``."""
    pool, tables = _pool([4100])
    _place_sentinels(pool, tables, 0, 4095)
    key = _one_hot(0)
    for position in range(4103, 4108):
        _write(pool, tables, 0, position, k=2 * key, v=_one_hot(9))
    lengths = torch.tensor([num_ctx], dtype=torch.int32, device="cuda")
    return read_window(_sentinel_query(1), pool, tables, lengths).float()


def _check_rewound(out) -> None:
    assert float(out[0, :, :, 9].abs().max()) < 1e-3, "a stale row past the block was read"


def test_rewound_block_excludes_the_tail_it_no_longer_owns():
    """The next block at the committed context 4095 must neither see the superseded rows past
    4102 nor miss a key."""
    _check_rewound(_rewound_block(4095))


def test_unrewound_draft_context_is_detected():
    """Fault control: a drafter that keeps the superseded block as committed context (context
    4100 where the rejection committed 4095) gathers the stale rows; the same check fails."""
    with pytest.raises(AssertionError, match="stale row"):
        _check_rewound(_rewound_block(4100))


def _fp32_reference(q, pool, tables, ctx_lens):
    out = torch.empty(q.shape, dtype=torch.float32, device="cuda")
    for row, ctx in enumerate(ctx_lens):
        keys = list(range(0, ctx + BLOCK))
        pages = tables[row, torch.tensor(keys, device="cuda") // PAGE].long()
        offsets = torch.tensor(keys, device="cuda") % PAGE
        k = pool[pages, 0, :, offsets].float().repeat_interleave(HQ // HKV, dim=1)
        v = pool[pages, 1, :, offsets].float().repeat_interleave(HQ // HKV, dim=1)
        kpos = torch.tensor(keys, device="cuda")
        for j in range(BLOCK):
            allowed = (ctx + j - kpos).abs() <= WINDOW - 1
            s = torch.einsum("hd,khd->hk", q[row, j].float(), k) * SCALE
            s = s.masked_fill(~allowed[None], float("-inf"))
            out[row, j] = torch.einsum("hk,khd->hd", s.softmax(-1), v)
    return out


@pytest.mark.parametrize(
    "ctx_lens",
    [
        (1, 5, 52, 513),
        (52, 513, 4095, 4097),
        (4087, 4088, 4089, 4095),
        (4096, 4097, 4100, 5000),
        (0, 4095, 4096, 4097),
    ],
    ids=["short", "mixed", "below-window", "past-window", "boundary"],
)
def test_matches_fp32_masked_softmax(ctx_lens):
    """Compare every row with the integer window rule, including empty contexts."""
    torch.manual_seed(0)
    pool, tables = _pool(ctx_lens)
    pool.normal_()
    q = torch.randn(len(ctx_lens), BLOCK, HQ, D, dtype=torch.bfloat16, device="cuda")
    num_ctx = torch.tensor(ctx_lens, dtype=torch.int32, device="cuda")
    out = read_window(q, pool, tables, num_ctx).float()
    ref = _fp32_reference(q, pool, tables, ctx_lens)
    rel = float((out - ref).abs().max() / ref.abs().max())
    assert rel < 1e-2, rel


@pytest.mark.parametrize("ctx", [4095, 4096, 4097])
def test_replayed_window_follows_the_current_page_table(ctx):
    """A replay must use the current block table and ignore another request's pages."""
    q = _sentinel_query(1)
    pool, tables = _pool([ctx, ctx])
    _place_sentinels(pool, tables, 0, ctx)
    for page in tables[1].tolist():
        pool[page, 0, :, :, 0] = 2.0
        pool[page, 1] = _one_hot(10).unsqueeze(1).expand(HKV, PAGE, D)
    lengths = torch.tensor([ctx], dtype=torch.int32, device="cuda")
    own = tables[:1].clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        expected = read_window(q, pool, own, lengths)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
        out = read_window(q, pool, own, lengths)
    for row in (0, 1, 0):
        own.copy_(tables[row : row + 1])
        graph.replay()
        if row:
            assert float((out[..., 10] - 1.0).abs().max()) < 2e-2
        else:
            assert torch.equal(out, expected)
            assert float(out[..., 10].abs().max()) < 1e-3

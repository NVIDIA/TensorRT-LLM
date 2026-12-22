# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MiniMax-M3.1-Flash sm_103 tp4 ModelCore's Q8KV4 indexer score kernel (`attention/indexer_score`: the vendored
MSA v1 kernel with the next-span issue, the page-table prefetch and the lean prologue) against the vendored kernel, bit
for bit, on one sm_103 GPU:

* through the ModelCore's own plan (`indexer.get_or_plan`, the cost-aware schedule) and launch (`indexer._score`),
  with and without `early` (the lean prologue runs only with it): two requests of about 168k tokens (the TP4 decode
  shape), one request, requests of very different lengths, a request with no scored page, and fewer pages than score
  CTAs (empty shares);
* in a CUDA graph that refreshes the plan and scores with `early`, replayed after the lengths and the page table
  changed in place, so the lean prologue reads the per-worker fields of the refreshed plan.
"""

import importlib

import pytest
import torch

_FAMILY = "tensorrt_llm._torch.modeling_v2.models.minimax_m3"
_ATTENTION = f"{_FAMILY}.minimax_m3_1_flash_nvfp4__sm_103__tp4.attention"
QUERY_LEN = 8
HEADS = 1

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="the ModelCore's kernels run on sm_103",
)


@pytest.fixture(scope="module")
def indexer():
    from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

    try:
        module = importlib.import_module(f"{_ATTENTION}.indexer")
    except NoTarget as exc:
        pytest.skip(str(exc))
    # The packaged MSA module (and the CuTe DSL names its sources use), as the ModelCore prepares it at load.
    importlib.import_module(f"{_FAMILY}.msa.engine").require_msa_module()
    return module


def _inputs(indexer, lengths, max_pages, seed, pool_pages=0):
    """Page table (each request's pages distinct and shuffled over one pool of at least `pool_pages` pages), lengths,
    the NVFP4 index-K pool (E4M3 scales in 0x30..0x40) and FP8 index queries."""
    gen = torch.Generator().manual_seed(seed)
    need = [(n + indexer.PAGE - 1) // indexer.PAGE for n in lengths]
    pool = max(sum(need) + 1, pool_pages)
    perm = torch.randperm(pool, generator=gen).to(torch.int32)
    table = torch.zeros((len(lengths), max_pages), dtype=torch.int32)
    at = 0
    for row, count in enumerate(need):
        table[row, :count] = perm[at : at + count]
        at += count
    raw = torch.randint(0, 256, (pool, 1, indexer.PAGE, 72), dtype=torch.uint8, generator=gen)
    raw[..., indexer.HEAD_DIM // 2 :] = torch.randint(
        0x30,
        0x41,
        (pool, 1, indexer.PAGE, 72 - indexer.HEAD_DIM // 2),
        dtype=torch.uint8,
        generator=gen,
    )
    q = (torch.randn((len(lengths), QUERY_LEN, HEADS, indexer.HEAD_DIM), generator=gen) * 2).to(
        torch.float8_e4m3fn
    )
    data, scale = indexer.split_nvfp4_index_k(raw.cuda())
    return (
        table.cuda(),
        torch.tensor(lengths, dtype=torch.int32, device="cuda"),
        data,
        scale,
        q.cuda(),
    )


def _reference(plan, q, data, scale):
    """The vendored kernel's scores on the plan's schedule, into a NaN-filled buffer."""
    from msa_v1_q8kv4.indexer.decode.q8kv4.jit import load_extension

    proxy = plan.wrapper._proxy_score
    out = torch.full_like(plan.wrapper._proxy_scores, float("nan"))
    load_extension(q.device, num_index_heads=HEADS, query_length=QUERY_LEN)._run(
        q,
        data,
        scale,
        proxy._page_table,
        proxy._seq_lens,
        proxy._workspace_buffer,
        proxy._sm_count,
        out,
    )
    return out


def _bits(t):
    return t.contiguous().view(torch.int32)


@pytest.mark.parametrize(
    "lengths, max_pages",
    [
        ([168_000, 168_712], 2048),
        ([150_123], 2048),
        ([5_000, 300_001], 4096),
        ([129, 40_960, 100, 100_001, 1_000], 1024),
        ([700, 1_300], 64),
        ([2_048 + 3_001 * i for i in range(16)], 512),
    ],
    ids=["tp4_b2", "one_request", "skewed", "no_page_request", "empty_shares", "sixteen_requests"],
)
@pytest.mark.parametrize("early", [False, True], ids=["after_wait", "early"])
def test_scores_match_the_vendored_kernel(indexer, lengths, max_pages, early):
    table, seq_lens, data, scale, q = _inputs(indexer, lengths, max_pages, len(lengths) + max_pages)
    plan = indexer.get_or_plan(
        {}, block_table=table, seq_lens=seq_lens, query_len=QUERY_LEN, num_heads=HEADS
    )
    plan.shared_plan.update()
    plan.wrapper._proxy_scores.fill_(float("nan"))
    indexer._score(plan, q, data, scale, early=early)
    scores = plan.wrapper._proxy_scores.clone()
    expected = _reference(plan, q, data, scale)
    torch.cuda.synchronize()
    assert torch.isfinite(expected).any()
    assert torch.equal(_bits(scores), _bits(expected))


def test_graph_replay_reads_the_refreshed_plan(indexer):
    pool_pages = 4096
    table, seq_lens, data, scale, q = _inputs(indexer, [40_000, 90_001], 2048, 11, pool_pages)
    plan = indexer.get_or_plan(
        {}, block_table=table, seq_lens=seq_lens, query_len=QUERY_LEN, num_heads=HEADS
    )

    def step():
        plan.shared_plan.update()
        indexer._score(plan, q, data, scale, early=True)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    for lengths, seed in (([40_128, 90_129], 12), ([1_000, 227_777], 13), ([160_000, 300], 14)):
        new_table, new_lens, _, _, _ = _inputs(indexer, lengths, 2048, seed, pool_pages)
        table.copy_(new_table)
        seq_lens.copy_(new_lens)
        plan.wrapper._proxy_scores.fill_(float("nan"))
        graph.replay()
        scores = plan.wrapper._proxy_scores.clone()
        expected = _reference(plan, q, data, scale)
        torch.cuda.synchronize()
        assert torch.isfinite(expected).any()
        assert torch.equal(_bits(scores), _bits(expected)), lengths

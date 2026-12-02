# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The target's row-parallel CSA2 indexer (``ops/indexer``, ported from cz-inference-engine 04989526).

- ``dsv41_index_select`` must equal the exact radix top-k rule (every key above the k-th largest, then the
  lowest-index ties) with the CSA2 output contract, on every launch class (1..8-CTA clusters, 512 / 1024 threads,
  PDL twin, global re-read kernel);
- the paged FP4 decode scores and the prefill scores must be bitwise a PyTorch decode of the packed rows scored
  with czie's roundings (data chosen so every dot is exact in FP32);
- the row-parallel split must reproduce the single-rank result once the ranks' rows are concatenated.
- the compacted-candidate prefill scores (czie idea 742) must carry the dense scores' bits at every candidate
  column and -inf elsewhere, and the consumer prefill route must select the same set.
"""

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.deepseek_v4.v41_flash_1017__sm_120__tp4_moetp2ep2.ops.indexer import (  # noqa: E501
    reference as ref,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.deepseek_v4.v41_flash_1017__sm_120__tp4_moetp2ep2.ops.indexer import (  # noqa: E501
    cand,
    rowpar,
    scores,
    select,
)

_needs_sm120 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="the target's kernels are tuned for SM120",
)

_HEADS = 32
_TOP_K = 512


def _need_native():
    if select.native_op() is None or not scores.triton_available():
        pytest.skip("this installation does not carry dsv41_index_select (or Triton)")


def _gen(seed):
    return torch.Generator(device="cpu").manual_seed(seed)


def _rows(gen, *shape, lo=125, hi=130):
    """Packed index rows: random E2M1 codes, UE8M0 scales 2^-2..2^2 (every q.k dot is exact in FP32)."""
    codes = torch.randint(0, 256, (*shape, 64), dtype=torch.uint8, generator=gen)
    scale = torch.randint(lo, hi, (*shape, 4), dtype=torch.uint8, generator=gen)
    return codes.cuda(), scale.cuda()


def _pages(gen, num_pages):
    codes = torch.randint(0, 256, (num_pages, 64 * 64), dtype=torch.uint8, generator=gen)
    scale = torch.randint(125, 130, (num_pages, 64 * 4), dtype=torch.uint8, generator=gen)
    return torch.cat((codes, scale), dim=1).cuda().view(num_pages, 64, 1, 68)


def _table(gen, requests, cols, global_pages, hole_rate=0.1):
    perm = torch.randperm(global_pages, generator=gen)[: requests * cols].view(requests, cols).int()
    holes = torch.rand((requests, cols), generator=gen) < hole_rate
    return torch.where(holes, -1, perm).cuda()


def _weights(gen, count):
    w = torch.randn((count, _HEADS), generator=gen).bfloat16().float() * 2.0**-6
    return w.cuda()


def _scores_with_ties(gen, m, c, neg_rate=0.3):
    s = (torch.randint(-64, 64, (m, c), generator=gen) * 0.125).bfloat16()
    s = s.masked_fill(torch.rand((m, c), generator=gen) < neg_rate, float("-inf"))
    if m > 1:  # one row with fewer than k finite scores: -1 tail
        s[1] = float("-inf")
        s[1, torch.randperm(c, generator=gen)[: min(c, _TOP_K) // 3]] = 1.0
    return s.cuda()


def _sorted_positions(gen, m, c, max_pos):
    """Ascending candidate-like positions per row with a -1 tail."""
    pos = torch.sort(torch.randint(0, max_pos, (m, c), generator=gen), dim=1).values.int()
    tail = torch.randint(c // 2, c + 1, (m, 1), generator=gen)
    return torch.where(torch.arange(c)[None, :] < tail, pos, -1).cuda()


@_needs_sm120
@pytest.mark.parametrize(
    "m,c",
    [
        (1, 600),  # one CTA
        (8, 20000),  # decode 2-CTA cluster
        (32, 36864),  # decode 2-CTA cluster, the c128 width
        (3, 100000),  # cluster widened to 4 to fit shared memory
        (70, 30000),  # prefill, 1024 threads
        (2, 800000),  # beyond 8 CTAs: global re-read kernel
    ],
)
def test_index_select_is_the_exact_rule(m, c):
    _need_native()
    gen = _gen(m * 7919 + c)
    score = _scores_with_ties(gen, m, c)
    out = torch.empty((m, _TOP_K), dtype=torch.int32, device="cuda")
    assert select.index_select(score, out) is not None
    torch.testing.assert_close(out, ref.select(score, _TOP_K), rtol=0, atol=0)
    if select.plan(m, c)[1] == 512:
        pdl = torch.full_like(out, 7)
        select.index_select(score, pdl, pdl=True)
        torch.testing.assert_close(pdl, out, rtol=0, atol=0)
    lens = torch.randint(0, c + 1, (m,), generator=gen).cuda()
    select.index_select(score, out, lens=lens)
    torch.testing.assert_close(out, ref.select(score, _TOP_K, lens=lens), rtol=0, atol=0)
    positions = _sorted_positions(gen, m + 2, c, 1 << 20)
    select.index_select(score, out, positions=positions, pos_row0=1)
    torch.testing.assert_close(out, ref.select(score, _TOP_K, positions, 1), rtol=0, atol=0)
    # a strided output row (written into a wider buffer)
    wide = torch.full((m, _TOP_K + 16), 7, dtype=torch.int32, device="cuda")
    select.index_select(score, wide[:, :_TOP_K])
    torch.testing.assert_close(wide[:, :_TOP_K], ref.select(score, _TOP_K), rtol=0, atol=0)
    assert bool((wide[:, _TOP_K:] == 7).all())


@_needs_sm120
def test_unpack_index_rows_matches_reference():
    gen = _gen(1)
    if not scores.triton_available():
        pytest.skip("no Triton")
    codes = torch.arange(256, dtype=torch.int32).to(torch.uint8).view(4, 64)  # every code byte
    codes = torch.cat((codes, torch.randint(0, 256, (60, 64), dtype=torch.uint8, generator=gen))).cuda()
    scale = torch.randint(1, 255, (64, 4), dtype=torch.uint8, generator=gen).cuda()
    got = scores.unpack_index_rows(codes, scale)
    want = ref.decode_rows(codes, scale)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))


def _decode_case(seed, count, page_size, max_positions, candidates):
    gen = _gen(seed)
    requests_n = 3
    cols = -(-max_positions // page_size)
    num_pages = requests_n * cols * page_size // 64 + 2
    pages = _pages(gen, num_pages)
    table = _table(gen, requests_n, cols, num_pages * 64 // page_size)
    q_data, q_scale = _rows(gen, count, _HEADS)
    weights = _weights(gen, count)
    requests = torch.randint(0, requests_n, (count,), generator=gen).cuda()
    visible = torch.randint(0, max_positions + 1, (count,), generator=gen).cuda()
    visible[0] = max_positions
    positions = _sorted_positions(gen, count, 2048, max_positions) if candidates else None
    return pages, table, q_data.view(torch.int8), q_scale, weights, requests, visible, positions


@_needs_sm120
@pytest.mark.parametrize("candidates", [False, True])
@pytest.mark.parametrize("page_size", [64, 128])
def test_paged_decode_scores_bitwise(candidates, page_size):
    _need_native()
    count, max_positions = 6, 4096
    pages, table, q_data, q_scale, weights, requests, visible, positions = _decode_case(
        11 + page_size, count, page_size, max_positions, candidates
    )
    width = positions.shape[1] if candidates else max_positions
    row0, rows = 2, 5  # rows 2..5, then two copies of row 5
    got = scores.paged_decode_scores(q_data, q_scale, weights, pages, table, requests, visible, page_size,
                                     max_positions, width, row0, rows, count, positions=positions)
    batch_rows = torch.arange(row0, row0 + rows, device="cuda").clamp_max(count - 1)
    want, want_idx = ref.paged_decode(q_data, q_scale, weights, pages, table, requests, visible, page_size,
                                      max_positions, width, batch_rows, _TOP_K, positions)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))
    out = torch.empty((rows, _TOP_K), dtype=torch.int32, device="cuda")
    select.index_select(got, out, positions=positions, pos_row0=row0)
    torch.testing.assert_close(out, want_idx, rtol=0, atol=0)


@_needs_sm120
@pytest.mark.parametrize("candidates", [False, True])
@pytest.mark.parametrize("b", [1, 5, 8])
def test_rowpar_decode_concat_equals_single_rank(candidates, b):
    _need_native()
    count, page_size, max_positions = b + 3, 64, 4096
    pages, table, q_data, q_scale, weights, requests, visible, positions = _decode_case(
        29 + b, count, page_size, max_positions, candidates
    )
    row_start, row_end = 3, 3 + b  # three context rows first, as in a mixed batch
    kwargs = dict(pages=pages, table=table, requests=requests, visible=visible, page_size=page_size,
                  max_positions=max_positions, top_k=_TOP_K, row_start=row_start, row_end=row_end,
                  candidates=positions)
    single = rowpar.rowpar_decode_select(q_data, q_scale, weights, **kwargs)
    assert single is not None and single.shape == (b, _TOP_K)
    width = positions.shape[1] if candidates else max_positions
    _, want = ref.paged_decode(q_data, q_scale, weights, pages, table, requests, visible, page_size,
                               max_positions, width, torch.arange(row_start, row_end, device="cuda"), _TOP_K,
                               positions)
    torch.testing.assert_close(single, want, rtol=0, atol=0)

    tp = 4
    m = -(-b // tp)
    locals_, published = [], []
    for rank in range(tp):
        mapping = type("M", (), {"tp_size": tp, "tp_rank": rank, "enable_attention_dp": False})()

        def gather(local):
            locals_.append(local.clone())
            return torch.zeros((tp * m, _TOP_K), dtype=torch.int32, device=local.device)

        def hook(scores_fp32, first, last):
            assert scores_fp32.dtype == torch.float32 and scores_fp32.shape[0] == last - first
            published.append((first, last))

        assert rowpar.rowpar_decode_select(q_data, q_scale, weights, mapping=mapping, gather=gather,
                                           score_hook=hook, **kwargs) is not None
    torch.testing.assert_close(torch.cat(locals_)[:b], single, rtol=0, atol=0)
    covered = sorted(published)
    assert covered[0][0] == row_start and covered[-1][1] == row_end
    assert all(a[1] == b_[0] for a, b_ in zip(covered, covered[1:]))


@_needs_sm120
@pytest.mark.parametrize("candidates", [False, True])
def test_prefill_shared_select_bitwise(candidates):
    _need_native()
    gen = _gen(5)
    n, keys = 70, 3000
    q_data, q_scale = _rows(gen, n, _HEADS)
    k_codes, k_scale_bytes = _rows(gen, keys)
    k_scale = k_scale_bytes.view(torch.int32)  # [C, 1] scale words, as gather_owner_index_keys returns
    weights = _weights(gen, n)
    shared = torch.arange(keys, device="cuda")
    shared[torch.randperm(keys, generator=gen)[:200].cuda()] = -1  # unbacked rows
    visible = torch.sort(torch.randint(1, keys + 1, (n,), generator=gen)).values.cuda()  # causal-like
    s_want, want = ref.prefill_shared(q_data, q_scale, weights, k_codes, k_scale, shared, visible, _TOP_K)
    got = scores.prefill_scores(q_data.view(torch.int8), q_scale, weights, k_codes.view(torch.int8), k_scale,
                                visible, shared.expand(n, -1))
    assert torch.equal(got.view(torch.int16), s_want.view(torch.int16))
    out = torch.full((n, _TOP_K), 7, dtype=torch.int32, device="cuda")
    columns = None
    if candidates:
        columns = _sorted_positions(gen, n, 1024, keys)
        picked = s_want.gather(1, columns.long().clamp(0, keys - 1))
        picked = picked.masked_fill(columns < 0, float("-inf"))
        want = ref.select(picked, _TOP_K, columns)
    assert rowpar.prefill_shared_select(q_data.view(torch.int8), q_scale, weights, k_data=k_codes.view(torch.int8),
                                        k_scale=k_scale, logical_positions=shared.expand(n, -1), visible=visible,
                                        out=out, candidate_columns=columns) is not None
    torch.testing.assert_close(out, want, rtol=0, atol=0)


# --- compacted-candidate prefill scores (czie 217fcdc4 idea 742, ops/indexer/cand.py) ------------------------------


def _need_cand():
    _need_native()
    if cand.native_op() is None:
        pytest.skip("this installation does not carry dsv41_index_scores_cand")


@_needs_sm120
@pytest.mark.parametrize("keys", [4100, 6000])
def test_prefill_candidate_scores_bitwise(keys):
    """Candidate columns carry the dense reference's bits (unbacked / invisible ones -inf), every other column -inf;
    a partial last 8-key block (4100) and out-of-range candidate entries included."""
    _need_cand()
    gen = _gen(11)
    n = 37
    q_data, q_scale = _rows(gen, n, _HEADS)
    k_codes, k_scale_bytes = _rows(gen, keys)
    k_scale = k_scale_bytes.view(torch.int32)
    weights = _weights(gen, n)
    shared = torch.arange(keys, device="cuda")
    shared[torch.randperm(keys, generator=gen)[:150].cuda()] = -1
    visible = torch.sort(torch.randint(1, keys + 1, (n,), generator=gen)).values.cuda()
    s_want, _ = ref.prefill_shared(q_data, q_scale, weights, k_codes, k_scale, shared, visible, _TOP_K)
    columns = _sorted_positions(gen, n, 1024, keys)
    columns[0, -1] = keys + 3  # out of range: ignored
    got = cand.prefill_candidate_scores(q_data.view(torch.int8), q_scale, weights, k_codes.view(torch.int8), k_scale,
                                        visible, columns, shared.expand(n, -1), min_keys=0)
    assert got is not None
    member = torch.zeros((n, keys + 8), dtype=torch.bool, device="cuda")
    cols = columns.long()
    member.scatter_(1, torch.where((cols >= 0) & (cols < keys), cols, keys), torch.ones_like(cols, dtype=torch.bool))
    want = s_want.masked_fill(~member[:, :keys], float("-inf"))
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))


@_needs_sm120
def test_prefill_shared_select_candidate_route_matches_dense():
    """From CAND_MIN_KEYS columns the consumer prefill takes the compacted kernel; the selection equals the dense
    scores' gather bit for bit."""
    _need_cand()
    gen = _gen(12)
    n, keys = 8, cand.CAND_MIN_KEYS + 100
    q_data, q_scale = _rows(gen, n, _HEADS)
    k_codes, k_scale_bytes = _rows(gen, keys)
    k_scale = k_scale_bytes.view(torch.int32)
    weights = _weights(gen, n)
    shared = torch.arange(keys, device="cuda")
    visible = torch.full((n,), keys, dtype=torch.int64, device="cuda")
    visible[1] = 9000
    columns = _sorted_positions(gen, n, 16384, keys)
    dense = scores.prefill_scores(q_data.view(torch.int8), q_scale, weights, k_codes.view(torch.int8), k_scale,
                                  visible, shared.expand(n, -1))
    picked = dense.gather(1, columns.long().clamp(0, keys - 1)).masked_fill(columns < 0, float("-inf"))
    want = ref.select(picked, _TOP_K, columns)
    calls = []
    original = cand.prefill_candidate_scores

    def spy(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(result is not None)
        return result

    out = torch.full((n, _TOP_K), 7, dtype=torch.int32, device="cuda")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(cand, "prefill_candidate_scores", spy)
        assert rowpar.prefill_shared_select(q_data.view(torch.int8), q_scale, weights,
                                            k_data=k_codes.view(torch.int8), k_scale=k_scale,
                                            logical_positions=shared.expand(n, -1), visible=visible, out=out,
                                            candidate_columns=columns) is not None
    assert calls == [True]
    torch.testing.assert_close(out, want, rtol=0, atol=0)

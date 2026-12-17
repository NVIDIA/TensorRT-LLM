# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""MiniMax-M3.1 Q8KV4 decode reader on the bf16 QKV projection (nvfp4_index_k.score_decode_rows_fold, sm_107).

* Its scores, folded index-q and index-K patches are bitwise the producer -> reader chain's, on pages the producer has
  not written yet and has: requests whose new tokens straddle a page edge, requests without history pages, and enough
  short requests that reader CTAs span several request segments.
* request_split_table (the fold reader's CTA page ranges) equals its integer definition, with equal and with late-CTA
  weights, on the CPU fallback and on the device.
"""

import itertools
import os
import random

os.environ.setdefault("TRTLLM_ENABLE_PDL", "1")

import pytest  # noqa: E402
import torch  # noqa: E402

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget  # noqa: E402
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E402, E501
    native_ops,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.kernels import (  # noqa: E402
    nvfp4_index_k,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops  # noqa: E402

PAGE = 128
DIM = 128
Q_HEADS, KV_HEADS = 64, 4  # a DEP rank: every head; index heads = KV heads
QUERY_LEN = 8
EPS = 1e-6
# Requests whose eight new tokens straddle a page edge: (ctx - 1) % 128 < 7.
STRADDLE = (1029, 8197)

_needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _require_sm107():
    try:
        has_writer = hasattr(family_ops(), "m31idxk_nvfp4_idxk_write")
    except NoTarget:
        has_writer = False
    if torch.cuda.get_device_capability() != (10, 7) or not has_writer:
        pytest.skip("the NVFP4 index-K pages and the Q8KV4 decode reader's SM107 path need sm_107")


def _rope_cache(max_positions, rotary_dim=64, base=5_000_000.0):
    positions = torch.arange(max_positions, dtype=torch.float32, device="cuda")
    inverse_frequency = 1.0 / (
        base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device="cuda") / rotary_dim)
    )
    frequency = torch.outer(positions, inverse_frequency)
    return torch.stack((frequency.cos(), frequency.sin()), dim=1).contiguous()


class _Step:
    """One decode step of a DEP rank: every request's eight new tokens, its pages, and the producer's inputs."""

    def __init__(self, ctx_lens, *, seed, cols=None):
        g = torch.Generator(device="cuda").manual_seed(seed)
        gc = torch.Generator().manual_seed(seed)
        self.ctx = list(ctx_lens)
        batch = len(self.ctx)
        npages = [(c + PAGE - 1) // PAGE for c in self.ctx]
        total = sum(npages)
        self.cols = cols or max(npages) + 3
        # A guard page on each side of the pool; requests own a random permutation of the rest.
        self.num_pages = total + 2
        perm = (torch.randperm(total, generator=gc) + 1).to(torch.int32)
        bt = torch.zeros(batch, self.cols, dtype=torch.int32)
        off = 0
        for b, n in enumerate(npages):
            bt[b, :n] = perm[off : off + n]
            off += n
        self.block_table = bt.cuda()
        self.seq_lens = torch.tensor(self.ctx, dtype=torch.int32, device="cuda")
        pos = torch.cat([torch.arange(c - QUERY_LEN, c) for c in self.ctx]).to(torch.int32)
        page_of = torch.stack(
            [bt[b, int(p) // PAGE] for b, c in enumerate(self.ctx) for p in range(c - QUERY_LEN, c)]
        )
        self.positions = pos.cuda()
        self.slots = (page_of * PAGE + pos % PAGE).to(torch.int32).cuda()
        rows = batch * QUERY_LEN
        heads = Q_HEADS + 3 * KV_HEADS + 1
        self.packed = torch.randn(rows, heads * DIM, generator=g, device="cuda").to(torch.bfloat16)
        self.weights = [
            (torch.randn(DIM, generator=g, device="cuda") * 0.5).to(torch.bfloat16)
            for _ in range(4)
        ]
        self.rope = _rope_cache(max(self.ctx) + 1)
        self.kv_scales = torch.tensor([1.0, 1.75, 0.625], dtype=torch.float32, device="cuda")
        # Consistent fill: every slot of every page is the writer's NVFP4 of a random index-K row, as served pages are.
        self.pages0 = torch.zeros(
            self.num_pages, 1, PAGE, nvfp4_index_k.BYTES_PER_TOKEN, dtype=torch.uint8, device="cuda"
        )
        all_slots = torch.arange(self.num_pages * PAGE, dtype=torch.int32, device="cuda")
        for chunk in all_slots.split(1 << 16):
            k_rows = (torch.randn(chunk.numel(), DIM, generator=g, device="cuda") * 2.0).to(
                torch.bfloat16
            )
            nvfp4_index_k.write(k_rows, chunk, self.pages0)
        self.data0 = torch.randint(
            0, 256, (self.num_pages, 2, KV_HEADS, PAGE, DIM // 2), generator=g, device="cuda"
        ).to(torch.uint8)
        self.scale0 = torch.randint(
            0x30, 0x40, (self.num_pages, 2, KV_HEADS, PAGE, DIM // 16), generator=g, device="cuda"
        ).to(torch.uint8)
        self.workspace = nvfp4_index_k.decode_history_workspace(self.seq_lens, self.cols)
        # Candidate blocks of each query row: its own page and every page before it.
        self.n_valid_blocks = (self.positions // PAGE + 1).to(torch.int32)

    def fresh_caches(self):
        return self.pages0.clone(), self.data0.clone(), self.scale0.clone()

    def produce(self, caches):
        pages, data, scale = caches
        return native_ops.minimax_m3_nvfp4_qkv_indexer_norm_rope_kv_insert(
            self.packed,
            data,
            scale,
            pages,
            self.slots,
            self.kv_scales,
            Q_HEADS,
            KV_HEADS,
            KV_HEADS,
            DIM,
            64,
            EPS,
            *self.weights,
            self.rope,
            self.positions,
        )

    def read(self, index_q, pages, prefetch, query_len=QUERY_LEN):
        nvfp4_index_k.set_decode_prewait_prefetch(prefetch)
        try:
            return nvfp4_index_k.score_decode_rows(
                index_q,
                pages,
                self.block_table,
                self.seq_lens,
                query_len,
                KV_HEADS,
                self.workspace,
            )
        finally:
            nvfp4_index_k.set_decode_prewait_prefetch(0)

    def read_fold(self, pages, prefetch=4, debug=None, prestage=None, evict_first=None):
        nvfp4_index_k.set_decode_prewait_prefetch(prefetch)
        try:
            return nvfp4_index_k.score_decode_rows_fold(
                self.packed,
                self.positions,
                self.rope,
                self.weights[2],
                self.weights[3],
                EPS,
                self.slots,
                pages,
                self.block_table,
                self.seq_lens,
                self.workspace,
                *(debug or (None, None)),
                prestage=prestage,
                evict_first=evict_first,
            )
        finally:
            nvfp4_index_k.set_decode_prewait_prefetch(0)


def _bytes(t):
    # A fresh dense copy: an empty or strided slice keeps its strides through contiguous().
    return t.clone(memory_format=torch.contiguous_format).reshape(-1).view(torch.uint8)


def _assert_same(got, want):
    assert len(got) == len(want)
    for a, b in zip(got, want):
        if b is None:
            assert a is None
            continue
        # Raw bits (scores: only the history pages the reader writes, see _history_scores).
        assert torch.equal(_bytes(a), _bytes(b))


def _history_scores(step, scores, query_len=QUERY_LEN):
    """The scores the reader writes ([heads, pages, rows] view): per query row, the pages before its local page.
    A request's query_len rows are its last query_len of the eight new tokens."""
    out = []
    for b, c in enumerate(step.ctx):
        for j in range(query_len):
            local = (c - query_len + j) // PAGE
            out.append(scores[:, :local, b * query_len + j].contiguous())
    return out


def _covered_index_q_rows(step):
    """Index-q rows of requests with at least one history page (the reader CTAs fold only those)."""
    hist = (step.seq_lens - 1) // PAGE
    return (hist > 0).repeat_interleave(QUERY_LEN * KV_HEADS)


def _straddle_rows(step):
    """(page, row) of every new token in its request's last history page."""
    out = []
    for t in range(step.positions.numel()):
        b = t // QUERY_LEN
        last = (step.ctx[b] - 1) // PAGE - 1
        slot = int(step.slots[t])
        if last >= 0 and int(step.block_table[b, last]) == slot // PAGE:
            out.append((slot // PAGE, slot % PAGE))
    return out


def _many_short(seed, n):
    g = torch.Generator().manual_seed(seed)
    return tuple(int(x) for x in torch.randint(129, 520, (n,), generator=g))


@_needs_cuda
@torch.inference_mode()
@pytest.mark.parametrize("requests", ["straddle", "short", "many_segments"])
@pytest.mark.parametrize("producer_first", [False, True])
def test_fold_is_bitwise_producer_then_reader(requests, producer_first):
    _require_sm107()
    ctx = {
        "straddle": STRADDLE + (9, 260, 131074, 140000),
        "short": (9, 128, 129, 136, 257, 263, 1000, 4100),
        "many_segments": _many_short(5, 1200),
    }[requests]
    step = _Step(ctx, seed=13)
    ref_caches = step.fresh_caches()
    _, index_q = step.produce(ref_caches)
    ref = step.read(index_q, ref_caches[0], 4).clone()
    pages = step.fresh_caches()[0]
    if producer_first:
        step.produce((pages, step.data0.clone(), step.scale0.clone()))
    debug_q = torch.zeros(index_q.numel(), dtype=torch.uint8, device="cuda")
    debug_pages = step.pages0.clone()
    got = step.read_fold(pages, debug=(debug_q, nvfp4_index_k.page_view(debug_pages))).clone()
    torch.cuda.synchronize()
    _assert_same(_history_scores(step, got), _history_scores(step, ref))
    covered = _covered_index_q_rows(step)
    assert int(covered.sum()) > 0
    assert torch.equal(
        debug_q.view(-1, DIM)[covered], index_q.view(-1, DIM).view(torch.uint8)[covered]
    )
    want = nvfp4_index_k.page_view(ref_caches[0])
    have = nvfp4_index_k.page_view(debug_pages)
    rows = _straddle_rows(step)
    assert rows, "the case must straddle a page edge"
    for page, row in rows:
        for lo, hi in ((row * 64, row * 64 + 64), (8192 + row * 8, 8192 + row * 8 + 8)):
            assert torch.equal(have[page, lo:hi], want[page, lo:hi])
    # Nothing else of the debug pages changed.
    changed = (have != nvfp4_index_k.page_view(step.pages0)).nonzero()[:, 0].unique().tolist()
    assert set(changed) <= {page for page, _ in rows}


def _request_split_reference(history, grid):
    """request_split_table's integer definition: request b owns the CTAs [floor(end_{b-1} * grid / T),
    floor(end_b * grid / T)), its pages split evenly over them; a request without a CTA rides on the next one's
    first."""
    ends = list(itertools.accumulate(history))
    total, batch = ends[-1], len(ends)
    if total == 0:
        return [0] * (grid + 1)
    cta_end = [e * grid // total for e in ends]
    table = []
    for w in range(grid + 1):
        b = sum(1 for c in cta_end if c <= w)
        c0 = cta_end[b - 1] if b else 0
        start = ends[b - 1] if b else 0
        c1, end = cta_end[min(b, batch - 1)], ends[min(b, batch - 1)]
        first = ends[min(sum(1 for c in cta_end if c < c0), batch - 1)]
        page = start + (w - c0) * max(end - start, 0) // max(c1 - c0, 1)
        table.append((0 if c0 == 0 else first) if w == c0 else page)
    table[grid] = total
    return table


def _late_skew_reference(history, grid, first, early_weight, late_weight):
    """IDX_LATE_SKEW's integer definition: _request_split_reference with CTA counts and page shares replaced by
    cumulative weights (early_weight below CTA first, late_weight from it on)."""
    ends = list(itertools.accumulate(history))
    total, batch = ends[-1], len(ends)

    def cum(x):
        return x * early_weight if x <= first else first * early_weight + (x - first) * late_weight

    def ctas(y):
        e = first * early_weight
        return y // early_weight if y <= e else first + (y - e) // late_weight

    cta_end = [ctas(e * cum(grid) // max(total, 1)) for e in ends]
    table = []
    for w in range(grid + 1):
        b = sum(1 for c in cta_end if c <= w)
        c0 = cta_end[b - 1] if b else 0
        start = ends[b - 1] if b else 0
        c1, end = cta_end[min(b, batch - 1)], ends[min(b, batch - 1)]
        first_end = ends[min(sum(1 for c in cta_end if c < c0), batch - 1)]
        page = start + (cum(w) - cum(c0)) * max(end - start, 0) // max(cum(c1) - cum(c0), 1)
        table.append((0 if c0 == 0 else first_end) if w == c0 else page)
    table[grid] = total
    return table


@pytest.mark.parametrize(
    "device",
    [pytest.param("cpu", marks=pytest.mark.cpu_only), pytest.param("cuda", marks=_needs_cuda)],
)
def test_request_split_table_matches_its_definition(device):
    """Equal weights give the request-aligned split; late weights give the weighted split. Every table covers every
    page once in order, and on the served shapes the late CTAs take fewer pages."""
    rnd = random.Random(5)
    cases = [
        [1374, 1405],
        [1358, 1390, 1421],
        [1342, 1375, 1406, 1437],
        [1389, 1, 0, 1391],
        [0, 1390, 0],
        [1] * 24,
        [0, 0],
        [3, 0, 5],
    ]
    cases += [
        [rnd.choice([0, 1, 5, 700, 1390, 2049, 8196]) for _ in range(rnd.randint(2, 40))]
        for _ in range(40)
    ]
    for history in cases:
        scheduler = torch.tensor(
            [0, *itertools.accumulate(history)], dtype=torch.int32, device=device
        )
        for grid in (636, 318, 7):
            table = nvfp4_index_k.request_split_table(scheduler, grid).tolist()
            assert table == _request_split_reference(history, grid)
        for grid, first, late_weight in ((636, 598, 26), (636, 549, 35), (318, 0, 9), (7, 3, 1)):
            table = nvfp4_index_k.request_split_table(
                scheduler, grid, (first, 64, late_weight)
            ).tolist()
            assert table == _late_skew_reference(history, grid, first, 64, late_weight)
            assert table[0] == 0 and table[-1] == sum(history)
            assert all(a <= b for a, b in zip(table, table[1:]))
    for history in ([1374, 1405], [1358, 1390, 1421], [1342, 1375, 1406, 1437]):
        scheduler = torch.tensor(
            [0, *itertools.accumulate(history)], dtype=torch.int32, device=device
        )
        skew = nvfp4_index_k.late_skew(636, len(history))
        late = nvfp4_index_k.IDX_LATE_SKEW_TABLE[len(history)][0]
        assert skew == (636 - late, 64, nvfp4_index_k.IDX_LATE_SKEW_TABLE[len(history)][1])
        table = nvfp4_index_k.request_split_table(scheduler, 636, skew).tolist()
        pages = [b - a for a, b in zip(table, table[1:])]
        assert max(pages[636 - late :]) < min(pages[: 636 - late])
    # Request counts without a table entry keep equal shares; the third-wave table weighs five to eight requests.
    assert nvfp4_index_k.late_skew(636, 1) == (636, 1, 1)
    assert nvfp4_index_k.late_skew(636, 9) == (636, 1, 1)
    assert nvfp4_index_k.late_skew(636, 6) == (424, 64, nvfp4_index_k.IDX_PEER_WAVE_TABLE[6])

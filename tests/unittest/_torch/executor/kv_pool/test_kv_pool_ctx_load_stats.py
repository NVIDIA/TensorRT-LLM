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
"""kv_pool/ctx_side.py's window readouts on CPU: the load-latency histograms (fixed log buckets, cumulative: two
stats lines' difference is a window's distribution, hist_quantile reads it) and the prompt-token ledger's pieces --
where a load read each full-attention block (host_local / host_remote / hbm / gen / lent), each block once per run,
and the hand-off's split into tree / pool / computed tokens. The ledger end to end, against the world's own
accounting on every seed, is test_kv_pool_world.py's (_check_token_ledger)."""

import math
import random
from types import SimpleNamespace

import pytest
from dataplane_fakes import load_kv_pool

load_kv_pool()  # the real kv_pool package (the CPU harness stands in for the rest of tensorrt_llm)
from tensorrt_llm._torch.pyexecutor.kv_pool import arena as ka  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import ctx_side as kc  # noqa: E402


def test_the_buckets_are_sqrt2_apart_and_each_edge_belongs_to_its_bucket():
    edges = kc.HIST_EDGES_MS
    assert len(edges) == kc.HIST_BUCKETS - 1 and edges[0] == 0.125 and edges[-1] == 65536.0
    assert all(math.isclose(b / a, 2**0.5) for a, b in zip(edges, edges[1:]))
    s = kc.Samples(hist=True)
    for ms in (0.0, 0.125, 0.1251, 1.0, 65536.0, 65536.1, 1e9):
        s.add(ms)
    n = s.histogram()["n"]
    assert n[0] == 2  # up to the first edge, the edge itself included
    assert n[1] == 1  # just above it
    assert (
        n[edges.index(1.0)] == 1 and n[kc.HIST_BUCKETS - 2] == 1 and n[-1] == 2
    )  # above the last edge
    assert sum(n) == s.count == 7 and s.histogram()["sum_ms"] == pytest.approx(
        0.125 + 0.1251 + 1 + 65536 + 65536.1 + 1e9, rel=1e-9
    )
    assert kc.Samples().histogram() is None  # without `hist`: none (the other latencies)


def test_a_quantile_off_the_buckets_is_within_a_bucket_of_the_true_one():
    rng = random.Random(7)
    values = [math.exp(rng.gauss(math.log(150.0), 1.0)) for _ in range(5000)]
    s = kc.Samples(hist=True)
    for v in values:
        s.add(v)
    ordered = sorted(values)
    for q in (0.5, 0.9, 0.99):
        true = ordered[int(q * len(ordered))]
        got = kc.hist_quantile(s.histogram()["n"], q)
        assert true / 2**0.5 <= got <= true * 2**0.5, (q, true, got)
    assert kc.hist_quantile([0] * kc.HIST_BUCKETS, 0.5) is None
    assert (
        kc.hist_quantile([0] * (kc.HIST_BUCKETS - 1) + [3], 0.5) == kc.HIST_EDGES_MS[-1]
    )  # a lower bound


def test_two_lines_difference_is_the_window_s_distribution():
    """What a readout does: the histogram of a later line less an earlier one's -- the quantiles of only the values
    between them (the recent-4096 p50 / p99 cannot be differenced)."""
    s = kc.Samples(cap=16, hist=True)
    for _ in range(1000):
        s.add(50.0)  # before the window
    early = s.histogram()
    for _ in range(100):
        s.add(230.0)  # in it
    late = s.histogram()
    window = [b - a for a, b in zip(early["n"], late["n"])]
    assert sum(window) == 100 and 230.0 / 2**0.5 < kc.hist_quantile(window, 0.5) <= 230.0 * 2**0.5
    assert late["sum_ms"] - early["sum_ms"] == pytest.approx(100 * 230.0)


def _pool(machine="m0", fa=0):
    return SimpleNamespace(fa_group=fa, machine=machine)


def _grains(machine, numa):
    return SimpleNamespace(machine=machine, numa=numa)


def test_each_full_attention_page_of_a_load_is_placed_by_where_it_was_read():
    gen_row, lent_row = object(), kc.VictimRead.__new__(kc.VictimRead)
    loaded = [
        (0, 10, kc.BoundPage(0, 0, (_grains("m0", 0),), 1)),  # this machine's host arena
        (0, 11, kc.BoundPage(0, 1, (_grains("m1", 1),), 1)),  # another machine's
        (
            0,
            12,
            kc.BoundPage(0, 2, (_grains("m1", ka.device_location(3)),), 1),
        ),  # a device arena (any machine)
        (0, 13, kc.BoundPage(0, 3, (), 1)),  # through the landing pad: a generation rank's HBM
        (0, 14, kc.BoundPage(0, 4, (), 1)),  # ... a lender's lent pages
        (
            1,
            15,
            kc.BoundPage(1, 0, (_grains("m0", 0),), 1),
        ),  # a window page: no prompt tokens of its own
    ]
    answer = SimpleNamespace(gen={3: (gen_row, 0), 4: (lent_row, 0)})
    kinds = kc.CtxPool._pool_kinds(_pool(), loaded, answer)
    assert kinds == [(0, "host_local"), (1, "host_remote"), (2, "hbm"), (3, "gen"), (4, "lent")]
    assert set(w for _b, w in kinds) == set(kc.POOL_TOKEN_SOURCES)


def test_a_block_an_earlier_load_of_the_run_wrote_is_counted_once():
    st = SimpleNamespace(used=(), pool_blocks={})
    kc.CtxPool._add_pool_blocks_locked(st, [(0, "host_local"), (1, "host_local"), (2, "gen")])
    st.used = ((0, 3),)
    kc.CtxPool._add_pool_blocks_locked(
        st, [(2, "gen"), (3, "host_remote")]
    )  # block 2 again: left out
    assert st.pool_blocks == {"host_local": 2, "gen": 1, "host_remote": 1}


def _ledger(isl, local, pool_blocks, blocks=20, tpb=32):
    counts = dict.fromkeys(
        (
            "tokens_requests",
            "tokens_prompt",
            "tokens_tree",
            "tokens_computed",
            "tokens_unbalanced",
            *(f"tokens_pool_{w}" for w in kc.POOL_TOKEN_SOURCES),
        ),
        0,
    )
    pool = SimpleNamespace(tokens_per_block=tpb, counts=counts)
    kc.CtxPool._note_tokens_locked(
        pool, SimpleNamespace(pool_blocks=pool_blocks, blocks=blocks), isl, local
    )
    return counts


def test_the_hand_off_splits_its_prompt_into_tree_pool_and_computed_tokens():
    c = _ledger(isl=650, local=((0, 4), (9, 2)), pool_blocks={"host_local": 3, "gen": 2})
    assert (c["tokens_requests"], c["tokens_prompt"], c["tokens_tree"]) == (1, 650, 6 * 32)
    assert (c["tokens_pool_host_local"], c["tokens_pool_gen"]) == (3 * 32, 2 * 32)
    assert c["tokens_computed"] == 650 - 6 * 32 - 5 * 32 and c["tokens_unbalanced"] == 0
    c = _ledger(
        isl=None, local=None, pool_blocks={}
    )  # no isl: its full blocks; no `local`: no tree
    assert (c["tokens_prompt"], c["tokens_tree"], c["tokens_computed"]) == (20 * 32, 0, 20 * 32)
    c = _ledger(
        isl=64, local=((0, 2),), pool_blocks={"host_local": 1}
    )  # more than its prompt: flagged
    assert c["tokens_unbalanced"] == 1 and c["tokens_computed"] == 0

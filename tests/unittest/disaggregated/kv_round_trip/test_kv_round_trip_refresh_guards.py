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
"""CPU tests of the context core's refreshed away ordinals, its return-path check and the deployment refusals.

- Before the executor takes a return's destination, it drops the ordinals a commit of another request refilled
  since the release, so the destination and the copy cover only blocks that are still away. Dropped ordinals
  above the highest one still reported were detached from the tree: they bound the touch of the land.
- A context rank whose transport cannot serve READYs (``ctx_available`` False) keeps every copy.
- The context role of a pipeline-parallel server requires the PP stage agreement; the start-up refusals
  (which every KV round trip server applies, generation-only servers included) do not.
"""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import round_trip_fakes as F  # noqa: E402

pytestmark = pytest.mark.cpu_only

Answer = F.records.Answer

N_PROMPT = 32 * 6 - 5
N_BLOCKS = 6


def _start(p, rid=7):
    table = np.arange(N_BLOCKS, dtype=np.int64) + 100
    c, g = p.ctx[0], p.gen[0]
    c.ctx_plan(rid, F.kv_cache(N_BLOCKS), N_PROMPT, gen_instance="gen")
    c.ctx_snapshot(rid, {0: F.gen_peer(0, table)})
    g.gen_track(rid, [F.ctx_peer(0)], N_PROMPT, table)
    g.gen_mark_verified(rid, True)
    cache = F.kv_cache(N_BLOCKS)
    c.ctx_release(rid)
    return cache


def _return(p, rid, cache, steps=3):
    p.gen[0].gen_free(rid, cache)
    for _ in range(steps):
        p.lb.pump()
        p.ctx[0].ctx_step()


def _refill(p, rid, ordinals):
    """The handle no longer reports these away blocks (refilled by a commit, or left the tree)."""
    rec = p.ctx[0].ledger.get(rid)
    handle = p.kv[0].handles[rec.tag]
    handle.away_set -= set(ordinals)
    return rec


def _capture_attached_end(c):
    seen = []
    plain = c._after_chain_landed

    def after(rec, landed, attached_end=None):
        seen.append(attached_end)
        return plain(rec, landed, attached_end)

    c._after_chain_landed = after
    return seen


def test_refilled_blocks_are_neither_reserved_nor_copied():
    p = F.make_pair(
        kv_kwargs={"reserve_target": 0}
    )  # the transport take misses: the executor rung serves
    cache = _start(p)
    _refill(p, 7, [0, 1])
    seen = _capture_attached_end(p.ctx[0])
    sizes = []
    prepare = F.FakeHandle.prepare_return

    def spy(handle, level, ordinals):
        sizes.append(list(ordinals))
        return prepare(handle, level, ordinals)

    F.FakeHandle.prepare_return = spy
    try:
        _return(p, 7, cache)
    finally:
        F.FakeHandle.prepare_return = prepare
    c = p.ctx[0]
    assert sizes == [[2, 3, 4, 5]]
    assert c.stats["dest_refreshed"] == 1 and c.stats["dest_refreshed_blocks"] == 2
    assert c.stats["dest_refreshed_orphan_blocks"] == 0 and seen == [None]
    assert c.stats["returns_landed"] == 1 and c.stats["landed_blocks"] == 4
    assert c.stats["land_skipped_not_away"] == 0
    assert p.gen[0].gen_step() == [7] and cache.closed


def test_detached_tail_bounds_the_attached_end_of_the_land():
    p = F.make_pair(kv_kwargs={"reserve_target": 0})
    c = p.ctx[0]
    lines = []
    c._debug = lines.append
    cache = _start(p)
    rec = _refill(p, 7, [1, 4, 5])  # 1 refilled; 4 and 5 left the tree with an ancestor
    seen = _capture_attached_end(c)
    _return(p, 7, cache)
    assert c.stats["dest_refreshed_blocks"] == 1 and c.stats["dest_refreshed_orphan_blocks"] == 2
    assert rec.refresh_attached_end == 4 and list(rec.away_ordinals) == [0, 2, 3]
    assert c.stats["returns_landed"] == 1 and c.stats["landed_blocks"] == 3
    assert seen == [4]
    refresh_lines = [ln for ln in lines if ln.startswith("[kv-round-trip-refresh-orphan]")]
    assert len(refresh_lines) == 1
    assert "detached=2 attached_end=4 refilled=1" in refresh_lines[0]


@pytest.mark.parametrize("order", [(3000, 1000), (1000, 3000)])
def test_earliest_announced_generation_deadline_wins(order):
    p = F.make_pair(n_gen=2)
    c = p.ctx[0]
    table = np.arange(N_BLOCKS, dtype=np.int64) + 100
    c.ctx_plan(7, F.kv_cache(N_BLOCKS), N_PROMPT, gen_instance="gen")
    c.ctx_snapshot(7, {g: F.gen_peer(g, table) for g in range(2)})
    c.ctx_release(7)
    t0 = p.clock.t
    for g, ms in enumerate(order):
        assert c.ctx_away_lookup("gen", 7, g, 0, gen_deadline_ms=ms) is not None
    assert c.ledger.get(7).gen_deadline_at == pytest.approx(t0 + 1.0)
    assert c.ctx_away_lookup("gen", 7, 0, 0, gen_deadline_ms=0) is not None
    assert c.ledger.get(7).gen_deadline_at == pytest.approx(t0 + 1.0)


def test_refresh_reads_the_handle_once_per_return():
    p = F.make_pair(
        kv_kwargs={"reserve_target": 0, "room": False, "host_slots": 0},
        config_kwargs={"dest_wait_ms": 1000},
    )
    cache = _start(p)
    rec = p.ctx[0].ledger.get(7)
    handle = p.kv[0].handles[rec.tag]
    reads = []
    away = handle.away_ordinals
    handle.away_ordinals = lambda: reads.append(1) or away()
    p.gen[0].gen_free(7, cache)
    for _ in range(4):
        p.clock.t += 0.05
        p.lb.pump()
        p.ctx[0].ctx_step()
    assert p.ctx[0].stats["dest_wait_retries"] >= 2 and len(reads) == 1


def test_wholly_refilled_return_is_answered_without_a_destination():
    p = F.make_pair(kv_kwargs={"reserve_target": 0})
    cache = _start(p)
    _refill(p, 7, range(N_BLOCKS))
    _return(p, 7, cache)
    c = p.ctx[0]
    assert c.stats["dest_refilled_whole"] == 1 and c.stats["dropped_refilled"] == 1
    assert c.stats["fallback_gpu"] == 0 and c.ledger.get(7) is None
    assert p.gen[0].ledger.get(7) is None or p.gen[0].ledger.get(7).answers[0] is Answer.DROPPED
    p.gen[0].gen_step()
    assert cache.closed and not p.gen[0].stats["unexpected_quarantine"]


def test_unrefilled_return_keeps_the_release_set():
    p = F.make_pair(kv_kwargs={"reserve_target": 0})
    cache = _start(p)
    _return(p, 7, cache)
    c = p.ctx[0]
    assert c.stats["dest_refreshed"] == 0 and c.stats["landed_blocks"] == N_BLOCKS


def test_no_return_path_keeps_every_copy():
    p = F.make_pair()
    p.ctx[0].transport.ctx_available = lambda: False
    cache = _start(p)
    c = p.ctx[0]
    assert c.ledger.get(7) is None
    assert c.stats["cancelled_no_return_path"] == 1 and c.stats["released_reqs"] == 0
    (handle,) = p.kv[0].handles.values()
    assert handle.state == 4 and handle.away_set == set()  # the plan was released, nothing moved
    _return(p, 7, cache)
    assert p.gen[0].gen_step() == [7] and cache.closed
    assert "cancelled=1" in c.summary_line()


def test_base_transport_is_available():
    assert F.transport.LoopbackTransport().view(0).ctx_available() is True


def test_return_path_process_transport_without_context_role_is_unavailable():
    import return_path_fakes as P

    def boom(role, **kw):
        raise RuntimeError("no engine")

    t = P.transport_return_path.ReturnPathProcessTransport(
        instance_name="i",
        instance_rank=0,
        device_id=0,
        sender=None,
        return_path_config=P.cfg(),
        cuda=False,
        role_factory=boom,
    )
    assert t.ctx_available() is True  # not built yet
    assert t.ctx_activate() is False
    assert t.ctx_available() is False


@pytest.mark.parametrize("role", ["ctx", "gen"])
def test_return_path_process_transport_summary_fields_carry_every_counter_in_full(role):
    """Each role side's summary block has every summary counter, counts written in full (never 1.23e+06)."""
    import return_path_fakes as P

    rp_transport = P.transport_return_path
    t = rp_transport.ReturnPathProcessTransport(
        instance_name="i",
        instance_rank=0,
        device_id=0,
        sender=None,
        return_path_config=P.cfg(),
        cuda=False,
        role_factory=lambda role, **kw: None,
    )
    assert t.summary_fields(role) == f"return_path_{role}=off"
    keys = rp_transport._CTX_SUMMARY_KEYS if role == "ctx" else rp_transport._GEN_SUMMARY_KEYS
    stats = {k: 1234567 + i for i, k in enumerate(keys)}
    setattr(t, f"_{role}", SimpleNamespace(stats=lambda: stats))
    got = dict(f.split("=", 1) for f in t.summary_fields(role).split())
    assert got == {k: str(v) for k, v in stats.items()}
    if role == "ctx":
        assert {"ctx_failed", "ctx_in_doubt", "verify_content_mismatch"} <= set(got)
    else:
        assert {"gen_copy_failures", "gen_in_doubt", "no_peer", "info_failed"} <= set(got)


def test_pipeline_parallel_context_role_requires_the_stage_agreement():
    def facts(**kw):
        base = dict(
            kv_cache_manager_v2=True,
            python_transceiver=True,
            block_reuse=True,
            all_reusable=True,
            pp_size=4,
            tp_size=1,
            cp_size=1,
            attention_dp=False,
            pp_lagged_consensus=True,
            defer_close=False,
            beam_width=1,
            kv_connector=False,
            pool_rebalance=False,
        )
        base.update(kw)
        return F.config.DeploymentFacts(**base)

    # Start-up: a pipeline-parallel server without the stage agreement is refused, whatever role it takes.
    assert F.config.refusals(facts()) == ["TLLM_PP_STAGE_AGREE=1 with pipeline parallelism"]
    assert F.config.refusals(facts(pp_stage_agree=True)) == []
    assert F.config.refusals(facts(pp_size=1, pp_lagged_consensus=False)) == []
    missing = F.config.context_refusals(4, 1)
    assert missing == ["TLLM_PP_STAGE_AGREE=1 on a pipeline-parallel context server"]
    assert F.config.context_refusals(4, 1, pp_stage_agree=True) == []
    assert F.config.context_refusals(1, 1) == []
    both = F.config.context_refusals(4, 2)
    assert len(both) == 2 and any("tensor_parallel_size" in m for m in both)

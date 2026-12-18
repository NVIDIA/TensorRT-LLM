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
"""The capability record a worker reads of its server at start-up, and where behaviour forks by it
(adapters/trtllm/caps.py): the four classes in use; an opt-in switch engages where
its capabilities hold and stays idle elsewhere, never refused (one environment serves every worker of a deployment);
land at enqueue stages only where the request's GPU is known at enqueue; the record in the hello; a context rank's
chunk and claim reserve from the engine's max_num_tokens (the environment still wins)."""
import os
import types

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import caps as C


def _executor(tp, adp):
    return types.SimpleNamespace(dist=types.SimpleNamespace(tp_size=tp), enable_attention_dp=adp)


HOOKS = types.SimpleNamespace(OPTIONAL_METHODS=("ctx_parked", "held_prompt_tokens"),
                              CAPABILITIES=("ctx_page_budget_reclaimable",))
DEP4_CTX, DWDP_CTX, DEP16_GEN, TEP8_GEN = (C.read(_executor(4, True), "ctx"), C.read(_executor(1, False), "ctx"),
                                           C.read(_executor(16, True), "gen"), C.read(_executor(8, False), "gen"))


@pytest.mark.parametrize("role,tp,adp,binding,head", [
    ("ctx", 4, True, "fetch", "whole"),     # DEP4 context servers
    ("ctx", 1, False, "arrival", "whole"),  # DWDP context servers: one GPU each
    ("gen", 16, True, "fetch", "whole"),    # DEP16 generation servers
    ("gen", 8, False, "instance", "split"),  # TEP8 generation servers
])
def test_the_four_classes_in_use(role, tp, adp, binding, head):
    c = C.read(_executor(tp, adp), role, HOOKS)
    assert (c.role, c.binding, c.head, c.server_gpus) == (role, binding, head, tp)
    assert c.hooks == {"ctx_parked", "held_prompt_tokens", "ctx_page_budget_reclaimable"}
    assert c.record()["hooks"] == sorted(c.hooks)
    assert c.ready_count is False and c.record()["ready_count"] is False  # (no KV cache manager on the stand-in)
    assert c.lands == (role == "ctx")


def test_a_kv_cache_manager_that_counts_its_ready_free_slots():
    # KVCacheManagerV2's get_ready_free_slots, on the object the backend drives (executor.kv_cache_manager.impl)
    ex = _executor(1, False)
    ex.kv_cache_manager = types.SimpleNamespace(impl=types.SimpleNamespace(get_ready_free_slots=lambda level: [0]))
    c = C.read(ex, "ctx")
    assert c.ready_count and c.record()["ready_count"] is True and "ready slot count yes" in C.summary(c, {})
    ex.kv_cache_manager = types.SimpleNamespace(impl=types.SimpleNamespace())
    assert not C.read(ex, "ctx").ready_count


def test_an_engine_without_hooks_declares_none():
    c = C.read(types.SimpleNamespace(), "ctx", None)
    assert c.binding == "arrival" and c.server_gpus == 1 and c.hooks == frozenset()


def test_what_each_class_selects():
    assert [c.stages_at_enqueue for c in (DEP4_CTX, DWDP_CTX, DEP16_GEN, TEP8_GEN)] == [False, True, False, False]
    assert [c.unified_host for c in (DEP4_CTX, DWDP_CTX, DEP16_GEN, TEP8_GEN)] == [True, True, True, False]


def test_nothing_on_nothing_engaged():
    for c in (DEP4_CTX, DWDP_CTX, DEP16_GEN, TEP8_GEN):
        assert C.engaged(c, {}) == ([], [])


def test_one_environment_engages_each_switch_where_it_applies():
    # one environment for every worker of a deployment: each switch engages on the servers it applies to, stays idle
    # (and says so) on the others; nothing is refused
    env = {"TRTLLM_ATRIUM_STAGE_GIB": "50", "TRTLLM_ATRIUM_RELEASE_AT_LAST_USE": "1", "TRTLLM_ATRIUM_CTX_DEMAND_S": "2",
           "TRTLLM_ATRIUM_HOST_UNIFIED": "1", "TRTLLM_ATRIUM_PREFREE_READY": "1",
           "TRTLLM_ATRIUM_LAND_STREAM_PRIORITY": "1", "TRTLLM_ATRIUM_LAND_RESERVE": "1"}
    stage, last, demand, unified, ready, prio, reserve, _, *_tp = (sw.name for sw in C.SWITCHES)  # (owner boot: below)
    counting = C.Capabilities(**dict(DWDP_CTX.__dict__, ready_count=True))  # (a manager with the ready count)
    assert C.engaged(counting, env) == ([stage, last, demand, unified, ready, prio, reserve], [])
    on, idle = C.engaged(DWDP_CTX, env)
    assert on == [stage, last, demand, unified, prio, reserve] and len(idle) == 1
    assert idle[0].startswith(ready)
    assert "counts its ready free slots" in idle[0]
    on, idle = C.engaged(DEP4_CTX, env)
    assert on == [last, demand, unified, prio, reserve] and [i.split(" (")[0] for i in idle] == [stage, ready]
    on, idle = C.engaged(TEP8_GEN, env)
    assert on == [] and len(idle) == 7 and "whole KV heads" in idle[3]
    assert C.engaged(DEP16_GEN, env)[0] == [unified]
    assert "idle here: " + stage in C.summary(DEP4_CTX, env) and "engaged: " + last in C.summary(DEP4_CTX, env)
    boot = {"TRTLLM_ATRIUM_OWNER_BOOT": "1"}  # (it engages on every server: every rank reads others' memory)
    assert all(C.engaged(c, boot) == (["TRTLLM_ATRIUM_OWNER_BOOT"], []) for c in (DWDP_CTX, DEP4_CTX, TEP8_GEN, DEP16_GEN))
    # (an export epoch: where a rank's memory is its own process's alone, idle on an attention-TP instance's members)
    ep = "TRTLLM_ATRIUM_EXPORT_EPOCH"
    assert [cls for cls, c in C.CLASSES.items() if C.engaged(c, {ep: "1"})[0] == [ep]] == ["C1", "C2", "C3"]
    assert all("attention-TP instance" in C.engaged(C.CLASSES[cls], {ep: "1"})[1][0] for cls in ("C4", "C5", "C6"))
    # (the claim horizon on wall time: every context server, attention-TP instances included)
    wall = "TRTLLM_ATRIUM_LAND_WALL_HORIZON"
    assert [cls for cls, c in C.CLASSES.items() if C.engaged(c, {wall: "1"})[0] == [wall]] == ["C1", "C2", "C5", "C6"]
    # (the landing admission: on context servers whose ranks schedule their own requests and change their own pages)
    for sw in ("TRTLLM_ATRIUM_LAND_BALANCE", "TRTLLM_ATRIUM_LAND_BACKFILL", "TRTLLM_ATRIUM_LAND_RECLAIMABLE",
               "TRTLLM_ATRIUM_LAND_RECLAIM_OFFERED"):
        assert [cls for cls, c in C.CLASSES.items() if C.engaged(c, {sw: "1"})[0] == [sw]] == ["C1", "C2"], sw


def test_a_tp_context_member_engages_only_what_changes_no_pages_from_its_pool_thread():
    # an attention-TP context member changes its pages at lockstep points only: the switches whose pool
    # thread evicts, borrows or releases on its own stay idle there; its own switch engages there and nowhere else
    env = {"TRTLLM_ATRIUM_STAGE_GIB": "50", "TRTLLM_ATRIUM_RELEASE_AT_LAST_USE": "1", "TRTLLM_ATRIUM_CTX_DEMAND_S": "2",
           "TRTLLM_ATRIUM_HOST_UNIFIED": "1", "TRTLLM_ATRIUM_PREFREE_READY": "1",
           "TRTLLM_ATRIUM_LAND_STREAM_PRIORITY": "1", "TRTLLM_ATRIUM_LAND_RESERVE": "1",
           "TRTLLM_ATRIUM_LAND_OWED_HORIZON": "1", "TRTLLM_ATRIUM_TP_CTX": "1", "TRTLLM_ATRIUM_TP_CTX_WIN_CLAIM": "1",
           "TRTLLM_ATRIUM_TP_CTX_EARLY_MAX": "8"}
    stage, last, demand, unified, ready, prio, reserve, boot, owed, tpctx, win, early, *_ = (
        sw.name for sw in C.SWITCHES)  # (an export epoch, prefix streaming: their own tests)
    for cls in ("C5", "C6"):
        c = C.CLASSES[cls]
        assert c.tp_context and not c.pool_thread_pages and not c.stages_at_enqueue and not c.unified_host
        on, idle = C.engaged(c, env)
        assert on == [demand, prio, owed, tpctx, win, early]
        assert [i.split(" (")[0] for i in idle] == [stage, last, unified, ready, reserve]
        assert C.engaged(c, {boot: "1"}) == ([boot], [])  # (its members read other processes' memory too)
    for cls in ("C1", "C2", "C3", "C4"):
        on = C.engaged(C.CLASSES[cls], env)[0]
        assert tpctx not in on and win not in on and early not in on
        assert (owed in on) == (C.CLASSES[cls].role == "ctx")  # (where requests land)
    assert C.read(_executor(4, False), "ctx", None) == C.Capabilities("ctx", "instance", "split", 4)


def test_the_connector_logs_the_record_and_starts(monkeypatch):
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import connector

    logged = []
    monkeypatch.setattr(connector, "_log", lambda: types.SimpleNamespace(info=logged.append))
    got = connector._capabilities(_executor(4, True), "ctx", "w", env={"TRTLLM_ATRIUM_STAGE_GIB": "50"})
    try:  # (the hooks module the connector reads, when the engine has one)
        from tensorrt_llm._torch.pyexecutor import kv_hooks
    except Exception:  # noqa: BLE001
        kv_hooks = None
    assert got == C.read(_executor(4, True), "ctx", kv_hooks)
    assert "capabilities: role ctx, binding fetch" in logged[-1] and "idle here: TRTLLM_ATRIUM_STAGE_GIB" in logged[-1]


def _deployment(caps=None):
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from test_trtllm_flow import Deployment

    return Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, caps=caps)


@pytest.mark.parametrize("caps,stages", [(None, True), (DWDP_CTX, True), (DEP4_CTX, False)])
def test_land_at_enqueue_stages_only_where_the_gpu_is_known_at_enqueue(monkeypatch, caps, stages):
    # under attention DP the enqueue hook is the server's rank 0 and the balancer picks the rank later: no staging there;
    # a rank that read no capabilities stages as its environment says (the flows' ranks)
    monkeypatch.setenv("TRTLLM_ATRIUM_STAGE_GIB", "1")
    d = _deployment(None if caps is None else {"ctx": caps})
    assert all((r.stage_budget > 0) == stages for r in d.ranks.values() if r.role == "ctx")


def test_every_switch_names_a_variable_of_this_tree():
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.profiles.names import atrium_variables

    known = atrium_variables()
    for sw in C.SWITCHES:
        for part in sw.name.split(" / "):
            assert part in known, part


def test_the_hello_carries_the_record_only_when_read_and_owner_boot_only_when_on():
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P

    d = _deployment()
    r = next(iter(d.ranks.values()))
    r.land_reclaimable = False  # (as the environment's default)
    sent = []
    send = r.ch.send
    r.ch.send = lambda m: sent.append(m) or send(m)
    r.hello()
    assert "capabilities" not in sent[-1], "a rank built without the engine sends none (the replay's flows)"
    r.cfg.caps = C.read(_executor(1, False), r.role)
    r.hello()
    assert sent[-1]["capabilities"]["binding"] == "arrival" and P.CAP_OWNER_BOOT not in sent[-1]["capabilities"]
    r.owner_boot = True  # (TRTLLM_ATRIUM_OWNER_BOOT=1)
    r.hello()
    assert sent[-1]["capabilities"]["binding"] == "arrival" and sent[-1]["capabilities"][P.CAP_OWNER_BOOT] is True
    r.cfg.caps = None
    r.hello()
    assert sent[-1]["capabilities"] == {P.CAP_OWNER_BOOT: True}
    r.land_reclaimable = True  # (TRTLLM_ATRIUM_LAND_RECLAIMABLE=1: it takes the offer of its superseded snapshots)
    r.hello()
    assert sent[-1]["capabilities"] == {P.CAP_OWNER_BOOT: True, P.CAP_SNAP_OFFER: True}


class _Rank:
    """A context rank's two engine-derived values as the rank read them (its environment or its defaults)."""

    def __init__(self, chunk=8192, reserve=16384):
        self.chunk_tokens, self.ctx_claim_reserve_tokens = chunk, reserve


def _chunk(monkeypatch, executor, env, rank=None):
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import connector

    logged = []
    monkeypatch.setattr(connector, "_log", lambda: types.SimpleNamespace(info=logged.append, warning=logged.append))
    rank = rank or _Rank()
    out = connector._engine_chunk(rank, executor, "w", env=env)
    return rank, out, logged


def test_the_chunk_and_claim_reserve_come_from_the_engine(monkeypatch):
    # a DWDP context server's engine: max_num_tokens 16,384; nothing in the environment
    rank, out, logged = _chunk(monkeypatch, types.SimpleNamespace(max_num_tokens=16384), {})
    assert (rank.chunk_tokens, rank.ctx_claim_reserve_tokens) == (16384, 32768)
    assert out == {"chunk_tokens": (16384, "engine"), "ctx_claim_reserve_tokens": (32768, "engine")}
    assert logged == ["[atrium] w: ctx chunk 16384 tokens (engine), claim reserve 32768 tokens (engine)"]


def test_the_environment_still_wins_and_a_difference_is_logged(monkeypatch):
    env = {"TRTLLM_ATRIUM_CHUNK_TOKENS": "8192", "TRTLLM_ATRIUM_CTX_CLAIM_RESERVE_TOKENS": "32768"}
    rank, out, logged = _chunk(monkeypatch, types.SimpleNamespace(max_num_tokens=16384), env, _Rank(8192, 32768))
    assert (rank.chunk_tokens, rank.ctx_claim_reserve_tokens) == (8192, 32768)
    assert out["chunk_tokens"] == (8192, "environment")
    warned = [x for x in logged if "differs" in x]
    assert len(warned) == 1 and "TRTLLM_ATRIUM_CHUNK_TOKENS=8192 differs from the engine's 16384" in warned[0]


def test_without_the_engines_value_the_rank_keeps_what_it_read(monkeypatch):
    rank, out, _ = _chunk(monkeypatch, types.SimpleNamespace(), {})
    assert (rank.chunk_tokens, rank.ctx_claim_reserve_tokens) == (8192, 16384)
    assert out["chunk_tokens"][1].startswith("default")


def test_the_class_records_are_the_deployed_ones():
    """caps.CLASSES: each class's record as the reference deployments' ranks report it in their hello. Its shape is what
    caps.read derives from the parallel configuration; the engine hooks are the deployed engine's (a record rebuilt from
    the configuration alone has none, which is not what any deployed rank reports)."""
    shapes = {"C1": (4, True, "ctx"), "C2": (1, False, "ctx"), "C3": (16, True, "gen"), "C4": (8, False, "gen")}
    for cls, (tp, adp, role) in shapes.items():
        got, want = C.CLASSES[cls], C.read(_executor(tp, adp), role)
        assert (got.role, got.binding, got.head, got.server_gpus) == (want.role, want.binding, want.head,
                                                                      want.server_gpus), cls
    for cls in ("C1", "C2", "C3"):
        assert C.CLASSES[cls].hooks == C.DEPLOYED_HOOKS and C.CLASSES[cls].synchronisation == "measured", cls
    assert C.CLASSES["C2"].ready_count and not C.CLASSES["C1"].ready_count


def test_land_at_enqueue_on_a_predicted_rank_needs_the_engine_capability():
    # an attention-DP context server stages on the rank the engine predicts only when the engine declares it does
    predicted = C.Capabilities("ctx", "fetch", "whole", 4, C.DEPLOYED_HOOKS | {"ctx_early_stage"})
    assert predicted.stages_predicted and not predicted.stages_at_enqueue
    assert not DEP4_CTX.stages_predicted and not DWDP_CTX.stages_predicted
    assert not C.Capabilities("gen", "fetch", "whole", 16, frozenset({"ctx_early_stage"})).stages_predicted
    env = {"TRTLLM_ATRIUM_STAGE_GIB": "8"}
    assert C.engaged(predicted, env) == (["TRTLLM_ATRIUM_STAGE_GIB"], [])
    assert C.engaged(DEP4_CTX, env)[0] == []

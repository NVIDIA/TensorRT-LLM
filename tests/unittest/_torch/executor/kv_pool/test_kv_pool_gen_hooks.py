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
"""The unified KV pool's hooks on the generation path (TRTLLM_KV_POOL; kv_pool/gen_side.py), on CPU, each with its
off case (the mainline suites are the rest):
- PyExecutor: `_terminate_request` asks the pool's `take` first and a held request is terminated once, through
  `_gen_relay_release`, after its pre-copies landed (a real GenPool over the in-process directory); the receive tail
  registers each request whose KV arrived (`on_received`); cancel and error tag the free reason;
- the V2 scheduler: `_GenInitHeadroom.refusal` reports each refusal's missing pages to the pool (and decides as
  before); `_summarize_stall` lists the pool's held requests;
- `create_for_executor`: nothing with the switch off, nothing on a context server, in both modes refused next to
  the gen relay; refused on a GPU its machine's export misplaces (remote.check_slot);
- `write_layout` (TRTLLM_KV_POOL_LAYOUT_OUT, gates only): each rank's layout document, the pool on or off."""

__extra_import_path__ = ["."]

import importlib.util
import os
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

xxhash = pytest.importorskip("xxhash")
from gen_fakes import GenWorld, gs  # noqa: E402

pytestmark = pytest.mark.cpu_only

HERE = os.path.dirname(os.path.abspath(__file__))


def py_executor():
    return pytest.importorskip("tensorrt_llm._torch.pyexecutor.py_executor")


@pytest.fixture
def world():
    worlds = []

    def make(**kw):
        w = GenWorld(**kw)
        worlds.append(w)
        return w

    yield make
    for w in worlds:
        w.close()


# ---------------------------------------------------------------------------------------------------------------
# PyExecutor


class AnyKey(dict):
    """A resource manager map answering every key (the CPU harness stands in for ResourceManagerType)."""

    def __init__(self, value):
        super().__init__()
        self.value = value

    def __getitem__(self, key):
        return self.value

    def get(self, key, default=None):
        return self.value


def bare_executor(pool, kvm):
    PyExecutor = py_executor().PyExecutor
    executor = SimpleNamespace(
        _gen_relay=None,
        _kv_pool_gen=pool,
        kv_cache_manager=kvm,
        kv_connector_manager=None,
        _disagg_pp_termination_handler=None,
        _is_kv_manager_v2=True,
    )
    executor.terminated = []

    def do_terminate(request):
        executor.terminated.append(request.py_request_id)
        kvm.free(request.py_request_id)

    executor._do_terminate_request = do_terminate
    executor._terminate_request = lambda request: PyExecutor._terminate_request(executor, request)
    executor.extras_freed = []  # held: everything but its pages goes at once (test_kv_pool_gen_held_slots.py)
    executor._free_held_request_extras = lambda request: executor.extras_freed.append(
        request.py_request_id
    )
    return executor


@pytest.mark.parametrize("on", [True, False])
def test_terminate_request_holds_through_the_pool_and_the_release_path_ends_it_once(world, on):
    PyExecutor = py_executor().PyExecutor
    w = world(pages_per_step=2, lead_s=0.0)
    req = w.request(41, blocks=6, max_new=1)
    if on:
        w.receive(req)
    executor = bare_executor(w.pool if on else None, w.kvms[0])
    req.py_from_adp_pad_reserve = False
    req.is_dummy_request = False
    PyExecutor._terminate_request(executor, req)
    if not on:
        assert executor.terminated == [41]  # the old path: freed at once
        return
    assert executor.terminated == [] and w.pool.holds_pages() and executor.extras_freed == [41]
    for _ in range(40):
        w.t += 0.05
        PyExecutor._gen_relay_release(
            executor
        )  # once per iteration: the step tick and the releases
        w.pool.pump_copies()
        w.pool.pump()
        if executor.terminated:
            break
    assert executor.terminated == [41] and w.kvms[0].early == []
    PyExecutor._gen_relay_release(executor)
    assert executor.terminated == [41]  # once


def test_gen_relay_release_without_a_pool_is_the_relay_alone():
    PyExecutor = py_executor().PyExecutor
    request = SimpleNamespace(py_request_id=3)
    relay = SimpleNamespace(release_ready=lambda: [request])
    terminated = []
    executor = SimpleNamespace(_gen_relay=relay, _terminate_request=terminated.append)
    PyExecutor._gen_relay_release(executor)
    assert terminated == [request]
    executor = SimpleNamespace(
        _gen_relay=None, _kv_pool_gen=None, _terminate_request=terminated.append
    )
    PyExecutor._gen_relay_release(executor)
    assert terminated == [request]


@pytest.mark.parametrize("on", [True, False])
def test_the_receive_tail_registers_each_request_whose_kv_arrived(on):
    module = py_executor()
    executor = object.__new__(module.PyExecutor)
    done, receiving = Mock(name="done"), Mock(name="receiving")
    for i, r in enumerate((done, receiving)):
        r.py_request_id = 50 + i
        r.py_beam_width = 1
        r.context_phase_params = SimpleNamespace(first_gen_tokens=[7], draft_tokens=[1])
    coordinator = SimpleNamespace(
        completed_gen_receives=lambda batch: [done], try_finish_gen_receive=lambda r: r is done
    )
    executor.__dict__["_disagg_coordinator"] = coordinator
    slots = SimpleNamespace(prepare_resources=lambda requests: None)
    executor.resource_manager = SimpleNamespace(
        resource_managers=AnyKey(slots)
    )  # the seq slot manager
    executor.sampler = SimpleNamespace(setup_sampler_step=lambda requests: None)
    executor.model_engine = SimpleNamespace(enable_spec_decode=False)
    executor._maybe_prepend_logprobs_and_logits = lambda r, beam_width: None
    executor.kv_cache_manager = "kvm"
    registered = []
    executor._kv_pool_gen = (
        SimpleNamespace(on_received=lambda r, kvm: registered.append((r, kvm))) if on else None
    )
    module.PyExecutor._prepare_disagg_gen_transmission_complete(
        executor, SimpleNamespace(generation_requests=[done, receiving])
    )
    assert registered == ([(done, "kvm")] if on else [])
    assert done.py_decoding_iter == 1  # the rest of the tail ran as before


@pytest.mark.parametrize("on", [True, False])
def test_cancel_and_error_tag_why_the_kv_is_freed_only_with_the_pool(on):
    module = py_executor()
    req = SimpleNamespace(
        py_request_id=61, is_child=False, py_decoding_iter=3, finish_by_reason=lambda why: None
    )
    executor = SimpleNamespace(
        canceled_req_ids=[61],
        waiting_queue=Mock(),
        active_requests=[req],
        _try_cancel_request=lambda r: True,
        _kv_connector_moves_kv=False,
        _kv_pool_gen=object() if on else None,
    )
    module.PyExecutor._handle_canceled_requests(executor)
    assert getattr(req, "py_kv_pool_free_reason", None) == ("cancelled" if on else None)

    failed = SimpleNamespace(py_request_id=62, py_client_id=1)
    executor = object.__new__(module.PyExecutor)
    executor._error_budget = Mock()
    executor._error_budget.consume.return_value = True
    executor._error_budget.budget = 0.0
    executor._fatal_error = None
    executor.is_shutdown = False
    executor.enable_attention_dp = True
    executor.dist = Mock(world_size=2)
    executor.waiting_queue = []
    executor.executor_request_queue = Mock()
    executor.executor_request_queue.get_request_queue.return_value.empty.return_value = True
    executor.gather_all_responses = False
    executor.active_requests = [failed]
    executor._pending_transfer_responses = []
    executor._enqueue_responses = Mock()
    executor._terminate_request = Mock()
    executor._kv_pool_gen = object() if on else None
    with pytest.raises(RuntimeError, match="Fatal error"):
        module.PyExecutor._handle_errors(executor, "local failure")
    assert getattr(failed, "py_kv_pool_free_reason", None) == ("error" if on else None)


# ---------------------------------------------------------------------------------------------------------------
# the V2 scheduler


def headroom_helpers():
    """test_scheduler_v2_gen_headroom.py's mock manager and scheduler (loaded by path)."""
    path = os.path.join(os.path.dirname(HERE), "test_scheduler_v2_gen_headroom.py")
    spec = importlib.util.spec_from_file_location("_gen_headroom_helpers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_refusal_reports_its_missing_pages_and_decides_as_before():
    h = headroom_helpers()
    gate = h.gate(h.FULL_PROMPT + 10)
    gate.hold(h.decoding(1, max_new=1000, generated=200), 7)
    heard = []
    why = gate.refusal(h.incoming(9), 150_007, 7)
    gate.on_deficit = lambda pg, pages, req, free: heard.append(
        (pg, pages, req.py_request_id, free)
    )
    assert gate.refusal(h.incoming(9), 150_007, 7) == why and why is not None
    need = h.FULL_PROMPT + (-(-(2048 + 7) // h.TPB) + 1) + gate.reserve[0]
    assert heard == [
        (0, need - gate.free[0], 9, gate.free[0])
    ]  # free + missing: the free pages it needed in all
    gate.on_deficit = None
    assert gate.refusal(h.incoming(10), 150_007, 7) == why and len(heard) == 1


@pytest.mark.parametrize("on", [True, False])
def test_the_scheduler_reports_refusals_to_the_pool_only_with_it_on(monkeypatch, on):
    h = headroom_helpers()
    monkeypatch.setenv(h.ENV, str(h.sv2.GEN_GROWTH_RESERVE_TOKENS))
    if on:
        monkeypatch.setenv("TRTLLM_KV_POOL", "unique")
    else:
        monkeypatch.delenv("TRTLLM_KV_POOL", raising=False)
    heard = []
    pool = SimpleNamespace(
        report_deficit=lambda pg, pages, req, free=None: heard.append((pg, req.py_request_id)),
        stall_summary=lambda: "kv_pool_gen=held 1 request(s) / 9 prompt pages",
    )
    monkeypatch.setattr(gs, "_ACTIVE", pool)
    tight = h.FULL_PROMPT + h.SWA_PROMPT + 10
    mgr, holding = h.make_manager(tight)
    holding.update({1, 2})
    sched = h.make_scheduler(mgr)
    out = sched.schedule_request([h.decoding(1), h.decoding(2), h.incoming(9)], set())
    assert mgr.prepared == [] and h.ids(out.generation_requests) == [
        1,
        2,
    ]  # the same decisions either way
    assert heard == ([(0, 9)] if on else [])
    line = sched._summarize_stall([h.decoding(1)], [], set(), set())
    assert ("kv_pool_gen=held 1 request(s)" in line) == on


# ---------------------------------------------------------------------------------------------------------------
# create_for_executor


@pytest.mark.parametrize("mode", ["unique", "copy"])
def test_create_for_executor_makes_nothing_off_or_on_a_context_server_and_runs_in_both_modes(
    monkeypatch, mode
):
    """Off: nothing. On, in either mode (copy: every chain inclusive; the directory's plans decide what this rank
    copies): nothing on a context server or without a transceiver; a generation server gets the pool -- shown here by
    its refusal next to the gen relay, which only a pool about to start says."""
    executor = SimpleNamespace(
        dist=SimpleNamespace(rank=0),
        kv_connector_manager=None,
        kv_cache_manager=SimpleNamespace(kv_cache_map={}),
        kv_cache_transceiver=SimpleNamespace(_instance_name="g"),
    )
    monkeypatch.delenv("TRTLLM_KV_POOL", raising=False)
    assert gs.create_for_executor(executor) is None
    monkeypatch.setenv("TRTLLM_KV_POOL", mode)
    monkeypatch.setenv("TRTLLM_KV_POOL_DIRECTORY", "/nonexistent/address")
    ctx = SimpleNamespace(
        **dict(vars(executor), kv_connector_manager=SimpleNamespace(capacity_only=False))
    )
    assert gs.create_for_executor(ctx) is None
    assert (
        gs.create_for_executor(SimpleNamespace(**dict(vars(executor), kv_cache_transceiver=None)))
        is None
    )
    monkeypatch.setenv("TRTLLM_MOONCAKE_STORE_GEN_RELAY", "1")
    with pytest.raises(ValueError, match=f"TRTLLM_KV_POOL={mode} replaces the gen relay"):
        gs.create_for_executor(executor)


def test_create_for_executor_refuses_to_start_the_pool_on_a_gpu_its_machine_s_export_misplaces(
    monkeypatch,
):
    from tensorrt_llm._torch.pyexecutor import kv_pool

    use = {"store_clients": 0, "master_address_reads": 0}
    monkeypatch.setattr(
        kv_pool, "MOONCAKE_USE", use
    )  # pool-only: this process made no Mooncake client so far
    """Once its mover attached, before it maps the arena or says hello, the generation rank checks its GPU against
    its machine's export (remote.check_slot): its driver naming another node than the segments the GPU forwards, or
    an engine that sees one GPU of the export's four, refuses to start the pool -- never a pool without the check;
    an agreeing GPU goes on to map the arena."""
    import sys
    import types

    import torch
    from dataplane_fakes import FakeCuMemDriver

    from tensorrt_llm._torch.pyexecutor.kv_pool import mover as km
    from tensorrt_llm._torch.pyexecutor.kv_pool import remote as kr

    def region(size, el, slots=96):
        return SimpleNamespace(base=0, size=size, stride=size, dtype=el, num_slots=slots)

    groups = [
        SimpleNamespace(
            layer_group_id=0,
            window_size=128,
            regions=(region(3014656, "torch.float8_e4m3fn"), region(655360, "torch.bfloat16")),
        ),
        SimpleNamespace(
            layer_group_id=1,
            window_size=None,
            regions=tuple(region(32 << 10, "torch.float8_e4m3fn", 5000) for _ in range(32)),
        ),
    ]
    fake = SimpleNamespace(
        tokens_per_block=32,
        groups=groups,
        dtype="torch.float8_e4m3fn",
        group=lambda gid: groups[gid],
    )
    module = types.ModuleType("tensorrt_llm._torch.pyexecutor.connectors.kv_cache_layout")
    module.build_kv_cache_layout_v2 = lambda manager: fake
    monkeypatch.setitem(sys.modules, module.__name__, module)
    export = {
        "kind": "cumem",
        "machine": "m1",
        "numa": {
            "0": [{"seg": 0, "forward": 0}, {"seg": 1, "forward": 1}],
            "1": [{"seg": 0, "forward": 2}, {"seg": 1, "forward": 3}],
        },
    }
    mapped = []

    class Link:
        def __init__(self, path, *, fingerprint, rank, role):
            self.machine, self.export = "m1", export

        def import_arena(self, device=None):
            mapped.append(device)
            raise RuntimeError("past the check")

    gpu, gpus, numa_of = [2], [4], {}
    monkeypatch.setattr(km, "MoverLink", Link)
    monkeypatch.setattr(
        gs, "DriverBatchCopy", lambda: SimpleNamespace(self_test=lambda device: None)
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: gpu[0])
    monkeypatch.setattr(torch.cuda, "device_count", lambda: gpus[0])
    monkeypatch.setattr(kr, "CuMemDriver", lambda: FakeCuMemDriver(numa_of=numa_of))
    monkeypatch.setenv("TRTLLM_KV_POOL", "unique")
    monkeypatch.setenv("TRTLLM_KV_POOL_DIRECTORY", "/nonexistent/address")
    monkeypatch.setenv(gs.MOVER_SOCKET_ENV, "/run/kvpool/mover.sock")
    monkeypatch.delenv("TRTLLM_MOONCAKE_STORE_GEN_RELAY", raising=False)
    executor = SimpleNamespace(
        dist=SimpleNamespace(rank=2, world_size=4),
        kv_connector_manager=None,
        kv_cache_manager=SimpleNamespace(kv_cache_map={}),
        kv_cache_transceiver=SimpleNamespace(_instance_name="g"),
        enable_kv_pool_rebalance=True,
    )  # no gen source (refused, logged): none to register
    numa_of[2] = 0  # GPU 2's driver says node 0, its export node 1 (the segments it forwards)
    with pytest.raises(
        kr.SlotMismatch, match=r"GPU 2 of the 4 .* NUMA node 1 .* node 0 \(CU_DEVICE_ATTRIBUTE"
    ):
        gs.create_for_executor(executor)
    numa_of.clear()
    gpu[0], gpus[0] = 0, 1  # per-rank GPU binding: device 0 of 1
    with pytest.raises(kr.SlotMismatch, match=r"GPU 0 of the 1 .* forwarded by 4 GPUs"):
        gs.create_for_executor(executor)
    assert not mapped
    gpu[0], gpus[0] = 2, 4  # GPU 2 on node 1 (the fake driver's d // 2), as its export says
    with pytest.raises(RuntimeError, match="past the check"):
        gs.create_for_executor(executor)
    assert mapped == [2]
    use["master_address_reads"] = (
        1  # pool-only, and this process read a master address: the pool does not start
    )
    with pytest.raises(
        RuntimeError, match=r"\[kv-pool gen\] rank 2: pool-only .* read a master address 1 time"
    ):
        gs.create_for_executor(executor)
    assert mapped == [2]


def test_the_pool_s_threads_run_it_without_a_test_pumping(world):
    """With its threads on (as in production) the pool thread asks, builds and reports, and the copy thread issues
    and waits, while the test plays only the executor's iteration end."""
    w = world(pages_per_step=4, lead_s=0.0)
    pool = gs.GenPool(
        directory=w.pool.directory,
        layout=w.layout,
        fa_regions=[(a, n, n) for a, n in w.devices[0].regions(1, 0)],
        machine="m1",
        gen=("g", 0),
        arenas=w.arenas,
        copier=w.copiers[0],
        quota_gibps=1.0,
        lead_s=0.0,
        tunables=w.tun,
        threads=True,
    )
    w.pool.directory.on_landed = pool.on_directory_message
    w.pools[0] = pool
    req = w.request(71, blocks=4, max_new=1)
    lock = (
        threading.RLock()
    )  # the router is not thread-safe: the pool thread and the test's iteration take turns
    post = w.router.post

    def locked(*a, **k):
        with lock:
            return post(*a, **k)

    w.router.post = locked
    pool.on_received(req, w.kvms[0])
    deadline = time.monotonic() + 10
    while not pool.counts.get("landed_ok_blocks") and time.monotonic() < deadline:
        with lock:
            pool.release_ready()
        time.sleep(0.01)
    assert pool.counts.get("landed_ok_blocks") == 4 and not pool.take(req, w.kvms[0])
    pool.close()


def test_write_layout_puts_each_rank_s_pool_layout_where_the_gate_starts_its_movers_from(
    monkeypatch, tmp_path
):
    """Gates only: TRTLLM_KV_POOL_LAYOUT_OUT names a file ({role}, {rank}); every executor writes its pool layout
    document there at start, the pool on or off -- what a mover's config carries (its fingerprint is the engines').
    Unset: nothing. A manager without the layout API: logged, never raised."""
    import json
    import sys
    import types

    from tensorrt_llm._torch.pyexecutor.kv_pool import mover as km

    def region(size, el, slots=96):
        return SimpleNamespace(base=0, size=size, stride=size, dtype=el, num_slots=slots)

    groups = [
        SimpleNamespace(
            layer_group_id=0,
            window_size=128,
            regions=(region(3014656, "torch.float8_e4m3fn"), region(655360, "torch.bfloat16")),
        ),
        SimpleNamespace(
            layer_group_id=1,
            window_size=None,
            regions=tuple(region(32 << 10, "torch.float8_e4m3fn", 5000) for _ in range(32)),
        ),
    ]
    fake = SimpleNamespace(
        tokens_per_block=32,
        groups=groups,
        dtype="torch.float8_e4m3fn",
        group=lambda gid: groups[gid],
    )
    module = types.ModuleType("tensorrt_llm._torch.pyexecutor.connectors.kv_cache_layout")
    module.build_kv_cache_layout_v2 = (
        lambda manager: fake if manager == "v2" else manager.no_such_api
    )
    monkeypatch.setitem(sys.modules, module.__name__, module)
    gen = SimpleNamespace(
        dist=SimpleNamespace(rank=2), kv_connector_manager=None, kv_cache_manager="v2"
    )
    ctx = SimpleNamespace(
        dist=SimpleNamespace(rank=1),
        kv_connector_manager=SimpleNamespace(capacity_only=False),
        kv_cache_manager="v2",
    )
    monkeypatch.delenv("TRTLLM_KV_POOL_LAYOUT_OUT", raising=False)
    assert gs.write_layout(gen) is None and not list(tmp_path.iterdir())
    monkeypatch.setenv("TRTLLM_KV_POOL_LAYOUT_OUT", str(tmp_path / "layout" / "{role}_{rank}.json"))
    assert gs.write_layout(gen) == str(tmp_path / "layout" / "gen_2.json")
    assert gs.write_layout(ctx) == str(tmp_path / "layout" / "ctx_1.json")
    docs = [
        json.loads((tmp_path / "layout" / name).read_text())
        for name in ("gen_2.json", "ctx_1.json")
    ]
    for doc in docs:
        layout = km.layout_from_doc(doc["layout"]).check_muse_spark()
        assert layout.fingerprint() == doc["fingerprint"] == docs[0]["fingerprint"]
        assert doc["fa_pool_pages"] == 5000
    assert [d["role"] for d in docs] == ["gen", "ctx"]
    broken = SimpleNamespace(
        dist=SimpleNamespace(rank=0), kv_connector_manager=None, kv_cache_manager=object()
    )
    assert gs.write_layout(broken) is None

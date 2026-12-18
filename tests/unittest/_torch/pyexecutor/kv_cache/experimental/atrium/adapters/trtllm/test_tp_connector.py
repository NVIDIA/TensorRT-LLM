"""The TensorRT-LLM connector's view of an attention-TP server: a member of an instance only when the engine's
kv_hooks carry the lockstep channel (else atrium stays off on that server), with the same instance name on every rank;
attention DP and single-rank servers are not instances."""

import sys
import types

import pytest

pytest.importorskip("msgpack")
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import connector  # noqa: E402


class Dist:
    def __init__(self, tp_size, tp_rank, rank, hosts, has_pp=False):
        self.tp_size, self.tp_rank, self.rank, self.has_pp = tp_size, tp_rank, rank, has_pp
        self._hosts = hosts

    def tp_allgather(self, x):
        return [(h, r) for r, h in enumerate(self._hosts)]


def executor(tp, member, adp=False, has_pp=False):
    hosts = ["gnA"] * (tp // 2) + ["gnB"] * (tp - tp // 2)
    return types.SimpleNamespace(dist=Dist(tp, member, 40 + member, hosts, has_pp), enable_attention_dp=adp)


@pytest.fixture
def hooks_module(monkeypatch):
    import logging

    monkeypatch.setattr(connector, "_log", lambda: logging.getLogger("atrium-test"))

    def install(optional):
        pkg = types.ModuleType("tensorrt_llm._torch.pyexecutor")
        mod = types.ModuleType("tensorrt_llm._torch.pyexecutor.kv_hooks")
        mod.OPTIONAL_METHODS = tuple(optional)
        pkg.kv_hooks = mod
        for name in ("tensorrt_llm", "tensorrt_llm._torch"):
            monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
        monkeypatch.setitem(sys.modules, "tensorrt_llm._torch.pyexecutor", pkg)
        monkeypatch.setitem(sys.modules, "tensorrt_llm._torch.pyexecutor.kv_hooks", mod)
    return install


def test_attention_dp_and_single_rank_servers_are_not_instances(hooks_module):
    hooks_module(["lockstep_payload", "apply_lockstep"])
    assert connector._tp_instance(executor(16, 3, adp=True), "gen", "gnA") is None
    assert connector._tp_instance(executor(1, 0), "gen", "gnA") is None


def test_a_tp_member_names_its_instance_like_every_other_member(hooks_module):
    hooks_module(["reclaimable_pages", "lockstep_payload", "apply_lockstep"])
    got = [connector._tp_instance(executor(8, m), "gen", "x") for m in range(8)]
    assert {g["name"] for g in got} == {"gen-gnA-r0-tp8"}
    assert [g["member"] for g in got] == list(range(8)) and {g["members"] for g in got} == {8}


def test_without_the_lockstep_channel_atrium_stays_off(hooks_module):
    hooks_module(["reclaimable_pages", "on_kv_deficit"])
    assert connector._tp_instance(executor(8, 0), "gen", "gnA") is False
    hooks_module(["lockstep_payload", "apply_lockstep"])
    assert connector._tp_instance(executor(8, 0, has_pp=True), "gen", "gnA") is False


def test_an_idle_leaders_kick_is_a_no_op_item_in_rank_0s_request_queue(monkeypatch):
    # lockstep liveness (lockstep.engine_kick): one iteration of an idle engine's loop -- rank 0 blocked on its request
    # queue -- asked for with an item the engine drops after its request broadcast (a prefix-load completion that
    # names no load), under the queue's lock; nothing while the loop is not waiting there
    import queue
    import threading
    import time

    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.lockstep import engine_kick

    erq = types.ModuleType("tensorrt_llm._torch.pyexecutor.executor_request_queue")
    erq.PREFIX_LOAD_COMPLETION_REQUEST_ID = -5
    erq.RequestQueueItem = lambda id, **kw: types.SimpleNamespace(id=id, **kw)
    pkg = types.ModuleType("tensorrt_llm._torch.pyexecutor")
    pkg.executor_request_queue = erq
    for name in ("tensorrt_llm", "tensorrt_llm._torch"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "tensorrt_llm._torch.pyexecutor", pkg)
    monkeypatch.setitem(sys.modules, "tensorrt_llm._torch.pyexecutor.executor_request_queue", erq)
    q = types.SimpleNamespace(request_queue=queue.Queue(), enqueue_lock=threading.Lock(), active=True)
    engine = types.SimpleNamespace(executor_request_queue=q)
    assert engine_kick(engine) is None and q.request_queue.empty()  # (the loop is not waiting: no item)
    got = []
    rank0 = threading.Thread(target=lambda: got.append(q.request_queue.get(timeout=10)))
    rank0.start()
    for _ in range(1000):
        if q.request_queue.not_empty._waiters:
            break
        time.sleep(0.001)
    assert engine_kick(engine) is True
    rank0.join(10)
    assert len(got) == 1 and got[0].id == -5 and got[0].finished_prefix_load_ids == []
    q.active = False  # (shut down: nothing more is taken)
    assert engine_kick(engine) is False and q.request_queue.empty()
    assert engine_kick(types.SimpleNamespace()) is False

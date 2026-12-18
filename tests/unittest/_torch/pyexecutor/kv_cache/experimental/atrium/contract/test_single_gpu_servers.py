"""Contract: a node whose GPUs run one single-GPU server each (a DWDP context node: one TP1 server per GPU, one MPI
world for the node, CUDA_VISIBLE_DEVICES = that GPU in every process).

What such a process must get from the TensorRT-LLM adapter, and what a DEP process keeps unchanged:
- its identity is its physical GPU on the node, not its CUDA ordinal (0 in every process): a name of its own, a
  location of its own at the service, its own NIC rail;
- the host arenas of the node's processes are sized one after another per NUMA node, as the TP group orders them for
  a DEP server; without a TP group a node group does it, so no two processes size against the same free memory;
- the per-step metrics a DEP ctx rank records at its attention-DP rank-state exchange are recorded once per scheduler
  pass when there is no such exchange.
"""
import os
import sys
import threading
import types

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "adapters", "trtllm"))  # (test_trtllm_sizing: the sizing worlds)

pytest.importorskip("msgpack")
from fake_kvcm import TPB  # noqa: E402
from test_trtllm_flow import Deployment, toks  # noqa: E402
from test_trtllm_sizing import GiB, Node, _world  # noqa: E402

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import connector as C  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import nodegroup as NG  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover import nic as N  # noqa: E402

# ----------------------------------------------------------------------------------------------------- identity


def test_identity_is_the_physical_gpu(monkeypatch):
    """Four processes, each with one visible GPU (its CUDA device 0) and rank 0 of its own world: four names, four
    rails."""
    monkeypatch.delenv("TRTLLM_ATRIUM_GPU_INDEX", raising=False)
    monkeypatch.delenv("TRTLLM_ATRIUM_NIC_DEVICES", raising=False)
    monkeypatch.setattr(C, "_nvml_index", lambda device: None)  # (no NVML here: the CUDA_VISIBLE_DEVICES entry)
    names, rails = set(), set()
    for i in range(4):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", str(i))
        gpu = C.physical_gpu(0)
        assert gpu == i
        names.add(C.rank_name("ctx", "h", gpu, 0))
        rails.add(N.rail_devices(gpu))
    assert len(names) == 4 and rails == {f"rdma_vf_rail{i}:1" for i in range(4)}


def test_identity_of_a_dep_process_is_unchanged(monkeypatch):
    """A DEP rank sees every GPU of its node: its physical GPU is its CUDA ordinal and its name is today's."""
    monkeypatch.delenv("TRTLLM_ATRIUM_GPU_INDEX", raising=False)
    monkeypatch.setattr(C, "_nvml_index", lambda device: None)
    for cvd in (None, "0,1,2,3"):
        if cvd is None:
            monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        else:
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", cvd)
        for d in range(4):
            assert C.physical_gpu(d) == d
            assert C.rank_name("ctx", "h", C.physical_gpu(d), d) == f"ctx-h-gpu{d}-r{d}"


def test_identity_sources_in_order(monkeypatch):
    """TRTLLM_ATRIUM_GPU_INDEX first (a launcher that knows it); without CUDA_VISIBLE_DEVICES the ordinal (NVML is not
    asked: a DEP rank keeps today's identity); its entry when it is an index; NVML for an entry that is a UUID; else
    the ordinal."""
    monkeypatch.setattr(C, "_nvml_index", lambda device: 2)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    monkeypatch.setenv("TRTLLM_ATRIUM_GPU_INDEX", "1")
    assert C.physical_gpu(0) == 1
    monkeypatch.delenv("TRTLLM_ATRIUM_GPU_INDEX")
    assert C.physical_gpu(0) == 3
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert C.physical_gpu(1) == 1
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-5a1c")  # (a UUID: not an index)
    assert C.physical_gpu(0) == 2
    monkeypatch.setattr(C, "_nvml_index", lambda device: None)
    assert C.physical_gpu(0) == 0


def test_single_gpu_processes_are_locations_of_their_own():
    """Four ctx processes on one node that all see their GPU as CUDA device 0: the service builds four ctx locations
    (one per physical GPU), and multi-turn conversations keep the directory equal to the engine."""
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=4, one_gpu_processes=True)
    locs = [st.loc for st in d.svc.core.states]
    ctx_locs = [loc for loc in locs if loc.kind == "gpu" and loc.role == "ctx"]
    assert sorted(loc.device for loc in ctx_locs) == [0, 1, 2, 3]
    assert len({loc.name for loc in locs}) == len(locs)
    for seed in range(2):
        conv = toks(100 + seed, 37)
        for t in range(3):
            rc = d.ctx((seed + t) % 4)
            rid, ref, c, m = d.ctx_request(rc, conv, expect_gen=True)
            if t:
                assert m == (len(prev) - 1) // TPB  # (each turn resumes at the previous one's end, wherever it is)
            g = d.gen(t % 4)
            grid, gc = d.handoff(rc, c, g, ref, conv)
            d.ctx_free(rc, rid, c)
            d.gen_end(g, grid, gc)
            d.hub.tick()
            d.pump()
            d.check()
            d.svc.core.check()
            prev, conv = conv, conv + toks(200 + 10 * seed + t, 19)


# ----------------------------------------------------------------------------------------- host arena sizing


def _run_single_gpu(n, node, group_dir, numa_of):
    """``n`` single-GPU servers on one node: each its own TP group of one, CUDA device 0, physical GPU r."""
    res = [None] * n

    def one(r):
        ex = types.SimpleNamespace(dist=types.SimpleNamespace(tp_size=1, rank=0))
        be, gib, out = C._create_backend(ex, None, "h", 0, 1024, gpu=r)
        res[r] = (be, out)

    ts = [threading.Thread(target=one, args=(r,)) for r in range(n)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(20)
    return res


def test_single_gpu_servers_size_their_arenas_in_turn(monkeypatch, tmp_path):
    """Four TP1 servers on a node with a node group (TRTLLM_ATRIUM_NODE_PROCS=4): each NUMA node's two processes
    size one after another, the node keeps exactly its reserve, the page-cache reclaims run one NUMA node at a time,
    and only one process per node reports the node's processes."""
    node = Node({0: 342 * GiB, 1: 431 * GiB})
    numa_of = {0: 0, 1: 0, 2: 1, 3: 1}
    _world(monkeypatch, node, numa_of)
    monkeypatch.setattr(C, "_numa_of_gpu", lambda device, gpu: numa_of[gpu])
    monkeypatch.setenv("TRTLLM_ATRIUM_NODE_PROCS", "4")
    monkeypatch.setenv("TRTLLM_ATRIUM_NODE_GROUP_DIR", str(tmp_path / "grp"))
    res = _run_single_gpu(4, node, tmp_path, numa_of)
    assert all(x is not None for x in res)
    sizes = [be.arena.size / GiB for be, _ in res]
    assert sizes[0] + sizes[1] == pytest.approx(342 - 24, abs=0.01)
    assert sizes[2] + sizes[3] == pytest.approx(431 - 24, abs=0.01)
    assert sorted(out["turn"] for _, out in res) == [0, 0, 1, 1]
    assert sorted(node.reclaims) == [0, 0, 1, 1] and node.reclaim_busy["max"] == 1
    assert [out["node_first"] for _, out in res] == [True, False, False, False]
    assert all(out["group"] == "node" for _, out in res)


def test_a_single_gpu_server_without_a_node_group_sizes_alone(monkeypatch, tmp_path):
    """No TP group and no node group: the process is alone on its NUMA node (today's behaviour for a TP1 server)."""
    node = Node({0: 342 * GiB, 1: 431 * GiB})
    numa_of = {0: 0}
    _world(monkeypatch, node, numa_of)
    monkeypatch.setattr(C, "_numa_of_gpu", lambda device, gpu: numa_of[gpu])
    monkeypatch.delenv("TRTLLM_ATRIUM_NODE_PROCS", raising=False)
    res = _run_single_gpu(1, node, tmp_path, numa_of)
    (be, out), = res
    assert be.arena.size / GiB == pytest.approx(342 - 24, abs=0.01)
    assert out["turn"] == 0 and out["group"] == "solo"


# ------------------------------------------------------------------------------------------------- node group


def test_node_group_allgather_orders_by_member_and_reuses_rounds(tmp_path):
    out = {}

    def one(m):
        g = NG.FileGroup(str(tmp_path / "g"), 3, m, timeout_s=10)
        out[m] = [g.allgather(("x", m)), g.allgather(m * 10), g.allgather(None)]

    ts = [threading.Thread(target=one, args=(m,)) for m in (2, 0, 1)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(15)
    for m in range(3):
        assert out[m][0] == [["x", 0], ["x", 1], ["x", 2]]
        assert out[m][1] == [0, 10, 20] and out[m][2] == [None, None, None]


def test_node_group_times_out_loudly(tmp_path):
    g = NG.FileGroup(str(tmp_path / "g"), 2, 0, timeout_s=0.3)
    with pytest.raises(TimeoutError, match="1 of 2"):
        g.allgather(1)


def test_node_group_refuses_a_duplicate_member(tmp_path):
    """Two processes claiming the same member index (e.g. both GPU 0): the second one fails at once instead of
    being counted twice."""
    a = NG.FileGroup(str(tmp_path / "g"), 2, 0, timeout_s=5)
    with pytest.raises(RuntimeError, match="member 0"):
        NG.FileGroup(str(tmp_path / "g"), 2, 0, timeout_s=5)
    a.close()


# -------------------------------------------------------------------------------------- step metrics, no ADP


class _Meter:
    def __init__(self):
        self.steps = []

    def step(self, now, all_rank_states=None, decoding=None):
        self.steps.append((now, all_rank_states, decoding))


def _hooks(adp):
    h = object.__new__(C.AtriumHooks)
    h.rank = types.SimpleNamespace(role="ctx", hook_time=lambda s: None)
    h.executor = types.SimpleNamespace(enable_attention_dp=adp)
    h._steps = _Meter()
    h._own_steps = C._own_step_clock(h.rank.role, h.executor)
    return h


def test_ctx_step_metrics_without_attention_dp(monkeypatch):
    """Without attention DP the engine never calls on_rank_states: the ctx rank closes its step once per scheduler
    pass instead. With attention DP the pass adds nothing (on_rank_states does it, as today)."""
    monkeypatch.setattr(C, "gate", lambda rank, kvcm, active, ctx_state, wait=True: list(active))
    for adp, want in ((False, 3), (True, 0)):
        h = _hooks(adp)
        for _ in range(3):
            assert h.filter_schedulable([1, 2], kv_cache_manager=None, context_init_state=0, wait=False) == [1, 2]
        assert len(h._steps.steps) == want

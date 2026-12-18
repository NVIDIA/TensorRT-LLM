"""Host arena sizing of the TensorRT-LLM adapter: page cache reclaimed down to the watermarks, then the processes
of one NUMA node create their arenas one after another, each from what is free at its turn (fakes: no GPU, no
torch)."""
import threading
import time
import types

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import backend as B
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import connector as C
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import fabric as F
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.platform import hostmem as H

GiB = 1 << 30


class Node:
    """NUMA nodes' free memory; arenas take from it; creating more than free - floor fails."""

    def __init__(self, free, floor=8):
        self.free = dict(free)
        self.floor = floor * GiB
        self.lock = threading.Lock()


class FakeDist:
    def __init__(self, n):
        self.tp_size = n
        self._bar = threading.Barrier(n)
        self._slots = [None] * n
        self._local = threading.local()

    @property
    def rank(self):
        return self._local.rank

    def tp_allgather(self, x):
        self._slots[self.rank] = x
        self._bar.wait()
        out = list(self._slots)
        self._bar.wait()
        return out


def _world(monkeypatch, node, numa_of):
    class FakeBackend:
        def __init__(self, kvcm, device, rewind, arena_bytes, win_frac=0.25, numa=None, reserve=0, unified=False,
                     caps=None):
            self.unified = unified
            self.arena_shrunk = 0
            self.arena = None
            while arena_bytes >= GiB:
                with node.lock:
                    if arena_bytes <= node.free[numa] - node.floor:
                        node.free[numa] -= arena_bytes
                        self.arena = types.SimpleNamespace(size=arena_bytes)
                        break
                arena_bytes = int(arena_bytes - max(GiB, arena_bytes // 100))
                if reserve:
                    arena_bytes = min(arena_bytes, node.free[numa] - reserve)
                self.arena_shrunk += 1

    monkeypatch.setattr(B, "KvcmBackend", FakeBackend)
    monkeypatch.setattr(H, "numa_free_bytes", lambda n: node.free[n])
    monkeypatch.setattr(H, "numa_meminfo", lambda n: {"MemFree": node.free[n], "FilePages": 0})
    monkeypatch.setattr(H, "numa_watermarks", lambda n: {"min": 6 * GiB, "low": 8 * GiB, "high": 12 * GiB, "boost": 0})
    reclaims = []
    busy = {"now": 0, "max": 0}

    def reclaim(numa):
        with node.lock:
            reclaims.append(numa)
            busy["now"] += 1
            busy["max"] = max(busy["max"], busy["now"])
        t0 = time.monotonic()
        while time.monotonic() - t0 < 0.05:  # (time.sleep is patched out below)
            pass
        with node.lock:
            busy["now"] -= 1
        return {"touched_gib": 0}

    monkeypatch.setattr(C, "_reclaim_numa_all", reclaim)
    node.reclaim_busy = busy
    monkeypatch.setattr(C, "_malloc_trim", lambda: 0.0)
    monkeypatch.setattr(C, "_top_anon", lambda n=5: [])
    monkeypatch.setattr(F, "CuDriver", lambda: types.SimpleNamespace(host_numa_of=lambda d: numa_of[d]))
    node.reclaims = reclaims
    monkeypatch.delenv("TRTLLM_ATRIUM_HOST_GIB", raising=False)
    monkeypatch.delenv("TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB", raising=False)
    monkeypatch.setattr(C.time, "sleep", lambda s: None)


def _run(n, numa_of, node, caps=None):
    dist = FakeDist(n)
    ex = types.SimpleNamespace(dist=dist)
    res = [None] * n

    def one(r):
        dist._local.rank = r
        be, gib, out = C._create_backend(ex, None, "h", r, 1024, caps=caps)
        res[r] = (be, out)

    ts = [threading.Thread(target=one, args=(r,)) for r in range(n)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(10)
    return res


def test_arenas_take_what_is_free_one_after_another(monkeypatch):
    node = Node({0: 342 * GiB, 1: 431 * GiB})
    numa_of = {0: 0, 1: 0, 2: 1, 3: 1}
    _world(monkeypatch, node, numa_of)
    res = _run(4, numa_of, node)
    sizes = [be.arena.size / GiB for be, _ in res]
    per = {0: sizes[0] + sizes[1], 1: sizes[2] + sizes[3]}
    # each NUMA node keeps the reserve (24 GiB >= high watermark + 2, min watermark + 16), nothing lost to retries
    assert per[0] == pytest.approx(342 - 24, abs=0.01) and per[1] == pytest.approx(431 - 24, abs=0.01)
    assert all(out["shrunk"] == 0 for _, out in res)
    assert sorted(out["turn"] for _, out in res) == [0, 0, 1, 1]
    # each NUMA node: its first process reclaims before the turns, its last one again before the last arena
    assert sorted(node.reclaims) == [0, 0, 1, 1]
    # one NUMA node at a time (with both at the watermark at once, the kernel killed the gen head's processes)
    assert node.reclaim_busy["max"] == 1
    # the sizing record says what reserve each arena was sized against (no unboost here: the asked one)
    for _, out in res:
        assert out["reserve_summary"] == {"requested_gib": 24.0, "boost_cleared_gib": 0.0, "effective_gib": 24.0,
                                          "min_wm_after_gib": 6.0, "free_after_gib": out["mem_after"]["MemFree"]}


@pytest.mark.parametrize("head,unified", [("whole", True), ("split", False), (None, True)])
def test_a_unified_host_arena_only_where_ranks_hold_whole_heads(monkeypatch, head, unified):
    # one environment for a deployment: TRTLLM_ATRIUM_HOST_UNIFIED=1 on attention-TP members (split heads) gives split
    # arenas, as their host gang needs (caps.py); a process that read no capabilities follows the variable
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import caps as K

    node = Node({0: 342 * GiB, 1: 431 * GiB})
    numa_of = {0: 0, 1: 0, 2: 1, 3: 1}
    _world(monkeypatch, node, numa_of)
    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_UNIFIED", "1")
    caps = None if head is None else K.Capabilities("gen", "instance" if head == "split" else "fetch", head, 4)
    res = _run(4, numa_of, node, caps=caps)
    assert [be.unified for be, _ in res] == [unified] * 4


def test_a_creation_that_fails_retries_in_small_steps(monkeypatch):
    """The driver wants more left free than the reserve (here 30 GiB): the second arena of the node retries 1 %
    (>= 1 GiB) smaller until it fits, instead of 10 % at once."""
    node = Node({0: 300 * GiB}, floor=30)
    numa_of = {0: 0, 1: 0}
    _world(monkeypatch, node, numa_of)
    res = _run(2, numa_of, node)
    sizes = [be.arena.size / GiB for be, _ in res]
    assert sum(sizes) >= 300 - 30 - 0.01 * 150 - 1
    assert 1 <= sum(out["shrunk"] for _, out in res) <= 5


def test_a_reclaim_without_progress_is_explained_and_retried(monkeypatch, tmp_path):
    """"no reclaim progress" with file pages left (seen: 168-239 GiB on one NUMA node): the NUMA node's meminfo split
    and the candidates' resident bytes are logged, dirty pages written back, the candidates' cache and the node's clean
    cache dropped, and the reclaim runs once more."""
    model = tmp_path / "model"
    model.mkdir()
    (model / "w.bin").write_bytes(b"x" * (1 << 20))
    monkeypatch.setenv("TRTLLM_ATRIUM_DROP_CACHE_PATHS", str(model))
    monkeypatch.setenv("TRTLLM_ATRIUM_CACHE_SCAN_PATHS", str(tmp_path / "absent"))
    for k in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "TORCH_EXTENSIONS_DIR", "XDG_CACHE_HOME", "HF_HOME"):
        monkeypatch.delenv(k, raising=False)
    mem = {"MemFree": 40 * GiB, "FilePages": 200 * GiB, "Shmem": 0, "Mapped": 1 * GiB, "Dirty": 31 * GiB,
           "Writeback": 0, "Active(file)": 150 * GiB, "Inactive(file)": 50 * GiB}
    monkeypatch.setattr(H, "numa_meminfo", lambda n: dict(mem))
    monkeypatch.setattr(H, "numa_watermarks", lambda n: {"min": 6 * GiB, "low": 8 * GiB, "high": 12 * GiB, "boost": 0})
    calls, said = [], []
    results = [{"stopped": "no reclaim progress", "file_left_gib": 180.0, "touched_gib": 20.0},
               {"stopped": "nothing left", "file_left_gib": 6.0, "touched_gib": 190.0}]

    def reclaim(numa, want):
        calls.append(want)
        return dict(results[len(calls) - 1])

    monkeypatch.setattr(H, "reclaim_numa", reclaim)
    candidates = H.cache_candidates  # (without the host's own /root/.cache, when it has one)
    monkeypatch.setattr(H, "cache_candidates", lambda: [p for p in candidates() if p != "/root/.cache"])
    monkeypatch.setattr(H, "cached_bytes", lambda paths: {p: 3 * GiB for p in paths})
    dropped = []
    monkeypatch.setattr(H, "drop_page_cache", lambda paths: dropped.append(list(paths)) or 5 * GiB)
    monkeypatch.setattr(H, "sync_bounded", lambda t: 1.5)
    monkeypatch.setattr(H, "try_drop_caches", lambda: "errno 13")
    monkeypatch.setattr(C, "_log", lambda: types.SimpleNamespace(warning=said.append))
    out = C._reclaim_numa_all(0)
    assert len(calls) == 2 and calls[0] == (40 + 200 - 1 - 12 - 2) * GiB
    r = out["retry"]
    assert r["meminfo_gib"]["Dirty"] == 31.0 and r["meminfo_gib"]["Active(file)"] == 150.0
    assert r["cached_gib"] == {str(model): 3.0} and dropped == [[str(model)]]
    assert r["sync_s"] == 1.5 and r["drop_caches"] == "errno 13" and r["again"]["file_left_gib"] == 6.0
    assert said and "made no progress with 180.0 GiB" in said[0]
    # progress, or little left: no retry
    calls.clear()
    results[0] = {"stopped": "no reclaim progress", "file_left_gib": 26.0}  # (the routine 16-26 GiB)
    assert "retry" not in C._reclaim_numa_all(0) and len(calls) == 1


def test_cached_bytes_counts_resident_pages(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"y" * (4 << 20))
    f.read_bytes()
    got = H.cached_bytes([str(tmp_path), str(f), str(tmp_path / "missing")])
    assert got[str(tmp_path)] == got[str(f)] >= (4 << 20) - 65536 and str(tmp_path / "missing") not in got


@pytest.mark.parametrize("infra", ["", "batch host"])
def test_worker_only_nodes_keep_the_worker_reserve(monkeypatch, infra):
    """TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB_WORKER: a node that runs only GPU workers keeps that much per NUMA node; a
    node with the batch script, the frontend, the directory or the client keeps TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB."""
    node = Node({0: 342 * GiB, 1: 431 * GiB})
    numa_of = {0: 0, 1: 0, 2: 1, 3: 1}
    _world(monkeypatch, node, numa_of)
    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB", "64")
    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB_WORKER", "32")
    monkeypatch.setattr(H, "node_infra", lambda host, role, infos: infra)
    res = _run(4, numa_of, node)
    keep = 64 if infra else 32
    sizes = [be.arena.size / GiB for be, _ in res]
    assert sizes[0] + sizes[1] == pytest.approx(342 - keep, abs=0.01)
    assert sizes[2] + sizes[3] == pytest.approx(431 - keep, abs=0.01)
    assert {out["node"] for _, out in res} == {infra or "worker"}
    assert [out["node_first"] for _, out in res] == [True, False, False, False]


def test_numa_reserve_is_one_value_or_one_per_numa_node():
    """TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB(_WORKER): one number for every NUMA node, or one per NUMA node by index;
    a NUMA node past the end of the list takes the last one."""
    assert [H.numa_reserve_gib("24", n) for n in (0, 1, 3)] == [24.0, 24.0, 24.0]
    assert [H.numa_reserve_gib("40,48", n) for n in (0, 1, 2)] == [40.0, 48.0, 48.0]
    assert H.numa_reserve_gib(" 40 , 48 ", 1) == 48.0 and H.numa_reserve_gib("12.5", 0) == 12.5
    with pytest.raises(ValueError):
        H.numa_reserve_gib(" , ", 0)


@pytest.mark.parametrize("infra", ["", "frontend head"])
def test_a_per_numa_reserve_keeps_each_numa_nodes_own_value(monkeypatch, infra):
    """"40,48": NUMA 0 keeps 40 GiB and NUMA 1 48 (its processes grow more at run time) instead of both keeping 48;
    the _WORKER list on nodes that run only GPU workers, the other one elsewhere; the sizing record says which."""
    node = Node({0: 342 * GiB, 1: 431 * GiB})
    numa_of = {0: 0, 1: 0, 2: 1, 3: 1}
    _world(monkeypatch, node, numa_of)
    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB", "80,88")
    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB_WORKER", "40,48")
    monkeypatch.setattr(H, "node_infra", lambda host, role, infos: infra)
    res = _run(4, numa_of, node)
    keep = (80, 88) if infra else (40, 48)
    sizes = [be.arena.size / GiB for be, _ in res]
    assert sizes[0] + sizes[1] == pytest.approx(342 - keep[0], abs=0.01)
    assert sizes[2] + sizes[3] == pytest.approx(431 - keep[1], abs=0.01)
    var = "TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB" + ("" if infra else "_WORKER")
    val = "80,88" if infra else "40,48"
    assert [out["reserve_asked"] for _, out in res] == [f"{var}={val} -> NUMA {numa_of[r]}: {keep[numa_of[r]]} GiB"
                                                        for r in range(4)]
    assert [out["reserve_gib"] for _, out in res] == [float(keep[numa_of[r]]) for r in range(4)]


def test_node_classification(monkeypatch, tmp_path):
    monkeypatch.setattr(H, "local_ips", lambda: {"10.0.0.5"})
    monkeypatch.setattr(H, "ips_of", lambda name: {name})
    for k in ("SLURM_LAUNCH_NODE_IPADDR", "HEAD_NODE_IP", "TRTLLM_ATRIUM_SERVICE", "TRTLLM_ATRIUM_CLIENT_NODE"):
        monkeypatch.delenv(k, raising=False)
    infos = [("a", 0, 0), ("a", 1, 2), ("b", 0, 4), ("b", 1, 7)]
    assert H.node_infra("a", "gen", infos) == ""
    assert H.node_infra("b", "gen", infos) == "client (last gen node)"  # the node of the highest rank
    assert H.node_infra("b", "ctx", infos) == ""  # the client follows the decode nodes
    monkeypatch.setenv("TRTLLM_ATRIUM_CLIENT_NODE", "none")
    assert H.node_infra("b", "gen", infos) == ""
    addr = tmp_path / "atrium.addr"
    addr.write_text("tcp://10.0.0.5:8790\n")
    monkeypatch.setenv("TRTLLM_ATRIUM_SERVICE", str(addr))
    assert H.node_infra("a", "gen", infos) == "directory"
    monkeypatch.setenv("HEAD_NODE_IP", "10.0.0.5")
    assert H.node_infra("a", "gen", infos) == "frontend head"
    monkeypatch.setenv("SLURM_LAUNCH_NODE_IPADDR", "10.0.0.5")
    assert H.node_infra("a", "ctx", infos) == "batch host"


def test_node_process_report_lists_every_process_above_256_mib_on_an_infra_node(monkeypatch):
    seen = {}

    def top(n, with_name=False, min_bytes=1 << 30):
        seen.update(n=n, min_bytes=min_bytes)
        return [(999999901, "python3", 15.2), (999999902, "python3", 0.4), (999999903, "aiperf", 0.3)]

    monkeypatch.setattr(C, "_top_anon", top)
    r = C._node_procs(infra=True)
    assert seen == {"n": None, "min_bytes": 256 << 20}
    assert [p[0] for p in r["procs"]] == ["python3", "python3", "aiperf"]  # (no /proc entry: the process name)
    assert r["others_gib"] == pytest.approx(15.9) and r["workers_gib"] == 0
    C._node_procs(infra=False)
    assert seen == {"n": 8, "min_bytes": 1 << 30}


def test_reserve_summary_after_unboost():
    """HOST_UNBOOST: the last arena of a node grew against the asked reserve less the cleared boost (48 -> 29.4 GiB
    with an 18.6 GiB boost): the record shows the asked, the cleared boost, the effective reserve and the min
    watermark after; a growth that was reverted keeps the asked reserve; an explicit arena size has no reserve."""
    wm = {"min": int(8.3 * GiB)}
    grew = {"reserve_gib": 48.0, "mem_after": {"MemFree": 29.6},
            "unboost": {"first": {"result": "cleared", "before": {"boost": 18.61}}, "reserve_gib": 29.4,
                        "grown_gib": 18.0}}
    assert C._reserve_summary(grew, wm) == {"requested_gib": 48.0, "boost_cleared_gib": 18.6, "effective_gib": 29.4,
                                            "min_wm_after_gib": 8.3, "free_after_gib": 29.6}
    grew["unboost"]["reverted"] = True
    assert C._reserve_summary(grew, wm)["effective_gib"] == 48.0
    first = {"reserve_gib": 48.0, "mem_after": {"MemFree": 31.0}}  # the node's first arena: no unboost of its own
    assert C._reserve_summary(first, wm)["effective_gib"] == 48.0
    explicit = {"mem_after": {"MemFree": 100.0}}
    out = C._reserve_summary(explicit, wm)
    assert out["requested_gib"] is None and out["effective_gib"] is None and out["boost_cleared_gib"] == 0.0

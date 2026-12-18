"""NVLink fabric domains: the probe's id goes into the hello ("platform" "fabric"), the service gives each location
its node's domain when every participant declared one, and the core prices paths between two domains as NIC paths.
Without the field (every rank built before it, every replay scenario) the one domain of before holds. A node whose
host memory other nodes cannot map ("host_fabric" False: its EGM is off) gives its host location a domain of its own:
other nodes reach that host over the NICs, its own GPUs over C2C."""
import ctypes
import struct
import types

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core import paths
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.config import CTX, GEN, GPU, HOST, NONE, Location, PathConfig
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.platform import topology as T


def locs(fa, fb):
    """A ctx GPU and a gen GPU with their hosts on nodes 0 and 1, of fabric domains fa and fb."""
    return (Location(GPU, 0, 0, CTX, 1, fabric=fa), Location(HOST, 0, None, NONE, 1, fabric=fa),
            Location(GPU, 1, 0, GEN, 1, fabric=fb), Location(HOST, 1, None, NONE, 1, fabric=fb))


def test_one_domain_prices_the_paths_as_before():
    p = PathConfig()
    g0, h0, g1, h1 = locs(0, 0)
    assert paths.cost(p, {}, g0, h1) == p.w_ctx_nvl_out + p.w_fabric_host
    assert paths.cost(p, {}, h0, g1) == p.w_fabric_host
    assert paths.cost(p, {}, g0, g1) == p.w_ctx_nvl_out
    assert paths.rate(p, {}, g0, g1) == p.nvl_read and paths.rate(p, {}, h1, g0) == p.fabric_host_read
    assert paths.rate(p, {}, g0, h1) == min(p.nvl_write, p.fabric_host_write)


def test_two_domains_meet_over_the_nics():
    p = PathConfig()
    g0, h0, g1, h1 = locs("rackA:1", "rackB:1")
    assert paths.cost(p, {}, g0, h1) == p.w_nic  # (GPUDirect RDMA write of the ctx's HBM)
    assert paths.cost(p, {}, g1, h0) == p.w_nic + p.w_gen_hbm
    assert paths.cost(p, {}, h0, g1) == p.w_nic and paths.cost(p, {}, g0, g1) == p.w_nic
    assert paths.rate(p, {}, g0, g1) == p.nic_gpu_read and paths.rate(p, {}, h1, g0) == p.nic
    assert paths.rate(p, {}, g0, h1) == p.nic
    # within a node nothing changes: C2C
    assert paths.cost(p, {}, g0, h0) == p.w_ctx_c2c and paths.rate(p, {}, h0, g0) == p.c2c_in


def test_a_directory_prices_its_locations_by_their_domains():
    """A ctx GPU of domain A: a host of domain B is a NIC path, a host of A on another node an NVLink path."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.config import CoreConfig, LifeCycle
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.directory import Directory

    cfg = CoreConfig(tokens_per_block=64, lifecycles=(LifeCycle("fa", None, 1 << 20),))
    ls = [Location(GPU, 0, 0, CTX, 1 << 30, fabric="A"), Location(HOST, 0, None, NONE, 1 << 30, fabric="A"),
          Location(HOST, 1, None, NONE, 1 << 30, fabric="B"), Location(HOST, 2, None, NONE, 1 << 30, fabric="A")]
    d = Directory(cfg, ls)
    p = cfg.paths
    assert d.path_cost(ls[0], ls[1]) == p.w_ctx_c2c
    assert d.path_cost(ls[0], ls[2]) == p.w_nic and d.path_cost(ls[0], ls[3]) == p.w_ctx_nvl_out + p.w_fabric_host
    st = d.ls
    assert d._rate(st[ls[2]], st[ls[0]]) == p.nic and d._rate(st[ls[3]], st[ls[0]]) == p.fabric_host_read


def test_a_host_other_nodes_cannot_map_is_reached_over_the_nics():
    """Node 1's EGM is off: its host has a domain of its own. Node 0's GPU writes and reads it over the NICs, node 1's
    GPU over C2C; GPU memory of both nodes stays on NVLink."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.domains import assign_fabric

    p = PathConfig()
    g0, h0, g1, h1 = locs(0, 0)
    part = lambda node, plat: types.SimpleNamespace(node=node, platform=plat)
    assert assign_fabric([g0, h0, g1, h1], [part(0, {"fabric": "R:1"}), part(1, {"fabric": "R:1", "host_fabric": False})])
    assert (g0.fabric, h0.fabric, g1.fabric, h1.fabric) == ("R:1", "R:1", "R:1", "host:1")
    assert paths.cost(p, {}, g0, h1) == p.w_nic and paths.rate(p, {}, g0, h1) == p.nic
    assert paths.cost(p, {}, h1, g0) == p.w_nic and paths.rate(p, {}, h1, g0) == p.nic
    assert paths.cost(p, {}, g1, h1) == p.w_gen_c2c and paths.rate(p, {}, h1, g1) == p.c2c_in
    assert paths.cost(p, {}, g0, h0) == p.w_ctx_c2c and paths.rate(p, {}, h0, g1) == p.fabric_host_read
    assert paths.cost(p, {}, g0, g1) == p.w_ctx_nvl_out and paths.rate(p, {}, g0, g1) == p.nvl_read
    # a node's other participants (a host daemon) need not say it: one of them is enough
    g0, h0, g1, h1 = locs(0, 0)
    assert assign_fabric([g0, h0, g1, h1], [part(0, {"fabric": "R:1"}), part(1, {"fabric": "R:1"}),
                                            part(1, {"fabric": "R:1", "host_fabric": False})])
    assert h1.fabric == "host:1" and h0.fabric == "R:1"


# ------------------------------------------------------------------------------------------- the probe
class FakeNvml:
    """NVML's C entry points as ctypes calls them (``libnvidia-ml.so.1``): return codes, outputs through pointers. The
    fabric information is written as the driver lays it out (``raw``: those bytes), or field by field."""

    def __init__(self, state=3, status=0, uuid=bytes(range(16)), clique=7, rc=0, init=0, raw=None, missing=False):
        self.state, self.status, self.uuid, self.clique, self.rc, self.init, self.raw = (
            state, status, uuid, clique, rc, init, raw)
        self.calls, self.missing = [], missing  # (missing: a driver without the entry point)

    def nvmlInit_v2(self):
        self.calls.append("init")
        return self.init

    def nvmlShutdown(self):
        self.calls.append("shutdown")
        return 0

    def nvmlDeviceGetHandleByIndex_v2(self, index, handle_ref):
        return 0

    def nvmlDeviceGetGpuFabricInfo(self, handle, info_ref):
        if self.rc:
            return self.rc
        info = info_ref._obj
        if self.raw is not None:
            ctypes.memmove(ctypes.addressof(info), self.raw, len(self.raw))
        else:
            info.clusterUuid[:] = list(self.uuid)
            info.status, info.cliqueId, info.state = self.status, self.clique, self.state
        return 0

    def __getattribute__(self, name):  # (ctypes raises AttributeError for an entry point the library lacks)
        if name == "nvmlDeviceGetGpuFabricInfo" and object.__getattribute__(self, "missing"):
            raise AttributeError(name)
        return object.__getattribute__(self, name)


def test_the_probe_reads_nvml_fabric_information():
    dom = bytes(range(16)).hex() + ":7"
    assert T.fabric_domain(0, "n1", FakeNvml()) == dom
    assert T.fabric_domain(0, "n1", FakeNvml(state=0)) == "node:n1"  # (no multi-node fabric: its own domain)
    assert T.fabric_domain(0, "n1", FakeNvml(rc=T.NVML_ERROR_NOT_SUPPORTED)) == "node:n1"
    assert T.fabric_domain(0, "n1", FakeNvml(state=2)) is None  # (registration in progress: unknown)
    assert T.fabric_domain(0, "n1", FakeNvml(status=1)) is None  # (registration failed: unknown)
    assert T.fabric_domain(0, "n1", FakeNvml(rc=999)) is None  # (any other NVML error: unknown)
    assert T.fabric_domain(0, "n1", FakeNvml(init=1)) is None  # (NVML did not start: unknown)
    assert T.fabric_domain(0, "n1", FakeNvml(missing=True)) is None  # (a driver without the call: unknown)
    nv = FakeNvml()
    T.fabric_domain(0, "n1", nv)
    assert nv.calls == ["init", "shutdown"]  # (each init is paired: NVML counts them)
    assert T.hello_facts(0, "n1", FakeNvml(state=0)) == {"fabric": "node:n1"}
    assert T.hello_facts(0, "n1", FakeNvml(state=1)) is None


def test_the_probe_reads_the_drivers_layout():
    """The bytes a GB300 driver returned for a GPU of a completed NVL72 domain: uuid[16], status u32 0, cliqueId u32
    0x7ffe, state u8 3 (COMPLETED). A binding whose struct or call differs read them as "not supported" or not at all:
    the struct here is the driver's."""
    uuid = bytes.fromhex("d112d86d663e44cab7de5dd86e962f1c")
    raw = uuid + struct.pack("<IIB", 0, 0x7FFE, 3)
    assert T.fabric_domain(0, "c015", FakeNvml(raw=raw)) == uuid.hex() + ":32766"
    assert ctypes.sizeof(T._FabricInfo) >= len(raw) and T._FabricInfo.state.offset == 24


def fake_cu(value=1, err=0, attr=True, raises=None):
    """cuda-python's driver module: cuInit, cuDeviceGet and cuDeviceGetAttribute, ``err`` from the attribute call."""
    ns = types.SimpleNamespace(CUresult=types.SimpleNamespace(CUDA_SUCCESS=0))

    def get_attr(a, dev):
        if raises is not None:
            raise raises
        return err, value

    ns.CUdevice_attribute = types.SimpleNamespace(
        **({"CU_DEVICE_ATTRIBUTE_HOST_NUMA_MULTINODE_IPC_SUPPORTED": 143} if attr else {}))
    ns.cuInit = lambda flags: (0,)
    ns.cuDeviceGet = lambda i: (0, i)
    ns.cuDeviceGetAttribute = get_attr
    return ns


def test_the_probe_reads_whether_other_nodes_can_map_the_host():
    assert T.host_fabric(0, fake_cu(1)) is True and T.host_fabric(0, fake_cu(0)) is False
    assert T.host_fabric(0, fake_cu(err=1)) is None  # (the call failed: unknown)
    assert T.host_fabric(0, fake_cu(attr=False)) is None  # (a driver without the attribute: unknown)
    assert T.host_fabric(0, fake_cu(raises=RuntimeError("no driver"))) is None
    nvml = FakeNvml()
    dom = bytes(range(16)).hex() + ":7"
    assert T.hello_facts(0, "n1", nvml, device=0, cu=fake_cu(0)) == {"fabric": dom, "host_fabric": False}
    # where other nodes can map it, or CUDA cannot tell, or no CUDA device is asked: the hello is what it was
    assert T.hello_facts(0, "n1", nvml, device=0, cu=fake_cu(1)) == {"fabric": dom}
    assert T.hello_facts(0, "n1", nvml, device=0, cu=fake_cu(err=1)) == {"fabric": dom}
    assert T.hello_facts(0, "n1", nvml) == {"fabric": dom}
    # where NVML cannot tell the domain, a node whose EGM is off still says so: the safe default needs it
    assert T.hello_facts(0, "n1", FakeNvml(rc=999), device=0, cu=fake_cu(0)) == {"host_fabric": False}
    assert T.hello_facts(0, "n1", FakeNvml(rc=999), device=0, cu=fake_cu(1)) is None


def test_a_closed_host_gets_its_own_domain_when_the_domains_are_unknown():
    """No participant can tell its node's domain (one default domain), and node 1's EGM is off: its host still gets
    a domain of its own. Node 0's GPU reaches it over the NICs, node 1's own GPU over C2C, everything else as one
    domain. Without a closed host the READY carries no domain, as before."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.domains import assign_fabric

    p = PathConfig()
    part = lambda node, plat: types.SimpleNamespace(node=node, platform=plat)
    g0, h0, g1, h1 = locs(0, 0)
    assert assign_fabric([g0, h0, g1, h1], [part(0, None), part(1, {"host_fabric": False})])
    assert (g0.fabric, h0.fabric, g1.fabric, h1.fabric) == (0, 0, 0, "host:1")
    assert paths.cost(p, {}, g0, h1) == p.w_nic and paths.rate(p, {}, h1, g0) == p.nic
    assert paths.cost(p, {}, g1, h1) == p.w_gen_c2c and paths.rate(p, {}, h1, g1) == p.c2c_in
    assert paths.cost(p, {}, g0, g1) == p.w_ctx_nvl_out and paths.rate(p, {}, h0, g1) == p.fabric_host_read
    g0, h0, g1, h1 = locs(0, 0)
    assert not assign_fabric([g0, h0, g1, h1], [part(0, None), part(1, None)])
    assert (g0.fabric, h0.fabric, g1.fabric, h1.fabric) == (0, 0, 0, 0)


# ------------------------------------------------------------------------------------------- hellos and the service
pytest.importorskip("msgpack")


def test_the_service_sets_the_domains_only_when_every_hello_has_one():
    import test_service_instance as SI
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.service import AtriumService

    def build(platforms):
        svc = AtriumService(2, rewind_tokens=8)
        for i, plat in enumerate(platforms):
            m = SI.hello(f"ctx{i}", "ctx", f"node{i}", 0, SI.PB, {SI.FA: 100, SI.WIN: 50}, {SI.FA: 200, SI.WIN: 60})
            if plat is not None:
                m["platform"] = plat
            svc.handle(f"ctx{i}", m, 0.0)
        return {st.loc.name: st.loc.fabric for st in svc.core.states}, svc

    got, svc = build([{"fabric": "A:1"}, {"fabric": "B:1"}])
    assert got == {"ctx0.0": "A:1", "host0": "A:1", "ctx1.0": "B:1", "host1": "B:1"}
    core = svc.core
    by = {st.loc.name: st.loc for st in core.states}
    assert core.path_cost(by["ctx0.0"], by["host1"]) == core.cfg.paths.w_nic
    got, _ = build([{"fabric": "A:1"}, None])  # (one rank that cannot tell: one domain for all, as before)
    assert set(got.values()) == {0}
    got, _ = build([None, None])
    assert set(got.values()) == {0}
    # node1's EGM is off: its host is a domain of its own, reached from node0 over the NICs, and the READY's arena
    # entries carry that domain (a rank's stores._via_nic reads it)
    got, svc = build([{"fabric": "A:1"}, {"fabric": "A:1", "host_fabric": False}])
    by = {st.loc.name: st.loc for st in svc.core.states}
    assert got == {"ctx0.0": "A:1", "host0": "A:1", "ctx1.0": "A:1", "host1": f"host:{by['host1'].node}"}
    assert svc.core.path_cost(by["ctx0.0"], by["host1"]) == svc.core.cfg.paths.w_nic
    assert svc.core.path_cost(by["ctx0.0"], by["host0"]) == svc.core.cfg.paths.w_ctx_c2c


def test_the_rank_and_the_host_daemon_say_what_they_read(monkeypatch):
    import test_trtllm_flow as flow
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.hostd import HostDaemon
    from fake_kvcm import FakeHostdArena, World

    d = flow.Deployment(ctx_nodes=1, gen_nodes=0, per_node=1)
    r = d.ctx(0)
    sent = []
    monkeypatch.setattr(r.ch, "send", sent.append)
    r.hello()
    assert "platform" not in sent[-1]  # (unset: the hello is what it was)
    r.cfg.platform = {"fabric": "A:1"}
    r.hello()
    assert sent[-1]["platform"] == {"fabric": "A:1"}
    h = HostDaemon("h", "node7", 0, FakeHostdArena(World(), "h", 4096), [], None, platform={"fabric": "A:1"})
    assert h.hello_msg()["platform"] == {"fabric": "A:1"}
    assert "platform" not in HostDaemon("h", "node7", 0, FakeHostdArena(World(), "h", 4096), [], None).hello_msg()

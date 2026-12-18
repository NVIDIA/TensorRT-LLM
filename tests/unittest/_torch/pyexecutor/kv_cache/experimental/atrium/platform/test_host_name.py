"""Participants, exports and doctor samples share one node identity; an address names a node by the identities its
hellos declare (host_addrs), matched in one canonical form (host_key, host_index)."""
import logging
import socket
import sys
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.platform import topology
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import client


@pytest.mark.parametrize("hostname", ["worker", "worker.example.test"])
def test_a_fully_qualified_host_name_is_short(monkeypatch, hostname):
    monkeypatch.setattr(socket, "gethostname", lambda: hostname)
    assert topology.host_name() == "worker"


@pytest.mark.parametrize("address", ["10.1.2.3", "10.1.2.4", "2001:db8::1", "::ffff:10.1.2.3"])
def test_ip_host_names_keep_the_complete_address(monkeypatch, address):
    monkeypatch.setattr(socket, "gethostname", lambda: address)
    assert topology.host_name() == topology.short_host(address) == address


class Reported(Exception):
    """Stop startup at its first report, before a daemon loop or an engine is needed."""

    def __init__(self, host):
        self.host = host


def _hostd(monkeypatch):
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.hostd import arena, daemon
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.platform import unboost

    empty = SimpleNamespace(size=0, base=0, populate_s=0, stopped="")
    monkeypatch.setattr(arena, "size_arena", lambda *a, **k: (0, 0, {}))
    monkeypatch.setattr(arena, "HostArena", lambda *a, **k: empty)
    monkeypatch.setattr(unboost, "enabled", lambda: False)
    monkeypatch.setattr(daemon.signal, "signal", lambda *a: None)

    def send(msg):
        raise Reported(msg["host"])

    monkeypatch.setattr(client, "ZmqChannel", lambda *a: SimpleNamespace(send=send))
    daemon.main(["--service", "tcp://unused:1", "--numa", "0", "--no-bind", "--node", "worker"])


def _sglang(monkeypatch):
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.sglang import connector
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.sglang.rank import RankConfig, SglRank

    caps = RankConfig(role="gen", name="rank", host="", device=0).capabilities()

    # Use the connector's configuration to construct the real wire hello, without starting a pool thread.
    def config(*args, **kwargs):
        cfg = RankConfig(*args, **kwargs)
        raise Reported(SglRank(cfg, lambda: None).hello_msg()["host"])

    layout = SimpleNamespace(groups=[0], page_bytes=64, tpb=4,
                             fingerprint=lambda: "model", kv_bufs=lambda: {})
    alloc = SimpleNamespace(free_page_ids=lambda: [], available_size=lambda: 16, page_size=4)
    monkeypatch.setattr(connector, "layout_of", lambda *a: layout)
    monkeypatch.setattr(connector, "hello_layouts", lambda *a: {})
    monkeypatch.setattr(connector, "RankConfig", config)
    monkeypatch.setenv("ATRIUM_SGL_MOVER", "0")
    connector.build_rank(SimpleNamespace(token_to_kv_pool_allocator=alloc), "gen", name="rank", start=False,
                         caps=caps)


def _trtllm(monkeypatch):
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import connector, rank
    original_config = rank.RankConfig
    backend = SimpleNamespace(nic=None, fingerprint=lambda: "model", groups_desc=lambda: [],
                              capacity_bytes=lambda: {}, arena_desc=lambda: None, nic_desc=lambda: None)

    def config(*args, **kwargs):
        cfg = original_config(*args, **kwargs)
        worker = object.__new__(rank.AtriumRank)
        worker.cfg, worker.role, worker.be = cfg, cfg.role, backend
        worker.refused, worker.boot, worker.owner_boot, worker.export_epoch = None, "boot", False, False
        worker.land_reclaimable = False

        def send(msg):
            raise Reported(msg["host"])

        worker.ch = SimpleNamespace(send=send)
        worker.hello()

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(current_device=lambda: 0)))
    monkeypatch.setattr(connector, "_active", None)
    monkeypatch.setattr(connector, "physical_gpu", lambda d: d)
    monkeypatch.setattr(connector, "_tp_instance", lambda *a: None)
    monkeypatch.setattr(connector, "_capabilities", lambda *a: None)
    monkeypatch.setattr(connector, "_log", lambda: logging.getLogger("test"))
    monkeypatch.setattr(connector, "_create_backend", lambda *a, **k: (backend, 0, {}))
    monkeypatch.setattr(connector, "_keep_log_handlers", lambda *a, **k: False)
    monkeypatch.setattr(client, "ZmqChannel", lambda *a: None)
    monkeypatch.setattr(rank, "RankConfig", config)
    monkeypatch.setenv("TRTLLM_ATRIUM_ROLE", "gen")
    monkeypatch.setenv("TRTLLM_ATRIUM_NIC", "0")
    connector._setup(SimpleNamespace(kv_cache_manager=SimpleNamespace(kv_cache_map={}, impl=None)))


@pytest.mark.parametrize("participant", [_hostd, _sglang, _trtllm])
def test_every_participant_reports_the_platform_host_name(monkeypatch, participant):
    monkeypatch.setattr(socket, "gethostname", lambda: "raw.example.test")
    # A distinct helper value catches callers that repeat the split instead of using the shared helper.
    monkeypatch.setattr(topology, "host_name", lambda: "canonical")
    monkeypatch.setattr(topology, "hello_facts", lambda *a, **k: None)
    monkeypatch.setattr(client, "resolve_service", lambda *a, **k: ("tcp://unused:1", None))
    with pytest.raises(Reported) as got:
        participant(monkeypatch)
    assert got.value.host == topology.host_name()


def test_export_and_doctor_use_the_same_host_name(monkeypatch):
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.sglang.mover import SglMover
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.doctor import zoneinfo

    monkeypatch.setattr(topology, "host_name", lambda: "canonical")
    mover = object.__new__(SglMover)
    mover.nic = mover.nic2 = mover.arena = None
    mover.device = mover.rail = 0
    mover.bufs = []
    mover.epoch = None
    assert mover.desc()["export"]["host"] == topology.host_name()
    monkeypatch.setattr(zoneinfo, "numa_nodes", lambda p: [])
    assert zoneinfo.sample()["host"] == topology.host_name()


@pytest.mark.parametrize("host", ["worker.example.test", "10.1.2.3"])
@pytest.mark.parametrize("suffix", ["out", "jsonl"])
def test_doctor_normalizes_hosts_from_sampler_file_names(tmp_path, host, suffix):
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.doctor import zoneinfo

    path = tmp_path / f"zoneinfo_sampler_{host}.{suffix}"
    text = 'pagesize 4096\nZ 100 n0 free=1024 min=1 low=2 high=3 boost=0 unrecl=0\n'
    if suffix == "jsonl":
        text = '{"t": 100, "z": {"0": {"free": 1}}}\n'
    path.write_text(text)
    samples = zoneinfo.read([str(path)])
    assert list(samples) == [topology.short_host(host)]
    assert samples[topology.short_host(host)]["zone"][0][0] == 100.0


@pytest.mark.parametrize("addr, key", [("192.0.2.11", "192.0.2.11"), ("[2001:DB8:0::11]", "2001:db8::11"),
                                       ("2001:db8:0:0::11", "2001:db8::11"), ("fe80::11%eth0", "fe80::11"),
                                       ("::ffff:192.0.2.11", "192.0.2.11"), ("Node1.Example.Test.", "node1"),
                                       ("node1", "node1"), ("", None), (None, None)])
def test_an_address_is_compared_in_one_canonical_form(addr, key):
    assert topology.host_key(addr) == key


FIB_TRIE = """Main:
  +-- 0.0.0.0/0 3 0 5
     +-- 127.0.0.0/8 2 0 2
        |-- 127.0.0.1
           /32 host LOCAL
     +-- 192.0.2.0/24 2 0 2
        |-- 192.0.2.0
           /24 link UNICAST
        |-- 192.0.2.11
           /32 host LOCAL
        |-- 192.0.2.255
           /32 link BROADCAST
     |-- 198.51.100.11
        /32 host LOCAL
Local:
  +-- 0.0.0.0/0 3 0 5
     |-- 192.0.2.11
        /32 host LOCAL
"""
IF_INET6 = """00000000000000000000000000000001 01 80 10 80       lo
20010db8000000000000000000000011 02 40 00 80     eth0
fe800000000000000000000000000011 02 40 20 80     eth0
"""
HOSTS = """127.0.0.1 localhost
192.0.2.11 node1.example.test node1-ib  # this node
192.0.2.12 node2.example.test
"""


def test_a_node_declares_its_names_and_every_interface_address(tmp_path):
    """Read without root and with no DNS lookup: the kernel's local IPv4 routes, the interfaces' IPv6 addresses, the
    host name and the names the hosts file gives this node's addresses; loopback and link-local left out."""
    (tmp_path / "net").mkdir()
    (tmp_path / "net" / "fib_trie").write_text(FIB_TRIE)
    (tmp_path / "net" / "if_inet6").write_text(IF_INET6)
    (tmp_path / "hosts").write_text(HOSTS)
    got = topology.host_addrs(str(tmp_path), str(tmp_path / "hosts"), hostname="node1.example.test")
    assert got == ["192.0.2.11", "198.51.100.11", "2001:db8::11", "node1", "node1-ib"]
    assert topology.host_addrs(str(tmp_path / "none"), str(tmp_path / "none"), hostname="Node1") == ["node1"]


def test_an_address_names_the_one_host_that_declares_it():
    """Each host is known by its own name too; an identity two hosts declare names neither."""
    idx = topology.host_index({"node1": ["192.0.2.11", "2001:db8::11", "203.0.113.5"], "192.0.2.12": ["node2"],
                               "node3": ["203.0.113.5"]})
    assert idx[topology.host_key("[2001:db8::11]")] == idx["192.0.2.11"] == idx["node1"] == "node1"
    assert idx[topology.host_key("node2.example.test")] == idx["192.0.2.12"] == "192.0.2.12"
    assert idx["203.0.113.5"] is None and topology.host_key("198.51.100.7") not in idx

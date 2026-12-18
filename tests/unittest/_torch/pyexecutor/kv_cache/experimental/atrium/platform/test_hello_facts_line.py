"""The start-up line of what a hello says of its node (platform/topology.py ``hello_facts_line``): a TensorRT-LLM
rank (RankConfig.said_hello) and a host daemon log it once, from the hello they send: the fabric domain, host_fabric
when present, the NUMA node, the NIC rails with their GID index, and host_addrs when present."""
import os
import sys
import types

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.rankstate import RankConfig  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.platform.topology import hello_facts_line  # noqa: E402

RANK = {"t": "hello", "platform": {"fabric": "5f3c00ee:7", "host_fabric": False, "host_addrs": ["node1", "10.0.0.5"]},
        "arena": {"numa": 1, "size": 1 << 30}, "nic": {"devices": "mlx5_2:1", "gid": "3", "devices2": "mlx5_3:1"}}
HOSTD = {"t": "hello", "role": "host", "numa": 0, "platform": {"fabric": "node:node9"},
         "arena": {"numa": 0, "nic": [{"rail": 0, "devices": "mlx5_0:1", "gid": ""},
                                      {"rail": 1, "devices": "mlx5_1:1"}]}}


def test_a_ranks_and_a_host_daemons_hello_as_one_line():
    assert hello_facts_line(RANK) == ("fabric 5f3c00ee:7, host_fabric False, numa 1, nic mlx5_2:1 (gid 3), second "
                                      "rail mlx5_3:1, host_addrs node1,10.0.0.5")
    assert hello_facts_line(HOSTD) == "fabric node:node9, numa 0, nic rail 0 mlx5_0:1 (gid UCX), rail 1 mlx5_1:1"
    assert hello_facts_line({"t": "hello", "nic": None}) == "fabric unknown (no domain declared), numa -, nic none"


class _Log:
    def __init__(self):
        self.lines = []

    def info(self, m):
        self.lines.append(m)


def test_a_rank_logs_its_first_hello_once_and_sends_it_unchanged():
    log = _Log()
    cfg = RankConfig("ctx", "ctx-node1-gpu2-r2", "node1", 2, log=log)
    msg = dict(RANK)
    assert cfg.said_hello(msg) is msg and cfg.said_hello(dict(RANK, platform={})) is not None
    assert log.lines == [f"[atrium] ctx-node1-gpu2-r2: hello: {hello_facts_line(RANK)}"]
    assert RankConfig("gen", "g", "h", 0).said_hello(msg) is msg, "no logger (a rank built without the engine)"


def test_a_host_daemon_logs_its_first_hello_once(capfd):
    pytest.importorskip("msgpack")
    from conftest import FakeClock
    from fake_kvcm import FakeHostdAgent

    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.hostd import HostDaemon

    sent = []
    ch = types.SimpleNamespace(send=sent.append, poll=lambda timeout_s: [])
    agents = [(2, FakeHostdAgent("h", 2)), (3, FakeHostdAgent("h", 3))]
    agents[0][1].gid_desc = lambda: {"gid": "3"}  # (a NIXL agent's: mover/nic.py NicAgent.gid_desc)
    h = HostDaemon("h", "node7", 1, types.SimpleNamespace(base=0x1000, size=1 << 20, blob=None), agents, ch,
                   heartbeat_s=1.0, boot="b1", clock=FakeClock(), health=lambda: {"numa_free": 5, "rss": 6})
    h.hello()
    h.hello()
    said = [ln for ln in capfd.readouterr().out.splitlines() if "hello:" in ln]
    assert len(said) == 1 and said[0].endswith(f"[atrium-hostd] h: hello: {hello_facts_line(sent[0])}")
    assert "numa 1, nic rail 2 fake_rail2 (gid 3), rail 3 fake_rail3" in said[0]
    assert sent[0]["arena"]["nic"][0]["gid"] == "3" and "gid" not in sent[0]["arena"]["nic"][1]


def test_a_nic_agents_gid_index_in_its_hello():
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover.nic import NicAgent

    agent = types.SimpleNamespace(get_agent_metadata=lambda: b"m")
    made = NicAgent("t", "dev", make=lambda mod, name, env: agent, nixl=object(), gid_index="5")
    assert made.gid_desc() == {"gid": "5"}
    ucx = NicAgent("t", "dev", make=lambda mod, name, env: agent, nixl=object(), gid_index="")
    assert ucx.gid_desc() == {"gid": ""}, "an empty index: UCX chooses"


def test_every_rank_of_a_deployment_logs_its_first_hello_as_sent():
    pytest.importorskip("msgpack")
    from test_trtllm_flow import Deployment

    logs, hellos = {}, {}

    class Log:
        def __init__(self, name):
            self.lines = logs.setdefault(name, [])

        def __getattr__(self, level):
            return lambda m: self.lines.append((level, m))

    def setup(r):
        r.cfg.log = Log(r.cfg.name)
        send = r.ch.send
        r.ch.send = lambda m: (hellos.setdefault(r.cfg.name, m) if m.get("t") == "hello" else None, send(m))

    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, rank_setup=setup)
    for r in d.ranks.values():
        r.hello()  # (again: logged once)
    assert len(logs) == len(hellos) == 4
    for name, lines in logs.items():
        said = [m for lvl, m in lines if lvl == "info" and ": hello: " in m]
        assert said == [f"[atrium] {name}: hello: {hello_facts_line(hellos[name])}"], said

"""Deployment token: the directory refuses a hello whose token is not its own (a worker of another deployment that read
a shared or stale address file must not join its pool); the worker does not join and says no hello again. A worker
whose token differs from the address file's fails before it connects. No token anywhere: no check, as before."""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

pytest.importorskip("msgpack")
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.rank import AtriumRank, RankConfig  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.hostd import HostDaemon  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.client import TOKEN_ENV, env_token, resolve_service  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.main import main, write_address_file  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.service import AtriumService  # noqa: E402
from fake_kvcm import FakeBackend, FakeHostdAgent, FakeHostdArena, FakeKvcm  # noqa: E402
from test_trtllm_flow import REWIND, Deployment  # noqa: E402


def intruder(d, token, name="gen-other-0"):
    """A GPU worker of another deployment on this directory's channel hub."""
    kv = FakeKvcm(d.world, name, {1: 400, 0: 200})
    r = AtriumRank(FakeBackend(kv, REWIND, {1: 400, 0: 120}), d.hub.channel(name),
                   RankConfig("gen", name, "other", 0, log_s=1e9, token=token))
    r.hello()
    r.pump(0)
    return r


def test_a_matching_token_is_accepted():
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, hostd_nodes=1, token="dep-a")
    assert all(r.ready and r.refused is None for r in d.ranks.values())
    assert all(h.ready is not None and h.refused is None for h in d.hostds.values())
    assert d.svc.ready and d.svc.counters["hello_refused_token"] == 0
    assert all(r.wait_hello(0) is None for r in d.ranks.values())


@pytest.mark.parametrize("theirs", ["dep-b", None])
def test_a_worker_with_another_token_or_none_is_refused(theirs):
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, token="dep-a")
    parts = set(d.svc.parts)
    r = intruder(d, theirs)
    assert d.svc.counters["hello_refused_token"] == 1 and set(d.svc.parts) == parts, "it did not join"
    why = r.wait_hello(0)
    assert why is not None and repr(theirs) in why and "'dep-a'" in why, "the refusal names both tokens"
    assert r.refused == why and not r.ready and r._stop, "the worker stops: no pool thread, no hello again"
    n = d.svc.nmsg[P.HELLO]
    r.hello()
    assert d.svc.nmsg[P.HELLO] == n and r.counters["hello_refused"] == 1, "no hello again"
    d.pump()
    assert all(x.ready for x in d.ranks.values()), "the deployment's own workers go on"


def test_a_host_daemon_of_another_deployment_is_refused():
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, token="dep-a")
    h = HostDaemon("hostd-other-0", "other", 0, FakeHostdArena(d.world, "hostd-other-0", 8192),
                   [(0, FakeHostdAgent("hostd-other-0", 0))], d.hub.channel("hostd-other-0"), clock=d.hub.clock,
                   health=lambda: {"numa_free": 1 << 40, "rss": 1 << 30}, token="dep-b")
    h.hello()
    h.pump(0)
    assert h.refused is not None and "'dep-b'" in h.refused and h.counters["refused"] == 1
    assert "hostd-other-0" not in d.svc.parts
    h.hello()
    assert h.counters["hellos"] == 1, "no hello again"


def test_a_worker_with_a_token_is_refused_by_a_directory_without_one():
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2)
    r = intruder(d, "dep-b")
    assert r.refused is not None and "None" in r.refused and d.svc.counters["hello_refused_token"] == 1


def test_no_token_anywhere_is_todays_behaviour():
    d = Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, hostd_nodes=1)
    assert d.svc.token is None and all(r.ready for r in d.ranks.values())
    assert d.svc.counters["hello_refused_token"] == 0
    sent = []
    r = next(iter(d.ranks.values()))
    ch, r.ch = r.ch, type("Ch", (), {"send": staticmethod(sent.append)})()
    r.hello()
    r.ch = ch
    h = next(iter(d.hostds.values()))
    assert "token" not in sent[0] and "token" not in h.hello_msg(), "the hello is today's message"


def test_the_address_file_carries_the_token(tmp_path, monkeypatch):
    monkeypatch.delenv(TOKEN_ENV, raising=False)
    f = str(tmp_path / "atrium.addr")
    write_address_file(f, "10.0.0.1:8790")
    assert open(f).read() == "10.0.0.1:8790\n", "no token: today's file"
    assert resolve_service(f, 1) == ("tcp://10.0.0.1:8790", None)
    write_address_file(f, "10.0.0.1:8790", "dep-a")
    assert open(f).read().splitlines() == ["10.0.0.1:8790", "token=dep-a"]
    assert resolve_service(f, 1) == ("tcp://10.0.0.1:8790", "dep-a"), "a worker without its own takes the file's"
    assert resolve_service(f, 1, token="dep-a") == ("tcp://10.0.0.1:8790", "dep-a")
    with pytest.raises(ValueError, match="'dep-a'.*'dep-b'"):
        resolve_service(f, 1, token="dep-b")  # another deployment's address file: fails before connecting
    write_address_file(f, "10.0.0.1:8790")
    with pytest.raises(ValueError, match="None.*'dep-b'"):
        resolve_service(f, 1, token="dep-b")
    assert resolve_service("tcp://h:1", 1, token="dep-b") == ("tcp://h:1", "dep-b")
    monkeypatch.setenv(TOKEN_ENV, "dep-a")
    assert env_token() == "dep-a"
    monkeypatch.setenv(TOKEN_ENV, "auto")
    assert env_token() is None, "auto on a worker: the address file's"


def test_service_token_options(monkeypatch):
    monkeypatch.delenv(TOKEN_ENV, raising=False)
    with pytest.raises(SystemExit):
        main(["--expect", "1", "--token", "auto"])  # (workers could not learn it)
    with pytest.raises(SystemExit):
        main(["--expect", "1", "--token", "a b"])
    svc = AtriumService(1, token="")
    assert svc.token is None
    out = svc.handle("w", {"t": P.HELLO, "name": "w", "role": P.HOSTD, "host": "h", "numa": 0, "boot": "x",
                           "token": "dep-b", "arena": {"size": 1 << 20, "base": 0, "numa": 0, "nic": []}}, 0.0)
    assert [m["t"] for _, m in out] == [P.REFUSED]

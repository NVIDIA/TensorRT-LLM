"""The ranks' settings against the deployment profile (atrium/service/ranksettings.py): each TensorRT-LLM rank's hello
carries the atrium settings in effect in its process; a service started with --profile compares every rank of a role
with the profile's <role>.rank.* values, logs each difference once per role and variable when the directory is built,
and keeps them in its stats. Report only: the messages are those of a service without a profile."""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

pytest.importorskip("msgpack")
import tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.connector  # noqa: E402,F401  (the modules a rank's process has loaded: their readers)
import tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.platform.hostmem  # noqa: E402,F401
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import settings  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.ranksettings import RankSettings, same  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.service import AtriumService  # noqa: E402
from conftest import fake_time  # noqa: E402
from test_trtllm_flow import Deployment, toks  # noqa: E402

KEYF = "deployments/keys/k/profile.toml"
PROFILE = {"ctx": {"TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB": ("45,43", f"{KEYF}:6"),
                   "TRTLLM_ATRIUM_SWITCH_INTERVAL_US": ("200", f"{KEYF}:8"),
                   "TRTLLM_ATRIUM_CHECKSUM": ("0", "deployments/facets/engine/trtllm.toml:8")},
           "gen": {"TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB": ("80,88", f"{KEYF}:10")}}
DIFF = "rank settings differ from the profile: "
_HANDLE = AtriumService.handle


def test_two_values_agree_item_by_item():
    assert same("45,43", "45,43") and same("45,43", "45, 43.0") and same("1", "1.0") and same("nic", "nic")
    assert not same("45,43", "45") and not same("1", "true") and not same("0", None) and not same("0", "")


def test_each_difference_once_per_role_and_variable():
    rs = RankSettings(PROFILE, ["k"])
    env = {"TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB": ["48,46", "env"], "TRTLLM_ATRIUM_CHECKSUM": ["0", "default"]}
    for i in range(3):
        rs.hello(f"ctx-{i}", {"role": "ctx", "settings": dict(env)})
    rs.hello("gen-0", {"role": "gen", "settings": {"TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB": ["80, 88", "env"]}})
    rs.hello("gen-1", {"role": "gen"})  # (an older rank: no settings)
    rs.hello("host-0", {"role": P.HOSTD, "settings": {}})  # (a host daemon has no profile of its own)
    lines = rs.flush()
    assert lines[0] == ("rank settings against the profile (k; 3 ctx, 1 gen values): ranks compared 3 ctx, 1 gen; "
                        "2 role and variable pair(s) differ")
    assert "1 gen rank(s) said hello without their settings" in lines[1] and "gen-1" in lines[1]
    assert lines[2:] == [
        f"{DIFF}ctx TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB: profile 45,43 ({KEYF}:6); ranks: 48,46 (the environment) on 3 "
        f"of 3 ctx rank(s)",
        f"{DIFF}ctx TRTLLM_ATRIUM_SWITCH_INTERVAL_US: profile 200 ({KEYF}:8); ranks: unset (not set, read by no module "
        f"of the rank) on 3 of 3 ctx rank(s)"]
    assert rs.flush() == [], "once per role and variable"
    # a rank that comes later: a value already reported is counted, not logged again; a new difference is logged
    rs.hello("ctx-3", {"role": "ctx", "settings": dict(env, TRTLLM_ATRIUM_CHECKSUM=["1", "env"],
                                                        TRTLLM_ATRIUM_SWITCH_INTERVAL_US=["0", "default"])})
    assert rs.flush() == [f"{DIFF}ctx TRTLLM_ATRIUM_CHECKSUM: profile 0 (deployments/facets/engine/trtllm.toml:8); "
                          f"ranks: 1 (the environment) on 1 of 4 ctx rank(s)"]
    st = rs.stats()
    assert st["profile"] == ["k"] and st["ranks"] == {"ctx": 4, "gen": 1} and st["without"] == {"ctx": 0, "gen": 1}
    sw = next(m for m in st["mismatches"] if m["variable"] == "TRTLLM_ATRIUM_SWITCH_INTERVAL_US")
    assert sw["ranks"] == [{"value": None, "source": "absent", "n": 3}, {"value": "0", "source": "default", "n": 1}]
    assert sw["of"] == 4 and sw["profile"] == "200" and sw["profile_source"] == f"{KEYF}:8"


def test_a_profile_gives_each_role_its_values_in_the_ranks_form():
    ref = "trtllm/muse-spark-nvfp4/gb300-nvl72/dep4/dep16/test"
    rp = settings.rank_profile([ref])
    assert set(rp) == {"ctx", "gen"}
    v, src = rp["gen"]["TRTLLM_ATRIUM_GEN_LAND_GBPS"]
    assert v == "33,15" and src.startswith("deployments/facets/system/gb300-nvl72.toml:")
    assert "," in rp["ctx"]["TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB"][0], "a per-NUMA list as the rank parses it"
    assert settings.rank_profile(["workload=test"]) == {"ctx": {}, "gen": {}}
    later = settings.rank_profile([ref, "ctx=dwdp8"])  # (a later profile wins)
    assert later["ctx"]["TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB"] == rp["ctx"]["TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB"]


def test_the_services_command_line_compares_only_with_a_profile():
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.main import parser, service

    ref = "trtllm/muse-spark-nvfp4/gb300-nvl72/dep4/dep16/test"
    for argv, compared in ((["--expect", "2"], False), (["--expect", "2", "--profile", "workload=test"], True),
                           (["--expect", "2", "--profile", ref], True)):
        ap = parser()
        svc, _ = service(ap, ap.parse_args(argv), argv, None)
        assert (svc._rank_settings is not None) == compared, argv
    assert svc._rank_settings.expected == settings.rank_profile([ref]) and svc._rank_settings.profile == [ref]
    assert "rank_settings" in svc.stats()


def _deploy(monkeypatch, svc=None, clock=None):
    for k in [k for k in os.environ if k.startswith("TRTLLM_ATRIUM")]:
        monkeypatch.delenv(k)
    monkeypatch.setenv("TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB", "48,46")
    return Deployment(ctx_nodes=1, gen_nodes=1, per_node=2, svc=svc, clock=clock,
                      rank_setup=lambda r: setattr(r.cfg, "report_settings", True))


def test_the_ranks_report_and_the_service_compares_at_the_build(monkeypatch, capfd):
    d = _deploy(monkeypatch, svc={"rank_profile": PROFILE, "profile": ["k"]})
    said = [ln for ln in capfd.readouterr().out.splitlines() if "rank settings" in ln]
    assert said[0] == ("[atrium-svc] rank settings against the profile (k; 3 ctx, 1 gen values): ranks compared 2 "
                       "ctx, 2 gen; 3 role and variable pair(s) differ")
    assert said[1:] == [
        f"[atrium-svc] {DIFF}ctx TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB: profile 45,43 ({KEYF}:6); ranks: 48,46 (the "
        f"environment) on 2 of 2 ctx rank(s)",
        f"[atrium-svc] {DIFF}ctx TRTLLM_ATRIUM_SWITCH_INTERVAL_US: profile 200 ({KEYF}:8); ranks: 0 (the code's "
        f"default) on 2 of 2 ctx rank(s)",
        f"[atrium-svc] {DIFF}gen TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB: profile 80,88 ({KEYF}:10); ranks: 48,46 (the "
        f"environment) on 2 of 2 gen rank(s)"]
    st = d.svc.stats()["rank_settings"]
    assert st["ranks"] == {"ctx": 2, "gen": 2} and len(st["mismatches"]) == 3
    for r in d.ranks.values():  # (a rank says hello again: nothing new to say)
        r.hello()
    d.pump()
    assert "rank settings" not in capfd.readouterr().out


def test_without_a_profile_nothing_is_compared(monkeypatch, capfd):
    d = _deploy(monkeypatch)
    assert "rank_settings" not in d.svc.stats() and d.svc._rank_settings is None
    assert "rank settings" not in capfd.readouterr().out


def _messages(monkeypatch, svc):
    """Every message the service handles and sends over a short flow on a fake clock, its process ids masked."""
    log = []

    def norm(x):
        if isinstance(x, float):
            return "F"
        if isinstance(x, dict):
            return {k: "X" if k in ("boot", "export_boot", "c0") else norm(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [norm(v) for v in x]
        return x

    def recorded(self, name, msg, now):
        out = _HANDLE(self, name, msg, now)
        log.append(norm([name, msg, out]))
        return out

    with monkeypatch.context() as mp, fake_time() as clock:
        mp.setattr(AtriumService, "handle", recorded)
        d = _deploy(mp, svc=svc, clock=clock)
        conv = toks(3, 41)
        for turn in range(2):
            rc, g = d.ctx(turn % 2), d.gen(0)
            rid, ref, c, _ = d.ctx_request(rc, conv, expect_gen=True)
            grid, gc = d.handoff(rc, c, g, ref, conv)
            d.ctx_free(rc, rid, c)
            d.gen_end(g, grid, gc)
            clock.advance(1.0)
            d.hub.tick()
            d.pump()
            conv = conv + toks(10 + turn, 9)
    return log


def test_a_difference_changes_no_message(monkeypatch):
    plain = _messages(monkeypatch, None)
    compared = _messages(monkeypatch, {"rank_profile": PROFILE, "profile": ["k"]})
    assert any(m[1].get("t") == P.HELLO and "settings" in m[1] for m in compared)
    assert {P.ADMIT, P.PREFILL, P.CLAIM} <= {m[1].get("t") for m in plain}, "the flow ran its requests"
    assert plain == compared

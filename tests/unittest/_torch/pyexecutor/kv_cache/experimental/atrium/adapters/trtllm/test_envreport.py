"""The settings a TensorRT-LLM rank's hello reports (atrium/adapters/trtllm/envreport.py, RankConfig.report_settings):
every TRTLLM_ATRIUM_* variable a module loaded in the process reads, with the value in effect and where it came from
(the environment, the code's default), the set variables nothing loaded reads, and the engine's own switch."""
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(HERE))

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import envreport  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.rankstate import RankConfig  # noqa: E402

READS = {"TRTLLM_ATRIUM_A": {"m.one": "4", "m.two": "4"},
         "TRTLLM_ATRIUM_B": {"m.one": "0", "m.two": "1"},  # (two readers loaded, two defaults: none is known)
         "TRTLLM_ATRIUM_C": {"m.two": None},
         "TRTLLM_ATRIUM_D": {"m.other": "9"},  # (a reader this process did not load)
         "ATRIUM_SGL_E": {"m.one": "2"}}  # (another adapter's prefix: not a TensorRT-LLM rank's)


def test_each_variable_with_its_value_and_source():
    env = {"TRTLLM_ATRIUM_A": "7", "TRTLLM_ATRIUM_D": "3", "TRTLLM_ATRIUM_TYPO": "1", "TRTLLM_ATRIUM": "1",
           "ATRIUM_SGL_E": "5", "PATH": "/bin"}
    got = envreport.snapshot(env, modules={"m.one", "m.two"}, reads=READS)
    assert got == {"TRTLLM_ATRIUM_A": ["7", "env"], "TRTLLM_ATRIUM_B": [None, "default"],
                   "TRTLLM_ATRIUM_C": [None, "default"], "TRTLLM_ATRIUM": ["1", "env"],
                   "TRTLLM_ATRIUM_D": ["3", "unread"], "TRTLLM_ATRIUM_TYPO": ["1", "unread"]}
    one = envreport.snapshot({}, modules={"m.one"}, reads=READS)
    assert one == {"TRTLLM_ATRIUM_A": ["4", "default"], "TRTLLM_ATRIUM_B": ["0", "default"]}, \
        "only the loaded readers' defaults count"
    assert envreport.snapshot({"TRTLLM_KV_HOOKS": "atrium"}, modules=(), reads=READS) == {
        "TRTLLM_ATRIUM": ["1", "engine"]}, "the engine loaded atrium by its other name"
    assert envreport.snapshot({"TRTLLM_ATRIUM_A": "7"}, modules=(), reads={}) == {"TRTLLM_ATRIUM_A": ["7", "unread"]}


def test_without_the_manifest_every_set_variable_is_reported_as_set(tmp_path):
    assert envreport.env_reads(str(tmp_path / "none.json")) is None
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    assert envreport.env_reads(str(bad)) is None
    got = envreport.snapshot({"TRTLLM_ATRIUM_A": "7", "TRTLLM_ATRIUM_TYPO": "1"}, modules={"m.one"},
                             reads=envreport.env_reads(str(bad)))
    assert got == {"TRTLLM_ATRIUM_A": ["7", "env"], "TRTLLM_ATRIUM_TYPO": ["1", "env"]}, \
        "no readers known: nothing is a default, nothing is unread"


def test_the_shipped_manifest_gives_the_codes_defaults():
    import tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.connector  # noqa: F401  (the modules a rank's process has loaded)
    import tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.platform.hostmem  # noqa: F401

    reads = envreport.env_reads()
    assert reads is not None, "atrium/manifest.json ships env_reads (python3 -m tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.manifest --write)"
    got = envreport.snapshot({"TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB": "48,46"})
    assert got["TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB"] == ["48,46", "env"]
    assert got["TRTLLM_ATRIUM_SWITCH_INTERVAL_US"] == ["0", "default"]
    assert got["TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB_WORKER"] == ["", "default"], "(unset: the reserve's own value)"
    assert all(v[1] == "default" for k, v in got.items() if k != "TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB")
    hostd = envreport.snapshot({}, modules={m for m in sys.modules if not m.startswith("tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.hostd")})
    assert "TRTLLM_ATRIUM_HOSTD_DROP_CACHE" not in hostd, "a host daemon's variable is not a rank's"


def test_the_hello_reports_them_only_when_the_connector_asks():
    cfg = RankConfig("ctx", "ctx-a-0", "a", 0)
    assert cfg.hello_settings() == {}, "a rank built without the engine (the replay's) sends no settings"
    cfg = RankConfig("ctx", "ctx-a-0", "a", 0, report_settings=True)
    first = cfg.hello_settings()
    assert set(first) == {"settings"} and isinstance(first["settings"], dict)
    assert cfg.hello_settings()["settings"] is first["settings"], "taken once: a re-hello reports what the first did"


def test_a_snapshot_that_fails_leaves_the_hello_whole(monkeypatch):
    logged = []
    cfg = RankConfig("ctx", "ctx-a-0", "a", 0, report_settings=True,
                     log=type("L", (), {"warning": lambda self, m: logged.append(m)})())

    def broken(*a, **k):
        raise TypeError("a manifest of another shape")

    monkeypatch.setattr(envreport, "snapshot", broken)
    assert cfg.hello_settings() == {} and cfg.hello_settings() == {}
    assert len(logged) == 1 and "no settings in the hello" in logged[0]

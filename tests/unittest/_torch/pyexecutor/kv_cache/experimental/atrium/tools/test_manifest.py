"""The capability manifest (atrium/manifest.py, atrium/manifest.json): what this tree supports, as data external
tooling reads instead of searching the source. It is regenerated from the code, so it can never lag it."""
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(HERE))

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium import manifest  # noqa: E402
from vendored import LAUNCHER_PATH  # noqa: E402


def test_the_manifest_is_what_this_tree_generates():
    with open(manifest.PATH) as f:
        assert f.read() == manifest.text(), "stale: python3 -m tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.manifest --write"


def test_it_answers_what_launchers_and_readouts_ask():
    m = json.load(open(manifest.PATH))
    env = set(m["env"])
    for name in ("ATRIUM_DEPLOY_TOKEN", "TRTLLM_ATRIUM_STAGE_GIB", "TRTLLM_ATRIUM_HOST_UNBOOST_GROW",
                 "TRTLLM_ATRIUM_HOST_UNBOOST_AT_END", "TRTLLM_ATRIUM_HOST_UNBOOST_LATE", "TRTLLM_ATRIUM_OWN_STREAMS",
                 "TRTLLM_ATRIUM_LAND_STREAM_PRIORITY", "TRTLLM_ATRIUM_LAND_RESERVE"):
        assert name in env, name
    assert {"TRTLLM_ATRIUM_LAND_STREAM_PRIORITY", "TRTLLM_ATRIUM_LAND_RESERVE"} <= {s["name"] for s in m["switches"]}
    assert "ctx_pool_room" in m["service"]["policy"] and "--profile" in m["service"]["flags"]
    assert m["profiles"]["loader"] and m["profiles"]["workload_priors_in_profile"]
    assert m["service"]["policy"]["hot_window_s"] is None
    assert m["metrics"]["schema"] >= 4 and "land_start" in m["metrics"]["stages"]


def test_the_module_imports_no_engine():
    import subprocess

    code = ("import sys; sys.path.insert(0, %r); import atrium.manifest as m; m.build(); "
            "print(sorted(x for x in sys.modules if x.split('.')[0] in ('torch', 'tensorrt_llm', 'zmq')))")
    out = subprocess.run([sys.executable, "-c", code % LAUNCHER_PATH], capture_output=True, text=True,
                         check=True).stdout.strip()
    assert out == "[]", out


def test_it_names_each_variables_readers_and_their_defaults():
    """env_reads: the modules that read a variable and the default each read gives, in every form the source uses
    (what a TensorRT-LLM rank's hello reports as the code's default: adapters/trtllm/envreport.py)."""
    r = manifest.env_reads()  # (the code's; the shipped file equals it: the first test)
    hm = "atrium.platform.hostmem"
    assert r["TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB"] == {hm: "24"}  # (os.environ.get(var, "24"), var a local name)
    assert r["TRTLLM_ATRIUM_HOST_NUMA_RESERVE_GIB_WORKER"] == {hm: ""}  # (var + "_WORKER", then environ[var])
    assert r["TRTLLM_ATRIUM_SWITCH_INTERVAL_US"] == {"atrium.adapters.trtllm.connector": "0"}
    assert r["TRTLLM_ATRIUM_LAND_BALANCE"]["atrium.adapters.trtllm.caps"] == "0"  # (caps._flag(NAME))
    assert r["TRTLLM_ATRIUM_LAND_BALANCE"]["atrium.adapters.trtllm.landadmit"] == "0"  # (a local on(NAME))
    assert r["TRTLLM_ATRIUM_NIC_CONNECT_TIMEOUT_S"]["atrium.mover.nic"] == "0"  # (an imported constant's name)
    assert r["ATRIUM_SGL_SWITCH_INTERVAL_US"] == {"atrium.adapters.sglang.settings": "0"}  # (a registry row)
    assert r["TRTLLM_ATRIUM_HOSTD_DROP_CACHE"] == {"atrium.hostd.arena": "0"}
    assert set(r) <= set(json.load(open(manifest.PATH))["env"])
    # every variable the TensorRT-LLM adapter's code reads has its readers named (the engine's own switch excepted)
    env = json.load(open(manifest.PATH))["env"]
    missing = sorted(v for v in env if v.startswith("TRTLLM_ATRIUM_") and v not in r)
    assert not missing, f"read in a form env_reads does not know: {missing}"

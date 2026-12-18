import atexit
import contextlib
import importlib
import os
import shutil
import sys
import tempfile
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# the shared fakes and harnesses at the top of tests/ (fake_kvcm, tp_harness, priors, the flow harness
# test_trtllm_flow) are imported by name from every layer's directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.config import CTX, GEN, GPU, HOST, NONE, Location, LifeCycle, CoreConfig  # noqa: E402
from vendored import LAUNCHER_PATH  # noqa: E402

# the deployments folder the profiles' tests read: the package's (facets and rules) with the tests' own workload and
# keys (deployments/ beside these tests) over it, copied into one folder for the session
if "ATRIUM_DEPLOYMENTS" not in os.environ:
    _merged = tempfile.mkdtemp(prefix="atrium-deployments-")
    atexit.register(shutil.rmtree, _merged, True)
    for _src in (os.path.join(LAUNCHER_PATH, "deployments"),
                 os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "deployments")):
        shutil.copytree(_src, os.path.join(_merged, "deployments"), dirs_exist_ok=True)
    os.environ["ATRIUM_DEPLOYMENTS"] = os.path.join(_merged, "deployments")

MiB = 2 ** 20


@pytest.fixture
def metrics_reset(monkeypatch):
    """Metrics off and no process recorder when a test starts; whatever the test starts is stopped after it (every
    test in tests/metrics/ uses it: their ``pytestmark``)."""
    import tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.metrics as M

    monkeypatch.delenv("ATRIUM_METRICS", raising=False)
    monkeypatch.delenv("ATRIUM_METRICS_DIR", raising=False)
    M.stop()
    M._auto_checked = False
    yield
    M.stop()
    M._auto_checked = False


def small_cfg(rewind_tokens=128, policy="value", gen_finish="spill", tpb=64):
    """Tiny model: FA 1 MiB per block, one windowed lifecycle (window 256 tokens) 1 MiB per block."""
    cfg = CoreConfig(tokens_per_block=tpb, lifecycles=(LifeCycle("fa", None, MiB), LifeCycle("swa", 256, MiB)),
                     rewind_tokens=rewind_tokens)
    cfg.policy.kind = policy
    cfg.policy.gen_finish = gen_finish
    cfg.policy.reuse_min_samples = 20
    return cfg


def small_locs(ctx_mib=200, gen_mib=200, host_mib=400, nctx=2, ngen=2):
    """Nodes 0..nctx-1: one ctx GPU each; nodes nctx..: one gen GPU each; one host per node."""
    locs = []
    for i in range(nctx):
        locs.append(Location(GPU, i, 0, CTX, ctx_mib * MiB))
    for i in range(ngen):
        locs.append(Location(GPU, nctx + i, 0, GEN, gen_mib * MiB))
    for i in range(nctx + ngen):
        locs.append(Location(HOST, i, None, NONE, host_mib * MiB))
    return locs


class CountingKeys:
    """Key sequence that counts element accesses (to verify O(log n) lookups)."""

    def __init__(self, keys):
        self.k = list(keys)
        self.n_get = 0

    def __len__(self):
        return len(self.k)

    def __getitem__(self, i):
        if isinstance(i, slice):
            r = self.k[i]
            self.n_get += len(r)
            return r
        self.n_get += 1
        return self.k[i]


class FakeClock:
    """A monotonic clock that moves only when a test advances it (``advance``): what the rank agents read for their
    FREE reports, the landing queue's ageing, the sweep, the hold-and-wait breaker and the service's ``now`` (through
    ``Deployment(clock=...)``). A scenario on it does not depend on how loaded the machine is."""

    def __init__(self, t0: float = 1000.0):
        self.t = float(t0)

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += float(seconds)


class _ClockedTime:
    """The ``time`` module with ``monotonic`` from a FakeClock (perf_counter and the rest stay real)."""

    def __init__(self, clock: FakeClock):
        self.monotonic = clock

    def __getattr__(self, name):
        return getattr(time, name)


#: the rank agents' modules whose clock a FakeClock replaces (rank.py and its mixins, and the helpers that read it)
CLOCKED = tuple("tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm." + m for m in (
    "rank", "executor", "staging", "ctxdemand", "landing", "takeover", "holds", "orders", "readpressure",
    "localreclaim", "failover"))


@pytest.fixture
def fake_clock(monkeypatch):
    """A FakeClock the trtllm rank agents read instead of time.monotonic (undone after the test)."""
    clock = FakeClock()
    for mod in CLOCKED:
        monkeypatch.setattr(importlib.import_module(mod), "time", _ClockedTime(clock))
    return clock


@contextlib.contextmanager
def fake_time():
    """fake_clock without pytest, for a scenario the message replay runs (it calls test functions without fixtures):
    ``with fake_time() as clock: ...``."""
    clock = FakeClock()
    mods = [importlib.import_module(m) for m in CLOCKED]
    saved = [m.time for m in mods]
    for m in mods:
        m.time = _ClockedTime(clock)
    try:
        yield clock
    finally:
        for m, t in zip(mods, saved):
            m.time = t


#: the slow tier: determinism checks that start subprocesses (and, in Atrium's own tree, the simulator on its
#: inputs)
SLOW = ("tests/sim/", "tests/core/test_deterministic_order.py")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: the slow tier")
    # no git variable of the caller reaches a test: under `git rebase --exec` or a git hook, GIT_DIR names the
    # caller's repository, and a test's git commands in a scratch directory would act on it instead
    for k in [k for k in os.environ if k.startswith("GIT_")]:
        del os.environ[k]


#: timing bounds measured in a bare interpreter: with torch and TensorRT-LLM loaded the ratio can cross them
BARE_TIMING = ("core/test_directory_cost.py::test_turn_cost_independent_of_prefix_length",)


#: tests of Atrium's that need what TensorRT-LLM does not vendor: the simulator, the SGLang adapter, the doctor, or
#: Atrium's repository layout (scripts/, the replay tool's trees)
NOT_VENDORED = {
    "metrics/test_recorder.py::test_member_idle_counters_register_outside_the_shared_schema": "adapters.sglang",
    "metrics/test_stamps.py::test_the_simulator_stamps_the_same_order_on_its_clock": "sim",
    "platform/test_host_name.py::test_doctor_normalizes_hosts_from_sampler_file_names": "doctor",
    "platform/test_host_name.py::test_every_participant_reports_the_platform_host_name[_sglang]": "adapters.sglang",
    "platform/test_host_name.py::test_export_and_doctor_use_the_same_host_name": "adapters.sglang, doctor",
    "profiles/test_profile_load.py::test_the_simulators_profile_keys": "sim",
    "profiles/test_profiles.py::test_the_references_name_the_workloads_priors": "sim",
    "profiles/test_profiles.py::test_the_reference_baseline_is_the_gates_identity": "scripts/gate.sh",
    "profiles/test_set_values.py::test_an_unset_field_takes_its_declared_type": "sim",
    "profiles/test_set_values.py::test_the_simulators_key_gives_numbers_the_fork_statistics_use": "sim",
    "profiles/test_workload_priors.py::test_the_simulator_refuses_without_them_and_takes_them_from_the_profile": "sim",
    "replay/test_replay_tool.py::test_a_scenario_replays_to_the_same_messages": "Atrium repository trees (replay)",
    "replay/test_replay_tool.py::test_another_module_replays_through_the_same_runner": "Atrium repository trees (replay)",
    "replay/test_replay_tool.py::test_every_set_names_modules_of_this_tree_and_scenarios_in_them":
        "Atrium repository trees (replay)",
    "tools/test_manifest.py::test_it_names_each_variables_readers_and_their_defaults": "adapters.sglang",
}


def pytest_ignore_collect(collection_path, config):
    # TensorRT-LLM's CPU stages (-m cpu_only) collect only files whose text marks them cpu_only (tests/unittest/
    # conftest.py); every test here runs without a GPU, so this tree's files are collected there and marked below
    here = os.path.dirname(os.path.abspath(__file__))
    path = str(collection_path)
    if path.startswith(here + os.sep) and path.endswith(".py") and os.path.basename(path).startswith("test_"):
        return False
    return None


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    here = os.path.dirname(os.path.abspath(__file__))
    for item in items:
        if not str(item.path).startswith(here + os.sep):
            continue
        item.add_marker(pytest.mark.cpu_only)
        if item.nodeid.startswith(SLOW):
            item.add_marker(pytest.mark.slow)
        rel = os.path.relpath(str(item.path), here) + "::" + item.name
        why = NOT_VENDORED.get(rel) or NOT_VENDORED.get(rel.split("[")[0])
        if why:
            item.add_marker(pytest.mark.skip(reason=f"not vendored in TensorRT-LLM: {why}"))
        if rel in BARE_TIMING and ("torch" in sys.modules or "tensorrt_llm" in sys.modules):
            item.add_marker(pytest.mark.xfail(reason="timing bound assumes a bare interpreter", strict=False))

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for persistent per-kernel AutoTuner timing reuse."""

import importlib.util
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
import torch

from tensorrt_llm._torch.autotuner import (
    AutoTuner,
    DistributedTuningStrategy,
    DynamicTensorSpec,
    OptimizationProfile,
    TunableRunner,
    TuningConfig,
    autotune,
)
from tensorrt_llm._torch.autotuner_timing_cache import (
    AutoTunerTimingCache,
    _clear_hash_caches,
    default_kernel_hash,
)


class _DummyRunner(TunableRunner):
    """Test runner with controllable tactic list, kernel hashes, and timings."""

    def __init__(
        self,
        tactics: List[Any],
        timings_ms: Dict[Any, float],
        kernel_hashes: Optional[Dict[Any, str]] = None,
        names: Optional[Dict[Any, str]] = None,
        key: Any = ("default",),
    ):
        self._tactics = list(tactics)
        self._timings_ms = dict(timings_ms)
        self._kernel_hashes = dict(kernel_hashes or {})
        self._names = dict(names or {})
        self._key = key
        self.profiled_tactics: List[Any] = []
        self.forward_calls: List[Any] = []

    def unique_id(self):
        return self._key

    def tactic_name(self, tactic: Any) -> Optional[str]:
        return self._names.get(tactic)

    def get_kernel_hash(self, tactic: Any, profile: OptimizationProfile) -> Optional[str]:
        if tactic in self._kernel_hashes:
            return self._kernel_hashes[tactic]
        return f"hash-{tactic}"

    def get_valid_tactics(
        self, inputs: List[torch.Tensor], profile: OptimizationProfile, **kwargs
    ) -> List[Any]:
        return list(self._tactics)

    def forward(self, inputs: List[torch.Tensor], tactic: Any = -1, **kwargs) -> torch.Tensor:
        self.forward_calls.append(tactic)
        return inputs[0]


class _CollectiveRunner(_DummyRunner):
    supports_timing_cache = False


def _install_mock_profiler(tuner: AutoTuner):
    """Replace _profile_single_kernel with a deterministic stub using runner._timings_ms."""

    def _fake_profile(runner, inputs, tactic, tuning_config, **kwargs):
        runner.profiled_tactics.append(tactic)
        return float(runner._timings_ms[tactic])

    tuner._profile_single_kernel = _fake_profile


def _make_tuner(tmp_path: Path) -> AutoTuner:
    tuner = AutoTuner()
    tuner.set_timing_cache_dir(tmp_path)
    _install_mock_profiler(tuner)
    return tuner


def test_timing_cache_round_trip_and_newest_wins(tmp_path: Path):
    cache = AutoTunerTimingCache(tmp_path)
    unit = "a" * 32
    cache.flush_entries(
        [
            (unit, "op::gemm", "GemmRunner", "tac0", "khash-v1", 1.50, 1000),
            (unit, "op::gemm", "GemmRunner", "tac1", "khash-v1", 0.80, 1000),
        ]
    )

    reloaded = AutoTunerTimingCache(tmp_path)
    assert reloaded.lookup(unit, "tac0", "khash-v1") == pytest.approx(1.50)
    assert reloaded.lookup(unit, "tac1", "khash-v1") == pytest.approx(0.80)
    # Different kernel hash must miss.
    assert reloaded.lookup(unit, "tac0", "khash-v2") is None

    # Newer measurement overwrites older measurement for the same kernel.
    reloaded.flush_entries(
        [
            (unit, "op::gemm", "GemmRunner", "tac0", "khash-v1", 0.45, 2000),
        ]
    )
    # Older timestamp must NOT clobber newer measurement.
    reloaded.flush_entries(
        [
            (unit, "op::gemm", "GemmRunner", "tac0", "khash-v1", 9.99, 1500),
        ]
    )

    final = AutoTunerTimingCache(tmp_path)
    assert final.lookup(unit, "tac0", "khash-v1") == pytest.approx(0.45)
    assert final.lookup(unit, "tac1", "khash-v1") == pytest.approx(0.80)


def test_timing_cache_corrupt_file_is_ignored(tmp_path: Path):
    unit = "b" * 32
    path = tmp_path / unit[:2] / f"{unit}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not-valid-json")

    cache = AutoTunerTimingCache(tmp_path)
    assert cache.lookup(unit, "tac0", "khash") is None

    # Writing a fresh entry cleanly replaces the corrupt file.
    cache.flush_entries(
        [
            (unit, "op::gemm", "GemmRunner", "tac0", "khash", 0.5, 5000),
        ]
    )
    assert AutoTunerTimingCache(tmp_path).lookup(unit, "tac0", "khash") == pytest.approx(0.5)


def test_per_kernel_timing_reuse_skips_profiling_and_picks_argmin(tmp_path: Path):
    x = torch.zeros((16, 32), dtype=torch.float16)
    cfg = TuningConfig()

    # Cold run: profiles all 3 tactics and persists per-kernel timings (not winners).
    tuner1 = _make_tuner(tmp_path)
    r1 = _DummyRunner([0, 1, 2], {0: 2.0, 1: 0.4, 2: 1.1})
    tuner1.is_tuning_mode = True
    chosen1, tac1 = tuner1.choose_one("test::gemm", [r1], cfg, [x])
    assert chosen1 is r1
    assert tac1 == 1
    assert r1.profiled_tactics == [0, 1, 2]
    assert tuner1.stats.timing_cache_hits == 0
    assert tuner1.stats.timing_cache_misses == 3

    # Warm run on a fresh AutoTuner (empty profiling_cache): 0 tactics profiled,
    # argmin computed from cached per-kernel timings.
    tuner2 = _make_tuner(tmp_path)
    r2 = _DummyRunner([0, 1, 2], {0: 99.0, 1: 99.0, 2: 99.0})
    tuner2.is_tuning_mode = True
    chosen2, tac2 = tuner2.choose_one("test::gemm", [r2], cfg, [x])
    assert chosen2 is r2
    assert tac2 == 1
    assert r2.profiled_tactics == []
    assert tuner2.stats.timing_cache_hits == 3
    assert tuner2.stats.timing_cache_misses == 0


def test_kernel_hash_change_reprofiles_only_modified_kernel_and_overwrites(tmp_path: Path):
    x = torch.zeros((16, 32), dtype=torch.float16)
    cfg = TuningConfig()

    # Run 1: tactic 1 is fastest (0.5 ms), tactic 2 is slow (1.5 ms).
    tuner1 = _make_tuner(tmp_path)
    r1 = _DummyRunner(
        [0, 1, 2],
        {0: 2.0, 1: 0.5, 2: 1.5},
        kernel_hashes={0: "h0-v1", 1: "h1-v1", 2: "h2-v1"},
    )
    tuner1.is_tuning_mode = True
    _, tac1 = tuner1.choose_one("test::gemm", [r1], cfg, [x])
    assert tac1 == 1

    # Run 2: tactic 2's kernel implementation changed (h2-v2) and is now 0.2 ms.
    # Tactics 0 and 1 are unchanged and MUST reuse cached timings.
    tuner2 = _make_tuner(tmp_path)
    r2 = _DummyRunner(
        [0, 1, 2],
        {0: 99.0, 1: 99.0, 2: 0.2},
        kernel_hashes={0: "h0-v1", 1: "h1-v1", 2: "h2-v2"},
    )
    tuner2.is_tuning_mode = True
    _, tac2 = tuner2.choose_one("test::gemm", [r2], cfg, [x])
    assert tac2 == 2
    assert r2.profiled_tactics == [2]
    assert tuner2.stats.timing_cache_hits == 2
    assert tuner2.stats.timing_cache_misses == 1

    # Run 3: all 3 tactics now hit with the updated hash h2-v2 and pick tactic 2.
    tuner3 = _make_tuner(tmp_path)
    r3 = _DummyRunner(
        [0, 1, 2],
        {0: 99.0, 1: 99.0, 2: 99.0},
        kernel_hashes={0: "h0-v1", 1: "h1-v1", 2: "h2-v2"},
    )
    tuner3.is_tuning_mode = True
    _, tac3 = tuner3.choose_one("test::gemm", [r3], cfg, [x])
    assert tac3 == 2
    assert r3.profiled_tactics == []
    assert tuner3.stats.timing_cache_hits == 3


def test_tactic_space_addition_and_removal(tmp_path: Path):
    x = torch.zeros((16, 32), dtype=torch.float16)
    cfg = TuningConfig()

    # Run 1: tactics [0, 1].
    tuner1 = _make_tuner(tmp_path)
    r1 = _DummyRunner([0, 1], {0: 2.0, 1: 0.6})
    tuner1.is_tuning_mode = True
    _, tac1 = tuner1.choose_one("test::moe", [r1], cfg, [x])
    assert tac1 == 1

    # Run 2: add tactic 2 (faster at 0.3 ms); only tactic 2 is profiled.
    tuner2 = _make_tuner(tmp_path)
    r2 = _DummyRunner([0, 1, 2], {0: 99.0, 1: 99.0, 2: 0.3})
    tuner2.is_tuning_mode = True
    _, tac2 = tuner2.choose_one("test::moe", [r2], cfg, [x])
    assert tac2 == 2
    assert r2.profiled_tactics == [2]

    # Run 3: remove tactic 2 from get_valid_tactics(); argmin falls back to tactic 1
    # with zero live profiling.
    tuner3 = _make_tuner(tmp_path)
    r3 = _DummyRunner([0, 1], {0: 99.0, 1: 99.0})
    tuner3.is_tuning_mode = True
    _, tac3 = tuner3.choose_one("test::moe", [r3], cfg, [x])
    assert tac3 == 1
    assert r3.profiled_tactics == []


def test_collective_and_excluded_ops_never_use_timing_cache(tmp_path: Path):
    x = torch.zeros((16, 32), dtype=torch.float16)

    # 1. Runner with supports_timing_cache = False (e.g. AllReduceRunner).
    tuner1 = _make_tuner(tmp_path)
    c1 = _CollectiveRunner([0, 1], {0: 1.0, 1: 0.5})
    tuner1.is_tuning_mode = True
    _, tac = tuner1.choose_one("test::allreduce", [c1], TuningConfig(), [x])
    assert tac == 1
    assert c1.profiled_tactics == [0, 1]
    assert list(tmp_path.rglob("*.json")) == []

    # 2. DistributedTuningStrategy.MERGE (topology-dependent collective strategy).
    tuner2 = _make_tuner(tmp_path)
    r_merge = _DummyRunner([0, 1], {0: 1.0, 1: 0.5})
    tuner2.is_tuning_mode = True
    _, tac = tuner2.choose_one(
        "test::collective",
        [r_merge],
        TuningConfig(distributed_tuning_strategy=DistributedTuningStrategy.MERGE),
        [x],
    )
    assert tac == 1
    assert r_merge.profiled_tactics == [0, 1]
    assert list(tmp_path.rglob("*.json")) == []

    # 3. TuningConfig(exclude_from_cache=True).
    tuner3 = _make_tuner(tmp_path)
    r_excl = _DummyRunner([0, 1], {0: 1.0, 1: 0.5})
    tuner3.is_tuning_mode = True
    _, tac = tuner3.choose_one("test::excl", [r_excl], TuningConfig(exclude_from_cache=True), [x])
    assert tac == 1
    assert r_excl.profiled_tactics == [0, 1]
    assert list(tmp_path.rglob("*.json")) == []


def test_real_collective_runners_opt_out_of_timing_cache():
    from tensorrt_llm._torch.custom_ops.torch_custom_ops import (
        AllReduceRunner,
        Fp4GemmAllreduceRunner,
    )

    assert AllReduceRunner.supports_timing_cache is False
    assert Fp4GemmAllreduceRunner.supports_timing_cache is False


def test_default_kernel_hash_tracks_runner_source_file_changes(tmp_path: Path):
    src = tmp_path / "dyn_runner.py"
    src.write_text(
        "from tensorrt_llm._torch.autotuner import TunableRunner\n"
        "class DynRunner(TunableRunner):\n"
        "    def get_valid_tactics(self, inputs, profile, **kwargs): return [0]\n"
        "    def forward(self, inputs, tactic=-1, **kwargs): return inputs[0]\n"
    )
    spec1 = importlib.util.spec_from_file_location("dyn_runner_v1", src)
    mod1 = importlib.util.module_from_spec(spec1)
    sys.modules["dyn_runner_v1"] = mod1
    spec1.loader.exec_module(mod1)
    profile = OptimizationProfile(shapes=[])
    h1 = default_kernel_hash(mod1.DynRunner(), 0, profile)
    assert h1 is not None

    # Edit the runner source file and reload -> hash MUST change.
    _clear_hash_caches()
    src.write_text(
        "from tensorrt_llm._torch.autotuner import TunableRunner\n"
        "class DynRunner(TunableRunner):\n"
        "    # modified kernel launch\n"
        "    def get_valid_tactics(self, inputs, profile, **kwargs): return [0]\n"
        "    def forward(self, inputs, tactic=-1, **kwargs): return inputs[0]\n"
    )
    spec2 = importlib.util.spec_from_file_location("dyn_runner_v2", src)
    mod2 = importlib.util.module_from_spec(spec2)
    sys.modules["dyn_runner_v2"] = mod2
    spec2.loader.exec_module(mod2)
    h2 = default_kernel_hash(mod2.DynRunner(), 0, profile)
    sys.modules.pop("dyn_runner_v1", None)
    sys.modules.pop("dyn_runner_v2", None)
    assert h2 is not None
    assert h2 != h1


def test_timing_cache_env_and_disable_switch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    x = torch.zeros((8, 16), dtype=torch.float16)
    cfg = TuningConfig()
    monkeypatch.setenv("TRTLLM_AUTOTUNER_TIMING_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("TRTLLM_DISABLE_AUTOTUNER_TIMING_CACHE", raising=False)

    tuner1 = AutoTuner()
    _install_mock_profiler(tuner1)
    r1 = _DummyRunner([0, 1], {0: 1.0, 1: 0.4})
    tuner1.is_tuning_mode = True
    tuner1.choose_one("test::env", [r1], cfg, [x])
    assert len(list(tmp_path.rglob("*.json"))) == 1

    # Kill switch disables timing cache even when dir env var is set.
    monkeypatch.setenv("TRTLLM_DISABLE_AUTOTUNER_TIMING_CACHE", "1")
    tuner2 = AutoTuner()
    _install_mock_profiler(tuner2)
    r2 = _DummyRunner([0, 1], {0: 0.2, 1: 0.8})
    tuner2.is_tuning_mode = True
    _, tac2 = tuner2.choose_one("test::env", [r2], cfg, [x])
    assert tuner2.timing_cache is None
    assert tac2 == 0
    assert r2.profiled_tactics == [0, 1]


def test_timing_context_separates_l2_flush_and_cuda_graph_settings(tmp_path: Path):
    x = torch.zeros((16, 32), dtype=torch.float16)
    tuner1 = _make_tuner(tmp_path)
    r1 = _DummyRunner([0, 1], {0: 1.0, 1: 0.5})
    tuner1.is_tuning_mode = True
    tuner1.choose_one("test::ctx", [r1], TuningConfig(use_cold_l2_cache=False), [x])

    # Different timing mode (use_cold_l2_cache=True) must NOT reuse warm-L2 timings.
    tuner2 = _make_tuner(tmp_path)
    r2 = _DummyRunner([0, 1], {0: 0.3, 1: 0.9})
    tuner2.is_tuning_mode = True
    _, tac2 = tuner2.choose_one("test::ctx", [r2], TuningConfig(use_cold_l2_cache=True), [x])
    assert tac2 == 0
    assert r2.profiled_tactics == [0, 1]


def test_parallel_sync_gathers_timings_across_ranks(tmp_path: Path):
    """Under PARALLEL, each rank profiles a disjoint subset; _sync_parallel_timings
    merges them so every node writes the full timing set."""
    dir0 = tmp_path / "node0"
    dir1 = tmp_path / "node1"

    class _FakeDist:
        def __init__(self, rank, world, shared_box):
            self.tp_rank = rank
            self.cp_rank = 0
            self.tp_size = world
            self.cp_size = 1
            self.mapping = type("M", (), {"tp_size": world, "cp_size": 1})()
            self._box = shared_box

        def tp_cp_allgather(self, obj):
            self._box[self.tp_rank] = obj
            return [self._box[r] for r in sorted(self._box)]

    # Simulate rank 0 having timing for tactic 0 and rank 1 having timing for tactic 1.
    unit = "c" * 32
    from tensorrt_llm.mapping import Mapping

    t0 = _make_tuner(dir0)
    t1 = _make_tuner(dir1)
    box: Dict[int, Any] = {
        0: [(unit, "test::par", "_DummyRunner", "0", "h0", 1.2, 1000)],
        1: [(unit, "test::par", "_DummyRunner", "1", "h1", 0.4, 1001)],
    }
    t0.mapping = Mapping(world_size=2, rank=0, tp_size=2)
    t1.mapping = Mapping(world_size=2, rank=1, tp_size=2)
    t0._dist = _FakeDist(0, 2, box)
    t1._dist = _FakeDist(1, 2, box)
    t0._pending_op_timings = list(box[0])
    t1._pending_op_timings = list(box[1])

    t0._sync_parallel_timings()
    t1._sync_parallel_timings()
    t0.timing_cache.flush_entries(t0._pending_op_timings)
    t1.timing_cache.flush_entries(t1._pending_op_timings)

    # Both nodes now have the complete set of timings.
    for d in (dir0, dir1):
        c = AutoTunerTimingCache(d)
        assert c.lookup(unit, "0", "h0") == pytest.approx(1.2)
        assert c.lookup(unit, "1", "h1") == pytest.approx(0.4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_real_kernel_timing_reuse_and_speedup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """End-to-end GPU test with real CUDA kernels profiled by AutoTuner."""

    class _CudaGemmRunner(TunableRunner):
        def __init__(self):
            self.calls = 0

        def unique_id(self):
            return ()

        def get_valid_tactics(self, inputs, profile, **kwargs):
            return [1, 4]

        def forward(self, inputs, tactic=-1, **kwargs):
            self.calls += 1
            x, w = inputs
            out = x @ w
            for _ in range(max(int(tactic), 1) - 1):
                out = out + (x @ w)
            return out

    x = torch.randn((256, 512), device="cuda", dtype=torch.float16)
    w = torch.randn((512, 512), device="cuda", dtype=torch.float16)
    cfg = TuningConfig(dynamic_tensor_specs=(DynamicTensorSpec(0, 0, (64, 256)),))

    # Cold run: live GPU profiling of 2 profiles x 2 tactics = 4 misses.
    tuner1 = AutoTuner()
    tuner1.set_timing_cache_dir(tmp_path)
    monkeypatch.setattr(AutoTuner, "_instance", tuner1)
    r1 = _CudaGemmRunner()
    with autotune():
        _, tac1 = tuner1.choose_one("test::cuda_gemm", [r1], cfg, [x, w])
    assert tac1 == 1
    assert tuner1.stats.timing_cache_misses == 4
    assert tuner1.stats.timing_cache_hits == 0
    cold_calls = r1.calls
    assert cold_calls > 4

    # Warm run on a fresh AutoTuner: 4 hits, 0 misses, 0 profiling kernel launches.
    tuner2 = AutoTuner()
    tuner2.set_timing_cache_dir(tmp_path)
    monkeypatch.setattr(AutoTuner, "_instance", tuner2)
    r2 = _CudaGemmRunner()
    with autotune():
        _, tac2 = tuner2.choose_one("test::cuda_gemm", [r2], cfg, [x, w])
    assert tac2 == 1
    assert tuner2.stats.timing_cache_hits == 4
    assert tuner2.stats.timing_cache_misses == 0
    assert r2.calls == 0

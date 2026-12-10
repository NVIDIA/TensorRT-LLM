# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import contextlib
import dataclasses
import enum
import errno
import gc
import itertools
import json
import math
import os
import pathlib
import pickle
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import weakref
from types import SimpleNamespace
from typing import Any, List, Optional

import cloudpickle
import pytest
import torch
from mpi4py import MPI

import tensorrt_llm
import tensorrt_llm._torch.autotuner as autotuner
from tensorrt_llm import _jit_share as jit_share
from tensorrt_llm._torch.autotuner import (AutoTuner, DistributedTuningStrategy,
                                           DynamicDim, DynamicTensorSpec,
                                           FakeTensor, NvMMHConfig,
                                           OptimizationProfile, StaticDim,
                                           TunableRunner, TuningConfig,
                                           autotune)
from tensorrt_llm._torch.build_pool import BuildStrategy
from tensorrt_llm._torch.distributed import Distributed
from tensorrt_llm._torch.utils import (deep_gemm_jit_warmup_buckets,
                                       get_power_of_2_num_tokens_buckets,
                                       next_positive_power_of_2)
from tensorrt_llm._utils import is_blackwell_datacenter
from tensorrt_llm.bindings.internal.runtime import delay_kernel
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(
    cloudpickle.dumps,
    cloudpickle.loads,
    pickle.HIGHEST_PROTOCOL,
)

# needed since we reuse the mpi executor pool, first test running will leak a thread
pytestmark = pytest.mark.threadleak(enabled=False)


@pytest.fixture(autouse=True)
def _build_pool_off(monkeypatch):
    """The tests here build and time in this process, as with TLLM_KERNEL_BUILDER=0; the
    tests that take ``tune_mode_workers`` build on worker processes."""
    from tensorrt_llm._torch import build_pool

    monkeypatch.setattr(build_pool.BuildPool, "_instance",
                        build_pool.BuildPool(enabled=False))


def test_multi_dynamic_dims():
    tuner = autotuner.AutoTuner()
    x = torch.rand([5, 1024])
    w = torch.rand([7, 9])
    dynamic_tensor_specs = (
        DynamicTensorSpec(0, 0, [1, 3, 5]),
        DynamicTensorSpec(0, 1, [16, 24, 1024]),
        # map_to_tuning_buckets is only applied at runtime, not during tuning
        DynamicTensorSpec(1,
                          1, [3, 7, 9],
                          map_to_tuning_buckets=lambda x: x // 2),
    )

    profiles = tuner._optimization_profiles(
        tuning_config=TuningConfig(dynamic_tensor_specs=dynamic_tensor_specs),
        inputs=[x, w])
    # choice(0, 0) * choice(0, 1) * choice(1, 1)
    # 3 * 3 * 3 = 27, input value 9 is already inside the bucket
    assert len(profiles) == 27
    sample_0 = OptimizationProfile(shapes=[[
        DynamicDim(min=1, opt=1, max=3),
        DynamicDim(min=16, opt=16, max=24)
    ], [StaticDim(val=7), DynamicDim(min=3, opt=3, max=7)]])
    sample_26 = OptimizationProfile(shapes=[[
        DynamicDim(min=5, opt=5, max=float('inf')),
        DynamicDim(min=1024, opt=1024, max=float('inf'))
    ], [StaticDim(
        val=7), DynamicDim(min=9, opt=9, max=float('inf'))]])

    assert sample_0 == profiles[0]
    assert sample_26 == profiles[-1]


# For cache testing
"""
tactic 0 is better when x.shape[0] <= M // 2
tactic 1 is better when x.shape[0] > M // 2
"""
M = 32


# add sleep to simulate bad perf
def gemm_0(x, w):
    if x.shape[0] > M // 2:
        delay_kernel(100, torch.cuda.current_stream())
    return x @ w


def gemm_1(x, w):
    if x.shape[0] <= M // 2:
        delay_kernel(100, torch.cuda.current_stream())
    return x @ w


def gemm_fallback(x, w) -> torch.Tensor:
    # always the slowest
    delay_kernel(500, torch.cuda.current_stream())
    return x @ w


def check_gemm_tactic_valid(tactic: int, m: int) -> bool:
    # TODO: CI is not stable for this test. delay_kernel can not guarantee the profiling result.
    # We need to find a more determinist way to test this.
    if m <= M // 2:
        if tactic != 0:
            logger.warning(
                f"Expect tactic 0 but got {tactic} when m ({m}) is small.")
    elif m <= M:
        if tactic != 1:
            logger.warning(
                f"Expect tactic 1 but got {tactic} when m ({m}) is large.")
    else:
        if tactic != -1:
            logger.warning(
                f"Expect fallback tactic (-1) but got {tactic} when m ({m}) > {M}."
            )


class GemmRunner(TunableRunner):

    def get_valid_tactics(self, inputs: List[FakeTensor],
                          profile: OptimizationProfile, **kwargs) -> List[int]:
        # The simulated delay is not deterministic, so we need to return specific tactics here
        return [-1, 0, 1]

    def forward(self,
                /,
                inputs: List[torch.Tensor],
                *,
                tactic: int = -1,
                **kwargs) -> torch.Tensor:
        assert tactic in [-1, 0, 1]
        return [gemm_0, gemm_1, gemm_fallback][tactic](*inputs)


class JitGemmRunner(GemmRunner):
    """GemmRunner that compiles per tactic, like the CuTe DSL runners."""
    kernel_cache: dict[int, bool] = {}
    calls: list[tuple[tuple[int, ...], int]] = []

    def forward(self,
                /,
                inputs: list[torch.Tensor],
                *,
                tactic: int = -1,
                **kwargs) -> torch.Tensor:
        type(self).kernel_cache.setdefault(tactic, True)
        type(self).calls.append((tuple(inputs[0].shape), tactic))
        return super().forward(inputs, tactic=tactic, **kwargs)


@pytest.mark.parametrize("strategy", [
    DistributedTuningStrategy.PARALLEL,
    DistributedTuningStrategy.MERGE,
])
def test_prime_cached_tactics_on_cache_hit(monkeypatch, strategy) -> None:
    """Prime local cached winners without starting collective profiling."""
    monkeypatch.setenv("TLLM_AUTOTUNER_PRIME_CACHED_TACTICS", "1")
    w = torch.randn(64, 128)
    x = torch.randn(3, 64)
    tuning_config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(input_idx=0,
                              dim_idx=0,
                              gen_tuning_buckets=(3, 4, 5),
                              map_to_tuning_buckets=lambda value: value),
            DynamicTensorSpec(input_idx=1,
                              dim_idx=1,
                              gen_tuning_buckets=(64, 128, 256, 512),
                              map_to_tuning_buckets=lambda value: value),
        ),
        distributed_tuning_strategy=DistributedTuningStrategy.PARALLEL)
    op = "test_prime_cached_tactics"
    tuner = AutoTuner.get()
    tuner.clear_cache()
    with tempfile.TemporaryDirectory() as temp_dir:
        cache_path = os.path.join(temp_dir, "prime.json")
        with autotune(cache_path=cache_path):
            tuner.choose_one(op, [JitGemmRunner()], tuning_config, [x, w])
        winners = {
            value[1]
            for value in tuner.profiling_cache.get_specific_custom_op(
                op).values()
        }
        assert winners

        # Simulate a fresh process that only has the persistent tactic cache.
        tuning_config.distributed_tuning_strategy = strategy
        tuner.profiling_cache.clear()
        tuner._primed_cached_tactics.clear()
        JitGemmRunner.kernel_cache.clear()
        JitGemmRunner.calls.clear()
        if strategy == DistributedTuningStrategy.MERGE:

            def unexpected_prepare(*args, **kwargs) -> None:
                pytest.fail("A collective cache hit must not prepare inputs")

            monkeypatch.setattr(tuner, "_prepare_input_tensors",
                                unexpected_prepare)
        with autotune(cache_path=cache_path):
            tuner.choose_one(op, [JitGemmRunner()], tuning_config, [x, w])
        expected = winners if strategy != DistributedTuningStrategy.MERGE else set(
        )
        assert set(JitGemmRunner.kernel_cache) == expected
        assert len(JitGemmRunner.calls) == len(expected)

        with autotune(cache_path=cache_path):
            tuner.choose_one(op, [JitGemmRunner()], tuning_config, [x, w])
        assert len(JitGemmRunner.calls) == len(expected)

        monkeypatch.setenv("TLLM_AUTOTUNER_PRIME_CACHED_TACTICS", "0")
        tuner._primed_cached_tactics.clear()
        JitGemmRunner.calls.clear()
        with autotune(cache_path=cache_path):
            tuner.choose_one(op, [JitGemmRunner()], tuning_config, [x, w])
        assert JitGemmRunner.calls == []


def test_prime_cached_tactics_after_parallel_cache_merge(monkeypatch) -> None:
    """Prime winners selected by another rank after a cold profile."""
    monkeypatch.setenv("TLLM_AUTOTUNER_PRIME_CACHED_TACTICS", "1")
    x = torch.randn(20, 64)
    w = torch.randn(64, 128)
    tuning_config = TuningConfig(
        dynamic_tensor_specs=(DynamicTensorSpec(
            input_idx=0,
            dim_idx=0,
            gen_tuning_buckets=(3, 20),
            map_to_tuning_buckets=lambda value: value,
        ), ),
        distributed_tuning_strategy=DistributedTuningStrategy.PARALLEL,
    )
    op = "test_prime_cached_tactics_after_parallel_cache_merge"
    tuner = AutoTuner.get()
    runner = JitGemmRunner()
    tuner.clear_cache()
    tuner._primed_cached_tactics.clear()
    JitGemmRunner.kernel_cache.clear()
    JitGemmRunner.calls.clear()

    def merge_remote_winners(strategy, custom_op) -> None:
        assert strategy == DistributedTuningStrategy.PARALLEL
        for m, tactic in ((3, 0), (20, 1)):
            cache_key = tuner.profiling_cache.get_cache_key(
                custom_op,
                runner,
                ((m, 64), (64, 128)),
                tuning_config,
                apply_map_to_tuning_buckets=False,
            )
            tuner.profiling_cache[cache_key] = (0, tactic, 0.5)

    monkeypatch.setattr(tuner, "is_tuning_mode", True)
    # Distributed synchronization is covered separately.
    monkeypatch.setattr(tuner, "_should_current_rank_tune", lambda _: False)
    monkeypatch.setattr(tuner, "cache_pp_recv", lambda: None)
    monkeypatch.setattr(tuner, "_maybe_sync_cache_data", merge_remote_winners)

    selected_runner, tactic = tuner.choose_one(op, [runner], tuning_config,
                                               [x, w])

    assert selected_runner is runner
    assert tactic == 1
    assert set(JitGemmRunner.kernel_cache) == {0, 1}
    assert JitGemmRunner.calls == [((3, 64), 0), ((20, 64), 1)]


def test_failed_cached_tactic_prime_is_retried(monkeypatch) -> None:
    """Do not memoize a cached winner until its prime launch succeeds."""
    monkeypatch.setenv("TLLM_AUTOTUNER_PRIME_CACHED_TACTICS", "1")
    x = torch.randn(3, 64)
    w = torch.randn(64, 128)
    tuning_config = TuningConfig(
        distributed_tuning_strategy=DistributedTuningStrategy.PARALLEL)
    op = "test_failed_cached_tactic_prime_is_retried"
    tuner = AutoTuner.get()
    runner = JitGemmRunner()
    tuner.clear_cache()
    tuner._primed_cached_tactics.clear()
    JitGemmRunner.kernel_cache.clear()
    JitGemmRunner.calls.clear()
    profile = tuner._optimization_profiles(tuning_config, [x, w])[0]
    cache_key = tuner.profiling_cache.get_cache_key(
        op,
        runner,
        profile.get_opt_shapes(),
        tuning_config,
        apply_map_to_tuning_buckets=False,
    )
    tuner.profiling_cache[cache_key] = (0, 0, 1.0)

    original_forward = runner.forward
    attempts = 0

    def fail_once(self, inputs, *, tactic=-1, **kwargs) -> torch.Tensor:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("injected prime failure")
        return original_forward(inputs, tactic=tactic, **kwargs)

    monkeypatch.setattr(JitGemmRunner, "forward", fail_once)
    tuner._prime_cached_tactics(op, [runner], tuning_config, [x, w])
    tuner._prime_cached_tactics(op, [runner], tuning_config, [x, w])

    assert attempts == 2
    assert set(JitGemmRunner.kernel_cache) == {0}
    assert JitGemmRunner.calls == [((3, 64), 0)]


@torch.library.custom_op("autotuner_test::get_best_gemm_tactic",
                         mutates_args=())
def get_best_gemm_tactic(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    runners = [GemmRunner()]
    tuner = AutoTuner.get()
    tuning_config = TuningConfig(dynamic_tensor_specs=(DynamicTensorSpec(
        input_idx=0,
        dim_idx=0,
        gen_tuning_buckets=get_power_of_2_num_tokens_buckets,
        map_to_tuning_buckets=next_positive_power_of_2), ), )
    runner, tactic = tuner.choose_one(
        "autotuner_test::get_best_gemm_tactic",
        runners,
        tuning_config,
        [x, w],
    )
    return torch.tensor(tactic)


@get_best_gemm_tactic.register_fake
def _(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return torch.empty(1)


def test_autotuner_cache_basic():
    w = torch.randn(64, 128)

    # tuning with largest M
    AutoTuner.get().clear_cache()
    with autotune():
        torch.ops.autotuner_test.get_best_gemm_tactic(torch.randn(M, 64), w)

    # This tests the logic of print_profiling_cache and print_statistics
    AutoTuner.get().print_profiling_cache()
    AutoTuner.get().print_statistics()

    m = M * 2
    while m >= 1:
        best_tactic = torch.ops.autotuner_test.get_best_gemm_tactic(
            torch.randn(m, 64), w)
        check_gemm_tactic_valid(best_tactic, m)
        m //= 2


def _capture_autotuner_debug_lines(monkeypatch) -> List[str]:
    """Collect what the tuner writes through ``_debug_logger`` during a tuning run.

    The lines are the only record of what the tuner considered: the profiling
    cache keeps just the winner, so a tactic choice can otherwise be explained
    only by re-running the tuner with tactics removed. Patching the instance
    attribute rather than the logger keeps other loggers out of the capture --
    ``_debug_logger`` is bound once in ``__init__`` to ``logger.info`` or
    ``logger.debug`` depending on TLLM_AUTOTUNER_LOG_LEVEL_DEBUG_TO_INFO, and
    this test must not depend on which.
    """
    lines: List[str] = []
    monkeypatch.setattr(AutoTuner.get(), "_debug_logger", lines.append)
    return lines


def test_every_candidate_is_logged_and_the_winner_is_the_best_of_them(
        monkeypatch):
    """Each profiled (runner, tactic) is logged, and Selected agrees with them.

    Two separate things, both needed to read a tactic choice off a run's log:

    1. Candidates the tuner measured appear, not just the winner.
    2. The Selected line is in the same family as the candidates -- it used to
       be the one [Autotuner] line on logger.debug while the rest went through
       _debug_logger, so promoting the family to INFO gave a log with every
       candidate and no winner, which is precisely the log a tuning
       investigation asks for. Capturing through _debug_logger would not see it
       at all if that regressed.

    The agreement check is what makes this more than a formatting test: each
    Selected time must equal the minimum candidate time of some profile, so a
    candidate line that reported a different measurement from the one the
    comparison used would fail here.
    """
    w = torch.randn(64, 128)
    AutoTuner.get().clear_cache()

    lines = _capture_autotuner_debug_lines(monkeypatch)
    with autotune():
        torch.ops.autotuner_test.get_best_gemm_tactic(torch.randn(M, 64), w)

    op = "autotuner_test::get_best_gemm_tactic"
    # Parsed with a regex, not a split on ", ": the shapes field is a tuple of
    # tuples and carries commas of its own.
    candidate_re = re.compile(
        rf"^\[Autotuner\] Candidate: custom_op={re.escape(op)}, runner=.*?, "
        r"tactic=(?P<tactic>-?\d+), shapes=(?P<shapes>.*), "
        r"time=(?P<time>\S+)ms$")
    selected_re = re.compile(
        rf"^\[Autotuner\] Selected: custom_op={re.escape(op)}, runner=.*?, "
        r"tactic=(?P<tactic>-?\d+), time=(?P<time>\S+)ms, fine_grained=")

    candidates = [m for m in map(candidate_re.match, lines) if m]
    selected = [m for m in map(selected_re.match, lines) if m]

    assert candidates, f"no candidate lines were logged; got {lines}"
    assert selected, f"no Selected line was logged; got {lines}"

    best_per_profile = {}
    for m in candidates:
        shapes, time = m["shapes"], m["time"]
        best = best_per_profile.get(shapes)
        if best is None or float(time) < float(best):
            best_per_profile[shapes] = time

    # String equality, deliberately: both lines format through the same
    # "{:.3f}", so the winner's time is the best candidate's time character for
    # character unless the two were computed from different measurements.
    winners = set(best_per_profile.values())
    for m in selected:
        assert m["time"] in winners, (
            f"Selected reports {m['time']}ms but no profile's best candidate "
            f"matches; candidate minima were {sorted(winners)}")


def test_bucket_mapping():
    """Test that map_to_tuning_buckets correctly maps runtime sizes to tuning buckets.

    This test demonstrates the single mapper approach:
    - During tuning: NO mapper is applied, raw bucket values are used as cache keys
    - During runtime: map_to_tuning_buckets is applied to map buffer size to actual work size

    With sparsity=0.25, the buffer contains 25% actual work:
    - Tuning stores buckets: 1, 2, 4, 8, 16, 32 as raw cache keys
    - Runtime buffer 4 -> maps to bucket int(4 * 0.25) = 1
    - Runtime buffer 16 -> maps to bucket int(16 * 0.25) = 4

    In MoE EP, the input buffer is allocated for worst-case but sparsely filled.
    Using map_to_tuning_buckets allows us to map buffer size to actual work size at runtime.
    """
    w = torch.randn(64, 128)
    tuner = AutoTuner.get()
    tuner.clear_cache()

    # Sparsity indicates the fraction of buffer containing valid work
    sparsity = 0.25

    tuning_config = TuningConfig(dynamic_tensor_specs=(DynamicTensorSpec(
        input_idx=0,
        dim_idx=0,
        gen_tuning_buckets=get_power_of_2_num_tokens_buckets(M),
        map_to_tuning_buckets=lambda x: int(x * sparsity)), ), )

    with autotune():
        tuner.choose_one("test_bucket_mapping", [GemmRunner()], tuning_config,
                         [torch.randn(1, 64), w])

    # Verify cache entries use raw tuning bucket values
    cache_entries = tuner.profiling_cache.get_specific_custom_op(
        "test_bucket_mapping")

    # Extract the first dimension of the first input shape from each cache key
    assert len(cache_entries) == len(tuning_config.dynamic_tensor_specs[0].gen_tuning_buckets), \
        f"Expected {len(tuning_config.dynamic_tensor_specs[0].gen_tuning_buckets)} cache entries, got {len(cache_entries)}"

    # Test runtime mapping: buffer size is mapped via map_to_runtime_buckets
    # to find the correct tuning bucket based on actual work size
    test_cases = [
        # size 4 -> valid work size (4*0.25)=1, tactic 0 since 1 <= M//2
        (4, 1, 0),
        # size 8 -> valid work size (8*0.25)=2, tactic 0 since 2 <= M//2
        (8, 2, 0),
        # size 16 -> valid work size (16*0.25)=4, tactic 0 since 4 <= M//2
        (16, 4, 0),
        # size 32 -> valid work size (32*0.25)=8, tactic 0 since 8 <= M//2
        (32, 8, 0),
        # size 64 -> valid work size (64*0.25)=16, tactic 0 since 16 <= M//2
        (64, 16, 0),
        # size 128 -> valid work size (128*0.25)=32, tactic 1 since 32 > M//2
        (128, 32, 1),
        # size 256 -> valid work size (256*0.25)=64, tactic -1 since 64 > M
        (256, 64, -1),
    ]

    for buffer_size, valid_size, expected_tactic in test_cases:
        # Verify cache lookup succeeds with the mapped bucket
        x = torch.randn(buffer_size, 64)
        runner, tactic = tuner.choose_one("test_bucket_mapping", [GemmRunner()],
                                          tuning_config, [x, w])
        assert (
            tactic == expected_tactic
        ), f"buffer size={buffer_size} -> valid work size={valid_size}, expected tactic {expected_tactic} but got {tactic}"


def test_autotuner_try_block():

    class PartialCrashedRunner(TunableRunner):

        def get_valid_tactics(self, inputs: List[FakeTensor],
                              profile: OptimizationProfile,
                              **kwargs) -> List[int]:
            return [-1, 0, 1]

        def forward(self,
                    /,
                    inputs: List[torch.Tensor],
                    *,
                    tactic: int = -1) -> torch.Tensor:
            assert tactic in [-1, 0, 1]
            if tactic == 1:
                raise Exception(
                    "For profiling try block test: Tactic 1 is not suitable. Crash happens."
                )
            return [gemm_0, gemm_1, gemm_fallback][tactic](*inputs)

    x, w = torch.randn(M, 64), torch.randn(64, 128)
    runners = [PartialCrashedRunner()]
    tuner = AutoTuner.get()
    tuning_config = TuningConfig(dynamic_tensor_specs=(DynamicTensorSpec(
        input_idx=0,
        dim_idx=0,
        gen_tuning_buckets=get_power_of_2_num_tokens_buckets,
        map_to_tuning_buckets=next_positive_power_of_2), ), )
    with autotune():
        runner, tactic = tuner.choose_one("test_autotuner_try_block", runners,
                                          tuning_config, [x, w])

    m = M // 2
    while m >= 1:
        _, tactic = tuner.choose_one("test_autotuner_try_block", runners,
                                     tuning_config, [torch.randn(m, 64), w])
        assert tactic in [
            -1, 0
        ], f"Expect only tactic -1, 0 being chosen, but got tactic {tactic}."
        m //= 2


@torch.library.custom_op("autotuner_test::recursive_get_best_gemm_tactic",
                         mutates_args=())
def recursive_get_best_gemm_tactic(x: torch.Tensor, w1: torch.Tensor,
                                   w2: torch.Tensor) -> torch.Tensor:
    # Only the first custom_op is tuned, the second one uses the tuned result in cache
    tactic_1 = get_best_gemm_tactic(x, w1)
    tactic_2 = get_best_gemm_tactic(x, w2)
    return torch.stack([tactic_1, tactic_2])


@recursive_get_best_gemm_tactic.register_fake
def _(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    return torch.empty(2)


def test_recursive_autotuner():
    x, w1, w2 = torch.randn(M, 64), torch.randn(64, 128), torch.randn(64, 128)
    AutoTuner.get().clear_cache()
    with autotune():
        torch.ops.autotuner_test.recursive_get_best_gemm_tactic(
            torch.randn(M, 64), w1, w2)

    m = M * 2
    while m >= 1:
        t1, t2 = torch.ops.autotuner_test.recursive_get_best_gemm_tactic(
            torch.randn(m, 64), w1, w2)
        check_gemm_tactic_valid(t1, m)
        check_gemm_tactic_valid(t2, m)
        m //= 2


class GemmRunnerWithAttributes(TunableRunner):

    def __init__(self, block_size: int, num_warps: int):
        self.block_size = block_size
        self.num_warps = num_warps

    def get_valid_tactics(self, inputs: List[FakeTensor],
                          profile: OptimizationProfile, **kwargs) -> List[int]:
        return [-1, 0, 1]

    def forward(self,
                /,
                inputs: List[torch.Tensor],
                *,
                tactic: int = -1) -> torch.Tensor:
        assert tactic in [-1, 0, 1]
        return [gemm_0, gemm_1, gemm_fallback][tactic](*inputs)


def test_multiple_runners_different_attributes():
    """Test that runners with different attributes get different cache entries"""
    x, w = torch.randn(16, 64), torch.randn(64, 128)

    # Create runners with different attributes
    runner_0 = GemmRunnerWithAttributes(block_size=128, num_warps=4)
    runner_1 = GemmRunnerWithAttributes(block_size=256, num_warps=8)
    runners = [runner_0, runner_1]

    tuning_config = TuningConfig(dynamic_tensor_specs=(DynamicTensorSpec(
        input_idx=0,
        dim_idx=0,
        gen_tuning_buckets=get_power_of_2_num_tokens_buckets,
        map_to_tuning_buckets=next_positive_power_of_2), ), )

    # Do tuning
    with autotune():
        tuner = AutoTuner.get()
        runner_a, tactic_a = tuner.choose_one("test_multiple_runners", runners,
                                              tuning_config, [x, w])

        # Verify different cache keys are generated
        shapes = (x.shape, w.shape)
        cache_key_0 = tuner.profiling_cache.get_cache_key(
            custom_op="test_multiple_runners",
            input_shapes=shapes,
            runner=runner_0,
            tuning_config=tuning_config,
        )
        cache_key_1 = tuner.profiling_cache.get_cache_key(
            custom_op="test_multiple_runners",
            input_shapes=shapes,
            runner=runner_1,
            tuning_config=tuning_config,
        )

        assert cache_key_0 != cache_key_1, "Runners with different attributes should have different cache keys"


def test_multiple_dynamic_shapes_cache():
    """Test that different dynamic shape combinations are properly cached"""
    w = torch.randn(64, 128)
    runners = [GemmRunner()]

    # Define dynamic ranges for both dimensions
    tuning_config = TuningConfig(dynamic_tensor_specs=(
        DynamicTensorSpec(input_idx=0,
                          dim_idx=0,
                          gen_tuning_buckets=(3, 4, 5),
                          map_to_tuning_buckets=lambda x: x),
        DynamicTensorSpec(input_idx=1,
                          dim_idx=1,
                          gen_tuning_buckets=(64, 128, 256, 512),
                          map_to_tuning_buckets=lambda x: x),
    ), )

    # Do tuning with a sample input
    x = torch.randn(3, 64)
    temp_dir = tempfile.TemporaryDirectory()
    cache_path = os.path.join(temp_dir.name,
                              "test_multiple_dynamic_shapes.json")
    with autotune(cache_path=cache_path):
        tuner = AutoTuner.get()
        runner, tactic = tuner.choose_one("test_multiple_dynamic_shapes",
                                          runners, tuning_config, [x, w])

    cache_entries = tuner.profiling_cache.get_specific_custom_op(
        "test_multiple_dynamic_shapes")
    assert len(cache_entries) == 12, \
        f"Expected 12 cache entries for 3x4 shape combinations, got {len(cache_entries)}"
    # Verify cache size - should have 12 entries (3x4 combinations)
    # We also test the cache serialization and deserialization here.
    AutoTuner.get().profiling_cache.clear()
    AutoTuner.get().profiling_cache.load_cache(cache_path, rank=0)
    cache_entries = tuner.profiling_cache.get_specific_custom_op(
        "test_multiple_dynamic_shapes")

    assert len(cache_entries) == 12, \
        f"Expected 12 cache entries for 3x4 shape combinations, got {len(cache_entries)}"


class GemmRunnerComplexTuningConfigs(TunableRunner):

    # test serialization of different types of tactics
    valid_tactic_ids = [-1, 0, 1]
    valid_tile_sizes = [(128, 128), (256, 256)]
    valid_cluster_sizes = [[1, 1, 1], [2, 2, 1]]

    tune_max_num_tokens = 32

    def get_valid_tactics(
        self,
        inputs: List[FakeTensor],
        profile: OptimizationProfile,
        **kwargs,
    ) -> List[Any]:
        # During the tuning process, we verify if the tuning config behaves as expected
        assert inputs[0].shape[0] <= self.tune_max_num_tokens, \
            f"Input shape {inputs[0].shape[0]} is larger than the max num tokens {self.tune_max_num_tokens}"

        assert inputs[0][-1, 0] == inputs[0].shape[0], \
            f"Input shape {inputs[0].shape[0]} is not set through the pre_hook correctly"

        return [{
            "int_tactic_id": tactic_id,
            "tuple_tile_size": tile_size,
            "list_cluster_size": cluster_size,
        } for tactic_id, tile_size, cluster_size in itertools.product(
            self.valid_tactic_ids,
            self.valid_tile_sizes,
            self.valid_cluster_sizes,
        )]

    def forward(
        self,
        /,
        inputs: List[torch.Tensor],
        *,
        tactic: Any = -1,
    ) -> torch.Tensor:
        # Notice that in fallback case tactic is -1
        if tactic == -1:
            # assign default configs for fallback case
            tactic_id, tile_size, cluster_size = -1, (128, 256), [1, 1, 1]
        else:
            tactic_id, tile_size, cluster_size = tactic[
                "int_tactic_id"], tactic["tuple_tile_size"], tactic[
                    "list_cluster_size"]

        assert isinstance(tactic_id, int) and tactic_id in self.valid_tactic_ids
        assert isinstance(tile_size, tuple) and len(tile_size) == 2 \
            and tile_size in self.valid_tile_sizes
        assert isinstance(cluster_size, list) and len(cluster_size) == 3 \
            and cluster_size in self.valid_cluster_sizes
        return [gemm_0, gemm_1, gemm_fallback][tactic_id](*inputs)

    @staticmethod
    def inputs_pre_hook(inputs: List[torch.Tensor]):
        # always set the first element to be the number of tokens in x
        x, w = inputs
        x_hooked = torch.zeros_like(x)
        x_hooked[-1, 0] = x.shape[0]
        return [x_hooked, w]


def test_autotuner_tuning_configs():
    runner_0 = GemmRunnerComplexTuningConfigs()
    runners = [runner_0]
    x, w = torch.randn(64, 64), torch.randn(64, 128)
    tuning_config = TuningConfig(
        dynamic_tensor_specs=(DynamicTensorSpec(
            input_idx=0,
            dim_idx=0,
            gen_tuning_buckets=get_power_of_2_num_tokens_buckets,
            map_to_tuning_buckets=next_positive_power_of_2,
        ), ),
        # Test if the number of tuning tokens is clipped to 32
        tune_max_num_tokens=GemmRunnerComplexTuningConfigs.tune_max_num_tokens,
        inputs_pre_hook=GemmRunnerComplexTuningConfigs.inputs_pre_hook,
        use_cold_l2_cache=True,
        use_cuda_graph=False,
    )
    temp_dir = tempfile.TemporaryDirectory()
    cache_path = os.path.join(temp_dir.name,
                              "test_autotuner_tactic_configs.json")
    with autotune(cache_path=cache_path):
        tuner = AutoTuner.get()
        runner, best_tactic = tuner.choose_one("test_autotuner_tactic_configs",
                                               runners, tuning_config, [x, w])

    runner_0([x, w], tactic=best_tactic)

    # Test if the tactic can be loaded from cache correctly
    AutoTuner.get().profiling_cache.clear()
    AutoTuner.get().profiling_cache.load_cache(cache_path, rank=0)

    # No further tuning should be performed.
    runner, deserialized_tactic = tuner.choose_one(
        "test_autotuner_tactic_configs", runners, tuning_config, [x, w])
    assert best_tactic == deserialized_tactic, "Tactic should be the same after deserialization"

    runner_0([x, w], tactic=deserialized_tactic)


def test_load_cache_skips_non_literal_tactic():
    """Regression: a non-literal tactic repr must be skipped on load, not crash it.

    ``_deserialize_cache_data`` reconstructs tactics with ``ast.literal_eval``,
    which raises ``SyntaxError`` on non-literal reprs (e.g. enum tactic reprs,
    until #16782 serializes enums by value). It must skip such entries -- once
    ``SyntaxError`` was uncaught and had no ``continue``, crashing the load.
    """
    import ast

    class _NonLiteralTactic:

        def __repr__(self):
            return "<_NonLiteralTactic object nvfp4>"

    poisoned_repr = repr(_NonLiteralTactic())  # non-literal object repr
    # Precondition: confirm this repr really does raise SyntaxError.
    with pytest.raises(SyntaxError):
        ast.literal_eval(poisoned_repr)

    cache = AutoTuner.get().profiling_cache
    cache.clear()
    good_key = "('op_good', 'R', '0', ((1, 128),))"
    bad_key = "('op_bad', 'R', '0', ((2, 128),))"
    doc = {
        "metadata": cache._serialize_metadata(),
        "shared": {},
        "rank_0": {
            good_key: {
                "runner_id": 0,
                "tactic": "7",
                "min_time": 0.001
            },
            bad_key: {
                "runner_id": 1,
                "tactic": poisoned_repr,
                "min_time": 0.002
            },
        },
    }
    temp_dir = tempfile.TemporaryDirectory()
    cache_path = os.path.join(temp_dir.name, "poisoned_cache.json")
    with open(cache_path, "w") as f:
        json.dump(doc, f)

    # Must not raise (previously raised SyntaxError out of load_cache).
    cache.load_cache(cache_path, rank=0)

    # The literal-safe entry survived with its exact tactic ...
    good = ("op_good", "R", "0", ((1, 128), ))
    assert good in cache.cache
    assert cache.cache[good][1] == 7
    # ... and the non-literal entry was skipped, not silently mis-decoded.
    bad = ("op_bad", "R", "0", ((2, 128), ))
    assert bad not in cache.cache


def test_kernel_testing_single_context():
    """Test kernel testing with a single choose_one context"""
    x, w = torch.randn(16, 64), torch.randn(64, 128)
    runners = [GemmRunner()]
    tuning_config = TuningConfig(dynamic_tensor_specs=(DynamicTensorSpec(
        input_idx=0,
        dim_idx=0,
        gen_tuning_buckets=get_power_of_2_num_tokens_buckets,
        map_to_tuning_buckets=next_positive_power_of_2), ), )

    tuner = AutoTuner.get()
    tuner.clear_cache()

    # First, do tuning to populate cache
    with autotune():
        runner, tactic = tuner.choose_one("test_kernel_testing_single", runners,
                                          tuning_config, [x, w])

    # Capture execution context
    with tuner.capture() as all_tactics:
        runner, tactic = tuner.choose_one("test_kernel_testing_single", runners,
                                          tuning_config, [x, w])
        reference_output = runner([x, w], tactic=tactic)

    # Test all tactics
    tested_tactics = []
    for (runner, tactic), in all_tactics:
        tested_tactics.append((runner, tactic))
        with tuner.replay(((runner, tactic), )):
            runner_ret, tactic_ret = tuner.choose_one(
                "test_kernel_testing_single", runners, tuning_config, [x, w])
            output = runner_ret([x, w], tactic=tactic_ret)
            # Verify output matches reference
            torch.testing.assert_close(output, reference_output)
            assert runner == runner_ret and tactic == tactic_ret, \
                f"Runner and tactic mismatch: expected ({runner, tactic}), got ({runner_ret, tactic_ret})"

    # Should have tested 3 tactics ([-1, 0, 1])
    assert len(tested_tactics) == len(GemmRunner().get_valid_tactics([x, w], OptimizationProfile([[]]))), \
        f"Expected 3 tactics to be tested, got {len(tested_tactics)}"


class MultiContextRunner(TunableRunner):

    def get_valid_tactics(self, inputs: List[FakeTensor],
                          profile: OptimizationProfile, **kwargs) -> List[int]:
        gemm_idx = kwargs.get("gemm_idx", 0)
        # Different gemm_idx have different number of tactics
        if gemm_idx == 0:
            return [0, 1]
        else:
            return [0, 1, 2]

    def forward(self,
                /,
                inputs: List[torch.Tensor],
                *,
                tactic: int = -1,
                **kwargs) -> torch.Tensor:
        gemm_idx = kwargs.get("gemm_idx", 0)
        # Analogous to CUTLASS MoE trtllm::fused_moe FC1
        if gemm_idx == 0:
            return [gemm_0, gemm_1][tactic](inputs[0], inputs[1])
        # Analogous to CUTLASS MoE trtllm::fused_moe FC2
        else:
            return [gemm_0, gemm_1, gemm_fallback][tactic](inputs[1].T,
                                                           inputs[0].T)


def test_kernel_testing_multiple_contexts():
    """
    Test kernel testing with multiple choose_one contexts
    (e.g., CUTLASS MoE trtllm::fused_moe)
    """

    x, w = torch.randn(16, 64), torch.randn(64, 128)
    runners = [MultiContextRunner()]
    tuning_config = TuningConfig()

    tuner = AutoTuner.get()
    tuner.clear_cache()

    # First, do tuning to populate cache
    with autotune():
        runner, _ = tuner.choose_one("test_multi_context",
                                     runners,
                                     tuning_config, [x, w],
                                     gemm_idx=0)
        runner, _ = tuner.choose_one("test_multi_context",
                                     runners,
                                     tuning_config, [x, w],
                                     gemm_idx=1)

    # Capture execution context (captures both choose_one calls)
    with tuner.capture() as all_tactics:
        runner_0, tactic_0 = tuner.choose_one("test_multi_context",
                                              runners,
                                              tuning_config, [x, w],
                                              gemm_idx=0)
        runner_1, tactic_1 = tuner.choose_one("test_multi_context",
                                              runners,
                                              tuning_config, [x, w],
                                              gemm_idx=1)
        ref_output_0 = runner_0([x, w], tactic=tactic_0, gemm_idx=0)
        ref_output_1 = runner_1([x, w], tactic=tactic_1, gemm_idx=1)

    # Test all tactic combinations (cartesian product)
    tested_tactics = []
    for tactic in all_tactics:
        tested_tactics.append(tactic)
        # Each tactic is ((runner_0, tactic_0), (runner_1, tactic_1))
        assert len(tactic) == 2, f"Expected 2 contexts, got {len(tactic)}"

        with tuner.replay(tactic):
            # Make the same calls in the same order
            runner_0, tactic_0 = tuner.choose_one("test_multi_context",
                                                  runners,
                                                  tuning_config, [x, w],
                                                  gemm_idx=0)
            runner_1, tactic_1 = tuner.choose_one("test_multi_context",
                                                  runners,
                                                  tuning_config, [x, w],
                                                  gemm_idx=1)

            output_0 = runner_0([x, w], tactic=tactic_0, gemm_idx=0)
            output_1 = runner_1([x, w], tactic=tactic_1, gemm_idx=1)

            # Verify each context independently
            # Since we're testing different tactics, outputs will differ
            # Just verify they don't crash and have correct shapes
            assert output_0.shape == ref_output_0.shape
            assert output_1.shape == ref_output_1.shape

    # Should have tested 2*3 = 6 combinations
    num_tactics_for_gemm_idx = lambda gemm_idx: len(runners[
        0].get_valid_tactics([x, w], OptimizationProfile(), gemm_idx=gemm_idx))
    assert len(tested_tactics) == num_tactics_for_gemm_idx(0) * num_tactics_for_gemm_idx(1), \
        f"Expected 6 tactic combinations (2*3), got {len(tested_tactics)}"


def test_kernel_testing_mismatched_ops():
    """
    Correctly raise and capture the exception when captured context != operation performed
    """
    x, w = torch.randn(16, 64), torch.randn(64, 128)
    runners = [GemmRunner()]
    tuning_config = TuningConfig()

    tuner = AutoTuner.get()
    tuner.clear_cache()

    # Capture execution context for operation A
    with tuner.capture() as all_tactics:
        _ = tuner.choose_one("test_op_A", runners, tuning_config, [x, w])

    # Try to test with operation B (should raise RuntimeError)
    try:
        for (runner, tactic), in all_tactics:
            with tuner.replay(((runner, tactic), )):
                # This should raise RuntimeError because custom_op doesn't match
                _ = tuner.choose_one("test_op_B", runners, tuning_config,
                                     [x, w])
        assert False, "Expected RuntimeError for mismatched custom_op, but none was raised"
    except RuntimeError as e:
        # Verify the error message contains useful information
        error_msg = str(e)
        assert "Custom op mismatch" in error_msg, f"Expected 'Custom op mismatch' in error message, got: {error_msg}"
        assert "test_op_A" in error_msg, f"Expected 'test_op_A' in error message, got: {error_msg}"
        assert "test_op_B" in error_msg, f"Expected 'test_op_B' in error message, got: {error_msg}"


class DistributedGemmRunner(TunableRunner):

    def __init__(self, prefer_tactics: List[int] = [0, 1]):
        self.prefer_tactics = prefer_tactics

    def get_valid_tactics(self, inputs, profile, **kwargs):
        # Return all tactics so merge strategy can choose between them
        return self.prefer_tactics

    def forward(self, inputs, *, tactic=-1, **kwargs):
        # tactic 0 is slower
        if tactic % 2 == 0:
            for _ in range(5):
                inputs[0] @ inputs[1]
        return inputs[0] @ inputs[1]

    def unique_id(self):
        return ()


def _distributed_worker_function(world_size, strategy):
    """Worker function to run on each MPI rank."""
    rank = tensorrt_llm.mpi_rank()
    mapping = Mapping(world_size=world_size,
                      rank=rank,
                      tp_size=world_size,
                      pp_size=1)
    dist = Distributed.get(mapping)

    tuner = AutoTuner.get()
    tuner.clear_cache()
    tuner.setup_distributed_state(mapping)

    x = torch.randn(16, 32, device='cuda')
    w = torch.randn(32, 64, device='cuda')
    inputs = [x, w]

    if strategy == DistributedTuningStrategy.PARALLEL:
        # All ranks get the same set of tactics
        prefer_tactics = [0, 1, 2, 3]
    else:
        # Each rank prefers different tactics
        prefer_tactics = [rank]
    runner = DistributedGemmRunner(prefer_tactics=prefer_tactics)
    runner_independent = DistributedGemmRunner()
    config = TuningConfig(distributed_tuning_strategy=strategy)
    config_independent = TuningConfig(
        distributed_tuning_strategy=DistributedTuningStrategy.INDEPENDENT)

    # Keep temp_dir in function scope to prevent premature garbage collection
    temp_dir = None
    if rank == 0:
        temp_dir = tempfile.TemporaryDirectory()
        # rank 0 should broadcast the cache path to all ranks
        cache_path = os.path.join(temp_dir.name, "test_distributed_tuning.json")
        dist.broadcast(cache_path, root=0)
    else:
        cache_path = dist.broadcast(None, root=0)

    with autotune(cache_path=cache_path):
        tuner.choose_one(custom_op=f"test_distributed_{strategy.value}",
                         runners=[runner],
                         tuning_config=config,
                         inputs=inputs)
        # run another normal gemm with INDEPENDENT strategy
        tuner.choose_one(custom_op=f"test_distributed_normal_gemm",
                         runners=[runner_independent],
                         tuning_config=config_independent,
                         inputs=inputs)

    # Check only one cache file is created in the cache path.
    # The sibling ".lock" file is an implementation artifact of
    # _exclusive_cache_lock (see tensorrt_llm/_torch/autotuner.py) and is not
    # a per-rank cache file.
    cache_dir = os.path.dirname(cache_path)
    cache_files = [f for f in os.listdir(cache_dir) if not f.endswith(".lock")]
    assert len(cache_files) == 1, "Only one rank file should be created"

    dist.barrier()

    # Check cache for distributed tuning
    AutoTuner.get().profiling_cache.clear()
    AutoTuner.get().profiling_cache.load_cache(cache_path, rank)

    selected_runner, best_tactic = tuner.choose_one(
        custom_op=f"test_distributed_{strategy.value}",
        runners=[runner],
        tuning_config=config,
        inputs=inputs)

    # Verify cache file structure based on distributed strategy
    with open(cache_path, 'r') as f:
        cache_data = json.load(f)

    # Helper to check if an op name appears in any cache key string
    def has_op_in_section(section_data: dict, op_name: str) -> bool:
        return any(op_name in key_str for key_str in section_data.keys())

    assert 'metadata' in cache_data, "Metadata should be present"
    assert f'rank_{rank}' in cache_data, f"rank {rank} should be present"

    # The INDEPENDENT op "test_distributed_normal_gemm" should always be in rank-specific sections
    assert has_op_in_section(cache_data[f'rank_{rank}'], 'test_distributed_normal_gemm'), \
        f"rank {rank} should have test_distributed_normal_gemm"

    if strategy == DistributedTuningStrategy.INDEPENDENT:
        # Both ops use INDEPENDENT strategy, so no shared section
        assert 'shared' not in cache_data or len(cache_data.get('shared', {})) == 0, \
            "shared should not be present or be empty for INDEPENDENT strategy"
        # Each rank should have 2 entries (the parameterized op + normal_gemm)
        assert len(cache_data[f'rank_{rank}']) == 2, \
            f"rank {rank} should have 2 entries, got {len(cache_data[f'rank_{rank}'])}"
        assert has_op_in_section(cache_data[f'rank_{rank}'], f'test_distributed_{strategy.value}'), \
            f"rank {rank} should have test_distributed_{strategy.value}"

        assert len(
            AutoTuner.get().profiling_cache.independent_op
        ) == 0, f"Non-INDEPENDENT ops should not be present in the cache"
    else:
        # Non-INDEPENDENT ops go to shared section
        assert 'shared' in cache_data, "shared section should be present"
        # Each rank should have only 1 entry (the normal_gemm with INDEPENDENT strategy)
        assert len(cache_data[f'rank_{rank}']) == 1, \
            f"rank {rank} should have 1 entry, got {len(cache_data[f'rank_{rank}'])}"
        # The parameterized op should NOT be in rank-specific section
        assert not has_op_in_section(cache_data[f'rank_{rank}'], f'test_distributed_{strategy.value}'), \
            f"rank {rank} should not have test_distributed_{strategy.value}"
        # The parameterized op should be in shared section
        assert has_op_in_section(cache_data['shared'], f'test_distributed_{strategy.value}'), \
            f"shared should have test_distributed_{strategy.value}"

        assert "test_distributed_normal_gemm" not in AutoTuner.get().profiling_cache.independent_op and \
            f"test_distributed_{strategy.value}" in AutoTuner.get().profiling_cache.independent_op, \
            f"Distributed tuning strategy is not recovered correctly from cache"

    if strategy == DistributedTuningStrategy.BROADCAST:
        # All ranks should select tactic 0
        assert best_tactic == 0, f"Rank {rank} with {strategy} should select tactic 0, got {best_tactic}"
    elif strategy == DistributedTuningStrategy.INDEPENDENT:
        # Each rank should select the tactic it prefers
        assert best_tactic == rank, f"Rank {rank} with {strategy} should select tactic {rank}, got {best_tactic}"
    elif strategy == DistributedTuningStrategy.MERGE:
        # Because tactic 0 is slower, two ranks should always select tactic 1
        assert best_tactic == 1, f"Rank {rank} with {strategy} should select tactic 1, got {best_tactic}"
    elif strategy == DistributedTuningStrategy.PARALLEL:
        # Tactic 1 or 3 should be selected since they are faster.
        # TODO: This might not cover the case that rank1 tunes nothing
        assert best_tactic % 2 == 1, f"Rank {rank} with {strategy} should select tactic 1, got {best_tactic}"
    else:
        assert False, f"Rank {rank} got unknown strategy: {strategy}"

    dist.barrier()
    return True


@pytest.mark.skipif(torch.cuda.device_count() < 2,
                    reason="Requires at least 2 GPUs for this test")
@pytest.mark.parametrize(
    "strategy",
    [
        DistributedTuningStrategy.BROADCAST,
        DistributedTuningStrategy.INDEPENDENT,
        DistributedTuningStrategy.MERGE,
        DistributedTuningStrategy.PARALLEL,
    ],
)
@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
def test_autotuner_distributed_strategy(strategy, mpi_pool_executor):
    world_size = 2
    # Use MPIPoolExecutor to run distributed test
    results = mpi_pool_executor.map(
        _distributed_worker_function,
        *zip(*[(
            world_size,
            strategy,
        )] * world_size),
    )
    for r in results:
        assert r is True


def _rank_disagreeing_cache_worker(world_size, strategy, seeded_rank):
    """Only ``seeded_rank`` starts with the cache entry, and the ranks' token counts build different
    profile lists, as under attention DP; tuning must not deadlock."""
    rank = tensorrt_llm.mpi_rank()
    mapping = Mapping(world_size=world_size,
                      rank=rank,
                      tp_size=world_size,
                      pp_size=1)
    dist = Distributed.get(mapping)

    tuner = AutoTuner.get()
    tuner.clear_cache()
    tuner.setup_distributed_state(mapping)

    x = torch.randn(16, 32, device='cuda')
    w = torch.randn(32, 64, device='cuda')
    runner = DistributedGemmRunner(prefer_tactics=[0, 1, 2, 3])
    config = TuningConfig(distributed_tuning_strategy=strategy)
    custom_op = f"test_rank_disagreeing_cache_{strategy.value}"
    if rank == seeded_rank:
        key = tuner.profiling_cache.get_cache_key(custom_op, runner,
                                                  (x.size(), w.size()), config)
        tuner.profiling_cache[key] = (0, 2, 1e-9)
    bucketed_config = TuningConfig(dynamic_tensor_specs=(DynamicTensorSpec(
        0, 0, get_power_of_2_num_tokens_buckets, next_positive_power_of_2), ),
                                   distributed_tuning_strategy=strategy)
    bucketed_op = f"{custom_op}_bucketed"

    with autotune():
        _, tactic = tuner.choose_one(custom_op=custom_op,
                                     runners=[runner],
                                     tuning_config=config,
                                     inputs=[x, w])
        tuner.choose_one(
            custom_op=bucketed_op,
            runners=[runner],
            tuning_config=bucketed_config,
            inputs=[torch.randn(16 + 8 * rank, 32, device='cuda'), w])
    # The 16-row bucket, which every rank profiled.
    _, bucketed_tactic = tuner.choose_one(custom_op=bucketed_op,
                                          runners=[runner],
                                          tuning_config=bucketed_config,
                                          inputs=[x, w])
    tactics = dist.tp_cp_allgather(obj=(tactic, bucketed_tactic))
    dist.barrier()
    return rank, tactics


@pytest.mark.skipif(torch.cuda.device_count() < 2,
                    reason="Requires at least 2 GPUs for this test")
@pytest.mark.parametrize("seeded_rank", [1])
@pytest.mark.parametrize(
    "strategy",
    [
        DistributedTuningStrategy.BROADCAST,
        DistributedTuningStrategy.PARALLEL,
    ],
)
@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
def test_rank_disagreeing_cache_does_not_deadlock(strategy, seeded_rank,
                                                  mpi_pool_executor):
    world_size = 2
    results = list(
        mpi_pool_executor.map(_rank_disagreeing_cache_worker,
                              *zip(*[(world_size, strategy, seeded_rank)] *
                                   world_size),
                              timeout=300))
    assert len(results) == world_size
    for _, tactics in results:
        assert len(set(tactics)) == 1, f"ranks disagree: {tactics}"


@pytest.mark.parametrize("use_cuda_graph", [False, True])
def test_global_timer_vs_cuda_event(use_cuda_graph, monkeypatch):
    """Verify globaltimer and cuda-event backends are statistically indistinguishable."""

    class PureGemmRunner(TunableRunner):

        def get_valid_tactics(self, inputs: List[FakeTensor],
                              profile: OptimizationProfile,
                              **kwargs) -> List[int]:
            return [0]

        def forward(self,
                    /,
                    inputs: List[torch.Tensor],
                    *,
                    tactic: int = 0,
                    **kwargs) -> torch.Tensor:
            assert tactic == 0
            return inputs[0] @ inputs[1]

    # Keep full profiling repeats enabled to reduce measurement noise.
    monkeypatch.setenv("TLLM_AUTOTUNER_DISABLE_SHORT_PROFILE", "1")

    gemm_shapes = [
        (256, 4096, 11008),
        (512, 8192, 8192),
    ]
    num_trials = 6
    rel_tol = 0.05
    stat_zscore = 3.0
    abs_tol_ms = 0.01

    runner = PureGemmRunner()
    tuning_config = TuningConfig(use_cuda_graph=use_cuda_graph)
    tuner = AutoTuner()
    trial_rows = []

    for m, k, n in gemm_shapes:
        x = torch.randn(m, k, device='cuda', dtype=torch.float16)
        w = torch.randn(k, n, device='cuda', dtype=torch.float16)

        event_times = []
        gt_times = []

        # Interleave both backends to avoid drift effects from neighboring load.
        for _ in range(num_trials):
            tuner._use_global_timer = False
            event_times.append(
                tuner._profile_single_kernel(
                    runner=runner,
                    inputs=[x, w],
                    tactic=0,
                    tuning_config=tuning_config,
                    use_cuda_graph=use_cuda_graph,
                ))

            tuner._use_global_timer = True
            gt_times.append(
                tuner._profile_single_kernel(
                    runner=runner,
                    inputs=[x, w],
                    tactic=0,
                    tuning_config=tuning_config,
                    use_cuda_graph=use_cuda_graph,
                ))

            event_ms = event_times[-1]
            gt_ms = gt_times[-1]
            abs_diff = abs(gt_ms - event_ms)
            rel_diff = abs_diff / event_ms if event_ms > 0 else float('inf')
            trial_rows.append((m, k, n, len(event_times), event_ms, gt_ms,
                               abs_diff, rel_diff))

        event_mean = statistics.fmean(event_times)
        gt_mean = statistics.fmean(gt_times)
        event_var = statistics.variance(event_times)
        gt_var = statistics.variance(gt_times)
        mean_diff = abs(gt_mean - event_mean)
        rel_diff = mean_diff / event_mean

        # Two-sample mean delta should be small vs a fixed tolerance and
        # indistinguishable within sampling noise.
        combined_sem = math.sqrt(event_var / num_trials + gt_var / num_trials)
        allowed_diff = max(abs_tol_ms, rel_tol * event_mean,
                           stat_zscore * combined_sem)

        assert event_mean > 0, (
            f"({m},{k},{n}): cuda event mean should be positive, got {event_mean}"
        )
        assert gt_mean > 0, (
            f"({m},{k},{n}): globaltimer mean should be positive, got {gt_mean}"
        )
        assert mean_diff <= allowed_diff, (
            f"({m},{k},{n}): timing backends are distinguishable "
            f"(cuda_event_mean={event_mean:.4f}ms, "
            f"globaltimer_mean={gt_mean:.4f}ms, "
            f"relative_diff={rel_diff * 100:.2f}%, "
            f"allowed_diff={allowed_diff:.4f}ms, "
            f"combined_sem={combined_sem:.4f}ms, "
            f"event_samples={event_times}, gt_samples={gt_times})")

    # Visible with `pytest -s`; otherwise captured by pytest.
    print("\nGlobaltimer vs cuda-event trial comparison")
    print(f"cuda_graph={use_cuda_graph}, trials_per_shape={num_trials}")
    print("-" * 102)
    print(
        f"{'shape (M,K,N)':>21} {'trial':>5} {'cuda_event (ms)':>16} "
        f"{'globaltimer (ms)':>17} {'abs diff (ms)':>14} {'rel diff (%)':>13}")
    print("-" * 102)
    for m, k, n, trial, event_ms, gt_ms, abs_diff, rel_diff in trial_rows:
        print(f"{f'({m},{k},{n})':>21} {trial:>5d} "
              f"{event_ms:>16.4f} {gt_ms:>17.4f} "
              f"{abs_diff:>14.4f} {rel_diff * 100:>13.2f}")
    print("-" * 102)


def _make_shapes(*sizes):
    """Convert size-tuples into Tuple[torch.Size, ...] for _find_nearest_profile."""
    return tuple(torch.Size(s) for s in sizes)


class TestSpecBoundsChecking:
    """Bounds-checking in AutoTuner._find_nearest_profile and AutoTuner._optimization_profiles."""

    def setup_method(self):
        AutoTuner._find_nearest_profile.cache_clear()

    @pytest.mark.parametrize("entry", ["find_nearest", "optimization_profiles"])
    @pytest.mark.parametrize(
        "spec_class,input_idx,dim_idx",
        [
            pytest.param("dynamic", 5, 0, id="dynamic_input_idx_out_of_range"),
            pytest.param("dynamic", 0, 10, id="dynamic_dim_idx_out_of_range"),
            pytest.param("dynamic", -1, 0, id="dynamic_negative_input_idx"),
            pytest.param("dynamic", 0, -1, id="dynamic_negative_dim_idx"),
            pytest.param(
                "constraint", 3, 0, id="constraint_input_idx_out_of_range"),
            pytest.param(
                "constraint", 0, 7, id="constraint_dim_idx_out_of_range"),
            pytest.param(
                "constraint", -1, 0, id="constraint_negative_input_idx"),
            pytest.param("constraint", 0, -1, id="constraint_negative_dim_idx"),
        ],
    )
    def test_oob_spec_skipped(self, entry, spec_class, input_idx, dim_idx):
        from tensorrt_llm._torch.autotuner import ConstraintSpec
        if spec_class == "dynamic":
            spec = DynamicTensorSpec(input_idx=input_idx,
                                     dim_idx=dim_idx,
                                     gen_tuning_buckets=(1, 2))
            dyn_specs = (spec, )
            con_specs = ()
        else:
            spec = ConstraintSpec(input_idx=input_idx,
                                  dim_idx=dim_idx,
                                  infer_shape=lambda shapes: 1)
            dyn_specs = ()
            con_specs = (spec, )

        if entry == "find_nearest":
            shapes = _make_shapes([4, 8])
            result = AutoTuner._find_nearest_profile(
                shapes,
                dynamic_tensor_specs=dyn_specs,
                constraint_specs=con_specs)
            assert result == ((4, 8), )
        else:
            tuner = AutoTuner()
            x = torch.rand([4, 8])
            # Constraint-only configs need a dynamic spec to drive the cartesian product.
            if not dyn_specs:
                dyn_specs = (DynamicTensorSpec(input_idx=0,
                                               dim_idx=0,
                                               gen_tuning_buckets=(1, )), )
            config = TuningConfig(dynamic_tensor_specs=dyn_specs,
                                  constraint_specs=con_specs)
            profiles = tuner._optimization_profiles(config, [x])
            # OOB spec skipped — profile generation still produces at least one profile.
            assert len(profiles) >= 1


def test_single_pair_shortcut(monkeypatch):
    """Single (runner, tactic) candidate must bypass the timed profile loop.

    When ``_profile_runners`` sees exactly one (runner, tactic) pair, it
    must (1) skip ``_profile_single_kernel`` entirely, (2) still fire the
    ``do_preparation`` hook for runners that opt in, (3) fire exactly one
    ``forward()`` to drive any JIT side effect, and (4) record the pair
    in the profiling cache. Multi-tactic ops in the same fixture must
    still use the timed path.
    """

    profile_calls: List[Any] = []

    def _track(self, runner, inputs, tactic, tuning_config, **kwargs):
        profile_calls.append(tactic)
        return 1.0 + len(profile_calls) * 0.01

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", _track)

    forward_calls: List[tuple] = []

    class PrepRunner(TunableRunner):

        def unique_id(self):
            return ()

        def get_valid_tactics(self, inputs: List[FakeTensor],
                              profile: OptimizationProfile,
                              **kwargs) -> List[int]:
            return [0]

        def forward(self,
                    /,
                    inputs: List[torch.Tensor],
                    *,
                    tactic: int = -1,
                    do_preparation: bool = False,
                    **kwargs) -> torch.Tensor:
            forward_calls.append((tactic, do_preparation))
            if do_preparation:
                return None
            x, w = inputs
            return x @ w

    tuner = AutoTuner.get()
    tuner.clear_cache()
    lines = _capture_autotuner_debug_lines(monkeypatch)
    x = torch.randn(M, 64, device="cuda")
    w = torch.randn(64, 128, device="cuda")

    # Single (runner, tactic): shortcut must fire.
    op_single = "autotuner_test::single_pair_shortcut"
    with autotune():
        _, tactic = tuner.choose_one(op_single, [PrepRunner()], TuningConfig(),
                                     [x, w])
    assert tactic == 0
    assert profile_calls == [], (
        f"_profile_single_kernel must not be called for single-pair op; "
        f"got {profile_calls}")
    assert forward_calls == [
        (-1, True), (0, False)
    ], (f"Expected do_preparation then exactly one forward(tactic=0); "
        f"got {forward_calls}")
    assert len(tuner.profiling_cache.get_specific_custom_op(op_single)) == 1, (
        "single-pair shortcut must still record the (runner, tactic) entry")
    # The shortcut bypasses the timed loop but must not bypass the candidate
    # log: 0.000 is the recorded-without-profiling marker, and the format is
    # the timed path's, so one regex reads a run's log whichever path ran.
    assert any(
        line.startswith(f"[Autotuner] Candidate: custom_op={op_single}, ")
        and line.endswith("time=0.000ms") for line in lines), (
            f"single-pair shortcut must log its candidate; got {lines}")

    # Multi-tactic on the same fixture: timed profile path must still run.
    forward_calls.clear()
    op_multi = "autotuner_test::single_pair_shortcut_multi"
    with autotune():
        tuner.choose_one(op_multi, [GemmRunner()], TuningConfig(), [x, w])
    # GemmRunner exposes 3 tactics -> 3 profile calls.
    assert len(profile_calls) == 3, (
        f"Multi-tactic op must hit _profile_single_kernel per tactic; "
        f"got {len(profile_calls)} ({profile_calls})")


def test_single_pair_shortcut_failure_is_logged_as_inf(monkeypatch):
    """A failing single-pair run still gets a Candidate record, as inf.

    The timed path lists failed candidates as inf next to the ones that ran;
    the shortcut must match, or a run whose only candidate crashed would show
    neither a Candidate nor a Selected line and read as if the op was never
    tuned. choose_one itself must not raise: the fallback (runner 0, tactic
    -1) covers the op, same as an all-failed timed loop."""

    class FailingRunner(TunableRunner):

        def unique_id(self):
            return ()

        def get_valid_tactics(self, inputs: List[FakeTensor],
                              profile: OptimizationProfile,
                              **kwargs) -> List[int]:
            return [0]

        # No do_preparation in the signature: the shortcut fires that hook
        # OUTSIDE its try (same as the timed path), so a runner that raises
        # there crashes choose_one before the candidate is ever attempted --
        # this test is about the attempted-and-failed candidate.
        def forward(self,
                    /,
                    inputs: List[torch.Tensor],
                    *,
                    tactic: int = -1,
                    **kwargs) -> torch.Tensor:
            raise RuntimeError("single-pair candidate crash")

    tuner = AutoTuner.get()
    tuner.clear_cache()
    lines = _capture_autotuner_debug_lines(monkeypatch)
    x = torch.randn(M, 64, device="cuda")
    w = torch.randn(64, 128, device="cuda")

    op = "autotuner_test::single_pair_shortcut_failure"
    with autotune():
        runner, tactic = tuner.choose_one(op, [FailingRunner()], TuningConfig(),
                                          [x, w])
    assert tactic == -1, "an all-failed op must fall back to tactic -1"
    assert any(
        line.startswith(f"[Autotuner] Candidate: custom_op={op}, ")
        and line.endswith("time=infms") for line in lines
    ), (f"a failed single-pair candidate must be logged as inf; got {lines}")


def test_cutedsl_nvfp4_heuristic_matches_full_sweep(monkeypatch):
    """End-to-end guard for the nvMatmulHeuristics tactic generation.

    For one representative problem size, the tactic the AutoTuner selects when
    ``AutoTuner.nvmmh_config`` builds the candidates from nvMatmulHeuristics'
    top configurations must be no slower (up to a small tolerance) than the
    tactic it selects from the full CuteDSL NVFP4 tactic sweep. This validates
    that the nvMMH guidance does not cost performance.

    It additionally compares the heuristic-chosen CuteDSL kernel against the
    cuBLASLt NVFP4 GEMM on the same fp4 inputs: the CuteDSL kernel-only device
    time must be within a small tolerance of cuBLAS. Both kernel symbol names
    are logged for manual inspection -- cuBLAS exposes no API for its selected
    kernel's CTA tile / cluster shape, so that is not asserted.

    Note: the sweep and heuristic paths do NOT profile identical candidate sets
    -- nvMMH may also pick rasterization orders or swizzles the sweep does not
    enumerate -- so the exact winning tactic can differ. Only the achieved
    runtime is a meaningful invariant, hence the tolerance comparisons.

    Blackwell only (SM100/SM103) and requires the nvMatmulHeuristics library;
    skipped otherwise.
    """
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    try:
        from tensorrt_llm._utils import get_sm_version
        sm_version = get_sm_version()
    except Exception:
        sm_version = None
    if sm_version not in (100, 103):
        pytest.skip("CuteDSL NVFP4 requires SM100 (B200) / SM103 (B300)")

    from tensorrt_llm._torch.custom_ops import \
        cutedsl_matmul_heuristics as nvmmh
    if not nvmmh.IS_NVMMH_AVAILABLE:
        pytest.skip("nvMatmulHeuristics library not installed")
    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import \
        CuteDSLNVFP4BlackwellRunner

    # One representative square problem. fp4 packing / scale-factor layout
    # follows shmoo_nvfp4_cutedsl_heuristics.py::_quantize_inputs.
    m = n = k = 4096
    dtype = torch.bfloat16
    sf_vec_size = 16
    torch.manual_seed(0)
    x = torch.randn((m, k), dtype=dtype).cuda()
    w = torch.randn((n, k), dtype=dtype).cuda()
    x_sf_global = (448 * 6) / x.abs().max().float()
    w_sf_global = (448 * 6) / w.abs().max().float()
    x_fp4, x_sf = torch.ops.trtllm.fp4_quantize(x, x_sf_global, sf_vec_size,
                                                False)
    w_fp4, w_sf = torch.ops.trtllm.fp4_quantize(w, w_sf_global, sf_vec_size,
                                                False)
    alpha = torch.tensor([1.0], device="cuda")
    inputs = [x_fp4, w_fp4, x_sf, w_sf, alpha]

    runner = CuteDSLNVFP4BlackwellRunner(output_dtype=dtype)
    tuning_config = runner.__class__.tuning_config

    def _best_tactic():
        tuner = AutoTuner.get()
        tuner.clear_cache()
        with autotune():
            _, tactic = tuner.choose_one(
                "test::cutedsl_nvfp4_heuristic_match",
                [runner],
                tuning_config,
                inputs,
            )
        return tactic

    def _dominant_kernel(fn, iters=20):
        """(name, per-call device-us) of the longest-running CUDA kernel that
        fn launches, isolating kernel time from host/op overhead."""
        from torch.profiler import ProfilerActivity, profile
        fn()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(iters):
                fn()
            torch.cuda.synchronize()
        best_name, best_total, best_count = "<none>", -1.0, 1
        for e in prof.key_averages():
            t = (getattr(e, "self_device_time_total", 0)
                 or getattr(e, "self_cuda_time_total", 0))
            if t and t > best_total:
                best_name, best_total, best_count = e.key, t, max(1, e.count)
        return best_name, best_total / best_count

    # Full sweep: no nvMMH guidance.
    tuner = AutoTuner.get()
    monkeypatch.setattr(tuner, "nvmmh_config", None)
    sweep_tactic = _best_tactic()

    # nvMatmulHeuristics builds the candidates from its top 5 configurations.
    monkeypatch.setattr(tuner, "nvmmh_config", NvMMHConfig(max_tactics=5))
    heuristic_tactic = _best_tactic()

    # cuBLASLt runs its own heuristic auto-tuning; warm it under autotune().
    def _cublas_call():
        return torch.ops.trtllm.nvfp4_gemm_cublaslt(x_fp4, w_fp4, x_sf, w_sf,
                                                    alpha, dtype)

    with autotune():
        _cublas_call()
    torch.cuda.synchronize()

    # All comparisons use kernel-only device time (isolates the GEMM kernel from
    # host/op dispatch overhead), measured via the CUDA profiler.
    _, sweep_us = _dominant_kernel(lambda: runner(inputs, tactic=sweep_tactic))
    _, heuristic_us = _dominant_kernel(
        lambda: runner(inputs, tactic=heuristic_tactic))
    _, cublas_us = _dominant_kernel(_cublas_call)

    # The guidance must not degrade the achieved kernel runtime beyond this
    # tolerance. With the default max_tactics=5 the nvMMH set includes the
    # empirical best tile (its cluster ranking can still be slightly off, ~2-3%
    # on square 4096), so a tight bound catches gross regressions.
    tolerance = 1.05
    assert heuristic_us <= sweep_us * tolerance, (
        f"heuristic-pruned tactic {heuristic_tactic} ({heuristic_us:.2f} us) is "
        f">{tolerance:.2f}x slower than full-sweep tactic {sweep_tactic} "
        f"({sweep_us:.2f} us) for M={m}, N={n}, K={k}")

    # The heuristic CuteDSL kernel should beat cuBLAS or be within tolerance.
    # This is a cross-library comparison (CuteDSL vs cuBLASLt) at ~28us per call
    # profiled over only 20 iterations; run-to-run jitter easily reaches a few
    # percent from DVFS, L2 residency, and interleaving with cuBLAS autotune
    # warmup, so keep this bound looser than the intra-CuteDSL one above.
    cublas_tolerance = 1.10
    assert heuristic_us <= cublas_us * cublas_tolerance, (
        f"CuteDSL heuristic kernel ({heuristic_us:.2f} us) is "
        f">{cublas_tolerance:.2f}x slower than cuBLAS NVFP4 "
        f"({cublas_us:.2f} us) for M={m}, N={n}, K={k}")


def _nvmmh_problem(case, sm_version):
    """(runner, inputs, run, reference) of one nvMMH-aware CuTe DSL runner of
    this GPU, or None if it has none for the case; run(tactic) returns that
    tactic's output."""
    from _torch.helpers import per_block_cast_to_fp8, per_block_cast_to_fp8_e8m0

    import tensorrt_llm.quantization.utils.fp8_utils as fp8_utils
    from tensorrt_llm._torch.custom_ops import cute_dsl_custom_ops as ops

    torch.manual_seed(0)
    bf16 = torch.bfloat16
    rubin = sm_version == 107

    def randn(*shape):
        return torch.randn(*shape, device="cuda", dtype=bf16)

    def into(runner, inputs):

        def run(tactic):
            inputs[-1].fill_(float("nan"))
            runner(inputs, tactic=tactic)
            return inputs[-1]

        return run

    def returned(runner, inputs):
        return lambda tactic: runner(inputs, tactic=tactic)

    if case in ("bf16_gemm", "bf16_gemm_fp32_out"):
        # nvMMH splits K of the FP32-output router GEMM and tiles the
        # BF16-output decode GEMM narrowly.
        fp32_out = case == "bf16_gemm_fp32_out"
        m, n, k = (64, 256, 7168) if fp32_out else (64, 2112, 7168)
        c_dtype = torch.float32 if fp32_out else bf16
        a, b = randn(m, k), randn(n, k)
        runner_class = (ops.CuteDSLBf16RubinGemmRunner
                        if rubin else ops.CuteDSLBf16BlackwellGemmRunner)
        runner = runner_class(output_dtype=c_dtype)
        inputs = [a, b, torch.empty(m, n, device="cuda", dtype=c_dtype)]
        return runner, inputs, into(runner, inputs), a.float() @ b.float().t()
    if case in ("bf16_bmm", "bf16_bmm_fp8_out"):
        fp8_out = case == "bf16_bmm_fp8_out"
        if fp8_out and rubin:
            return None
        batch, m, n, k = 8, 300, 256, 512
        a, b = randn(batch, m, k), randn(batch, n, k)
        if rubin:
            runner = ops.CuteDSLBf16RubinBmmRunner()
        elif fp8_out:
            runner = ops.CuteDSLBf16BlackwellBmmFp8OutRunner()
        else:
            runner = ops.CuteDSLBf16BlackwellBmmRunner()
        c_dtype = torch.float8_e4m3fn if fp8_out else bf16
        inputs = [a, b, torch.empty(batch, m, n, device="cuda", dtype=c_dtype)]
        reference = torch.bmm(a.float(), b.float().transpose(1, 2))
        if fp8_out:
            reference = reference.to(c_dtype).float()
        return runner, inputs, into(runner, inputs), reference
    if case == "fp8_gemm":
        m, n, k = 64, 2048, 7168
        a, b = randn(m, k) / k, randn(n, k) / k
        a_fp8, a_sf = torch.ops.trtllm.fp8_quantize_1x128(a)
        b_fp8, b_sf = per_block_cast_to_fp8(b)
        runner = (ops.CuteDSLFp8RubinGemmRunner()
                  if rubin else ops.CuteDSLFp8BlackwellRunner())
        inputs = [a_fp8, b_fp8, a_sf, b_sf]
        reference = a.float() @ b.float().t()
        return runner, inputs, returned(runner, inputs), reference
    if case == "fp8_bmm":
        # On SM100 nvMMH splits the 64 K tiles in 3 (unequal slices).
        batch, m, n, k = 4, 64, 512, 8192
        a, b = randn(m, batch, k) / k, randn(batch, n, k) / k
        a_fp8, a_sf = torch.ops.trtllm.fp8_batched_quantize_1x128_permute102(a)
        b_fp8 = torch.empty_like(b, dtype=torch.float8_e4m3fn)
        b_sf = torch.empty(batch,
                           n // 128,
                           k // 128,
                           device="cuda",
                           dtype=torch.float32)
        for group in range(batch):
            b_fp8[group], b_sf[group] = per_block_cast_to_fp8(b[group])
        runner = (ops.CuteDSLFp8RubinBmmRunner()
                  if rubin else ops.CuteDSLFp8BlackwellBmmRunner())
        inputs = [
            a_fp8, b_fp8, a_sf, b_sf,
            torch.empty(batch, m, n, device="cuda", dtype=bf16)
        ]
        reference = torch.einsum("mgk,gnk->gmn", a.float(), b.float())
        return runner, inputs, into(runner, inputs), reference
    if case == "mxfp8_gemm":
        if not rubin:
            return None
        # A DeepSeek-V4 decode projection; nvMMH splits its 56 K tiles.
        m, n, k = 32, 2048, 7168
        a, b = randn(m, k) / k, randn(n, k) / k
        a_fp8, a_sf = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(a)
        b_fp8, b_sf_k128 = per_block_cast_to_fp8_e8m0(b)
        b_sf = fp8_utils.transform_k128_scales_to_cutedsl_mxfp8_layout(
            b_sf_k128, mn=n, k=k)
        alpha = ops._get_mxfp8_gemm_alpha(a.device)
        runner = ops.CuteDSLMXFP8RubinLinear(output_dtype=bf16)
        inputs = [a_fp8, b_fp8, a_sf, b_sf, alpha]
        reference = a.float() @ b.float().t()
        return runner, inputs, returned(runner, inputs), reference
    assert case == "nvfp4_gemm"
    # nvMMH splits the 64 K blocks in 2 and 3 on SM100.
    m, n, k = 64, 2048, 16384
    x, w = randn(m, k), randn(n, k)
    x_scale = 2688 / x.abs().max().float()
    w_scale = 2688 / w.abs().max().float()
    x_fp4, x_sf = torch.ops.trtllm.fp4_quantize(x, x_scale, 16, False)
    w_fp4, w_sf = torch.ops.trtllm.fp4_quantize(w, w_scale, 16, False)
    alpha = (1 / (x_scale * w_scale)).reshape(1)
    inputs = [x_fp4, w_fp4, x_sf, w_sf, alpha]
    runner = (ops.CuteDSLNVFP4RubinLinear(bf16)
              if rubin else ops.CuteDSLNVFP4BlackwellRunner(bf16))
    reference = torch.ops.trtllm.nvfp4_gemm_cutlass(*inputs, bf16).float()
    return runner, inputs, returned(runner, inputs), reference


@pytest.mark.parametrize(
    "case",
    [
        "bf16_gemm",
        "bf16_gemm_fp32_out",
        "bf16_bmm",
        "bf16_bmm_fp8_out",
        "fp8_gemm",
        "fp8_bmm",
        "mxfp8_gemm",
        "nvfp4_gemm",
    ],
)
def test_nvmmh_tactics_compute_the_product(case, monkeypatch):
    """Every nvMMH-guided tactic of the SM100/SM103 or SM107 CuTe DSL
    GEMM/BMM runners is correct, including tiles, rasters and split-K
    factors outside their full sweeps."""
    from tensorrt_llm._torch.custom_ops import \
        cutedsl_matmul_heuristics as nvmmh
    from tensorrt_llm._torch.cute_dsl_utils import (
        IS_CUTLASS_DSL_AVAILABLE, IS_CUTLASS_DSL_RUBIN_AVAILABLE)
    from tensorrt_llm._utils import get_sm_version

    sm_version = get_sm_version()
    if not IS_CUTLASS_DSL_AVAILABLE or sm_version not in (100, 103, 107):
        pytest.skip("The test requires SM100/SM103/SM107 and CuTe DSL.")
    if sm_version == 107 and not IS_CUTLASS_DSL_RUBIN_AVAILABLE:
        pytest.skip("The test requires the SM107 CuTe DSL helpers.")
    if not nvmmh.IS_NVMMH_AVAILABLE:
        pytest.skip("nvMatmulHeuristics is not installed")
    from _torch.helpers import calc_diff

    problem = _nvmmh_problem(case, sm_version)
    if problem is None:
        pytest.skip(f"No nvMMH-aware {case} runner on SM{sm_version}.")
    runner, inputs, run, reference = problem
    selected = []
    select_tactics = nvmmh.select_tactics

    def recording_select_tactics(ranked, max_tactics):
        selected.append(select_tactics(ranked, max_tactics))
        return selected[-1]

    monkeypatch.setattr(nvmmh, "select_tactics", recording_select_tactics)
    monkeypatch.setattr(AutoTuner.get(), "nvmmh_config",
                        NvMMHConfig(max_tactics=3))
    tactics = runner.get_valid_tactics(inputs, None)
    # The tactics come from nvMMH, not from the full-sweep fallback.
    assert tactics and tactics == selected[-1]
    # FP8 inputs are quantized from the BF16 reference operands.
    max_diff = 1e-3 if case.startswith(("fp8", "mxfp8")) else 1e-4
    for tactic in tactics:
        output = run(tactic).float()
        torch.cuda.synchronize()
        assert torch.isfinite(output).all(), tactic
        assert calc_diff(output, reference) < max_diff, tactic


class _TacticSpaceRunner(TunableRunner):
    """Runner whose tactic space key is set by the test."""

    def __init__(self, space_key=None):
        self.space_key = space_key

    def unique_id(self):
        return ()

    def tactic_space_key(self):
        return self.space_key

    def get_valid_tactics(self, inputs: List[FakeTensor],
                          profile: OptimizationProfile, **kwargs) -> List[int]:
        return [0]

    def forward(self,
                /,
                inputs: List[torch.Tensor],
                *,
                tactic: int = -1,
                **kwargs) -> torch.Tensor:
        return inputs[0]


_TACTIC_SPACE_SHAPES = (torch.Size([16, 64]), )


def _tactic_space_cache_key(cache, runner):
    return cache.get_cache_key("test_tactic_space", runner,
                               _TACTIC_SPACE_SHAPES, TuningConfig())


def test_tactic_space_key_extends_the_cache_key():
    cache = autotuner.AutoTuner().profiling_cache
    default = _tactic_space_cache_key(cache, _TacticSpaceRunner())
    assert default == ("test_tactic_space", "_TacticSpaceRunner", "()",
                       ((16, 64), ))
    guided = _tactic_space_cache_key(cache, _TacticSpaceRunner(
        ("nvmmh", "x", 3)))
    assert guided == default + (("nvmmh", "x", 3), )
    assert _tactic_space_cache_key(cache, _TacticSpaceRunner(
        ("nvmmh", "x", 5))) != guided


def test_search_cache_misses_across_tactic_spaces():
    cache = autotuner.AutoTuner().profiling_cache
    guided = _TacticSpaceRunner(("nvmmh", "x", 3))
    cache.cache[_tactic_space_cache_key(cache, guided)] = (0, 7, 1.0)

    def search(runner):
        return cache.search_cache("test_tactic_space", [runner],
                                  _TACTIC_SPACE_SHAPES, TuningConfig())

    assert search(guided) == (True, 0, 7, 1.0)
    assert not search(_TacticSpaceRunner())[0]
    assert not search(_TacticSpaceRunner(("nvmmh", "x", 5)))[0]


def test_tactic_space_key_survives_cache_save_and_load(tmp_path):
    src = autotuner.AutoTuner().profiling_cache
    key = _tactic_space_cache_key(src,
                                  _TacticSpaceRunner(("nvmmh", "0.1.0.27", 3)))
    src.cache[key] = (0, 7, 1.0)
    path = str(tmp_path / "cache.json")
    src.save_cache(path, rank=0)

    dst = autotuner.AutoTuner().profiling_cache
    dst.load_cache(path, rank=0)
    assert dst.cache[key][1] == 7


def test_nvmmh_tactic_space_key_follows_the_policy(monkeypatch):
    from tensorrt_llm._torch.custom_ops import cute_dsl_custom_ops as ops

    tuner = AutoTuner.get()
    monkeypatch.setattr(ops.cutedsl_nvmmh, "IS_NVMMH_AVAILABLE", True)
    monkeypatch.setattr(ops.cutedsl_nvmmh, "library_version", lambda: "x")
    monkeypatch.setattr(tuner, "nvmmh_config", None)
    assert ops._nvmmh_tactic_space_key() is None
    monkeypatch.setattr(tuner, "nvmmh_config", NvMMHConfig(max_tactics=3))
    assert ops._nvmmh_tactic_space_key() == ("nvmmh", "x", 3)
    monkeypatch.setattr(ops.cutedsl_nvmmh, "IS_NVMMH_AVAILABLE", False)
    assert ops._nvmmh_tactic_space_key() is None


def test_nvfp4_unified_runner_keys_only_the_cutedsl_tactic_space(monkeypatch):
    from tensorrt_llm._torch.custom_ops import torch_custom_ops

    monkeypatch.setattr(torch_custom_ops, "IS_CUTLASS_DSL_AVAILABLE", True)
    monkeypatch.setattr(torch_custom_ops,
                        "_nvmmh_tactic_space_key",
                        lambda: ("nvmmh", "x", 3),
                        raising=False)
    runner = torch_custom_ops.NVFP4GemmUnifiedRunner
    assert runner(0, torch.bfloat16,
                  ["cutlass", "cutedsl"]).tactic_space_key() == ("nvmmh", "x",
                                                                 3)
    assert runner(0, torch.bfloat16,
                  ["cutlass", "cublaslt"]).tactic_space_key() is None


def test_locality_domain_runner_forwards_the_tactic_space_key():
    from tensorrt_llm._torch.locality_domain.autotune import \
        LocalityDomainConcurrentTunableRunner

    inner = _TacticSpaceRunner()
    wrapper = LocalityDomainConcurrentTunableRunner(
        inner, SimpleNamespace(num_partitions=2), 2, lambda *args: None)
    assert wrapper.tactic_space_key() is None
    inner.space_key = ("nvmmh", "x", 3)
    assert wrapper.tactic_space_key() == ("nvmmh", "x", 3)


def test_configure_autotuner_nvmmh_installs_the_engine_policy(monkeypatch):
    from tensorrt_llm._torch.pyexecutor.engine.model_setup import \
        configure_autotuner_nvmmh
    from tensorrt_llm.llmapi.llm_args import AutoTunerNvMMHConfig

    tuner = AutoTuner.get()
    monkeypatch.setattr(tuner, "nvmmh_config", None)
    configure_autotuner_nvmmh(
        SimpleNamespace(autotuner_nvmmh_config=AutoTunerNvMMHConfig(
            max_tactics=7)))
    assert tuner.nvmmh_config == NvMMHConfig(max_tactics=7)
    configure_autotuner_nvmmh(SimpleNamespace(autotuner_nvmmh_config=None))
    assert tuner.nvmmh_config is None


def test_merge_nvmmh_rankings_picks_the_lowest_scoring_head():
    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import \
        _merge_nvmmh_rankings

    def ranking(name, *scores):
        return [(SimpleNamespace(score=score), f"{name}{i}")
                for i, score in enumerate(scores)]

    def merge(*rankings):
        return [name for _, name in _merge_nvmmh_rankings(list(rankings))]

    # Each ranking keeps its own order, even where it is not sorted by score.
    assert merge(ranking("a", 1, 4, 2),
                 ranking("b", 3, 5)) == ["a0", "b0", "a1", "a2", "b1"]
    # Ties go to the earlier ranking.
    assert merge(ranking("a", 1, 1), ranking("b", 1)) == ["a0", "a1", "b0"]
    assert merge(ranking("a"), ranking("b", 2)) == ["b0"]
    assert merge() == []


def test_select_tactics_counts_configs_with_new_tactics():
    from tensorrt_llm._torch.custom_ops.cutedsl_matmul_heuristics import \
        select_tactics

    ranked = [(None, ["a", "b"]), (None, ["b"]), (None, ["b", "c"]),
              (None, ["d"])]
    # The second config only repeats "b", so it is not counted.
    assert select_tactics(ranked, 1) == ["a", "b"]
    assert select_tactics(ranked, 2) == ["a", "b", "c"]
    assert select_tactics(ranked, 10) == ["a", "b", "c", "d"]
    assert select_tactics([], 3) == []


@pytest.mark.parametrize("max_tactics", [True, 0, -1, "5", 2.0])
def test_nvmmh_config_rejects_non_positive_integers(max_tactics):
    with pytest.raises(ValueError, match="positive integer"):
        NvMMHConfig(max_tactics=max_tactics)


@pytest.mark.parametrize("distribution", ["random", "balanced"])
def test_trtllm_gen_moe_dummy_topk_local_experts_less_than_topk(
        distribution, monkeypatch):
    """NVBugs 6457853: autotuner warmup must not fail on EP shards where
    local_num_experts < top_k (e.g. gpt-oss-120b: 128 experts, top_k=4,
    EP64 -> 2 local experts per rank, attention-DP => use_dp=True).
    Dummy rows keep the production shape: top_k distinct ids per row, all
    local experts present, remaining slots padded with out-of-shard ids."""
    from tensorrt_llm._torch.custom_ops import trtllm_gen_custom_ops
    from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import \
        prepare_dummy_topk_and_hook

    monkeypatch.setattr(trtllm_gen_custom_ops, "_dummy_distribution",
                        lambda: distribution)
    num_tokens, top_k = 8, 4
    num_experts, local_num_experts, local_expert_offset = 128, 2, 6
    hidden_states = torch.randn(num_tokens,
                                64,
                                dtype=torch.bfloat16,
                                device="cuda")
    topk_ids = torch.randint(0,
                             num_experts, (num_tokens, top_k),
                             dtype=torch.int32,
                             device="cuda")
    topk_weights = torch.ones(num_tokens,
                              top_k,
                              dtype=torch.bfloat16,
                              device="cuda")

    with autotune():
        _, dummy_weights, dummy_ids, _ = prepare_dummy_topk_and_hook(
            topk_weights,
            topk_ids,
            hidden_states,
            None,
            1,
            TuningConfig(),
            top_k,
            num_experts,
            local_num_experts,
            None,
            None,
            None,
            local_expert_offset=local_expert_offset,
            use_dp=True)

    assert dummy_ids.shape == (num_tokens, top_k)
    assert dummy_ids.dtype == torch.int32
    assert dummy_weights.shape == (num_tokens, top_k)
    shard = range(local_expert_offset, local_expert_offset + local_num_experts)
    for row in dummy_ids.tolist():
        assert len(set(row)) == top_k, f"duplicate ids in row {row}"
        assert sum(x in shard for x in row) == local_num_experts, (
            f"expected all {local_num_experts} local experts in row {row}")
        assert all(0 <= x < num_experts for x in row), row


def test_trtllm_gen_moe_dummy_topk_is_redrawn_at_every_bucket():
    """Buckets larger than the tuned call get their own dummy routing, not the
    tuned call's rows repeated."""
    from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import (
        FP8BlockScaleMoERunner, prepare_dummy_topk_and_hook)

    num_tokens, top_k, hidden, num_experts = 8, 10, 256, 512
    hidden_states = torch.zeros(num_tokens, hidden, device="cuda")
    topk_ids = torch.randn(num_tokens, num_experts,
                           device="cuda").topk(top_k).indices.to(torch.int32)
    topk_weights = torch.ones(num_tokens, top_k, device="cuda")
    tuner = AutoTuner.get()
    with autotune():
        logits, weights, ids, config = prepare_dummy_topk_and_hook(
            topk_weights, topk_ids, hidden_states, None, 1,
            FP8BlockScaleMoERunner.get_tuning_config(1), top_k, num_experts,
            num_experts, None, None, None)
    # FP8 block-scale runner input layout; the expert weights keep their shape.
    scale = torch.ones(hidden // 128, num_tokens, device="cuda")
    weights_stack = [torch.zeros(1, device="cuda")] * 4
    inputs = [logits, None, hidden_states, scale, *weights_stack, weights, ids]
    larger = 0
    for profile in tuner._optimization_profiles(config, inputs):
        tensors = config.inputs_pre_hook(
            tuner._prepare_input_tensors(profile, inputs))
        rows = tensors[2].shape[0]
        assert tensors[-1].shape == tensors[-2].shape == (rows, top_k)
        if rows > num_tokens:
            larger += 1
            distinct = len({tuple(r) for r in tensors[-1].tolist()})
            assert distinct > num_tokens, (
                f"{rows}-row bucket profiled with {distinct} distinct routing "
                f"rows (the tuned call had {num_tokens})")
    assert larger


@pytest.mark.parametrize("use_dp", [False, True])
def test_trtllm_gen_moe_dummy_topk_is_deterministic_per_bucket(
        use_dp: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Per-bucket dummy routing is seeded by bucket row count, so it is
    independent of global CUDA RNG state, tuned call size, and supplied logits,
    and does not advance the global CUDA RNG."""
    from tensorrt_llm._torch.custom_ops import trtllm_gen_custom_ops
    from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import (
        FP8BlockScaleMoERunner, prepare_dummy_topk_and_hook)
    from tensorrt_llm._torch.moe.fused_moe.routing import RoutingMethodType

    monkeypatch.setattr(trtllm_gen_custom_ops, "_dummy_distribution",
                        lambda: "random")
    top_k, hidden, num_experts = 4, 128, 128
    weights_stack = [torch.zeros(1, device="cuda")] * 4
    tuner = AutoTuner.get()

    def collect_buckets(
            num_tokens: int, seed: int,
            with_logits: bool) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        hidden_states = torch.zeros(num_tokens, hidden, device="cuda")
        topk_ids = torch.zeros(num_tokens,
                               top_k,
                               dtype=torch.int32,
                               device="cuda")
        topk_weights = torch.ones(num_tokens, top_k, device="cuda")
        scale = torch.ones(hidden // 128, num_tokens, device="cuda")
        routing_logits = None
        if with_logits:
            routing_logits = torch.full((num_tokens, num_experts),
                                        -80.0,
                                        device="cuda")
            routing_logits[:, 0] = 80.0
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.cuda.manual_seed(seed)
            rng_start = torch.cuda.get_rng_state()
            with autotune():
                logits, weights, ids, config = prepare_dummy_topk_and_hook(
                    topk_weights,
                    topk_ids,
                    hidden_states,
                    routing_logits,
                    RoutingMethodType.Llama4,
                    FP8BlockScaleMoERunner.get_tuning_config(1),
                    top_k,
                    num_experts,
                    num_experts,
                    None,
                    None,
                    None,
                    use_dp=use_dp)
            assert logits is None
            assert torch.equal(torch.cuda.get_rng_state(), rng_start)
            inputs = [
                logits, None, hidden_states, scale, *weights_stack, weights, ids
            ]
            out = {}
            for profile in tuner._optimization_profiles(config, inputs):
                tensors = tuner._prepare_input_tensors(profile, inputs)
                rng_before = torch.cuda.get_rng_state()
                tensors = config.inputs_pre_hook(tensors)
                assert torch.equal(torch.cuda.get_rng_state(), rng_before)
                rows = tensors[2].shape[0]
                if rows == num_tokens:
                    assert tensors[-2] is weights
                    assert tensors[-1] is ids
                out[rows] = (tensors[-2].clone(), tensors[-1].clone())
        return out

    ref = collect_buckets(32, seed=111, with_logits=False)
    diff_seed_and_logits = collect_buckets(32, seed=999, with_logits=True)
    diff_call_size = collect_buckets(16, seed=777, with_logits=False)

    assert {16, 32, 64} <= ref.keys()
    for rows in (16, 32, 64):
        for other in (diff_seed_and_logits, diff_call_size):
            torch.testing.assert_close(other[rows][0],
                                       ref[rows][0],
                                       rtol=0,
                                       atol=0)
            torch.testing.assert_close(other[rows][1],
                                       ref[rows][1],
                                       rtol=0,
                                       atol=0)
    assert not torch.equal(ref[16][1], ref[32][1][:16])
    assert len({tuple(row) for row in ref[64][1].tolist()}) > 32


def test_trtllm_gen_moe_dummy_routing_logits_is_deterministic_per_bucket(
) -> None:
    """With need_dummy_topk=False, generated routing_logits are seeded per
    token count and do not advance the global CUDA RNG."""
    from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import \
        prepare_dummy_topk_and_hook
    from tensorrt_llm._torch.moe.fused_moe.routing import RoutingMethodType

    top_k, hidden, num_experts = 4, 128, 128

    def run_once(num_tokens: int,
                 seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden_states = torch.zeros(num_tokens, hidden, device="cuda")
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.cuda.manual_seed(seed)
            rng_start = torch.cuda.get_rng_state()
            with autotune():
                logits, weights, ids, config = prepare_dummy_topk_and_hook(
                    None, None, hidden_states, None, RoutingMethodType.Llama4,
                    TuningConfig(), top_k, num_experts, num_experts, None, None,
                    None)
            assert weights is None and ids is None
            assert logits is not None
            assert logits.shape == (num_tokens, num_experts)
            assert logits.dtype == torch.bfloat16
            assert torch.equal(torch.cuda.get_rng_state(), rng_start)

            resized_hidden = torch.zeros(64, hidden, device="cuda")
            rng_before = torch.cuda.get_rng_state()
            out_none = config.inputs_pre_hook([None, None, resized_hidden])[0]
            assert torch.equal(torch.cuda.get_rng_state(), rng_before)

            rng_before = torch.cuda.get_rng_state()
            out_mismatch = config.inputs_pre_hook(
                [logits, None, resized_hidden])[0]
            assert torch.equal(torch.cuda.get_rng_state(), rng_before)
        return logits.clone(), out_none.clone(), out_mismatch.clone()

    init_a, hook_none_a, hook_mismatch_a = run_once(32, seed=111)
    init_b, hook_none_b, hook_mismatch_b = run_once(32, seed=999)
    init_64, _, _ = run_once(64, seed=777)

    torch.testing.assert_close(init_a, init_b, rtol=0, atol=0)
    torch.testing.assert_close(hook_none_a, hook_none_b, rtol=0, atol=0)
    torch.testing.assert_close(hook_none_a, hook_mismatch_a, rtol=0, atol=0)
    torch.testing.assert_close(hook_none_a, hook_mismatch_b, rtol=0, atol=0)
    torch.testing.assert_close(hook_none_a, init_64, rtol=0, atol=0)
    assert not torch.equal(init_a, init_64[:32])


@pytest.mark.parametrize(
    "routing_case",
    [
        ("deepseek_ungrouped", 384, 6, 1, 1, 1.5),
        ("deepseek_grouped", 256, 8, 8, 4, 2.5),
        ("minimax2", 256, 8, None, None, None),
    ],
    ids=lambda case: case[0],
)
def test_trtllm_gen_moe_dummy_topk_bias_does_not_collapse_experts(
    routing_case: tuple[str, int, int, Optional[int], Optional[int],
                        Optional[float]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DeepSeekV3 and MiniMax2 dummy routing must use zero correction bias so
    sigmoid(logits) + bias spreads tokens across experts instead of collapsing
    onto ~top_k random-bias winners."""
    from tensorrt_llm._torch.custom_ops import trtllm_gen_custom_ops
    from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import \
        prepare_dummy_topk_and_hook
    from tensorrt_llm._torch.moe.fused_moe.routing import RoutingMethodType

    monkeypatch.setattr(trtllm_gen_custom_ops, "_dummy_distribution",
                        lambda: "random")
    name, num_experts, top_k, n_group, topk_group, scale = routing_case
    routing_type = (RoutingMethodType.MiniMax2
                    if name == "minimax2" else RoutingMethodType.DeepSeekV3)
    num_tokens = 256
    hidden_states = torch.zeros(num_tokens, 128, device="cuda")
    topk_ids = torch.zeros(num_tokens, top_k, dtype=torch.int32, device="cuda")
    topk_weights = torch.ones(num_tokens, top_k, device="cuda")

    with autotune():
        _, _, ids, _ = prepare_dummy_topk_and_hook(topk_weights,
                                                   topk_ids,
                                                   hidden_states,
                                                   None,
                                                   routing_type,
                                                   TuningConfig(),
                                                   top_k,
                                                   num_experts,
                                                   num_experts,
                                                   n_group,
                                                   topk_group,
                                                   scale,
                                                   use_dp=False)

    counts = torch.bincount(ids.reshape(-1), minlength=num_experts)
    active = int((counts > 0).sum().item())
    max_load = int(counts.max().item())
    # Expected active experts > 95% of num_experts and max load << num_tokens;
    # a unit-normal bias collapses active experts to ~15-30 with max_load ~256.
    assert active > int(0.8 * num_experts), (
        f"{name}: only {active}/{num_experts} active experts (max={max_load})")
    assert max_load < num_tokens // 4, (
        f"{name}: collapsed expert load max={max_load} for {num_tokens} tokens")


def test_fp4_moe_tunes_on_dummy_topk_and_runs_on_runtime_topk(monkeypatch):
    """With precomputed top-k (attention DP), the tuner gets the local-shard dummy top-k and the
    kernel the runtime top-k: restoring the runtime tensors must not reach the tuner's inputs."""
    from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import \
        FP4BlockScaleMoERunner

    seen = {}

    def fake_choose_one(self, custom_op, runners, tuning_config, inputs,
                        **kwargs):
        seen["tuner"] = list(inputs)
        return runners[0], -1

    def fake_forward(self,
                     inputs,
                     tactic,
                     output=None,
                     prerouted=None,
                     lamport_out=None):
        seen["kernel"] = list(inputs)
        return [torch.zeros(1, device="cuda")]

    monkeypatch.setattr(AutoTuner, "choose_one", fake_choose_one)
    monkeypatch.setattr(FP4BlockScaleMoERunner, "forward", fake_forward)
    num_tokens, top_k = 8, 4
    num_experts, local_num_experts, local_expert_offset = 32, 8, 8
    hidden_states = torch.zeros(num_tokens,
                                64,
                                dtype=torch.uint8,
                                device="cuda")
    # Expert 0 lies outside this rank's shard; the dummy never picks it.
    topk_ids = torch.zeros(num_tokens, top_k, dtype=torch.int32, device="cuda")
    topk_weights = torch.ones(num_tokens,
                              top_k,
                              dtype=torch.bfloat16,
                              device="cuda")
    # Weights, scales and biases: the op only passes them on.
    passthrough = [torch.zeros(1, device="cuda")] * 13
    scalars = (num_experts, top_k, None, None, 128, local_expert_offset,
               local_num_experts, None, 1, True)

    with autotune():
        torch.ops.trtllm.fp4_block_scale_moe_runner(None,
                                                    None,
                                                    hidden_states,
                                                    *passthrough,
                                                    *scalars,
                                                    topk_weights=topk_weights,
                                                    topk_ids=topk_ids,
                                                    use_dp=True)

    tuner_ids = seen["tuner"][-1]
    assert tuner_ids is not topk_ids and seen["tuner"][0] is None
    assert ((tuner_ids >= local_expert_offset) &
            (tuner_ids < local_expert_offset + local_num_experts)).all()
    assert seen["kernel"][-1] is topk_ids
    assert seen["kernel"][-2] is topk_weights


_FP8_MOE_OP = "trtllm::fp8_block_scale_moe_runner"
_needs_trtllm_gen_moe = pytest.mark.skipif(
    not is_blackwell_datacenter(),
    reason="TRTLLM-Gen MoE kernels need SM100 or SM103")


def _fp8_block_scale_moe(num_experts: int, use_dp: bool = False) -> None:
    """One pre-routed TRTLLM-Gen FP8 block-scale MoE call on an 8-expert shard of random weights."""
    from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import \
        fp8_block_scale_moe_runner
    from tensorrt_llm._torch.moe.fused_moe.routing import RoutingMethodType

    tokens, hidden, inter, top_k, local = 64, 512, 512, 2, 8
    gen = torch.Generator(device="cuda").manual_seed(0)

    def fp8(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, device="cuda",
                           generator=gen).to(torch.float8_e4m3fn)

    def scale(*shape: int) -> torch.Tensor:
        return torch.rand(*shape, device="cuda", generator=gen) + 0.5

    weights, ids = torch.rand(tokens, num_experts, device="cuda",
                              generator=gen).topk(top_k)
    fp8_block_scale_moe_runner(None,
                               None,
                               fp8(tokens, hidden),
                               scale(hidden // 128, tokens),
                               fp8(local, 2 * inter, hidden),
                               scale(local, 2 * inter // 128, hidden // 128),
                               fp8(local, hidden, inter),
                               scale(local, hidden // 128, inter // 128),
                               num_experts,
                               top_k,
                               None,
                               None,
                               None,
                               inter,
                               0,
                               local,
                               None,
                               int(RoutingMethodType.Renormalize),
                               topk_weights=weights.to(torch.bfloat16),
                               topk_ids=ids.to(torch.int32),
                               use_dp=use_dp)


@_needs_trtllm_gen_moe
def test_trtllm_gen_moe_tactics_file_keeps_routing_configurations_apart(
        tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A tactics file reused under another EP size, attention-DP mode or dummy distribution re-tunes that
    configuration instead of serving it another one's tactics; the first one still reuses its own."""
    from tensorrt_llm._torch.custom_ops import trtllm_gen_custom_ops

    tuner = AutoTuner.get()
    path = str(tmp_path / "tactics.json")

    def profiled(num_experts: int = 8,
                 use_dp: bool = False,
                 distribution: str = "random") -> int:
        monkeypatch.setattr(trtllm_gen_custom_ops, "_dummy_distribution",
                            lambda: distribution)
        tuner.clear_cache()
        tuner.reset_statistics()
        # One bucket per pass: the key is the one a full sweep writes.
        with autotune(cache_path=path, skip_dynamic_tuning_buckets=True):
            _fp8_block_scale_moe(num_experts, use_dp=use_dp)
        return tuner.stats.tuned_op_profiled_configs.get(_FP8_MOE_OP, 0)

    try:
        assert profiled() > 0
        for other in (dict(num_experts=16), dict(use_dp=True),
                      dict(distribution="balanced")):
            assert profiled(**other) > 0, f"{other} took another's tactics"
        assert profiled() == 0, "the first configuration re-tuned"
    finally:
        tuner.clear_cache()
        tuner.reset_statistics()


@pytest.mark.parametrize("custom_op_prefix", [None, "gemm"])
def test_post_tune_merge_tactics_min_time_and_subset_kept(custom_op_prefix):
    tuner = autotuner.AutoTuner()
    tuner.mapping = Mapping(world_size=2, rank=0, tp_size=2)

    r0 = {
        ("gemm", "X"): (0, ("cutlass", 10), 1.0),
        ("q", "A"): (0, ("trtllm", ), 1.0)
    }
    r1 = {
        ("gemm", "X"): (0, ("cublaslt", 0), 0.5),
        ("gemm:helper", "Y"): (0, ("cutlass", 5), 1.0),
        ("vae", "B"): (0, ("cutlass", 2), 1.0)
    }

    class _FakeDist:

        def tp_cp_allgather(self, obj):
            if custom_op_prefix is None:
                assert obj == r0
                return [r0, r1]
            assert obj == {("gemm", "X"): r0[("gemm", "X")]}
            return [
                obj, {
                    key: val
                    for key, val in r1.items() if key[0].startswith("gemm")
                }
            ]

    tuner._dist = _FakeDist()
    tuner.profiling_cache.cache = dict(r0)
    tuner.post_tune_merge_tactics(custom_op_prefix=custom_op_prefix)

    cache = tuner.profiling_cache.cache
    assert cache[("gemm", "X")] == (0, ("cublaslt", 0), 0.5)
    assert cache[("gemm:helper", "Y")] == r1[("gemm:helper", "Y")]
    assert cache[("q", "A")] == r0[("q", "A")]
    if custom_op_prefix is None:
        assert cache[("vae", "B")] == r1[("vae", "B")]
    else:
        assert ("vae", "B") not in cache


def test_post_tune_merge_tactics_single_rank_noop():
    tuner = autotuner.AutoTuner()
    tuner.mapping = Mapping(world_size=1, rank=0, tp_size=1)
    tuner._dist = None
    original = {("gemm", "X"): (0, ("cutlass", 10), 1.0)}
    tuner.profiling_cache.cache = dict(original)
    tuner.post_tune_merge_tactics()
    assert tuner.profiling_cache.cache == original


def test_post_tune_merge_tactics_counts_a_changed_runner():
    """A merge that hands this rank another runner's tactic of the same id changes its choice;
    one that only takes a peer's faster time for the same choice does not."""
    tuner = autotuner.AutoTuner()
    tuner.mapping = Mapping(world_size=2, rank=0, tp_size=2)
    r0 = {("gemm", "X"): (0, 3, 1.0), ("q", "A"): (0, -1, 2.0)}
    r1 = {("gemm", "X"): (1, 3, 0.5), ("q", "A"): (0, -1, 1.0)}

    class _FakeDist:

        def tp_cp_allgather(self, obj):
            return [obj, r1]

    tuner._dist = _FakeDist()
    tuner.profiling_cache.cache = dict(r0)
    assert tuner.post_tune_merge_tactics() == 1
    assert tuner.profiling_cache.cache == r1


@pytest.mark.parametrize("tp_size,cp_size", [(1, 4), (2, 2)])
def test_parallel_tactics_split_across_helix_cp_ranks(tp_size, cp_size):
    """Helix CP ranks share the PARALLEL tactic sweep with the TP ranks."""
    from tensorrt_llm.mapping import CpType

    world_size = tp_size * cp_size
    tactics = list(range(11))
    shares = []
    for rank in range(world_size):
        tuner = autotuner.AutoTuner()
        mapping = Mapping(world_size=world_size,
                          rank=rank,
                          tp_size=tp_size,
                          cp_size=cp_size,
                          cp_config={"cp_type": CpType.HELIX})
        tuner.setup_distributed_state(mapping, dist=object())
        assert tuner._is_distributed()
        assert tuner._tuning_group() == (world_size, rank)
        shares.append(
            tuner._maybe_parallelize_tactics(
                tactics, DistributedTuningStrategy.PARALLEL))
        assert tuner._maybe_parallelize_tactics(
            tactics, DistributedTuningStrategy.MERGE) == tactics

    # Every tactic is tuned on exactly one rank.
    assert sorted(t for share in shares for t in share) == tactics


def test_parallel_tactics_split_skips_non_helix_cp_ranks():
    """Non-Helix CP keeps the TP-only tuning group."""
    from tensorrt_llm.mapping import CpType

    tuner = autotuner.AutoTuner()
    mapping = Mapping(world_size=4,
                      rank=3,
                      tp_size=1,
                      cp_size=4,
                      cp_config={"cp_type": CpType.ULYSSES})
    tuner.setup_distributed_state(mapping, dist=object())
    assert tuner._tuning_group() == (1, 0)
    assert not tuner._is_distributed()
    tactics = list(range(5))
    assert tuner._maybe_parallelize_tactics(
        tactics, DistributedTuningStrategy.PARALLEL) == tactics


@pytest.mark.parametrize("num_tactics", [0, 1, 3, 15, 16, 17])
@pytest.mark.parametrize("offset", [0, 1, 7, 15])
def test_parallel_tactics_short_list_partitions_without_duplicates(
        num_tactics: int, offset: int) -> None:
    from types import SimpleNamespace

    tactics = list(range(num_tactics))
    shards = []
    for rank in range(16):
        tuner = SimpleNamespace(_is_distributed=lambda: True,
                                _tuning_group=lambda: (16, rank))
        selected = autotuner.AutoTuner._maybe_parallelize_tactics(
            tuner, tactics, DistributedTuningStrategy.PARALLEL, offset=offset)
        shards.append(selected)
    assert sorted(tactic for shard in shards for tactic in shard) == tactics
    assert max(map(len, shards)) - min(map(len, shards)) <= 1
    assert sum(not shard for shard in shards) == max(0, 16 - num_tactics)


def test_profiling_cache_enum_tactic_roundtrip(tmp_path):
    # An enum tactic must survive save -> load: repr("<Enum.X: v>") isn't
    # ast.literal_eval-parsable, so the cache serializes tactic.value instead.
    class _Tac(enum.IntEnum):
        TRTLLM = -1

    key = ("op::x", "Runner", "(1,)")
    src = autotuner.AutoTuner().profiling_cache
    src.cache[key] = (0, _Tac.TRTLLM, 1.0)
    path = str(tmp_path / "cache.json")
    src.save_cache(path, rank=0)  # must not raise

    dst = autotuner.AutoTuner().profiling_cache
    dst.load_cache(path, rank=0)
    assert dst.cache[key][1] == _Tac.TRTLLM  # IntEnum compares equal to -1


def test_autotune_post_tune_merge_before_save(tmp_path):
    # autotune(post_tune_merge_dist=...) must merge across ranks and persist the
    # merged winner, then restore the singleton's prior distributed state.
    tuner = AutoTuner.get()
    tuner.clear_cache()
    r0 = {("gemm", "X"): (0, ("cutlass", 10), 1.0)}
    r1 = {("gemm", "X"): (0, ("cublaslt", 0), 0.5)}
    tuner.profiling_cache.cache = dict(r0)

    class _FakeDist:
        mapping = Mapping(world_size=2, rank=0, tp_size=2)

        def tp_cp_allgather(self, obj):
            return [r0, r1]

    prev_mapping, prev_dist = tuner.mapping, tuner._dist
    path = str(tmp_path / "cache.json")
    with autotune(cache_path=path, post_tune_merge_dist=_FakeDist()):
        pass

    # Merged in memory (fastest tactic won) and persisted before the context
    # exits (the saved file carries the merged winner).
    assert tuner.profiling_cache.cache[("gemm", "X")] == (0, ("cublaslt", 0),
                                                          0.5)
    persisted = autotuner.AutoTuner().profiling_cache
    persisted.load_cache(path, rank=0)
    assert persisted.cache[("gemm", "X")][1] == ("cublaslt", 0)
    # The temporary full-world distributed state was restored.
    assert tuner.mapping is prev_mapping
    assert tuner._dist is prev_dist


def _post_tune_merge_worker(world_size):
    """Run on each MPI rank: seed a distinct cache, then merge for real."""
    rank = tensorrt_llm.mpi_rank()
    mapping = Mapping(world_size=world_size,
                      rank=rank,
                      tp_size=world_size,
                      pp_size=1)
    tuner = AutoTuner.get()
    tuner.clear_cache()
    tuner.setup_distributed_state(mapping)

    # Shared key: rank 1's tactic is faster (should win). Plus a rank-unique key.
    shared = ("gemm", "X")
    tuner.profiling_cache.cache = {
        shared: (0, ("cutlass", 10), 1.0) if rank == 0 else
        (0, ("cublaslt", 0), 0.5),
        (f"only_rank{rank}", "K"): (0, ("trtllm", ), 1.0),
    }
    tuner.post_tune_merge_tactics()

    cache = tuner.profiling_cache.cache
    return {
        "shared": cache[shared],
        "has_r0": ("only_rank0", "K") in cache,
        "has_r1": ("only_rank1", "K") in cache,
    }


@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
def test_post_tune_merge_tactics_multi_rank(mpi_pool_executor):
    # Real 2-rank merge over an actual process group (not a FakeDist): every
    # rank must converge to the same cache — the min-time winner for the shared
    # key and both ranks' unique keys kept.
    world_size = 2
    results = list(
        mpi_pool_executor.map(_post_tune_merge_worker,
                              *zip(*[(world_size, )] * world_size)))
    assert len(results) == world_size
    for r in results:
        assert r["shared"] == (0, ("cublaslt", 0), 0.5)
        assert r["has_r0"] and r["has_r1"]


def _autotune_dist_allgather_worker(world_size, init_file):
    import torch.distributed as dist

    from tensorrt_llm._torch.visual_gen.mapping import _VisualGenAutotuneDist
    rank = tensorrt_llm.mpi_rank()
    dist.init_process_group(backend="gloo",
                            init_method=f"file://{init_file}",
                            world_size=world_size,
                            rank=rank)
    try:
        # A TP-only gather would return one rank instead of the whole world.
        d = _VisualGenAutotuneDist(
            Mapping(world_size=world_size,
                    rank=rank,
                    tp_size=1,
                    pp_size=world_size))
        return d.tp_cp_allgather(f"rank{rank}")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
def test_visual_gen_autotune_dist_world_allgather(mpi_pool_executor, tmp_path):
    # _VisualGenAutotuneDist.tp_cp_allgather must gather every rank's object over
    # the default world group (not the single-rank tp subgroup), and construct
    # without running TorchDist.__init__.
    world_size = 2
    init_file = str(tmp_path / "gloo-store")
    results = list(
        mpi_pool_executor.map(_autotune_dist_allgather_worker,
                              [world_size] * world_size,
                              [init_file] * world_size))
    for got in results:
        assert got == ["rank0", "rank1"]


def test_deep_gemm_jit_warmup_buckets():
    # A bucket left out leaves a DeepGemm layout uncompiled, so it compiles
    # under traffic while holding the GIL. The layout is constant on each
    # 16-aligned window of M, so every window must hold a bucket.
    for max_m in (4096, 6144, 8192):
        b = deep_gemm_jit_warmup_buckets(max_m)
        assert list(b) == sorted(set(b)), "must be sorted and duplicate-free"
        assert b[-1] == max_m, "the bound itself must be a bucket"

        assert all(hi - lo <= 16 for lo, hi in zip(b, b[1:])), \
            "no gap may exceed 16: it would skip a 16-aligned window of M"
        windows = {(m - 1) // 16 for m in b}
        missing = [j for j in range((max_m - 1) // 16 + 1) if j not in windows]
        assert not missing, \
            f"windows with no bucket (M from {[16 * j + 1 for j in missing]})"

    # Clamping keeps a small bound from skipping warmup for larger M,
    # and a huge one from exploding the bucket count.
    assert deep_gemm_jit_warmup_buckets(256) == deep_gemm_jit_warmup_buckets(
        4096)
    # But a decode-only worker (M = batch x MTP) stays in the low band.
    assert max(deep_gemm_jit_warmup_buckets(32)) < 128
    assert deep_gemm_jit_warmup_buckets(16384) == deep_gemm_jit_warmup_buckets(
        8192)


def _record_profile_graph_pools(monkeypatch):
    """Record the pool of every profiling capture and of every owner release / abandon."""
    events = {"capture": [], "release": [], "abandon": []}
    real_capture = autotuner.nccl_window_graph_capture
    real_release = autotuner.release_nccl_window_graph_owner
    real_abandon = autotuner.abandon_nccl_window_graph_owner

    @contextlib.contextmanager
    def capture(graph, pool, **kwargs):
        events["capture"].append(pool)
        with real_capture(graph, pool, **kwargs):
            yield

    def release(pool):
        events["release"].append(pool)
        real_release(pool)

    def abandon(pool):
        events["abandon"].append(pool)
        real_abandon(pool)

    monkeypatch.setattr(autotuner, "nccl_window_graph_capture", capture)
    monkeypatch.setattr(autotuner, "release_nccl_window_graph_owner", release)
    monkeypatch.setattr(autotuner, "abandon_nccl_window_graph_owner", abandon)
    return events


def test_profiling_captures_share_one_graph_pool_per_tuning_pass(monkeypatch):
    """All profiling captures of one choose_one() tuning pass capture into one
    CUDA graph memory pool, each capture still releases its NCCL-window owner,
    and the pool is dropped when the pass ends."""
    events = _record_profile_graph_pools(monkeypatch)
    tuner = AutoTuner.get()
    tuner.clear_cache()
    x = torch.randn(M, 64, device="cuda")
    w = torch.randn(64, 128, device="cuda")
    config = TuningConfig(
        dynamic_tensor_specs=(DynamicTensorSpec(0, 0, (4, 8, 16, 32)), ))

    pools_per_pass = []
    for op in ("autotuner_test::shared_pool_a",
               "autotuner_test::shared_pool_b"):
        for v in events.values():
            v.clear()
        with autotune():
            tuner.choose_one(op, [GemmRunner()], config, [x, w])
        # 4 profiles x 3 tactics, at least one capture each.
        assert len(events["capture"]) >= 12, events["capture"]
        assert len(set(events["capture"])) == 1, (
            f"one tuning pass must use one pool; got {set(events['capture'])}")
        assert events["release"] == events["capture"]
        assert events["abandon"] == []
        assert tuner._profile_graph_pool is None
        assert tuner._profile_graph_pool_depth == 0
        pools_per_pass.append(events["capture"][0])
    assert pools_per_pass[0] != pools_per_pass[1], (
        "a new tuning pass must not reuse the dropped pool")


def test_failed_profiling_capture_moves_to_a_fresh_graph_pool(monkeypatch):
    """A capture that fails abandons its owner, and the captures after it use a
    new pool rather than the one the failed capture used."""

    class CaptureFailingRunner(GemmRunner):

        def forward(self, /, inputs, *, tactic=-1, **kwargs):
            if tactic == 0 and torch.cuda.is_current_stream_capturing():
                raise RuntimeError("tactic 0 fails under capture")
            return super().forward(inputs, tactic=tactic, **kwargs)

    events = _record_profile_graph_pools(monkeypatch)
    tuner = AutoTuner.get()
    tuner.clear_cache()
    x = torch.randn(M, 64, device="cuda")
    w = torch.randn(64, 128, device="cuda")
    with autotune():
        tuner.choose_one("autotuner_test::fresh_pool_after_failure",
                         [CaptureFailingRunner()], TuningConfig(), [x, w])

    captures = events["capture"]
    assert len(events["abandon"]) == 1, events
    failed_pool = events["abandon"][0]
    # The failed capture is the last one in its pool.
    failed_at = len(captures) - 1 - captures[::-1].index(failed_pool)
    assert captures[:failed_at + 1] == [failed_pool] * (failed_at + 1)
    after = captures[failed_at + 1:]
    assert after, "tactic 1 must still be profiled after tactic 0 fails"
    assert len(set(after)) == 1 and after[0] != failed_pool, captures
    assert events["release"] == captures[:failed_at] + after
    assert tuner._profile_graph_pool is None


def test_parallel_split_deals_pairs_across_runners(monkeypatch):
    """PARALLEL shares the (runner, tactic) pairs of all runners evenly.

    Each rank of the group profiles only its share of a profile's pairs.
    Splitting each runner's tactics on its own would put the first tactic of
    every runner on group rank 0, so ranks with low indices would build and
    time most of the candidates while the others wait at the merge. With fewer
    pairs than ranks, a rank dealt none logs no warning: the merge brings it
    the winner.
    """

    class ListedTacticsRunner(TunableRunner):

        def __init__(self, name: str, num_tactics: int):
            self.name, self.num_tactics = name, num_tactics

        def unique_id(self):
            return (self.name, )

        def get_valid_tactics(self, inputs, profile, **kwargs) -> List[int]:
            return list(range(self.num_tactics))

        def forward(self, /, inputs, *, tactic: int = -1, **kwargs):
            return inputs[0]

    timed = {}

    def record_pair(self, runner, inputs, tactic, **kwargs):
        timed.setdefault(self._tuning_group()[1], []).append(
            (runner.name, tactic))
        return 1.0

    warnings = []
    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", record_pair)
    monkeypatch.setattr(autotuner.logger, "warning_once",
                        lambda *args, **kwargs: warnings.append(args))
    group_size = 4
    op = "autotuner_test::parallel_deal"
    config = TuningConfig(
        distributed_tuning_strategy=DistributedTuningStrategy.PARALLEL)
    profile = OptimizationProfile([[StaticDim(8), StaticDim(64)]])
    x = torch.zeros(8, 64)

    def deal(runners):
        timed.clear()
        for rank in range(group_size):
            tuner = autotuner.AutoTuner()
            tuner.setup_distributed_state(Mapping(world_size=group_size,
                                                  rank=rank,
                                                  tp_size=group_size),
                                          dist=object())
            # choose_one sets these up before it profiles.
            tuner.stats.tuned_op_profiled_configs[op] = 0
            tuner.stats.failed_profiling_count[op] = set()
            tuner._profile_runners_impl(op, runners, [x], profile, config)
        return tuner, [timed.get(rank, []) for rank in range(group_size)]

    runners = [
        ListedTacticsRunner("cublas", 1),
        ListedTacticsRunner("direct", 7),
        ListedTacticsRunner("splitk", 3)
    ]
    tuner, shares = deal(runners)
    # Every pair is timed on exactly one rank, and the shares differ by at most one.
    assert sorted(pair for share in shares for pair in share) == sorted(
        (r.name, t) for r in runners for t in range(r.num_tactics))
    assert max(map(len, shares)) - min(map(len, shares)) <= 1, shares
    # The deal starts at the profile's start rank.
    start = tuner._parallel_deal_start(op, profile,
                                       DistributedTuningStrategy.PARALLEL)
    assert shares[start][0] == ("cublas", 0), (start, shares)
    # Two pairs on four ranks: two ranks are dealt none and do not warn.
    _, shares = deal([ListedTacticsRunner("direct", 2)])
    assert sorted(map(len, shares)) == [0, 0, 1, 1], shares
    assert warnings == [], warnings


@pytest.mark.parametrize("group_size", [2, 4, 16])
def test_parallel_rank_dealt_no_pair_runs_the_merged_winner(
        monkeypatch: pytest.MonkeyPatch, group_size: int) -> None:
    """choose_one on a PARALLEL rank that profiles nothing returns the winner
    the group found: with one (runner, tactic) pair, all ranks the deal skips
    get it from the merge without warning."""

    class SingleTacticRunner(TunableRunner):

        def get_valid_tactics(self, inputs, profile, **kwargs) -> List[int]:
            return [7]

        def forward(self, /, inputs, *, tactic: int = -1, **kwargs):
            return inputs[0]

    profiled = []

    def record_pair(self, runner, inputs, tactic, **kwargs):
        profiled.append((self._tuning_group()[1], tactic))
        return 1.0

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", record_pair)
    warnings = []
    monkeypatch.setattr(autotuner.logger, "warning_once",
                        lambda *args, **kwargs: warnings.append(args))
    gathered = {}

    class _AllgatherDist:
        """tp_cp_allgather of the ranks run so far, in rank order, matched call by call."""

        def __init__(self, rank):
            self.rank = rank

        def tp_cp_allgather(self, obj):
            calls = gathered.setdefault(self.rank, [])
            calls.append(obj)
            n = len(calls) - 1
            return [
                gathered[r][n] for r in sorted(gathered) if len(gathered[r]) > n
            ]

    op = "autotuner_test::parallel_rank_without_pairs"
    config = TuningConfig(
        distributed_tuning_strategy=DistributedTuningStrategy.PARALLEL)
    runner = SingleTacticRunner()
    inputs = [torch.zeros(8, 64), torch.zeros(64, 32)]

    def tuner_for(rank):
        tuner = autotuner.AutoTuner()
        tuner.setup_distributed_state(Mapping(world_size=group_size,
                                              rank=rank,
                                              tp_size=group_size),
                                      dist=_AllgatherDist(rank))
        tuner.is_tuning_mode = True
        return tuner

    profile = tuner_for(0)._optimization_profiles(config, inputs)[0]
    profiling_rank = tuner_for(0)._parallel_deal_start(
        op, profile, DistributedTuningStrategy.PARALLEL)
    results = {}
    ranks = [profiling_rank
             ] + [rank for rank in range(group_size) if rank != profiling_rank]
    for rank in ranks:
        results[rank] = tuner_for(rank).choose_one(op, [runner], config, inputs)
    assert profiled == [(profiling_rank, 7)], profiled
    assert all(result == (runner, 7) for result in results.values()), results
    assert warnings == [], warnings


def _parallel_rank1_timings(
        monkeypatch: pytest.MonkeyPatch, op: str, config: TuningConfig,
        rows: int,
        peer_rows: int) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
    """What rank 1 of a PARALLEL group of two times in a tune-mode ``choose_one`` of ``rows``
    rows while rank 0 tunes a call of ``peer_rows`` rows and has nothing cached: the tactics
    it times for each profile (by row count), and the share of them a deal of that profile
    gives it."""

    class FourTacticRunner(TunableRunner):

        def get_valid_tactics(self, inputs, profile, **kwargs) -> List[int]:
            return [0, 1, 2, 3]

        def forward(self, /, inputs, *, tactic: int = -1, **kwargs):
            return inputs[0]

    timed: dict[int, list[int]] = {}

    def record_pair(self, runner: TunableRunner, inputs: List[torch.Tensor],
                    tactic: int, **kwargs) -> float:
        timed.setdefault(inputs[0].shape[0], []).append(tactic)
        return 1.0

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", record_pair)
    tuner = autotuner.AutoTuner()

    class PeerDist:

        def tp_cp_allgather(self, obj: Any) -> list:
            # A tuple: the profiles each rank tunes and their cache hits.
            if isinstance(obj, tuple):
                keys = [
                    p.get_opt_shapes() for p in tuner._optimization_profiles(
                        config, [torch.zeros(peer_rows, 64)])
                ]
                return [(keys, [False] * len(keys)), obj]
            return [obj, obj]

    tuner.setup_distributed_state(Mapping(world_size=2, rank=1, tp_size=2),
                                  dist=PeerDist())
    tuner.is_tuning_mode = True
    inputs = [torch.zeros(rows, 64)]
    tuner.choose_one(op, [FourTacticRunner()], config, inputs)
    shares = {
        p.get_opt_shapes()[0][0]:
        tuner._maybe_parallelize_tactics(
            [0, 1, 2, 3],
            DistributedTuningStrategy.PARALLEL,
            offset=tuner._parallel_deal_start(
                op, p, DistributedTuningStrategy.PARALLEL))
        for p in tuner._optimization_profiles(config, inputs)
    }
    return timed, shares


@pytest.mark.parametrize("rows,peer_rows", [(8, 8), (16, 24)])
def test_parallel_deals_only_profiles_every_rank_profiles(
        monkeypatch: pytest.MonkeyPatch, rows: int, peer_rows: int) -> None:
    """Under PARALLEL a rank times its share of a profile's (runner, tactic) pairs only when
    every rank of the group profiles it. With attention DP the ranks profile their own row
    counts: a profile another rank does not profile is timed in full here."""
    config = TuningConfig(
        distributed_tuning_strategy=DistributedTuningStrategy.PARALLEL)
    timed, shares = _parallel_rank1_timings(
        monkeypatch, "autotuner_test::parallel_deal_shared_profiles", config,
        rows, peer_rows)
    assert len(shares[rows]) == 2, shares
    expected = shares[rows] if rows == peer_rows else [0, 1, 2, 3]
    assert timed == {rows: expected}, timed


def test_parallel_deals_each_bucket_profile_on_its_own(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """A call with dynamic buckets tunes one profile per bucket, and each is dealt or timed in
    full on its own: the buckets both ranks tune are dealt, and the row count only this rank
    has (attention DP) is timed in full."""
    config = TuningConfig(
        dynamic_tensor_specs=(DynamicTensorSpec(0, 0, (8, 16)), ),
        distributed_tuning_strategy=DistributedTuningStrategy.PARALLEL)
    timed, shares = _parallel_rank1_timings(
        monkeypatch, "autotuner_test::parallel_deal_bucket_profiles", config,
        24, 40)
    assert sorted(shares) == [8, 16, 24], shares
    assert len(shares[8]) == len(shares[16]) == 2, shares
    assert timed == {8: shares[8], 16: shares[16], 24: [0, 1, 2, 3]}, timed


def test_parallel_search_cache_picks_fastest_runner():
    """After a PARALLEL merge a shape can hold one entry per runner.

    The lookup must return the fastest of them; other strategies keep one
    entry per shape and return the first runner found.
    """
    runners = [
        GemmRunner(),
        GemmRunnerWithAttributes(block_size=128, num_warps=4)
    ]
    shapes = (torch.Size([M, 64]), torch.Size([64, 128]))
    for strategy, expected in ((DistributedTuningStrategy.PARALLEL, 1),
                               (DistributedTuningStrategy.INDEPENDENT, 0)):
        config = TuningConfig(distributed_tuning_strategy=strategy)
        cache = autotuner.AutoTunerProfilingCache()
        for runner, tactic, ms in ((runners[0], 0, 2.0), (runners[1], 1, 1.0)):
            cache[cache.get_cache_key("autotuner_test::parallel_lookup", runner,
                                      shapes, config)] = (0, tactic, ms)
        hit, runner_id, tactic, _ = cache.search_cache(
            "autotuner_test::parallel_lookup", runners, shapes, config)
        assert hit and runner_id == expected, (strategy, runner_id)


def test_parallel_deal_start_is_stable_and_spread():
    """Each profile's PARALLEL deal starts at a rank derived from the op and
    the shapes: the same on every rank and in every process, and spread over
    the group so a runner's costly tactics do not land on the same ranks."""
    group_size = 16
    starts = []
    for m in range(1, 129):
        profile = autotuner.OptimizationProfile(
            [[autotuner.StaticDim(m),
              autotuner.StaticDim(7168)],
             [autotuner.StaticDim(7168),
              autotuner.StaticDim(2048)]])
        per_rank = set()
        for rank in range(group_size):
            tuner = autotuner.AutoTuner()
            tuner.setup_distributed_state(Mapping(world_size=group_size,
                                                  rank=rank,
                                                  tp_size=group_size),
                                          dist=object())
            per_rank.add(
                tuner._parallel_deal_start("autotuner_test::deal", profile,
                                           DistributedTuningStrategy.PARALLEL))
        assert len(per_rank) == 1, (m, per_rank)
        starts.append(per_rank.pop())
    assert set(starts) == set(range(group_size)), sorted(set(starts))


def test_shared_builds_set_aside_profiles_built_elsewhere(
        monkeypatch, tmp_path):
    """With DeepGEMM's builds shared across ranks, a rank runs the profiles it
    claims first. One whose kernel another rank is building is set aside rather
    than failed and runs after the others; a profile another rank claimed runs
    last, once that rank has run it."""
    calls: List[int] = []

    class SharedBuildRunner(TunableRunner):

        def unique_id(self):
            return ()

        def get_valid_tactics(self, inputs: List[FakeTensor],
                              profile: OptimizationProfile,
                              **kwargs) -> List[int]:
            return [0]

        def forward(self,
                    /,
                    inputs: List[torch.Tensor],
                    *,
                    tactic: int = -1,
                    **kwargs) -> torch.Tensor:
            m = inputs[0].shape[0]
            calls.append(m)
            if m in (2, 4) and calls.count(m) == 1:
                raise RuntimeError(
                    f"command failed with exit code 75:\n{jit_share.BUSY_MARK} 0"
                )
            return inputs[0]

    monkeypatch.setattr(jit_share, "enabled", lambda: True)
    monkeypatch.setattr(jit_share, "start_fraction", lambda: 0.0)
    monkeypatch.setenv(jit_share.SHARE_DIR_ENV, str(tmp_path))
    tuner = AutoTuner.get()
    tuner.clear_cache()
    op = "autotuner_test::shared_builds"
    config = TuningConfig(dynamic_tensor_specs=(DynamicTensorSpec(
        0, 0, (1, 2, 4, 8)), ),
                          build_strategy=BuildStrategy.SHARED)
    real_claim = jit_share.SharedSweep.claim
    # Another rank holds the claim on the last profile (M = 8) and has run it.
    monkeypatch.setattr(jit_share.SharedSweep, "claim",
                        lambda self, i: i != 3 and real_claim(self, i))
    monkeypatch.setattr(jit_share.SharedSweep, "wait_done",
                        lambda self, i: calls.append(-i))
    with autotune():
        tuner.choose_one(op, [SharedBuildRunner()], config,
                         [torch.zeros(8, 64, device="cuda")])
    assert calls == [1, 2, 4, 2, 4, -3, 8], calls
    assert not tuner.stats.failed_profiling_count[op]
    assert len(tuner.profiling_cache.get_specific_custom_op(op)) == 4
    assert jit_share._DEFER_ENV not in os.environ
    assert jit_share._DEADLINE_ENV not in os.environ


def test_shared_builds_set_aside_a_timed_profile_whose_kernel_is_busy(
        monkeypatch, tmp_path):
    """The ranks split a sweep by profile when its first profile has one tactic.
    A later profile with several tactics is timed, and a tactic whose kernel
    another rank is building does not fail there either: the profile is set
    aside and timed again, every tactic, after the others."""
    calls: List[tuple] = []

    class MixedTacticsRunner(TunableRunner):

        def unique_id(self):
            return ()

        def get_valid_tactics(self, inputs: List[FakeTensor],
                              profile: OptimizationProfile,
                              **kwargs) -> List[int]:
            return [0] if inputs[0].shape[0] == 1 else [0, 1]

        def forward(self,
                    /,
                    inputs: List[torch.Tensor],
                    *,
                    tactic: int = -1,
                    **kwargs) -> torch.Tensor:
            m = inputs[0].shape[0]
            calls.append((m, tactic))
            if (m, tactic) == (2, 0) and calls.count((2, 0)) == 1:
                raise RuntimeError(
                    f"command failed with exit code 75:\n{jit_share.BUSY_MARK} 0"
                )
            if tactic == 1:
                torch.cuda._sleep(1_000_000)  # The slower tactic.
            return inputs[0] + 1

    monkeypatch.setattr(jit_share, "enabled", lambda: True)
    monkeypatch.setattr(jit_share, "start_fraction", lambda: 0.0)
    monkeypatch.setenv(jit_share.SHARE_DIR_ENV, str(tmp_path))
    tuner = AutoTuner.get()
    tuner.clear_cache()
    op = "autotuner_test::shared_builds_timed_busy"
    config = TuningConfig(dynamic_tensor_specs=(DynamicTensorSpec(
        0, 0, (1, 2, 4)), ),
                          build_strategy=BuildStrategy.SHARED)
    runners = [MixedTacticsRunner()]
    with autotune():
        tuner.choose_one(op, runners, config,
                         [torch.zeros(4, 64, device="cuda")])
    assert not tuner.stats.failed_profiling_count[op]
    after_m4 = max(i for i, (m, _) in enumerate(calls) if m == 4)
    assert {t for m, t in calls[after_m4:] if m == 2} == {0, 1}, calls
    assert len(tuner.profiling_cache.get_specific_custom_op(op)) == 3
    _, tactic = tuner.choose_one(op, runners, config,
                                 [torch.zeros(2, 64, device="cuda")])
    assert tactic == 0
    tuner.clear_cache()


def test_deep_gemm_jit_share_builds_each_kernel_once(tmp_path, monkeypatch):
    """DeepGEMM's compiler wrapper builds a kernel in the process that claims
    it. Others copy the published cubin, report busy while it is being built if
    asked to defer, and build it themselves when the claimant does not publish
    it within their wait, which an enclosing deadline cuts short."""
    # The keys computed here must match the wrapper's, which runs without the salt.
    monkeypatch.delenv(jit_share._SALT_ENV, raising=False)
    calls = tmp_path / "calls"
    compiler = tmp_path / "fake_nvcc"
    compiler.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "args = sys.argv[1:]\n"
        f"open({str(calls)!r}, 'a').write(' '.join(args) + '\\n')\n"
        "if args == ['--version']:\n"
        "    print('Cuda compilation tools, release 13.0')\n"
        "    sys.exit(0)\n"
        "out = args[args.index('--output-file') + 1]\n"
        "open(out, 'wb').write(open(args[0], 'rb').read()[::-1])\n")
    compiler.chmod(0o755)
    kernels = tmp_path / "share" / "kernels"
    env = {
        k: v
        for k, v in os.environ.items() if not k.startswith("TLLM_JIT_SHARE_")
    }
    env.update({
        jit_share.SHARE_DIR_ENV: str(tmp_path / "share"),
        jit_share._REAL_COMPILER_ENV: str(compiler),
    })

    def kernel(name: str, source: str) -> List[str]:
        work = tmp_path / name
        work.mkdir()
        (work / "kernel.cu").write_text(source)
        return [
            str(work / "kernel.cu"), "--cubin", "--output-file",
            str(work / "kernel.cubin"), "-O3"
        ]

    def run(argv: List[str], **extra_env) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-I", "-S", jit_share.__file__] +
                              argv,
                              env=dict(env, **extra_env),
                              capture_output=True,
                              text=True)

    def builds() -> int:
        return calls.read_text().count("--cubin") if calls.exists() else 0

    def claim(argv: List[str]) -> None:
        kernels.mkdir(parents=True, exist_ok=True)
        path = kernels / f"{jit_share._kernel_key(argv[0], argv)}.claim"
        path.write_text("another process\n")

    assert "release 13.0" in run(["--version"]).stdout

    for name in ("a", "b"):  # built once, then copied
        argv = kernel(name, "kernel one")
        assert run(argv).returncode == 0
        assert (tmp_path / name / "kernel.cubin").read_text() == "eno lenrek"
    assert builds() == 1

    argv = kernel("c", "kernel two")
    claim(argv)
    busy = run(argv, **{jit_share._DEFER_ENV: "1"})
    assert busy.returncode == jit_share.BUSY_EXIT_CODE
    assert jit_share.BUSY_MARK in busy.stdout and builds() == 1
    assert run(argv, **{jit_share._WAIT_ENV: "0.2"}).returncode == 0
    assert builds() == 2

    argv = kernel("d", "kernel three")
    claim(argv)
    past = {jit_share._WAIT_ENV: "600", jit_share._DEADLINE_ENV: repr(0.0)}
    assert run(argv, **past).returncode == 0
    assert builds() == 3


def test_deep_gemm_jit_share_builds_here_when_the_directory_fails(
        tmp_path, monkeypatch):
    """Where the share directory cannot be used (here its kernels directory is
    a file), DeepGEMM's compiler wrapper runs the real compiler, as without
    sharing. A kernel built here that cannot be published (the quota is full)
    is still this build's result, and is marked failed for the others."""
    calls = tmp_path / "calls"
    compiler = tmp_path / "fake_nvcc"
    compiler.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "args = sys.argv[1:]\n"
        f"open({str(calls)!r}, 'a').write(' '.join(args) + '\\n')\n"
        "out = args[args.index('--output-file') + 1]\n"
        "open(out, 'wb').write(open(args[0], 'rb').read()[::-1])\n")
    compiler.chmod(0o755)
    share = tmp_path / "share"
    share.mkdir()
    (share / "kernels").write_text("not a directory")
    work = tmp_path / "work"
    work.mkdir()
    (work / "kernel.cu").write_text("kernel one")
    output = work / "kernel.cubin"
    argv = [str(work / "kernel.cu"), "--cubin", "--output-file", str(output)]
    env = {
        k: v
        for k, v in os.environ.items() if not k.startswith("TLLM_JIT_SHARE_")
    }
    env.update({
        jit_share.SHARE_DIR_ENV: str(share),
        jit_share._REAL_COMPILER_ENV: str(compiler),
    })
    run = subprocess.run([sys.executable, "-I", "-S", jit_share.__file__] +
                         argv,
                         env=env,
                         capture_output=True,
                         text=True)
    assert run.returncode == 0, run.stderr
    assert output.read_text() == "eno lenrek"
    assert calls.read_text().count("--cubin") == 1

    def quota_full(output: str, cubin: str) -> None:
        raise OSError(errno.EDQUOT, os.strerror(errno.EDQUOT))

    monkeypatch.setattr(jit_share, "_publish", quota_full)
    kernels = tmp_path / "kernels"
    kernels.mkdir()
    assert jit_share._build(str(compiler), argv, str(output),
                            str(kernels / "k.cubin"),
                            str(kernels / "k.failed")) == 0
    assert (kernels / "k.failed").exists()
    assert calls.read_text().count("--cubin") == 2


def test_jit_share_wrapper_needs_a_private_directory(tmp_path):
    """DeepGEMM runs the compiler wrapper found in its directory, so the wrapper
    is written to and used from a directory only this user can write to: one
    another user could write to, or a symlink, is refused."""
    if os.statvfs(tmp_path).f_flag & os.ST_NOEXEC:
        pytest.skip("the temporary directory does not allow executing files")
    private = tmp_path / "private"
    wrapper = jit_share._write_wrapper(str(private))
    assert wrapper is not None and os.access(wrapper, os.X_OK)
    assert os.stat(private).st_mode & 0o077 == 0
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o777)
    assert jit_share._write_wrapper(str(shared)) is None
    link = tmp_path / "link"
    link.symlink_to(private)
    assert jit_share._write_wrapper(str(link)) is None


def test_jit_share_wrapper_stays_where_only_this_user_can_replace_it(
        tmp_path, monkeypatch):
    """DeepGEMM runs the compiler wrapper at its path for the life of the
    process, so the wrapper goes where no other user can rename a directory on
    that path: this user's directory in a sticky (or private) temporary
    directory first, the share directory only if no one else can write to it."""
    sticky = tmp_path / "tmp"
    sticky.mkdir()
    sticky.chmod(0o1777)
    monkeypatch.setattr(tempfile, "tempdir", str(sticky))
    mine = str(sticky / f"tllm_jit_share_{os.getuid()}")
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o777)
    assert jit_share._wrapper_dirs(str(shared)) == [mine]
    private = tmp_path / "private"
    private.mkdir()
    private.chmod(0o700)
    assert jit_share._wrapper_dirs(str(private)) == [mine, str(private / "bin")]
    sticky.chmod(0o777)  # others could rename this user's directory in it
    assert jit_share._wrapper_dirs(str(private)) == [str(private / "bin")]


def test_jit_share_install_moves_past_an_unusable_wrapper_directory(
        tmp_path, monkeypatch):
    """install() writes DeepGEMM's compiler wrapper to the first of its
    directories that can hold it and makes that wrapper DeepGEMM's compiler."""
    if os.statvfs(tmp_path).f_flag & os.ST_NOEXEC:
        pytest.skip("the temporary directory does not allow executing files")
    bad, good = str(tmp_path / "bad"), str(tmp_path / "good")
    write = jit_share._write_wrapper
    monkeypatch.setattr(jit_share, "_wrapper_dirs",
                        lambda share_dir: [bad, good])
    monkeypatch.setattr(jit_share, "_write_wrapper", lambda d: None
                        if d == bad else write(d))
    monkeypatch.setattr(jit_share, "_installed", False)
    compiler = tmp_path / "nvcc"
    compiler.write_text("#!/bin/sh\n")
    compiler.chmod(0o700)
    # install() sets these; registering them first makes the test restore them.
    for name in ("DG_JIT_NVCC_COMPILER", "DG_JIT_CACHE_DIR",
                 jit_share._SALT_ENV, jit_share._PROCESS_ENV):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    monkeypatch.setenv(jit_share.SHARE_DIR_ENV, str(tmp_path / "share"))
    monkeypatch.setenv(jit_share._REAL_COMPILER_ENV, str(compiler))
    assert jit_share.install()
    assert os.path.dirname(os.environ["DG_JIT_NVCC_COMPILER"]) == good
    assert os.environ[jit_share._REAL_COMPILER_ENV] == str(compiler)


def test_jit_share_install_needs_a_directory_other_users_cannot_write(
        tmp_path, monkeypatch):
    """Every process runs the kernels it finds in the share directory, so
    install() shares builds only when the directory, and the ones it holds
    kernels in, belong to this user and other users cannot write to them."""
    if os.statvfs(tmp_path).f_flag & os.ST_NOEXEC:
        pytest.skip("the temporary directory does not allow executing files")
    monkeypatch.setattr(jit_share, "_wrapper_dirs",
                        lambda share_dir: [str(tmp_path / "bin")])
    monkeypatch.setattr(jit_share, "_installed", False)
    compiler = tmp_path / "nvcc"
    compiler.write_text("#!/bin/sh\n")
    compiler.chmod(0o700)
    # install() sets these; registering them first makes the test restore them.
    for name in ("DG_JIT_NVCC_COMPILER", "DG_JIT_CACHE_DIR",
                 jit_share._SALT_ENV, jit_share._PROCESS_ENV):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    share = tmp_path / "share"
    share.mkdir()
    share.chmod(0o777)
    monkeypatch.setenv(jit_share.SHARE_DIR_ENV, str(share))
    monkeypatch.setenv(jit_share._REAL_COMPILER_ENV, str(compiler))
    with pytest.warns(RuntimeWarning, match="other users cannot write"):
        assert not jit_share.install()
    assert "DG_JIT_NVCC_COMPILER" not in os.environ
    share.chmod(0o755)
    (share / "cute").chmod(0o777)
    with pytest.warns(RuntimeWarning, match="cute"):
        assert not jit_share.install()
    (share / "cute").chmod(0o755)
    assert jit_share.install()
    assert os.environ["DG_JIT_CACHE_DIR"] == str(share / "deep_gemm")


def test_shared_kernel_cache_exports_and_loads(monkeypatch, tmp_path):
    """A CuTe DSL kernel stored in a shared runner cache is exported, and the
    cache of another process (a second instance here) loads it instead of
    compiling it. A kernel claimed but not yet exported is busy inside
    defer_busy_builds, and a miss once the wait runs out otherwise."""
    exported = {}

    def export(kernel, obj, name, meta):
        exported[name] = kernel
        for path in (meta, obj):
            with open(path, "w") as f:
                f.write(name)

    monkeypatch.setenv(jit_share.SHARE_DIR_ENV, str(tmp_path))
    monkeypatch.setattr(jit_share, "enabled", lambda: True)
    monkeypatch.setenv(jit_share._WAIT_ENV, "0.1")
    monkeypatch.setattr(jit_share, "_cute_identity", lambda: "test")
    monkeypatch.setattr(jit_share, "_export_kernel", export)
    monkeypatch.setattr(jit_share, "_load_kernel", lambda obj, name, meta:
                        ("loaded", exported[name]))
    first, second = (jit_share.SharedKernelCache("Runner") for _ in range(2))

    def claims() -> int:
        return len(list((tmp_path / "cute").glob("*.claim")))

    with jit_share.sharing_kernels():
        assert (1, "tile") not in first  # claimed: this process compiles it
        first[(1, "tile")] = "kernel"
        assert (1, "tile") in second
        assert second[(1, "tile")] == ("loaded", "kernel")
        # Another process claimed (2, "tile") and has not exported it yet.
        open(second._paths((2, "tile"))[2], "w").close()
        with jit_share.defer_busy_builds(), pytest.raises(jit_share.KernelBusy):
            _ = (2, "tile") in second
        assert (2, "tile") not in second
        before = claims()
        assert object() not in first  # its repr holds an address: not shared
        assert claims() == before
    assert (1, "tile") not in jit_share.SharedKernelCache("Runner")


def test_shared_kernel_cache_marks_a_raised_compile_failed(
        monkeypatch, tmp_path):
    """A claimed kernel that is never stored (its compile raised) is marked
    failed at the thread's next lookup, or when tuning ends: this process
    compiles it again without waiting for its own claim, and another process
    (a second instance here) stops waiting for it."""
    waits = []
    wait = jit_share._wait

    def record_wait(obj, failed):
        waits.append(os.path.exists(failed))
        return wait(obj, failed)

    monkeypatch.setenv(jit_share.SHARE_DIR_ENV, str(tmp_path))
    monkeypatch.setattr(jit_share, "enabled", lambda: True)
    monkeypatch.setenv(jit_share._WAIT_ENV, "600")
    monkeypatch.setattr(jit_share, "_cute_identity", lambda: "test")
    monkeypatch.setattr(jit_share, "_wait", record_wait)
    here, other = (jit_share.SharedKernelCache("Runner") for _ in range(2))
    with jit_share.sharing_kernels():
        assert (1, "tile") not in here  # claimed; its compile raises
        assert (1, "tile") not in here  # compiled here again
        assert (1, "tile") not in other
        assert (2, "tile") not in here  # claimed; tuning ends before a store
    assert waits == [True]
    assert len(list((tmp_path / "cute").glob("*.failed"))) == 2


def test_jit_share_waits_end_at_the_deadline(monkeypatch, tmp_path):
    """A wait for another process's sweep item or kernel ends at the deadline
    of an enclosing wait_until, however long the wait setting, so that a
    claimant that hangs delays the others by one wait at most."""
    monkeypatch.setenv(jit_share.SHARE_DIR_ENV, str(tmp_path))
    monkeypatch.setattr(jit_share, "enabled", lambda: True)
    monkeypatch.setenv(jit_share._WAIT_ENV, "600")
    monkeypatch.setattr(jit_share, "_cute_identity", lambda: "test")
    sweep = jit_share.SharedSweep("sweep")
    assert sweep.claim(0) and not sweep.claim(0)
    cache = jit_share.SharedKernelCache("Runner")
    (tmp_path / "cute").mkdir()
    open(cache._paths((1, "tile"))[2], "w").close()  # claimed elsewhere
    with jit_share.sharing_kernels(), jit_share.wait_until(0.0):
        assert not sweep.wait_done(0)
        assert (1, "tile") not in cache
    assert jit_share._DEADLINE_ENV not in os.environ
    sweep.done(0)
    assert sweep.wait_done(0)


def test_jit_share_builds_here_when_the_directory_fails(monkeypatch, tmp_path):
    """Where the share directory cannot be used (here the directories in it are
    files, so that nothing can be created in them), a process builds each
    kernel itself, as without sharing: a pass starts at the front, a sweep's
    items are all this process's, and a CuTe DSL lookup is a miss whose store
    keeps the kernel here."""
    for name in ("slots", "sweeps", "cute"):
        (tmp_path / name).write_text("not a directory")
    monkeypatch.setenv(jit_share.SHARE_DIR_ENV, str(tmp_path))
    monkeypatch.setattr(jit_share, "enabled", lambda: True)
    monkeypatch.setattr(jit_share, "_slot", None)
    monkeypatch.setattr(jit_share, "_cute_identity", lambda: "test")
    assert jit_share.start_fraction() == 0.0
    sweep = jit_share.SharedSweep("sweep")
    assert sweep.claim(0) and sweep.claim(0)
    sweep.done(0)
    assert sweep.wait_done(0)
    cache = jit_share.SharedKernelCache("Runner")
    with jit_share.sharing_kernels():
        assert (1, "tile") not in cache
        cache[(1, "tile")] = "kernel"  # its export fails
        assert (1, "tile") in cache and cache[(1, "tile")] == "kernel"


def test_tuning_in_a_build_pass_shares_through_the_pool_store_not_a_refused_dir(
        monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """With a TLLM_JIT_SHARE_DIR that install() refused, tuning inside a build pass still shares
    the runners' CuTe DSL kernels through the store of the rank's workers, which build them
    there, so the rank loads them; the refused directory is never a store."""
    from tensorrt_llm._torch.build_pool import BuildPool

    monkeypatch.setenv(jit_share.SHARE_DIR_ENV, str(tmp_path / "refused"))
    monkeypatch.setattr(jit_share, "_installed", False)
    monkeypatch.setattr(jit_share, "_pool_store", None)
    monkeypatch.setattr(BuildPool, "accepting", lambda self: True)
    with autotune():
        # No store until a worker takes a build.
        assert jit_share._cute_store() is None
        assert not jit_share._kernel_sharing_active()
        monkeypatch.setattr(jit_share, "_pool_store", str(tmp_path / "store"))
        assert jit_share._kernel_sharing_active()
        assert jit_share._cute_store() == str(tmp_path / "store")
    assert not (tmp_path / "refused").exists()


@pytest.mark.parametrize("workers_on", [False, True])
def test_build_across_ranks_runs_only_claimed_items(monkeypatch, tmp_path,
                                                    tune_mode_workers,
                                                    workers_on):
    """With several tactics under INDEPENDENT tuning, a build pass runs each
    (profile, runner, tactic) this process claims once, before profiling, and
    leaves the items other processes claimed to them; profiling then times
    every pair. A runner that cannot go to the worker processes (a local class)
    takes the same pass with them on."""
    tune_mode_workers.enabled = workers_on
    ran: List[tuple] = []
    timed: List[tuple] = []

    class TwoTacticRunner(TunableRunner):

        def unique_id(self):
            return ()

        def get_valid_tactics(self, inputs: List[FakeTensor],
                              profile: OptimizationProfile,
                              **kwargs) -> List[int]:
            return [0, 1]

        def forward(self,
                    /,
                    inputs: List[torch.Tensor],
                    *,
                    tactic: int = -1,
                    **kwargs) -> torch.Tensor:
            ran.append((inputs[0].shape[0], tactic))
            return inputs[0]

    def time_pair(self, runner, inputs, tactic, tuning_config, **kwargs):
        timed.append((inputs[0].shape[0], tactic))
        return 1.0 + tactic

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", time_pair)
    monkeypatch.setattr(jit_share, "enabled", lambda: True)
    monkeypatch.setattr(jit_share, "start_fraction", lambda: 0.0)
    monkeypatch.setenv(jit_share.SHARE_DIR_ENV, str(tmp_path))
    real_claim = jit_share.SharedSweep.claim
    # Other processes hold the odd items.
    monkeypatch.setattr(jit_share.SharedSweep, "claim",
                        lambda self, k: k % 2 == 0 and real_claim(self, k))
    tuner = AutoTuner.get()
    tuner.clear_cache()
    config = TuningConfig(dynamic_tensor_specs=(DynamicTensorSpec(0, 0,
                                                                  (2, 4)), ),
                          build_strategy=BuildStrategy.SHARED,
                          use_build_pool_in_warmup=workers_on)
    with tune_mode_workers.pass_scope(), autotune():
        tuner.choose_one("autotuner_test::build_across_ranks",
                         [TwoTacticRunner()], config,
                         [torch.zeros(4, 64, device="cuda")])
    # Items: (2, 0), (2, 1), (4, 0), (4, 1); this process holds 0 and 2.
    assert ran == [(2, 0), (4, 0)], ran
    assert sorted(timed) == [(2, 0), (2, 1), (4, 0), (4, 1)], timed


def test_jit_share_salt_ignores_file_times(tmp_path):
    """Copies of the same files installed at different times give the same
    salt, as each node installs its own copy; different contents do not."""
    for name, stamp in (("a", 1_000_000), ("b", 2_000_000)):
        (tmp_path / name).mkdir()
        compiler = tmp_path / name / "nvcc"
        compiler.write_text("compiler")
        os.utime(compiler, (stamp, stamp))
    salt_a = jit_share._salt(str(tmp_path / "a" / "nvcc"))
    assert salt_a == jit_share._salt(str(tmp_path / "b" / "nvcc"))
    (tmp_path / "b" / "nvcc").write_text("another compiler")
    assert salt_a != jit_share._salt(str(tmp_path / "b" / "nvcc"))


def test_excluded_op_reuses_the_sweep_profiled_in_this_process(monkeypatch):
    """Once this process has profiled an exclude_from_cache op's sweep, later
    tuning-mode calls hit those entries instead of walking the sweep again, and
    input tensors are only built for the profiles that missed the cache."""
    tuner = AutoTuner.get()
    tuner.clear_cache()
    counts = {"sweeps": 0, "inputs": 0}
    real_profiles = tuner._optimization_profiles
    real_inputs = tuner._prepare_input_tensors

    def profiles(*args, **kwargs):
        counts["sweeps"] += 1
        return real_profiles(*args, **kwargs)

    def inputs(*args, **kwargs):
        counts["inputs"] += 1
        return real_inputs(*args, **kwargs)

    monkeypatch.setattr(tuner, "_optimization_profiles", profiles)
    monkeypatch.setattr(tuner, "_prepare_input_tensors", inputs)
    config = TuningConfig(dynamic_tensor_specs=(DynamicTensorSpec(
        0, 0, (4, 8, 16, 32)), ),
                          exclude_from_cache=True)
    w = torch.randn(64, 128, device="cuda")
    op = "autotuner_test::excluded_op_sweep_reuse"
    with autotune():
        tuner.choose_one(op, [GemmRunner()], config,
                         [torch.randn(M, 64, device="cuda"), w])
        assert counts == {"sweeps": 1, "inputs": 4}
        # The same op in later layers, at swept and unswept shapes.
        for m in (M, M // 2, M):
            tuner.choose_one(op, [GemmRunner()], config,
                             [torch.randn(m, 64, device="cuda"), w])
    assert counts == {"sweeps": 1, "inputs": 4}

    # An entry this process did not profile (e.g. received from a peer) does
    # not prove the op's JIT ran here, so the call walks the sweep again.
    tuner._keys_profiled_in_process.clear()
    with autotune():
        tuner.choose_one(op, [GemmRunner()], config,
                         [torch.randn(M, 64, device="cuda"), w])
    assert counts["sweeps"] == 2
    tuner.clear_cache()


class ThreadRecordingRunner(TunableRunner):
    """One tactic. Records the thread that ran each shape, as a runner whose
    first call per shape JIT-compiles a kernel would compile it there."""
    calls: list[tuple[int, int]] = []

    def get_valid_tactics(self, inputs: List[FakeTensor],
                          profile: OptimizationProfile, **kwargs) -> List[int]:
        return [0]

    def forward(self,
                /,
                inputs: List[torch.Tensor],
                *,
                tactic: int = -1,
                **kwargs) -> torch.Tensor:
        type(self).calls.append((inputs[0].shape[0], threading.get_ident()))
        return inputs[0] @ inputs[1]


@pytest.mark.parametrize("threads, env, expect_pool", [
    (0, None, False),
    (4, None, True),
    (4, "0", False),
])
def test_parallel_jit_warmup_runs_pending_profiles_on_a_thread_pool(
        monkeypatch, threads, env, expect_pool):
    """With parallel_jit_warmup, every not-yet-tuned profile runs once on a
    thread pool before the profiling loop, which still profiles every profile
    on the calling thread. TLLM_AUTOTUNER_PARALLEL_JIT_WARMUP overrides it."""
    if env is None:
        monkeypatch.delenv("TLLM_AUTOTUNER_PARALLEL_JIT_WARMUP", raising=False)
    else:
        monkeypatch.setenv("TLLM_AUTOTUNER_PARALLEL_JIT_WARMUP", env)
    tuner = AutoTuner.get()
    tuner.clear_cache()
    ThreadRecordingRunner.calls.clear()
    buckets = (4, 8, 16, 32, 64, 128)
    config = TuningConfig(dynamic_tensor_specs=(DynamicTensorSpec(
        0, 0, buckets), ),
                          parallel_jit_warmup=threads)
    x = torch.randn(128, 64, device="cuda")
    w = torch.randn(64, 128, device="cuda")
    caller = threading.get_ident()
    with autotune():
        tuner.choose_one(f"autotuner_test::parallel_jit_warmup_{threads}_{env}",
                         [ThreadRecordingRunner()], config, [x, w])

    on_caller = {m for m, t in ThreadRecordingRunner.calls if t == caller}
    on_pool = sorted(m for m, t in ThreadRecordingRunner.calls if t != caller)
    assert on_caller == set(buckets)
    assert on_pool == (sorted(buckets) if expect_pool else [])
    tuner.clear_cache()


@pytest.mark.parametrize("unprintable_later", [False, True])
def test_parallel_jit_warmup_worker_failure_is_left_to_profiling(
        monkeypatch, unprintable_later):
    """A profile that fails on the warmup pool does not fail choose_one: the
    profiling loop still runs every profile on the calling thread, after the
    failed probes' tensors have been released without cyclic GC, even when
    a later failure's message cannot be formatted."""
    monkeypatch.delenv("TLLM_AUTOTUNER_PARALLEL_JIT_WARMUP", raising=False)
    caller = threading.get_ident()
    warmup_tensors: list[weakref.ReferenceType[torch.Tensor]] = []
    retained_while_profiling: list[bool] = []
    messages: list[str] = []
    warmup_thread_calls = threading.local()
    unprintable_failure_raised = threading.Event()
    monkeypatch.setattr(autotuner.logger, "info", messages.append)

    class UnprintableWarmupError(RuntimeError):

        def __str__(self):
            raise ReferenceError("failure message is unavailable")

    class WorkerFailingRunner(ThreadRecordingRunner):
        calls: list[tuple[int, int]] = []

        def forward(self, /, inputs, *, tactic=-1, **kwargs):
            if threading.get_ident() != caller:
                workspace = torch.empty_like(inputs[0])
                warmup_tensors.extend(
                    (weakref.ref(inputs[0]), weakref.ref(workspace)))
                if unprintable_later:
                    if getattr(warmup_thread_calls, "has_failed", False):
                        unprintable_failure_raised.set()
                        raise UnprintableWarmupError()
                    warmup_thread_calls.has_failed = True
                raise RuntimeError("fails on warmup threads only")
            retained_while_profiling.append(
                any(reference() is not None for reference in warmup_tensors))
            return super().forward(inputs, tactic=tactic, **kwargs)

    tuner = AutoTuner.get()
    tuner.clear_cache()
    buckets = (4, 8, 16, 32, 64, 128)
    config = TuningConfig(dynamic_tensor_specs=(DynamicTensorSpec(
        0, 0, buckets), ),
                          parallel_jit_warmup=2 if unprintable_later else 4)
    x = torch.randn(128, 64, device="cuda")
    w = torch.randn(64, 128, device="cuda")
    gc_enabled = gc.isenabled()
    gc.disable()
    try:
        with autotune():
            tuner.choose_one(
                "autotuner_test::parallel_jit_warmup_worker_failure",
                [WorkerFailingRunner()], config, [x, w])

        assert len(warmup_tensors) == 2 * len(buckets)
        if unprintable_later:
            assert unprintable_failure_raised.is_set()
        assert retained_while_profiling and not any(retained_while_profiling)
        assert all(reference() is None for reference in warmup_tensors)
        assert {m for m, _ in WorkerFailingRunner.calls} == set(buckets)
        assert all(t == caller for _, t in WorkerFailingRunner.calls)
        assert not tuner.stats.failed_profiling_count.get(
            "autotuner_test::parallel_jit_warmup_worker_failure")
        assert any(f"{len(buckets)} failed and are left to profiling "
                   "(RuntimeError: fails on warmup threads only)" in message
                   for message in messages)
    finally:
        tuner.clear_cache()
        if gc_enabled:
            gc.enable()
        gc.collect()


@pytest.mark.parametrize(
    "host_cpus, affinity, local_ranks, env_local, mpi_off, expected", [
        (144, 144, 4, None, False, 32),
        (64, 64, 8, None, False, 8),
        (64, 8, 8, None, False, 8),
        (64, 64, 1, "16", True, 4),
        (64, 64, RuntimeError("no node split"), None, False, 32),
    ])
def test_default_parallel_jit_warmup_threads(monkeypatch, host_cpus, affinity,
                                             local_ranks, env_local, mpi_off,
                                             expected):
    """parallel_jit_warmup=-1 uses the CPUs this rank may run on: unpinned ranks
    share the host's CPUs with the other ranks on the node, a rank pinned to a
    subset has it to itself, and the result is capped at 32."""

    def node_ranks():
        if isinstance(local_ranks, Exception):
            raise local_ranks
        return local_ranks

    monkeypatch.setattr(os, "cpu_count", lambda: host_cpus)
    monkeypatch.setattr(os, "sched_getaffinity",
                        lambda pid: set(range(affinity)))
    monkeypatch.setattr(autotuner, "local_mpi_size", node_ranks)
    monkeypatch.setattr(autotuner, "mpi_disabled", lambda: mpi_off)
    if env_local is None:
        monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    else:
        monkeypatch.setenv("LOCAL_WORLD_SIZE", env_local)
    assert autotuner._default_parallel_jit_warmup_threads() == expected


@pytest.mark.parametrize("sharing", [False, True])
def test_the_warmup_pool_runs_the_profiles_this_process_claims(
        monkeypatch, tmp_path, sharing):
    """An op with both parallel_jit_warmup and the SHARED build strategy runs
    its sweep on the warmup pool. When the processes share their JIT builds,
    the pool runs only the profiles this process claims; the profiling then
    runs every profile on the calling thread, a profile another process claimed
    once that process ran it or the wait ran out."""
    monkeypatch.delenv("TLLM_AUTOTUNER_PARALLEL_JIT_WARMUP", raising=False)
    monkeypatch.setattr(jit_share, "enabled", lambda: sharing)
    monkeypatch.setattr(jit_share, "start_fraction", lambda: 0.0)
    monkeypatch.setenv(jit_share.SHARE_DIR_ENV, str(tmp_path))
    # Another process holds the odd profiles, and never runs them.
    monkeypatch.setenv("TLLM_JIT_SHARE_WAIT_S", "0.2")
    real_claim = jit_share.SharedSweep.claim
    monkeypatch.setattr(jit_share.SharedSweep, "claim",
                        lambda self, i: i % 2 == 0 and real_claim(self, i))
    tuner = AutoTuner.get()
    tuner.clear_cache()
    ThreadRecordingRunner.calls.clear()
    buckets = (4, 8, 16, 32, 64, 128)
    config = TuningConfig(dynamic_tensor_specs=(DynamicTensorSpec(
        0, 0, buckets), ),
                          parallel_jit_warmup=4,
                          build_strategy=BuildStrategy.SHARED)
    x = torch.randn(128, 64, device="cuda")
    w = torch.randn(64, 128, device="cuda")
    caller = threading.get_ident()
    with autotune():
        tuner.choose_one(f"autotuner_test::shared_builds_on_pool_{sharing}",
                         [ThreadRecordingRunner()], config, [x, w])

    on_caller = {m for m, t in ThreadRecordingRunner.calls if t == caller}
    on_pool = sorted(m for m, t in ThreadRecordingRunner.calls if t != caller)
    assert on_caller == set(buckets)
    assert on_pool == sorted(buckets[0::2] if sharing else buckets)
    tuner.clear_cache()


@pytest.fixture
def tune_mode_workers(monkeypatch):
    """A BuildPool whose worker processes import autotuner_worker_targets."""
    from tensorrt_llm._torch import build_pool

    original = build_pool._worker_env
    here = os.path.dirname(os.path.abspath(__file__))

    def worker_env():
        env = original()
        env["PYTHONPATH"] = os.pathsep.join(p for p in (here,
                                                        env.get("PYTHONPATH"))
                                            if p)
        return env

    monkeypatch.setattr(build_pool, "_worker_env", worker_env)
    rank = build_pool.BuildPool(workers=2, enabled=True)
    monkeypatch.setattr(build_pool.BuildPool, "_instance", rank)
    yield rank
    rank.stop()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("workers_on, in_build_pass", [(True, True),
                                                       (False, True),
                                                       (True, False)],
                         ids=["workers", "workers_off", "no_build_pass"])
def test_tune_mode_builds_every_tactic_in_worker_processes_before_profiling(
        tune_mode_workers, tmp_path, monkeypatch, workers_on, in_build_pass):
    """In tune mode inside a build pass, an op that sets ``use_build_pool_in_warmup`` has the rank's
    worker processes build every (profile, tactic) its profiling times, before it profiles;
    with the workers off (``TLLM_KERNEL_BUILDER=0``), or outside a build pass, none builds
    there."""
    import autotuner_worker_targets as targets

    tune_mode_workers.enabled = workers_on
    tuner = AutoTuner.get()
    tuner.clear_cache()
    runner = targets.RecordingRunner(str(tmp_path))
    config = TuningConfig(
        dynamic_tensor_specs=(DynamicTensorSpec(0, 0, (1, 2, 4)), ),
        use_build_pool_in_warmup=True,
    )
    x = torch.randn(4, 8, device="cuda")
    # The builds there are when the first tactic is timed.
    built_at_profiling = []
    profile = AutoTuner._profile_single_kernel

    def profile_after_builds(self, *args, **kwargs):
        if not built_at_profiling:
            built_at_profiling.append(sorted(os.listdir(tmp_path)))
        return profile(self, *args, **kwargs)

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel",
                        profile_after_builds)
    build_pass = (tune_mode_workers.pass_scope()
                  if in_build_pass else contextlib.nullcontext())
    with build_pass, autotune():
        best_runner, _ = tuner.choose_one("test::tune_mode_builds", [runner],
                                          config, [x])
    assert best_runner is runner
    built = sorted(os.listdir(tmp_path))
    if workers_on and in_build_pass:
        assert built == sorted(f"m{m}-t{t}" for m in (1, 2, 4) for t in (0, 1))
        assert built_at_profiling == [built]
        assert all(
            int((tmp_path / name).read_text()) != os.getpid() for name in built)
        # The build pass stopped the workers.
        assert tune_mode_workers._pool is None
    else:
        assert built == []
    tuner.clear_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_worker_frees_the_gpu_memory_of_a_build_once_it_ends(
        tune_mode_workers, tmp_path):
    """A build that runs a kernel to compile it allocates on the rank's GPU in the worker: the
    worker frees that memory once the build ends, and the pool learns the most a build of the
    kind allocated, to start the kind's builds only while the GPU has room for them."""
    import autotuner_worker_targets as targets

    from tensorrt_llm._torch.build_pool import Build

    tune_mode_workers.max_workers = 1  # Both builds run in the same worker.
    nbytes = 512 << 20
    with tune_mode_workers.pass_scope():
        [allocated] = tune_mode_workers.build(
            [Build(f"{targets.__name__}:allocate", (nbytes, ), "allocate")])
        [recorded] = tune_mode_workers.build([
            Build(f"{targets.__name__}:record_reserved",
                  (str(tmp_path / "reserved"), ), "record")
        ])
    assert (allocated.status, recorded.status) == ("built", "built")
    assert allocated.peak_bytes >= nbytes
    assert tune_mode_workers.peak_bytes("allocate") >= nbytes
    assert int((tmp_path / "reserved").read_text()) < nbytes


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_small_inputs_of_any_dtype_reach_a_worker_with_their_values(
        tune_mode_workers, tmp_path):
    """A worker's small inputs keep their values whatever their dtype, as a prequantized FP8
    GEMM's activation at a small profile: a pickled CPU tensor of a float8 or float4 dtype does
    not load in another process."""
    import autotuner_worker_targets as targets

    from tensorrt_llm._torch.build_pool import Build

    tensors = [
        torch.arange(32 * dtype.itemsize, dtype=torch.uint8,
                     device="cuda").view(dtype).reshape(4, 8)
        for dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu,
                      torch.float4_e2m1fn_x2, torch.bfloat16)
    ]
    path = tmp_path / "made"
    with tune_mode_workers.pass_scope():
        [result] = tune_mode_workers.build([
            Build(f"{targets.__name__}:record_made",
                  (str(path), [autotuner._TensorSpec.of(t) for t in tensors]),
                  "made")
        ])
    assert result.status == "built", result.error
    assert path.read_bytes() == b"".join(
        t.view(torch.uint8).cpu().numpy().tobytes() for t in tensors)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_runner_that_builds_from_shapes_builds_on_meta_inputs_in_the_workers(
        tune_mode_workers, tmp_path):
    """A runner that ``builds_from_shapes`` builds every (profile, tactic) in the worker
    processes on meta tensors of the profile's inputs."""
    import autotuner_worker_targets as targets

    tuner = AutoTuner.get()
    tuner.clear_cache()
    runner = targets.FromShapesRunner(str(tmp_path))
    config = TuningConfig(
        dynamic_tensor_specs=(DynamicTensorSpec(0, 0, (1, 2, 4)), ),
        use_build_pool_in_warmup=True,
    )
    x = torch.randn(4, 8, device="cuda")
    with tune_mode_workers.pass_scope(), autotune():
        tuner.choose_one("test::builds_from_shapes", [runner], config, [x])
    records = {
        name: (tmp_path / name).read_text().split()
        for name in os.listdir(tmp_path)
    }
    assert sorted(records) == sorted(f"m{m}-t{t}" for m in (1, 2, 4)
                                     for t in (0, 1))
    assert all(record[0] != str(os.getpid()) and record[1:] == ["meta", "8"]
               for record in records.values())
    tuner.clear_cache()


def test_tensor_spec_remakes_the_storage_a_view_reads(monkeypatch):
    """A worker's input has the tensor's storage, padding included, and its view of it, as a
    TMA-aligned scale is a column-major view of a padded buffer, and a small tensor's values; a
    small view of a large buffer keeps its own extent only."""
    padded = torch.arange(8 * 16, dtype=torch.int32).reshape(8, 16)
    scale = padded.t()[:12, :5]
    remade = autotuner._TensorSpec.make(autotuner._TensorSpec.of(scale))
    assert remade.shape == scale.shape and remade.stride() == scale.stride()
    assert remade.storage_offset() == scale.storage_offset()
    assert remade.untyped_storage().nbytes() == padded.untyped_storage().nbytes(
    )
    assert torch.equal(remade, scale)
    # Without values, for a build from shapes: a meta tensor of the same view.
    spec = autotuner._TensorSpec.of(scale, keep_values=False)
    meta = autotuner._TensorSpec.make_meta(spec)
    assert spec.values is None and meta.is_meta
    assert (meta.shape, meta.stride(), meta.storage_offset(),
            meta.dtype) == (scale.shape, scale.stride(), scale.storage_offset(),
                            scale.dtype)
    fp4 = torch.zeros(4, 8, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    assert autotuner._TensorSpec.make_meta(
        autotuner._TensorSpec.of(
            fp4, keep_values=False)).dtype == torch.float4_e2m1fn_x2

    # A block scale keeps its values (powers of two, which a kernel decodes).
    sf = torch.tensor([[0.5, 2.0], [4.0, 1.0]])
    assert torch.equal(autotuner._TensorSpec.make(autotuner._TensorSpec.of(sf)),
                       sf)

    monkeypatch.setattr(autotuner, "_SPEC_STORAGE_SLACK_BYTES", 0)
    buffer = torch.arange(100, dtype=torch.float16)
    view = buffer[40:50]
    remade = autotuner._TensorSpec.make(autotuner._TensorSpec.of(view))
    assert torch.equal(remade, view)
    assert remade.untyped_storage().nbytes(
    ) == view.numel() * view.element_size()


@pytest.mark.parametrize("strategy,builds_in_pool", [
    (DistributedTuningStrategy.INDEPENDENT, True),
    (DistributedTuningStrategy.MERGE, False),
    (DistributedTuningStrategy.COLLECTIVE, False),
])
def test_collective_runners_never_build_in_worker_processes(
        monkeypatch, strategy, builds_in_pool):
    """MERGE and COLLECTIVE runners launch kernels that span the ranks, so their builds never go
    to the rank's worker processes, even for an op that sets ``use_build_pool_in_warmup`` while
    the workers take builds."""
    from tensorrt_llm._torch import build_pool

    monkeypatch.setattr(build_pool.BuildPool, "accepting", lambda self: True)
    config = TuningConfig(distributed_tuning_strategy=strategy,
                          use_build_pool_in_warmup=True)
    assert bool(AutoTuner()._builds_in_pool(config)) == builds_in_pool


@pytest.mark.parametrize("strategy, expect_pool", [
    pytest.param(DistributedTuningStrategy.INDEPENDENT,
                 True,
                 marks=pytest.mark.skipif(
                     not torch.cuda.is_available(),
                     reason="the thread pool runs on CUDA")),
    (DistributedTuningStrategy.COLLECTIVE, False),
])
def test_collective_ops_never_run_the_parallel_jit_warmup(
        monkeypatch, strategy, expect_pool):
    """A COLLECTIVE op launches one kernel across its group's ranks, so the thread-pool JIT
    warmup, which would launch it outside the ranks' lockstep, never runs it, even with
    TLLM_AUTOTUNER_PARALLEL_JIT_WARMUP set."""
    monkeypatch.setenv("TLLM_AUTOTUNER_PARALLEL_JIT_WARMUP", "4")
    ThreadRecordingRunner.calls.clear()
    device = "cuda" if expect_pool else "cpu"
    config = TuningConfig(dynamic_tensor_specs=(DynamicTensorSpec(
        0, 0, (4, 8, 16, 32)), ),
                          distributed_tuning_strategy=strategy)
    inputs = [
        torch.randn(32, 8, device=device),
        torch.randn(8, 16, device=device)
    ]
    tuner = AutoTuner()
    tuner._parallel_jit_warmup("autotuner_test::collective_jit_warmup",
                               [ThreadRecordingRunner()],
                               tuner._optimization_profiles(config, inputs),
                               inputs, config)
    assert bool(ThreadRecordingRunner.calls) == expect_pool


class _ThreadGroup:
    """All-gathers across the threads of a test, one thread per simulated rank.

    A rank left waiting by a peer that raised gets BrokenBarrierError after the
    timeout.
    """

    def __init__(self, size: int) -> None:
        self.size = size
        self._barrier = threading.Barrier(size, timeout=30)
        self._slots: List[Any] = [None] * size

    def allgather(self, rank: int, obj: Any) -> List[Any]:
        self._slots[rank] = obj
        self._barrier.wait()
        gathered = list(self._slots)
        self._barrier.wait()
        return gathered


class _ThreadGroupDist:
    """The Distributed calls the autotuner makes, for one rank of a _ThreadGroup."""

    def __init__(self, group: _ThreadGroup, rank: int) -> None:
        self.group, self.rank = group, rank

    def tp_cp_allgather(self, obj, **kwargs):
        return self.group.allgather(self.rank, obj)

    def tp_barrier(self):
        self.group.allgather(self.rank, None)


_SIMULATED_RANK = threading.local()


def _run_ranks(group: _ThreadGroup, fn) -> tuple:
    """fn(rank) on one thread per rank of ``group``: (per-rank results, per-rank errors)."""
    results, errors = [None] * group.size, [None] * group.size

    def target(rank: int) -> None:
        _SIMULATED_RANK.rank = rank
        try:
            results[rank] = fn(rank)
        except Exception as e:  # noqa: BLE001 - reported to the test
            errors[rank] = e

    threads = [
        threading.Thread(target=target, args=(rank, ))
        for rank in range(group.size)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)
    assert not any(thread.is_alive() for thread in threads), "a rank hung"
    return results, errors


class _CollectiveRunner(TunableRunner):
    """Fixed candidate tactics; forward does no work."""

    def __init__(self, tactics, fallback: Any = -1) -> None:
        self.tactics, self.fallback = list(tactics), fallback

    def get_valid_tactics(self, inputs, profile, **kwargs) -> List[int]:
        return list(self.tactics)

    def forward(self, /, inputs, *, tactic: int = -1, **kwargs):
        return inputs[0]

    def fallback_tactic(self, inputs, profile, **kwargs):
        return self.fallback

    def unique_id(self):
        return ("collective_test", )


def _time_by_rank(monkeypatch: pytest.MonkeyPatch, times: dict) -> list:
    """Make profiling return times[rank][tactic] (an Exception there is raised).

    Returns the (rank, tactic) pairs profiled, in order.
    """
    profiled = []

    def profile(self, runner, inputs, tactic, tuning_config, **kwargs):
        rank = _SIMULATED_RANK.rank
        profiled.append((rank, tactic))
        value = times[rank][tactic]
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", profile)
    return profiled


def _collective_tuner(group: _ThreadGroup, rank: int) -> AutoTuner:
    tuner = autotuner.AutoTuner()
    tuner.setup_distributed_state(Mapping(world_size=group.size,
                                          rank=rank,
                                          tp_size=group.size),
                                  dist=_ThreadGroupDist(group, rank))
    tuner.is_tuning_mode = True
    return tuner


_COLLECTIVE_INPUTS = [torch.zeros(8, 64)]


def _collective_ranks(size=2):
    """A simulated group of ``size`` ranks and a tuning-mode tuner for each rank."""
    group = _ThreadGroup(size)
    return group, [_collective_tuner(group, rank) for rank in range(size)]


def _choose_on_ranks(group, tuners, op, runners, config, inputs=None):
    """choose_one's tactic on every rank: (per-rank tactics, per-rank errors)."""
    inputs = _COLLECTIVE_INPUTS if inputs is None else inputs
    return _run_ranks(
        group, lambda rank: tuners[rank].choose_one(op, [runners[rank]], config,
                                                    inputs)[1])


def _tune_on_ranks(monkeypatch, times, *, strategy, runners=None, op=None):
    """choose_one on every rank of a 2-rank group; (results, errors, tuners, profiled)."""
    profiled = _time_by_rank(monkeypatch, times)
    group, tuners = _collective_ranks(len(times))
    runners = runners or [
        _CollectiveRunner(sorted(times[0])) for _ in range(group.size)
    ]
    config = TuningConfig(distributed_tuning_strategy=strategy)
    op = op or f"autotuner_test::collective_{strategy.value}"
    results, errors = _choose_on_ranks(group, tuners, op, runners, config)
    return results, errors, tuners, profiled


@pytest.mark.parametrize("strategy,expected", [
    (DistributedTuningStrategy.MERGE, 1),
    (DistributedTuningStrategy.COLLECTIVE, 2),
])
def test_collective_keeps_the_tactic_whose_slowest_rank_is_fastest(
        monkeypatch, strategy, expected):
    """A kernel spanning the ranks takes as long as its slowest rank. MERGE
    keeps the fastest rank-local winner (tactic 1, 0.5 ms on rank 0 but 2 ms
    on rank 1); COLLECTIVE keeps tactic 2, whose slowest rank takes 0.95 ms."""
    times = {0: {0: 1.0, 1: 0.5, 2: 0.9}, 1: {0: 1.0, 1: 2.0, 2: 0.95}}
    results, errors, tuners, profiled = _tune_on_ranks(monkeypatch,
                                                       times,
                                                       strategy=strategy)
    assert errors == [None, None]
    assert results == [expected, expected]
    # Every rank timed the same tactics in the same order.
    assert [t for r, t in profiled if r == 0] == [0, 1, 2]
    assert [t for r, t in profiled if r == 1] == [0, 1, 2]
    if strategy == DistributedTuningStrategy.COLLECTIVE:
        # One persisted winner on every rank, scored by its slowest rank.
        entries = [list(t.profiling_cache.cache.values()) for t in tuners]
        assert entries == [[(0, 2, 0.95)], [(0, 2, 0.95)]]


@pytest.mark.parametrize(
    "fallback,fallback_ms,expected",
    [
        (0, 1.004, 0),  # within COLLECTIVE_TIE_RTOL of the best: kept
        (0, 1.006, 1),  # slower by more: the best, the earliest of a tie
        (-1, 1.004, 1),  # no fallback among the candidates
    ])
def test_collective_ties_break_toward_the_fallback_then_list_order(
        monkeypatch, fallback, fallback_ms, expected):
    rank_times = {0: fallback_ms, 1: 1.0, 2: 1.0}
    runners = [_CollectiveRunner([0, 1, 2], fallback) for _ in range(2)]
    results, errors, _, _ = _tune_on_ranks(
        monkeypatch, {
            0: dict(rank_times),
            1: dict(rank_times)
        },
        strategy=DistributedTuningStrategy.COLLECTIVE,
        runners=runners)
    assert errors == [None, None]
    assert results == [expected, expected]


def test_collective_excludes_a_tactic_failing_on_any_rank(monkeypatch):
    """Tactic 1 is fastest on rank 0 but fails on rank 1: no rank keeps it."""
    times = {
        0: {
            0: 1.0,
            1: 0.2,
            2: 0.9
        },
        1: {
            0: 1.0,
            1: RuntimeError("launch failed"),
            2: 0.95
        }
    }
    results, errors, tuners, profiled = _tune_on_ranks(
        monkeypatch, times, strategy=DistributedTuningStrategy.COLLECTIVE)
    assert errors == [None, None]
    assert results == [2, 2]
    assert sorted(profiled) == [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]


def test_collective_ranks_must_time_the_same_candidates(monkeypatch):
    """Lists that differ would leave the ranks in different collective
    launches: every rank raises before timing any."""
    runners = [_CollectiveRunner([0, 1, 2]), _CollectiveRunner([1, 0, 2])]
    times = {rank: {0: 1.0, 1: 1.0, 2: 1.0} for rank in range(2)}
    results, errors, _, profiled = _tune_on_ranks(
        monkeypatch,
        times,
        strategy=DistributedTuningStrategy.COLLECTIVE,
        runners=runners)
    assert all(
        isinstance(e, RuntimeError) and "same candidates" in str(e)
        for e in errors), errors
    assert profiled == []


def _seed_entries(tuners, runners, op, tactics):
    """Cache tactics[rank] (None: no entry) on each rank for the test inputs."""
    config = TuningConfig(
        distributed_tuning_strategy=DistributedTuningStrategy.COLLECTIVE)
    shapes = tuple(tuners[0]._get_input_sizes(_COLLECTIVE_INPUTS))
    for tuner, runner, tactic in zip(tuners, runners, tactics):
        if tactic is not None:
            key = tuner.profiling_cache.get_cache_key(op, runner, shapes,
                                                      config)
            tuner.profiling_cache[key] = (0, tactic, 1.0)


@pytest.mark.parametrize("seeded,expected_profiled", [
    ((1, 1), False),
    ((0, None), True),
    ((0, 1), True),
])
def test_collective_cache_hit_needs_the_same_entry_on_every_rank(
        monkeypatch, seeded, expected_profiled):
    """A hit on every rank with one tactic is used as is. A miss on any rank, or
    ranks holding different tactics (they loaded different caches and would
    launch mismatched kernels), tunes again on every rank, and every rank keeps
    the same entry."""
    group, tuners = _collective_ranks()
    times = {rank: {0: 1.0, 1: 0.5, 2: 0.9} for rank in range(2)}
    profiled = _time_by_rank(monkeypatch, times)
    runners = [_CollectiveRunner([0, 1, 2]) for _ in range(2)]
    op = "autotuner_test::collective_cache_hit"
    _seed_entries(tuners, runners, op, seeded)
    config = TuningConfig(
        distributed_tuning_strategy=DistributedTuningStrategy.COLLECTIVE)
    results, errors = _choose_on_ranks(group, tuners, op, runners, config)
    assert errors == [None, None]
    assert results == [1, 1]
    assert bool(profiled) == expected_profiled
    if expected_profiled:
        # Every rank times every candidate, and every rank keeps the same entry.
        assert sorted(profiled) == [(r, t) for r in range(2) for t in range(3)]
        entries = [list(t.profiling_cache.cache.values()) for t in tuners]
        assert entries[0] == entries[1] == [(0, 1, 0.5)]


def test_collective_agreement_check_drops_entries_the_ranks_disagree_on():
    """Disagreeing entries of other shapes are dropped on every rank, so each
    misses everywhere and is tuned again before it is served."""
    group, tuners = _collective_ranks()
    runners = [_CollectiveRunner([0, 1]) for _ in range(2)]
    op = "autotuner_test::collective_cache_drop"
    _seed_entries(tuners, runners, op, (0, 1))
    config = TuningConfig(
        distributed_tuning_strategy=DistributedTuningStrategy.COLLECTIVE)
    _, errors = _run_ranks(
        group,
        lambda rank: tuners[rank]._check_collective_agreement(op, config))
    assert errors == [None, None]
    assert [len(t.profiling_cache.cache) for t in tuners] == [0, 0]


class _NoCollectives:
    """Reject communication while preserving the serving group's identity."""

    def __call__(self, *args, **kwargs):
        raise AssertionError("inference called a collective")


def _serve(tuners, runners, op, inputs_by_rank, config=None):
    """Serving lookups (tuning off, communication forbidden) on every rank."""
    config = config or TuningConfig(
        distributed_tuning_strategy=DistributedTuningStrategy.COLLECTIVE)
    tactics = []
    for rank, tuner in enumerate(tuners):
        _SIMULATED_RANK.rank = rank
        tuner.is_tuning_mode = False
        with pytest.MonkeyPatch.context() as guard:
            reject = _NoCollectives()
            guard.setattr(tuner, "_group_allgather", reject)
            guard.setattr(tuner, "_collective_barrier", reject)
            if tuner._dist is not None:
                guard.setattr(tuner._dist, "tp_cp_allgather", reject)
            tactics.append(
                tuner.choose_one(op, [runners[rank]], config,
                                 inputs_by_rank[rank])[1])
    return tactics


def test_collective_inference_lookup_is_local(monkeypatch):
    """Serving lookups never communicate and replay the entry the ranks agreed
    on while tuning."""
    group, tuners = _collective_ranks()
    _time_by_rank(monkeypatch, {rank: {0: 1.0, 1: 0.5} for rank in range(2)})
    runners = [_CollectiveRunner([0, 1]) for _ in range(2)]
    op = "autotuner_test::collective_inference"
    _seed_entries(tuners, runners, op, (1, 1))
    config = TuningConfig(
        distributed_tuning_strategy=DistributedTuningStrategy.COLLECTIVE)
    # The tuning pass finds the entry on every rank and agrees on it.
    _, errors = _run_ranks(
        group, lambda rank: tuners[rank].choose_one(op, [runners[rank]], config,
                                                    _COLLECTIVE_INPUTS))
    assert errors == [None, None]
    assert _serve(tuners, runners, op, [_COLLECTIVE_INPUTS] * 2) == [1, 1]


@pytest.mark.parametrize(
    "seeded",
    [
        (1, None),  # one rank loaded the entry, the other did not
        (0, 1),  # the ranks loaded different (stale) entries
        (1, 1),  # the same entry, but never agreed on while tuning
    ])
def test_collective_inference_without_an_agreed_entry_falls_back_on_every_rank(
        seeded):
    """Without a tuning pass that agreed on the entry, every rank serves the
    fallback (the same kernel), whatever each rank's cache holds."""
    tuners = [_collective_tuner(_ThreadGroup(2), rank) for rank in range(2)]
    runners = [_CollectiveRunner([0, 1]) for _ in range(2)]
    op = "autotuner_test::collective_unagreed"
    _seed_entries(tuners, runners, op, seeded)
    assert _serve(tuners, runners, op, [_COLLECTIVE_INPUTS] * 2) == [-1, -1]


def test_collective_inference_with_unequal_and_zero_live_rows(monkeypatch):
    """Rows that map to the one tuned bucket (here 8, 3 and 0 on three ranks) are
    served the tactic the ranks agreed on for it, without communicating."""
    group, tuners = _collective_ranks(3)
    _time_by_rank(monkeypatch, {rank: {0: 1.0, 1: 0.5} for rank in range(3)})
    runners = [_CollectiveRunner([0, 1]) for _ in range(3)]
    config = TuningConfig(
        distributed_tuning_strategy=DistributedTuningStrategy.COLLECTIVE,
        dynamic_tensor_specs=(DynamicTensorSpec(
            0, 0, (8, ), map_to_tuning_buckets=lambda x: 8), ),
        tune_max_num_tokens=8)
    op = "autotuner_test::collective_live_rows"
    results, errors = _choose_on_ranks(group, tuners, op, runners, config)
    assert errors == [None] * 3
    assert results == [1, 1, 1]
    rows = [torch.zeros(8, 64), torch.zeros(3, 64), torch.zeros(0, 64)]
    assert _serve(tuners, runners, op, [[r] for r in rows], config) == [1, 1, 1]


class _FakeProcessGroup:
    """Stands for a torch.distributed process group of a _ThreadGroup."""

    def __init__(self, group: _ThreadGroup) -> None:
        self.group = group
        self.barriers = [0] * group.size


def _route_torch_distributed(monkeypatch, process_group: _FakeProcessGroup):
    """torch.distributed calls on ``process_group`` go to its _ThreadGroup."""

    def all_gather_object(out, obj, group=None):
        assert group is process_group
        out[:] = group.group.allgather(_SIMULATED_RANK.rank, obj)

    def barrier(group=None):
        assert group is process_group
        group.barriers[_SIMULATED_RANK.rank] += 1
        group.group.allgather(_SIMULATED_RANK.rank, None)

    monkeypatch.setattr(torch.distributed, "all_gather_object",
                        all_gather_object)
    monkeypatch.setattr(torch.distributed, "barrier", barrier)
    monkeypatch.setattr(torch.distributed,
                        "get_world_size",
                        lambda group=None: group.group.size)
    monkeypatch.setattr(torch.distributed,
                        "get_rank",
                        lambda group=None: _SIMULATED_RANK.rank)


def test_collective_tunes_across_its_process_group(monkeypatch):
    """With a process group the op tunes across it, whatever the tuning
    group: here the TP group is a single rank and no Distributed is set."""
    group = _ThreadGroup(2)
    process_group = _FakeProcessGroup(group)
    _route_torch_distributed(monkeypatch, process_group)
    times = {0: {0: 1.0, 1: 0.5, 2: 0.9}, 1: {0: 1.0, 1: 2.0, 2: 0.95}}
    _time_by_rank(monkeypatch, times)
    tuners = []
    for _ in range(2):
        tuner = autotuner.AutoTuner()
        tuner.setup_distributed_state(Mapping(), dist=None)
        tuner.is_tuning_mode = True
        tuners.append(tuner)
    runners = [_CollectiveRunner([0, 1, 2]) for _ in range(2)]
    config = TuningConfig(
        distributed_tuning_strategy=DistributedTuningStrategy.COLLECTIVE,
        process_group=process_group)
    op = "autotuner_test::collective_process_group"
    results, errors = _choose_on_ranks(group, tuners, op, runners, config)
    assert errors == [None, None]
    assert results == [2, 2]
    # The barrier before each timed loop runs over the process group too.
    _, errors = _run_ranks(
        group, lambda rank: tuners[rank]._collective_barrier(config))
    assert errors == [None, None]
    assert process_group.barriers == [1, 1]


def test_collective_agreement_is_scoped_to_process_group(monkeypatch):
    """A new EP group cannot serve different agreements from its ranks' old groups."""
    group, tuners = _collective_ranks()
    runners = [_CollectiveRunner([0, 1]) for _ in range(2)]
    old_groups = [_FakeProcessGroup(group) for _ in range(2)]
    new_group = _FakeProcessGroup(group)
    _route_torch_distributed(monkeypatch, new_group)
    op = "autotuner_test::collective_group_identity"
    shapes = tuple(tuners[0]._get_input_sizes(_COLLECTIVE_INPUTS))
    config = TuningConfig(
        distributed_tuning_strategy=DistributedTuningStrategy.COLLECTIVE,
        process_group=new_group)
    for rank, tuner in enumerate(tuners):
        old_config = dataclasses.replace(config, process_group=old_groups[rank])
        tuner._record_agreed_entry(op, [runners[rank]], shapes, old_config, 0,
                                  rank)
        equivalent = dataclasses.replace(old_config)
        assert tuner._agreed_collective_entry(op, [runners[rank]], shapes,
                                             equivalent)[1] == rank
        assert tuner.profiling_cache.get_cache_key(
            op, runners[rank], shapes,
            old_config) == tuner.profiling_cache.get_cache_key(
                op, runners[rank], shapes, config)
    assert _serve(tuners, runners, op, [_COLLECTIVE_INPUTS] * 2,
                  config) == [-1, -1]


def test_collective_agreements_release_retired_groups():
    group, tuners = _collective_ranks()
    tuner = tuners[0]
    runner = _CollectiveRunner([0, 1])
    shapes = tuple(tuner._get_input_sizes(_COLLECTIVE_INPUTS))
    process_group = _FakeProcessGroup(group)
    config = TuningConfig(
        distributed_tuning_strategy=DistributedTuningStrategy.COLLECTIVE,
        process_group=process_group)
    tuner._record_agreed_entry("collective_gc", [runner], shapes, config, 0, 1)
    ref = weakref.ref(process_group)
    del config, process_group
    gc.collect()
    assert ref() is None
    assert len(tuner._collective_agreed) == 0


def test_collective_default_group_replacement_requires_new_agreement():
    """Replacing the implicit communicator invalidates serving reuse for that group."""
    group, tuners = _collective_ranks()
    runners = [_CollectiveRunner([0, 1]) for _ in range(2)]
    op = "autotuner_test::collective_default_group_identity"
    config = TuningConfig(
        distributed_tuning_strategy=DistributedTuningStrategy.COLLECTIVE)
    shapes = tuple(tuners[0]._get_input_sizes(_COLLECTIVE_INPUTS))
    for rank, tuner in enumerate(tuners):
        tuner._record_agreed_entry(op, [runners[rank]], shapes, config, 0, 1)
    assert _serve(tuners, runners, op, [_COLLECTIVE_INPUTS] * 2,
                  config) == [1, 1]
    replacement = _ThreadGroup(group.size)
    for rank, tuner in enumerate(tuners):
        tuner.setup_distributed_state(tuner.mapping,
                                      dist=_ThreadGroupDist(replacement, rank))
    assert _serve(tuners, runners, op, [_COLLECTIVE_INPUTS] * 2,
                  config) == [-1, -1]


_WORKLOADS = ("bal_full", "bal_partial", "recv_hotspot")


def _tagged_workloads():
    """Profiling workloads that append their name to the inputs, for a fake timer to read."""
    return tuple(lambda inputs, name=name: [*inputs, name]
                 for name in _WORKLOADS)


def _time_by_rank_and_workload(monkeypatch, times: dict) -> list:
    """Make profiling return times[rank][tactic][workload]; returns the (rank, tactic, workload)
    triples profiled, in order."""
    profiled = []

    def profile(self, runner, inputs, tactic, tuning_config, **kwargs):
        rank, workload = _SIMULATED_RANK.rank, inputs[-1]
        profiled.append((rank, tactic, workload))
        return times[rank][tactic][workload]

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", profile)
    return profiled


def _per_workload(full, partial, hotspot):
    return dict(zip(_WORKLOADS, (full, partial, hotspot)))


@pytest.mark.parametrize(
    "tactic_2_times,expected",
    [
        # Tactic 1 wins bal_full alone but loses on the other workloads: the mean ratio to
        # the fallback (tactic 0) keeps tactic 2.
        ((0.97, 0.95, 0.96), 2),
        # Within COLLECTIVE_TIE_RTOL of the fallback on average: the fallback stays.
        ((0.996, 0.996, 0.996), 0),
    ])
def test_collective_scores_profiling_workloads_relative_to_the_fallback(
        monkeypatch, tactic_2_times, expected):
    times = {
        rank: {
            0:
            _per_workload(1.0, 0.5, 2.0),
            1:
            _per_workload(0.90, 0.60, 2.30),
            2:
            _per_workload(*(t * f
                            for t, f in zip(tactic_2_times, (1.0, 0.5, 2.0)))),
        }
        for rank in range(2)
    }
    # The slowest rank decides each workload: rank 1 is slower on tactic 1's hotspot run.
    times[1][1]["recv_hotspot"] = 2.4
    group, tuners = _collective_ranks()
    profiled = _time_by_rank_and_workload(monkeypatch, times)
    runners = [_CollectiveRunner([0, 1, 2], fallback=0) for _ in range(2)]
    config = TuningConfig(
        distributed_tuning_strategy=DistributedTuningStrategy.COLLECTIVE,
        profiling_workloads=_tagged_workloads())
    op = "autotuner_test::collective_workloads"
    results, errors = _choose_on_ranks(group, tuners, op, runners, config)
    assert errors == [None, None]
    assert results == [expected, expected]
    # Every candidate is timed on every workload, in the same order on every rank.
    assert [(t, w) for r, t, w in profiled
            if r == 0] == [(t, w) for t in (0, 1, 2) for w in _WORKLOADS]
    assert [(t, w) for r, t, w in profiled
            if r == 1] == [(t, w) for t in (0, 1, 2) for w in _WORKLOADS]
    # One entry per shape on every rank, holding the winner's mean ratio to the fallback.
    expected_score = 1.0 if expected == 0 else sum(tactic_2_times) / 3
    for tuner in tuners:
        (entry, ) = tuner.profiling_cache.cache.values()
        assert entry[1] == expected and entry[2] == pytest.approx(
            expected_score)


def test_collective_workload_failure_on_one_rank_excludes_the_candidate(
        monkeypatch):
    times = {
        rank: {
            0: _per_workload(1.0, 1.0, 1.0),
            1: _per_workload(0.5, 0.5, 0.5),
        }
        for rank in range(2)
    }
    times[1][1]["bal_partial"] = float("inf")  # e.g. the run failed there
    group, tuners = _collective_ranks()
    _time_by_rank_and_workload(monkeypatch, times)
    runners = [_CollectiveRunner([0, 1], fallback=0) for _ in range(2)]
    config = TuningConfig(
        distributed_tuning_strategy=DistributedTuningStrategy.COLLECTIVE,
        profiling_workloads=_tagged_workloads())
    results, errors = _choose_on_ranks(
        group, tuners, "autotuner_test::collective_workload_failure", runners,
        config)
    assert errors == [None, None]
    assert results == [0, 0]


def _raise_on(monkeypatch, failing: dict) -> list:
    """Profiling raises at failing[(rank, tactic)] == workload, else returns 1 ms
    (0.5 ms for tactic 1); returns the (rank, tactic, workload) triples profiled."""
    profiled = []

    def profile(self, runner, inputs, tactic, tuning_config, **kwargs):
        rank, workload = _SIMULATED_RANK.rank, inputs[-1]
        profiled.append((rank, tactic, workload))
        if failing.get((rank, tactic)) == workload:
            raise RuntimeError(f"rank {rank} failed {workload}")
        return 0.5 if tactic == 1 else 1.0

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", profile)
    return profiled


def test_collective_failure_on_one_rank_mid_workloads_stops_every_rank(
        monkeypatch):
    """Rank 1 fails tactic 1 on its second workload: no rank times that tactic's
    third workload (whose launch rank 1 would never join), all move on to tactic
    2 together and keep the same tactic."""
    profiled = _raise_on(monkeypatch, {(1, 1): "bal_partial"})
    group, tuners = _collective_ranks()
    runners = [_CollectiveRunner([0, 1, 2], fallback=0) for _ in range(2)]
    config = TuningConfig(
        distributed_tuning_strategy=DistributedTuningStrategy.COLLECTIVE,
        profiling_workloads=_tagged_workloads())
    results, errors = _choose_on_ranks(
        group, tuners, "autotuner_test::collective_mid_failure", runners,
        config)
    assert errors == [None, None]
    assert results == [0, 0]
    for rank in range(2):
        assert [(t, w) for r, t, w in profiled if r == rank] == [
            (0, w) for w in _WORKLOADS
        ] + [(1, "bal_full"), (1, "bal_partial")] + [(2, w) for w in _WORKLOADS]


def test_collective_failure_of_every_candidate_serves_the_fallback(monkeypatch):
    """When no candidate runs on every rank, no entry is agreed and every rank
    serves the fallback."""
    _raise_on(monkeypatch, {(0, 0): "bal_full", (1, 1): "recv_hotspot"})
    group, tuners = _collective_ranks()
    runners = [_CollectiveRunner([0, 1], fallback=0) for _ in range(2)]
    config = TuningConfig(
        distributed_tuning_strategy=DistributedTuningStrategy.COLLECTIVE,
        profiling_workloads=_tagged_workloads())
    op = "autotuner_test::collective_all_fail"
    results, errors = _choose_on_ranks(group, tuners, op, runners, config)
    assert errors == [None, None]
    assert results == [-1, -1]
    assert _serve(tuners, runners, op, [_COLLECTIVE_INPUTS] * 2,
                  config) == [-1, -1]


def test_collective_times_each_in_place_workload_with_its_own_inputs(
        monkeypatch):
    """A workload may restage shared input tensors in place (the MegaMoE runner
    writes its routes into the staging buffers), so every launch must see the
    inputs of the workload it times, not those of the last workload built."""
    staged = {
    }  # rank -> the workload last staged into that rank's shared inputs
    observed = []

    def in_place(name):

        def workload(inputs):
            staged[_SIMULATED_RANK.rank] = name
            return inputs

        return workload

    def profile(self, runner, inputs, tactic, tuning_config, **kwargs):
        rank = _SIMULATED_RANK.rank
        observed.append((rank, tactic, staged[rank]))
        return 1.0 if tactic == 0 else 0.9

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", profile)
    group, tuners = _collective_ranks()
    runners = [_CollectiveRunner([0, 1], fallback=0) for _ in range(2)]
    config = TuningConfig(
        distributed_tuning_strategy=DistributedTuningStrategy.COLLECTIVE,
        profiling_workloads=tuple(in_place(name) for name in _WORKLOADS))
    results, errors = _choose_on_ranks(
        group, tuners, "autotuner_test::collective_in_place_workloads", runners,
        config)
    assert errors == [None, None]
    assert results == [1, 1]
    for rank in range(2):
        assert [(t, w) for r, t, w in observed
                if r == rank] == [(t, w) for t in (0, 1) for w in _WORKLOADS]


def test_collective_workload_build_failure_on_one_rank_stops_before_its_launch(
        monkeypatch):
    """Rank 1 cannot build tactic 1's second workload: every rank times that
    tactic's first workload, no rank launches its second (whose launch rank 1
    would never join), and all move on to tactic 2 together."""
    profiled = _raise_on(monkeypatch, {})
    builds = {0: 0, 1: 0}

    def staged(name):

        def workload(inputs):
            rank = _SIMULATED_RANK.rank
            builds[rank] += 1
            if rank == 1 and builds[rank] == 5:  # tactic 1, bal_partial
                raise RuntimeError("cannot stage this workload here")
            return [*inputs, name]

        return workload

    group, tuners = _collective_ranks()
    runners = [_CollectiveRunner([0, 1, 2], fallback=0) for _ in range(2)]
    config = TuningConfig(
        distributed_tuning_strategy=DistributedTuningStrategy.COLLECTIVE,
        profiling_workloads=tuple(staged(name) for name in _WORKLOADS))
    results, errors = _choose_on_ranks(
        group, tuners, "autotuner_test::collective_workload_build_failure",
        runners, config)
    assert errors == [None, None]
    # Tactic 1 (fastest) is dropped everywhere; tactic 2 ties with the fallback.
    assert results == [0, 0]
    for rank in range(2):
        assert [
            (t, w) for r, t, w in profiled if r == rank
        ] == [(0, w)
              for w in _WORKLOADS] + [(1, "bal_full")] + [(2, w)
                                                          for w in _WORKLOADS]


class _PreparingRunner(_CollectiveRunner):
    """Records the workload of every prepare_tactic call; refuses one (rank, tactic, workload)."""

    def __init__(self, tactics, refused) -> None:
        super().__init__(tactics, fallback=0)
        self.prepared, self.refused = [], refused

    def prepare_tactic(self, inputs, tactic, **kwargs):
        self.prepared.append((tactic, inputs[-1]))
        if (_SIMULATED_RANK.rank, tactic, inputs[-1]) == self.refused:
            raise RuntimeError("cannot build this workload's launch here")


@pytest.mark.parametrize("refused_workload", ["bal_full", "bal_partial"])
def test_collective_prepares_each_workload_before_its_launch(
        monkeypatch, refused_workload):
    """A workload's launch can need what an earlier one's did not (a partial
    fill has another output shape), so the tactic is prepared for every
    workload's inputs before its launch. When rank 1 cannot prepare tactic 1
    for a workload, no rank launches that workload or a later one of tactic 1,
    and every rank keeps the same tactic."""
    profiled = _raise_on(monkeypatch, {})
    group, tuners = _collective_ranks()
    runners = [
        _PreparingRunner([0, 1, 2], refused=(1, 1, refused_workload))
        for _ in range(2)
    ]
    config = TuningConfig(
        distributed_tuning_strategy=DistributedTuningStrategy.COLLECTIVE,
        profiling_workloads=_tagged_workloads())
    results, errors = _choose_on_ranks(
        group, tuners, "autotuner_test::collective_prepare_each_workload",
        runners, config)
    assert errors == [None, None]
    # Tactic 1 (fastest) is dropped everywhere; tactic 2 ties with the fallback.
    assert results == [0, 0]
    refused_at = _WORKLOADS.index(refused_workload)
    for rank in range(2):
        assert runners[rank].prepared == [(0, w) for w in _WORKLOADS] + [
            (1, w) for w in _WORKLOADS[:refused_at + 1]
        ] + [(2, w) for w in _WORKLOADS]
        assert [(t, w) for r, t, w in profiled if r == rank] == [
            (0, w) for w in _WORKLOADS
        ] + [(1, w) for w in _WORKLOADS[:refused_at]] + [(2, w)
                                                         for w in _WORKLOADS]


@pytest.mark.parametrize(
    "fallback_times,other_times,expected",
    [
        # The fallback timed bal_full at 0 ms, so tactic 1 is the reference and wins.
        ((0.0, 1.0, 1.0), (0.5, 0.5, 0.5), 1),
        # Nor is the fallback scored, though its other runs would score below tactic 1.
        ((0.0, 1.0, 1.0), (0.9, 0.9, 0.9), 1),
        # A non-fallback candidate with a 0 ms run is not scored either.
        ((1.0, 1.0, 1.0), (0.0, 0.5, 0.5), 0),
    ])
def test_collective_scores_never_divide_by_a_zero_time(monkeypatch,
                                                       fallback_times,
                                                       other_times, expected):
    """A workload timed at 0 ms (below the timer's resolution) cannot be the
    reference the scores divide by, and a candidate with such a time is not
    scored: only candidates timed above zero on every workload compete, on every
    rank alike."""
    times = {
        rank: {
            0: _per_workload(*fallback_times),
            1: _per_workload(*other_times),
        }
        for rank in range(2)
    }
    _time_by_rank_and_workload(monkeypatch, times)
    group, tuners = _collective_ranks()
    runners = [_CollectiveRunner([0, 1], fallback=0) for _ in range(2)]
    config = TuningConfig(
        distributed_tuning_strategy=DistributedTuningStrategy.COLLECTIVE,
        profiling_workloads=_tagged_workloads())
    results, errors = _choose_on_ranks(group, tuners,
                                       "autotuner_test::collective_zero_time",
                                       runners, config)
    assert errors == [None, None]
    assert results == [expected, expected]


@pytest.mark.parametrize("settings,match", [
    (dict(process_group=object()), "process_group"),
    *((dict(
        distributed_tuning_strategy=strategy,
        profiling_workloads=(lambda inputs: inputs, )), "profiling_workloads")
      for strategy in (DistributedTuningStrategy.INDEPENDENT,
                       DistributedTuningStrategy.MERGE,
                       DistributedTuningStrategy.PARALLEL,
                       DistributedTuningStrategy.BROADCAST)),
    (dict(collective_warmup_launches=1), "collective_warmup_launches"),
    (dict(distributed_tuning_strategy=DistributedTuningStrategy.COLLECTIVE,
          collective_warmup_launches=-1), "collective_warmup_launches"),
    (dict(distributed_tuning_strategy=DistributedTuningStrategy.COLLECTIVE,
          cold_l2_flush_bytes=1 << 20), "L2"),
])
def test_tuning_config_rejects_settings_its_strategy_ignores(settings, match):
    """``process_group``, ``profiling_workloads`` and the warm-up launches are COLLECTIVE
    settings, and COLLECTIVE's lined-up timed launches are what the cold-L2 profiling path
    skips."""
    with pytest.raises(ValueError, match=match):
        TuningConfig(**settings)


def test_tuning_config_accepts_settings_its_strategy_uses():
    TuningConfig(
        distributed_tuning_strategy=DistributedTuningStrategy.COLLECTIVE,
        process_group=object(),
        profiling_workloads=_tagged_workloads(),
        collective_warmup_launches=1)
    TuningConfig(cold_l2_flush_bytes=1 << 20)


class _SkewedLaunchClock:
    """Per-rank simulated GPU time: a launch takes its tactic's time, and the first launch after
    a barrier also waits for the ranks' skew, which shrinks as tuning goes on (the first barriers
    follow the longest host-side gaps)."""

    def __init__(self, times: dict, skew_ms: float) -> None:
        self.times, self.skew_ms = times, skew_ms
        self.now, self.barriers, self.after_barrier = 0.0, 0, False

    def barrier(self) -> None:
        self.barriers += 1
        self.after_barrier = True

    def launch(self, tactic: int) -> None:
        self.now += self.times[tactic]
        if self.after_barrier:
            self.now += self.skew_ms / self.barriers
            self.after_barrier = False


def _simulate_skewed_launches(monkeypatch, clocks: dict) -> None:
    """Run the real profiling loop on simulated GPU time: events and launches advance the
    calling rank's clock; streams, delays and graphs do nothing."""

    class Event:

        def __init__(self, **kwargs) -> None:
            self.at = None

        def record(self, stream=None) -> None:
            self.at = clocks[_SIMULATED_RANK.rank].now

        def elapsed_time(self, end) -> float:
            return end.at - self.at

    class Stream:

        def synchronize(self) -> None:
            pass

    class Graph:

        def reset(self) -> None:
            pass

    barrier = AutoTuner._collective_barrier

    def collective_barrier(self, tuning_config):
        barrier(self, tuning_config)
        clocks[_SIMULATED_RANK.rank].barrier()

    def run(runner, inputs, tactic, **kwargs):
        clocks[_SIMULATED_RANK.rank].launch(tactic)

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args: Stream())
    monkeypatch.setattr(torch.cuda, "stream",
                        lambda stream: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(autotuner, "delay_kernel", lambda *args: None)
    monkeypatch.setattr(AutoTuner, "_collective_barrier", collective_barrier)
    monkeypatch.setattr(AutoTuner, "_run_profile_runner", staticmethod(run))


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_collective_warmup_launches_keep_the_winner_independent_of_order(
        monkeypatch, order):
    """Tactic 0 (the fallback) is 2% faster than tactic 1, but the first launch after a barrier
    also absorbs the ranks' skew, which is largest for the candidate timed first. Timed from the
    first launch, that skew decides the winner by candidate order; one untimed launch after the
    barrier keeps it out of the timed loop, so tactic 0 wins in either order."""
    group, tuners = _collective_ranks()
    clocks = {
        rank: _SkewedLaunchClock({
            0: 0.100,
            1: 0.102
        }, skew_ms=1.0)
        for rank in range(2)
    }
    _simulate_skewed_launches(monkeypatch, clocks)
    for tuner in tuners:
        tuner._use_global_timer = False
    runners = [_CollectiveRunner(order, fallback=0) for _ in range(2)]
    config = TuningConfig(
        distributed_tuning_strategy=DistributedTuningStrategy.COLLECTIVE,
        use_cuda_graph=False,
        collective_warmup_launches=1)
    results, errors = _run_ranks(
        group, lambda rank: tuners[rank].choose_one(
            f"autotuner_test::collective_warmup_{order[0]}{order[1]}",
            [runners[rank]], config, _COLLECTIVE_INPUTS)[1])
    assert errors == [None, None]
    assert results == [0, 0]


class _HostBoundStream:
    """One rank's simulated host and GPU timelines (ms): a launch costs host time to queue, then
    runs on the GPU once both the host has queued it and the GPU is free; the delay kernel holds
    the GPU; events take the GPU time at which the stream reaches them."""

    def __init__(self, kernel_ms: dict, host_ms: dict) -> None:
        self.kernel_ms, self.host_ms = kernel_ms, host_ms
        self.host = self.gpu_free = 0.0

    def delay(self, us: float) -> None:
        self.gpu_free = max(self.gpu_free, self.host) + us / 1000.0

    def launch(self, tactic: int) -> None:
        self.host += self.host_ms[tactic]
        self.gpu_free = max(self.gpu_free, self.host) + self.kernel_ms[tactic]

    def record(self) -> float:
        self.gpu_free = max(self.gpu_free, self.host)
        return self.gpu_free

    def synchronize(self) -> None:
        self.host = max(self.host, self.gpu_free)


def _simulate_host_bound_launches(monkeypatch, streams: dict) -> None:

    def current():
        return streams[_SIMULATED_RANK.rank]

    class Event:

        def __init__(self, **kwargs) -> None:
            self.at = None

        def record(self, stream=None) -> None:
            self.at = current().record()

        def elapsed_time(self, end) -> float:
            return end.at - self.at

    class Stream:

        def synchronize(self) -> None:
            current().synchronize()

    class Graph:

        def reset(self) -> None:
            pass

    class Clock:
        """``time`` for the autotuner module: perf_counter reads the rank's host timeline."""

        def __getattr__(self, name):
            return getattr(time, name)

        @staticmethod
        def perf_counter() -> float:
            return current().host / 1000.0

    def run(runner, inputs, tactic, **kwargs):
        current().launch(tactic)

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args: Stream())
    monkeypatch.setattr(torch.cuda, "stream",
                        lambda stream: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(autotuner, "delay_kernel",
                        lambda us, stream: current().delay(us))
    monkeypatch.setattr(autotuner, "time", Clock())
    monkeypatch.setattr(AutoTuner, "_run_profile_runner", staticmethod(run))


@pytest.mark.parametrize("cover", [True, False])
def test_cover_host_launches_times_kernels_not_the_host(monkeypatch, cover):
    """Tactic 0 has the faster kernel (0.10 vs 0.12 ms) but the slower host side of a launch (0.40
    vs 0.20 ms). Behind a fixed 1 ms delay the timed loop runs at the host's pace and ranks tactic
    1 first; sized to the measured host time of its launches, the delay lets the GPU run them back
    to back, the loop times the kernels and tactic 0 wins."""
    group, tuners = _collective_ranks()
    streams = {
        rank: _HostBoundStream({
            0: 0.10,
            1: 0.12
        }, {
            0: 0.40,
            1: 0.20
        })
        for rank in range(2)
    }
    _simulate_host_bound_launches(monkeypatch, streams)
    for tuner in tuners:
        tuner._use_global_timer = False
    runners = [_CollectiveRunner([0, 1], fallback=0) for _ in range(2)]
    config = TuningConfig(
        distributed_tuning_strategy=DistributedTuningStrategy.COLLECTIVE,
        use_cuda_graph=False,
        collective_warmup_launches=1,
        cover_host_launches=cover)
    results, errors = _run_ranks(
        group, lambda rank: tuners[rank].choose_one(
            f"autotuner_test::cover_host_launches_{cover}", [runners[rank]],
            config, _COLLECTIVE_INPUTS)[1])
    assert errors == [None, None]
    assert results == ([0, 0] if cover else [1, 1])


def test_collective_tunes_one_profile_per_call():
    """Serving replays only the entry agreed for the shapes that tuned, so a COLLECTIVE
    config that yields several profiles is refused instead of serving the others the fallback."""
    tuner = autotuner.AutoTuner()
    tuner.is_tuning_mode = True
    config = TuningConfig(
        distributed_tuning_strategy=DistributedTuningStrategy.COLLECTIVE,
        dynamic_tensor_specs=(DynamicTensorSpec(0, 0, (4, 8)), ))
    with pytest.raises(ValueError, match="one profile per call"):
        tuner.choose_one("autotuner_test::collective_two_profiles",
                         [_CollectiveRunner([0, 1])], config,
                         _COLLECTIVE_INPUTS)


@pytest.mark.parametrize("rows", [(8, 4), (4, 4)])
def test_collective_refuses_several_profiles_on_every_rank(rows):
    """Profiles include each rank's own input rows, so ranks of one config can count
    different profiles (8 rows: one; 4 rows: 4 and the 8 bucket). The counts are gathered
    with the profiles, so every rank refuses and none is left in a collective."""
    group, tuners = _collective_ranks()
    runners = [_CollectiveRunner([0, 1]) for _ in range(2)]
    config = TuningConfig(
        distributed_tuning_strategy=DistributedTuningStrategy.COLLECTIVE,
        dynamic_tensor_specs=(DynamicTensorSpec(0, 0, (8, )), ))
    _, errors = _run_ranks(
        group, lambda rank: tuners[rank].choose_one(
            "autotuner_test::collective_rank_profiles", [runners[rank]], config,
            [torch.zeros(rows[rank], 64)]))
    assert all(
        isinstance(error, ValueError) and "one profile per call" in str(error)
        for error in errors), errors


@pytest.mark.parametrize("strategy", [
    DistributedTuningStrategy.INDEPENDENT,
    DistributedTuningStrategy.COLLECTIVE,
])
def test_configs_without_workloads_time_each_candidate_once(
        monkeypatch, strategy):
    """Ops that name no profiling workloads keep one timing per candidate on the inputs
    as given, and the fastest wins."""
    seen = []

    def profile(self, runner, inputs, tactic, tuning_config, **kwargs):
        seen.append((len(inputs), tactic))
        return {0: 1.0, 1: 0.5, 2: 0.8}[tactic]

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", profile)
    tuner = autotuner.AutoTuner()
    tuner.is_tuning_mode = True
    config = TuningConfig(distributed_tuning_strategy=strategy)
    assert config.profiling_workloads == ()
    runner = _CollectiveRunner([0, 1, 2])
    assert tuner.choose_one(f"autotuner_test::no_workloads_{strategy.value}",
                            [runner], config, _COLLECTIVE_INPUTS)[1] == 1
    assert seen == [(1, 0), (1, 1), (1, 2)]

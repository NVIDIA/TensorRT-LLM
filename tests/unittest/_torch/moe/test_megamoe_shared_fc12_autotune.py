# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests; GPU numerical/concurrent admission runs separately."""

import __future__

import ast
import inspect
import os
import unittest
import weakref
from collections.abc import Callable
from contextlib import nullcontext
from copy import deepcopy
from itertools import product
from pathlib import Path
from threading import Condition, Event, RLock, Thread
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

_ROOT = Path(__file__).resolve().parents[4]
_SOURCE = _ROOT / "tensorrt_llm/_torch/moe/kernels/megamoe_shared_fc12.py"
_AUTOTUNER = _ROOT / "tensorrt_llm/_torch/autotuner.py"

pytestmark = pytest.mark.cpu_only


class Tensor:
    def __init__(self, shape, dtype="bf16"):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = SimpleNamespace(index=0)
        self.is_cuda = True
        self.ndim = len(shape)

    def is_contiguous(self):
        return True

    def stride(self):
        strides = []
        n = 1
        for extent in reversed(self.shape):
            strides.append(n)
            n *= extent
        return tuple(reversed(strides))


def inputs(tokens):
    return [
        Tensor((tokens, 7168)),
        Tensor((1, 6144, 7168), "e4m3"),
        Tensor((1, 1376256), "uint8"),
        Tensor((1, 7168, 3072), "e4m3"),
        Tensor((1, 688128), "uint8"),
    ]


class TuningConfig(SimpleNamespace):
    def __init__(self, **kwargs):
        super().__init__(constraint_specs=(), distributed_tuning_strategy="independent", **kwargs)
        self.distributed_tuning_strategy = SimpleNamespace(value="independent")


class TunableRunner:
    forward: Callable[..., Tensor | None]

    def __call__(self, inputs, **kwargs):
        return self.forward(inputs, **kwargs)


class ProfilingCache:
    def __init__(self):
        self.cache = {}

    def get_cache_key(self, op, runner, shapes, config, apply_map_to_tuning_buckets=True):
        shapes = list(shapes)
        if apply_map_to_tuning_buckets:
            shapes[0] = (runner.token_bucket(shapes[0][0]), shapes[0][1])
        return op, type(runner).__name__, str(runner.unique_id()), tuple(shapes)

    def search_cache(self, op, runners, shapes, config, apply_map_to_tuning_buckets=True):
        key = self.get_cache_key(op, runners[0], shapes, config, apply_map_to_tuning_buckets)
        return (True, *self.cache[key]) if key in self.cache else (False, 0, -1, float("inf"))


class CpuContractTests(unittest.TestCase):
    def setUp(self):
        self.tuner = SimpleNamespace(
            is_tuning_mode=False,
            skip_dynamic_tuning_buckets=False,
            _active_capture=None,
            profiling_cache=ProfilingCache(),
        )
        properties = SimpleNamespace(multi_processor_count=80, major=10, minor=7)
        self.device_syncs = []
        self.stream_syncs = []
        self.empty_cache_calls = 0

        def external_stream(stream_handle, *, device):
            return SimpleNamespace(
                synchronize=lambda: self.stream_syncs.append((device, stream_handle))
            )

        torch = SimpleNamespace(
            Tensor=Tensor,
            bfloat16="bf16",
            float8_e4m3fn="e4m3",
            uint8="uint8",
            cuda=SimpleNamespace(
                get_device_properties=lambda device: properties,
                device=lambda device: nullcontext(),
                ExternalStream=external_stream,
                synchronize=lambda device: self.device_syncs.append(device),
                empty_cache=lambda: setattr(self, "empty_cache_calls", self.empty_cache_calls + 1),
            ),
            empty_like=lambda x: Tensor(x.shape, x.dtype),
            _C=SimpleNamespace(_cuda_getCurrentRawStream=lambda device_index: 17),
        )
        self.ns: dict[str, Any] = dict(
            torch=torch,
            AutoTuner=SimpleNamespace(get=lambda: self.tuner),
            DynamicTensorSpec=SimpleNamespace,
            TunableRunner=TunableRunner,
            TuningConfig=TuningConfig,
            Condition=Condition,
            RLock=RLock,
            deepcopy=deepcopy,
            product=product,
            weakref=weakref,
        )
        module = ast.parse(_SOURCE.read_text())
        module.body = [
            node for node in module.body if not isinstance(node, (ast.Import, ast.ImportFrom))
        ]
        exec(
            compile(module, str(_SOURCE), "exec", flags=__future__.annotations.compiler_flag),
            self.ns,
        )
        self.creations = []
        self.launches = []

        def factory(*args):
            self.creations.append(args)
            launches = self.launches

            class Compiled:
                def __call__(self, *tensors):
                    launches.append((args[-1], tensors[0].shape[0]))
                    return tensors[0]

            return Compiled()

        self.ns["_get_runner"] = factory

    def runner(self, sms=72, capacity=8192, clamp=10.0, stream=17):
        return self.ns["SharedFc12TunableRunner"](
            0, 7168, 3072, capacity, sms, clamp, stream, ("fixed_weight_layout",)
        )

    def test_catalog_includes_both_baselines_and_resource_decisions(self):
        catalog = self.ns["shared_fc12_candidate_tactics"]()
        self.assertEqual(len(catalog), 48)
        self.assertEqual(len(set(catalog)), 48)
        self.assertIn((1, 256, 128, "atomic_counter", True), catalog)
        self.assertIn((2, 128, 128, "grid_stride", True), catalog)
        rejected = catalog[0]
        calls = []

        def resource_check(*args):
            calls.append(args)
            if args[-1] == rejected:
                raise ValueError("insufficient test resource")

        self.ns["_make_kernel"] = resource_check
        for sms in (72, 80):
            runner = self.runner(sms)
            valid = runner.get_valid_tactics([], None)
            self.assertEqual(set(valid), set(catalog) - {rejected})
            self.assertEqual(runner.get_valid_tactics([], None), valid)
        self.assertEqual(len(calls), 96)
        with self.assertRaises(ValueError):
            self.ns["shared_fc12_tactic_descriptor"]((1, 256, 512, "atomic_counter", True))

    def test_bucket_and_persistent_key_separation(self):
        r = self.runner()
        self.assertEqual(
            [r.token_bucket(x) for x in (1, 2, 128, 129, 8191, 8192)],
            [1, 128, 128, 256, 8192, 8192],
        )
        self.assertEqual(self.runner(capacity=300).buckets, (1, 128, 256, 300))
        self.assertNotEqual(r.unique_id(), self.runner(80).unique_id())
        self.assertNotEqual(r.unique_id(), self.runner(clamp=None).unique_id())
        self.assertNotEqual(r.unique_id(), self.runner(capacity=4096).unique_id())
        self.assertEqual(r.unique_id(), self.runner(stream=18).unique_id())
        for invalid in (0, 8193):
            with self.assertRaises(ValueError):
                r.token_bucket(invalid)

    def test_preparation_is_not_fallback_and_dynamic_t_reuses_compilation(self):
        r = self.runner()
        self.tuner.is_tuning_mode = True
        self.assertIsNone(r.forward(inputs(8192), do_preparation=True))
        self.assertEqual(self.creations, [])
        with self.assertRaises(RuntimeError):
            r.forward(inputs(8192), tactic=-1)
        tactic = (2, 128, 128, "atomic_counter", True)
        for tokens in (8192, 129, 4096, 256, 8192):
            x = inputs(tokens)
            self.assertIs(r.forward(x, tactic=tactic), x[0])
        self.assertEqual(len(self.creations), 1)
        self.assertEqual([tokens for _, tokens in self.launches], [8192, 129, 4096, 256, 8192])
        self.tuner.is_tuning_mode = False
        r.forward(inputs(256), tactic=-1)
        self.assertEqual(self.creations[-1][-1], (1, 256, 128, "atomic_counter", True))

    def test_complete_profile_cache_prunes_only_loser_workspaces(self):
        r = self.runner(capacity=300)
        winners = (
            (1, 256, 128, "atomic_counter", True),
            (2, 128, 128, "grid_stride", True),
        )
        loser = (1, 64, 256, "grid_stride", False)
        unrelated = (*r._runner_args[:-1], 18, loser)
        for tactic in (*winners, loser):
            cached = object()
            r._compiled_runners[tactic] = cached
            key = (*r._runner_args, tactic)
            self.ns["_RUNNER_CACHE"][key] = cached
            r.kernel_cache[key] = cached
        self.ns["_RUNNER_CACHE"][unrelated] = object()
        r.kernel_cache[unrelated] = object()

        profiles = []
        for index, bucket in enumerate(r.buckets):
            shapes = tuple(t.shape for t in inputs(bucket))
            tactic = winners[index % len(winners)]
            key = self.tuner.profiling_cache.get_cache_key(
                "trtllm::megamoe_shared_fc12",
                r,
                shapes,
                r.tuning_config,
                apply_map_to_tuning_buckets=False,
            )
            self.tuner.profiling_cache.cache[key] = (0, tactic, 0.1)
            profiles.append(SimpleNamespace(get_opt_shapes=lambda shapes=shapes: shapes))
        self.tuner._optimization_profiles = lambda config, tensors: profiles

        retained = r._cached_winner_tactics(self.tuner, inputs(300))
        self.assertEqual(retained, set(winners))
        r._retain_cached_winners(retained)
        self.assertEqual(set(r._compiled_runners), set(winners))
        for tactic in winners:
            key = (*r._runner_args, tactic)
            self.assertIn(key, self.ns["_RUNNER_CACHE"])
            self.assertIn(key, r.kernel_cache)
        loser_key = (*r._runner_args, loser)
        self.assertNotIn(loser_key, self.ns["_RUNNER_CACHE"])
        self.assertNotIn(loser_key, r.kernel_cache)
        self.assertIn(unrelated, self.ns["_RUNNER_CACHE"])
        self.assertIn(unrelated, r.kernel_cache)
        self.assertEqual(self.stream_syncs, [(0, 17)])
        self.assertEqual(self.empty_cache_calls, 1)
        r._retain_cached_winners(retained)
        self.assertEqual(self.empty_cache_calls, 1)

    def test_incomplete_profile_cache_does_not_prune(self):
        r = self.runner(capacity=300)
        winner = (1, 256, 128, "atomic_counter", True)
        loser = (1, 64, 256, "grid_stride", False)
        for tactic in (winner, loser):
            cached = object()
            r._compiled_runners[tactic] = cached
            key = (*r._runner_args, tactic)
            self.ns["_RUNNER_CACHE"][key] = cached
            r.kernel_cache[key] = cached
        profiles = []
        for bucket in r.buckets:
            shapes = tuple(t.shape for t in inputs(bucket))
            profiles.append(SimpleNamespace(get_opt_shapes=lambda shapes=shapes: shapes))
        first_key = self.tuner.profiling_cache.get_cache_key(
            "trtllm::megamoe_shared_fc12",
            r,
            profiles[0].get_opt_shapes(),
            r.tuning_config,
            apply_map_to_tuning_buckets=False,
        )
        self.tuner.profiling_cache.cache[first_key] = (0, winner, 0.1)
        self.tuner._optimization_profiles = lambda config, tensors: profiles

        before_compiled = dict(r._compiled_runners)
        before_runners = dict(self.ns["_RUNNER_CACHE"])
        before_kernels = dict(r.kernel_cache)
        self.assertIsNone(r._cached_winner_tactics(self.tuner, inputs(300)))
        self.assertEqual(r._compiled_runners, before_compiled)
        self.assertEqual(self.ns["_RUNNER_CACHE"], before_runners)
        self.assertEqual(r.kernel_cache, before_kernels)
        self.assertEqual(self.stream_syncs, [])
        self.assertEqual(self.empty_cache_calls, 0)

    def test_skipped_dynamic_buckets_do_not_prune(self):
        r = self.runner(capacity=300)
        winner = (1, 256, 128, "atomic_counter", True)
        loser = (1, 64, 256, "grid_stride", False)
        for tactic in (winner, loser):
            cached = object()
            r._compiled_runners[tactic] = cached
            key = (*r._runner_args, tactic)
            self.ns["_RUNNER_CACHE"][key] = cached
            r.kernel_cache[key] = cached
        self.tuner.skip_dynamic_tuning_buckets = True

        self.assertIsNone(r._cached_winner_tactics(self.tuner, inputs(300)))
        self.assertEqual(set(r._compiled_runners), {winner, loser})
        self.assertEqual(self.stream_syncs, [])
        self.assertEqual(self.empty_cache_calls, 0)

    def test_public_dispatch_obeys_chooser_and_reuses_compilation(self):
        tactic = (2, 64, 256, "grid_stride", False)
        choices = []

        def choose(op, runners, config, tensors):
            runner = runners[0]
            key = self.tuner.profiling_cache.get_cache_key(
                op, runner, tuple(t.shape for t in tensors), config
            )
            self.tuner.profiling_cache.cache[key] = (0, tactic, 0.25)
            choices.append(key)
            return runner, tactic

        self.tuner.choose_one = choose
        outputs = [
            self.ns["run_shared_fc12"](*inputs(tokens), swiglu_limit=10.0, sm_count=72)
            for tokens in (129, 200)
        ]

        self.assertEqual(len(choices), 2)
        self.assertEqual(choices[0], choices[1])
        self.assertEqual(len(self.creations), 1)
        self.assertEqual([output.shape[0] for output in outputs], [129, 200])
        self.assertEqual([tokens for _, tokens in self.launches], [129, 200])

    def test_weight_layout_is_validated_once_per_weight_set(self):
        checks = []

        class CountedWeight(Tensor):
            @property
            def ndim(self):
                checks.append(id(self))
                return len(self.shape)

            @ndim.setter
            def ndim(self, value):
                pass

        self.tuner.choose_one = lambda op, runners, config, tensors: (runners[0], -1)
        activation, fc1, fc1_sf, fc2, _ = inputs(129)
        fc2 = CountedWeight(fc2.shape, fc2.dtype)
        fc2_sf = Tensor((1, 688128), "uint8")
        run = self.ns["run_shared_fc12"]
        for tokens in (129, 200):
            run(Tensor((tokens, 7168)), fc1, fc1_sf, fc2, fc2_sf, swiglu_limit=10.0, sm_count=72)
        # The second call of the same weight set skips the weight checks.
        self.assertEqual(len(checks), 1)
        layouts = self.ns["_WEIGHT_LAYOUTS"]
        self.assertEqual(len(layouts), 1)

        # New weight tensors are validated again; entries of freed weights are pruned.
        fc2_new = CountedWeight(fc2.shape, fc2.dtype)
        del fc2
        run(activation, fc1, fc1_sf, fc2_new, fc2_sf, swiglu_limit=10.0, sm_count=72)
        self.assertEqual(len(checks), 2)
        self.assertEqual(len(layouts), 1)

    def test_tuning_key_text_is_unchanged(self):
        # Persisted AutoTuner caches key the runner by str(unique_id()); the prebuilt
        # string must stay the text of the identity tuple.
        r = self.runner()
        self.assertEqual(
            r.unique_id(),
            str(
                (
                    self.ns["_CATALOG_VERSION"],
                    0,
                    10,
                    7,
                    80,
                    72,
                    7168,
                    3072,
                    8192,
                    10.0,
                    "K128_input_K32_intermediate_R128c4_gateup16",
                    ("fixed_weight_layout",),
                )
            ),
        )

    def test_terminal_release_drops_all_device_runner_references(self):
        first = self.runner(stream=17)
        second = self.runner(stream=18)
        first._compiled_runners[(1, 256, 128, "atomic_counter", True)] = object()
        second._compiled_runners[(2, 128, 128, "grid_stride", True)] = object()
        first_key = (0, 7168, 3072, 8192, 72, 10.0, 17, ("layout",))
        second_key = (0, 7168, 3072, 8192, 72, 10.0, 18, ("layout",))
        self.ns["_tunable_runners"].update({first_key: first, second_key: second})
        self.ns["_RUNNER_CACHE"].update({first_key: object(), second_key: object()})
        first.kernel_cache.update({first_key: object(), second_key: object()})

        self.ns["release_shared_fc12_cache"](0)

        self.assertEqual(self.ns["_tunable_runners"], {})
        self.assertEqual(self.ns["_RUNNER_CACHE"], {})
        self.assertEqual(first.kernel_cache, {})
        self.assertEqual(first._compiled_runners, {})
        self.assertEqual(second._compiled_runners, {})
        self.assertEqual(self.device_syncs, [0])
        self.assertEqual(self.stream_syncs, [])

    def test_terminal_release_is_scoped_to_the_executor_stream(self):
        first = self.runner(stream=17)
        second = self.runner(stream=18)
        first._compiled_runners[(1, 256, 128, "atomic_counter", True)] = object()
        second._compiled_runners[(2, 128, 128, "grid_stride", True)] = object()
        first_key = (0, 7168, 3072, 8192, 72, 10.0, 17, ("layout",))
        second_key = (0, 7168, 3072, 8192, 72, 10.0, 18, ("layout",))
        self.ns["_tunable_runners"].update({first_key: first, second_key: second})
        self.ns["_RUNNER_CACHE"].update({first_key: object(), second_key: object()})
        first.kernel_cache.update({first_key: object(), second_key: object()})

        self.ns["release_shared_fc12_cache"](0, 17)

        self.assertNotIn(first_key, self.ns["_tunable_runners"])
        self.assertIn(second_key, self.ns["_tunable_runners"])
        self.assertNotIn(first_key, self.ns["_RUNNER_CACHE"])
        self.assertIn(second_key, self.ns["_RUNNER_CACHE"])
        self.assertNotIn(first_key, first.kernel_cache)
        self.assertIn(second_key, first.kernel_cache)
        self.assertEqual(first._compiled_runners, {})
        self.assertNotEqual(second._compiled_runners, {})
        self.assertEqual(self.device_syncs, [])
        self.assertEqual(self.stream_syncs, [(0, 17)])

    def test_overlapping_terminal_releases_are_serialized(self):
        first = self.ns["_begin_shared_fc12_release"](0, 17)
        acquired = Event()

        def acquire_same_scope():
            second = self.ns["_begin_shared_fc12_release"](0, 17)
            acquired.set()
            self.ns["_end_shared_fc12_release"](0, second)

        thread = Thread(target=acquire_same_scope)
        thread.start()
        blocked = not acquired.wait(0.05)
        self.ns["_end_shared_fc12_release"](0, first)

        self.assertTrue(blocked)
        self.assertTrue(acquired.wait(1.0))
        thread.join(timeout=1.0)
        self.assertFalse(thread.is_alive())

    def test_original_autotuner_primes_each_cached_tactic_before_serving(self):
        source = ast.parse(_AUTOTUNER.read_text())
        autotuner_class = next(
            n for n in source.body if isinstance(n, ast.ClassDef) and n.name == "AutoTuner"
        )
        method = deepcopy(
            next(
                n
                for n in autotuner_class.body
                if isinstance(n, ast.FunctionDef) and n.name == "_prime_cached_tactics"
            )
        )
        namespace: dict[str, Any] = dict(
            os=os,
            inspect=inspect,
            nvtx_range=lambda name: nullcontext(),
            DistributedTuningStrategy=SimpleNamespace(MERGE=object()),
        )
        exec(
            compile(
                ast.Module(body=[method], type_ignores=[]),
                str(_AUTOTUNER),
                "exec",
                flags=__future__.annotations.compiler_flag,
            ),
            namespace,
        )
        r = self.runner()
        tactics = [(2, 128, 128, "grid_stride", True), (1, 256, 128, "atomic_counter", True)]
        tensors = [inputs(256), inputs(8192)]
        profiles = [
            SimpleNamespace(get_opt_shapes=lambda x=x: tuple(t.shape for t in x)) for x in tensors
        ]
        for x, tactic in zip(tensors, tactics):
            key = self.tuner.profiling_cache.get_cache_key(
                "trtllm::megamoe_shared_fc12", r, tuple(t.shape for t in x), r.tuning_config
            )
            self.tuner.profiling_cache.cache[key] = (0, tactic, 0.1)
        self.tuner._optimization_profiles = lambda config, x: profiles
        self.tuner._prepare_input_tensors = lambda profile, x: inputs(
            profile.get_opt_shapes()[0][0]
        )
        self.tuner._primed_cached_tactics = set()
        # No name-keyed bundle is loaded, so the lookup is the plain cache search.
        self.tuner._search_cache_resolving_bundles = (
            lambda op,
            runners,
            shapes,
            config,
            *,
            apply_map_to_tuning_buckets,
            inputs,
            profile,
            **kwargs: (
                self.tuner.profiling_cache.search_cache(
                    op,
                    runners,
                    shapes,
                    config,
                    apply_map_to_tuning_buckets=apply_map_to_tuning_buckets,
                )
            )
        )
        self.tuner.is_tuning_mode = True
        r.tuning_config.inputs_pre_hook = None
        with patch.dict(os.environ, {"TLLM_AUTOTUNER_PRIME_CACHED_TACTICS": "1"}):
            for _ in range(2):
                namespace["_prime_cached_tactics"](
                    self.tuner, "trtllm::megamoe_shared_fc12", [r], r.tuning_config, inputs(8192)
                )
        self.assertEqual(len(self.creations), 2)
        self.assertEqual([t for t, _ in self.launches], tactics)


if __name__ == "__main__":
    unittest.main()

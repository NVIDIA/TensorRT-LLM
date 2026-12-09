# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ReactGraph KV cache admit-limit pruning."""

from __future__ import annotations

import contextlib
import re
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest

from tensorrt_llm._torch.distributed.communicator import ReduceOp
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder import admit_limit
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.graphs import (
    DecoderCudaGraphs,
    compute_dynamic_draft_len_mapping,
)
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.warmup import DecoderWarmup
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.model_engine import ModelEngine
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode
from tensorrt_llm.llmapi.llm_args import (
    CapacitySchedulerPolicy,
    DecodeCudaGraphConfig,
    MTPDecodingConfig,
    TorchLlmArgs,
)
from tensorrt_llm.llmapi.llm_utils import apply_model_defaults_to_llm_args

pytestmark = pytest.mark.cpu_only

LADDER = [1, 2, 4, 8, 16, 32, 64, 128, 256]


class _FakeKV:
    def __init__(
        self,
        *,
        is_estimating: bool = False,
        allocated_bytes: int = 2 << 30,
        bytes_per_token: int = 1 << 20,
        max_requests: int = 100,
        oom_mode: str = "raise",
        enable_block_reuse: bool = False,
        max_attention_window_vec: list[int] | None = None,
        leak_on_oom: bool = False,
    ) -> None:
        self.is_estimating_kv_cache = is_estimating
        self._allocated_bytes = allocated_bytes
        self._bytes_per_token = bytes_per_token
        self._max_requests = max_requests
        self._oom_mode = oom_mode
        self.enable_block_reuse = enable_block_reuse
        self.tokens_per_block = 64
        self.max_attention_window_vec = max_attention_window_vec
        self._leak_on_oom = leak_on_oom
        self._leaked_blocks = 0
        self.active: list[int] = []
        self.freed: list[int] = []
        self.recorded_token_nums: list[int] = []
        self.recorded_draft: list[tuple[int | None, int | None]] = []

    def get_num_free_blocks(self) -> int:
        return 1000 - len(self.active) - self._leaked_blocks

    def get_kv_cache_stats(self):
        return NS(allocated_bytes=self._allocated_bytes)

    def get_cache_bytes_per_token(self) -> int:
        return self._bytes_per_token

    def add_dummy_requests(self, *, request_ids, token_nums, draft_kv_cache_manager=None, **kwargs):
        if len(self.active) + len(request_ids) > self._max_requests:
            if self._oom_mode == "raise":
                if self._leak_on_oom:
                    self._leaked_blocks += 1
                raise RuntimeError("KV cache full")
            return None
        if draft_kv_cache_manager is not None:
            draft_reqs = draft_kv_cache_manager.add_dummy_requests(
                request_ids=request_ids, token_nums=token_nums
            )
            if not draft_reqs:
                return None
        self.recorded_token_nums.extend(token_nums)
        self.recorded_draft.append(
            (kwargs.get("max_num_draft_tokens"), kwargs.get("kv_reserve_draft_tokens"))
        )
        self.active.extend(request_ids)
        return list(request_ids)

    def free_resources(self, req) -> None:
        self.active.remove(req)
        self.freed.append(req)


class _FakeKVV2(_FakeKV, KVCacheManagerV2):
    pass


class _FakeDeepseekCacheManager(_FakeKVV2):
    pass


def _make_config(
    *,
    expected_isl: int | None = 1024,
    expected_osl: int | None = 512,
    shared_prefix_tokens: int = 0,
    batch_sizes: list[int] | None = None,
    sizes: list[int] | None = None,
    enable_padding: bool = True,
    free_gpu_memory_fraction: float | None = 0.9,
    scheduler_policy: CapacitySchedulerPolicy | None = CapacitySchedulerPolicy.GUARANTEED_NO_EVICT,
    spec_config=None,
    max_draft_len: int = 0,
    max_total_draft_tokens: int = 0,
    max_beam_width: int = 1,
):
    cg_kwargs: dict = {
        "max_batch_size": 256,
        "enable_padding": enable_padding,
        "expected_isl": expected_isl,
        "expected_osl": expected_osl,
        "shared_prefix_tokens": shared_prefix_tokens,
    }
    if batch_sizes is not None:
        cg_kwargs["batch_sizes"] = batch_sizes
        cg_kwargs["max_batch_size"] = max(batch_sizes)
    cg_config = DecodeCudaGraphConfig(**cg_kwargs)
    return NS(
        cuda_graph_config=cg_config,
        cuda_graph_batch_sizes=list(LADDER if sizes is None else sizes),
        spec_config=spec_config,
        max_draft_len=max_draft_len,
        max_total_draft_tokens=max_total_draft_tokens,
        max_seq_len=4096,
        max_beam_width=max_beam_width,
        use_mrope=False,
        free_gpu_memory_fraction=free_gpu_memory_fraction,
        capacity_scheduler_policy=scheduler_policy,
    )


def _make_runner(sizes: list[int]):
    return NS(supported_batch_sizes=sizes, max_supported_batch_size=sizes[-1])


def _make_rm(kv, draft_kv=None):
    return NS(
        get_resource_manager=lambda key: (
            kv
            if key == ResourceManagerType.KV_CACHE_MANAGER
            else draft_kv
            if key == ResourceManagerType.DRAFT_KV_CACHE_MANAGER
            else None
        )
    )


def _mapping(*, rank: int = 0, dwdp_enabled: bool = False, has_cp_helix: bool = False):
    return NS(rank=rank, dwdp_enabled=dwdp_enabled, has_cp_helix=lambda: has_cp_helix)


class TestReactGraphAdmitLimit(unittest.TestCase):
    def test_reactgraph_config_defaults_disabled(self) -> None:
        cfg = DecodeCudaGraphConfig()
        self.assertIsNone(cfg.expected_isl)
        self.assertIsNone(cfg.expected_osl)
        self.assertEqual(cfg.shared_prefix_tokens, 0)

    def test_apply_admit_limit_disabled_by_default_is_noop(self) -> None:
        kv = _FakeKV(is_estimating=True)
        cfg = _make_config(expected_isl=None, expected_osl=None)
        runner = _make_runner(cfg.cuda_graph_batch_sizes)

        def _fail_allreduce(*args, **kwargs):
            raise AssertionError("default-off path must not call dist.allreduce")

        dist = NS(world_size=2, allreduce=_fail_allreduce)
        self.assertIsNone(
            admit_limit.apply_admit_limit(cfg, runner, _make_rm(kv), dist, _mapping())
        )
        self.assertEqual(cfg.cuda_graph_batch_sizes, LADDER)

    def test_apply_admit_limit_respects_user_set_batch_sizes(self) -> None:
        kv = _FakeKV(is_estimating=True)

        def _fail_allreduce(*args, **kwargs):
            raise AssertionError("explicit batch_sizes path must not call dist.allreduce")

        dist = NS(world_size=2, allreduce=_fail_allreduce)
        for explicit in ([1, 4, 12, 24], [1, 2, 4, 8]):
            with self.subTest(explicit=explicit):
                cfg = _make_config(batch_sizes=explicit, sizes=explicit)
                runner = _make_runner(cfg.cuda_graph_batch_sizes)
                self.assertIsNone(
                    admit_limit.apply_admit_limit(cfg, runner, _make_rm(kv), dist, _mapping())
                )
                self.assertEqual(cfg.cuda_graph_batch_sizes, explicit)

    def test_apply_admit_limit_skips_helix_cp(self) -> None:
        kv = _FakeKV(is_estimating=False, max_requests=0, oom_mode="none")
        cfg = _make_config()
        runner = _make_runner(cfg.cuda_graph_batch_sizes)
        self.assertIsNone(
            admit_limit.apply_admit_limit(
                cfg, runner, _make_rm(kv), None, _mapping(has_cp_helix=True)
            )
        )
        self.assertEqual(cfg.cuda_graph_batch_sizes, LADDER)

    def test_apply_admit_limit_skips_cross_kv_cache(self) -> None:
        kv = _FakeKV(is_estimating=False, max_requests=10)
        cross_kv = _FakeKV(is_estimating=False, max_requests=2)
        cfg = _make_config()
        runner = _make_runner(cfg.cuda_graph_batch_sizes)
        rm = NS(
            get_resource_manager=lambda key: {
                ResourceManagerType.KV_CACHE_MANAGER: kv,
                ResourceManagerType.CROSS_KV_CACHE_MANAGER: cross_kv,
            }.get(key)
        )
        self.assertIsNone(admit_limit.apply_admit_limit(cfg, runner, rm, None, _mapping()))
        self.assertEqual(cfg.cuda_graph_batch_sizes, LADDER)
        self.assertEqual(kv.active, [])

    def test_estimation_admit_bound_cuts_before_kv_sizing(self) -> None:
        cases = [
            (
                "v1_guaranteed_no_evict",
                _FakeKV,
                CapacitySchedulerPolicy.GUARANTEED_NO_EVICT,
                None,
                128,
            ),
            ("v1_max_utilization", _FakeKV, CapacitySchedulerPolicy.MAX_UTILIZATION, None, 128),
            (
                "v2_guaranteed_no_evict",
                _FakeKVV2,
                CapacitySchedulerPolicy.GUARANTEED_NO_EVICT,
                None,
                128,
            ),
            ("v1_with_draft_kv", _FakeKV, CapacitySchedulerPolicy.GUARANTEED_NO_EVICT, 1 << 20, 64),
        ]
        for name, kv_cls, policy, draft_bytes, expected_top in cases:
            with self.subTest(name=name):
                kv = kv_cls(is_estimating=True, allocated_bytes=2 << 30, bytes_per_token=1 << 20)
                draft_kv = (
                    None
                    if draft_bytes is None
                    else _FakeKV(is_estimating=True, allocated_bytes=0, bytes_per_token=draft_bytes)
                )
                spec_config = (
                    None if draft_kv is None else NS(spec_dec_mode=SpeculativeDecodingMode.MTP)
                )
                cfg = _make_config(
                    free_gpu_memory_fraction=1.0,
                    scheduler_policy=policy,
                    spec_config=spec_config,
                    max_draft_len=3 if spec_config else 0,
                    max_total_draft_tokens=3 if spec_config else 0,
                )
                runner = _make_runner(cfg.cuda_graph_batch_sizes)
                with (
                    patch("torch.cuda.empty_cache"),
                    patch("torch.cuda.mem_get_info", return_value=(98 << 30, 180 << 30)),
                ):
                    kept = admit_limit.apply_admit_limit(
                        cfg, runner, _make_rm(kv, draft_kv), None, _mapping()
                    )
                self.assertIsNotNone(kept)
                assert kept is not None
                self.assertEqual(kept[-1], expected_top)
                self.assertEqual(cfg.cuda_graph_batch_sizes, kept)
                self.assertEqual(runner.max_supported_batch_size, expected_top)

        # Focused V1 vs V2 comparison under GUARANTEED_NO_EVICT and STATIC_BATCH
        # with 80 GiB available (2 GiB temporary KV + 78 GiB free): V1 charges 1536 MiB/req
        # -> 53 -> ceiling 64; V2 (including subclasses whose name does not end in "V2" and
        # V2 STATIC_BATCH) charges prompt-only 1024 MiB/req -> 80 -> ceiling 128.
        for kv_cls, policy, expected_top in (
            (_FakeKV, CapacitySchedulerPolicy.GUARANTEED_NO_EVICT, 64),
            (_FakeKV, CapacitySchedulerPolicy.STATIC_BATCH, 64),
            (_FakeKVV2, CapacitySchedulerPolicy.GUARANTEED_NO_EVICT, 128),
            (_FakeDeepseekCacheManager, CapacitySchedulerPolicy.GUARANTEED_NO_EVICT, 128),
            (_FakeKVV2, CapacitySchedulerPolicy.STATIC_BATCH, 128),
        ):
            with self.subTest(v1_vs_v2=kv_cls.__name__, policy=policy.name):
                kv = kv_cls(is_estimating=True, allocated_bytes=2 << 30, bytes_per_token=1 << 20)
                cfg = _make_config(
                    free_gpu_memory_fraction=1.0,
                    scheduler_policy=policy,
                )
                runner = _make_runner(cfg.cuda_graph_batch_sizes)
                with (
                    patch("torch.cuda.empty_cache"),
                    patch("torch.cuda.mem_get_info", return_value=(78 << 30, 180 << 30)),
                ):
                    kept = admit_limit.apply_admit_limit(
                        cfg, runner, _make_rm(kv), None, _mapping()
                    )
                self.assertIsNotNone(kept)
                assert kept is not None
                self.assertEqual(kept[-1], expected_top)

    def test_estimation_admit_bound_takes_min_across_ranks(self) -> None:
        kv = _FakeKV(is_estimating=True, allocated_bytes=2 << 30, bytes_per_token=1 << 20)
        cfg = _make_config(free_gpu_memory_fraction=1.0)
        runner = _make_runner(cfg.cuda_graph_batch_sizes)

        def _fake_allreduce(value, *, op):
            self.assertEqual(op, ReduceOp.MIN)
            return min(value, 20.0)

        dist = NS(world_size=2, allreduce=_fake_allreduce)
        with (
            patch("torch.cuda.empty_cache"),
            patch("torch.cuda.mem_get_info", return_value=(98 << 30, 180 << 30)),
        ):
            kept = admit_limit.apply_admit_limit(cfg, runner, _make_rm(kv), dist, _mapping())
        self.assertEqual(kept, [1, 2, 4, 8, 16, 32])
        self.assertEqual(runner.max_supported_batch_size, 32)

    def test_final_admit_limit_measures_and_frees_all_requests(self) -> None:
        for oom_mode in ("raise", "none"):
            with self.subTest(oom_mode=oom_mode):
                kv = _FakeKV(is_estimating=False, max_requests=45, oom_mode=oom_mode)
                cfg = _make_config()
                runner = _make_runner(cfg.cuda_graph_batch_sizes)
                kept = admit_limit.apply_admit_limit(cfg, runner, _make_rm(kv), None, _mapping())
                self.assertEqual(kept, [1, 2, 4, 8, 16, 32, 64])
                self.assertEqual(cfg.cuda_graph_batch_sizes, kept)
                self.assertEqual(runner.max_supported_batch_size, 64)
                self.assertEqual(kv.active, [])
                self.assertEqual(len(kv.freed), 45)
                self.assertEqual(kv.recorded_token_nums, [1536] * 45)
        with self.subTest(manager="v2"):
            kv = _FakeKVV2(is_estimating=False, max_requests=2, oom_mode="none")
            cfg = _make_config()
            runner = _make_runner(cfg.cuda_graph_batch_sizes)
            kept = admit_limit.apply_admit_limit(cfg, runner, _make_rm(kv), None, _mapping())
            self.assertEqual(kept, [1, 2])
            self.assertEqual(cfg.cuda_graph_batch_sizes, [1, 2])
            self.assertEqual(kv.active, [])
            self.assertEqual(kv.freed, [0, 1])
            self.assertEqual(kv.recorded_token_nums, [1024, 1024])

    def test_request_shape_clamps_oversized_expected_osl(self) -> None:
        cfg = _make_config()
        for osl, expected in ((512, 1536), (10**400, 4096)):
            with self.subTest(osl=osl):
                tokens, _ = admit_limit._request_shape(
                    cfg,
                    NS(enable_block_reuse=False),
                    expected_isl=1024,
                    expected_osl=osl,
                    shared_prefix_tokens=0,
                    counts_osl=True,
                )
                self.assertEqual(tokens, expected)

    def test_final_admit_limit_takes_min_across_ranks(self) -> None:
        kv = _FakeKV(is_estimating=False, max_requests=45)
        cfg = _make_config()
        runner = _make_runner(cfg.cuda_graph_batch_sizes)
        calls = 0

        def _fake_allreduce(value, *, op):
            nonlocal calls
            self.assertEqual(op, ReduceOp.MIN)
            calls += 1
            # Calls 1 and 2 are _all_ranks_ok votes (eligibility + probe success); call 3 is capacity.
            if calls <= 2:
                return value
            return min(value, 20.0)

        dist = NS(world_size=2, allreduce=_fake_allreduce)
        kept = admit_limit.apply_admit_limit(cfg, runner, _make_rm(kv), dist, _mapping())
        self.assertEqual(kept, [1, 2, 4, 8, 16, 32])
        self.assertEqual(runner.max_supported_batch_size, 32)
        self.assertEqual(kv.active, [])
        self.assertEqual(len(kv.freed), 45)

        # Peer failure during final probe must raise on healthy ranks before capacity allreduce.
        kv_peer = _FakeKV(is_estimating=False, max_requests=45)
        cfg_peer = _make_config()
        peer_calls = 0

        def _peer_fail_allreduce(value, *, op):
            nonlocal peer_calls
            self.assertEqual(op, ReduceOp.MIN)
            peer_calls += 1
            # Call 1: eligibility ok; Call 2: peer rank failed probe (0).
            return 1.0 if peer_calls == 1 else 0.0

        dist_peer = NS(world_size=2, allreduce=_peer_fail_allreduce)
        with self.assertRaisesRegex(RuntimeError, "failed on another rank"):
            admit_limit.apply_admit_limit(
                cfg_peer,
                _make_runner(cfg_peer.cuda_graph_batch_sizes),
                _make_rm(kv_peer),
                dist_peer,
                _mapping(),
            )
        self.assertEqual(peer_calls, 2)
        self.assertEqual(kv_peer.active, [])

    def test_estimation_admit_bound_shared_prefix_reduces_per_request_kv(self) -> None:
        kv_reuse = _FakeKV(
            is_estimating=True,
            allocated_bytes=2 << 30,
            bytes_per_token=1 << 20,
            enable_block_reuse=True,
        )
        kv_no_reuse = _FakeKV(
            is_estimating=True,
            allocated_bytes=2 << 30,
            bytes_per_token=1 << 20,
            enable_block_reuse=False,
        )
        cfg_no_prefix = _make_config(
            expected_isl=1024,
            expected_osl=1,
            shared_prefix_tokens=0,
            free_gpu_memory_fraction=1.0,
        )
        cfg_shared = _make_config(
            expected_isl=1024,
            expected_osl=1,
            shared_prefix_tokens=512,
            free_gpu_memory_fraction=1.0,
        )
        cfg_shared_no_reuse = _make_config(
            expected_isl=1024,
            expected_osl=1,
            shared_prefix_tokens=512,
            free_gpu_memory_fraction=1.0,
        )
        with (
            patch("torch.cuda.empty_cache"),
            patch("torch.cuda.mem_get_info", return_value=(98 << 30, 180 << 30)),
        ):
            kept_no_prefix = admit_limit.apply_admit_limit(
                cfg_no_prefix,
                _make_runner(cfg_no_prefix.cuda_graph_batch_sizes),
                _make_rm(kv_reuse),
                None,
                _mapping(),
            )
            kept_shared = admit_limit.apply_admit_limit(
                cfg_shared,
                _make_runner(cfg_shared.cuda_graph_batch_sizes),
                _make_rm(kv_reuse),
                None,
                _mapping(),
            )
            kept_no_reuse = admit_limit.apply_admit_limit(
                cfg_shared_no_reuse,
                _make_runner(cfg_shared_no_reuse.cuda_graph_batch_sizes),
                _make_rm(kv_no_reuse),
                None,
                _mapping(),
            )
        self.assertIsNotNone(kept_no_prefix)
        self.assertIsNotNone(kept_shared)
        self.assertIsNotNone(kept_no_reuse)
        assert kept_no_prefix is not None and kept_shared is not None and kept_no_reuse is not None
        self.assertEqual(kept_no_prefix[-1], 128)
        self.assertEqual(kept_shared[-1], 256)
        self.assertEqual(kept_no_reuse[-1], 128)

    def test_estimation_admit_bound_max_utilization_ignores_osl(self) -> None:
        kv = _FakeKV(is_estimating=True, allocated_bytes=2 << 30, bytes_per_token=1 << 20)
        cfg_no_evict = _make_config(
            expected_isl=512,
            expected_osl=1536,
            free_gpu_memory_fraction=1.0,
            scheduler_policy=CapacitySchedulerPolicy.GUARANTEED_NO_EVICT,
        )
        cfg_max_util = _make_config(
            expected_isl=512,
            expected_osl=1536,
            free_gpu_memory_fraction=1.0,
            scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
        )
        with (
            patch("torch.cuda.empty_cache"),
            patch("torch.cuda.mem_get_info", return_value=(98 << 30, 180 << 30)),
        ):
            kept_no_evict = admit_limit.apply_admit_limit(
                cfg_no_evict,
                _make_runner(cfg_no_evict.cuda_graph_batch_sizes),
                _make_rm(kv),
                None,
                _mapping(),
            )
            kept_max_util = admit_limit.apply_admit_limit(
                cfg_max_util,
                _make_runner(cfg_max_util.cuda_graph_batch_sizes),
                _make_rm(kv),
                None,
                _mapping(),
            )
        self.assertIsNotNone(kept_no_evict)
        self.assertIsNotNone(kept_max_util)
        assert kept_no_evict is not None and kept_max_util is not None
        self.assertEqual(kept_no_evict[-1], 64)
        self.assertEqual(kept_max_util[-1], 256)

    def test_estimation_admit_bound_skips_sliding_window_attention(self) -> None:
        kv = _FakeKV(
            is_estimating=True,
            allocated_bytes=2 << 30,
            bytes_per_token=1 << 20,
            max_attention_window_vec=[256, 4096],
        )
        cfg = _make_config(free_gpu_memory_fraction=1.0)
        runner = _make_runner(cfg.cuda_graph_batch_sizes)
        with (
            patch("torch.cuda.empty_cache"),
            patch("torch.cuda.mem_get_info", return_value=(98 << 30, 180 << 30)),
        ):
            self.assertIsNone(
                admit_limit.apply_admit_limit(cfg, runner, _make_rm(kv), None, _mapping())
            )
        self.assertEqual(cfg.cuda_graph_batch_sizes, LADDER)

    def test_ineligible_admit_limit_logs_skip_reason_on_rank_zero(self) -> None:
        class _PeerIneligibleDist:
            world_size = 2

            def allreduce(self, val, op=None):
                return 0.0

        for kwargs, dist, rank, expected in (
            ({"expected_osl": None}, None, 0, "expected_isl and expected_osl are not both set"),
            ({}, _PeerIneligibleDist(), 0, "another rank is ineligible"),
            ({"expected_osl": None}, None, 1, None),
        ):
            with self.subTest(expected=expected, rank=rank):
                cfg = _make_config(**kwargs)
                runner = _make_runner(cfg.cuda_graph_batch_sizes)
                kv = _FakeKV(is_estimating=False)
                with patch.object(admit_limit, "logger") as log:
                    self.assertIsNone(
                        admit_limit.apply_admit_limit(
                            cfg, runner, _make_rm(kv), dist, _mapping(rank=rank)
                        )
                    )
                if expected is None:
                    log.info.assert_not_called()
                else:
                    log.info.assert_called_once()
                    self.assertIn("pruning skipped", log.info.call_args.args[0])
                    self.assertIn(expected, log.info.call_args.args[0])
                self.assertEqual(cfg.cuda_graph_batch_sizes, LADDER)
                self.assertEqual(kv.recorded_token_nums, [])

    def test_v1_sliding_window_cache_skips_final_probe(self) -> None:
        for name, kv_cls, windows, skipped in (
            ("v1_window_below_request", _FakeKV, [256, 4096], True),
            ("v1_window_covers_request", _FakeKV, [4096], False),
            ("v2_window_below_request", _FakeKVV2, [256, 4096], False),
        ):
            with self.subTest(name=name):
                cfg = _make_config()
                runner = _make_runner(cfg.cuda_graph_batch_sizes)
                kv = kv_cls(
                    is_estimating=False,
                    max_requests=10,
                    oom_mode="none" if kv_cls is _FakeKVV2 else "raise",
                    max_attention_window_vec=windows,
                )
                with patch.object(admit_limit, "logger") as log:
                    kept = admit_limit.apply_admit_limit(
                        cfg, runner, _make_rm(kv), None, _mapping()
                    )
                if skipped:
                    self.assertIsNone(kept)
                    self.assertEqual(kv.recorded_token_nums, [])
                    self.assertIn("sliding-window", log.info.call_args.args[0])
                    self.assertEqual(cfg.cuda_graph_batch_sizes, LADDER)
                else:
                    self.assertIsNotNone(kept)

    def test_prompt_budget_cache_is_ineligible(self) -> None:
        for is_estimating in (True, False):
            with self.subTest(is_estimating=is_estimating):
                cfg = _make_config(free_gpu_memory_fraction=1.0)
                runner = _make_runner(cfg.cuda_graph_batch_sizes)
                kv = _FakeKV(is_estimating=is_estimating)
                kv.prompt_budget = 512
                with patch.object(admit_limit, "logger") as log:
                    self.assertIsNone(
                        admit_limit.apply_admit_limit(cfg, runner, _make_rm(kv), None, _mapping())
                    )
                self.assertIn("prompt budget", log.info.call_args.args[0])
                self.assertEqual(kv.recorded_token_nums, [])
                self.assertEqual(cfg.cuda_graph_batch_sizes, LADDER)

    def test_final_probe_reserves_smallest_scheduled_draft(self) -> None:
        for draft_len_mapping, expected in (
            (None, 3),
            ({size: 3 if size <= 4 else 2 for size in LADDER}, 2),
            ({size: 3 if size <= 5 else 1 if size <= 16 else 0 for size in LADDER}, 0),
        ):
            with self.subTest(draft_len_mapping=draft_len_mapping):
                spec_config = NS(spec_dec_mode=SpeculativeDecodingMode.MTP)
                cfg = _make_config(
                    spec_config=spec_config, max_draft_len=3, max_total_draft_tokens=3
                )
                runner = _make_runner(cfg.cuda_graph_batch_sizes)
                runner.dynamic_draft_len_mapping = draft_len_mapping
                kv = _FakeKV(is_estimating=False, max_requests=10)
                with patch.object(admit_limit, "get_draft_kv_cache_manager", return_value=None):
                    kept = admit_limit.apply_admit_limit(
                        cfg, runner, _make_rm(kv), None, _mapping()
                    )
                self.assertIsNotNone(kept)
                self.assertEqual(set(kv.recorded_draft), {(expected, expected)})

    def test_explicit_batch_sizes_log_skip_reason_on_rank_zero(self) -> None:
        for rank in (0, 1):
            with self.subTest(rank=rank):
                cfg = _make_config(batch_sizes=[1, 2, 4])
                before = list(cfg.cuda_graph_batch_sizes)
                runner = _make_runner(cfg.cuda_graph_batch_sizes)
                kv = _FakeKV(is_estimating=False)
                with patch.object(admit_limit, "logger") as log:
                    self.assertIsNone(
                        admit_limit.apply_admit_limit(
                            cfg, runner, _make_rm(kv), None, _mapping(rank=rank)
                        )
                    )
                if rank == 0:
                    log.info.assert_called_once()
                    self.assertIn("pruning skipped", log.info.call_args.args[0])
                    self.assertIn("batch_sizes", log.info.call_args.args[0])
                else:
                    log.info.assert_not_called()
                self.assertEqual(cfg.cuda_graph_batch_sizes, before)
                self.assertEqual(kv.recorded_token_nums, [])

    def test_estimation_admit_bound_logs_skip_reason(self) -> None:
        for name, kv_kwargs, mem_patch, expected in (
            (
                "layout",
                {},
                {"return_value": (98 << 30, 180 << 30)},
                "cannot project",
            ),
            ("query", {}, {"side_effect": RuntimeError("mem query boom")}, "capacity query failed"),
            (
                "bytes_per_token",
                {"bytes_per_token": 0},
                {"return_value": (98 << 30, 180 << 30)},
                "no KV bytes per token",
            ),
            (
                "too_small",
                {"allocated_bytes": 0},
                {"return_value": (1 << 20, 180 << 30)},
                "does not fit",
            ),
        ):
            with self.subTest(name=name):
                kv = _FakeKV(is_estimating=True, **kv_kwargs)
                kv.final_derives_attention_windows = name == "layout"
                cfg = _make_config(free_gpu_memory_fraction=1.0)
                runner = _make_runner(cfg.cuda_graph_batch_sizes)
                with (
                    patch.object(admit_limit, "logger") as log,
                    patch("torch.cuda.empty_cache"),
                    patch("torch.cuda.mem_get_info", **mem_patch),
                ):
                    self.assertIsNone(
                        admit_limit.apply_admit_limit(cfg, runner, _make_rm(kv), None, _mapping())
                    )
                log.info.assert_called_once()
                self.assertIn("estimation admit bound skipped", log.info.call_args.args[0])
                self.assertIn(expected, log.info.call_args.args[0])
                if name == "query":
                    log.warning.assert_called_once()
                    self.assertIn("mem query boom", log.warning.call_args.args[0])
                else:
                    log.warning.assert_not_called()
                self.assertEqual(cfg.cuda_graph_batch_sizes, LADDER)

    def test_estimation_admit_bound_skips_windows_derived_at_final_sizing(self) -> None:
        kv = _FakeKV(is_estimating=True, allocated_bytes=2 << 30, bytes_per_token=1 << 20)
        kv.final_derives_attention_windows = True
        cfg = _make_config(free_gpu_memory_fraction=1.0)
        runner = _make_runner(cfg.cuda_graph_batch_sizes)
        with (
            patch("torch.cuda.empty_cache"),
            patch("torch.cuda.mem_get_info", return_value=(98 << 30, 180 << 30)),
        ):
            self.assertIsNone(
                admit_limit.apply_admit_limit(cfg, runner, _make_rm(kv), None, _mapping())
            )
        self.assertEqual(cfg.cuda_graph_batch_sizes, LADDER)

    def test_padding_disabled_does_not_retain_oversized_batch(self) -> None:
        # Final phase: admissible=45 with enable_padding=False -> keeps up to 32 (not 64).
        kv_final = _FakeKV(is_estimating=False, max_requests=45)
        cfg_final = _make_config(enable_padding=False)
        runner_final = _make_runner(cfg_final.cuda_graph_batch_sizes)
        kept_final = admit_limit.apply_admit_limit(
            cfg_final, runner_final, _make_rm(kv_final), None, _mapping()
        )
        self.assertEqual(kept_final, [1, 2, 4, 8, 16, 32])
        self.assertEqual(runner_final.max_supported_batch_size, 32)

        # Estimation phase: 100 GiB / (1024 * 1 MiB) = 100 requests -> keeps up to 64 (not 128).
        kv_est = _FakeKV(is_estimating=True, allocated_bytes=2 << 30, bytes_per_token=1 << 20)
        cfg_est = _make_config(enable_padding=False, free_gpu_memory_fraction=1.0)
        runner_est = _make_runner(cfg_est.cuda_graph_batch_sizes)
        with (
            patch("torch.cuda.empty_cache"),
            patch("torch.cuda.mem_get_info", return_value=(98 << 30, 180 << 30)),
        ):
            kept_est = admit_limit.apply_admit_limit(
                cfg_est, runner_est, _make_rm(kv_est), None, _mapping()
            )
        self.assertEqual(kept_est, [1, 2, 4, 8, 16, 32, 64])
        self.assertEqual(runner_est.max_supported_batch_size, 64)

    def test_final_admit_limit_reraises_runtime_error_when_blocks_leaked(self) -> None:
        kv = _FakeKV(is_estimating=False, max_requests=5, oom_mode="raise", leak_on_oom=True)
        cfg = _make_config()
        runner = _make_runner(cfg.cuda_graph_batch_sizes)
        with self.assertRaisesRegex(RuntimeError, "KV cache full"):
            admit_limit.apply_admit_limit(cfg, runner, _make_rm(kv), None, _mapping())
        self.assertEqual(kv.active, [])
        self.assertEqual(len(kv.freed), 5)

    def test_final_admit_limit_shared_prefix_token_budget(self) -> None:
        class _TokenBudgetKV:
            is_estimating_kv_cache = False

            def __init__(self, *, token_budget: int, enable_block_reuse: bool) -> None:
                self._budget = token_budget
                self._used = 0
                self.enable_block_reuse = enable_block_reuse
                self.tokens_per_block = 64
                self.active: dict[int, int] = {}

            def get_num_free_blocks(self) -> int:
                return self._budget - self._used

            def add_dummy_requests(self, *, request_ids, token_nums, **kwargs):
                total = sum(token_nums)
                if self._used + total > self._budget:
                    return None
                self._used += total
                for rid, toks in zip(request_ids, token_nums):
                    self.active[rid] = toks
                return list(request_ids)

            def free_resources(self, req) -> None:
                self._used -= self.active.pop(req)

        # Budget 5120 tokens, ISL=1024, OSL=512, shared_prefix=512:
        # - With reuse: 1st request 1536, each additional 1024 -> 4 fit (4608 <= 5120, 5th=5632).
        # - Without reuse: every request 1536 -> 3 fit (4608 <= 5120, 4th=6144).
        for reuse, expected_kept in ((True, [1, 2, 4]), (False, [1, 2])):
            with self.subTest(enable_block_reuse=reuse):
                kv = _TokenBudgetKV(token_budget=5120, enable_block_reuse=reuse)
                cfg = _make_config(
                    expected_isl=1024,
                    expected_osl=512,
                    shared_prefix_tokens=512,
                    enable_padding=False,
                )
                runner = _make_runner(cfg.cuda_graph_batch_sizes)
                kept = admit_limit.apply_admit_limit(cfg, runner, _make_rm(kv), None, _mapping())
                self.assertEqual(kept, expected_kept)
                self.assertEqual(kv.active, {})
                self.assertEqual(kv.get_num_free_blocks(), 5120)

    def test_shared_prefix_credit_counts_only_full_reusable_blocks(self) -> None:
        cfg = _make_config()
        for isl, prefix, reuse, tokens_per_block, expected in (
            (64, 64, True, 64, 0),
            (1024, 100, True, 64, 64),
            (1024, 512, True, 64, 512),
            (1024, 1024, True, 64, 960),
            (1024, 512, False, 64, 0),
            (1024, 512, True, None, 0),
        ):
            with self.subTest(isl=isl, prefix=prefix, reuse=reuse, tpb=tokens_per_block):
                kv = NS(enable_block_reuse=reuse)
                if tokens_per_block is not None:
                    kv.tokens_per_block = tokens_per_block
                _, shared = admit_limit._request_shape(
                    cfg,
                    kv,
                    expected_isl=isl,
                    expected_osl=1,
                    shared_prefix_tokens=prefix,
                    counts_osl=True,
                )
                self.assertEqual(shared, expected)

    def test_final_admit_limit_with_linear_draft_pool_exhaustion(self) -> None:
        for oom_mode in ("raise", "none"):
            with self.subTest(oom_mode=oom_mode):
                target_kv = _FakeKV(is_estimating=False, max_requests=10, oom_mode=oom_mode)
                draft_kv = _FakeKV(is_estimating=False, max_requests=2, oom_mode=oom_mode)
                spec_config = NS(spec_dec_mode=SpeculativeDecodingMode.MTP)
                cfg = _make_config(
                    enable_padding=False,
                    spec_config=spec_config,
                    max_draft_len=3,
                    max_total_draft_tokens=3,
                )
                runner = _make_runner(cfg.cuda_graph_batch_sizes)
                with patch.object(admit_limit, "get_draft_kv_cache_manager", return_value=draft_kv):
                    kept = admit_limit.apply_admit_limit(
                        cfg, runner, _make_rm(target_kv), None, _mapping()
                    )
                self.assertEqual(kept, [1, 2])
                self.assertEqual(target_kv.active, [])
                self.assertEqual(draft_kv.active, [])
                self.assertEqual(len(draft_kv.freed), 2)
                self.assertEqual(target_kv.get_num_free_blocks(), 1000)
                self.assertEqual(draft_kv.get_num_free_blocks(), 1000)

    def test_generated_batch_sizes_survive_torch_llm_args_and_model_defaults(self) -> None:
        # 1. Typed DecodeCudaGraphConfig with only max_batch_size passed into TorchLlmArgs
        #    and reconstructed via apply_model_defaults_to_llm_args must remain eligible.
        typed_cg = DecodeCudaGraphConfig(
            max_batch_size=256,
            enable_padding=True,
            expected_isl=1024,
            expected_osl=512,
        )
        args = TorchLlmArgs(model="dummy-model", cuda_graph_config=typed_cg)
        apply_model_defaults_to_llm_args(args, {"enable_chunked_prefill": True})
        self.assertIsNotNone(args.cuda_graph_config)
        assert args.cuda_graph_config is not None
        self.assertNotIn("batch_sizes", args.cuda_graph_config.model_fields_set)

        cfg = NS(
            cuda_graph_config=args.cuda_graph_config,
            cuda_graph_batch_sizes=list(args.cuda_graph_config.batch_sizes),
            spec_config=None,
            max_draft_len=0,
            max_total_draft_tokens=0,
            max_seq_len=4096,
            max_beam_width=1,
            use_mrope=False,
            free_gpu_memory_fraction=1.0,
            capacity_scheduler_policy=CapacitySchedulerPolicy.GUARANTEED_NO_EVICT,
        )
        runner = _make_runner(cfg.cuda_graph_batch_sizes)
        kv = _FakeKV(is_estimating=False, max_requests=10)
        kept = admit_limit.apply_admit_limit(cfg, runner, _make_rm(kv), None, _mapping())
        self.assertIsNotNone(kept)
        assert kept is not None
        self.assertLess(kept[-1], 256)

        # 2. Explicit batch_sizes matching the generated default must remain protected
        #    even after TorchLlmArgs validation and apply_model_defaults_to_llm_args.
        explicit_cg = DecodeCudaGraphConfig(
            batch_sizes=[1, 2, 3, 4],
            max_batch_size=4,
            enable_padding=False,
            expected_isl=1024,
            expected_osl=512,
        )
        explicit_args = TorchLlmArgs(model="dummy-model", cuda_graph_config=explicit_cg)
        apply_model_defaults_to_llm_args(explicit_args, {"enable_chunked_prefill": True})
        self.assertIsNotNone(explicit_args.cuda_graph_config)
        assert explicit_args.cuda_graph_config is not None
        self.assertIn("batch_sizes", explicit_args.cuda_graph_config.model_fields_set)
        cfg_explicit = NS(
            cuda_graph_config=explicit_args.cuda_graph_config,
            cuda_graph_batch_sizes=list(explicit_args.cuda_graph_config.batch_sizes),
            spec_config=None,
            max_draft_len=0,
            max_total_draft_tokens=0,
            max_seq_len=4096,
            max_beam_width=1,
            use_mrope=False,
            free_gpu_memory_fraction=1.0,
            capacity_scheduler_policy=CapacitySchedulerPolicy.GUARANTEED_NO_EVICT,
        )
        self.assertIsNone(
            admit_limit.apply_admit_limit(
                cfg_explicit,
                _make_runner(cfg_explicit.cuda_graph_batch_sizes),
                _make_rm(_FakeKV(is_estimating=False, max_requests=1)),
                None,
                _mapping(),
            )
        )

    def test_schedule_key_merge_preserves_batch_sizes_provenance(self) -> None:
        # 1. Generated ladder + draft_len_schedule (with non-ladder threshold 5)
        #    must merge 5 and remain eligible for pruning.
        spec_cfg = MTPDecodingConfig(num_nextn_predict_layers=3, draft_len_schedule={5: 3, 16: 1})
        gen_cg = DecodeCudaGraphConfig(
            max_batch_size=256,
            enable_padding=True,
            expected_isl=1024,
            expected_osl=512,
        )
        gen_args = TorchLlmArgs(
            model="dummy-model", cuda_graph_config=gen_cg, speculative_config=spec_cfg
        )
        self.assertIsNotNone(gen_args.cuda_graph_config)
        assert gen_args.cuda_graph_config is not None
        self.assertIn(5, gen_args.cuda_graph_config.batch_sizes)
        self.assertNotIn("batch_sizes", gen_args.cuda_graph_config.model_fields_set)
        cfg_gen = NS(
            cuda_graph_config=gen_args.cuda_graph_config,
            cuda_graph_batch_sizes=list(gen_args.cuda_graph_config.batch_sizes),
            spec_config=None,
            max_draft_len=0,
            max_total_draft_tokens=0,
            max_seq_len=4096,
            max_beam_width=1,
            use_mrope=False,
            free_gpu_memory_fraction=1.0,
            capacity_scheduler_policy=CapacitySchedulerPolicy.GUARANTEED_NO_EVICT,
        )
        kept = admit_limit.apply_admit_limit(
            cfg_gen,
            _make_runner(cfg_gen.cuda_graph_batch_sizes),
            _make_rm(_FakeKV(is_estimating=False, max_requests=10)),
            None,
            _mapping(),
        )
        self.assertIsNotNone(kept)
        assert kept is not None
        self.assertLess(kept[-1], 256)

        # 2. Explicit batch_sizes + draft_len_schedule must merge 5 and stay protected.
        exp_cg = DecodeCudaGraphConfig(
            batch_sizes=[1, 2, 4, 8],
            max_batch_size=8,
            enable_padding=True,
            expected_isl=1024,
            expected_osl=512,
        )
        exp_args = TorchLlmArgs(
            model="dummy-model", cuda_graph_config=exp_cg, speculative_config=spec_cfg
        )
        self.assertIsNotNone(exp_args.cuda_graph_config)
        assert exp_args.cuda_graph_config is not None
        self.assertIn(5, exp_args.cuda_graph_config.batch_sizes)
        self.assertIn("batch_sizes", exp_args.cuda_graph_config.model_fields_set)
        cfg_exp = NS(
            cuda_graph_config=exp_args.cuda_graph_config,
            cuda_graph_batch_sizes=list(exp_args.cuda_graph_config.batch_sizes),
            spec_config=None,
            max_draft_len=0,
            max_total_draft_tokens=0,
            max_seq_len=4096,
            max_beam_width=1,
            use_mrope=False,
            free_gpu_memory_fraction=1.0,
            capacity_scheduler_policy=CapacitySchedulerPolicy.GUARANTEED_NO_EVICT,
        )
        self.assertIsNone(
            admit_limit.apply_admit_limit(
                cfg_exp,
                _make_runner(cfg_exp.cuda_graph_batch_sizes),
                _make_rm(_FakeKV(is_estimating=False, max_requests=1)),
                None,
                _mapping(),
            )
        )

    def test_dynamic_draft_capture_plan_follows_pruned_ladder(self) -> None:
        cfg = _make_config(sizes=[1, 2, 4, 5, 8, 16, 32])
        cfg.spec_config = NS(
            spec_dec_mode=SpeculativeDecodingMode.MTP, draft_len_schedule={5: 3, 16: 1}
        )
        self.assertTrue(cfg.spec_config.spec_dec_mode.support_dynamic_draft_len())
        mapping = compute_dynamic_draft_len_mapping(cfg)
        self.assertEqual(mapping, {1: 3, 2: 3, 4: 3, 5: 3, 8: 1, 16: 1, 32: 0})
        graphs = NS(_config=cfg, _dynamic_draft_len_mapping=mapping, _inputs=None)

        unpruned = DecoderCudaGraphs._get_graphs_to_capture(
            graphs, sorted(cfg.cuda_graph_batch_sizes, reverse=True)
        )
        self.assertEqual(sorted(unpruned), sorted(mapping.items()))

        admit_limit._apply_decode_top(cfg, _make_runner(cfg.cuda_graph_batch_sizes), 8)
        pruned = DecoderCudaGraphs._get_graphs_to_capture(
            graphs, sorted(cfg.cuda_graph_batch_sizes, reverse=True)
        )
        self.assertEqual(sorted(pruned), [(1, 3), (2, 3), (4, 3), (5, 3), (8, 1)])

    def test_model_default_updating_max_batch_size_regenerates_generated_ladder(self) -> None:
        args = TorchLlmArgs(
            model="dummy-model",
            cuda_graph_config=DecodeCudaGraphConfig(
                expected_isl=1024,
            expected_osl=512,
            ),
        )
        apply_model_defaults_to_llm_args(args, {"cuda_graph_config": {"max_batch_size": 512}})
        self.assertIsNotNone(args.cuda_graph_config)
        assert args.cuda_graph_config is not None
        self.assertEqual(args.cuda_graph_config.max_batch_size, 512)
        self.assertEqual(max(args.cuda_graph_config.batch_sizes), 512)
        self.assertNotIn("batch_sizes", args.cuda_graph_config.model_fields_set)

    def test_model_default_max_batch_size_keeps_explicit_ladder(self) -> None:
        args = TorchLlmArgs(
            model="dummy-model",
            cuda_graph_config=DecodeCudaGraphConfig(batch_sizes=[1, 2, 4]),
        )
        apply_model_defaults_to_llm_args(args, {"cuda_graph_config": {"max_batch_size": 512}})
        self.assertIsNotNone(args.cuda_graph_config)
        assert args.cuda_graph_config is not None
        self.assertEqual(args.cuda_graph_config.batch_sizes, [1, 2, 4])
        self.assertEqual(args.cuda_graph_config.max_batch_size, 4)

    def test_model_default_batch_sizes_yield_to_user_max_batch_size(self) -> None:
        defaults = {"cuda_graph_config": {"batch_sizes": [1, 2, 4]}}
        with self.subTest(user="max_batch_size"):
            args = TorchLlmArgs(
                model="dummy-model",
                cuda_graph_config=DecodeCudaGraphConfig(max_batch_size=256),
            )
            apply_model_defaults_to_llm_args(args, defaults)
            assert args.cuda_graph_config is not None
            self.assertEqual(args.cuda_graph_config.max_batch_size, 256)
            self.assertEqual(args.cuda_graph_config.batch_sizes[-1], 256)
            self.assertNotIn("batch_sizes", args.cuda_graph_config.model_fields_set)
        with self.subTest(user="nothing"):
            args = TorchLlmArgs(model="dummy-model", cuda_graph_config=DecodeCudaGraphConfig())
            apply_model_defaults_to_llm_args(args, defaults)
            assert args.cuda_graph_config is not None
            self.assertEqual(args.cuda_graph_config.batch_sizes, [1, 2, 4])
            self.assertEqual(args.cuda_graph_config.max_batch_size, 4)
        with self.subTest(default="null_batch_sizes"):
            args = TorchLlmArgs(model="dummy-model", cuda_graph_config=DecodeCudaGraphConfig())
            apply_model_defaults_to_llm_args(args, {"cuda_graph_config": {"batch_sizes": None}})
            assert args.cuda_graph_config is not None
            self.assertNotIn("batch_sizes", args.cuda_graph_config.model_fields_set)

    def test_unrelated_model_defaults_keep_schedule_merged_ladder(self) -> None:
        args = TorchLlmArgs(
            model="dummy-model",
            cuda_graph_config=DecodeCudaGraphConfig(max_batch_size=128, enable_padding=False),
            speculative_config=MTPDecodingConfig(
                num_nextn_predict_layers=3, draft_len_schedule={5: 3}
            ),
        )
        assert args.cuda_graph_config is not None
        ladder = list(args.cuda_graph_config.batch_sizes)
        self.assertIn(3, ladder)
        apply_model_defaults_to_llm_args(args, {"enable_chunked_prefill": True})
        self.assertEqual(args.cuda_graph_config.batch_sizes, ladder)
        self.assertNotIn("batch_sizes", args.cuda_graph_config.model_fields_set)

    def test_overridden_model_default_max_batch_size_keeps_schedule_merged_ladder(self) -> None:
        args = TorchLlmArgs(
            model="dummy-model",
            cuda_graph_config=DecodeCudaGraphConfig(max_batch_size=32, enable_padding=True),
            speculative_config=MTPDecodingConfig(
                num_nextn_predict_layers=3, draft_len_schedule={5: 3}
            ),
        )
        assert args.cuda_graph_config is not None
        ladder = list(args.cuda_graph_config.batch_sizes)
        apply_model_defaults_to_llm_args(args, {"cuda_graph_config": {"max_batch_size": 64}})
        self.assertEqual(args.cuda_graph_config.max_batch_size, 32)
        self.assertEqual(args.cuda_graph_config.batch_sizes, ladder)
        self.assertNotIn("batch_sizes", args.cuda_graph_config.model_fields_set)

    def test_model_default_enable_padding_regenerates_generated_ladder(self) -> None:
        with self.subTest(user="unset"):
            args = TorchLlmArgs(
                model="dummy-model",
                cuda_graph_config=DecodeCudaGraphConfig(max_batch_size=128),
            )
            assert args.cuda_graph_config is not None
            unpadded_ladder = list(args.cuda_graph_config.batch_sizes)
            apply_model_defaults_to_llm_args(args, {"cuda_graph_config": {"enable_padding": True}})
            self.assertTrue(args.cuda_graph_config.enable_padding)
            self.assertNotEqual(args.cuda_graph_config.batch_sizes, unpadded_ladder)
            self.assertEqual(
                args.cuda_graph_config.batch_sizes,
                DecodeCudaGraphConfig(max_batch_size=128, enable_padding=True).batch_sizes,
            )
            self.assertNotIn("batch_sizes", args.cuda_graph_config.model_fields_set)
        with self.subTest(user="explicit_false"):
            args = TorchLlmArgs(
                model="dummy-model",
                cuda_graph_config=DecodeCudaGraphConfig(max_batch_size=128, enable_padding=False),
            )
            assert args.cuda_graph_config is not None
            unpadded_ladder = list(args.cuda_graph_config.batch_sizes)
            apply_model_defaults_to_llm_args(args, {"cuda_graph_config": {"enable_padding": True}})
            self.assertFalse(args.cuda_graph_config.enable_padding)
            self.assertEqual(args.cuda_graph_config.batch_sizes, unpadded_ladder)
            self.assertNotIn("batch_sizes", args.cuda_graph_config.model_fields_set)

    def test_context_only_and_context_swa_caches_are_skipped(self) -> None:
        for name, extra_attrs in (
            ("context_only", {"is_context_only_cache": True}),
            ("context_swa", {"context_swa_layer_limit": 2}),
            ("recurrent_state", {"keeps_recurrent_state": True}),
        ):
            with self.subTest(case=name):
                kv = _FakeKV(is_estimating=False, max_requests=10)
                for attr, val in extra_attrs.items():
                    setattr(kv, attr, val)
                add_mock = Mock(wraps=kv.add_dummy_requests)
                kv.add_dummy_requests = add_mock
                cfg = _make_config()
                runner = _make_runner(cfg.cuda_graph_batch_sizes)
                self.assertIsNone(
                    admit_limit.apply_admit_limit(cfg, runner, _make_rm(kv), None, _mapping())
                )
                add_mock.assert_not_called()
                self.assertEqual(cfg.cuda_graph_batch_sizes, LADDER)

    def test_final_admit_limit_propagates_non_capacity_runtime_error(self) -> None:
        for message in ("corrupted page table", "No free block found. This shouldn't happen!"):
            with self.subTest(message=message):
                kv = _FakeKV(is_estimating=False, max_requests=10)
                orig_add = kv.add_dummy_requests
                calls = 0

                def _failing_add(**kwargs):
                    nonlocal calls
                    calls += 1
                    if calls == 2:
                        raise RuntimeError(message)
                    return orig_add(**kwargs)

                kv.add_dummy_requests = _failing_add
                cfg = _make_config()
                runner = _make_runner(cfg.cuda_graph_batch_sizes)
                with self.assertRaisesRegex(RuntimeError, re.escape(message)):
                    admit_limit.apply_admit_limit(cfg, runner, _make_rm(kv), None, _mapping())
                self.assertEqual(kv.active, [])
                self.assertEqual(len(kv.freed), 1)
                self.assertEqual(cfg.cuda_graph_batch_sizes, LADDER)
        self.assertTrue(
            admit_limit._is_kv_capacity_error(
                RuntimeError("Can't allocate new blocks for window size 4. No free blocks left.")
            )
        )

    def test_final_admit_limit_v2_error_survives_registered_dummy(self) -> None:
        class _StrictFakeKVV2(_FakeKVV2):
            def get_num_free_blocks(self) -> int:
                assert not self.active, "only used when the kv cache manager is empty"
                return super().get_num_free_blocks()

        kv = _StrictFakeKVV2(is_estimating=False, max_requests=10)
        orig_add = kv.add_dummy_requests

        def _add_then_fail(**kwargs):
            if kwargs["request_ids"] == [1]:
                kv.active.extend(kwargs["request_ids"])
                raise RuntimeError("mrope boom")
            return orig_add(**kwargs)

        kv.add_dummy_requests = _add_then_fail
        cfg = _make_config()
        runner = _make_runner(cfg.cuda_graph_batch_sizes)
        with self.assertRaisesRegex(RuntimeError, "mrope boom"):
            admit_limit.apply_admit_limit(cfg, runner, _make_rm(kv), None, _mapping())
        self.assertEqual(kv.freed, [0])
        self.assertEqual(cfg.cuda_graph_batch_sizes, LADDER)

    def test_final_admit_limit_cleanup_runs_all_releases_on_fault(self) -> None:
        target_kv = _FakeKV(is_estimating=False, max_requests=2, oom_mode="none")
        draft_kv = _FakeKV(is_estimating=False, max_requests=2, oom_mode="none")
        orig_target_free = target_kv.free_resources

        def _faulty_free(req) -> None:
            orig_target_free(req)
            if req == 0:
                raise RuntimeError("target release failed")

        target_kv.free_resources = _faulty_free
        spec_config = NS(spec_dec_mode=SpeculativeDecodingMode.MTP)
        cfg = _make_config(
            spec_config=spec_config,
            max_draft_len=3,
            max_total_draft_tokens=3,
        )
        runner = _make_runner(cfg.cuda_graph_batch_sizes)
        with patch.object(admit_limit, "get_draft_kv_cache_manager", return_value=draft_kv):
            with self.assertRaisesRegex(RuntimeError, "target release failed"):
                admit_limit.apply_admit_limit(cfg, runner, _make_rm(target_kv), None, _mapping())
        self.assertEqual(target_kv.active, [])
        self.assertEqual(draft_kv.active, [])
        self.assertEqual(target_kv.freed, [0, 1])
        self.assertEqual(draft_kv.freed, [0, 1])

    def test_model_engine_forwards_admission_settings_to_decoder_runner_config(self) -> None:
        engine = Mock()
        engine.model.runtime_hooks = None
        engine.llm_args.kv_cache_config.free_gpu_memory_fraction = 0.75
        engine.llm_args.scheduler_config.capacity_scheduler_policy = (
            CapacitySchedulerPolicy.MAX_UTILIZATION
        )
        config = ModelEngine._decoder_runner_config(engine)
        self.assertEqual(config.free_gpu_memory_fraction, 0.75)
        self.assertEqual(config.capacity_scheduler_policy, CapacitySchedulerPolicy.MAX_UTILIZATION)

    def test_final_admit_limit_raises_when_zero_requests_fit(self) -> None:
        kv = _FakeKV(is_estimating=False, max_requests=0, oom_mode="none")
        cfg = _make_config()
        runner = _make_runner(cfg.cuda_graph_batch_sizes)
        with self.assertRaisesRegex(ValueError, "does not fit in the KV cache"):
            admit_limit.apply_admit_limit(cfg, runner, _make_rm(kv), None, _mapping())

    def test_decoder_warmup_scheduled_applies_admit_limit_before_capture(self) -> None:
        @contextlib.contextmanager
        def _phase(*args, **kwargs):
            yield

        captured_sizes: list[list[int]] = []

        def _make_warmup(cfg):
            runner = _make_runner(cfg.cuda_graph_batch_sizes)
            graphs = NS(
                cuda_graph_runner=runner,
                reset_padding_dummies=lambda: None,
                preallocate_padding_dummies=lambda rm: None,
                skip_capture_warmup_requested=False,
                warmup_and_capture=lambda rm, *, allow_single_pass, warm_up_before_capture: (
                    captured_sizes.append(list(cfg.cuda_graph_batch_sizes))
                ),
            )
            warmup = DecoderWarmup(
                config=cfg,
                mapping=NS(
                    rank=0,
                    cp_size=1,
                    cp_config={},
                    tp_size=1,
                    pp_size=1,
                    dwdp_enabled=False,
                    has_cp_helix=lambda: False,
                    has_pp=lambda: False,
                ),
                dist=None,
                model=NS(),
                sparse_attention_config=None,
                warmup_timer=NS(phase=_phase),
                metrics={},
                agreement=NS(agree_flag=lambda flag: False),
                metadata=NS(attn_metadata=None),
                dummy_requests=NS(),
                graphs=graphs,
                inputs=NS(guided_decoder=None, _dspark_confidence_enabled=False),
                forward_warmup=lambda *a, **kw: None,
                torch_compile_bypass=lambda: contextlib.nullcontext(),
                context_warmups_supported=False,
                eager_workspace_reclaimable=False,
            )
            warmup._config.enable_autotuner = False
            warmup._config.is_disagg = False
            warmup._config.max_batch_size = 256
            warmup._config.max_num_tokens = 4096
            warmup._prewarm_engram_kernels = lambda kv: None
            warmup._prewarm_csa2_sparse_indexer = lambda kv: None
            warmup._prewarm_minimax_m3_msa_indexer = lambda kv: None
            warmup._prewarm_fmha_libraries = lambda kv: None
            warmup._prewarm_cute_dsl_indexer_q = lambda: None
            warmup._prewarm_throwaway_topk = lambda kv: None
            warmup._prewarm_model_decode_kernels = lambda kv: None
            warmup._prewarm_prims_ts_sparse_mla = lambda rm, kv: None
            warmup._prewarm_lowm_mma_row_buckets = lambda: None
            warmup._prewarm_fp8_low_m_gemms = lambda: None
            warmup._prims_ts_dense_mla_warmup = NS(run=lambda *a, **kw: None)
            warmup._ensure_dsa_attn_metadata_for_warmup = lambda rm: None
            warmup._warmup_dg_paged_mqa_logits_metadata = lambda: None
            warmup._warmup_cute_dsl_radix_topk = lambda: None
            return warmup

        # 1. Default-disabled reaches cuda_graph_capture without error and leaves sizes untouched.
        cfg_off = _make_config(expected_isl=None, expected_osl=None)
        kv_off = _FakeKV(is_estimating=True)
        kv_off.keeps_recurrent_state = False
        with (
            patch(
                "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.warmup.warmup_sampling_module"
            ),
            patch("tensorrt_llm._torch.pyexecutor.engine.runners.decoder.warmup.AutoTuner.get"),
            patch("tensorrt_llm._torch.pyexecutor.engine.runners.decoder.warmup.log_mem_snapshot"),
        ):
            _make_warmup(cfg_off)._warmup_scheduled(_make_rm(kv_off), kv_off)
        self.assertEqual(captured_sizes, [LADDER])

        # 2. Enabled: estimation prunes to 128, then final warmup prunes further to 64.
        captured_sizes.clear()
        cfg_on = _make_config(free_gpu_memory_fraction=1.0)
        warmup_on = _make_warmup(cfg_on)
        est_kv = _FakeKV(is_estimating=True, allocated_bytes=2 << 30, bytes_per_token=1 << 20)
        est_kv.keeps_recurrent_state = False
        final_kv = _FakeKV(is_estimating=False, max_requests=45)
        final_kv.keeps_recurrent_state = False
        with (
            patch(
                "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.warmup.warmup_sampling_module"
            ),
            patch("tensorrt_llm._torch.pyexecutor.engine.runners.decoder.warmup.AutoTuner.get"),
            patch("tensorrt_llm._torch.pyexecutor.engine.runners.decoder.warmup.log_mem_snapshot"),
            patch("torch.cuda.empty_cache"),
            patch("torch.cuda.mem_get_info", return_value=(98 << 30, 180 << 30)),
        ):
            warmup_on._warmup_scheduled(_make_rm(est_kv), est_kv)
            warmup_on._warmup_scheduled(_make_rm(final_kv), final_kv)
        self.assertEqual(
            captured_sizes,
            [
                [1, 2, 4, 8, 16, 32, 64, 128],
                [1, 2, 4, 8, 16, 32, 64],
            ],
        )

    def test_final_v1_probe_stops_before_partial_block_overflow(self) -> None:
        # 1024-token trials with 64-token blocks need 16 blocks each.
        for total_blocks, reuse, prefix_hit in (
            (64, False, False),
            (65, False, False),
            (65, True, False),
            (65, True, True),
        ):
            with self.subTest(total_blocks=total_blocks, reuse=reuse, prefix_hit=prefix_hit):
                free = [total_blocks]

                class _PartialBlockV1KV:
                    is_estimating_kv_cache = False
                    tokens_per_block = 64
                    enable_block_reuse = reuse
                    num_extra_kv_tokens = 0
                    max_seq_len = 4096

                    def get_num_free_blocks(self):
                        return free[0]

                    def add_dummy_requests(self, request_ids, token_nums, **kwargs):
                        if free[0] < 1:
                            return None
                        need = (token_nums[0] + 63) // 64
                        if prefix_hit and request_ids[0] == 4:
                            need = 1
                        if free[0] < need:
                            raise RuntimeError("No free block found. This shouldn't happen!")
                        free[0] -= need
                        return [(request_ids[0], need)]

                    def free_resources(self, req):
                        free[0] += req[1]

                cfg = _make_config(
                    expected_isl=512,
                    expected_osl=512,
                    enable_padding=False,
                    sizes=[1, 2, 4, 5, 8],
                )
                runner = _make_runner(cfg.cuda_graph_batch_sizes)
                admit_limit.apply_admit_limit(
                    cfg, runner, _make_rm(_PartialBlockV1KV()), None, _mapping()
                )
                self.assertEqual(cfg.cuda_graph_batch_sizes, [1, 2, 4, 5] if prefix_hit else [1, 2, 4])
                self.assertEqual(free[0], total_blocks)


if __name__ == "__main__":
    unittest.main()

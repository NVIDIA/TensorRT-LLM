# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the ReactGraph estimation-time NVML power probe and its interaction with the KV cache admit limit."""

from __future__ import annotations

import contextlib
import threading
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
from pydantic import ValidationError

from tensorrt_llm._torch.distributed.communicator import ReduceOp
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder import admit_limit, power_probe
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.warmup import DecoderWarmup
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
from tensorrt_llm.llmapi.llm_args import (
    CapacitySchedulerPolicy,
    DecodeCudaGraphConfig,
    EncodeCudaGraphConfig,
)
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    AttentionLayerConfig,
    BufferConfig,
    SsmLayerConfig,
)

pytestmark = pytest.mark.cpu_only

LADDER = [1, 2, 4, 8, 16, 32, 64, 128, 256]


class _FakeKV(KVCacheManagerV2):
    num_locality_domains = 1

    def __init__(
        self,
        *,
        is_estimating: bool = True,
        free_blocks: int = 1024,
        tokens_per_block: int = 64,
        allocated_bytes: int = 2 << 30,
        bytes_per_token: int = 1 << 20,
        max_requests: int = 128,
    ) -> None:
        self.is_estimating_kv_cache = is_estimating
        self._free_blocks = free_blocks
        self.tokens_per_block = tokens_per_block
        self._allocated_bytes = allocated_bytes
        self._bytes_per_token = bytes_per_token
        self._max_requests = max_requests
        self.enable_block_reuse = False
        self.active: list[int] = []
        # One full-attention pool whose free pages are ``free_blocks``, so the storage-statistics
        # capacity path gives free_blocks // batch_size blocks per request.
        self.max_seq_len = 0
        self._layer_ids_by_group = ((0,),)
        buf = BufferConfig(role="key", size=1024)
        self.kv_cache_manager_py_config = NS(
            layers=[AttentionLayerConfig(layer_id=0, buffers=[buf])], max_util_for_resume=1.0
        )
        self.index_mapper = NS(num_free_slots=lambda: 1 << 20)
        self.impl = NS(get_life_cycle_pool_group_indices=lambda _level: [0])

    def _get_storage_statistics(self, _level):
        return [NS(total=self._free_blocks, available=self._free_blocks)]

    def get_num_free_blocks(self) -> int:
        return self._free_blocks

    def get_kv_cache_stats(self):
        return NS(allocated_bytes=self._allocated_bytes)

    def get_cache_bytes_per_token(self) -> int:
        return self._bytes_per_token

    def add_dummy_requests(self, *, request_ids, token_nums, **kwargs):
        if len(self.active) + len(request_ids) > self._max_requests:
            return None
        self.active.extend(request_ids)
        return list(request_ids)

    def free_resources(self, req) -> None:
        self.active.remove(req)


class _FakeGraphs:
    def __init__(
        self, sizes: list[int], *, enabled: bool = True, warmup_only: bool = False
    ) -> None:
        self.cuda_graph_runner = NS(
            enabled=enabled,
            is_warmup_only=warmup_only,
            supported_batch_sizes=sizes,
            max_supported_batch_size=sizes[-1],
        )
        self.forward_sizes: list[int] = []

    @contextlib.contextmanager
    def no_cuda_graph(self):
        prev = self.cuda_graph_runner.enabled
        self.cuda_graph_runner.enabled = False
        try:
            yield
        finally:
            self.cuda_graph_runner.enabled = prev

    def _prepare_capture_batch(self, batch, resource_manager, **kwargs) -> None:
        pass

    def forward_discarded_warmup(self, batch, resource_manager, **kwargs) -> None:
        assert not self.cuda_graph_runner.enabled
        self.forward_sizes.append(batch["size"])


class _FakeDummyRequests:
    def __init__(self) -> None:
        self.active: list[dict] = []

    def create_uniform_decode_warmup_request(self, resource_manager, size, draft_len, ctx):
        req = {"size": size, "draft_len": draft_len, "ctx": ctx}
        self.active.append(req)
        return req

    def uniform_decode_token_num(self, resource_manager, token_num):
        return token_num

    @contextlib.contextmanager
    def release_batch_context(self, req, resource_manager):
        try:
            yield req
        finally:
            if req in self.active:
                self.active.remove(req)


class _FakeNvml:
    """Deterministic fake NVML returning power_w as a function of the last probed batch size."""

    def __init__(
        self,
        graphs: _FakeGraphs,
        power_fn,
        clock,
        *,
        limit_w: float = 500.0,
        violation_fn=None,
        util_fn=None,
        util_samples_fn=None,
    ) -> None:
        self._graphs = graphs
        self._power_fn = power_fn
        self._clock = clock
        self._limit_w = limit_w
        self._violation_fn = violation_fn
        self._util_fn = util_fn or (lambda size: 1.0)
        self._util_samples_fn = util_samples_fn
        self.use_instant = False
        self._energy = 0.0
        self._last_t = clock()
        self._calls = 0
        self.closed = False

    def power_limit_w(self) -> float:
        return self._limit_w

    def energy_j(self) -> float:
        size = self._graphs.forward_sizes[-1] if self._graphs.forward_sizes else 1
        now = self._clock()
        self._energy += self._power_fn(size) * max(0.0, now - self._last_t)
        self._last_t = now
        self._calls += 1
        return self._energy

    def violation_snapshot(self) -> dict[str, int | None]:
        size = self._graphs.forward_sizes[-1] if self._graphs.forward_sizes else 1
        snapshot = {
            "power_violation_ns": 0,
            "thermal_violation_ns": 0,
            "low_util_violation_ns": 0,
            "clocks_event_reasons": 0,
            "gpu_util_pct": round(self._util_fn(size) * 100),
        }
        if self._violation_fn is not None:
            snapshot.update(self._violation_fn(size, self._calls))
        return snapshot

    def util_samples(self, since_us: int) -> list[tuple[int, float]] | None:
        if self._util_samples_fn is None:
            return None
        size = self._graphs.forward_sizes[-1] if self._graphs.forward_sizes else 1
        return self._util_samples_fn(size, since_us)

    def close(self) -> None:
        self.closed = True


def _make_config(
    *,
    power_probe_enabled: bool = True,
    expected_isl: int | None = 512,
    expected_osl: int | None = 512,
    batch_sizes: list[int] | None = None,
    sizes: list[int] | None = None,
    cutoff: float = 0.95,
    window_s: float = 0.01,
    free_gpu_memory_fraction: float = 1.0,
):
    cg_kwargs: dict = {
        "max_batch_size": 256,
        "enable_padding": True,
        "expected_isl": expected_isl,
        "expected_osl": expected_osl,
        "power_probe": power_probe_enabled,
        "power_probe_cutoff": cutoff,
        "power_probe_window_seconds": window_s,
    }
    if batch_sizes is not None:
        cg_kwargs["batch_sizes"] = batch_sizes
        cg_kwargs["max_batch_size"] = max(batch_sizes)
    return NS(
        cuda_graph_config=DecodeCudaGraphConfig(**cg_kwargs),
        cuda_graph_batch_sizes=list(LADDER if sizes is None else sizes),
        spec_config=None,
        max_draft_len=0,
        max_total_draft_tokens=0,
        max_seq_len=4096,
        max_beam_width=1,
        use_mrope=False,
        free_gpu_memory_fraction=free_gpu_memory_fraction,
        capacity_scheduler_policy=CapacitySchedulerPolicy.GUARANTEED_NO_EVICT,
    )


def _make_rm(kv):
    return NS(
        get_resource_manager=lambda key: kv if key == ResourceManagerType.KV_CACHE_MANAGER else None
    )


def _mapping(
    *,
    rank: int = 0,
    moe_ep_size: int = 1,
    dwdp_enabled: bool = False,
    has_cp_helix: bool = False,
):
    return NS(
        rank=rank,
        moe_ep_size=moe_ep_size,
        dwdp_enabled=dwdp_enabled,
        has_cp_helix=lambda: has_cp_helix,
    )


def _make_decoder_warmup(cfg, graphs: _FakeGraphs, dummy_requests: _FakeDummyRequests):
    @contextlib.contextmanager
    def _phase(*args, **kwargs):
        yield

    warmup = DecoderWarmup(
        config=cfg,
        mapping=NS(
            rank=0,
            moe_ep_size=1,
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
        dummy_requests=dummy_requests,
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


class _CoalescedV2Stub(KVCacheManagerV2):
    """Minimal KVCacheManagerV2 surface for the storage-statistics capacity path."""

    def __init__(
        self,
        *,
        total_slots: int,
        available_slots: int,
        tokens_per_block: int = 32,
        layers: list | None = None,
        layer_groups: tuple[tuple[int, ...], ...] | None = None,
        pool_indices: list[int] | None = None,
        max_util_for_resume: float = 0.95,
        reserves_disagg: bool = False,
        num_locality_domains: int = 1,
        free_mapper_slots: int = 4096,
        inflated_free_blocks: int = 100_000,
    ) -> None:
        if layers is None:
            buf = BufferConfig(role="key", size=1024)
            layers = [AttentionLayerConfig(layer_id=i, buffers=[buf]) for i in range(64)]
        if layer_groups is None:
            layer_groups = (tuple(range(len(layers))),)
        if pool_indices is None:
            pool_indices = [0] * len(layer_groups)
        self.tokens_per_block = tokens_per_block
        self.num_extra_kv_tokens = 0
        self.max_seq_len = 0
        self._reserves_disagg_completion = reserves_disagg
        self._layer_ids_by_group = layer_groups
        self.kv_cache_manager_py_config = NS(
            layers=layers, max_util_for_resume=max_util_for_resume
        )
        self.index_mapper = NS(num_free_slots=lambda: free_mapper_slots)
        self.impl = NS(
            get_life_cycle_pool_group_indices=lambda _level: list(pool_indices),
            num_locality_domains=num_locality_domains,
        )
        self._stats = [NS(total=total_slots, available=available_slots)]
        self._inflated_free_blocks = inflated_free_blocks

    def _get_storage_statistics(self, _level):
        return self._stats

    def get_num_free_blocks(self) -> int:
        return self._inflated_free_blocks


class TestReactGraphPowerProbe(unittest.TestCase):
    def setUp(self) -> None:
        # The fake clocks advance per call, not per forward pass, so time-based conditioning
        # would never converge; tests that cover conditioning patch these back.
        conditioning = patch.multiple(power_probe, _PREWARM_S=0.0, _HEATUP_S=0.0)
        conditioning.start()
        self.addCleanup(conditioning.stop)

    def test_config_defaults_and_disabled_noop(self) -> None:
        cfg = DecodeCudaGraphConfig()
        self.assertFalse(cfg.power_probe)
        self.assertEqual(cfg.power_probe_cutoff, 0.95)
        self.assertEqual(cfg.power_probe_window_seconds, 1.0)
        self.assertFalse(power_probe._power_probe_enabled(cfg))
        self.assertFalse(
            power_probe._power_probe_enabled(
                DecodeCudaGraphConfig(expected_isl=2048, expected_osl=512)
            )
        )
        self.assertTrue(power_probe._power_probe_enabled(DecodeCudaGraphConfig(power_probe=True)))
        self.assertTrue(
            power_probe._power_probe_enabled(DecodeCudaGraphConfig(power_probe_cutoff=0.9))
        )
        self.assertTrue(
            power_probe._power_probe_enabled(DecodeCudaGraphConfig(power_probe_window_seconds=2.0))
        )
        self.assertFalse(
            power_probe._power_probe_enabled(
                DecodeCudaGraphConfig(power_probe=False, power_probe_cutoff=0.9)
            )
        )

        runner_cfg = _make_config(power_probe_enabled=False)
        runner_cfg.cuda_graph_config = DecodeCudaGraphConfig(max_batch_size=256)
        graphs = _FakeGraphs(runner_cfg.cuda_graph_batch_sizes)
        resolved = power_probe.apply_power_probe(
            runner_cfg, graphs, _FakeDummyRequests(), _make_rm(_FakeKV()), None, _mapping()
        )
        self.assertFalse(resolved)
        self.assertEqual(runner_cfg.cuda_graph_batch_sizes, LADDER)

    def test_config_bounds(self) -> None:
        for kwargs in (
            {"power_probe_cutoff": 0.0},
            {"power_probe_cutoff": 1.01},
            {"power_probe_window_seconds": 0.0},
            {"power_probe_window_seconds": 61.0},
            {"power_probe_window_seconds": float("inf")},
            {"power_probe_window_seconds": float("nan")},
            {"expected_isl": 0},
            {"expected_osl": 0},
            {"expected_shared_prefix_tokens": -1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValidationError):
                DecodeCudaGraphConfig(**kwargs)
        cfg = DecodeCudaGraphConfig(power_probe_cutoff=1.0, expected_shared_prefix_tokens=0)
        self.assertEqual(cfg.power_probe_cutoff, 1.0)
        self.assertEqual(cfg.expected_shared_prefix_tokens, 0)
        self.assertEqual(cfg.power_probe_window_seconds, 1.0)
        self.assertEqual(
            DecodeCudaGraphConfig(power_probe_window_seconds=60.0).power_probe_window_seconds,
            60.0,
        )

    def test_encode_cuda_graph_config_without_reactgraph_is_noop(self) -> None:
        cfg = _make_config()
        cfg.cuda_graph_config = EncodeCudaGraphConfig()
        graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
        resolved = power_probe.apply_power_probe(
            cfg, graphs, _FakeDummyRequests(), _make_rm(_FakeKV()), None, _mapping()
        )
        self.assertFalse(resolved)
        self.assertEqual(cfg.cuda_graph_batch_sizes, LADDER)
        self.assertEqual(graphs.forward_sizes, [])

    def test_power_probe_false_and_user_batch_sizes_and_already_resolved_are_noops(self) -> None:
        class _NoCollectiveDist:
            world_size = 2

            def allreduce(self, val, op=None):
                raise AssertionError("a no-op configuration must not run a collective")

        for kwargs, already in (
            ({"power_probe_enabled": False}, False),
            ({"batch_sizes": [1, 4, 16], "sizes": [1, 4, 16]}, False),
            ({}, True),
        ):
            with self.subTest(kwargs=kwargs, already=already):
                cfg = _make_config(**kwargs)
                orig = list(cfg.cuda_graph_batch_sizes)
                graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
                with (
                    patch.object(power_probe, "_RankNvml") as rank_nvml,
                    patch("torch.cuda.current_device") as current_device,
                ):
                    resolved = power_probe.apply_power_probe(
                        cfg,
                        graphs,
                        _FakeDummyRequests(),
                        _make_rm(_FakeKV()),
                        _NoCollectiveDist(),
                        _mapping(),
                        already_resolved=already,
                    )
                self.assertEqual(resolved, already)
                self.assertEqual(cfg.cuda_graph_batch_sizes, orig)
                self.assertEqual(graphs.forward_sizes, [])
                rank_nvml.assert_not_called()
                current_device.assert_not_called()

    def test_nvml_unavailable_gracefully_skips(self) -> None:
        cfg = _make_config()
        graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
        with (
            patch.object(
                power_probe, "_RankNvml", side_effect=RuntimeError("no pynvml")
            ) as rank_nvml,
            patch("torch.cuda.current_device", return_value=0),
        ):
            resolved = power_probe.apply_power_probe(
                cfg, graphs, _FakeDummyRequests(), _make_rm(_FakeKV()), None, _mapping()
            )
        rank_nvml.assert_called_once_with(0)
        self.assertFalse(resolved)
        self.assertEqual(cfg.cuda_graph_batch_sizes, LADDER)

    def test_peer_nvml_init_failure_closes_local_nvml_before_measuring(self) -> None:
        class _PeerInitFailDist:
            world_size = 2

            def __init__(self) -> None:
                self.calls = 0

            def allreduce(self, val, op=None):
                self.calls += 1
                # Calls 1–2: recurrent-state and feasible_top (pass); call 3: NVML init (peer fails).
                return val if self.calls <= 2 else 0.0

        cfg = _make_config()
        graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
        fake_nvml = _FakeNvml(graphs, lambda size: 495.0, lambda: 0.0)
        with (
            patch.object(power_probe, "_RankNvml", return_value=fake_nvml),
            patch("torch.cuda.current_device", return_value=0),
        ):
            resolved = power_probe.apply_power_probe(
                cfg,
                graphs,
                _FakeDummyRequests(),
                _make_rm(_FakeKV()),
                _PeerInitFailDist(),
                _mapping(),
            )
        self.assertFalse(resolved)
        self.assertTrue(fake_nvml.closed)
        self.assertEqual(graphs.forward_sizes, [])
        self.assertEqual(cfg.cuda_graph_batch_sizes, LADDER)

    def test_recurrent_state_cache_skips_probe_before_allocating(self) -> None:
        class _PeerRecurrentDist:
            world_size = 2

            def __init__(self) -> None:
                self.ops: list[tuple[object, object]] = []

            def allreduce(self, val, op=None):
                self.ops.append((op, val))
                return 0.0

        for name, keeps_recurrent_state, dist in (
            ("local", True, None),
            ("peer", False, _PeerRecurrentDist()),
        ):
            with self.subTest(name=name):
                cfg = _make_config()
                kv = _FakeKV()
                kv.keeps_recurrent_state = keeps_recurrent_state
                graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
                dummies = _FakeDummyRequests()
                create = Mock(wraps=dummies.create_uniform_decode_warmup_request)
                dummies.create_uniform_decode_warmup_request = create
                with (
                    patch.object(power_probe, "_RankNvml") as rank_nvml,
                    patch.object(power_probe, "_feasible_top") as feasible_top,
                ):
                    resolved = power_probe.apply_power_probe(
                        cfg, graphs, dummies, _make_rm(kv), dist, _mapping()
                    )
                self.assertFalse(resolved)
                feasible_top.assert_not_called()
                create.assert_not_called()
                rank_nvml.assert_not_called()
                self.assertEqual(graphs.forward_sizes, [])
                self.assertEqual(cfg.cuda_graph_batch_sizes, LADDER)
                if dist is not None:
                    self.assertEqual(dist.ops, [(ReduceOp.MIN, 1.0)])

    def test_estimation_power_probe_prunes_saturated_sizes_before_capture(self) -> None:
        cfg = _make_config()
        graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
        dummies = _FakeDummyRequests()
        t = [0.0]

        def _fake_monotonic() -> float:
            t[0] += 0.01
            return t[0]

        # Saturated (>= 0.95 * 500 = 475W) starting at batch size 64.
        fake_nvml = _FakeNvml(graphs, lambda size: 495.0 if size >= 64 else 350.0, lambda: t[0])

        with (
            patch.object(power_probe, "_RankNvml", return_value=fake_nvml),
            patch("torch.cuda.current_device", return_value=0),
            patch("torch.cuda.synchronize"),
            patch.object(power_probe.time, "monotonic", side_effect=_fake_monotonic),
        ):
            resolved = power_probe.apply_power_probe(
                cfg, graphs, dummies, _make_rm(_FakeKV(is_estimating=True)), None, _mapping()
            )
        self.assertTrue(resolved)
        self.assertTrue(fake_nvml.closed)
        self.assertEqual(dummies.active, [])
        self.assertEqual(cfg.cuda_graph_batch_sizes, [1, 2, 4, 8, 16, 32])
        self.assertEqual(graphs.cuda_graph_runner.max_supported_batch_size, 32)

    def test_combined_pr1_admit_limit_and_pr2_power_probe_estimation_then_final(self) -> None:
        # Estimation: admit limit cuts [1..256] -> [1..128], then power probe cuts -> [1..32].
        # Final warmup: admit limit sees exact 12 requests -> cuts [1..32] -> [1..16],
        # and power probe is already resolved so it performs zero forward passes.
        cfg = _make_config(expected_isl=1024, expected_osl=512, free_gpu_memory_fraction=1.0)
        graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
        dummies = _FakeDummyRequests()
        est_kv = _FakeKV(is_estimating=True, allocated_bytes=2 << 30, bytes_per_token=1 << 20)
        t = [0.0]

        def _fake_monotonic() -> float:
            t[0] += 0.01
            return t[0]

        fake_nvml = _FakeNvml(graphs, lambda size: 495.0 if size >= 64 else 320.0, lambda: t[0])

        with (
            patch("torch.cuda.empty_cache"),
            patch("torch.cuda.mem_get_info", return_value=(98 << 30, 180 << 30)),
            patch.object(power_probe, "_RankNvml", return_value=fake_nvml),
            patch("torch.cuda.current_device", return_value=0),
            patch("torch.cuda.synchronize"),
            patch.object(power_probe.time, "monotonic", side_effect=_fake_monotonic),
        ):
            admit_limit.apply_admit_limit(
                cfg, graphs.cuda_graph_runner, _make_rm(est_kv), None, _mapping()
            )
            self.assertEqual(cfg.cuda_graph_batch_sizes[-1], 128)
            resolved = power_probe.apply_power_probe(
                cfg, graphs, dummies, _make_rm(est_kv), None, _mapping(), already_resolved=False
            )
        self.assertTrue(resolved)
        self.assertEqual(cfg.cuda_graph_batch_sizes, [1, 2, 4, 8, 16, 32])

        # Final warmup: admit limit allows 12 requests (next step >= 12 is 16), power probe skips.
        final_kv = _FakeKV(is_estimating=False, max_requests=12)
        prev_forwards = len(graphs.forward_sizes)
        admit_limit.apply_admit_limit(
            cfg, graphs.cuda_graph_runner, _make_rm(final_kv), None, _mapping()
        )
        resolved_final = power_probe.apply_power_probe(
            cfg, graphs, dummies, _make_rm(final_kv), None, _mapping(), already_resolved=resolved
        )
        self.assertTrue(resolved_final)
        self.assertEqual(len(graphs.forward_sizes), prev_forwards)
        self.assertEqual(cfg.cuda_graph_batch_sizes, [1, 2, 4, 8, 16])

    def test_decoder_warmup_scheduled_runs_power_probe_before_capture(self) -> None:
        cfg = _make_config(expected_isl=1024)
        graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
        captured: list[list[int]] = []
        graphs.reset_padding_dummies = lambda: None
        graphs.preallocate_padding_dummies = lambda rm: None
        graphs.skip_capture_warmup_requested = False
        graphs.warmup_and_capture = lambda rm, *, allow_single_pass, warm_up_before_capture: (
            self.assertTrue(graphs.cuda_graph_runner.enabled),
            captured.append(list(cfg.cuda_graph_batch_sizes)),
        )
        dummies = _FakeDummyRequests()
        warmup = _make_decoder_warmup(cfg, graphs, dummies)
        est_kv = _FakeKV(is_estimating=True)
        est_kv.keeps_recurrent_state = False
        t = [0.0]

        def _fake_monotonic() -> float:
            t[0] += 0.01
            return t[0]

        fake_nvml = _FakeNvml(graphs, lambda size: 495.0 if size >= 64 else 320.0, lambda: t[0])
        warmup_mod = "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.warmup"
        with (
            patch(f"{warmup_mod}.warmup_sampling_module"),
            patch(f"{warmup_mod}.AutoTuner.get"),
            patch(f"{warmup_mod}.log_mem_snapshot"),
            patch("torch.cuda.empty_cache"),
            patch("torch.cuda.mem_get_info", return_value=(98 << 30, 180 << 30)),
            patch.object(power_probe, "_RankNvml", return_value=fake_nvml),
            patch("torch.cuda.current_device", return_value=0),
            patch("torch.cuda.synchronize"),
            patch.object(power_probe.time, "monotonic", side_effect=_fake_monotonic),
        ):
            warmup._warmup_scheduled(_make_rm(est_kv), est_kv)
            estimation_forwards = list(graphs.forward_sizes)
            final_kv = _FakeKV(is_estimating=False)
            final_kv.keeps_recurrent_state = False
            warmup._warmup_scheduled(_make_rm(final_kv), final_kv)
        self.assertFalse(graphs.cuda_graph_runner.is_warmup_only)
        self.assertTrue(graphs.cuda_graph_runner.enabled)
        self.assertTrue(warmup._power_probe_resolved)
        self.assertNotEqual(estimation_forwards, [])
        self.assertEqual(max(estimation_forwards), 128)
        self.assertEqual(graphs.forward_sizes, estimation_forwards)
        self.assertEqual(dummies.active, [])
        self.assertEqual(captured, [[1, 2, 4, 8, 16, 32], [1, 2, 4, 8, 16, 32]])

    def test_decoder_warmup_scheduled_reprobes_unresolved_estimation(self) -> None:
        cfg = _make_config(expected_isl=1024)
        graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
        captured: list[tuple[list[int], bool]] = []
        graphs.reset_padding_dummies = lambda: None
        graphs.preallocate_padding_dummies = lambda rm: None
        graphs.skip_capture_warmup_requested = False
        graphs.warmup_and_capture = lambda rm, *, allow_single_pass, warm_up_before_capture: (
            captured.append((list(cfg.cuda_graph_batch_sizes), warmup._power_probe_resolved))
        )
        dummies = _FakeDummyRequests()
        warmup = _make_decoder_warmup(cfg, graphs, dummies)
        # Only 40 free blocks -> fits up to batch 32, NOT 64..256.
        est_kv = _FakeKV(is_estimating=True, free_blocks=40, tokens_per_block=64)
        est_kv.keeps_recurrent_state = False
        t = [0.0]

        def _fake_monotonic() -> float:
            t[0] += 0.01
            return t[0]

        fake_nvml = _FakeNvml(
            graphs,
            lambda size: 495.0 if size >= 64 else 300.0,
            lambda: t[0],
            util_fn=lambda size: 1.0 if size >= 64 else 0.5,
        )
        warmup_mod = "tensorrt_llm._torch.pyexecutor.engine.runners.decoder.warmup"
        with (
            patch(f"{warmup_mod}.warmup_sampling_module"),
            patch(f"{warmup_mod}.AutoTuner.get"),
            patch(f"{warmup_mod}.log_mem_snapshot"),
            patch("torch.cuda.empty_cache"),
            patch("torch.cuda.mem_get_info", return_value=(98 << 30, 180 << 30)),
            patch.object(power_probe, "_RankNvml", return_value=fake_nvml),
            patch("torch.cuda.current_device", return_value=0),
            patch("torch.cuda.synchronize"),
            patch.object(power_probe.time, "monotonic", side_effect=_fake_monotonic),
        ):
            warmup._warmup_scheduled(_make_rm(est_kv), est_kv)
            self.assertLessEqual(max(graphs.forward_sizes), 32)
            final_kv = _FakeKV(is_estimating=False)
            final_kv.keeps_recurrent_state = False
            warmup._warmup_scheduled(_make_rm(final_kv), final_kv)
        self.assertGreater(max(graphs.forward_sizes), 32)
        self.assertTrue(warmup._power_probe_resolved)
        self.assertEqual(dummies.active, [])
        self.assertEqual(
            captured,
            [
                ([1, 2, 4, 8, 16, 32, 64, 128], False),
                ([1, 2, 4, 8, 16, 32], True),
            ],
        )

    def test_estimation_defers_to_final_when_temp_kv_only_fits_cold_subset(self) -> None:
        cfg = _make_config()
        graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
        # Only 40 free blocks -> fits up to batch 32, NOT 64..256.
        est_kv = _FakeKV(is_estimating=True, free_blocks=40, tokens_per_block=64)
        t = [0.0]

        def _fake_monotonic() -> float:
            t[0] += 0.01
            return t[0]

        fake_nvml = _FakeNvml(
            graphs,
            lambda size: 495.0 if size >= 128 else 300.0,
            lambda: t[0],
            util_fn=lambda size: 1.0 if size >= 128 else 0.5,
        )

        with (
            patch.object(power_probe, "_RankNvml", return_value=fake_nvml),
            patch("torch.cuda.current_device", return_value=0),
            patch("torch.cuda.synchronize"),
            patch.object(power_probe.time, "monotonic", side_effect=_fake_monotonic),
        ):
            resolved = power_probe.apply_power_probe(
                cfg, graphs, _FakeDummyRequests(), _make_rm(est_kv), None, _mapping()
            )
        self.assertFalse(resolved)
        self.assertEqual(cfg.cuda_graph_batch_sizes, LADDER)
        self.assertIn(32, graphs.forward_sizes)
        self.assertLessEqual(max(graphs.forward_sizes), 32)

    def test_estimation_defers_when_top_measured_at_shortened_context(self) -> None:
        cfg = _make_config()

        class _CtxLimitedDummies(_FakeDummyRequests):
            def __init__(self, top_max_ctx: int | None) -> None:
                super().__init__()
                self.top_max_ctx = top_max_ctx
                self.created: list[tuple[int, int]] = []

            def create_uniform_decode_warmup_request(self, resource_manager, size, draft_len, ctx):
                if self.top_max_ctx is not None and size == LADDER[-1] and ctx > self.top_max_ctx:
                    return None
                self.created.append((size, ctx))
                return super().create_uniform_decode_warmup_request(
                    resource_manager, size, draft_len, ctx
                )

        def _run(dummies: _CtxLimitedDummies, kv: _FakeKV) -> bool:
            graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
            t = [0.0]

            def _fake_monotonic() -> float:
                t[0] += 0.01
                return t[0]

            fake_nvml = _FakeNvml(graphs, lambda size: 300.0, lambda: t[0], util_fn=lambda s: 0.5)
            with (
                patch.object(power_probe, "_RankNvml", return_value=fake_nvml),
                patch("torch.cuda.current_device", return_value=0),
                patch("torch.cuda.synchronize"),
                patch.object(power_probe.time, "monotonic", side_effect=_fake_monotonic),
            ):
                return power_probe.apply_power_probe(
                    cfg, graphs, dummies, _make_rm(kv), None, _mapping()
                )

        # The ceiling and the search each measure the top candidate.
        est_dummies = _CtxLimitedDummies(top_max_ctx=192)
        self.assertFalse(_run(est_dummies, _FakeKV(is_estimating=True, free_blocks=4096)))
        self.assertEqual(est_dummies.created, [(256, 192), (256, 192)])
        self.assertEqual(cfg.cuda_graph_batch_sizes, LADDER)

        final_dummies = _CtxLimitedDummies(top_max_ctx=None)
        self.assertTrue(_run(final_dummies, _FakeKV(is_estimating=False, free_blocks=4096)))
        self.assertEqual(final_dummies.created, [(256, 768), (256, 768)])
        self.assertEqual(cfg.cuda_graph_batch_sizes, LADDER)

    def test_estimation_defers_when_factory_clamps_context(self) -> None:
        cfg = _make_config()

        class _ClampingDummies(_FakeDummyRequests):
            def __init__(self, max_ctx: int) -> None:
                super().__init__()
                self.max_ctx = max_ctx

            def uniform_decode_token_num(self, resource_manager, token_num):
                return min(token_num, self.max_ctx)

        def _run(dummies: _ClampingDummies, kv: _FakeKV) -> bool:
            graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
            t = [0.0]

            def _fake_monotonic() -> float:
                t[0] += 0.01
                return t[0]

            fake_nvml = _FakeNvml(graphs, lambda size: 300.0, lambda: t[0], util_fn=lambda s: 0.5)
            with (
                patch.object(power_probe, "_RankNvml", return_value=fake_nvml),
                patch("torch.cuda.current_device", return_value=0),
                patch("torch.cuda.synchronize"),
                patch.object(power_probe.time, "monotonic", side_effect=_fake_monotonic),
            ):
                return power_probe.apply_power_probe(
                    cfg, graphs, dummies, _make_rm(kv), None, _mapping()
                )

        self.assertFalse(
            _run(_ClampingDummies(max_ctx=255), _FakeKV(is_estimating=True, free_blocks=4096))
        )
        self.assertEqual(cfg.cuda_graph_batch_sizes, LADDER)
        self.assertTrue(
            _run(_ClampingDummies(max_ctx=4095), _FakeKV(is_estimating=False, free_blocks=4096))
        )
        self.assertEqual(cfg.cuda_graph_batch_sizes, LADDER)

    def test_every_candidate_hot_is_unresolved(self) -> None:
        for is_estimating in (True, False):
            with self.subTest(is_estimating=is_estimating):
                cfg = _make_config()
                graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
                dummies = _FakeDummyRequests()
                t = [0.0]

                def _fake_monotonic() -> float:
                    t[0] += 0.01
                    return t[0]

                fake_nvml = _FakeNvml(graphs, lambda size: 490.0, lambda: t[0])
                with (
                    patch.object(power_probe, "_RankNvml", return_value=fake_nvml),
                    patch("torch.cuda.current_device", return_value=0),
                    patch("torch.cuda.synchronize"),
                    patch.object(power_probe.time, "monotonic", side_effect=_fake_monotonic),
                ):
                    resolved = power_probe.apply_power_probe(
                        cfg,
                        graphs,
                        dummies,
                        _make_rm(_FakeKV(is_estimating=is_estimating)),
                        None,
                        _mapping(),
                    )
                self.assertFalse(resolved)
                self.assertEqual(cfg.cuda_graph_batch_sizes, LADDER)
                self.assertEqual(dummies.active, [])
                self.assertTrue(fake_nvml.closed)

    def test_varying_scheduled_draft_lengths_skip_power_probe(self) -> None:
        for name, draft_len_mapping, free_blocks, skipped in (
            ("varying", {size: 3 if size <= 64 else 0 for size in LADDER}, 1024, True),
            # free_blocks=128 caps feasible_top at 128; only the unmeasured 256 drafts shorter.
            (
                "varying_above_feasible_top",
                {size: 3 if size <= 128 else 1 for size in LADDER},
                128,
                True,
            ),
            ("constant", {size: 2 for size in LADDER}, 4096, False),
        ):
            with self.subTest(name=name):
                cfg = _make_config()
                graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
                graphs._dynamic_draft_len_mapping = draft_len_mapping
                dummies = _FakeDummyRequests()
                t = [0.0]

                def _fake_monotonic() -> float:
                    t[0] += 0.01
                    return t[0]

                fake_nvml = _FakeNvml(
                    graphs, lambda size: 300.0, lambda: t[0], util_fn=lambda s: 0.5
                )
                with (
                    patch.object(power_probe, "_RankNvml", return_value=fake_nvml) as rank_nvml,
                    patch("torch.cuda.current_device", return_value=0),
                    patch("torch.cuda.synchronize"),
                    patch.object(power_probe.time, "monotonic", side_effect=_fake_monotonic),
                ):
                    resolved = power_probe.apply_power_probe(
                        cfg,
                        graphs,
                        dummies,
                        _make_rm(_FakeKV(is_estimating=False, free_blocks=free_blocks)),
                        None,
                        _mapping(),
                    )
                self.assertEqual(cfg.cuda_graph_batch_sizes, LADDER)
                if skipped:
                    self.assertFalse(resolved)
                    rank_nvml.assert_not_called()
                    self.assertEqual(graphs.forward_sizes, [])
                else:
                    self.assertTrue(resolved)
                    rank_nvml.assert_called_once()

    def test_final_partial_cold_probe_reports_measured_bound(self) -> None:
        for name, free_blocks, resolved_expected, bound in (
            ("partial", 128, False, "up to batch 128"),
            ("full", 4096, True, "up to batch 256"),
        ):
            with self.subTest(name=name):
                cfg = _make_config()
                graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
                t = [0.0]

                def _fake_monotonic() -> float:
                    t[0] += 0.01
                    return t[0]

                fake_nvml = _FakeNvml(
                    graphs, lambda size: 300.0, lambda: t[0], util_fn=lambda s: 0.5
                )
                with (
                    patch.object(power_probe, "_RankNvml", return_value=fake_nvml),
                    patch.object(power_probe, "logger") as log,
                    patch("torch.cuda.current_device", return_value=0),
                    patch("torch.cuda.synchronize"),
                    patch.object(power_probe.time, "monotonic", side_effect=_fake_monotonic),
                ):
                    resolved = power_probe.apply_power_probe(
                        cfg,
                        graphs,
                        _FakeDummyRequests(),
                        _make_rm(_FakeKV(is_estimating=False, free_blocks=free_blocks)),
                        None,
                        _mapping(),
                    )
                self.assertEqual(resolved, resolved_expected)
                self.assertEqual(cfg.cuda_graph_batch_sizes, LADDER)
                messages = " ".join(str(c.args[0]) for c in log.info.call_args_list)
                self.assertIn(bound, messages)
                if name == "partial":
                    self.assertNotIn(256, graphs.forward_sizes)
                    self.assertNotIn("up to batch 256", messages)

    def test_bare_violation_counter_is_not_cap_evidence(self) -> None:
        cfg = _make_config()
        graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
        t = [0.0]
        snapshots = [0]

        def _fake_monotonic() -> float:
            t[0] += 0.01
            return t[0]

        def _advancing_counter_without_reasons(size, calls):
            snapshots[0] += 1
            return {
                "power_violation_ns": snapshots[0] * 900_000_000,
                "thermal_violation_ns": 0,
                "clocks_event_reasons": None,
            }

        nvml = _FakeNvml(
            graphs,
            lambda size: 100.0,
            lambda: t[0],
            limit_w=1000.0,
            violation_fn=_advancing_counter_without_reasons,
        )
        with (
            patch("torch.cuda.synchronize"),
            patch.object(power_probe.time, "monotonic", side_effect=_fake_monotonic),
        ):
            state, _ = power_probe._measure_size(
                16,
                config=cfg,
                graphs=graphs,
                dummy_requests=_FakeDummyRequests(),
                resource_manager=_make_rm(_FakeKV(is_estimating=True)),
                nvml=nvml,
                dist=None,
                mapping=_mapping(),
                target_ctx=64,
                tgp_cutoff=0.95,
                window_s=0.01,
            )
        self.assertEqual(state, "cold")

    def test_missing_cap_window_keeps_cap_sampling(self) -> None:
        cfg = _make_config()
        graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
        t = [0.0]
        snapshots = [0]

        def _fake_monotonic() -> float:
            t[0] += 0.01
            return t[0]

        def _power_capped_after_first_window(size, calls):
            snapshots[0] += 1
            return {
                "power_violation_ns": snapshots[0] * 900_000_000,
                "thermal_violation_ns": 0,
                "clocks_event_reasons": None if snapshots[0] <= 2 else 0x4,
            }

        nvml = _FakeNvml(
            graphs,
            lambda size: 350.0,
            lambda: t[0],
            limit_w=500.0,
            violation_fn=_power_capped_after_first_window,
        )
        with (
            patch("torch.cuda.synchronize"),
            patch.object(power_probe.time, "monotonic", side_effect=_fake_monotonic),
        ):
            state, _ = power_probe._measure_size(
                16,
                config=cfg,
                graphs=graphs,
                dummy_requests=_FakeDummyRequests(),
                resource_manager=_make_rm(_FakeKV(is_estimating=True)),
                nvml=nvml,
                dist=None,
                mapping=_mapping(),
                target_ctx=64,
                tgp_cutoff=0.95,
                window_s=0.01,
            )
        self.assertEqual(state, "hot")

    def test_power_window_divides_energy_by_its_own_interval(self) -> None:
        cfg = _make_config()
        graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
        t = [0.0]

        def _fake_monotonic() -> float:
            t[0] += 0.01
            return t[0]

        class _SlowFinalReadNvml(_FakeNvml):
            def energy_j(self) -> float:
                if self._calls % 2 == 1:
                    t[0] += 0.001
                return super().energy_j()

        nvml = _SlowFinalReadNvml(graphs, lambda size: 450.0, lambda: t[0], limit_w=500.0)
        with (
            patch("torch.cuda.synchronize"),
            patch.object(power_probe.time, "monotonic", side_effect=_fake_monotonic),
        ):
            state, _ = power_probe._measure_size(
                16,
                config=cfg,
                graphs=graphs,
                dummy_requests=_FakeDummyRequests(),
                resource_manager=_make_rm(_FakeKV(is_estimating=True)),
                nvml=nvml,
                dist=None,
                mapping=_mapping(),
                target_ctx=64,
                tgp_cutoff=0.95,
                window_s=0.01,
            )
        self.assertEqual(state, "cold")

    def test_measure_size_uses_rank_agreed_pass_count(self) -> None:
        # Rank-local pass timing is ~0s, but a peer's MAX reports 0.5s per pass. With 1s of
        # heat-up and window_s=1.0s, every rank runs 1 calibration pass, ceil(1.0 / 0.5) = 2
        # heat-up passes, and 2 window passes per sample.
        cfg = _make_config()
        graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
        dummy_requests = _FakeDummyRequests()
        rm = _make_rm(_FakeKV(is_estimating=True, free_blocks=4096))

        class _FakeDist:
            world_size = 2

            def allreduce(self, val, op=None):
                # Only pass timings are positive MAX inputs: zero power, no cap, no low-util time.
                if op == ReduceOp.MAX and val > 0:
                    return 0.5
                if op == ReduceOp.SUM:
                    return val * self.world_size
                return val

        nvml = _FakeNvml(graphs, lambda size: 0.0, lambda: 0.0, limit_w=1000.0)
        with (
            patch.object(power_probe, "_HEATUP_S", 1.0),
            patch("torch.cuda.synchronize"),
            patch.object(graphs, "forward_discarded_warmup", wraps=graphs.forward_discarded_warmup),
        ):
            state, _ = power_probe._measure_size(
                64,
                config=cfg,
                graphs=graphs,
                dummy_requests=dummy_requests,
                resource_manager=rm,
                nvml=nvml,
                dist=_FakeDist(),
                mapping=_mapping(),
                target_ctx=64,
                tgp_cutoff=0.95,
                window_s=1.0,
            )
        self.assertEqual(state, "cold")
        # 3 samples x (1 calibration + 2 heat-up + 2 window passes) = 15 passes.
        self.assertEqual(len(graphs.forward_sizes), 15)

    def test_unresolved_top_candidate_leaves_probe_unresolved(self) -> None:
        for estimating, top_state in (
            (True, "ambiguous"),
            (True, "unmeasured"),
            (False, "ambiguous"),
            (False, "unmeasured"),
        ):
            with self.subTest(estimating=estimating, top_state=top_state):
                cfg = _make_config()
                graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
                fake_nvml = _FakeNvml(graphs, lambda size: 100.0, lambda: 0.0)
                with (
                    patch.object(power_probe, "_RankNvml", return_value=fake_nvml),
                    patch.object(power_probe, "_measure_size", return_value=(top_state, 768)),
                    patch("torch.cuda.current_device", return_value=0),
                    patch("torch.cuda.synchronize"),
                ):
                    resolved = power_probe.apply_power_probe(
                        cfg,
                        graphs,
                        _FakeDummyRequests(),
                        _make_rm(_FakeKV(is_estimating=estimating)),
                        None,
                        _mapping(),
                    )
                self.assertFalse(resolved)
                self.assertTrue(fake_nvml.closed)
                self.assertEqual(cfg.cuda_graph_batch_sizes, LADDER)

    def test_measure_size_retries_only_kv_capacity_allocation_errors(self) -> None:
        cfg = _make_config()
        graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
        t = [0.0]

        def _fake_monotonic() -> float:
            t[0] += 0.01
            return t[0]

        class _FirstCallOutcome(_FakeDummyRequests):
            def __init__(self, error: RuntimeError | None) -> None:
                super().__init__()
                self.error = error
                self.ctxs: list[int] = []

            def create_uniform_decode_warmup_request(self, resource_manager, size, draft_len, ctx):
                self.ctxs.append(ctx)
                if len(self.ctxs) == 1:
                    if self.error is not None:
                        raise self.error
                    return None
                return super().create_uniform_decode_warmup_request(
                    resource_manager, size, draft_len, ctx
                )

        kwargs = dict(
            config=cfg,
            graphs=graphs,
            resource_manager=_make_rm(_FakeKV(is_estimating=True)),
            nvml=_FakeNvml(graphs, lambda size: 100.0, lambda: t[0], limit_w=1000.0),
            dist=None,
            mapping=_mapping(),
            target_ctx=64,
            tgp_cutoff=0.95,
            window_s=0.01,
        )
        capacity = _FirstCallOutcome(None)
        bug = _FirstCallOutcome(RuntimeError("corrupted page table"))
        with (
            patch("torch.cuda.synchronize"),
            patch.object(power_probe.time, "monotonic", side_effect=_fake_monotonic),
        ):
            self.assertEqual(
                power_probe._measure_size(16, dummy_requests=capacity, **kwargs), ("cold", 32)
            )
            self.assertEqual(capacity.ctxs, [64, 32])
            self.assertEqual(capacity.active, [])

            graphs.forward_sizes.clear()
            with self.assertRaisesRegex(RuntimeError, "corrupted page table"):
                power_probe._measure_size(16, dummy_requests=bug, **kwargs)
        self.assertEqual(bug.ctxs, [64])
        self.assertEqual(graphs.forward_sizes, [])

    def test_measure_size_peer_allocation_error_raises_on_every_rank(self) -> None:
        cfg = _make_config()
        graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
        dummies = _FakeDummyRequests()

        class _PeerFailsFirstVoteDist:
            world_size = 2

            def __init__(self) -> None:
                self.min_votes = 0

            def allreduce(self, val, op=None):
                if op == ReduceOp.MIN:
                    self.min_votes += 1
                    # The first MIN agrees on the starting context; the second is the vote.
                    return 0 if self.min_votes == 2 else val
                return val

        with (
            patch("torch.cuda.synchronize"),
            self.assertRaisesRegex(RuntimeError, "failed on another rank"),
        ):
            power_probe._measure_size(
                16,
                config=cfg,
                graphs=graphs,
                dummy_requests=dummies,
                resource_manager=_make_rm(_FakeKV(is_estimating=True)),
                nvml=_FakeNvml(graphs, lambda size: 100.0, lambda: 0.0, limit_w=1000.0),
                dist=_PeerFailsFirstVoteDist(),
                mapping=_mapping(),
                target_ctx=64,
                tgp_cutoff=0.95,
                window_s=0.01,
            )
        self.assertEqual(dummies.active, [])
        self.assertEqual(graphs.forward_sizes, [])

    def test_rank_nvml_init_probes_energy_counter_and_closes_on_error(self) -> None:
        class _FakeNVMLError(Exception):
            pass

        shutdown_called = False

        def _shutdown() -> None:
            nonlocal shutdown_called
            shutdown_called = True

        fake_pynvml = NS(
            NVMLError=_FakeNVMLError,
            nvmlInit=lambda: None,
            nvmlShutdown=_shutdown,
            nvmlDeviceGetHandleByUUID=lambda uuid: "handle",
            nvmlDeviceGetHandleByIndex=lambda idx: "handle",
            nvmlDeviceGetEnforcedPowerLimit=lambda h: 1000_000,
            nvmlDeviceGetTotalEnergyConsumption=lambda h: (_ for _ in ()).throw(
                _FakeNVMLError("NotSupported")
            ),
        )
        with (
            patch("torch.cuda.get_device_properties", return_value=NS(uuid="1234")),
            patch("torch.cuda.get_device_capability", return_value=(10, 0)),
            patch.object(power_probe.importlib, "import_module", return_value=fake_pynvml),
        ):
            with self.assertRaises(_FakeNVMLError):
                power_probe._RankNvml(0)
        self.assertTrue(shutdown_called)

    def test_instant_power_path_classifies_without_energy_counter(self) -> None:
        class _FakeNVMLError(Exception):
            pass

        def _no_energy_counter(handle):
            raise AssertionError("the instant-power path must not read the cumulative counter")

        instant = NS(nvmlReturn=0, valueType=1, value=NS(uiVal=495_000, ullVal=0))
        fake_pynvml = NS(
            NVMLError=_FakeNVMLError,
            NVML_FI_DEV_POWER_INSTANT=186,
            nvmlInit=lambda: None,
            nvmlShutdown=lambda: None,
            nvmlDeviceGetHandleByUUID=lambda uuid: "handle",
            nvmlDeviceGetEnforcedPowerLimit=lambda h: 500_000,
            nvmlDeviceGetTotalEnergyConsumption=_no_energy_counter,
            nvmlDeviceGetFieldValues=lambda h, fields: [instant],
            nvmlDeviceGetUtilizationRates=lambda h: NS(gpu=100),
        )
        with (
            patch("torch.cuda.get_device_properties", return_value=NS(uuid="1234")),
            patch("torch.cuda.get_device_capability", return_value=(10, 7)),
            patch.object(power_probe.importlib, "import_module", return_value=fake_pynvml),
        ):
            nvml = power_probe._RankNvml(0)
        self.assertTrue(nvml.use_instant)

        cfg = _make_config()
        graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
        t = [0.0]

        def _fake_monotonic() -> float:
            t[0] += 0.01
            return t[0]

        with (
            patch("torch.cuda.synchronize"),
            patch.object(power_probe.time, "monotonic", side_effect=_fake_monotonic),
        ):
            state, _ = power_probe._measure_size(
                16,
                config=cfg,
                graphs=graphs,
                dummy_requests=_FakeDummyRequests(),
                resource_manager=_make_rm(_FakeKV(is_estimating=True)),
                nvml=nvml,
                dist=None,
                mapping=_mapping(),
                target_ctx=64,
                tgp_cutoff=0.95,
                window_s=0.01,
            )
        self.assertEqual(state, "hot")
        self.assertFalse(
            any(thread.name == "reactgraph-instant-power" for thread in threading.enumerate())
        )

    def test_rank_nvml_falls_back_to_pci_bus_id_and_never_uses_logical_index(self) -> None:
        class _FakeNVMLError(Exception):
            pass

        seen_pci: list[str] = []
        index_called = False

        def _by_index(idx):
            nonlocal index_called
            index_called = True
            return "wrong-handle"

        def _by_pci(bus_id):
            seen_pci.append(bus_id)
            return "pci-handle"

        fake_pynvml = NS(
            NVMLError=_FakeNVMLError,
            nvmlInit=lambda: None,
            nvmlShutdown=lambda: None,
            nvmlDeviceGetHandleByUUID=lambda uuid: (_ for _ in ()).throw(
                _FakeNVMLError("NotFound")
            ),
            nvmlDeviceGetHandleByPciBusId=_by_pci,
            nvmlDeviceGetHandleByIndex=_by_index,
            nvmlDeviceGetEnforcedPowerLimit=lambda h: 500_000,
            nvmlDeviceGetTotalEnergyConsumption=lambda h: 1000,
        )
        props = NS(uuid="1234", pci_domain_id=1, pci_bus_id=0x0A, pci_device_id=2)
        with (
            patch("torch.cuda.get_device_properties", return_value=props),
            patch("torch.cuda.get_device_capability", return_value=(10, 0)),
            patch.object(power_probe.importlib, "import_module", return_value=fake_pynvml),
        ):
            nvml = power_probe._RankNvml(0)
            nvml.close()
        self.assertEqual(nvml.handle, "pci-handle")
        self.assertEqual(seen_pci, ["00000001:0a:02.0"])
        self.assertFalse(index_called)

        shutdown_called = False

        def _shutdown() -> None:
            nonlocal shutdown_called
            shutdown_called = True

        failing_pynvml = NS(
            NVMLError=_FakeNVMLError,
            nvmlInit=lambda: None,
            nvmlShutdown=_shutdown,
            nvmlDeviceGetHandleByUUID=lambda uuid: (_ for _ in ()).throw(
                _FakeNVMLError("NotFound")
            ),
            nvmlDeviceGetHandleByPciBusId=lambda bus_id: (_ for _ in ()).throw(
                _FakeNVMLError("NotFound")
            ),
            nvmlDeviceGetHandleByIndex=_by_index,
        )
        with (
            patch("torch.cuda.get_device_properties", return_value=props),
            patch("torch.cuda.get_device_capability", return_value=(10, 0)),
            patch.object(power_probe.importlib, "import_module", return_value=failing_pynvml),
        ):
            with self.assertRaises(RuntimeError):
                power_probe._RankNvml(0)
        self.assertTrue(shutdown_called)
        self.assertFalse(index_called)

    def test_mid_probe_nvml_read_error_aborts_collectively_without_hanging(self) -> None:
        cfg = _make_config()
        graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
        dummies = _FakeDummyRequests()
        t = [0.0]

        def _fake_monotonic() -> float:
            t[0] += 0.01
            return t[0]

        class _FailingEnergyNvml(_FakeNvml):
            def energy_j(self) -> float:
                raise RuntimeError("transient NVML timeout")

        class _TrackingDist:
            world_size = 2

            def __init__(self) -> None:
                self.ops: list[tuple[object, object]] = []

            def allreduce(self, val, op=None):
                self.ops.append((val, op))
                if op == ReduceOp.SUM:
                    return val * self.world_size
                return val

        dist = _TrackingDist()
        fake_nvml = _FailingEnergyNvml(graphs, lambda size: 400.0, lambda: t[0])

        with (
            patch.object(power_probe, "_RankNvml", return_value=fake_nvml),
            patch("torch.cuda.current_device", return_value=0),
            patch("torch.cuda.synchronize"),
            patch.object(power_probe.time, "monotonic", side_effect=_fake_monotonic),
        ):
            resolved = power_probe.apply_power_probe(
                cfg, graphs, dummies, _make_rm(_FakeKV(is_estimating=True)), dist, _mapping()
            )
        self.assertFalse(resolved)
        self.assertTrue(fake_nvml.closed)
        self.assertEqual(dummies.active, [])
        self.assertEqual(cfg.cuda_graph_batch_sizes, LADDER)
        # Expect a MIN(0) vote from the failed NVML read and NO SUM allreduce after it.
        self.assertIn((0, ReduceOp.MIN), dist.ops)
        self.assertFalse(any(op == ReduceOp.SUM for _, op in dist.ops))

    def test_peer_nvml_read_failure_aborts_with_healthy_local_reads(self) -> None:
        cfg = _make_config()
        graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
        dummies = _FakeDummyRequests()
        t = [0.0]

        def _fake_monotonic() -> float:
            t[0] += 0.01
            return t[0]

        class _PeerFailsReadDist:
            world_size = 2

            def __init__(self) -> None:
                self.ops: list[tuple[object, object]] = []

            def allreduce(self, val, op=None):
                self.ops.append((val, op))
                if op == ReduceOp.MIN and graphs.forward_sizes:
                    return 0
                if op == ReduceOp.SUM:
                    return val * self.world_size
                return val

        dist = _PeerFailsReadDist()
        fake_nvml = _FakeNvml(graphs, lambda size: 400.0, lambda: t[0])
        with (
            patch.object(power_probe, "_RankNvml", return_value=fake_nvml),
            patch("torch.cuda.current_device", return_value=0),
            patch("torch.cuda.synchronize"),
            patch.object(power_probe.time, "monotonic", side_effect=_fake_monotonic),
        ):
            resolved = power_probe.apply_power_probe(
                cfg, graphs, dummies, _make_rm(_FakeKV(is_estimating=True)), dist, _mapping()
            )
        self.assertFalse(resolved)
        self.assertEqual(fake_nvml._calls, 0)
        self.assertNotEqual(graphs.forward_sizes, [])
        self.assertEqual(dummies.active, [])
        self.assertTrue(fake_nvml.closed)
        self.assertFalse(any(op == ReduceOp.SUM for _, op in dist.ops))
        self.assertEqual(cfg.cuda_graph_batch_sizes, LADDER)

    def test_peer_nvml_read_failure_after_window_aborts_before_power_reduction(self) -> None:
        cfg = _make_config()
        graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
        dummies = _FakeDummyRequests()
        # One calibration pass and one heat-up pass precede the first window.
        priming_passes = 2
        t = [0.0]

        def _fake_monotonic() -> float:
            t[0] += 0.01
            return t[0]

        class _PeerFailsPostWindowReadDist:
            world_size = 2

            def __init__(self) -> None:
                self.ops: list[tuple[object, object]] = []

            def allreduce(self, val, op=None):
                self.ops.append((val, op))
                if op == ReduceOp.MIN and len(graphs.forward_sizes) > priming_passes:
                    return 0
                if op == ReduceOp.SUM:
                    return val * self.world_size
                return val

        dist = _PeerFailsPostWindowReadDist()
        fake_nvml = _FakeNvml(graphs, lambda size: 400.0, lambda: t[0])
        with (
            patch.object(power_probe, "_RankNvml", return_value=fake_nvml),
            patch("torch.cuda.current_device", return_value=0),
            patch("torch.cuda.synchronize"),
            patch.object(power_probe.time, "monotonic", side_effect=_fake_monotonic),
        ):
            resolved = power_probe.apply_power_probe(
                cfg, graphs, dummies, _make_rm(_FakeKV(is_estimating=True)), dist, _mapping()
            )
        self.assertFalse(resolved)
        self.assertGreater(len(graphs.forward_sizes), priming_passes)
        self.assertEqual(dummies.active, [])
        self.assertTrue(fake_nvml.closed)
        self.assertFalse(any(op == ReduceOp.SUM for _, op in dist.ops))
        self.assertEqual(cfg.cuda_graph_batch_sizes, LADDER)

    def test_expert_parallel_power_uses_hottest_rank(self) -> None:
        class _HotterPeerDist:
            world_size = 2

            def allreduce(self, val, op=None):
                # Local rank runs at 0.75 of its limit, peer runs at 0.99.
                if op == ReduceOp.SUM:
                    return val + 0.99
                if op == ReduceOp.MAX and abs(val - 0.75) < 1e-6:
                    return 0.99
                return val

        cfg = _make_config()
        for name, moe_ep_size, expected in (("ep", 2, "hot"), ("non_ep", 1, "cold")):
            with self.subTest(name=name):
                graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
                t = [0.0]

                def _fake_monotonic() -> float:
                    t[0] += 0.01
                    return t[0]

                nvml = _FakeNvml(graphs, lambda size: 375.0, lambda: t[0], limit_w=500.0)
                with (
                    patch("torch.cuda.synchronize"),
                    patch.object(power_probe.time, "monotonic", side_effect=_fake_monotonic),
                ):
                    state, _ = power_probe._measure_size(
                        16,
                        config=cfg,
                        graphs=graphs,
                        dummy_requests=_FakeDummyRequests(),
                        resource_manager=_make_rm(_FakeKV(is_estimating=True)),
                        nvml=nvml,
                        dist=_HotterPeerDist(),
                        mapping=_mapping(moe_ep_size=moe_ep_size),
                        target_ctx=64,
                        tgp_cutoff=0.95,
                        window_s=0.01,
                    )
                self.assertEqual(state, expected)

    def test_instant_sampler_setup_failure_is_voted_before_forward(self) -> None:
        class _PeerFailsSetupDist:
            world_size = 2

            def allreduce(self, val, op=None):
                if op == ReduceOp.MIN and graphs.forward_sizes:
                    return 0
                if op == ReduceOp.SUM:
                    return val * self.world_size
                return val

        for name, local_fails in (("local", True), ("peer", False)):
            with self.subTest(name=name):
                cfg = _make_config()
                graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
                dummies = _FakeDummyRequests()
                t = [0.0]

                def _fake_monotonic() -> float:
                    t[0] += 0.01
                    return t[0]

                fake_nvml = _FakeNvml(graphs, lambda size: 400.0, lambda: t[0])
                fake_nvml.use_instant = True
                fake_nvml.power_instant_w = lambda: 400.0
                enter_patch = (
                    patch.object(
                        power_probe._InstantPowerSampler,
                        "__enter__",
                        side_effect=RuntimeError("can't start new thread"),
                    )
                    if local_fails
                    else contextlib.nullcontext()
                )
                with (
                    enter_patch,
                    patch.object(power_probe, "_RankNvml", return_value=fake_nvml),
                    patch("torch.cuda.current_device", return_value=0),
                    patch("torch.cuda.synchronize"),
                    patch.object(power_probe.time, "monotonic", side_effect=_fake_monotonic),
                ):
                    resolved = power_probe.apply_power_probe(
                        cfg,
                        graphs,
                        dummies,
                        _make_rm(_FakeKV(is_estimating=True)),
                        None if local_fails else _PeerFailsSetupDist(),
                        _mapping(),
                    )
                self.assertFalse(resolved)
                self.assertEqual(len(graphs.forward_sizes), 2)
                self.assertEqual(dummies.active, [])
                self.assertTrue(fake_nvml.closed)
                self.assertEqual(cfg.cuda_graph_batch_sizes, LADDER)

    def test_explicit_batch_sizes_log_warning_on_rank_zero(self) -> None:
        for rank in (0, 1):
            with self.subTest(rank=rank):
                cfg = _make_config(batch_sizes=[1, 2, 4])
                graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
                dummies = _FakeDummyRequests()
                with (
                    patch.object(power_probe, "logger") as log,
                    patch.object(power_probe, "_RankNvml") as nvml_cls,
                ):
                    resolved = power_probe.apply_power_probe(
                        cfg, graphs, dummies, _make_rm(_FakeKV()), None, _mapping(rank=rank)
                    )
                self.assertFalse(resolved)
                nvml_cls.assert_not_called()
                if rank == 0:
                    log.warning.assert_called_once()
                    self.assertIn("power probe skipped", log.warning.call_args.args[0])
                    self.assertIn("batch_sizes", log.warning.call_args.args[0])
                else:
                    log.warning.assert_not_called()

    def test_non_v2_kv_cache_manager_is_skipped(self) -> None:
        cfg = _make_config()
        graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
        dummies = _FakeDummyRequests()
        v1_kv = NS(is_estimating_kv_cache=True)
        with (
            patch.object(power_probe, "logger") as log,
            patch.object(power_probe, "_RankNvml") as nvml_cls,
        ):
            resolved = power_probe.apply_power_probe(
                cfg, graphs, dummies, _make_rm(v1_kv), None, _mapping()
            )
        self.assertFalse(resolved)
        nvml_cls.assert_not_called()
        log.info.assert_called_once()
        self.assertIn("not KVCacheManagerV2", log.info.call_args.args[0])
        self.assertEqual(cfg.cuda_graph_batch_sizes, LADDER)

    def test_v2_allocation_exception_is_not_retried(self) -> None:
        cfg = _make_config()
        graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)

        class _OomOnceDummies(_FakeDummyRequests):
            calls = 0

            def create_uniform_decode_warmup_request(self, resource_manager, size, draft_len, ctx):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("CUDA out of memory")
                return super().create_uniform_decode_warmup_request(
                    resource_manager, size, draft_len, ctx
                )

        dummies = _OomOnceDummies()
        fake_nvml = _FakeNvml(graphs, lambda size: 300.0, lambda: 0.0)
        with (
            patch.object(power_probe, "_RankNvml", return_value=fake_nvml),
            patch("torch.cuda.current_device", return_value=0),
            patch("torch.cuda.synchronize"),
            self.assertRaisesRegex(RuntimeError, "CUDA out of memory"),
        ):
            power_probe.apply_power_probe(
                cfg, graphs, dummies, _make_rm(_FakeKV()), None, _mapping()
            )
        self.assertEqual(dummies.calls, 1)
        self.assertEqual(graphs.forward_sizes, [])
        self.assertTrue(fake_nvml.closed)

    def test_allocation_memory_error_is_voted_before_raising(self) -> None:
        cfg = _make_config()
        graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)

        class _TrackingDist:
            world_size = 2

            def __init__(self) -> None:
                self.ops: list[tuple[object, object]] = []

            def allreduce(self, val, op=None):
                self.ops.append((val, op))
                return val

        dist = _TrackingDist()

        class _MemoryErrorDummies(_FakeDummyRequests):
            ops_at_failure: int | None = None

            def create_uniform_decode_warmup_request(self, resource_manager, size, draft_len, ctx):
                self.ops_at_failure = len(dist.ops)
                raise MemoryError()

        dummies = _MemoryErrorDummies()
        fake_nvml = _FakeNvml(graphs, lambda size: 300.0, lambda: 0.0)
        with (
            patch.object(power_probe, "_RankNvml", return_value=fake_nvml),
            patch("torch.cuda.current_device", return_value=0),
            patch("torch.cuda.synchronize"),
            self.assertRaises(MemoryError),
        ):
            power_probe.apply_power_probe(
                cfg, graphs, dummies, _make_rm(_FakeKV()), dist, _mapping()
            )
        self.assertIsNotNone(dummies.ops_at_failure)
        self.assertEqual(dist.ops[dummies.ops_at_failure :], [(0.0, ReduceOp.MIN)])
        self.assertTrue(fake_nvml.closed)

    def test_power_limit_unavailable_when_enforced_limit_unreadable(self) -> None:
        class _FakeNVMLError(Exception):
            pass

        def _unreadable(handle):
            raise _FakeNVMLError("NotSupported")

        fake_pynvml = NS(
            NVMLError=_FakeNVMLError,
            nvmlDeviceGetEnforcedPowerLimit=_unreadable,
            nvmlDeviceGetPowerManagementLimit=lambda handle: 300_000,
            nvmlDeviceGetPowerManagementDefaultLimit=lambda handle: 400_000,
        )
        nvml = object.__new__(power_probe._RankNvml)
        nvml._pynvml = fake_pynvml
        nvml.handle = object()
        with self.assertRaises(RuntimeError):
            nvml.power_limit_w()
        fake_pynvml.nvmlDeviceGetEnforcedPowerLimit = lambda handle: 350_000
        self.assertEqual(nvml.power_limit_w(), 350.0)

    def test_measure_size_uses_scheduled_draft_len_per_size(self) -> None:
        cfg = _make_config()
        cfg.spec_config = NS(
            spec_dec_mode=NS(use_one_engine=lambda: True),
            use_dynamic_tree=False,
            eagle_choices=None,
        )
        cfg.max_draft_len = 3
        cfg.max_total_draft_tokens = 3
        graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
        graphs._dynamic_draft_len_mapping = {2: 3, 4: 3, 8: 1, 32: 0}
        forwarded: list[tuple[int, int]] = []
        record_forward = graphs.forward_discarded_warmup

        def _forward(batch, resource_manager, **kwargs) -> None:
            forwarded.append((batch["size"], kwargs["runtime_draft_len"]))
            record_forward(batch, resource_manager, **kwargs)

        graphs.forward_discarded_warmup = _forward
        dummies = _FakeDummyRequests()
        requested: list[tuple[int, int]] = []
        create = dummies.create_uniform_decode_warmup_request

        def _create(resource_manager, size, draft_len, ctx):
            requested.append((size, draft_len))
            return create(resource_manager, size, draft_len, ctx)

        dummies.create_uniform_decode_warmup_request = _create
        t = [0.0]

        def _fake_monotonic() -> float:
            t[0] += 0.01
            return t[0]

        fake_nvml = _FakeNvml(graphs, lambda size: 300.0, lambda: t[0])
        with (
            patch("torch.cuda.synchronize"),
            patch.object(power_probe.time, "monotonic", side_effect=_fake_monotonic),
        ):
            for size in (2, 4, 8, 32):
                power_probe._measure_size(
                    size,
                    config=cfg,
                    graphs=graphs,
                    dummy_requests=dummies,
                    resource_manager=_make_rm(_FakeKV()),
                    nvml=fake_nvml,
                    dist=None,
                    mapping=_mapping(),
                    target_ctx=256,
                    tgp_cutoff=0.95,
                    window_s=0.01,
                )
        self.assertEqual(requested, [(2, 3), (4, 3), (8, 1), (32, 0)])
        self.assertEqual({(size, d) for size, d in forwarded}, {(2, 3), (4, 3), (8, 1), (32, 0)})

    def test_host_gapped_power_capped_sizes_stay_cold(self) -> None:
        # The SW power cap holds the clock at every size, but below batch 128 host launch gaps
        # leave the GPU kernel-free for most of each window.
        cfg = _make_config()
        graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
        t = [0.0]
        counter = [0]

        def _fake_monotonic() -> float:
            t[0] += 0.01
            return t[0]

        def _always_capped(size, calls):
            counter[0] += 900_000_000
            return {"power_violation_ns": counter[0], "clocks_event_reasons": 0x4}

        fake_nvml = _FakeNvml(
            graphs,
            lambda size: 400.0,
            lambda: t[0],
            violation_fn=_always_capped,
            util_fn=lambda size: 1.0 if size >= 128 else 0.4,
        )
        with (
            patch.object(power_probe, "_RankNvml", return_value=fake_nvml),
            patch("torch.cuda.current_device", return_value=0),
            patch("torch.cuda.synchronize"),
            patch.object(power_probe.time, "monotonic", side_effect=_fake_monotonic),
        ):
            resolved = power_probe.apply_power_probe(
                cfg, graphs, _FakeDummyRequests(), _make_rm(_FakeKV()), None, _mapping()
            )
        self.assertTrue(resolved)
        self.assertEqual(cfg.cuda_graph_batch_sizes, [1, 2, 4, 8, 16, 32, 64])

    def test_probe_context_follows_each_size_capacity(self) -> None:
        cfg = _make_config(expected_isl=512, expected_osl=512)
        graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
        t = [0.0]

        def _fake_monotonic() -> float:
            t[0] += 0.01
            return t[0]

        class _TokenBudgetDummies(_FakeDummyRequests):
            def __init__(self) -> None:
                super().__init__()
                self.calls: list[tuple[int, int]] = []

            def create_uniform_decode_warmup_request(self, resource_manager, size, draft_len, ctx):
                self.calls.append((size, ctx))
                if size * ctx > 256 * 192:
                    return None
                return super().create_uniform_decode_warmup_request(
                    resource_manager, size, draft_len, ctx
                )

        dummies = _TokenBudgetDummies()
        fake_nvml = _FakeNvml(graphs, lambda size: 495.0 if size >= 64 else 320.0, lambda: t[0])
        with (
            patch.object(power_probe, "_RankNvml", return_value=fake_nvml),
            patch("torch.cuda.current_device", return_value=0),
            patch("torch.cuda.synchronize"),
            patch.object(power_probe.time, "monotonic", side_effect=_fake_monotonic),
        ):
            resolved = power_probe.apply_power_probe(
                cfg, graphs, dummies, _make_rm(_FakeKV(is_estimating=True)), None, _mapping()
            )
        self.assertTrue(resolved)
        self.assertEqual(cfg.cuda_graph_batch_sizes, [1, 2, 4, 8, 16, 32])
        # 1024 free blocks of 64 tokens: batch 256 starts at its 256-token capacity and halves to
        # fit the token budget; smaller batches start from the 768-token target again.
        self.assertEqual(dummies.calls[:2], [(256, 256), (256, 128)])
        self.assertIn((128, 256), dummies.calls)
        self.assertIn((64, 768), dummies.calls)
        self.assertIn((16, 768), dummies.calls)
        self.assertEqual(dummies.active, [])

    def test_relative_mark_needs_resident_ceiling(self) -> None:
        for name, util_fn, util_samples_fn, expected in (
            (
                "resident_in_window",
                lambda size: 1.0,
                lambda size, since_us: [(since_us, 100.0)],
                [1, 2, 4, 8, 16, 32],
            ),
            (
                "gapped_in_window_with_high_snapshot",
                lambda size: 1.0,
                lambda size, since_us: [(since_us, 80.0)],
                LADDER,
            ),
            ("resident_snapshot_fallback", lambda size: 1.0, None, [1, 2, 4, 8, 16, 32]),
            ("gapped_snapshot_fallback", lambda size: 0.5, None, LADDER),
        ):
            with self.subTest(name=name):
                cfg = _make_config()
                graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
                t = [0.0]

                def _fake_monotonic() -> float:
                    t[0] += 0.01
                    return t[0]

                fake_nvml = _FakeNvml(
                    graphs,
                    lambda size: 310.0 if size >= 64 else 200.0,
                    lambda: t[0],
                    util_fn=util_fn,
                    util_samples_fn=util_samples_fn,
                )
                with (
                    patch.object(power_probe, "_RankNvml", return_value=fake_nvml),
                    patch("torch.cuda.current_device", return_value=0),
                    patch("torch.cuda.synchronize"),
                    patch.object(power_probe.time, "monotonic", side_effect=_fake_monotonic),
                ):
                    power_probe.apply_power_probe(
                        cfg,
                        graphs,
                        _FakeDummyRequests(),
                        _make_rm(_FakeKV(is_estimating=False, free_blocks=4096)),
                        None,
                        _mapping(),
                    )
                self.assertEqual(cfg.cuda_graph_batch_sizes, expected)

    def test_host_bound_size_hot_only_by_relative_mark_is_vetoed(self) -> None:
        cfg = _make_config()
        for name, util, expected in (("host_bound", 0.93, "cold"), ("resident", 1.0, "hot")):
            with self.subTest(name=name):
                graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
                t = [0.0]

                def _fake_monotonic() -> float:
                    t[0] += 0.01
                    return t[0]

                nvml = _FakeNvml(graphs, lambda size: 300.0, lambda: t[0], util_fn=lambda s: util)
                with (
                    patch("torch.cuda.synchronize"),
                    patch.object(power_probe.time, "monotonic", side_effect=_fake_monotonic),
                ):
                    state, _ = power_probe._measure_size(
                        16,
                        config=cfg,
                        graphs=graphs,
                        dummy_requests=_FakeDummyRequests(),
                        resource_manager=_make_rm(_FakeKV(is_estimating=True)),
                        nvml=nvml,
                        dist=None,
                        mapping=_mapping(),
                        target_ctx=64,
                        tgp_cutoff=0.95,
                        window_s=0.01,
                        relative_cutoff=0.5,
                    )
                self.assertEqual(state, expected)

    def test_in_window_util_samples_override_snapshot(self) -> None:
        cfg = _make_config()
        for name, samples_fn, expected in (
            ("in_window_gaps", lambda size, since_us: [(since_us, 30.0)], "cold"),
            ("stale_samples_only", lambda size, since_us: [(since_us - 1, 30.0)], "hot"),
            ("no_samples", None, "hot"),
        ):
            with self.subTest(name=name):
                graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
                t = [0.0]

                def _fake_monotonic() -> float:
                    t[0] += 0.01
                    return t[0]

                nvml = _FakeNvml(
                    graphs, lambda size: 495.0, lambda: t[0], util_samples_fn=samples_fn
                )
                with (
                    patch("torch.cuda.synchronize"),
                    patch.object(power_probe.time, "monotonic", side_effect=_fake_monotonic),
                ):
                    state, _ = power_probe._measure_size(
                        16,
                        config=cfg,
                        graphs=graphs,
                        dummy_requests=_FakeDummyRequests(),
                        resource_manager=_make_rm(_FakeKV(is_estimating=True)),
                        nvml=nvml,
                        dist=None,
                        mapping=_mapping(),
                        target_ctx=64,
                        tgp_cutoff=0.95,
                        window_s=0.01,
                    )
                self.assertEqual(state, expected)

    def test_each_window_heats_up_and_ceiling_prewarms(self) -> None:
        cfg = _make_config(window_s=0.25)
        graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
        t = [0.0]
        record_forward = graphs.forward_discarded_warmup

        def _forward(batch, resource_manager, **kwargs) -> None:
            t[0] += 0.125
            record_forward(batch, resource_manager, **kwargs)

        graphs.forward_discarded_warmup = _forward
        kwargs = dict(
            config=cfg,
            graphs=graphs,
            dummy_requests=_FakeDummyRequests(),
            resource_manager=_make_rm(_FakeKV(is_estimating=True)),
            nvml=_FakeNvml(graphs, lambda size: 100.0, lambda: t[0], limit_w=1000.0),
            dist=None,
            mapping=_mapping(),
            target_ctx=64,
            tgp_cutoff=0.95,
            window_s=0.25,
        )
        with (
            patch.multiple(power_probe, _PREWARM_S=1.0, _HEATUP_S=1.0),
            patch("torch.cuda.synchronize"),
            patch.object(power_probe.time, "monotonic", side_effect=lambda: t[0]),
        ):
            state, _ = power_probe._measure_size(16, **kwargs)
            # Per window: 1 calibration pass, 8 heat-up passes (1 s), 2 window passes (0.25 s).
            self.assertEqual(state, "cold")
            self.assertEqual(len(graphs.forward_sizes), 3 * 11)

            graphs.forward_sizes.clear()
            # A resident ceiling at 0.1 of TGP sets the relative mark to 0.95 * 0.1.
            rel_cutoff, ceiling_ctx = power_probe._measure_ceiling(16, **kwargs)
            self.assertAlmostEqual(rel_cutoff, 0.095)
            self.assertEqual(ceiling_ctx, 64)
            # 1 calibration + 8 prewarm passes (1 s), then 3 ceiling windows.
            self.assertEqual(len(graphs.forward_sizes), 9 + 3 * 11)

    def test_rank_nvml_reads_util_samples_and_low_util_counter(self) -> None:
        class _FakeNVMLError(Exception):
            pass

        def _violation(handle, policy):
            return NS(violationTime={1: 10, 2: 20, 4: 40}[policy])

        fake_pynvml = NS(
            NVMLError=_FakeNVMLError,
            NVML_PERF_POLICY_POWER=1,
            NVML_PERF_POLICY_THERMAL=2,
            NVML_PERF_POLICY_LOW_UTILIZATION=4,
            NVML_GPU_UTILIZATION_SAMPLES=1,
            nvmlDeviceGetViolationStatus=_violation,
            nvmlDeviceGetCurrentClocksEventReasons=lambda handle: 0x4,
            nvmlDeviceGetUtilizationRates=lambda handle: NS(gpu=87),
            nvmlDeviceGetSamples=lambda handle, kind, since: (
                1,
                [NS(timeStamp=since + 5, sampleValue=NS(uiVal=42))],
            ),
        )
        nvml = object.__new__(power_probe._RankNvml)
        nvml._pynvml = fake_pynvml
        nvml.handle = object()
        self.assertEqual(
            nvml.violation_snapshot(),
            {
                "power_violation_ns": 10,
                "thermal_violation_ns": 20,
                "low_util_violation_ns": 40,
                "clocks_event_reasons": 0x4,
                "gpu_util_pct": 87,
            },
        )
        self.assertEqual(nvml.util_samples(100), [(105, 42.0)])

        def _no_samples(handle, kind, since):
            raise _FakeNVMLError("NotFound")

        fake_pynvml.nvmlDeviceGetSamples = _no_samples
        self.assertIsNone(nvml.util_samples(100))

    def test_single_readable_cap_window_resolves_without_raising(self) -> None:
        cfg = _make_config()
        graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
        t = [0.0]
        calls = [0]

        def _fake_monotonic() -> float:
            t[0] += 0.01
            return t[0]

        def _one_readable_cap_window(size, forward_calls):
            calls[0] += 1
            # Ceiling takes 3 windows (6 snapshots); size measurement gets 1 readable cap window.
            reasons = 0x4 if calls[0] in (7, 8) else None
            return {
                "power_violation_ns": calls[0] * 900_000_000,
                "thermal_violation_ns": 0,
                "clocks_event_reasons": reasons,
            }

        fake_nvml = _FakeNvml(
            graphs,
            lambda size: 350.0,
            lambda: t[0],
            limit_w=500.0,
            violation_fn=_one_readable_cap_window,
            util_fn=lambda size: 1.0,
        )
        with (
            patch.object(power_probe, "_RankNvml", return_value=fake_nvml),
            patch("torch.cuda.current_device", return_value=0),
            patch("torch.cuda.synchronize"),
            patch.object(power_probe.time, "monotonic", side_effect=_fake_monotonic),
        ):
            resolved = power_probe.apply_power_probe(
                cfg,
                graphs,
                _FakeDummyRequests(),
                _make_rm(_FakeKV(is_estimating=False, free_blocks=4096)),
                None,
                _mapping(),
            )
        self.assertFalse(resolved)
        self.assertEqual(cfg.cuda_graph_batch_sizes, LADDER)

    def test_unreadable_residency_leaves_probe_unresolved(self) -> None:
        cfg = _make_config()
        graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
        t = [0.0]

        def _fake_monotonic() -> float:
            t[0] += 0.01
            return t[0]

        est_nvml = _FakeNvml(
            graphs,
            lambda size: 495.0,
            lambda: t[0],
            util_fn=lambda size: None,
        )
        with (
            patch.object(power_probe, "_RankNvml", return_value=est_nvml),
            patch("torch.cuda.current_device", return_value=0),
            patch("torch.cuda.synchronize"),
            patch.object(power_probe.time, "monotonic", side_effect=_fake_monotonic),
        ):
            resolved_est = power_probe.apply_power_probe(
                cfg,
                graphs,
                _FakeDummyRequests(),
                _make_rm(_FakeKV(is_estimating=True, free_blocks=4096)),
                None,
                _mapping(),
            )
        self.assertFalse(resolved_est)
        self.assertEqual(cfg.cuda_graph_batch_sizes, LADDER)

        final_nvml = _FakeNvml(
            graphs,
            lambda size: 495.0 if size >= 64 else 320.0,
            lambda: t[0],
            util_fn=lambda size: 1.0,
        )
        with (
            patch.object(power_probe, "_RankNvml", return_value=final_nvml),
            patch("torch.cuda.current_device", return_value=0),
            patch("torch.cuda.synchronize"),
            patch.object(power_probe.time, "monotonic", side_effect=_fake_monotonic),
        ):
            resolved_final = power_probe.apply_power_probe(
                cfg,
                graphs,
                _FakeDummyRequests(),
                _make_rm(_FakeKV(is_estimating=False, free_blocks=4096)),
                None,
                _mapping(),
            )
        self.assertTrue(resolved_final)
        self.assertEqual(cfg.cuda_graph_batch_sizes, [1, 2, 4, 8, 16, 32])

    def test_relative_cutoff_skips_candidates_at_different_ctx_and_incomplete_ceiling(self) -> None:
        cfg = _make_config(sizes=[1, 2, 4])
        graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
        t = [0.0]

        def _fake_monotonic() -> float:
            t[0] += 0.02
            return t[0]

        # Incomplete ceiling residency ([1.0, None, None]) must not produce a relative cutoff.
        fake_windows = [
            {"pct": 0.70, "capped": 0.0, "util": util, "group": {}}
            for util in (1.0, None, None)
        ]
        fake_nvml = _FakeNvml(graphs, lambda size: 350.0, lambda: t[0])
        with (
            patch.object(power_probe, "_measure_window", side_effect=fake_windows),
            patch("torch.cuda.synchronize"),
            patch.object(power_probe.time, "monotonic", side_effect=_fake_monotonic),
        ):
            rel, c_ctx = power_probe._measure_ceiling(
                4,
                config=cfg,
                graphs=graphs,
                dummy_requests=_FakeDummyRequests(),
                resource_manager=_make_rm(_FakeKV(is_estimating=False)),
                nvml=fake_nvml,
                dist=None,
                mapping=_mapping(),
                target_ctx=512,
                tgp_cutoff=0.95,
                window_s=0.01,
            )
        self.assertIsNone(rel)
        self.assertIsNone(c_ctx)

        # Mismatched ctx: ceiling at ctx=256 (rel_cutoff=0.57) must not classify a ctx=512
        # batch drawing 65% of TGP as hot.
        nvml_65 = _FakeNvml(graphs, lambda size: 325.0, lambda: t[0], util_fn=lambda size: 1.0)
        with (
            patch("torch.cuda.synchronize"),
            patch.object(power_probe.time, "monotonic", side_effect=_fake_monotonic),
        ):
            state, measured_ctx = power_probe._measure_size(
                2,
                config=cfg,
                graphs=graphs,
                dummy_requests=_FakeDummyRequests(),
                resource_manager=_make_rm(_FakeKV(is_estimating=False)),
                nvml=nvml_65,
                dist=None,
                mapping=_mapping(),
                target_ctx=512,
                tgp_cutoff=0.95,
                window_s=0.01,
                relative_cutoff=0.57,
                ceiling_ctx=256,
            )
        self.assertEqual(measured_ctx, 512)
        self.assertEqual(state, "cold")

    def test_probe_batch_release_failure_aborts_before_retry_allocation(self) -> None:
        self._check_release_vote(after_measurement=False)

    def test_probe_batch_release_failure_after_measurement_stops_both_ranks(self) -> None:
        self._check_release_vote(after_measurement=True)

    def _check_release_vote(self, *, after_measurement: bool) -> None:
        for rank in (0, 1):
            with self.subTest(rank=rank):
                cfg = _make_config(sizes=[1, 2, 4])
                graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
                allocations = []
                local_batch = after_measurement or rank == 0
                votes = [(64.0, 64.0), (1.0, 1.0)]
                votes.append((float(local_batch), float(after_measurement)))
                if after_measurement:
                    votes.append((64.0, 64.0))
                votes.append((float(rank != 0), 0.0))

                class _Dummies(_FakeDummyRequests):
                    def create_uniform_decode_warmup_request(self, rm, size, draft_len, ctx):
                        allocations.append(size)
                        if local_batch:
                            return super().create_uniform_decode_warmup_request(
                                rm, size, draft_len, ctx
                            )
                        return None

                    @contextlib.contextmanager
                    def release_batch_context(self, batch, rm):
                        with super().release_batch_context(batch, rm) as released:
                            yield released
                        if rank == 0:
                            raise RuntimeError("release boom")

                class _VoteDist:
                    world_size = 2

                    def allreduce(self, val, op=None):
                        expected, result = votes.pop(0)
                        self_test.assertEqual(val, expected)
                        return result

                self_test = self
                reason = "release boom" if rank == 0 else "batch release failed on another rank"
                dummies = _Dummies()
                with self.assertRaisesRegex(RuntimeError, reason):
                    with power_probe._probe_batch(
                        4,
                        config=cfg,
                        graphs=graphs,
                        dummy_requests=dummies,
                        resource_manager=_make_rm(_FakeKV(is_estimating=False)),
                        dist=_VoteDist(),
                        mapping=_mapping(rank=rank),
                        target_ctx=64,
                    ) as probe:
                        self.assertTrue(after_measurement)
                        probe[0]()
                self.assertEqual(votes, [])
                self.assertEqual(allocations, [4])
                self.assertEqual(dummies.active, [])
                self.assertEqual(graphs.forward_sizes, [4] if after_measurement else [])

    def test_probe_batch_body_error_raises_locally_without_vote(self) -> None:
        cfg = _make_config(sizes=[1, 2, 4])
        graphs = _FakeGraphs(cfg.cuda_graph_batch_sizes)
        dummies = _FakeDummyRequests()
        votes = [(64.0, 64.0), (1.0, 1.0), (1.0, 1.0), (64.0, 64.0)]

        class _VoteDist:
            world_size = 2

            def allreduce(self, val, op=None):
                expected, result = votes.pop(0)
                self_test.assertEqual(val, expected)
                return result

        self_test = self
        with self.assertRaisesRegex(RuntimeError, "forward boom"):
            with power_probe._probe_batch(
                4,
                config=cfg,
                graphs=graphs,
                dummy_requests=dummies,
                resource_manager=_make_rm(_FakeKV(is_estimating=False)),
                dist=_VoteDist(),
                mapping=_mapping(),
                target_ctx=64,
            ) as probe:
                self.assertIsNotNone(probe)
                raise RuntimeError("forward boom")
        self.assertEqual(votes, [])
        self.assertEqual(dummies.active, [])

    def test_instant_sampler_reads_only_after_arm(self) -> None:
        reads: list[float] = []

        def _read() -> float:
            reads.append(400.0)
            return 400.0

        with power_probe._InstantPowerSampler(_read, period_s=60.0):
            pass
        self.assertEqual(reads, [])

        sampler = power_probe._InstantPowerSampler(_read, period_s=60.0)
        with sampler:
            sampler.arm()
        self.assertEqual(reads, [400.0])
        self.assertEqual(sampler.mean_w(), 400.0)

    def test_window_start_reads_follow_pre_window_vote(self) -> None:
        for use_instant in (False, True):
            with self.subTest(use_instant=use_instant):
                graphs = _FakeGraphs([16])
                events: list[str] = []
                t = [0.0]

                def _fake_monotonic() -> float:
                    t[0] += 0.01
                    return t[0]

                class _RecordingNvml(_FakeNvml):
                    def violation_snapshot(self):
                        events.append("snapshot")
                        return super().violation_snapshot()

                    def energy_j(self) -> float:
                        events.append("energy")
                        return super().energy_j()

                class _RecordingDist:
                    world_size = 2

                    def allreduce(self, val, op=None):
                        if op == ReduceOp.MIN:
                            events.append("vote")
                        if op == ReduceOp.SUM:
                            return val * self.world_size
                        return val

                def _instant_w() -> float:
                    events.append("instant")
                    return 400.0

                nvml = _RecordingNvml(graphs, lambda size: 400.0, lambda: t[0])
                nvml.use_instant = use_instant
                nvml.power_instant_w = _instant_w
                with (
                    patch("torch.cuda.synchronize"),
                    patch.object(power_probe.time, "monotonic", side_effect=_fake_monotonic),
                ):
                    power_probe._measure_window(
                        lambda: graphs.forward_sizes.append(16),
                        nvml=nvml,
                        dist=_RecordingDist(),
                        mapping=_mapping(),
                        window_s=0.01,
                    )
                first_vote = events.index("vote")
                start_read = "instant" if use_instant else "energy"
                self.assertGreater(events.index("snapshot"), first_vote)
                self.assertGreater(events.index(start_read), first_vote)

    def test_context_capacity_v2_uses_storage_statistics_not_inflated_free_blocks(
        self,
    ) -> None:
        # A 64-layer dense model coalesces into one life cycle, so get_num_free_blocks()
        # reports 64x the slots a sequence can actually claim.
        kv = _CoalescedV2Stub(
            total_slots=1387,
            available_slots=1386,
            max_util_for_resume=0.95,
            inflated_free_blocks=1387 * 64,
        )
        # max_unavail=1317, usable=1316; the last request resumes with batch-1 already placed.
        self.assertEqual(power_probe._context_capacity(kv, 2048, 1, 0), 0)
        self.assertEqual(power_probe._context_capacity(kv, 1344, 1, 0), 0)
        self.assertEqual(power_probe._context_capacity(kv, 1317, 1, 0), 32)
        self.assertEqual(power_probe._context_capacity(kv, 1318, 1, 0), 0)
        sizes = [512, 1024, 1317, 1344, 2048]
        self.assertEqual(power_probe._feasible_top(sizes, kv, 1, 0, None, _mapping()), 1317)

        # max_unavail=95, usable=94. Disagg completion reserves the whole batch up front.
        kv_normal = _CoalescedV2Stub(total_slots=100, available_slots=99)
        kv_disagg = _CoalescedV2Stub(total_slots=100, available_slots=99, reserves_disagg=True)
        self.assertEqual(power_probe._context_capacity(kv_normal, 95, 1, 0), 32)
        self.assertEqual(power_probe._context_capacity(kv_normal, 96, 1, 0), 0)
        self.assertEqual(power_probe._context_capacity(kv_disagg, 95, 1, 0), 0)
        self.assertEqual(power_probe._context_capacity(kv_disagg, 94, 1, 0), 32)

        kv_mapper = _CoalescedV2Stub(
            total_slots=1000, available_slots=1000, max_util_for_resume=1.0, free_mapper_slots=12
        )
        self.assertEqual(power_probe._context_capacity(kv_mapper, 16, 1, 0), 0)
        self.assertEqual(power_probe._context_capacity(kv_mapper, 12, 1, 0), 83 * 32)

        # 10 slots per domain; batch=11 places ceil(11/2)=6 sequences on domain 0.
        kv_domains = _CoalescedV2Stub(
            total_slots=20, available_slots=20, max_util_for_resume=1.0, num_locality_domains=2
        )
        self.assertEqual(power_probe._context_capacity(kv_domains, 11, 1, 0), 32)
        self.assertEqual(power_probe._context_capacity(kv_domains, 21, 1, 0), 0)

    def test_context_capacity_v2_counts_windowed_recurrent_and_draft_life_cycles(self) -> None:
        buf = BufferConfig(role="key", size=1024)
        layers = [
            AttentionLayerConfig(
                layer_id=0, buffers=[buf], sliding_window_size=128, num_sink_tokens=32
            ),
            AttentionLayerConfig(layer_id=1, buffers=[buf]),
            SsmLayerConfig(layer_id=2, buffers=[buf]),
        ]
        # The fourth life cycle has no layer group, like a trailing request region.
        kv = _CoalescedV2Stub(
            total_slots=200,
            available_slots=200,
            layers=layers,
            layer_groups=((0,), (1,), (2,)),
            pool_indices=[0, 0, 0, 0],
            max_util_for_resume=1.0,
        )
        # 20 slots per sequence. At 416 tokens: full 13 + window 5 + recurrent 1 + region 1.
        self.assertEqual(power_probe._context_capacity(kv, 10, 1, 0), 416)

        draft_kv = _CoalescedV2Stub(total_slots=20, available_slots=20, max_util_for_resume=1.0)
        self.assertEqual(power_probe._context_capacity(kv, 10, 1, 0, draft_kv), 64)
        sizes = [16, 20, 32]
        self.assertEqual(power_probe._feasible_top(sizes, kv, 1, 0, None, _mapping()), 32)
        self.assertEqual(
            power_probe._feasible_top(sizes, kv, 1, 0, None, _mapping(), draft_kv), 20
        )

    def test_expects_completion_reservation_cleared_when_final_derives_windows(self) -> None:
        prop = KVCacheManagerV2.expects_completion_reservation.fget
        stub = NS(_expects_completion_reservation=True, final_derives_attention_windows=False)
        self.assertTrue(prop(stub))
        stub.final_derives_attention_windows = True
        self.assertFalse(prop(stub))


if __name__ == "__main__":
    unittest.main()

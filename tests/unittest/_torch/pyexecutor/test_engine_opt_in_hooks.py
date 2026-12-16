# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Engine behaviour a model opts into through RuntimeHooks: each one is off for a model that declares
nothing, and does what its field says when declared. Device-free: the engine objects are built without
their constructors and given only the state the code under test reads."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.distributed import ops as distributed_ops
from tensorrt_llm._torch.pyexecutor import runtime_hooks as runtime_hooks_module
from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kvcm2
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor, _arm_runtime_opt_ins
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
from tensorrt_llm._torch.pyexecutor.sampler.ops import flashinfer as sampler_flashinfer
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import DefaultADPRouter
from tensorrt_llm._torch.pyexecutor.scheduler.rank_state import RankState
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler
from tensorrt_llm._torch.speculative import interface as spec_interface
from tensorrt_llm._torch.speculative.interface import SpecMetadata

pytestmark = pytest.mark.cpu_only

_NEW_FIELDS = (
    "adp_fetch_after_launch",
    "kv_send_slice_deadline_s",
    "kv_gpu_phys_piece_max_mib",
    "lean_request_admission",
    "ctx_srpt_max_wait_passes",
    "adp_resize_guard",
    "kv_send_reap",
    "adp_group_sampling_agreement",
    "spec_slot_ids_changed_only",
    "allreduce_size_heuristic",
    "kv_estimation_without_host_tier",
    "no_mix_steps",
    "no_mix_decode_interval",
)


def test_the_new_fields_default_to_off():
    hooks = runtime_hooks_module.DEFAULT_RUNTIME_HOOKS
    for name in _NEW_FIELDS:
        assert not getattr(hooks, name), name


# ---- adp_resize_guard ----------------------------------------------------------------------------


def _guarded_manager() -> KVCacheManagerV2:
    manager = object.__new__(KVCacheManagerV2)
    manager.is_draft = False
    manager.enable_generation_resize_guard()
    return manager


@pytest.mark.parametrize(
    "history, new_capacity, new_history, expected, counts",
    [
        (20, 36, 30, (36, 30, False), (0, 0)),  # Fits: unchanged.
        (25, 36, 20, (36, 25, False), (1, 0)),  # History behind the live one: raised to it.
        (20, 30, 35, (None, 35, False), (1, 0)),  # Shrink below the history: capacity kept.
        (20, 30, 45, (30, 45, True), (0, 1)),  # Cache shorter than the history: skipped.
    ],
)
def test_the_resize_guard_clamps_or_skips_an_update_that_does_not_fit(
    history, new_capacity, new_history, expected, counts
):
    manager = _guarded_manager()
    cache = SimpleNamespace(capacity=40, history_length=history)
    request = SimpleNamespace(py_request_id=7, is_dummy_request=False)

    assert manager._guard_generation_resize(request, cache, new_capacity, new_history) == expected
    assert (
        manager._resize_guard_counts["clamped"],
        manager._resize_guard_counts["skipped"],
    ) == counts


# ---- kv_send_reap --------------------------------------------------------------------------------


def _reap_executor(armed: bool) -> PyExecutor:
    executor = object.__new__(PyExecutor)
    executor._kv_send_reap = armed
    executor.kv_cache_transceiver = object()
    executor._pending_transfer_responses = [object()]
    executor._pending_response_terminations = [object(), object()]
    executor.disagg = SimpleNamespace(_pending_timed_out_requests=[object()])
    executor.async_transfer_manager = SimpleNamespace(
        requests_in_transfer=lambda: {1: object(), 2: object(), 3: object()}
    )
    return executor


@pytest.mark.parametrize("armed, expected", [(False, 0), (True, 1 + 2 + 1 + 3)])
def test_in_flight_sends_and_buffered_responses_count_only_with_the_opt_in(armed, expected):
    assert _reap_executor(armed)._num_inflight_kv_sends() == expected


def test_the_rank_state_counts_in_flight_sends_as_retiring():
    router = object.__new__(DefaultADPRouter)
    router.exclude_retiring_requests = False
    router.dist = SimpleNamespace(has_cp_helix=False)
    router.create_rank_state = lambda active, new: RankState(rank=0)

    state = router._build_local_rank_state([], None, None, 0, num_inflight_kv_sends=4)

    assert state.num_retiring_requests == 4


# ---- spec_slot_ids_changed_only ------------------------------------------------------------------


def _slot_metadata(monkeypatch, changed_only: bool):
    copies = []
    monkeypatch.setattr(
        spec_interface.step_inputs, "copy_metadata_", lambda dst, src: copies.append(src.tolist())
    )
    metadata = object.__new__(SpecMetadata)
    metadata.batch_slot_ids = torch.zeros(8, dtype=torch.long)
    metadata.slot_ids_changed_only = changed_only
    metadata._batch_slot_ids_last = [None, None]
    return metadata, copies


def test_unchanged_slot_ids_are_not_copied_again_with_the_opt_in(monkeypatch):
    metadata, copies = _slot_metadata(monkeypatch, changed_only=True)
    metadata._upload_batch_slot_ids([3, 1])
    metadata._upload_batch_slot_ids([3, 1])
    metadata._upload_batch_slot_ids([3, 1, 4])
    # A new buffer (another graph view's allocation) is written even with the same ids.
    metadata.batch_slot_ids = torch.zeros(8, dtype=torch.long)
    metadata._upload_batch_slot_ids([3, 1, 4])

    assert copies == [[3, 1], [3, 1, 4], [3, 1, 4]]


# ---- allreduce_size_heuristic --------------------------------------------------------------------


def test_the_allreduce_heuristic_is_armed_only_by_the_opt_in(monkeypatch):
    monkeypatch.setattr(distributed_ops, "_ALLREDUCE_SIZE_HEURISTIC", False)

    _arm_runtime_opt_ins(RuntimeHooks())
    assert distributed_ops._ALLREDUCE_SIZE_HEURISTIC is False
    _arm_runtime_opt_ins(RuntimeHooks(allreduce_size_heuristic=True))
    assert distributed_ops._ALLREDUCE_SIZE_HEURISTIC is True


# ---- no_mix_steps --------------------------------------------------------------------------------


def _no_mix_scheduler(interval: int = 0) -> KVCacheV2Scheduler:
    scheduler = object.__new__(KVCacheV2Scheduler)
    scheduler.remote_tail_phase = None
    scheduler._no_mix = True
    scheduler._no_mix_decode_interval = interval
    scheduler._no_mix_interval_remaining = 0
    return scheduler


def test_a_pass_with_context_and_generation_runs_context_first():
    scheduler = _no_mix_scheduler()
    ctx, gen = [object()], [object()]

    assert scheduler._no_mix_pre_phase2(ctx, gen, None) == (True, ctx)
    assert scheduler._no_mix_pre_phase2(ctx, [], None) == (False, ctx)
    assert scheduler._no_mix_pre_phase2([], gen, None) == (False, [])
    # A remote-tail phase keeps its own separation.
    assert scheduler._no_mix_pre_phase2(ctx, gen, "remote") == (False, ctx)


def test_the_decode_interval_holds_context_back():
    scheduler = _no_mix_scheduler(interval=1)
    scheduler._no_mix_interval_remaining = 1
    ctx, gen = [object()], [object()]

    assert scheduler._no_mix_pre_phase2(ctx, gen, None) == (False, [])
    assert scheduler._no_mix_interval_remaining == 0
    assert scheduler._no_mix_pre_phase2(ctx, gen, None) == (True, ctx)


# ---- compute-probs override ----------------------------------------------------------------------


def test_the_compute_probs_override_takes_or_declines(monkeypatch):
    logits = torch.zeros(2, 4)
    temperatures = torch.ones(2)
    top_p = torch.ones(2)
    stock = torch.full((2, 4), 0.25)
    monkeypatch.setattr(sampler_flashinfer, "_softmax", lambda logits, temperature: stock)
    monkeypatch.setattr(sampler_flashinfer, "_top_p_renorm_probs", lambda probs, top_p: probs)
    fused = torch.full((2, 4), 0.5)
    try:
        sampler_flashinfer.set_compute_probs_override(lambda *args: fused)
        assert (
            sampler_flashinfer.compute_probs_from_logits_op(logits, temperatures, None, top_p)
            is fused
        )
        sampler_flashinfer.set_compute_probs_override(lambda *args: None)
        assert (
            sampler_flashinfer.compute_probs_from_logits_op(logits, temperatures, None, top_p)
            is stock
        )
    finally:
        sampler_flashinfer.set_compute_probs_override(None)
    assert sampler_flashinfer._COMPUTE_PROBS_OVERRIDE is None


# ---- kv_gpu_phys_piece_max_mib -------------------------------------------------------------------


def test_the_gpu_piece_cap_follows_the_native_rule(monkeypatch):
    monkeypatch.setattr(kvcm2, "_GPU_PHYS_PIECE_MAX_EXPONENT", None)
    quota = 70 << 30
    kvcm2.set_gpu_phys_piece_max_mib(512)
    assert kvcm2._gpu_alloc_granularity(quota) == 128 << 20
    kvcm2.set_gpu_phys_piece_max_mib(None)
    assert kvcm2._gpu_alloc_granularity(quota) == 32 << 20
    with pytest.raises(ValueError):
        kvcm2.set_gpu_phys_piece_max_mib(48)


# ---- adp_fetch_after_launch ----------------------------------------------------------------------


def _early_fetch_executor(opted_in: bool = True, **overrides) -> PyExecutor:
    executor = object.__new__(PyExecutor)
    executor._adp_fetch_after_launch_opted_in = opted_in
    executor._adp_early_fetch = None
    executor.enable_attention_dp = True
    executor.dist = SimpleNamespace(cp_size=1, rank=0)
    executor.kv_connector_manager = None
    executor._enable_remote_tail_adp = False
    executor._packed_sync_enabled = False
    executor._postlaunch_build = False
    for name, value in overrides.items():
        setattr(executor, name, value)
    return executor


@pytest.mark.parametrize(
    "opted_in, overrides, armed",
    [
        (False, {}, False),
        (True, {}, True),
        (True, {"kv_connector_manager": object()}, False),
        (True, {"_packed_sync_enabled": True}, False),
        (True, {"_postlaunch_build": True}, False),
    ],
)
def test_the_early_fetch_is_armed_only_where_safe(opted_in, overrides, armed):
    assert _early_fetch_executor(opted_in, **overrides)._adp_early_fetch_armed() is armed


def test_the_early_fetch_hands_its_requests_and_counts_to_the_next_schedule():
    executor = _early_fetch_executor()
    dummy = SimpleNamespace(is_attention_dp_dummy=True)
    running = SimpleNamespace(is_attention_dp_dummy=False)
    executor.active_requests = [running, dummy]
    executor.num_fetch_requests = 10
    executor.num_fetch_requests_cur_rank = 4
    fetched = [object(), object()]
    seen_active = []

    def fetch():
        seen_active.append(list(executor.active_requests))
        executor.num_fetch_requests += 2
        executor.num_fetch_requests_cur_rank += 1
        return fetched

    executor._fetch_and_activate_new_requests = fetch

    executor._adp_fetch_after_launch()

    # The pad dummy is set aside during the fetch and stays last.
    assert seen_active == [[running]]
    assert executor.active_requests == [running, dummy]
    # The counters advance only when the requests are scheduled.
    assert (executor.num_fetch_requests, executor.num_fetch_requests_cur_rank) == (10, 4)
    assert executor._adp_fetched_early

    assert executor._take_adp_early_fetch() == fetched
    assert (executor.num_fetch_requests, executor.num_fetch_requests_cur_rank) == (12, 5)
    assert not executor._adp_fetched_early and executor._take_adp_early_fetch() == []

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Engine behaviour a model opts into through RuntimeHooks.

Each item is off for a model that declares nothing and does what its field says when declared. Device-free: the
engine objects are built without their constructors and given only the state the code under test reads.
"""

from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.pyexecutor import py_executor as py_executor_module
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.metadata import (
    check_adp_group_sampling_agreement,
)
from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kvcm2
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor, _num_inflight_kv_sends
from tensorrt_llm._torch.pyexecutor.sampler.ops import flashinfer as sampler_flashinfer
from tensorrt_llm._torch.speculative import interface as spec_interface
from tensorrt_llm._torch.speculative.dflash import DFlashWorker
from tensorrt_llm._torch.speculative.interface import SpecMetadata, SpecWorkerBase

pytestmark = pytest.mark.cpu_only


# ---- kv_send_reap --------------------------------------------------------------------------------


def _reap_executor(armed: bool) -> PyExecutor:
    executor = object.__new__(PyExecutor)
    executor._kv_send_reap = armed
    executor.kv_cache_transceiver = object()
    executor._pending_transfer_responses = [object()]
    executor._pending_response_terminations = [object(), object()]
    executor._disagg_coordinator = SimpleNamespace(_pending_timed_out_requests=[object()])
    executor.async_transfer_manager = SimpleNamespace(
        requests_in_transfer=lambda: {1: object(), 2: object(), 3: object()}
    )
    return executor


@pytest.mark.parametrize("armed, expected", [(False, 0), (True, 1 + 2 + 1 + 3)])
def test_in_flight_sends_and_buffered_responses_count_only_with_the_opt_in(armed, expected):
    assert _num_inflight_kv_sends(_reap_executor(armed)) == expected


def test_an_executor_stand_in_without_the_flag_counts_no_sends():
    assert _num_inflight_kv_sends(SimpleNamespace(kv_cache_transceiver=object())) == 0


# ---- spec_slot_ids_changed_only ------------------------------------------------------------------


def _slot_metadata(monkeypatch, changed_only: bool):
    """Slot-id metadata whose copies are recorded: (ids, unchanged, on_drop) per call."""
    copies = []

    def copy(site, dst, src, *, unchanged=False, on_drop=None):
        copies.append((src.tolist(), unchanged, on_drop))
        return not unchanged

    monkeypatch.setattr(spec_interface.device_copy, "copy", copy)
    metadata = object.__new__(SpecMetadata)
    metadata.batch_slot_ids = torch.zeros(8, dtype=torch.long)
    metadata.slot_ids_changed_only = changed_only
    metadata._batch_slot_ids_last = [None, None]
    return metadata, copies


def _issued(copies):
    return [ids for ids, unchanged, _ in copies if not unchanged]


@pytest.mark.parametrize("changed_only", [False, True])
def test_unchanged_slot_ids_are_passed_as_unchanged_only_with_the_opt_in(monkeypatch, changed_only):
    metadata, copies = _slot_metadata(monkeypatch, changed_only=changed_only)
    metadata._upload_batch_slot_ids([3, 1])
    metadata._upload_batch_slot_ids([3, 1])
    metadata._upload_batch_slot_ids([3, 1, 4])
    # A new buffer (another graph view's allocation) is written even with the same ids.
    metadata.batch_slot_ids = torch.zeros(8, dtype=torch.long)
    metadata._upload_batch_slot_ids([3, 1, 4])

    if changed_only:
        assert _issued(copies) == [[3, 1], [3, 1, 4], [3, 1, 4]]
    else:
        # Without the opt-in the copy is the stock one: no assertion, no drop callback.
        assert copies == [(ids, False, None) for ids in ([3, 1], [3, 1], [3, 1, 4], [3, 1, 4])]


def test_slot_ids_of_a_dropped_copy_are_copied_again(monkeypatch):
    metadata, copies = _slot_metadata(monkeypatch, changed_only=True)
    metadata._upload_batch_slot_ids([3, 1])
    # The step failed and the copy plan dropped the merged copy before issuing it.
    copies[0][2]()
    metadata._upload_batch_slot_ids([3, 1])
    metadata._upload_batch_slot_ids([3, 1])

    assert _issued(copies) == [[3, 1], [3, 1]]


# ---- block verification override -----------------------------------------------------------------


def test_the_block_verify_override_gets_the_gathered_rows_or_declines(monkeypatch):
    stock = (torch.tensor([[1, 2, 0]]), torch.tensor([2]))
    monkeypatch.setattr(spec_interface, "counter_uniforms", lambda seed, offset, num_drafts: None)
    monkeypatch.setattr(spec_interface, "block_verify", lambda *args, **kwargs: stock)
    sampler = object()
    seen = []
    handled = (torch.tensor([[3, 0, 0]]), torch.tensor([0]))
    worker = SimpleNamespace(
        _block_verify_emitted_sampler=lambda spec_metadata, seed, offset: sampler,
        _block_verify_override=lambda *args: seen.append(args) or handled,
    )
    draft_tokens = torch.zeros(2, 2, dtype=torch.int32)
    draft_probs, target_probs = torch.zeros(2, 2, 3), torch.zeros(2, 3, 3)
    seed, offset = torch.zeros(2), torch.ones(2)
    args = (None, draft_tokens, draft_probs, target_probs, seed, offset)

    assert SpecWorkerBase._block_verify(worker, *args) is handled
    (call,) = seen
    expected = (draft_probs, None, draft_tokens, target_probs, seed, offset, sampler)
    assert len(call) == len(expected) and all(a is b for a, b in zip(call, expected))

    worker._block_verify_override = lambda *args: None
    assert SpecWorkerBase._block_verify(worker, *args) is stock


class _HookHost(torch.nn.Module):
    """A module with the worker's class defaults for the hooks, so a registered submodule would be shadowed."""

    _spec_tail = None
    _force_accept_override = None
    _block_verify_override = None


class _ModuleHook(torch.nn.Module):
    def forward(self, *args):
        return None


@pytest.mark.parametrize(
    "install, name",
    [
        (SpecWorkerBase.enable_spec_tail, "_spec_tail"),
        (SpecWorkerBase.enable_force_accept_override, "_force_accept_override"),
        (SpecWorkerBase.enable_block_verify_override, "_block_verify_override"),
    ],
)
def test_module_and_plain_hooks_are_installed_and_cleared_without_registration(install, name):
    host = _HookHost()
    for hook in (_ModuleHook(), lambda *args: None):
        assert install(host, hook) is True
        assert getattr(host, name) is hook
        assert list(host.children()) == []
        assert install(host, None) is False
        assert getattr(host, name) is None


_DRAFTER_HOOKS = (
    (DFlashWorker.enable_fused_norm_mxfp8, "_dflash_norm_mxfp8"),
    (DFlashWorker.enable_drafter_mlp, "_dflash_mlp"),
    (DFlashWorker.enable_residual_clone, "_dflash_residual_clone"),
    (DFlashWorker.enable_fused_qkv_norm_rope_append, "_dflash_fused_qkv_norm_rope_append"),
    (DFlashWorker.enable_block_attention, "_dflash_block_attention"),
    (DFlashWorker.enable_decode_merge, "_dflash_decode_merge"),
)


class _DrafterHost(torch.nn.Module):
    """A draft model with the drafter's class defaults for the hooks DFlashWorker installs on it."""

    _dflash_norm_mxfp8 = None
    _dflash_mlp = None
    _dflash_residual_clone = None
    _dflash_fused_qkv_norm_rope_append = None
    _dflash_block_attention = None
    _dflash_decode_merge = None


class _DFlashWorkerHost(torch.nn.Module):
    """A module with DFlashWorker's class defaults for the hooks it holds itself."""

    _target_rows_projection = None
    _fused_prep_fold = None


@pytest.mark.parametrize(
    "install, name, on_drafter",
    [
        *((install, name, True) for install, name in _DRAFTER_HOOKS),
        (DFlashWorker.enable_target_rows_projection, "_target_rows_projection", False),
        (DFlashWorker.enable_fused_prep_fold, "_fused_prep_fold", False),
    ],
)
def test_dflash_module_and_plain_hooks_are_installed_and_cleared_without_registration(
    install, name, on_drafter
):
    worker, drafter = _DFlashWorkerHost(), _DrafterHost()
    host = drafter if on_drafter else worker
    args = (worker, drafter) if on_drafter else (worker,)
    for hook in (_ModuleHook(), lambda *args: None):
        assert install(*args, hook) is True
        assert getattr(host, name) is hook
        assert list(host.children()) == []
        assert install(*args, None) is False
        assert getattr(host, name) is None


# ---- lean_request_admission ----------------------------------------------------------------------


@pytest.mark.parametrize("lean", [False, True])
def test_admission_checks_the_token_range_in_one_pass_only_with_the_opt_in(lean):
    executor = object.__new__(PyExecutor)
    executor._num_embeddings = 100
    executor._lean_request_admission = lean
    executor.model_engine = SimpleNamespace(
        model=Mock(spec=py_executor_module.DecoderModelForCausalLM)
    )
    request = Mock(py_end_id=None, py_prompt_token_bound=None, py_multimodal_data=None)
    request.check_token_id_range.return_value = False

    with pytest.raises(ValueError, match="Token ID out of range"):
        executor._validate_token_id_range(request)

    expected_kwargs = {"single_pass": True} if lean else {}
    request.check_token_id_range.assert_called_once_with(100, **expected_kwargs)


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


# ---- adp_group_sampling_agreement ----------------------------------------------------------------


@pytest.mark.parametrize(
    "hook, attention_dp, max_concurrency, refused",
    [
        (False, True, 4, False),
        (True, True, None, False),
        (True, True, 4, True),
    ],
)
def test_group_sampling_agreement_is_refused_with_a_per_rank_speculation_switch(
    hook, attention_dp, max_concurrency, refused
):
    mapping = SimpleNamespace(enable_attention_dp=attention_dp)
    spec_config = SimpleNamespace(max_concurrency=max_concurrency)

    if refused:
        with pytest.raises(ValueError, match="max_concurrency"):
            check_adp_group_sampling_agreement(hook, mapping, spec_config)
    else:
        check_adp_group_sampling_agreement(hook, mapping, spec_config)
    check_adp_group_sampling_agreement(hook, mapping, None)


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
    executor.canceled_req_ids = []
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


def test_rebinding_resources_with_a_connector_disarms_the_early_fetch(monkeypatch):
    executor = _early_fetch_executor()
    assert executor._adp_early_fetch_armed() is True
    executor._closed = False
    executor._resources_released = True
    executor._event_loop_error = None
    executor._fatal_error = None
    executor._perf_metrics = Mock()
    monkeypatch.setattr(py_executor_module, "moe_warmup_placement_restart", Mock())

    def bind(resources):
        executor.kv_connector_manager = resources.kv_connector_manager

    executor._initialize_execution = bind
    executor.rebind_resources(SimpleNamespace(kv_connector_manager=object()))

    assert executor._adp_early_fetch_armed() is False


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
        # The fetch runs flagged as the early fetch, which keeps it off the idle wait.
        assert executor._adp_fetching_after_launch is True
        executor.num_fetch_requests += 2
        executor.num_fetch_requests_cur_rank += 1
        executor.active_requests.extend(fetched)
        return fetched

    executor._fetch_and_activate_new_requests = fetch

    executor._adp_fetch_after_launch()

    # The pad dummy is set aside during the fetch and stays last.
    assert seen_active == [[running]]
    assert executor.active_requests == [running, *fetched, dummy]
    # The counters advance only when the requests are scheduled.
    assert (executor.num_fetch_requests, executor.num_fetch_requests_cur_rank) == (10, 4)
    assert executor._adp_fetched_early and executor._adp_fetching_after_launch is False

    assert executor._take_adp_early_fetch() == fetched
    assert (executor.num_fetch_requests, executor.num_fetch_requests_cur_rank) == (12, 5)
    assert not executor._adp_fetched_early and executor._take_adp_early_fetch() == []


def test_requests_failed_after_the_early_fetch_are_not_scheduled():
    executor = _early_fetch_executor()
    live, failed = object(), object()
    executor.active_requests = []
    executor.num_fetch_requests = 0
    executor.num_fetch_requests_cur_rank = 0

    def fetch():
        executor.num_fetch_requests += 2
        executor.num_fetch_requests_cur_rank += 2
        executor.active_requests.extend([live, failed])
        return [live, failed]

    executor._fetch_and_activate_new_requests = fetch
    executor._adp_fetch_after_launch()
    # The step's error handling fails one of them, taking it out of the active requests.
    executor.active_requests.remove(failed)

    assert executor._take_adp_early_fetch() == [live]
    assert (executor.num_fetch_requests, executor.num_fetch_requests_cur_rank) == (2, 2)


def test_the_early_fetch_leaves_context_cancellations_for_the_next_schedule():
    """A cancellation the early fetch picks up for a context-only request waits for the next schedule.

    There the disaggregated cancellation also removes the request's wait for its generation peer. Other
    cancellations stay for this iteration's handling.
    """
    executor = _early_fetch_executor()
    context = SimpleNamespace(
        is_attention_dp_dummy=False, is_context_only_request=True, is_child=False, py_request_id=7
    )
    generation = SimpleNamespace(
        is_attention_dp_dummy=False, is_context_only_request=False, is_child=False, py_request_id=8
    )
    executor.active_requests = [context, generation]
    executor.canceled_req_ids = [3]
    executor.num_fetch_requests = 0
    executor.num_fetch_requests_cur_rank = 0

    def fetch():
        executor.canceled_req_ids.extend([7, 8])
        return []

    executor._fetch_and_activate_new_requests = fetch
    executor._adp_fetch_after_launch()

    assert executor.canceled_req_ids == [3, 8]
    executor._take_adp_early_fetch()
    assert executor.canceled_req_ids == [3, 8, 7]
    assert executor._adp_early_cancel_ids == []


# ---- adp_fetch_after_launch: recoverable errors ----------------------------------------------------


def _request(request_id):
    return SimpleNamespace(
        py_request_id=request_id,
        is_child=False,
        parent_request_id=None,
        py_client_id=None,
        context_remaining_length=0,
        py_sequence_group=None,
    )


def _error_executor(active, early):
    executor = Mock(
        enable_attention_dp=False,
        kv_connector_manager=None,
        _fatal_error=None,
        active_requests=list(active),
        _adp_early_requests=list(early),
        _pending_transfer_responses=[],
        _pending_response_terminations=[],
    )
    executor._early_fetched_ids = MethodType(PyExecutor._early_fetched_ids, executor)
    executor._publish_responses_and_terminate = MethodType(
        PyExecutor._publish_responses_and_terminate, executor
    )
    executor._transfer_owns_request_blocks.return_value = False
    executor._held_transfer_failures.return_value = {}
    executor._ended_sequence_groups.return_value = {}
    return executor


@pytest.mark.parametrize("early_fetched", [False, True])
def test_an_unscoped_recoverable_error_leaves_early_fetched_arrivals_schedulable(early_fetched):
    failed = [_request(11), _request(12)]
    arrival = _request(13)
    executor = _error_executor([*failed, arrival], [arrival] if early_fetched else [])

    PyExecutor._handle_errors(executor, "sampler failed", charge_budget=False)

    terminated = [call.args[0] for call in executor._terminate_request.call_args_list]
    if early_fetched:
        assert terminated == failed
        assert executor.active_requests == [arrival]
    else:
        assert terminated == [*failed, arrival]
        assert executor.active_requests == []

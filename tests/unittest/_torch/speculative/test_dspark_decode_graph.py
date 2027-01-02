# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import gc
from types import MethodType, SimpleNamespace
from typing import cast
from unittest.mock import Mock, call

import pytest
import torch
from torch._subclasses import FakeTensorMode
from triton.errors import TritonError

from tensorrt_llm._torch.memory_buffer_utils import Buffers
from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDAGraphRunner
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner import DecoderRunner
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.multistep_decode import MultistepDecode
from tensorrt_llm._torch.pyexecutor.multistep_decode_graph import (
    DecodeGraphInputs,
    DecodeGraphOutputs,
    MultistepDecodeGraph,
)
from tensorrt_llm._torch.pyexecutor.py_executor import BatchState, PyExecutor
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler, ScheduleAction
from tensorrt_llm._torch.speculative.interface import NONFINITE_REQUEST_FLAGS_KEY
from tensorrt_llm._torch.speculative.spec_sampler_base import SampleStateSpec, SpecSampler


def _request():
    return SimpleNamespace(
        py_request_id=4,
        is_child=False,
        is_dummy=False,
        streaming=False,
        py_end_id=-1,
        py_stop_words_list=[],
        py_return_generation_logits=False,
        py_return_log_probs=False,
        py_additional_outputs=[],
        py_spec_sampling_params=SimpleNamespace(is_greedy=True),
        state=LlmRequestState.GENERATION_IN_PROGRESS,
    )


def _engine():
    graphs = SimpleNamespace(
        enabled=True, supported_batch_sizes=[1], config=SimpleNamespace(use_mrope=False)
    )
    return SimpleNamespace(
        model_engine=SimpleNamespace(cuda_graph_runner=graphs, spec_config=None),
        dist=SimpleNamespace(rank=0, tp_size=1, world_size=1),
        _execution_config=SimpleNamespace(max_batch_size=1),
        disable_overlap_scheduler=False,
        enable_attention_dp=False,
        scheduler=Mock(spec=KVCacheV2Scheduler),
        sampler=Mock(spec=SpecSampler, spec_step_fold=None),
        draft_kv_cache_manager=None,
        kv_cache_transceiver=None,
        kv_connector_manager=None,
        guided_decoder=None,
        enable_kv_cache_events=False,
        speculation_gate=None,
        enable_iter_perf_stats=False,
        perf_manager=SimpleNamespace(enabled=False),
    )


@pytest.mark.parametrize("gate", ["iteration", "metrics", "draft", "batch"])
@pytest.mark.cpu_only
def test_multistep_resolves_capture_and_execution_together(gate):
    engine = _engine()
    graphs = engine.model_engine.cuda_graph_runner
    assert MultistepDecode.configure(cast(PyExecutor, engine), True) is not None
    assert graphs.multistep_enabled
    if gate == "iteration":
        engine.enable_iter_perf_stats = True
    elif gate == "metrics":
        engine.perf_manager.enabled = True
    elif gate == "draft":
        engine.draft_kv_cache_manager = object()
    else:
        engine._execution_config.max_batch_size = 2
    assert MultistepDecode.configure(cast(PyExecutor, engine), True) is None
    assert not graphs.multistep_enabled


@pytest.mark.cpu_only
def test_multistep_mismatched_flags_disable_both_ranks_before_capture():
    for rank in range(2):
        engine = _engine()
        vote = Mock(return_value=torch.tensor([[0, 0], [1, 1]]))
        engine.dist = SimpleNamespace(rank=rank, tp_size=2, world_size=2, tp_allgather_int64=vote)
        assert MultistepDecode.configure(cast(PyExecutor, engine), bool(rank)) is None
        vote.assert_called_once_with([rank, rank], prefer_cpu=True)
        assert not engine.model_engine.cuda_graph_runner.multistep_enabled


@pytest.mark.parametrize("can_queue", [False, True])
@pytest.mark.parametrize("field", ["eos", "streaming", "sampling"])
@pytest.mark.cpu_only
def test_multistep_skips_votes_for_ineligible_previous_request(can_queue, field):
    request = _request()
    request.py_end_id = 2 if field == "eos" else -1
    request.streaming = field == "streaming"
    request.py_spec_sampling_params.is_greedy = field != "sampling"
    engine = _engine()
    engine.previous_batch = SimpleNamespace(
        multistep_prefix=(),
        sample_state=SimpleNamespace(requests=[request]),
        scheduled_requests=SimpleNamespace(context_requests=[]),
    )
    policy = MultistepDecode()
    policy.reserve = Mock()
    assert policy.admit(cast(PyExecutor, engine), Mock(), can_queue) == (can_queue, 0)
    policy.reserve.assert_not_called()
    assert not policy.retry_pending


@pytest.mark.cpu_only
@pytest.mark.parametrize("pending", [False, True])
def test_multistep_launch_orders_store_wait_replay_and_sampling(monkeypatch, pending):
    engine = _engine()
    engine.max_draft_len = 5
    engine.canceled_req_ids = set()
    engine.dist.tp_allgather_int64 = Mock(return_value=torch.tensor([[1], [1]]))
    trace = Mock()
    stream = Mock(wait_event=trace.wait_event)
    monkeypatch.setattr(torch.cuda, "current_stream", Mock(return_value=stream))
    chain = Mock(replay=trace.replay)
    engine.model_engine.prepare_multistep_decode = Mock(return_value=chain)
    engine.sampler.multistep_samples = trace.multistep_samples
    samples = [Mock() for _ in range(MultistepDecode.FOLLOWUPS)]
    trace.multistep_samples.return_value = samples
    event = object() if pending else None
    first = Mock(spec=SampleStateSpec, runtime_draft_len=5, device=Mock(stores_ready=event))
    outputs = {"new_tokens": object()}

    result = MultistepDecode.launch(cast(PyExecutor, engine), _request(), outputs, first, 42)

    engine.dist.tp_allgather_int64.assert_called_once_with([1], prefer_cpu=True)
    assert result is samples
    assert trace.mock_calls == [
        *([call.wait_event(event)] if pending else []),
        call.replay(),
        call.multistep_samples(first, chain.rows, outputs, chain.accepted_total),
    ]


@pytest.mark.cpu_only
@pytest.mark.parametrize("local_failure", [False, True])
def test_multistep_parent_vote_failure_releases_without_replay(local_failure):
    request = _request()
    chain = Mock()
    engine = _engine()
    engine.model_engine.prepare_multistep_decode = Mock(return_value=chain)
    if local_failure:
        engine.model_engine.prepare_multistep_decode.side_effect = TritonError("Compile failed")
    engine.max_draft_len = 5
    engine.canceled_req_ids = set()
    engine.dist.tp_allgather_int64 = Mock(return_value=torch.tensor([[0], [1]]))
    engine.kv_cache_manager = Mock()
    engine._wait_for_model_engine_input_copy = Mock()
    sample = Mock(spec=SampleStateSpec, runtime_draft_len=5)
    assert MultistepDecode.launch(cast(PyExecutor, engine), request, {}, sample, 42) == []
    engine.dist.tp_allgather_int64.assert_called_once_with(
        [int(not local_failure)], prefer_cpu=True
    )
    engine._wait_for_model_engine_input_copy.assert_called_once()
    engine.kv_cache_manager.release_generation_tokens.assert_called_once_with(request, 42)
    chain.replay.assert_not_called()


@pytest.mark.parametrize(
    (
        "threshold",
        "pending_steps",
        "previous_context",
        "peer_queues",
        "peer_reserved",
        "cancelled",
        "expected",
    ),
    [
        (None, 0, False, True, True, False, (True, 42)),
        (118, 0, False, True, False, False, (True, 0)),
        (100, 0, False, True, False, False, (True, 0)),
        (132, 7, False, True, False, False, (True, 0)),
        (None, 7, False, True, False, False, (True, 0)),
        (None, 7, False, False, False, False, (False, 0)),
        (None, 0, True, True, False, False, (True, 0)),
        (None, 0, False, True, False, True, (True, 0)),
    ],
)
@pytest.mark.cpu_only
def test_multistep_reservation_uses_graph_boundary_and_rolls_back_rank_failure(
    threshold, pending_steps, previous_context, peer_queues, peer_reserved, cancelled, expected
):
    graphs = object.__new__(CUDAGraphRunner)
    graphs._configured_seq_len_threshold = threshold
    graphs.sparse_config = None
    graphs.spec_config = SimpleNamespace(
        max_draft_len=5, spec_dec_mode=SimpleNamespace(use_one_engine=lambda: True)
    )
    request = SimpleNamespace(
        py_request_id=4,
        is_child=True,
        parent_request_id=7,
        state=LlmRequestState.GENERATION_IN_PROGRESS,
        is_dummy=False,
        streaming=False,
        py_end_id=-1,
        py_stop_words_list=[],
        py_seq_slot=0,
        py_batch_idx=0,
        py_return_generation_logits=False,
        py_return_log_probs=False,
        py_additional_outputs=[],
        py_spec_sampling_params=SimpleNamespace(is_greedy=True),
        py_orig_prompt_len=32,
        py_max_new_tokens=160,
        get_num_tokens=lambda _: 64,
        max_beam_num_tokens=64,
    )
    batch = SimpleNamespace(
        context_requests=[], generation_requests=[request], all_requests=lambda: [request]
    )
    kv_cache = Mock()
    kv_cache.reserve_generation_tokens.return_value = True
    executor = SimpleNamespace(
        _is_kv_manager_v2=True,
        enable_attention_dp=False,
        dist=SimpleNamespace(
            tp_allgather_int64=Mock(
                side_effect=lambda vote, **_: torch.tensor(
                    [
                        vote,
                        [
                            int(peer_queues),
                            4 if peer_queues else -1,
                            0,
                            42 if peer_reserved else 0,
                        ],
                    ]
                )
            )
        ),
        max_batch_size=1,
        max_seq_len=256,
        kv_cache_transceiver=None,
        kv_connector_manager=None,
        guided_decoder=None,
        enable_kv_cache_events=False,
        speculation_gate=None,
        previous_batch=SimpleNamespace(
            sample_state=SimpleNamespace(requests=[request]),
            multistep_prefix=(None,) * pending_steps,
            scheduled_requests=SimpleNamespace(
                context_requests=[request] if previous_context else []
            ),
        ),
        sampler=Mock(spec=SpecSampler, spec_step_fold=None),
        runtime_draft_len=5,
        max_draft_len=5,
        model_engine=SimpleNamespace(cuda_graph_runner=graphs),
        kv_cache_manager=kv_cache,
        _wait_for_model_engine_input_copy=Mock(),
        canceled_req_ids=[7] if cancelled else [],
    )
    typed_executor = cast(PyExecutor, executor)
    assert MultistepDecode().admit(typed_executor, cast(ScheduledRequests, batch), True) == expected
    if previous_context:
        executor.dist.tp_allgather_int64.assert_not_called()
    else:
        executor.dist.tp_allgather_int64.assert_called_once()
    if threshold is not None or previous_context or cancelled:
        kv_cache.reserve_generation_tokens.assert_not_called()
    else:
        kv_cache.reserve_generation_tokens.assert_called_once_with(request, 42)
    if threshold is None and not previous_context and not cancelled and not peer_reserved:
        kv_cache.release_generation_tokens.assert_called_once_with(request, 42)
    else:
        kv_cache.release_generation_tokens.assert_not_called()


@pytest.mark.parametrize("can_queue", [False, True])
@pytest.mark.cpu_only
def test_multistep_admission_votes_on_empty_rank_or_reservation_exception(can_queue):
    request = _request()
    policy = MultistepDecode()
    policy.reserve = Mock(side_effect=RuntimeError("KV reservation failed"))
    vote = Mock(side_effect=lambda row, **_: torch.tensor([row, [1, 4, 0, 42]]))
    executor = SimpleNamespace(
        previous_batch=SimpleNamespace(
            scheduled_requests=SimpleNamespace(context_requests=[]),
            multistep_prefix=(),
            sample_state=SimpleNamespace(requests=[request]),
        ),
        dist=SimpleNamespace(tp_allgather_int64=vote),
    )
    batch = SimpleNamespace(
        context_requests=[], all_requests=lambda: [request] if can_queue else []
    )
    assert policy.admit(cast(PyExecutor, executor), cast(ScheduledRequests, batch), can_queue) == (
        can_queue,
        0,
    )
    vote.assert_called_once_with([int(can_queue), 4 if can_queue else -1, 0, 0], prefer_cpu=True)


@pytest.mark.cpu_only
def test_multistep_retry_votes_until_both_ranks_can_resume():
    request = SimpleNamespace(py_request_id=4)
    previous = SimpleNamespace(
        scheduled_requests=SimpleNamespace(context_requests=[]),
        multistep_prefix=(None,) * 7,
    )
    ranks = [
        SimpleNamespace(
            previous_batch=previous,
            policy=MultistepDecode(),
            dist=SimpleNamespace(tp_allgather_int64=Mock()),
        )
        for _ in range(2)
    ]
    for executor in ranks:
        executor.policy.reserve = Mock(return_value=0)
    # Rank 1 cannot allocate before harvest or on the first retry.
    for ready in ((True, False), (True, False), (False, False), (True, True)):
        rows = [[int(ok), 4 if ok else -1, 0, 0] for ok in ready]
        for rank, executor in enumerate(ranks):
            vote = executor.dist.tp_allgather_int64
            vote.return_value = torch.tensor(rows)
            batch = SimpleNamespace(context_requests=[], all_requests=lambda: [request])
            assert executor.policy.admit(
                cast(PyExecutor, executor), cast(ScheduledRequests, batch), ready[rank]
            ) == (all(ready), 0)
            vote.assert_called_once_with(rows[rank], prefer_cpu=True)
            vote.reset_mock()
            # The overlap loop clears the completed group on both ranks.
            executor.previous_batch = None
            assert executor.policy.retry_pending == (not all(ready))


@pytest.mark.cpu_only
def test_multistep_kv_reservation_and_release():
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    manager = object.__new__(KVCacheManagerV2)
    request = Mock(py_request_id=4)
    cache = Mock(capacity=64, is_active=True)
    manager.kv_cache_map = {4: cache}
    manager.is_draft = manager._has_cp_helix = manager._keep_growth_block = False
    manager.kv_compression_manages_history = False
    manager._sharing = None
    manager._inflight_draft_lens = {4: [5]}
    manager._retained_generation_allocations = {}
    manager._fill_fresh_kv_pages = Mock()

    def resize(capacity):
        cache.capacity = capacity
        return True

    cache.resize.return_value = False
    assert not manager.reserve_generation_tokens(request, 42)
    assert cache.capacity == 64
    manager._fill_fresh_kv_pages.assert_not_called()
    cache.resize.side_effect = resize
    manager._fill_fresh_kv_pages.side_effect = RuntimeError("fill failed")
    with pytest.raises(RuntimeError, match="fill failed"):
        manager.reserve_generation_tokens(request, 42)
    assert cache.capacity == 64
    assert manager._inflight_draft_lens == {4: [5]}
    manager._fill_fresh_kv_pages.side_effect = None
    assert manager.reserve_generation_tokens(request, 42)
    assert cache.capacity == 106
    cache.resize.side_effect = None
    with pytest.raises(RuntimeError, match="Failed to release"):
        manager.release_generation_tokens(request, 13)
    assert cache.capacity == 106
    cache.resize.side_effect = resize
    manager.release_generation_tokens(request, 13)
    assert cache.capacity == 93
    cache.resize.reset_mock()
    manager.release_generation_tokens(request, 0)
    manager.kv_cache_map.clear()
    manager.release_generation_tokens(request, 1)
    cache.resize.assert_not_called()
    assert manager._inflight_draft_lens == {4: [5]}


@pytest.mark.parametrize("check,has_flags", [(True, False), (False, True), (True, True)])
def test_multistep_sampler_keeps_snapshots_and_stages_group_count(monkeypatch, check, has_flags):
    store = SpecSampler.Store.allocate(num_slots=1, accepted_len=3, draft_len=2, beam_width=1)
    store.new_tokens_lens.fill_(2)
    first = Mock(
        requests=[Mock()],
        runtime_draft_len=2,
        host=SimpleNamespace(new_tokens_lens=store.new_tokens_lens.cpu()),
    )
    sampler = SimpleNamespace(
        store=store,
        spec_step_fold=None,
        _store_copies_done=object(),
        fail_nonfinite_logits=check,
        _copy_to_host=lambda rows: rows.cpu(),
        _record_sampler_event=Mock(),
        static_slot_ids=False,
        _slot_index=lambda slots: torch.tensor(slots, dtype=torch.int64, device="cuda"),
    )
    from tensorrt_llm._torch.speculative import spec_sampler_base

    trace = Mock()
    monkeypatch.setattr(spec_sampler_base, "current_cuda_stream", lambda: trace)
    trace.scatter.side_effect = MethodType(SpecSampler._scatter_to_stores, sampler)
    sampler._scatter_to_stores = trace.scatter
    columns = 7 if has_flags else 6
    rows = torch.arange(7 * columns, device="cuda", dtype=torch.int32).view(7, columns)
    if has_flags:
        rows[:, -1] = 0
        rows[3, -1] = 1
    rows[:, 3] = torch.tensor([1, 3, 2, 1, 3, 2, 1], device="cuda")
    outputs = {
        "new_tokens": rows[-1:, :3],
        "next_new_tokens": rows[-1:, :3] + 10,
        "new_tokens_lens": rows[-1:, 3],
        "next_draft_tokens": rows[-1:, 4:6],
    }
    total = torch.tensor([15], dtype=torch.int32, device="cuda")
    states = SpecSampler.multistep_samples(cast(SpecSampler, sampler), first, rows, outputs, total)
    trace.wait_event.assert_called_once_with(sampler._store_copies_done)
    assert [call[0] for call in trace.mock_calls] == ["wait_event", "scatter"]
    assert first.host.new_tokens_lens.item() == 2
    for state, row in zip(states, rows.cpu(), strict=True):
        if check and has_flags:
            assert torch.equal(state.host.nonfinite_request_flags, row[-1:])
        else:
            assert state.host.nonfinite_request_flags is None
        assert torch.equal(state.host.new_tokens.flatten(), row[:3])
        assert torch.equal(state.host.new_tokens_lens, row[3:4])
        assert torch.equal(state.host.next_draft_tokens.flatten(), row[4:6])
    assert store.new_tokens_lens.item() == 15
    assert torch.equal(store.next_new_tokens.flatten(), rows[-1, :3] + 10)
    assert torch.equal(store.next_draft_tokens.flatten(), rows[-1, 4:6])


@pytest.mark.cpu_only
def test_multistep_pending_request_stays_active_on_kv_pressure():
    request = SimpleNamespace(py_request_id=4, py_draft_tokens=[])
    scheduler = SimpleNamespace(
        _single_beam=True,
        _failed_gen_was_active=True,
        _try_allocate_generation=Mock(return_value=False),
        _suspend_request=Mock(),
        kv_cache_manager=SimpleNamespace(
            defers_generation_resume=lambda req: False, flush_deferred_closes=lambda: False
        ),
    )
    budget = Mock()
    assert KVCacheV2Scheduler._try_schedule_generation(
        cast(KVCacheV2Scheduler, scheduler),
        request,
        budget,
        [request],
        0,
        1,
        Mock(),
        [],
        [],
        {4},
        0,
        pending_multistep_request_id=4,
    ) == (ScheduleAction.STOP, 0, 1, 1)
    scheduler._suspend_request.assert_not_called()


@pytest.mark.parametrize("rebalance", [False, True])
@pytest.mark.cpu_only
def test_multistep_harvest_reclaims_only_unused_prefix_slots(rebalance):
    sequence = Mock()
    request = object()
    prefix = tuple(
        SimpleNamespace(
            requests=[request],
            runtime_draft_len=5,
            nonfinite_requests=[],
            host=SimpleNamespace(new_tokens_lens=[accepted]),
        )
        for accepted in (6, 1, 5, 3, 6, 2, 6)
    )
    batch = SimpleNamespace(multistep_prefix=prefix)
    executor = SimpleNamespace(
        _update_requests=sequence.update,
        _wait_for_model_engine_input_copy=sequence.wait,
        kv_cache_manager=SimpleNamespace(release_generation_tokens=sequence.release),
    )

    batch.sample_state = object()
    typed_executor = cast(PyExecutor, executor)
    if rebalance:
        batch.scheduled_requests = Mock()
        executor.previous_batch = batch
        executor._commit_overlap_samples = MethodType(PyExecutor._commit_overlap_samples, executor)
        executor._send_kv_async = Mock()
        executor._flush_pending_transfer_responses = Mock()
        executor._process_previous_batch = Mock()
        executor.enable_kv_cache_events = False
        executor.perf_manager = Mock()
        executor._report_unprocessed_context = Mock()
        PyExecutor._consume_previous_batch_for_rebalance(typed_executor)
        assert executor.previous_batch is None
    else:
        PyExecutor._commit_overlap_samples(typed_executor, cast(BatchState, batch))

    assert [call.args[0] for call in sequence.update.call_args_list] == [
        *prefix,
        batch.sample_state,
    ]
    assert [call[0] for call in sequence.mock_calls] == ["update"] * 7 + [
        "wait",
        "release",
        "update",
    ]
    sequence.release.assert_called_once_with(request, 13)
    assert batch.multistep_prefix == ()


@pytest.fixture
def graph_runner():
    runner = SimpleNamespace(
        last_multistep_replay_key="decode",
        graphs={"decode": Mock()},
        graph_metadata={},
        graph_outputs={},
        memory_pool=None,
        forward_scratch_buffers=Buffers(),
        _drop_retired_block_offset_copies=CUDAGraphRunner._drop_retired_block_offset_copies,
        reset_padding_dummies=Mock(),
        _adp_replay_key=None,
        _pre_replay_hooks=[],
        _hostfunc_graph_keys=set(),
        _step_input_prologue_keys={},
        _prologue_copiers={},
        _multistep_chain_key=None,
        _multistep_chain_signature=None,
        _multistep_capture_failure=None,
        _multistep_chain=None,
    )
    runner._close_multistep_chain = MethodType(CUDAGraphRunner._close_multistep_chain, runner)
    return runner


@pytest.mark.cpu_only
def test_multistep_retires_parent_before_child(monkeypatch, graph_runner):
    from tensorrt_llm._torch.pyexecutor import multistep_decode_graph

    events = []
    build = Mock(side_effect=lambda *args: Mock(close=lambda: events.append("parent")))
    monkeypatch.setattr(multistep_decode_graph, "MultistepDecodeGraph", build)
    runner = graph_runner
    for clear in (False, True):
        runner.last_multistep_replay_key = "decode"
        runner.graphs["decode"] = Mock(reset=lambda: events.append("child"))
        parent = CUDAGraphRunner.prepare_multistep_chain(runner, None, None, (), 7)
        CUDAGraphRunner.retire_graphs(runner, lambda key: key == "other")
        assert runner._multistep_chain is parent
        assert not events
        if clear:
            CUDAGraphRunner.clear(runner)
        else:
            CUDAGraphRunner.retire_graphs(runner, lambda key: key == "decode")
        assert events == ["parent", "child"]
        events.clear()
        assert runner._multistep_chain is None
        assert runner._multistep_chain_signature is None
        assert runner.last_multistep_replay_key is None
    assert build.call_count == 2


@pytest.mark.cpu_only
@pytest.mark.parametrize("fail_exec", [True, False])
def test_multistep_close_retries_only_live_handles(monkeypatch, graph_runner, fail_exec):
    from tensorrt_llm._torch.pyexecutor import multistep_decode_graph as module

    chain = object.__new__(MultistepDecodeGraph)
    executable, parent = object(), object()
    chain._exec, chain._parent = executable, parent
    graph_runner._multistep_chain = chain
    graph_runner._multistep_chain_key = "decode"
    graph_runner._multistep_chain_signature = ("decode",)
    child = graph_runner.graphs["decode"]
    driver = Mock()
    monkeypatch.setattr(module, "driver", driver)
    check = Mock(
        side_effect=[RuntimeError("Destroy failed"), None, None]
        if fail_exec
        else [None, RuntimeError("Destroy failed"), None]
    )
    monkeypatch.setattr(module, "_cuda_driver_check", check)

    with pytest.raises(RuntimeError, match="Destroy failed"):
        CUDAGraphRunner.retire_graphs(graph_runner, lambda key: key == "decode")
    child.reset.assert_not_called()
    assert graph_runner._multistep_chain_signature is None
    assert graph_runner._multistep_chain is chain
    assert chain._exec is (executable if fail_exec else None)
    assert chain._parent is parent
    assert driver.cuGraphDestroy.call_count == int(not fail_exec)
    events = []
    child.reset.side_effect = lambda: events.append("child")
    driver.cuGraphDestroy.side_effect = lambda _: events.append("parent")
    CUDAGraphRunner.retire_graphs(graph_runner, lambda key: key == "decode")
    assert events == ["parent", "child"]
    assert graph_runner._multistep_chain is None
    assert driver.cuGraphExecDestroy.call_count == 1 + int(fail_exec)
    assert driver.cuGraphDestroy.call_count == 1 + int(not fail_exec)
    assert chain._exec is chain._parent is None


@pytest.mark.cpu_only
def test_multistep_failed_instantiation_keeps_parent_until_cleanup(monkeypatch, graph_runner):
    from tensorrt_llm._torch.pyexecutor import multistep_decode_graph as module

    chain = object.__new__(MultistepDecodeGraph)
    chain._children = ()
    chain._exec = chain._parent = None
    build = Mock(return_value=chain)
    driver = Mock()
    parent = object()
    driver.cuGraphCreate.return_value = parent
    driver.cuGraphInstantiate.side_effect = RuntimeError("Instantiation failed")
    driver.cuGraphDestroy.side_effect = [RuntimeError("Destroy failed"), None]
    monkeypatch.setattr(module, "MultistepDecodeGraph", build)
    monkeypatch.setattr(module, "driver", driver)
    monkeypatch.setattr(module, "_cuda_driver_check", lambda result, _: result)

    with pytest.raises(RuntimeError, match="Destroy failed"):
        CUDAGraphRunner.prepare_multistep_chain(graph_runner, None, None, (), 7)
    assert graph_runner._multistep_chain_signature is None
    assert graph_runner._multistep_chain is chain
    assert chain._parent is parent
    CUDAGraphRunner.retire_graphs(graph_runner, lambda key: key == "other")
    driver.cuGraphDestroy.assert_called_once_with(parent)
    CUDAGraphRunner.retire_graphs(graph_runner, lambda key: key == "decode")
    assert driver.cuGraphDestroy.call_count == 2
    assert chain._parent is None
    assert graph_runner._multistep_chain is None
    driver.cuGraphExecDestroy.assert_not_called()


@pytest.mark.parametrize("fail_twice", [False, True])
@pytest.mark.cpu_only
def test_multistep_capture_only_caches_success_and_bounds_retries(
    monkeypatch, fail_twice, graph_runner
):
    from tensorrt_llm._torch.pyexecutor import multistep_decode_graph

    graph = Mock()
    build = Mock(
        side_effect=[
            RuntimeError("Capture failed"),
            TritonError("Failed again") if fail_twice else graph,
        ]
    )
    monkeypatch.setattr(multistep_decode_graph, "MultistepDecodeGraph", build)
    runner = graph_runner

    def prepare():
        return CUDAGraphRunner.prepare_multistep_chain(runner, None, None, (), 7)

    with pytest.raises(RuntimeError, match="Capture failed"):
        prepare()
    assert runner._multistep_chain_signature is None
    if fail_twice:
        with pytest.raises(TritonError, match="Failed again"):
            prepare()
        assert prepare() is None
    else:
        assert prepare() is graph
        assert prepare() is graph
    assert build.call_count == 2


@pytest.mark.cpu_only
@pytest.mark.parametrize("gc_enabled", [True, False])
@pytest.mark.parametrize("fail_launch", [False, True])
def test_multistep_capture_defers_cyclic_gc_and_restores_state(
    monkeypatch: pytest.MonkeyPatch, gc_enabled: bool, fail_launch: bool
) -> None:
    from tensorrt_llm._torch.pyexecutor import multistep_decode_graph as module

    original_gc_enabled = gc.isenabled()
    original_threshold = gc.get_threshold()
    capturing = False
    events: list[tuple[str, bool]] = []
    mid_capture_finalizations: list[bool] = []
    outside_capture_finalizations: list[bool] = []

    class FakeGraph:
        def __init__(self, keep_graph: bool = False) -> None:
            assert keep_graph

        def capture_begin(self, *, capture_error_mode: str) -> None:
            nonlocal capturing
            assert capture_error_mode == "thread_local"
            events.append(("begin", gc.isenabled()))
            capturing = True

        def capture_end(self) -> None:
            nonlocal capturing
            events.append(("end", gc.isenabled()))
            capturing = False

    class CyclicResource:
        def __init__(self) -> None:
            self.cycle = self

        def __del__(self) -> None:
            if capturing:
                mid_capture_finalizations.append(True)
            else:
                outside_capture_finalizations.append(True)

    def fake_launch(*args: object, **kwargs: object) -> None:
        del args, kwargs
        if not capturing:
            assert gc.isenabled() == gc_enabled
            return
        CyclicResource()
        # Allocate enough tracked containers to trigger automatic GC if enabled.
        pressure = [[] for _ in range(gc.get_threshold()[0] + 100)]
        assert pressure
        if fail_launch:
            raise RuntimeError("launch failed")

    monkeypatch.setattr(module.torch.cuda, "Stream", lambda: object())
    monkeypatch.setattr(module.torch.cuda, "stream", lambda _stream: contextlib.nullcontext())
    monkeypatch.setattr(module.torch.cuda, "CUDAGraph", FakeGraph)
    monkeypatch.setattr(module, "_launch_transition", fake_launch)

    try:
        if gc_enabled:
            gc.enable()
        else:
            gc.disable()
        gc.set_threshold(50, 10, 10)
        expected = (
            pytest.raises(RuntimeError, match="launch failed")
            if fail_launch
            else contextlib.nullcontext()
        )
        with FakeTensorMode():
            inputs = DecodeGraphInputs(
                input_ids=torch.empty(3, dtype=torch.int32, device="cuda"),
                draft_tokens=torch.empty(2, dtype=torch.int32, device="cuda"),
                position_offsets=torch.empty(3, dtype=torch.int32, device="cuda"),
                kv_offsets=torch.empty(1, dtype=torch.int32, device="cuda"),
            )
            outputs = DecodeGraphOutputs(
                tokens=torch.empty(3, dtype=torch.int32, device="cuda"),
                next_tokens=torch.empty(3, dtype=torch.int32, device="cuda"),
                draft_tokens=torch.empty(2, dtype=torch.int32, device="cuda"),
                accepted=torch.empty(1, dtype=torch.int32, device="cuda"),
            )
            with expected:
                MultistepDecodeGraph(
                    cast(torch.cuda.CUDAGraph, object()), inputs, outputs, followups=2
                )
        expected_captures = 1 if fail_launch else 3
        assert events == [("begin", False), ("end", False)] * expected_captures
        assert gc.isenabled() == gc_enabled
        assert not mid_capture_finalizations
        gc.collect()
        assert len(outside_capture_finalizations) == expected_captures
    finally:
        gc.set_threshold(*original_threshold)
        if original_gc_enabled:
            gc.enable()
        else:
            gc.disable()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay requires CUDA")
@pytest.mark.parametrize(
    "token_dtype,failed_step", [(torch.int32, None), (torch.int32, 4), (torch.int64, 7)]
)
def test_dspark_decode_graph_advances_and_snapshots_each_step(token_dtype, failed_step):
    ids = torch.tensor([4, 5, 6], dtype=torch.int32, device="cuda")
    drafts = torch.zeros(2, dtype=torch.int32, device="cuda")
    positions = torch.zeros_like(ids)
    position_offsets = torch.zeros_like(ids)
    kv_len = torch.zeros(1, dtype=torch.int32, device="cuda")
    kv_offsets = torch.zeros_like(kv_len)
    lookback_positions = torch.empty_like(positions)
    result = DecodeGraphOutputs(
        tokens=torch.empty_like(ids, dtype=token_dtype),
        next_tokens=torch.empty_like(ids, dtype=token_dtype),
        draft_tokens=torch.empty_like(drafts, dtype=token_dtype),
        accepted=torch.empty_like(kv_len),
        nonfinite=torch.empty_like(kv_len, dtype=torch.bool) if failed_step is not None else None,
    )
    key = Mock(draft_len=2)
    graphs = SimpleNamespace(
        last_multistep_replay_key=key,
        graph_metadata={key: {"attn_metadata": SimpleNamespace(request_ids=[4])}},
        shared_static_tensors={"input_ids": ids},
        prepare_multistep_chain=Mock(),
    )
    runner = SimpleNamespace(
        cuda_graph_runner=graphs,
        _buffers=SimpleNamespace(
            draft_tokens_cuda=drafts,
            previous_pos_id_offsets_cuda=position_offsets,
            previous_kv_lens_offsets_cuda=kv_offsets,
        ),
    )
    outputs = {
        "new_tokens": result.tokens,
        "next_new_tokens": result.next_tokens,
        "next_draft_tokens": result.draft_tokens,
        "new_tokens_lens": result.accepted,
    }
    if result.nonfinite is not None:
        outputs[NONFINITE_REQUEST_FLAGS_KEY] = result.nonfinite
    prepare = MethodType(DecoderRunner.prepare_multistep_decode, runner)
    assert prepare(Mock(py_request_id=5), outputs, 7) is None
    assert prepare(Mock(py_request_id=4), dict(outputs, new_tokens=result.tokens[:2]), 7) is None
    graphs.prepare_multistep_chain.assert_not_called()
    prepare(Mock(py_request_id=4), outputs, 7)
    bindings, bound_outputs, tensors, steps = graphs.prepare_multistep_chain.call_args.args
    assert steps == 7
    expected_buffers = (ids, drafts, position_offsets, kv_offsets, *outputs.values())
    assert [t.data_ptr() for t in tensors] == [t.data_ptr() for t in expected_buffers]

    def decode():
        positions.add_(position_offsets)
        kv_len.add_(kv_offsets)
        lookback_positions.copy_(positions)
        torch.add(ids, 1, out=result.next_tokens)
        torch.add(ids, 10, out=result.tokens)
        torch.add(ids[:2], 20, out=result.draft_tokens)
        torch.remainder(ids[:1], 2, out=result.accepted)
        result.accepted.add_(1)
        if result.nonfinite is not None:
            torch.eq(ids[:1], 4 + failed_step, out=result.nonfinite)

    # Warm the CUDA operators before capturing, then launch the regular first step.
    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        decode()
    torch.cuda.current_stream().wait_stream(warmup)

    child = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(child):
        decode()
    child.replay()
    chain = MultistepDecodeGraph(child, bindings, bound_outputs, followups=steps)
    try:
        chain.instantiate()
        chain.replay()
        expected = [
            [14 + step, 15 + step, 16 + step, 1 + step % 2, 24 + step, 25 + step]
            for step in range(1, 8)
        ]
        if failed_step is not None:
            for step, row in enumerate(expected, start=1):
                row.append(int(step == failed_step))
        assert chain.rows.dtype == token_dtype
        assert chain.rows.tolist() == expected
        assert chain.accepted_total is not None
        assert chain.accepted_total.item() == 12
        assert positions.tolist() == [10, 10, 10]
        assert lookback_positions.tolist() == positions.tolist()
        assert kv_len.item() == 10
        assert drafts.tolist() == [30, 31]
        # The next ordinary forward rebuilds offsets from the stale host base and the group total.
        positions.zero_()
        kv_len.zero_()
        bindings.input_ids.copy_(bound_outputs.next_tokens)
        bindings.draft_tokens.copy_(bound_outputs.draft_tokens)
        bindings.position_offsets.copy_(chain.accepted_total.expand_as(bindings.position_offsets))
        bindings.kv_offsets.copy_(chain.accepted_total)
        child.replay()
        grouped = [t.clone() for t in (result.tokens, positions, kv_len, drafts)]

        ids.copy_(torch.tensor([4, 5, 6], device="cuda"))
        positions.zero_()
        kv_len.zero_()
        position_offsets.zero_()
        kv_offsets.zero_()
        drafts.zero_()
        for step in range(9):
            if step:
                bindings.advance(result)
            child.replay()
        assert all(
            torch.equal(actual, reference)
            for actual, reference in zip(
                grouped, (result.tokens, positions, kv_len, drafts), strict=True
            )
        )
    finally:
        chain.close()

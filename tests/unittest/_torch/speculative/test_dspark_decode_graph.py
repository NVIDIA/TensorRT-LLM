# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import MethodType, SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDAGraphRunner
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner import DecoderRunner
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.py_executor import BatchState, PyExecutor
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler, ScheduleAction
from tensorrt_llm._torch.speculative.dspark_decode_graph import (
    DecodeGraphOutputs,
    DSparkDecodeGraph,
)
from tensorrt_llm._torch.speculative.spec_sampler_base import SpecSampler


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
        (100, 0, False, True, False, False, (True, 0)),
        (132, 7, False, True, False, False, (True, 0)),
        (None, 7, False, True, False, False, (True, 0)),
        (None, 7, False, False, False, False, (False, 0)),
        (None, 0, True, True, False, False, (True, 0)),
        (None, 0, False, True, False, True, (True, 0)),
    ],
)
def test_multistep_reservation_uses_graph_boundary_and_rolls_back_rank_failure(
    threshold, pending_steps, previous_context, peer_queues, peer_reserved, cancelled, expected
):
    graphs = Mock(spec_set=CUDAGraphRunner)
    graphs.short_long_seq_len_threshold = threshold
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
    )
    batch = SimpleNamespace(
        context_requests=[], generation_requests=[request], all_requests=lambda: [request]
    )
    kv_cache = Mock()
    kv_cache.reserve_generation_graph.return_value = True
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
        canceled_req_ids=[7] if cancelled else [],
    )
    typed_executor = cast(PyExecutor, executor)
    executor._reserve_multistep_decode = lambda batch: PyExecutor._reserve_multistep_decode(
        typed_executor, batch
    )
    executor._multistep_request_cancelled = lambda request: PyExecutor._multistep_request_cancelled(
        typed_executor, request
    )

    assert (
        PyExecutor._prepare_multistep_decode(typed_executor, cast(ScheduledRequests, batch), True)
        == expected
    )
    if previous_context:
        executor.dist.tp_allgather_int64.assert_not_called()
    else:
        executor.dist.tp_allgather_int64.assert_called_once()
    if threshold is not None or previous_context or cancelled:
        kv_cache.reserve_generation_graph.assert_not_called()
    else:
        kv_cache.reserve_generation_graph.assert_called_once_with(request, 42)
    if threshold is None and not previous_context and not cancelled and not peer_reserved:
        kv_cache.release_generation_graph.assert_called_once_with(request, 42)
    else:
        kv_cache.release_generation_graph.assert_not_called()


@pytest.mark.parametrize("can_queue", [False, True])
def test_multistep_admission_votes_on_empty_rank_or_reservation_exception(can_queue):
    request = SimpleNamespace(py_request_id=4)
    vote = Mock(side_effect=lambda row, **_: torch.tensor([row, [1, 4, 0, 42]]))
    executor = SimpleNamespace(
        previous_batch=SimpleNamespace(scheduled_requests=SimpleNamespace(context_requests=[])),
        dist=SimpleNamespace(tp_allgather_int64=vote),
        _reserve_multistep_decode=Mock(side_effect=RuntimeError("KV reservation failed")),
    )
    batch = SimpleNamespace(
        context_requests=[], all_requests=lambda: [request] if can_queue else []
    )
    assert PyExecutor._prepare_multistep_decode(
        cast(PyExecutor, executor), cast(ScheduledRequests, batch), can_queue
    ) == (can_queue, 0)
    vote.assert_called_once_with([int(can_queue), 4 if can_queue else -1, 0, 0], prefer_cpu=True)


def test_multistep_retry_votes_until_both_ranks_can_resume():
    request = SimpleNamespace(py_request_id=4)
    previous = SimpleNamespace(
        scheduled_requests=SimpleNamespace(context_requests=[]),
        multistep_prefix=(None,) * 7,
    )
    ranks = [
        SimpleNamespace(
            previous_batch=previous,
            _multistep_retry_pending=False,
            _reserve_multistep_decode=Mock(return_value=0),
            dist=SimpleNamespace(tp_allgather_int64=Mock()),
        )
        for _ in range(2)
    ]
    # Rank 1 cannot allocate before harvest or on the first retry.
    for ready in ((True, False), (True, False), (False, False), (True, True)):
        rows = [[int(ok), 4 if ok else -1, 0, 0] for ok in ready]
        for rank, executor in enumerate(ranks):
            vote = executor.dist.tp_allgather_int64
            vote.return_value = torch.tensor(rows)
            batch = SimpleNamespace(context_requests=[], all_requests=lambda: [request])
            assert PyExecutor._prepare_multistep_decode(
                cast(PyExecutor, executor), cast(ScheduledRequests, batch), ready[rank]
            ) == (all(ready), 0)
            vote.assert_called_once_with(rows[rank], prefer_cpu=True)
            vote.reset_mock()
            # The overlap loop clears the completed group on both ranks.
            executor.previous_batch = None
            assert executor._multistep_retry_pending == (not all(ready))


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
    assert not manager.reserve_generation_graph(request, 42)
    assert cache.capacity == 64
    manager._fill_fresh_kv_pages.assert_not_called()
    cache.resize.side_effect = resize
    manager._fill_fresh_kv_pages.side_effect = RuntimeError("fill failed")
    with pytest.raises(RuntimeError, match="fill failed"):
        manager.reserve_generation_graph(request, 42)
    assert cache.capacity == 64
    assert manager._inflight_draft_lens == {4: [5]}
    manager._fill_fresh_kv_pages.side_effect = None
    assert manager.reserve_generation_graph(request, 42)
    assert cache.capacity == 106
    cache.resize.side_effect = None
    with pytest.raises(RuntimeError, match="Failed to release"):
        manager.release_generation_graph(request, 13)
    assert cache.capacity == 106
    cache.resize.side_effect = resize
    manager.release_generation_graph(request, 13)
    assert cache.capacity == 93
    cache.resize.reset_mock()
    manager.release_generation_graph(request, 0)
    manager.kv_cache_map.clear()
    manager.release_generation_graph(request, 1)
    cache.resize.assert_not_called()
    assert manager._inflight_draft_lens == {4: [5]}


@pytest.mark.parametrize("supplied_total", [False, True])
def test_multistep_sampler_keeps_snapshots_and_stages_group_count(supplied_total):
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
        _store_copies_done=None,
        _copy_to_host=lambda rows: rows.cpu(),
        _record_sampler_event=Mock(),
        static_slot_ids=False,
        _slot_index=lambda slots: torch.tensor(slots, dtype=torch.int64, device="cuda"),
    )
    sampler._scatter_to_stores = MethodType(SpecSampler._scatter_to_stores, sampler)
    rows = torch.arange(42, device="cuda", dtype=torch.int32).view(7, 6)
    rows[:, 3] = torch.tensor([1, 3, 2, 1, 3, 2, 1], device="cuda")
    outputs = {
        "new_tokens": rows[-1:, :3],
        "next_new_tokens": rows[-1:, :3] + 10,
        "new_tokens_lens": rows[-1:, 3],
        "next_draft_tokens": rows[-1:, 4:],
    }
    total = torch.tensor([15], dtype=torch.int32, device="cuda") if supplied_total else None
    states = SpecSampler.multistep_samples(cast(SpecSampler, sampler), first, rows, outputs, total)
    assert first.host.new_tokens_lens.item() == 2
    for state, row in zip(states, rows.cpu(), strict=True):
        assert torch.equal(state.host.new_tokens.flatten(), row[:3])
        assert torch.equal(state.host.new_tokens_lens, row[3:4])
        assert torch.equal(state.host.next_draft_tokens.flatten(), row[4:])
    assert store.new_tokens_lens.item() == 15
    assert torch.equal(store.next_new_tokens.flatten(), rows[-1, :3] + 10)
    assert torch.equal(store.next_draft_tokens.flatten(), rows[-1, 4:])


def test_multistep_pending_request_stays_active_on_kv_pressure():
    request = SimpleNamespace(py_request_id=4, py_draft_tokens=[])
    scheduler = SimpleNamespace(
        _single_beam=True,
        _try_allocate_generation=Mock(return_value=False),
        _suspend_request=Mock(),
        kv_cache_manager=SimpleNamespace(flush_deferred_closes=lambda: False),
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
    batch = SimpleNamespace(multistep_prefix=prefix, multistep_reservation=42)
    executor = SimpleNamespace(
        _update_requests=sequence.update,
        _wait_for_model_engine_input_copy=sequence.wait,
        kv_cache_manager=SimpleNamespace(release_generation_graph=sequence.release),
    )

    batch.sample_state = object()
    typed_executor = cast(PyExecutor, executor)
    executor._harvest_multistep_prefix = lambda batch: PyExecutor._harvest_multistep_prefix(
        typed_executor, batch
    )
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
    assert batch.multistep_reservation == 0


@pytest.fixture
def graph_runner():
    runner = SimpleNamespace(
        last_multistep_replay_key="decode",
        graphs={"decode": Mock()},
        graph_metadata={},
        graph_outputs={},
        memory_pool=None,
        forward_scratch_buffers=SimpleNamespace(buffers={}),
        reset_padding_dummies=Mock(),
        _adp_replay_key=None,
        _pre_replay_hooks=[],
        _hostfunc_graph_keys=set(),
        _step_input_prologue_keys={},
        _prologue_copiers={},
        _multistep_chain_signature=None,
        _multistep_capture_failure=None,
        _multistep_chain_key=None,
        _multistep_chain=None,
    )
    runner._close_multistep_chain = MethodType(CUDAGraphRunner._close_multistep_chain, runner)
    return runner


def test_multistep_retires_parent_before_child(monkeypatch, graph_runner):
    from tensorrt_llm._torch.speculative import dspark_decode_graph

    events = []
    build = Mock(side_effect=lambda *args: Mock(close=lambda: events.append("parent")))
    monkeypatch.setattr(dspark_decode_graph, "DSparkDecodeGraph", build)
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
        assert runner._multistep_chain_key is None
        assert runner.last_multistep_replay_key is None
    assert build.call_count == 2


@pytest.mark.parametrize("fail_twice", [False, True])
def test_multistep_capture_only_caches_success_and_bounds_retries(
    monkeypatch, fail_twice, graph_runner
):
    from tensorrt_llm._torch.speculative import dspark_decode_graph

    graph = object()
    build = Mock(
        side_effect=[
            RuntimeError("Capture failed"),
            RuntimeError("Failed again") if fail_twice else graph,
        ]
    )
    monkeypatch.setattr(dspark_decode_graph, "DSparkDecodeGraph", build)
    runner = graph_runner

    def prepare():
        return CUDAGraphRunner.prepare_multistep_chain(runner, None, None, (), 7)

    with pytest.raises(RuntimeError, match="Capture failed"):
        prepare()
    assert runner._multistep_chain_signature is None
    if fail_twice:
        with pytest.raises(RuntimeError, match="Failed again"):
            prepare()
        assert prepare() is None
    else:
        assert prepare() is graph
        assert prepare() is graph
    assert build.call_count == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay requires CUDA")
@pytest.mark.parametrize("token_dtype", [torch.int32, torch.int64])
def test_dspark_decode_graph_advances_and_snapshots_each_step(token_dtype):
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
    chain = DSparkDecodeGraph(child, bindings, bound_outputs, followups=steps)
    try:
        chain.replay()
        expected = [
            [14 + step, 15 + step, 16 + step, 1 + step % 2, 24 + step, 25 + step]
            for step in range(1, 8)
        ]
        assert chain.rows.dtype == token_dtype
        assert chain.rows.tolist() == expected
        assert chain.accepted_total is not None
        assert chain.accepted_total.item() == 12
        assert positions.tolist() == [10, 10, 10]
        assert lookback_positions.tolist() == positions.tolist()
        assert kv_len.item() == 10
        assert drafts.tolist() == [30, 31]
        bindings.advance(bound_outputs)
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

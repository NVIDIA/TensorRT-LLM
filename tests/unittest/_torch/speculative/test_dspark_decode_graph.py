# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDAGraphRunner
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.py_executor import BatchState, PyExecutor
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.speculative.dspark_decode_graph import (
    DecodeGraphInputs,
    DecodeGraphOutputs,
    DSparkDecodeGraph,
)
from tensorrt_llm._torch.speculative.spec_sampler_base import SpecSampler


@pytest.mark.parametrize(
    ("threshold", "pending_steps", "previous_context", "peer_reserved", "expected"),
    [
        (None, 0, False, True, 42),
        (100, 0, False, True, 0),
        (132, 7, False, True, 0),
        (None, 7, False, False, 0),
        (None, 0, True, True, 0),
    ],
)
def test_multistep_reservation_uses_graph_boundary_and_rolls_back_rank_failure(
    threshold, pending_steps, previous_context, peer_reserved, expected
):
    graphs = Mock(spec_set=CUDAGraphRunner)
    graphs.short_long_seq_len_threshold = threshold
    request = SimpleNamespace(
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
    batch = SimpleNamespace(context_requests=[], generation_requests=[request])
    kv_cache = Mock()
    kv_cache.reserve_generation_graph.return_value = True
    executor = SimpleNamespace(
        _is_kv_manager_v2=True,
        enable_attention_dp=False,
        dist=SimpleNamespace(
            tp_size=2,
            world_size=2,
            tp_allgather_int64=Mock(return_value=torch.tensor([[1], [int(peer_reserved)]])),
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
    )

    assert (
        PyExecutor._reserve_multistep_decode(
            cast(PyExecutor, executor), cast(ScheduledRequests, batch)
        )
        == expected
    )
    if threshold is not None or previous_context:
        kv_cache.reserve_generation_graph.assert_not_called()
        executor.dist.tp_allgather_int64.assert_not_called()
    else:
        kv_cache.reserve_generation_graph.assert_called_once_with(request, 42)
        executor.dist.tp_allgather_int64.assert_called_once_with([1], prefer_cpu=True)
    if peer_reserved:
        kv_cache.release_generation_graph.assert_not_called()
    else:
        kv_cache.release_generation_graph.assert_called_once_with(request, 42)


def test_multistep_harvest_reclaims_only_unused_prefix_slots():
    sequence = Mock()
    request = object()
    prefix = tuple(
        SimpleNamespace(
            requests=[request],
            runtime_draft_len=5,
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

    PyExecutor._harvest_multistep_prefix(cast(PyExecutor, executor), cast(BatchState, batch))

    assert [call.args[0] for call in sequence.update.call_args_list] == list(prefix)
    assert [call[0] for call in sequence.mock_calls] == ["update"] * 7 + ["wait", "release"]
    sequence.release.assert_called_once_with(request, 13)
    assert batch.multistep_prefix == ()
    assert batch.multistep_reservation == 0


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
    bindings = DecodeGraphInputs(ids, drafts, position_offsets, kv_offsets)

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
    chain = DSparkDecodeGraph(child, bindings, result, followups=7)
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
    finally:
        chain.close()

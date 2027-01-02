# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Tests for request_utils.py functions.

This module tests:
- Request merging functions (merge_requests, merge_helix_requests)
- Waiting queue functions (get_from_waiting_queue, can_process_attention_dp_request,
  drain_queued_items)
- Rank-0 clock piggyback in RequestBroadcaster

"""

import datetime
import gc
import pickle
import sys
import weakref
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import cloudpickle
import numpy as np
import pytest
import torch
from mpi4py import MPI

from tensorrt_llm._torch.pyexecutor.executor_request_queue import (
    CONTROL_REQUEST_ID,
    PROFILE_START_REQUEST_ID,
    SHUTDOWN_REQUEST_ID,
    ExecutorRequestQueue,
    RequestQueueItem,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState, LlmRequestType
from tensorrt_llm._torch.pyexecutor.request_inputs import ExecutorRequest, PythonRequestInputs
from tensorrt_llm._torch.pyexecutor.request_utils import (
    RequestBroadcaster,
    can_process_attention_dp_request,
    derive_attention_dp_per_rank_request_cap,
    drain_queued_items,
    executor_request_to_llm_request,
    get_from_waiting_queue,
    merge_helix_requests,
    merge_requests,
    partition_context_for_helix,
)
from tensorrt_llm._torch.pyexecutor.sampler.sampling_resolution import SlotSamplingParams
from tensorrt_llm._torch.pyexecutor.scheduler import FCFSWaitingQueue
from tensorrt_llm._torch.pyexecutor.scheduler.waiting_queue import QueuedLoadTracker
from tensorrt_llm.bindings import executor as trtllm
from tensorrt_llm.bindings.internal.batch_manager import LlmRequest as CppLlmRequest
from tensorrt_llm.conversation_params import ConversationParams
from tensorrt_llm.inputs.multimodal import (
    MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
    MultimodalItemMetadata,
    MultimodalItemPartition,
)
from tensorrt_llm.llmapi.engine_client.result import Logprob
from tensorrt_llm.llmapi.llm_args import CpConfig
from tensorrt_llm.mapping import CpType, Mapping
from tensorrt_llm.sampling_params import LogprobMode

pytestmark = pytest.mark.cpu_only

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)


def test_multimodal_payload_broadcast_and_children_keep_the_same_contract():
    import pickle

    metadata = MultimodalItemMetadata(
        [("audio", 0), ("image", 0)],
        output_embedding_lengths=[1, 2],
        input_partitions={"audio": {"features": MultimodalItemPartition(1, (3,))}},
    )
    payload = {
        MULTIMODAL_ENCODER_ITEM_METADATA_KEY: metadata,
        "audio": {"features": torch.arange(6).reshape(2, 3)},
        "image": {},
    }
    source = trtllm.Request(
        input_token_ids=[1, 2, 3],
        max_tokens=2,
        sampling_config=trtllm.SamplingConfig(num_return_sequences=2),
    )
    source.py_multimodal_data = payload  # pyrefly: ignore [missing-attribute]
    source.py_conversation_params = None  # pyrefly: ignore [missing-attribute]
    restored = pickle.loads(pickle.dumps(RequestQueueItem(42, source))).request
    request = executor_request_to_llm_request(
        42, restored, child_req_ids=[43], exclude_last_generation_logits=False
    )
    params = request.py_multimodal_params
    child = request.child_requests[0].py_multimodal_params
    assert params.item_metadata == child.item_metadata == metadata
    assert child is not params
    assert child.item_metadata is not params.item_metadata
    assert params.encoder_state is child.encoder_state is None
    assert params.multimodal_runtime is child.multimodal_runtime is None
    assert isinstance(params.item_metadata, MultimodalItemMetadata)
    assert params.item_metadata.item_refs == (("audio", 0), ("image", 0))
    torch.testing.assert_close(
        child.multimodal_data["audio"]["features"], payload["audio"]["features"]
    )


@pytest.fixture
def attention_dp_config():
    """Create a config dict for attention DP testing."""
    return {
        "tp_size": 4,
        "max_num_active_requests": 8,
    }


@pytest.fixture
def all_ranks_num_active_requests():
    return [2, 1, 3, 0]  # 4 ranks


def create_mock_request_with_py_schedule_params(attention_dp_rank=None, attention_dp_relax=False):
    mock_request = Mock()

    if attention_dp_rank is not None:
        mock_schedule_params = Mock()
        mock_schedule_params.attention_dp_rank = attention_dp_rank
        mock_schedule_params.attention_dp_relax = attention_dp_relax

        mock_schedule_params.configure_mock(
            attention_dp_rank=attention_dp_rank, attention_dp_relax=attention_dp_relax
        )

        mock_request.py_scheduling_params = mock_schedule_params
    else:
        mock_request.py_scheduling_params = None

    mock_request.input_token_ids = [1, 2, 3]

    return mock_request


@pytest.mark.parametrize("conversation_params", [None, ConversationParams(conversation_id="conv")])
def test_request_envelope_preserves_conversation_params(
    conversation_params: ConversationParams | None,
) -> None:
    request = trtllm.Request(input_token_ids=[1, 2, 3], max_tokens=10)
    request.py_conversation_params = conversation_params  # pyrefly: ignore [missing-attribute]
    restored = _broadcast_round_trip(request)
    assert restored.inputs.conversation_params == conversation_params


def _broadcast_round_trip(request: trtllm.Request | ExecutorRequest) -> ExecutorRequest:
    items = [RequestQueueItem(42, request)]
    return pickle.loads(pickle.dumps(items))[0].request


@pytest.mark.parametrize("watermarking", [None, False])
def test_request_envelope_preserves_watermark_opt_out(watermarking) -> None:
    request = trtllm.Request(input_token_ids=[1, 2, 3], max_tokens=10)
    request.py_watermarking = watermarking  # pyrefly: ignore [missing-attribute]
    restored = _broadcast_round_trip(request)
    # A non-root rank must see the opt-out, or it samples a different token than the leader.
    assert restored.inputs.watermarking is watermarking
    assert executor_request_to_llm_request(42, restored, [], False).py_watermarking is watermarking


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("original_end_id", [None, 99])
def test_request_broadcast_preserves_python_inputs(enabled, original_end_id) -> None:
    request = trtllm.Request(
        input_token_ids=[1, 2, 3],
        max_tokens=10,
        end_id=-1,
        output_config=trtllm.OutputConfig(return_perf_metrics=True),
    )
    # pyrefly: ignore [missing-attribute]
    request.py_logprobs_mode = LogprobMode.PROCESSED if enabled else LogprobMode.RAW
    request.py_logprobs_simple_format = enabled  # pyrefly: ignore [missing-attribute]
    request.py_return_routed_experts = enabled  # pyrefly: ignore [missing-attribute]
    request.py_original_end_id = original_end_id  # pyrefly: ignore [missing-attribute]
    request.py_context_logits_explicit = enabled  # pyrefly: ignore [missing-attribute]
    request.py_prompt_logprobs = 3 if enabled else 0  # pyrefly: ignore [missing-attribute]
    request.py_prompt_logprobs_simple_format = enabled  # pyrefly: ignore [missing-attribute]
    request.py_arrival_time = 123.0  # pyrefly: ignore [missing-attribute]

    restored = _broadcast_round_trip(request)
    for attribute in (
        "py_context_logits_explicit",
        "py_prompt_logprobs",
        "py_prompt_logprobs_simple_format",
        "py_logprobs_mode",
        "py_logprobs_simple_format",
        "py_return_routed_experts",
        "py_original_end_id",
        "py_arrival_time",
    ):
        assert getattr(restored.inputs, attribute.removeprefix("py_")) == getattr(
            request, attribute
        )

    translated = executor_request_to_llm_request(42, restored, [], False)
    assert translated.py_context_logits_explicit is enabled
    # pyrefly: ignore [missing-attribute]
    assert translated.py_prompt_logprobs == request.py_prompt_logprobs
    assert translated.py_prompt_logprobs_simple_format is enabled
    # pyrefly: ignore [missing-attribute]
    assert translated.py_logprobs_mode == request.py_logprobs_mode
    assert translated.py_logprobs_simple_format is enabled
    assert translated.py_return_routed_experts is enabled
    assert translated.py_original_end_id == original_end_id
    translated.finish_by_reason(trtllm.FinishReason.CANCELLED)
    response = translated.create_response()
    assert response is not None
    metrics = response.result.get_result().request_perf_metrics
    assert metrics.timing_metrics.arrival_time == datetime.timedelta(seconds=123)


def test_request_broadcast_preserves_absent_python_input_defaults() -> None:
    restored = _broadcast_round_trip(
        trtllm.Request(input_token_ids=[1, 2, 3], max_tokens=10, end_id=7)
    )
    assert restored.inputs.original_end_id == 7
    translated = executor_request_to_llm_request(42, restored, [], False)
    assert translated.py_logprobs_mode == LogprobMode.RAW
    assert translated.py_logprobs_simple_format is False
    assert translated.py_return_routed_experts is False
    assert translated.py_original_end_id == 7


@pytest.mark.parametrize("position_ids", [None, [4, 5, 6]])
@pytest.mark.parametrize("override", [None, [], [7, 8, 9]])
def test_request_translation_preserves_position_ids_after_broadcast(position_ids, override) -> None:
    restored = _broadcast_round_trip(
        trtllm.Request(input_token_ids=[1, 2, 3], max_tokens=10, position_ids=position_ids)
    )
    translated = executor_request_to_llm_request(42, restored, [], False, position_ids=override)
    assert translated.py_position_ids == (position_ids if override is None else override)


@pytest.mark.parametrize("output_length", [None, 6])
def test_request_translation_preserves_direct_encoder_inputs_after_broadcast(output_length) -> None:
    features = torch.arange(96, dtype=torch.float32).reshape(12, 8)
    restored = _broadcast_round_trip(
        trtllm.Request(
            input_token_ids=[1, 2, 3],
            max_tokens=10,
            encoder_input_features=features,
            encoder_output_length=output_length,
            sampling_config=trtllm.SamplingConfig(num_return_sequences=2),
        )
    )
    assert restored.encoder_output_length == output_length
    translated = executor_request_to_llm_request(42, restored, [43], False)
    for request in (translated, *translated.child_requests):
        torch.testing.assert_close(request.py_encoder_input_features, features)
        assert request.py_encoder_input_features is translated.py_encoder_input_features
        assert request.encoder_output_len == (12 if output_length is None else output_length)
        assert request.state == LlmRequestState.ENCODER_INIT
        request.pause(20)
        assert request.state == LlmRequestState.ENCODER_INIT


@pytest.mark.parametrize("output_length", [None, 6])
def test_request_translation_preserves_token_encoder_output_length(output_length) -> None:
    restored = _broadcast_round_trip(
        trtllm.Request(
            input_token_ids=[1, 2, 3],
            max_tokens=10,
            encoder_input_token_ids=[4, 5, 6, 7],
            encoder_output_length=output_length,
        )
    )
    translated = executor_request_to_llm_request(42, restored, [], False)
    assert translated.encoder_output_len == (4 if output_length is None else output_length)
    assert translated.state == LlmRequestState.ENCODER_INIT


@pytest.mark.parametrize("direct_output_length", [None, 6, 7])
@pytest.mark.parametrize("direct_features", [False, True])
def test_request_translation_resolves_encoder_input_routes(
    direct_features, direct_output_length
) -> None:
    features = torch.ones(12, 8)
    request = trtllm.Request(
        input_token_ids=[1, 2, 3],
        max_tokens=10,
        encoder_input_features=features if direct_features else None,
        encoder_output_length=direct_output_length,
    )
    request.py_multimodal_data = {  # pyrefly: ignore [missing-attribute]
        "audio": {"encoder_input_features": features, "encoder_output_len": 6}
    }
    restored = _broadcast_round_trip(request)
    if direct_features:
        with pytest.raises(ValueError, match="Specify encoder_input_features either directly"):
            executor_request_to_llm_request(42, restored, [], False)
    elif direct_output_length == 7:
        with pytest.raises(ValueError, match="encoder_output_length conflicts"):
            executor_request_to_llm_request(42, restored, [], False)
    else:
        translated = executor_request_to_llm_request(42, restored, [], False)
        torch.testing.assert_close(translated.py_encoder_input_features, features)
        assert translated.encoder_output_len == 6
        assert translated.state == LlmRequestState.ENCODER_INIT


def test_request_translation_requires_multimodal_encoder_output_length() -> None:
    request = trtllm.Request(input_token_ids=[1, 2, 3], max_tokens=10)
    # pyrefly: ignore [missing-attribute]
    request.py_multimodal_data = {"audio": {"encoder_input_features": torch.ones(12, 8)}}
    with pytest.raises(ValueError, match="without encoder_output_len"):
        executor_request_to_llm_request(42, _broadcast_round_trip(request), [], False)


@pytest.mark.parametrize("seed", [None, 11])
def test_child_factory_owns_inputs_and_resets_execution_state(seed) -> None:
    features = torch.ones(12, 8)
    parent = LlmRequest(
        request_id=42,
        input_tokens=[1, 2, 3],
        max_new_tokens=10,
        sampling_config=trtllm.SamplingConfig(seed=seed, num_return_sequences=3),
        is_streaming=True,
        client_id=7,
        return_log_probs=True,
        return_generation_logits=True,
        exclude_last_generation_logits=True,
        stop_words_list=[[4, 5]],
        embedding_bias=torch.ones(8),
        position_ids=[7, 8, 9],
        encoder_input_features=features,
        encoder_output_len=6,
        py_multimodal_data={"embedding": torch.ones(2, 8)},
        py_lora_ckpt_source="hf",
        draft_tokens=[10, 11],
    )
    parent.py_bad_words = [[6, 7]]
    parent.py_original_end_id = 99
    parent.seq_slot = 4
    parent.py_seq_slot = 4
    parent.py_batch_idx = 3
    parent.py_decoding_iter = 5
    parent.py_total_draft_tokens = 8
    parent.py_per_pos_drafted[0] = 8
    parent.py_draft_tokens = [99]
    parent.py_encoder_output_ready_event = object()
    parent.py_encoder_output = torch.ones(6, 8)
    parent.py_perf_timing = object()
    parent.py_kv_transfer_timed_out = True
    parent.py_connector_allocation_reported = True
    vars(parent)["py_unclassified_state"] = object()
    parent.py_result.diff.context_logits_list.append(torch.ones(3, 8))

    for child_id in (43, 44):
        parent.create_child_request(child_id)
    child, sibling = parent.child_requests
    assert parent._native_child_requests[0] is child  # pyrefly: ignore [missing-attribute]
    assert parent._native_child_requests[1] is sibling  # pyrefly: ignore [missing-attribute]
    assert parent.sampling_config.seed == (seed or 0)
    assert child.sampling_config.seed == (seed or 0) + 1
    assert sibling.sampling_config.seed == (seed or 0) + 2
    assert child.parent_request_id == 42
    assert child.py_request_id == 43
    assert child.py_client_id == 7
    assert child.py_lora_ckpt_source == "hf"
    assert child.child_requests == []
    assert child._native_child_requests == []
    assert child.seq_slot is None
    assert child.py_seq_slot is None
    assert child.py_batch_idx is None
    assert child.py_decoding_iter == 0
    assert child.py_total_draft_tokens == 0
    assert child.py_per_pos_drafted[0] == 0
    assert child.py_draft_tokens == [10, 11]
    assert child.py_mm_encoder_event is None
    assert child.py_mm_encoder_state is None
    assert child.py_encoder_output_ready_event is None
    assert child.py_encoder_output is None
    assert child.py_perf_timing is None
    assert child.py_kv_transfer_timed_out is False
    assert child.py_connector_allocation_reported is False
    assert not hasattr(child, "py_unclassified_state")
    assert child.py_result is not parent.py_result
    assert child.py_result.diff.context_logits_list == []
    assert child.py_result._exclude_last_generation_logits is True
    assert child.py_result._generation_logits is not None
    assert child.py_result._log_probs is not None
    assert child.py_result._log_probs is not parent.py_result._log_probs
    assert child.py_encoder_input_features is features
    assert sibling.py_encoder_input_features is features
    assert child.encoder_output_len == 6
    assert child.py_original_end_id == 99
    assert (
        child.py_multimodal_data["embedding"].data_ptr()
        != parent.py_multimodal_data["embedding"].data_ptr()
    )
    child.py_embedding_bias.add_(1)
    torch.testing.assert_close(parent.py_embedding_bias, torch.ones(8))
    child.py_position_ids[0] = 100
    child.py_stop_words_list[0][0] = 100
    child.py_bad_words[0][0] = 100
    assert parent.py_position_ids == [7, 8, 9]
    assert sibling.py_position_ids == [7, 8, 9]
    assert parent.py_stop_words_list == [[4, 5]]
    assert parent.py_bad_words == [[6, 7]]
    child.seq_slot = 9
    assert parent._native_child_requests[0].seq_slot == 9  # pyrefly: ignore [missing-attribute]


@pytest.mark.parametrize("processor_count", [None, 0, 2])
def test_child_factory_copies_processor_list_and_preserves_callables(processor_count) -> None:
    class StatefulProcessor:
        def __init__(self):
            self.state = []

        def __call__(self, logits):
            return logits

        def __deepcopy__(self, memo):
            raise AssertionError("User-supplied processors must not be deep-copied")

    processors = (
        None if processor_count is None else [StatefulProcessor() for _ in range(processor_count)]
    )
    parent = LlmRequest(
        request_id=42,
        input_tokens=[1, 2, 3],
        max_new_tokens=10,
        sampling_config=trtllm.SamplingConfig(num_return_sequences=3),
        is_streaming=False,
        py_logits_post_processors=processors,
    )
    parent.create_child_request(43)
    parent.create_child_request(44)
    child, sibling = parent.child_requests
    assert parent.py_sequence_group is not None
    assert child.py_sequence_group is sibling.py_sequence_group is parent.py_sequence_group
    if processors is None:
        assert child.py_logits_post_processors is None
        assert sibling.py_logits_post_processors is None
        return

    child_processors = child.py_logits_post_processors
    sibling_processors = sibling.py_logits_post_processors
    assert parent.py_logits_post_processors is processors
    assert child_processors is not processors
    assert sibling_processors is not processors
    assert child_processors is not sibling_processors
    for original, child_processor, sibling_processor in zip(
        processors, child_processors, sibling_processors, strict=True
    ):
        assert child_processor is original
        assert sibling_processor is original
        assert child_processor.state is original.state

    child_processors.append(StatefulProcessor())
    assert len(processors) == processor_count
    assert len(sibling_processors) == processor_count


@pytest.mark.parametrize("runtime_field", ["py_mm_encoder_state", "py_mm_encoder_event"])
def test_child_factory_rejects_multimodal_encoder_ownership(runtime_field) -> None:
    parent = LlmRequest(
        request_id=42,
        input_tokens=[1, 2, 3],
        max_new_tokens=10,
        sampling_config=trtllm.SamplingConfig(num_return_sequences=2),
        is_streaming=False,
        py_multimodal_data={"embedding": torch.ones(2, 8)},
    )
    runtime_value = object()
    setattr(parent, runtime_field, runtime_value)
    with pytest.raises(RuntimeError, match="before MM encoder admission"):
        parent.create_child_request(43)
    assert parent.child_requests == []
    assert parent._native_child_requests == []  # pyrefly: ignore [missing-attribute]
    assert parent.sampling_config.seed is None
    assert getattr(parent, runtime_field) is runtime_value

    setattr(parent, runtime_field, None)
    parent.create_child_request(43)
    assert parent.child_requests[0].sampling_config.seed == 1


@pytest.mark.parametrize("streaming", [False, True])
def test_child_factory_shares_only_sequence_group_completion(streaming) -> None:
    parent = LlmRequest(
        request_id=42,
        input_tokens=[1, 2, 3],
        max_new_tokens=10,
        sampling_config=trtllm.SamplingConfig(num_return_sequences=3),
        is_streaming=streaming,
    )
    parent.create_child_request(43)
    parent.create_child_request(44)
    child, sibling = parent.child_requests
    group = parent.py_sequence_group
    assert child.py_sequence_group is group and sibling.py_sequence_group is group
    assert group.size == 3
    assert not parent.is_finished
    for request, expected_final in ((child, False), (parent, False), (sibling, True)):
        request.finish_by_reason(trtllm.FinishReason.CANCELLED)
        response = request.create_response()
        assert response is not None
        assert response.request_id == 42
        assert response.result.get_result().is_sequence_final
        assert response.result.is_final is expected_final
    assert child.is_finished
    assert sibling.is_finished
    # Only the third distinct sequence completes the group; a repeat does not count.
    assert [group.retire(i) for i in (43, 43, 42, 44)] == [False, False, False, True]


@pytest.mark.parametrize(
    ("request_type", "decoding_iter", "finished", "expected"),
    [
        (LlmRequestType.LLMREQUEST_TYPE_CONTEXT_AND_GENERATION, 1, True, True),
        (LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY, 1, True, True),
        # Cancelled before its last context chunk was sampled.
        (LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY, 0, True, True),
        (LlmRequestType.LLMREQUEST_TYPE_CONTEXT_AND_GENERATION, 1, False, False),
        (LlmRequestType.LLMREQUEST_TYPE_CONTEXT_AND_GENERATION, 2, True, False),
        # Ended by the first token it received: it ran no context pass here.
        (LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY, 1, True, False),
    ],
)
@pytest.mark.parametrize("return_perf_metrics", [False, True])
def test_response_says_whether_its_request_ended_after_the_context_pass(
    request_type, decoding_iter, finished, expected, return_perf_metrics
) -> None:
    request = LlmRequest(
        request_id=42,
        input_tokens=[1, 2, 3],
        max_new_tokens=10,
        sampling_config=trtllm.SamplingConfig(),
        is_streaming=True,
        return_perf_metrics=return_perf_metrics,
    )
    request.py_llm_request_type = request_type
    request.py_decoding_iter = decoding_iter
    if finished:
        request.finish_by_reason(trtllm.FinishReason.CANCELLED)
    else:
        request.state = LlmRequestState.GENERATION_IN_PROGRESS
        request.add_new_tokens([4])
    response = request.create_response()
    assert response is not None
    assert response.result.is_final is finished
    assert response.result.ends_after_context is expected
    assert response.result.return_perf_metrics is return_perf_metrics


@pytest.mark.parametrize("input_field", ["py_multimodal_data", "py_disaggregated_params"])
def test_child_factory_failure_does_not_register_a_partial_child(input_field) -> None:
    class UncopyableInput:
        def __deepcopy__(self, memo):
            raise ValueError("input copy failed")

    parent = LlmRequest(
        request_id=42,
        input_tokens=[1, 2, 3],
        max_new_tokens=10,
        sampling_config=trtllm.SamplingConfig(num_return_sequences=2),
        is_streaming=False,
    )
    setattr(parent, input_field, UncopyableInput())
    with pytest.raises(ValueError, match="input copy failed"):
        parent.create_child_request(43)
    assert parent.child_requests == []
    assert parent._native_child_requests == []  # pyrefly: ignore [missing-attribute]
    assert parent.sampling_config.seed is None
    setattr(parent, input_field, None)
    parent.create_child_request(43)
    assert parent.child_requests[0].sampling_config.seed == 1
    with pytest.raises(RuntimeError, match="A child request cannot create its own child"):
        parent.child_requests[0].create_child_request(44)
    with pytest.raises(RuntimeError, match="Cannot create child requests more than"):
        parent.create_child_request(44)


def test_native_parent_retains_child_python_inputs_without_a_reference_cycle() -> None:
    parent = LlmRequest(
        request_id=42,
        input_tokens=[1, 2, 3],
        max_new_tokens=10,
        sampling_config=trtllm.SamplingConfig(num_return_sequences=2),
        is_streaming=False,
        position_ids=[7, 8, 9],
    )
    parent.create_child_request(43)
    child_ref = weakref.ref(parent.child_requests[0])
    parent_ref = weakref.ref(parent)
    parent.child_requests.clear()
    gc.collect()
    assert child_ref() is not None
    assert child_ref().py_position_ids == [7, 8, 9]
    del parent
    gc.collect()
    assert parent_ref() is None
    assert child_ref() is None


def test_executor_request_to_llm_request_adopts_context_phase_draft_tokens() -> None:
    request_id = 42
    first_gen_tokens = [100]
    draft_tokens = [101, 102, 103]
    context_phase_params = trtllm.ContextPhaseParams(
        first_gen_tokens,
        request_id,
        None,
        draft_tokens,
        None,
        None,
    )
    executor_request = trtllm.Request(
        input_token_ids=[1, 2, 3],
        max_tokens=10,
        type=trtllm.RequestType.REQUEST_TYPE_GENERATION_ONLY,
        context_phase_params=context_phase_params,
    )

    llm_request = executor_request_to_llm_request(
        request_id,
        executor_request,
        child_req_ids=[],
        exclude_last_generation_logits=False,
    )

    assert llm_request.is_generation_only_request
    assert llm_request.has_draft_tokens()
    assert llm_request.num_draft_tokens == len(draft_tokens)
    assert llm_request.draft_tokens == draft_tokens
    assert llm_request.py_draft_tokens == draft_tokens
    assert llm_request.context_phase_params.draft_tokens == draft_tokens


def test_long_prompt_admitted_through_int32_array_equals_list_path() -> None:
    """A 128K-token generation-only prompt reaches the LlmRequest through the
    owned int32 array exactly as through a token list."""
    prompt = [(i * 7919) % 129280 for i in range(128 * 1024)]
    executor_request = trtllm.Request(
        input_token_ids=prompt,
        max_tokens=16,
        type=trtllm.RequestType.REQUEST_TYPE_GENERATION_ONLY,
        context_phase_params=trtllm.ContextPhaseParams([100], 1, None, None, None, None),
    )

    tokens = executor_request.get_input_token_ids_array()
    assert tokens.dtype == np.int32 and tokens.flags["C_CONTIGUOUS"]
    tokens[0] += 1  # The array owns a copy; the request keeps its prompt.
    assert executor_request.input_token_ids[0] == prompt[0]

    from_array = executor_request_to_llm_request(
        1, executor_request, child_req_ids=[], exclude_last_generation_logits=False
    )
    from_list = executor_request_to_llm_request(
        2,
        executor_request,
        child_req_ids=[],
        exclude_last_generation_logits=False,
        input_token_ids=executor_request.input_token_ids,
    )

    assert from_array.get_tokens(0) == prompt
    assert from_list.get_tokens(0) == prompt
    assert from_array.prompt_len == from_list.prompt_len == len(prompt)
    assert from_array.is_disagg_generation_init_state


_I32_PROMPT = [7, 0, 2**31 - 1, 3, 151_643]


def test_executor_request_to_llm_request_ingests_int32_tokens() -> None:
    executor_request = trtllm.Request(input_token_ids=_I32_PROMPT, max_tokens=4)
    tokens = executor_request.get_input_token_ids_array()
    assert tokens.dtype == np.int32 and tokens.tolist() == _I32_PROMPT
    tokens[0] = -5  # an owned copy
    assert executor_request.input_token_ids == _I32_PROMPT

    llm_request = executor_request_to_llm_request(
        3, executor_request, child_req_ids=[], exclude_last_generation_logits=False
    )
    assert llm_request.get_tokens(0) == _I32_PROMPT
    assert llm_request.orig_prompt_len == len(_I32_PROMPT)


@pytest.mark.parametrize(
    "dtype, stride", [(np.int32, 1), (np.int64, 1), (np.int32, 2)], ids=["i32", "i64", "strided"]
)
def test_llm_request_ctor_copies_token_ndarray(dtype, stride) -> None:
    # Only a contiguous int32 array is memcpy'd; any other array takes the sequence cast.
    tokens = np.repeat(np.asarray(_I32_PROMPT, dtype=dtype), stride)[::stride]
    request = CppLlmRequest(
        request_id=1,
        max_new_tokens=4,
        input_tokens=tokens,
        sampling_config=trtllm.SamplingConfig(),
        is_streaming=False,
    )
    tokens[:] = 0
    assert request.get_tokens(0) == _I32_PROMPT


def test_executor_request_to_llm_request_owns_end_id_in_python() -> None:
    executor_request = trtllm.Request(
        input_token_ids=[1, 2, 3],
        max_tokens=10,
        sampling_config=trtllm.SamplingConfig(num_return_sequences=2),
        end_id=7,
    )

    llm_request = executor_request_to_llm_request(
        42,
        executor_request,
        child_req_ids=[43],
        exclude_last_generation_logits=False,
    )

    assert llm_request.py_end_id == 7
    assert llm_request.child_requests[0].py_end_id == 7


@pytest.mark.parametrize("shape", [(12, 8), (12, 3, 2, 2)])
@pytest.mark.parametrize("output_length", [None, 6])
def test_encoder_feature_metadata_drives_native_request(shape, output_length) -> None:
    features = torch.ones(shape)
    request = LlmRequest(
        request_id=42,
        max_new_tokens=10,
        input_tokens=[1, 2, 3],
        sampling_config=trtllm.SamplingConfig(),
        is_streaming=False,
        encoder_input_tokens=[4, 5],
        encoder_input_features=features,
        encoder_output_len=output_length,
    )
    # Feature length takes precedence over token length, while explicit output
    # length accounts for encoder downsampling.
    assert request.encoder_output_len == (12 if output_length is None else output_length)
    assert request.py_encoder_input_features is features
    request.validate(10, 30, 0)
    request.pause(20)
    assert request.state.name == "ENCODER_INIT"
    assert request.py_encoder_input_features is features


def test_executor_request_to_llm_request_owns_encoder_features_in_python() -> None:
    features = torch.arange(96, dtype=torch.float32).reshape(12, 8)
    executor_request = trtllm.Request(
        input_token_ids=[1, 2, 3],
        max_tokens=10,
        sampling_config=trtllm.SamplingConfig(num_return_sequences=3),
    )
    executor_request.py_multimodal_data = {  # pyrefly: ignore [missing-attribute]
        "audio": {"encoder_input_features": features, "encoder_output_len": 6}
    }
    llm_request = executor_request_to_llm_request(
        42, executor_request, child_req_ids=[43, 44], exclude_last_generation_logits=False
    )
    child, sibling = llm_request.child_requests
    assert llm_request.py_encoder_input_features is features
    for request in (llm_request, child, sibling):
        assert request.py_encoder_input_features is features
        assert request.py_encoder_input_features.data_ptr() == features.data_ptr()
        assert request.encoder_output_len == 6
        assert request.state.name == "ENCODER_INIT"
        request.validate(10, 30, 0)
        request.pause(20)
        assert request.state.name == "ENCODER_INIT"
        assert request.encoder_output_len == 6

        assert request.py_encoder_input_features is features

    child.py_encoder_input_features = child.py_encoder_input_features.clone()
    child.py_encoder_input_features.add_(1)
    assert child.py_encoder_input_features.data_ptr() != features.data_ptr()
    torch.testing.assert_close(child.py_encoder_input_features, features + 1)
    assert llm_request.py_encoder_input_features is features
    assert sibling.py_encoder_input_features is features
    torch.testing.assert_close(features, torch.arange(96, dtype=torch.float32).reshape(12, 8))


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("mode", [LogprobMode.RAW, LogprobMode.PROCESSED])
def test_logprob_flag_is_python_owned(enabled, mode) -> None:
    executor_request = trtllm.Request(
        input_token_ids=[1, 2, 3],
        max_tokens=10,
        sampling_config=trtllm.SamplingConfig(num_return_sequences=2),
        output_config=trtllm.OutputConfig(return_log_probs=enabled),
    )
    request = executor_request_to_llm_request(
        42, executor_request, child_req_ids=[43], exclude_last_generation_logits=False
    )
    assert request.py_return_log_probs is enabled
    assert request.child_requests[0].py_return_log_probs is enabled
    assert not hasattr(request, "return_log_probs")
    assert (request.py_result._log_probs is not None) is enabled
    if enabled:
        assert request.child_requests[0].py_result._log_probs is not request.py_result._log_probs
    request.py_logprobs_mode = mode
    request.py_seq_slot = 0
    slot_params = SlotSamplingParams(num_slots=1, device="cpu")
    slot_params.admit([request], torch.tensor([0]))
    assert slot_params.need_raw_logprobs == [enabled and mode == LogprobMode.RAW]
    assert slot_params.need_processed_logprobs == [enabled and mode == LogprobMode.PROCESSED]


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("beam_width", [1, 2])
@pytest.mark.parametrize("simple_format", [False, True])
def test_python_logprob_response_snapshots(streaming, beam_width, simple_format) -> None:
    request = LlmRequest(
        request_id=42,
        max_new_tokens=10,
        input_tokens=[1, 2, 3],
        sampling_config=trtllm.SamplingConfig(beam_width=beam_width),
        is_streaming=streaming,
        return_log_probs=True,
        logprobs_simple_format=simple_format,
    )
    request.state = (
        LlmRequestState.GENERATION_IN_PROGRESS if streaming else LlmRequestState.GENERATION_COMPLETE
    )
    first_probs = [[-0.5] if simple_format else [{4: Logprob(-0.5)}] for _ in range(beam_width)]
    next_probs = [[-0.25] if simple_format else [{5: Logprob(-0.25)}] for _ in range(beam_width)]
    request.add_new_tokens([4] * beam_width)
    request.py_result.set_log_probs(first_probs, [-0.5] * beam_width)
    first_response = request.create_response()
    assert first_response is not None
    # Exercise the IPC snapshot boundary for beam-search results, which replace
    # all logprobs each iteration rather than emitting greedy streaming deltas.
    snapshot = pickle.loads(pickle.dumps(first_response))
    native_result = first_response.result.get_result()
    assert not hasattr(native_result, "log_probs")
    assert not hasattr(native_result, "cum_log_probs")
    assert snapshot.result.log_probs == first_probs
    assert snapshot.result.cum_log_probs == [-0.5] * beam_width
    request.add_new_tokens([5] * beam_width)
    if beam_width > 1:
        request.py_result.set_log_probs(
            [first + next_ for first, next_ in zip(first_probs, next_probs)],
            [-0.75] * beam_width,
        )
    else:
        request.py_result.append_log_probs(next_probs)
    request.state = LlmRequestState.GENERATION_COMPLETE
    final_response = request.create_response()
    assert final_response is not None
    expected = (
        next_probs
        if streaming and beam_width == 1
        else [first + next_ for first, next_ in zip(first_probs, next_probs)]
    )
    assert final_response.result.log_probs == expected
    assert final_response.result.cum_log_probs == [-0.75] * beam_width
    assert snapshot.result.log_probs == first_probs
    assert snapshot.result.cum_log_probs == [-0.5] * beam_width
    if streaming and beam_width == 1:
        assert first_response.result.log_probs == first_probs
        assert first_response.result.cum_log_probs == [-0.5]


@pytest.mark.parametrize("streaming", [False, True])
def test_optional_tensor_results_are_python_owned(streaming) -> None:
    executor_request = trtllm.Request(
        input_token_ids=[1, 2, 3],
        max_tokens=4,
        streaming=streaming,
        sampling_config=trtllm.SamplingConfig(num_return_sequences=2),
        output_config=trtllm.OutputConfig(
            return_context_logits=True,
            return_generation_logits=True,
            return_encoder_output=True,
            additional_model_outputs=[trtllm.AdditionalModelOutput("hidden", True)],
        ),
    )
    request = executor_request_to_llm_request(
        42, executor_request, child_req_ids=[43], exclude_last_generation_logits=False
    )
    assert request.py_return_context_logits
    assert request.py_return_generation_logits
    assert request.py_return_encoder_output
    assert request.child_requests[0].py_return_encoder_output
    for name in ("return_context_logits", "return_generation_logits", "alloc_context_logits"):
        assert not hasattr(request, name)
    context = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    generation = torch.arange(4, dtype=torch.float32).reshape(1, 1, 4)
    encoder = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    # Preallocate CPU storage so these response tests do not require CUDA or
    # pinned-memory allocation, while exercising the real append/get methods.
    request.py_result._context_logits._storage = torch.empty(3, 1, 4)
    request.py_result._context_logits.beam_width = 1
    request.py_result._generation_logits.use_chunked_generation_logits = False
    request.py_result._generation_logits._storage = torch.empty(4, 1, 4)
    request.py_result._generation_logits.beam_width = 1
    request.py_result.append_context_logits(context)
    request.py_result.append_generation_logits(generation)
    request.py_result.set_encoder_output(encoder)
    request.py_result.append_additional_context_outputs("hidden", context)
    request.py_result.append_additional_generation_outputs("hidden", generation)
    request.add_new_token(4, 0)
    request.state = LlmRequestState.GENERATION_COMPLETE
    response = request.create_response()
    assert response is not None
    native = response.result.get_result()
    for name in (
        "context_logits",
        "generation_logits",
        "encoder_output",
        "additional_outputs",
        "spec_dec_fast_logits_info",
    ):
        assert not hasattr(native, name)
    torch.testing.assert_close(response.result.context_logits, context)
    torch.testing.assert_close(response.result.generation_logits, generation.transpose(0, 1))
    torch.testing.assert_close(response.result.encoder_output, encoder)
    torch.testing.assert_close(response.result.additional_context_outputs["hidden"], context)
    torch.testing.assert_close(response.result.additional_generation_outputs["hidden"], generation)


@pytest.mark.parametrize("estimate", [None, 0, 5000])
def test_executor_request_to_llm_request_copies_uncached_prefill_estimate(estimate) -> None:
    """Router estimates survive conversion and fan-out, with independent aging."""
    request = trtllm.Request(
        input_token_ids=[1, 2, 3],
        max_tokens=10,
        sampling_config=trtllm.SamplingConfig(num_return_sequences=3),
    )
    if estimate is not None:
        request.py_uncached_prefill_tokens = estimate  # pyrefly: ignore [missing-attribute]
    parent = executor_request_to_llm_request(
        42, request, child_req_ids=[43, 44], exclude_last_generation_logits=False
    )
    child, sibling = parent.child_requests
    assert parent.py_uncached_prefill_tokens == estimate
    assert child.py_uncached_prefill_tokens == estimate
    assert sibling.py_uncached_prefill_tokens == estimate

    # The scheduler clears an aged-out request's estimate independently.
    child.py_uncached_prefill_tokens = None
    assert parent.py_uncached_prefill_tokens == estimate
    assert sibling.py_uncached_prefill_tokens == estimate


def test_executor_request_to_llm_request_owns_position_ids_in_python() -> None:
    position_ids = [4, 7, 9]
    executor_request = trtllm.Request(
        input_token_ids=[1, 2, 3],
        max_tokens=10,
        sampling_config=trtllm.SamplingConfig(num_return_sequences=2),
    )

    llm_request = executor_request_to_llm_request(
        42,
        executor_request,
        child_req_ids=[43],
        exclude_last_generation_logits=False,
        position_ids=position_ids,
    )

    assert llm_request.py_position_ids == position_ids
    assert llm_request.child_requests[0].py_position_ids == position_ids
    assert llm_request.child_requests[0].py_position_ids is not llm_request.py_position_ids


def test_executor_request_to_llm_request_owns_guided_decoding_params_in_python() -> None:
    params = trtllm.GuidedDecodingParams(trtllm.GuidedDecodingParams.GuideType.REGEX, guide=r"\d+")
    executor_request = trtllm.Request(
        input_token_ids=[1, 2, 3],
        max_tokens=10,
        sampling_config=trtllm.SamplingConfig(num_return_sequences=2),
        guided_decoding_params=params,
    )

    llm_request = executor_request_to_llm_request(
        42,
        executor_request,
        child_req_ids=[43],
        exclude_last_generation_logits=False,
    )

    assert llm_request.py_guided_decoding_params.guide == params.guide
    child_params = llm_request.child_requests[0].py_guided_decoding_params
    assert child_params.guide == params.guide
    assert child_params is not llm_request.py_guided_decoding_params


def test_executor_request_to_llm_request_owns_mrope_data_in_python() -> None:
    rotary_cos_sin = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    position_deltas = torch.tensor([-3], dtype=torch.int32)
    position_ids = torch.arange(9, dtype=torch.int32).reshape(3, 1, 3)
    executor_request = trtllm.Request(
        input_token_ids=[1, 2, 3],
        max_tokens=10,
        sampling_config=trtllm.SamplingConfig(num_return_sequences=2),
        mrope_config=trtllm.MropeConfig(rotary_cos_sin, position_deltas),
    )
    # pyrefly: ignore [missing-attribute]
    executor_request.py_multimodal_data = {"mrope_config": {"mrope_position_ids": position_ids}}

    llm_request = executor_request_to_llm_request(
        42,
        executor_request,
        child_req_ids=[43],
        exclude_last_generation_logits=False,
    )

    mrope_config = llm_request.py_multimodal_data["mrope_config"]
    assert mrope_config["mrope_position_ids"] is position_ids
    torch.testing.assert_close(mrope_config["mrope_rotary_cos_sin"], rotary_cos_sin)
    torch.testing.assert_close(mrope_config["mrope_position_deltas"], position_deltas)
    child_config = llm_request.child_requests[0].py_multimodal_data["mrope_config"]
    torch.testing.assert_close(child_config["mrope_rotary_cos_sin"], rotary_cos_sin)
    assert child_config["mrope_rotary_cos_sin"].data_ptr() != rotary_cos_sin.data_ptr()
    torch.testing.assert_close(child_config["mrope_position_deltas"], position_deltas)
    assert child_config["mrope_position_deltas"].data_ptr() != position_deltas.data_ptr()
    torch.testing.assert_close(child_config["mrope_position_ids"], position_ids)
    assert child_config["mrope_position_ids"].data_ptr() != position_ids.data_ptr()


def _make_broadcast_item(req_id):
    return RequestQueueItem(
        req_id,
        SimpleNamespace(
            py_logits_post_processors=None,
            py_multimodal_data=None,
            py_scheduling_params=None,
            py_num_logprobs=None,
            py_disaggregated_params=None,
            py_conversation_params=None,
            py_lora_path=None,
        ),
    )


class _SingleRoundDist:
    """Fake transport recording the collectives RequestBroadcaster issues.

    ``broadcast_or_none`` behaves like the real one: the root's object comes
    back on the root, ``received`` stands for what a non-root rank gets.
    """

    mapping: Mapping

    def __init__(
        self,
        rank,
        *,
        world_size=2,
        has_pp=False,
        supports=True,
        received=None,
        received_header=None,
    ):
        self.rank = rank
        self.world_size = world_size
        self.tp_size = world_size
        self.cp_size = 1
        self.has_pp = has_pp
        # Single PP stage that is both first and last: the PP route then only
        # runs its intra-stage tp_cp_broadcast (no send/recv chain).
        self.pp_size = 2 if has_pp else 1
        self.is_first_pp_rank = True
        self.is_last_pp_rank = True
        self.supports_single_round_broadcast = supports
        self._received = received
        self._received_header = received_header
        self.calls = []
        # Collectives the single-round transport spends: the size word, plus the payload when there is one.
        self.collectives = 0

    def tp_cp_broadcast(self, obj, root=0, **kwargs):
        self.calls.append(("tp_cp_broadcast", obj))
        return obj

    # Resolved (not called) by the PP route on a first-and-last stage.
    def send_object(self, *args, **kwargs):
        raise AssertionError("no PP send expected on a first-and-last stage")

    isend_object = recv_object = send_object

    def broadcast_or_none(self, obj, root=0):
        self.calls.append(("broadcast_or_none", obj))
        received = obj if self.rank == root else self._received
        self.collectives += 1 + (received is not None)
        return received

    def broadcast_or_none_with_header(self, obj, header, root=0):
        self.calls.append(("broadcast_or_none_with_header", obj, list(header)))
        received = obj if self.rank == root else self._received
        self.collectives += 1 + (received is not None)
        return (list(header) if self.rank == root else self._received_header), received

    def broadcast(self, obj, root=0, prefer_cpu=False):
        self.calls.append(("broadcast", obj, prefer_cpu))
        return obj

    # Scalar request-count collectives (main routes them through the int64
    # helpers instead of the object broadcasts).
    def broadcast_int64(self, values, root=0, prefer_cpu=False):
        values = list(values)
        self.calls.append(("broadcast_int64", values, prefer_cpu))
        return values

    def tp_cp_broadcast_int64(self, values, root=0, **kwargs):
        values = list(values)
        self.calls.append(("tp_cp_broadcast_int64", values))
        return values


def test_single_round_empty_iteration_is_one_collective():
    dist = _SingleRoundDist(rank=0)
    hang_detector = MagicMock()
    broadcaster = RequestBroadcaster(dist, hang_detector)

    new_requests = broadcaster.broadcast([])

    assert new_requests == []
    assert dist.calls == [("broadcast_or_none", None)]
    hang_detector.pause.assert_called_once()


def test_single_round_busy_iteration_sends_requests_and_py_objects_once():
    dist = _SingleRoundDist(rank=0)
    broadcaster = RequestBroadcaster(dist, MagicMock())
    items = [_make_broadcast_item(1), _make_broadcast_item(2)]

    new_requests = broadcaster.broadcast(items)

    assert new_requests == items
    assert len(dist.calls) == 1
    kind, payload = dist.calls[0]
    assert kind == "broadcast_or_none"
    assert payload == items


@pytest.mark.parametrize("single_round", [True, False])
def test_owner_broadcast_strips_prompt_before_serialization(single_round: bool) -> None:
    dist = _SingleRoundDist(rank=0, supports=single_round)
    broadcaster = RequestBroadcaster(dist, MagicMock(), prompts_to_owners=True)
    tokens = np.arange(32_768, dtype=np.int32)
    request = ExecutorRequest.adapt(trtllm.Request(input_token_ids=tokens, max_tokens=8))
    request.inputs.conversation_params = ConversationParams(conversation_id="session")
    request.inputs.prompt_trimmed_prefix = 128
    controls = [
        RequestQueueItem(2, is_canceled_request=True),
        RequestQueueItem(CONTROL_REQUEST_ID, control_handler="test"),
        RequestQueueItem(PROFILE_START_REQUEST_ID, profile_config={"num_steps": 5}),
        RequestQueueItem(SHUTDOWN_REQUEST_ID),
    ]
    items = [RequestQueueItem(1, request), *controls]
    assert broadcaster.broadcast(items) is items
    assert dist.calls[-1][0] == ("broadcast_or_none" if single_round else "broadcast")
    wire = pickle.dumps(dist.calls[-1][1])
    assert len(wire) < tokens.nbytes
    peer, *received_controls = pickle.loads(wire)
    assert peer.request.num_input_tokens == 1
    assert peer.num_input_tokens == len(tokens)
    assert peer.request.py_conversation_params.conversation_id == "session"
    assert peer.request.py_prompt_trimmed_prefix == 128
    assert received_controls == controls
    np.testing.assert_array_equal(request.get_input_token_ids_array(), tokens)


def test_single_round_non_root_receives_payload_or_nothing():
    items = [_make_broadcast_item(7)]
    dist = _SingleRoundDist(rank=1, received=items)
    assert RequestBroadcaster(dist, MagicMock()).broadcast([]) == items
    assert dist.calls == [("broadcast_or_none", None)]

    dist = _SingleRoundDist(rank=1, received=None)
    assert RequestBroadcaster(dist, MagicMock()).broadcast([]) == []


def test_single_round_with_a_synchronized_clock_keeps_one_collective_per_empty_iteration():
    """waiting_queue_max_wait_s (sync_clock) on a single-round transport: rank 0's clock and aux ride in the size
    word's header, so an empty iteration still costs one collective and one with requests two."""
    dist = _SingleRoundDist(rank=0)
    broadcaster = RequestBroadcaster(dist, MagicMock(), sync_clock=True)
    broadcaster.aux = 0.25
    with patch("tensorrt_llm._torch.pyexecutor.request_utils.time.monotonic", return_value=12.5):
        assert broadcaster.broadcast([]) == []
    assert dist.collectives == 1
    assert dist.calls == [("broadcast_or_none_with_header", None, [12_500_000, 250_000])]
    assert (broadcaster.rank0_now, broadcaster.rank0_aux) == (12.5, 0.25)

    items = [_make_broadcast_item(3)]
    assert broadcaster.broadcast(items) == items
    assert dist.collectives == 3

    # A non-root rank reads the clock from the header, with or without requests.
    peer = _SingleRoundDist(rank=1, received=None, received_header=[7_000_000, -1])
    broadcaster = RequestBroadcaster(peer, MagicMock(), sync_clock=True)
    assert broadcaster.broadcast([]) == []
    assert (broadcaster.rank0_now, broadcaster.rank0_aux, peer.collectives) == (7.0, None, 1)


def test_the_generic_header_broadcast_rides_with_the_payload_flag():
    """Transports without a single round send the header with the "anything?" flag: no extra round."""
    from tensorrt_llm._torch.distributed.communicator import Distributed

    calls = []
    fake = SimpleNamespace(
        broadcast_int64=lambda values, root=0: calls.append(("int64", list(values)))
        or np.asarray(values),
        broadcast=lambda obj, root=0: calls.append(("object", obj)) or obj,
    )
    assert Distributed.broadcast_or_none_with_header(fake, None, [5, -1]) == ([5, -1], None)
    assert calls == [("int64", [0, 5, -1])]
    calls.clear()
    assert Distributed.broadcast_or_none_with_header(fake, ["r"], [6, 2]) == ([6, 2], ["r"])
    assert calls == [("int64", [1, 6, 2]), ("object", ["r"])]


@pytest.mark.parametrize(
    "kwargs, reason",
    [
        ({"supports": False}, "transport without the single-round path"),
        ({"has_pp": True}, "pipeline route keeps probe + send/recv chain"),
        ({"world_size": 1}, "single rank never broadcasts"),
    ],
)
def test_single_round_falls_back_to_probe_when_not_applicable(kwargs, reason):
    dist = _SingleRoundDist(rank=0, **kwargs)
    broadcaster = RequestBroadcaster(dist, MagicMock())
    items = [_make_broadcast_item(1)]

    new_requests = broadcaster.broadcast(items)

    assert new_requests == items, reason
    assert all(kind != "broadcast_or_none" for kind, *_ in dist.calls), reason


def test_single_round_idle_path_keeps_cpu_probe():
    """prefer_cpu marks the idle path: non-root ranks may park in the probe for
    minutes, so it must stay on the CPU transport (probe first, not the
    GPU-staged single round)."""
    dist = _SingleRoundDist(rank=0)
    broadcaster = RequestBroadcaster(dist, MagicMock())

    new_requests = broadcaster.broadcast([], prefer_cpu=True)

    assert new_requests == []
    assert dist.calls == [("broadcast_int64", [0], True)]


def test_merge_helix_requests_with_padding():
    """Test merge_helix_requests with basic valid input."""

    tokens_per_block = 2

    # Create request item with 13 tokens to get exactly 7 blocks for 4 CP ranks.
    input_tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
    executor_request = trtllm.Request(
        input_token_ids=input_tokens,
        max_tokens=5,
        streaming=False,
        sampling_config=trtllm.SamplingConfig(),
        output_config=trtllm.OutputConfig(),
    )
    request_item = RequestQueueItem(
        id=1,
        request=executor_request,
    )

    for rank in [0, 1, 2, 3]:
        # Test merge_helix_requests with 4 CP ranks.
        result = merge_helix_requests(
            [request_item],
            cp_rank=rank,
            cp_size=4,
            tokens_per_block=tokens_per_block,
            exclude_last_generation_logits=False,
        )

        # Verify the result.
        assert len(result) == 1
        llm_request = result[0]
        from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest

        assert isinstance(llm_request, LlmRequest)
        assert llm_request.request_id == 1
        # Round-robin block distribution across 4 CP ranks (7 blocks total, 2 tokens/block):
        #   rank 0 owns blocks {0, 4} -> tokens [1,2, 9,10]
        #   rank 1 owns blocks {1, 5} -> tokens [3,4, 11,12]
        #   rank 2 owns blocks {2, 6} -> tokens [5,6, 13]  (block 6 is the last block; padding stripped)
        #   rank 3 owns block  {3}    -> tokens [7,8]
        if rank == 0:
            assert llm_request.get_tokens(0) == [1, 2, 9, 10]
        elif rank == 1:
            assert llm_request.get_tokens(0) == [3, 4, 11, 12]
        elif rank == 2:
            assert llm_request.get_tokens(0) == [5, 6, 13]
        else:
            assert llm_request.get_tokens(0) == [7, 8]


def test_merge_helix_requests_without_padding():
    """Test merge_helix_requests with evenly divisible tokens (no padding)."""

    tokens_per_block = 4

    # Create request item with 12 tokens to get exactly 3 blocks for 2 CP ranks.
    input_tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    executor_request = trtllm.Request(
        input_token_ids=input_tokens,
        max_tokens=5,
        streaming=False,
        sampling_config=trtllm.SamplingConfig(),
        output_config=trtllm.OutputConfig(),
    )
    request_item = RequestQueueItem(
        id=1,
        request=executor_request,
    )

    for rank in [0, 1]:
        # Test merge_helix_requests with 2 CP ranks.
        result = merge_helix_requests(
            [request_item],
            cp_rank=rank,
            cp_size=2,
            tokens_per_block=tokens_per_block,
            exclude_last_generation_logits=False,
        )

        # Verify the result.
        assert len(result) == 1
        llm_request = result[0]
        from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest

        assert isinstance(llm_request, LlmRequest)
        assert llm_request.request_id == 1
        # Round-robin block distribution across 2 CP ranks (3 blocks total, 4 tokens/block):
        #   rank 0 owns blocks {0, 2} -> tokens [1,2,3,4, 9,10,11,12]
        #   rank 1 owns block  {1}    -> tokens [5,6,7,8]
        if rank == 0:
            assert llm_request.get_tokens(0) == [1, 2, 3, 4, 9, 10, 11, 12]
        else:
            assert llm_request.get_tokens(0) == [5, 6, 7, 8]


def test_merge_helix_requests_empty_ranks():
    """When num_total_blocks < cp_size, the highest CP ranks own no blocks.

    Such "empty" ranks must produce an empty token list (and seqlen_this_rank_cp
    == 0), while total_input_len_cp still reflects the full prompt length so the
    global position ids stay correct. They are no longer rejected.
    """
    tokens_per_block = 4

    # 12 tokens -> 3 blocks, which is fewer than 4 CP ranks, so rank 3 is empty.
    input_tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    executor_request = trtllm.Request(
        input_token_ids=input_tokens,
        max_tokens=12,
        streaming=False,
        sampling_config=trtllm.SamplingConfig(),
        output_config=trtllm.OutputConfig(),
    )
    request_item = RequestQueueItem(
        id=1,
        request=executor_request,
    )

    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest

    # Round-robin block distribution across 4 CP ranks (3 blocks total, 4 tokens/block):
    #   rank 0 owns block {0} -> tokens [1,2,3,4]
    #   rank 1 owns block {1} -> tokens [5,6,7,8]
    #   rank 2 owns block {2} -> tokens [9,10,11,12]
    #   rank 3 owns no blocks -> [] (empty rank)
    expected_tokens = {
        0: [1, 2, 3, 4],
        1: [5, 6, 7, 8],
        2: [9, 10, 11, 12],
        3: [],
    }
    for rank in range(4):
        result = merge_helix_requests(
            [request_item],
            cp_rank=rank,
            cp_size=4,
            tokens_per_block=tokens_per_block,
            exclude_last_generation_logits=False,
        )

        assert len(result) == 1
        llm_request = result[0]
        assert isinstance(llm_request, LlmRequest)
        assert llm_request.request_id == 1
        assert llm_request.get_tokens(0) == expected_tokens[rank]
        # total_input_len_cp is always the full prompt length.
        assert llm_request.total_input_len_cp == len(input_tokens)
        assert llm_request.seqlen_this_rank_cp == len(expected_tokens[rank])


@pytest.mark.parametrize(
    ("stop_words", "prompt_tail"),
    [
        pytest.param([[11, 12, 99], [7]], [11, 12], id="multi_token_stop_word"),
        pytest.param([[99], [7]], [], id="single_token_stop_words"),
        pytest.param(None, [], id="no_stop_words"),
    ],
)
def test_merge_helix_requests_keeps_the_prompt_tail_on_every_rank(stop_words, prompt_tail) -> None:
    """A multi-token stop word that the first generated token completes can
    span prompt tokens a rank's slice does not hold, so every rank, including
    an empty one, keeps the tail it can span."""
    input_tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    request_item = RequestQueueItem(
        id=1,
        request=trtllm.Request(
            input_token_ids=input_tokens,
            max_tokens=4,
            stop_words=stop_words,
        ),
    )

    for rank in range(4):
        (llm_request,) = merge_helix_requests(
            [request_item],
            cp_rank=rank,
            cp_size=4,
            tokens_per_block=4,
            exclude_last_generation_logits=False,
        )

        assert llm_request.py_helix_prompt_tail == prompt_tail


def test_merge_helix_requests_empty_ranks_with_padding():
    """Exercise padding-strip-on-last-owner and empty ranks together.

    With 10 tokens and tokens_per_block=4 there are 3 blocks, the last of which
    is partially filled (tokens [9, 10]). Distributed round-robin over 4 CP
    ranks, the last block owner (rank 2) must strip the block padding while the
    block-less rank (rank 3) must be an empty rank.
    """
    tokens_per_block = 4

    # 10 tokens -> 3 blocks (last block half-full), fewer than 4 CP ranks.
    input_tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    executor_request = trtllm.Request(
        input_token_ids=input_tokens,
        max_tokens=12,
        streaming=False,
        sampling_config=trtllm.SamplingConfig(),
        output_config=trtllm.OutputConfig(),
    )
    request_item = RequestQueueItem(
        id=1,
        request=executor_request,
    )

    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest

    # Round-robin block distribution across 4 CP ranks (3 blocks, 4 tokens/block):
    #   rank 0 owns block {0} -> tokens [1,2,3,4]
    #   rank 1 owns block {1} -> tokens [5,6,7,8]
    #   rank 2 owns block {2} -> tokens [9,10]  (last block; padding stripped)
    #   rank 3 owns no blocks -> [] (empty rank)
    expected_tokens = {
        0: [1, 2, 3, 4],
        1: [5, 6, 7, 8],
        2: [9, 10],
        3: [],
    }
    for rank in range(4):
        result = merge_helix_requests(
            [request_item],
            cp_rank=rank,
            cp_size=4,
            tokens_per_block=tokens_per_block,
            exclude_last_generation_logits=False,
        )

        assert len(result) == 1
        llm_request = result[0]
        assert isinstance(llm_request, LlmRequest)
        assert llm_request.request_id == 1
        assert llm_request.get_tokens(0) == expected_tokens[rank]
        # total_input_len_cp is always the full prompt length.
        assert llm_request.total_input_len_cp == len(input_tokens)
        assert llm_request.seqlen_this_rank_cp == len(expected_tokens[rank])


def _partition_by_blocks(input_tokens, cp_rank, cp_size, tokens_per_block):
    """Round-robin block ownership spelled out block by block."""
    input_len = len(input_tokens)
    num_blocks = -(-input_len // tokens_per_block)
    token_ids, position_ids = [], []
    for block in range(cp_rank, num_blocks, cp_size):
        for position in range(
            block * tokens_per_block, min((block + 1) * tokens_per_block, input_len)
        ):
            token_ids.append(input_tokens[position])
            position_ids.append(position)
    return token_ids, position_ids, input_len, -input_len % tokens_per_block


@pytest.mark.parametrize("tokens_per_block", [1, 4, 32])
@pytest.mark.parametrize("cp_size", [1, 3, 4, 8])
@pytest.mark.parametrize("input_len", [1, 31, 32, 33, 257, 4097])
def test_partition_context_for_helix_matches_block_layout(input_len, cp_size, tokens_per_block):
    rng = np.random.default_rng(input_len)
    input_tokens = rng.integers(0, 1 << 20, size=input_len, dtype=np.int32)
    for cp_rank in range(cp_size):
        expected = _partition_by_blocks(input_tokens.tolist(), cp_rank, cp_size, tokens_per_block)
        assert (
            partition_context_for_helix(input_tokens, cp_rank, cp_size, tokens_per_block)
            == expected
        )


def test_request_input_token_ids_array_matches_prompt():
    input_tokens = [5, 7, 11, 13, (1 << 31) - 1]
    executor_request = trtllm.Request(input_token_ids=input_tokens, max_tokens=1)

    tokens = executor_request.get_input_token_ids_array()

    assert tokens.dtype == np.int32
    assert tokens.tolist() == input_tokens == executor_request.input_token_ids
    # The array owns its tokens.
    del executor_request
    assert tokens.tolist() == input_tokens


@patch("tensorrt_llm._torch.pyexecutor.request_utils.executor_request_to_llm_request")
def test_merge_requests_default(mock_convert):
    """Test merging requests with default configuration."""
    mock_llm_request = Mock(child_requests=[])
    mock_convert.return_value = mock_llm_request

    requests = [RequestQueueItem(1, Mock()), RequestQueueItem(2, Mock())]
    result = merge_requests(
        requests,
        cp_config={},
        cp_rank=0,
        cp_size=1,
        exclude_last_generation_logits=False,
        is_disagg=False,
    )

    assert len(result) == 2
    assert mock_convert.call_count == 2


def test_merge_requests_with_helix_cp_config():
    """Test merge_requests routes to merge_helix_requests with HELIX cp_config."""
    tokens_per_block = 2

    # Create request item with 13 tokens to get exactly 7 blocks for 4 CP ranks.
    input_tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
    executor_request = trtllm.Request(
        input_token_ids=input_tokens,
        max_tokens=5,
        streaming=False,
        sampling_config=trtllm.SamplingConfig(),
        output_config=trtllm.OutputConfig(),
    )
    request_item = RequestQueueItem(
        id=1,
        request=executor_request,
    )

    cp_config = {
        "cp_type": CpType.HELIX,
        "tokens_per_block": tokens_per_block,
    }

    for rank in [0, 1, 2, 3]:
        # Test merge_requests with HELIX cp_config and 4 CP ranks.
        result = merge_requests(
            [request_item],
            cp_config=cp_config,
            cp_rank=rank,
            cp_size=4,
            exclude_last_generation_logits=False,
            is_disagg=True,
        )

        # Verify the result.
        assert len(result) == 1
        llm_request = result[0]
        from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest

        assert isinstance(llm_request, LlmRequest)
        assert llm_request.request_id == 1
        # Round-robin block distribution across 4 CP ranks (7 blocks total, 2 tokens/block):
        #   rank 0 owns blocks {0, 4} -> tokens [1,2, 9,10]
        #   rank 1 owns blocks {1, 5} -> tokens [3,4, 11,12]
        #   rank 2 owns blocks {2, 6} -> tokens [5,6, 13]  (block 6 is the last block; padding stripped)
        #   rank 3 owns block  {3}    -> tokens [7,8]
        if rank == 0:
            assert llm_request.get_tokens(0) == [1, 2, 9, 10]
        elif rank == 1:
            assert llm_request.get_tokens(0) == [3, 4, 11, 12]
        elif rank == 2:
            assert llm_request.get_tokens(0) == [5, 6, 13]
        else:
            assert llm_request.get_tokens(0) == [7, 8]


def test_merge_requests_agg_helix_keeps_full_prompt():
    """Aggregated helix keeps the full prompt on every CP rank, so every rank
    sees identical request lengths."""
    input_tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
    executor_request = trtllm.Request(
        input_token_ids=input_tokens,
        max_tokens=5,
        streaming=False,
        sampling_config=trtllm.SamplingConfig(),
        output_config=trtllm.OutputConfig(),
    )
    request_item = RequestQueueItem(id=1, request=executor_request)
    cp_config = {"cp_type": CpType.HELIX, "tokens_per_block": 2}

    for rank in range(4):
        result = merge_requests(
            [request_item],
            cp_config=cp_config,
            cp_rank=rank,
            cp_size=4,
            exclude_last_generation_logits=False,
            is_disagg=False,
        )

        assert len(result) == 1
        llm_request = result[0]
        assert llm_request.get_tokens(0) == input_tokens
        assert llm_request.prompt_len == len(input_tokens)
        assert llm_request.total_input_len_cp == len(input_tokens)


@pytest.mark.parametrize("is_disagg", [False, True], ids=["agg", "disagg"])
@pytest.mark.parametrize(
    "cp_config,cp_size,cp_rank",
    [
        (CpConfig().model_dump(exclude_none=True), 1, 0),
        ({"cp_type": CpType.ULYSSES}, 1, 0),
        ({"cp_type": CpType.RING}, 1, 0),
        ({"cp_type": CpType.ULYSSES}, 2, 0),
        ({"cp_type": CpType.ULYSSES}, 2, 1),
    ],
    ids=["default", "ulysses", "ring", "ulysses_rank0", "ulysses_rank1"],
)
def test_merge_requests_preserves_full_prompt(cp_config, cp_size, cp_rank, is_disagg):
    """Single-rank layouts and every Ulysses rank receive the complete prompt."""
    input_tokens = [1, 2, 3, 4, 5, 6, 7]

    def merged(config):
        executor_request = trtllm.Request(
            input_token_ids=input_tokens,
            max_tokens=5,
            streaming=False,
            sampling_config=trtllm.SamplingConfig(),
            output_config=trtllm.OutputConfig(),
        )
        return merge_requests(
            [RequestQueueItem(id=1, request=executor_request)],
            cp_config=config,
            cp_rank=cp_rank,
            cp_size=cp_size,
            exclude_last_generation_logits=False,
            is_disagg=is_disagg,
        )

    result = merged(cp_config)
    expected = merged({})

    assert len(result) == len(expected) == 1
    assert result[0].request_id == expected[0].request_id == 1
    assert result[0].get_tokens(0) == expected[0].get_tokens(0) == input_tokens
    assert result[0].prompt_len == expected[0].prompt_len == len(input_tokens)


def test_merge_requests_rejects_unsupported_cp_type_with_context_parallelism():
    with pytest.raises(NotImplementedError, match="Unsupported cp type RING"):
        merge_requests(
            [RequestQueueItem(1, Mock())],
            cp_config={"cp_type": CpType.RING},
            cp_rank=0,
            cp_size=2,
            exclude_last_generation_logits=False,
            is_disagg=False,
        )


def test_get_from_waiting_queue():
    """Test getting items from waiting queue."""
    # Add items to waiting queue
    waiting_queue = FCFSWaitingQueue()
    items = [RequestQueueItem(i, Mock()) for i in range(5)]
    waiting_queue.add_requests(items)

    # Get 3 items
    result = get_from_waiting_queue(
        waiting_queue, 3, enable_attention_dp=False, max_num_active_requests=16
    )

    assert len(result) == 3
    assert result == items[:3]
    assert len(waiting_queue) == 2


@pytest.mark.parametrize(
    "queue_size,request_count,expected_result,expected_remaining",
    [
        (0, 5, 0, 0),  # Empty queue
        (3, -1, 0, 3),  # Negative count
        (3, 0, 0, 3),  # Zero count
        (3, 10, 3, 0),  # Request more than available
    ],
)
def test_get_from_waiting_queue_edge_cases(
    queue_size, request_count, expected_result, expected_remaining
):
    """Test edge cases for getting items from waiting queue."""
    # Setup queue
    waiting_queue = FCFSWaitingQueue()
    if queue_size > 0:
        items = [RequestQueueItem(i, Mock()) for i in range(queue_size)]
        waiting_queue.add_requests(items)

    result = get_from_waiting_queue(
        waiting_queue, request_count, enable_attention_dp=False, max_num_active_requests=16
    )

    assert len(result) == expected_result
    assert len(waiting_queue) == expected_remaining


def test_get_from_waiting_queue_with_attention_dp(
    attention_dp_config, all_ranks_num_active_requests
):
    waiting_queue = FCFSWaitingQueue()
    items = [RequestQueueItem(i, Mock()) for i in range(5)]
    waiting_queue.add_requests(items)

    result = get_from_waiting_queue(
        waiting_queue,
        3,
        True,
        attention_dp_config["max_num_active_requests"],
        all_ranks_num_active_requests,
    )

    assert len(result) == 3
    assert result == items[:3]
    assert len(waiting_queue) == 2


def test_get_from_waiting_queue_with_attention_dp_filtering(
    attention_dp_config, all_ranks_num_active_requests
):
    req1 = RequestQueueItem(
        1,
        create_mock_request_with_py_schedule_params(attention_dp_rank=0, attention_dp_relax=False),
    )
    req2 = RequestQueueItem(
        2, create_mock_request_with_py_schedule_params(attention_dp_rank=1, attention_dp_relax=True)
    )
    req3 = RequestQueueItem(
        3, create_mock_request_with_py_schedule_params(attention_dp_rank=None)
    )  # No scheduling params

    waiting_queue = FCFSWaitingQueue()
    waiting_queue.add_requests([req1, req2, req3])

    # Set rank 0 to full capacity to test filtering
    all_ranks_num_active_requests[0] = 8

    result = get_from_waiting_queue(
        waiting_queue,
        3,
        True,
        attention_dp_config["max_num_active_requests"],
        all_ranks_num_active_requests,
    )

    assert len(result) == 2
    assert req2 in result
    assert req3 in result
    assert req1 not in result


def test_drain_takes_waiting_then_incoming_items_and_skips_shutdown():
    dist = Mock(rank=0)
    request_queue = ExecutorRequestQueue(
        dist, max_batch_size=4, enable_iter_perf_stats=False, batch_wait_timeout_ms=0
    )
    waiting_queue = FCFSWaitingQueue()
    waiting_queue.add_requests([RequestQueueItem(1), RequestQueueItem(2)])
    request_queue.request_queue.put(RequestQueueItem(3))
    request_queue.enqueue_cancel_request(1)
    request_queue.enqueue_shutdown_request()
    request_queue.request_queue.put(RequestQueueItem(4))

    drained = list(drain_queued_items(waiting_queue, request_queue))

    assert [(item.id, item.is_canceled_request) for item in drained] == [
        (1, False),
        (2, False),
        (3, False),
        (1, True),
        (4, False),
    ]
    assert not waiting_queue
    assert request_queue.get_request_queue().empty()


def test_can_process_attention_dp_request(attention_dp_config):
    max_num_active_requests = attention_dp_config["max_num_active_requests"]

    req_no_params = RequestQueueItem(1, Mock())
    assert can_process_attention_dp_request(req_no_params, [0, 0, 0, 0], max_num_active_requests)

    req_relax = RequestQueueItem(
        2, create_mock_request_with_py_schedule_params(attention_dp_rank=0, attention_dp_relax=True)
    )
    assert can_process_attention_dp_request(req_relax, [0, 0, 0, 0], max_num_active_requests)

    req_target = RequestQueueItem(
        3,
        create_mock_request_with_py_schedule_params(attention_dp_rank=1, attention_dp_relax=False),
    )
    all_ranks = [0, 0, 0, 0]
    assert can_process_attention_dp_request(req_target, all_ranks, max_num_active_requests)
    assert all_ranks[1] == 1

    req_no_capacity = RequestQueueItem(
        4,
        create_mock_request_with_py_schedule_params(attention_dp_rank=0, attention_dp_relax=False),
    )
    all_ranks_full = [8, 0, 0, 0]  # Rank 0 is at capacity
    assert not can_process_attention_dp_request(
        req_no_capacity, all_ranks_full, max_num_active_requests
    )


# --------------------------------------------------------------------------
# nvbug-6133201: per-rank gen-phase step-token cap via tightened
# per-rank request cap.
# --------------------------------------------------------------------------
# Under enable_attention_dp the global Python scheduler caps tokens
# cluster-wide and the ADP router caps per-rank requests, but no
# component caps per-rank gen-phase step-tokens.  PyExecutor tightens
# the per-rank request cap to
# ``max_num_tokens // (1 + max_total_draft_tokens)`` so per-rank step-
# token load cannot exceed max_num_tokens by construction.


class TestDeriveAttentionDpPerRankRequestCap:
    """Unit tests for ``derive_attention_dp_per_rank_request_cap``.

    The fix for nvbug-6133201 is the cap arithmetic implemented in this
    helper; PyExecutor calls it once at ``__init__`` and the result
    flows through the existing ``max_num_active_requests`` plumbing.
    """

    def test_no_tightening_when_max_num_tokens_is_none(self):
        # LlmArgs.max_num_tokens == None -> helper is a no-op.
        assert (
            derive_attention_dp_per_rank_request_cap(
                base_cap=128, max_num_tokens=None, max_total_draft_tokens=3
            )
            == 128
        )

    def test_nvbug_6133201_failing_config(self):
        # nvbug-6133201 numbers: max_batch_size=128,
        # max_total_draft_tokens=3 (MTP3), max_num_tokens=256.
        # Per-rank step-token cost per req = 1 + 3 = 4.
        # Effective cap = 256 // 4 = 64; per-rank load at saturation
        # 64 * 4 = 256 = max_num_tokens, so the per-rank assert in
        # model_engine.py cannot trip on gen-phase accumulation.
        assert (
            derive_attention_dp_per_rank_request_cap(
                base_cap=128, max_num_tokens=256, max_total_draft_tokens=3
            )
            == 64
        )

    def test_no_tightening_when_arithmetic_already_fits(self):
        # Correctly-sized LlmArgs (max_batch_size * (1+max_total_draft_tokens)
        # <= max_num_tokens): cap == base_cap, no behavioral change.
        assert (
            derive_attention_dp_per_rank_request_cap(
                base_cap=128, max_num_tokens=512, max_total_draft_tokens=3
            )
            == 128
        )
        assert (
            derive_attention_dp_per_rank_request_cap(
                base_cap=128, max_num_tokens=4096, max_total_draft_tokens=3
            )
            == 128
        )

    def test_no_spec_decoding(self):
        # max_total_draft_tokens == 0: step-token cost per req == 1,
        # effective cap == max_num_tokens.
        assert (
            derive_attention_dp_per_rank_request_cap(
                base_cap=128, max_num_tokens=64, max_total_draft_tokens=0
            )
            == 64
        )

    def test_negative_max_total_draft_tokens_clamped(self):
        # Defensive: a stray negative value must not yield div-by-zero
        # or a negative cap.
        assert (
            derive_attention_dp_per_rank_request_cap(
                base_cap=128, max_num_tokens=256, max_total_draft_tokens=-5
            )
            == 128
        )


def test_executor_request_to_llm_request_adopts_return_routed_experts() -> None:
    def _build(flag):
        executor_request = trtllm.Request(input_token_ids=[1, 2, 3], max_tokens=4)
        if flag is not None:
            # Set by BaseWorker._enqueue_request from SamplingParams (py_* side channel).
            executor_request.py_return_routed_experts = flag  # pyrefly: ignore [missing-attribute]
        return executor_request_to_llm_request(
            7, executor_request, child_req_ids=[], exclude_last_generation_logits=False
        )

    assert _build(None).py_return_routed_experts is False  # default: opted out
    assert _build(True).py_return_routed_experts is True


class TestBroadcasterClock:
    """RequestBroadcaster(sync_clock=True): rank 0's clock and aux ride along
    with the request count, or in the single-round envelope."""

    def _dist(self, rank, world_size=2):
        dist = Mock()
        dist.rank = rank
        dist.world_size = world_size
        dist.has_pp = False
        dist.supports_single_round_broadcast = False
        return dist

    def _hang_detector(self):
        hd = Mock()
        hd.pause.return_value.__enter__ = Mock(return_value=None)
        hd.pause.return_value.__exit__ = Mock(return_value=False)
        return hd

    def test_default_probe_unchanged(self):
        dist = self._dist(rank=1)
        dist.broadcast_int64 = Mock(return_value=[0])
        b = RequestBroadcaster(dist, self._hang_detector())
        assert b.broadcast([]) == []
        (values,), _ = dist.broadcast_int64.call_args
        assert list(values) == [0]
        assert b.rank0_now is None

    def test_sync_clock_rides_the_single_round(self):
        """With the single-round transport, the clock and aux travel in the size word's header: one call, no count
        probe, and no payload on an empty iteration."""
        items = [_make_broadcast_item(3)]
        for received, want in (
            (([1_000_000, 170_000], None), []),
            (([2_000_000, -1], items), items),
        ):
            dist = self._dist(rank=1)
            dist.supports_single_round_broadcast = True
            dist.broadcast_or_none_with_header = Mock(return_value=received)
            dist.broadcast_int64 = Mock()
            b = RequestBroadcaster(dist, self._hang_detector(), sync_clock=True)
            b.aux = 9.0  # ignored off rank 0
            assert b.broadcast([]) == want
            dist.broadcast_int64.assert_not_called()
            assert dist.broadcast_or_none_with_header.call_count == 1
            assert dist.broadcast_or_none_with_header.call_args.args[0] is None
            header = received[0]
            assert b.rank0_now == pytest.approx(header[0] / 1e6)
            assert b.rank0_aux == (None if header[1] < 0 else pytest.approx(0.17))

    def test_sync_clock_single_round_root_sends_clock_every_iteration(self):
        items = [_make_broadcast_item(1)]
        for new_requests, payload in (([], None), (items, items)):
            dist = _SingleRoundDist(rank=0)
            b = RequestBroadcaster(dist, MagicMock(), sync_clock=True)
            b.aux = 0.25
            assert b.broadcast(new_requests) == new_requests
            assert len(dist.calls) == 1
            kind, sent, (now_us, aux_us) = dist.calls[0]
            assert kind == "broadcast_or_none_with_header" and aux_us == 250_000 and sent == payload
            assert b.rank0_now == pytest.approx(now_us / 1e6) and b.rank0_aux == pytest.approx(0.25)

    def test_default_probe_pp_forwards_count(self):
        dist = self._dist(rank=4, world_size=8)
        dist.has_pp = True
        dist.is_first_pp_rank = False
        dist.is_last_pp_rank = False
        dist.pp_size = 2
        dist.prev_pp_rank, dist.next_pp_rank = 0, 1
        dist.recv_object = Mock(return_value=[0])
        dist.send_object = Mock()
        b = RequestBroadcaster(dist, self._hang_detector())
        assert b.broadcast([]) == []
        dist.send_object.assert_called_once_with([0], 1, 3)
        assert b.rank0_now is None

    def test_sync_clock_single_rank(self):
        dist = self._dist(rank=0, world_size=1)
        b = RequestBroadcaster(dist, self._hang_detector(), sync_clock=True)
        assert b.broadcast([]) == []
        assert b.rank0_now is not None and b.rank0_now > 0

    def test_sync_clock_pp_forwards_header(self):
        dist = self._dist(rank=4, world_size=8)
        dist.has_pp = True
        dist.is_first_pp_rank = False
        dist.is_last_pp_rank = False
        dist.pp_size = 2
        dist.prev_pp_rank, dist.next_pp_rank = 0, 1
        dist.recv_object = Mock(return_value=[0, 5_000_000, -1])
        dist.send_object = Mock()
        b = RequestBroadcaster(dist, self._hang_detector(), sync_clock=True)
        assert b.broadcast([]) == []
        dist.send_object.assert_called_once_with([0, 5_000_000, -1], 1, 3)
        assert b.rank0_now == pytest.approx(5.0)

    def test_sync_clock_aux_rides_along(self):
        root = self._dist(rank=0)
        root.broadcast_int64 = Mock(side_effect=lambda header, root, prefer_cpu: header)
        b = RequestBroadcaster(root, self._hang_detector(), sync_clock=True)
        b.aux = 0.25
        b.broadcast([])
        (values,), _ = root.broadcast_int64.call_args
        assert len(values) == 3 and values[2] == 250_000
        assert b.rank0_aux == pytest.approx(0.25)
        b.aux = None  # nothing to send yet
        b.broadcast([])
        assert b.rank0_aux is None

        other = self._dist(rank=1)
        other.broadcast_int64 = Mock(return_value=[0, 1_000_000, 170_000])
        b = RequestBroadcaster(other, self._hang_detector(), sync_clock=True)
        b.aux = 9.0  # ignored off rank 0
        b.broadcast([])
        (values,), _ = other.broadcast_int64.call_args
        assert list(values) == [0, 0, -1]
        assert b.rank0_aux == pytest.approx(0.17) and b.rank0_now == pytest.approx(1.0)


@pytest.mark.parametrize("route", ["local", "pickle", "cloudpickle", "ipc"])
def test_typed_request_inputs_transport_and_child_policy(route: str) -> None:
    from tensorrt_llm.executor.ipc import IpcQueue

    features = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    envelope = ExecutorRequest(
        trtllm.Request(
            input_token_ids=[1, 2, 3],
            max_tokens=2,
            position_ids=[4, 5, 6],
            encoder_input_features=features,
            encoder_output_length=2,
            sampling_config=trtllm.SamplingConfig(num_return_sequences=3, seed=17),
        ),
        PythonRequestInputs(
            multimodal_data={"embedding": torch.ones(2, 4)},
            conversation_params=ConversationParams(conversation_id="conv"),
            logprobs_mode=LogprobMode.PROCESSED,
            logprobs_simple_format=True,
            return_routed_experts=True,
            original_end_id=None,
            num_logprobs=3,
            arrival_time=123.0,
            uncached_prefill_tokens=2,
        ),
    )
    # pyrefly: ignore [missing-attribute]
    envelope.request.py_conversation_params = ConversationParams(conversation_id="stale")
    if route == "pickle":
        envelope = pickle.loads(pickle.dumps(envelope))
    elif route == "cloudpickle":
        import cloudpickle

        envelope = cloudpickle.loads(cloudpickle.dumps(envelope))
    elif route == "ipc":
        sender = IpcQueue(is_server=True)
        receiver = IpcQueue(address=sender.address, is_server=False)
        try:
            receiver.setup_lazily()
            sender.put(envelope)
            envelope = receiver.get(timeout=5)
        finally:
            sender.close()
            receiver.close()
    assert envelope.py_conversation_params is envelope.inputs.conversation_params
    assert envelope.py_conversation_params.conversation_id == "conv"
    parent = executor_request_to_llm_request(42, envelope, [43, 44], False)
    for request in (parent, *parent.child_requests):
        assert request.py_logprobs_mode == LogprobMode.PROCESSED
        assert request.py_logprobs_simple_format
        assert request.py_return_routed_experts
        assert request.py_original_end_id is None
        assert request.py_num_logprobs == 3
        assert request.py_uncached_prefill_tokens == 2
        assert request.py_position_ids == [4, 5, 6]
        assert request.encoder_output_len == 2
        assert request.py_encoder_input_features is parent.py_encoder_input_features
        assert request.py_conversation_params.conversation_id == "conv"
    parent.child_requests[0].py_multimodal_data["embedding"].zero_()
    assert parent.py_multimodal_data["embedding"].sum() == 8
    assert parent.child_requests[1].py_multimodal_data["embedding"].sum() == 8


@pytest.mark.parametrize("route", ["tp", "tp_single_round", "pp", "pp_async"])
def test_broadcaster_transports_complete_envelopes(
    route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    wire = {}
    monkeypatch.setenv("TRTLLM_PP_REQ_SEND_ASYNC", "1" if route == "pp_async" else "0")

    class PickleDist:
        world_size = 2
        pp_size = 2 if route.startswith("pp") else 1
        has_pp = pp_size > 1
        supports_single_round_broadcast = route == "tp_single_round"
        prev_pp_rank = 0
        next_pp_rank = 1

        def __init__(self, rank: int) -> None:
            self.rank = rank
            self.is_first_pp_rank = rank == 0
            self.is_last_pp_rank = rank == 1

        def broadcast(self, value: object, root: int = 0) -> object:
            if self.rank == root:
                wire["broadcast"] = pickle.dumps(value)
                return value
            return pickle.loads(wire["broadcast"])

        broadcast_or_none = tp_cp_broadcast = broadcast

        def broadcast_int64(
            self, value: list[int], root: int = 0, prefer_cpu: bool = False
        ) -> list[int]:
            if self.rank == root:
                wire["header"] = pickle.dumps(value)
                return value
            return pickle.loads(wire["header"])

        tp_cp_broadcast_int64 = broadcast_int64

        def send_object(self, value: object, dest: int, tag: int) -> SimpleNamespace:
            wire[tag] = pickle.dumps(value)
            return SimpleNamespace(wait=lambda: None)

        isend_object = send_object

        def recv_object(self, source: int, tag: int) -> object:
            return pickle.loads(wire[tag])

    request = trtllm.Request(input_token_ids=[1, 2], max_tokens=2)
    request.py_logprobs_mode = LogprobMode.PROCESSED  # pyrefly: ignore [missing-attribute]
    request.py_original_end_id = None  # pyrefly: ignore [missing-attribute]
    items = [RequestQueueItem(42, request)]
    root = RequestBroadcaster(PickleDist(0), MagicMock())
    peer = RequestBroadcaster(PickleDist(1), MagicMock())
    assert root.broadcast(items) is items
    restored = peer.broadcast([])
    translated = executor_request_to_llm_request(42, restored[0].request, [], False)
    assert translated.py_logprobs_mode == LogprobMode.PROCESSED
    assert translated.py_original_end_id is None


def test_split_host_media_broadcast() -> None:
    """A local peer and two remote peers must receive one byte broadcast."""
    from tensorrt_llm._torch.distributed import MPIDist
    from tensorrt_llm._torch.pyexecutor._media_broadcast import _broadcast_media, _Exports

    dist = MPIDist(Mapping(world_size=4, rank=0, tp_size=4))
    items = [_make_broadcast_item(1)]
    broadcast = Mock(return_value=items)
    with patch.object(_Exports, "prepare") as prepare:
        assert _broadcast_media(dist, items, broadcast, local={0, 1}) is items
    prepare.assert_not_called()
    broadcast.assert_called_once_with(items, 0)


def _media_export_count(case: str) -> int:
    if case in ("small", "remote", "pp_remote", "low_space"):
        return 0
    return 2 if case == "partial" else 1


def _broadcast_media_rank(case: str) -> tuple[bool, bool, bool, list[bool]]:
    import base64
    import os
    from contextlib import nullcontext

    from tensorrt_llm._torch.distributed import MPIDist
    from tensorrt_llm._torch.pyexecutor._media_broadcast import _MIN_BYTES, _Envelope
    from tensorrt_llm._torch.shared_tensor import SharedTensorContainer
    from tensorrt_llm.logger import logger

    comm = MPI.COMM_WORLD
    pp = case.startswith("pp")
    async_send = case == "pp_async"
    adp = case == "adp"
    dist = MPIDist(
        Mapping(
            world_size=comm.size,
            rank=comm.rank,
            tp_size=1 if pp or case == "cp" else comm.size,
            pp_size=2 if pp else 1,
            cp_size=2 if case == "cp" else 1,
            enable_attention_dp=adp,
        )
    )
    broadcaster = RequestBroadcaster(
        dist, SimpleNamespace(pause=nullcontext), prompts_to_owners=adp
    )
    size = _MIN_BYTES - int(case == "small")
    expected = torch.arange(size, dtype=torch.uint8)
    items = []
    if dist.rank == 0:
        data = {
            "image": {"values": expected.clone()},
            "other": torch.ones(_MIN_BYTES, dtype=torch.uint8),
        }
        if case == "partial":
            data["image"]["extra"] = expected.clone()
        request = ExecutorRequest(
            trtllm.Request(input_token_ids=[1], max_tokens=1),
            PythonRequestInputs(multimodal_data=data),
        )
        items.append(RequestQueueItem(1, request, is_canceled_request=case == "cancel"))

    files = []
    calls = []
    broadcast = dist.broadcast
    delta = SimpleNamespace(prefix_len=5, tail_bytes=b"tail")

    def capture(obj: object, root: int = 0) -> object:
        if case == "failed" and isinstance(obj, _Envelope):
            obj.requests[0].control_id = lambda: None
        result = broadcast(obj, root=root)
        calls.append(isinstance(result, _Envelope))
        if isinstance(result, _Envelope) and (
            (case == "partial" and comm.rank == 1) or (case == "three_ranks" and comm.rank == 2)
        ):
            result.handles[-1].info["storage_size"] += 1
        return result

    send, isend, recv = dist.send_object, dist.isend_object, dist.recv_object
    wait = Mock()
    waited_before_reply = False

    def capture_isend(obj: object, dest: int, tag: int = 0) -> SimpleNamespace:
        calls.append(isinstance(obj, _Envelope))
        pending = isend(obj, dest, tag)
        assert pending is not None
        wait.side_effect = pending.wait
        return SimpleNamespace(wait=wait)

    def capture_send(obj: object, dest: int, tag: int = 0) -> None:
        if comm.rank == 0 and tag == dist.pp_size:
            calls.append(isinstance(obj, _Envelope))
        send(obj, dest, tag)

    def capture_recv(src: int, tag: int = 0) -> object:
        nonlocal waited_before_reply
        if async_send and comm.rank == 0:
            waited_before_reply = wait.call_count == 1
        obj = recv(src, tag)
        if comm.rank == 1 and tag == dist.pp_size:
            calls.append(isinstance(obj, _Envelope))
        return obj

    dump = SharedTensorContainer.dump_to_dict

    def record(container: SharedTensorContainer) -> dict:
        info = dump(container)
        files.append(b"/dev/shm" + base64.b64decode(info["storage_handle"]))
        return info

    with (
        patch.object(dist, "broadcast", capture),
        (
            patch("tensorrt_llm._utils._local_comm", MPI.COMM_SELF)
            if case in ("remote", "pp_remote")
            else nullcontext()
        ),
        patch.object(dist, "send_object", capture_send),
        patch.object(dist, "isend_object", capture_isend),
        patch.object(dist, "recv_object", capture_recv),
        patch.dict(os.environ, {"TRTLLM_PP_REQ_SEND_ASYNC": "1" if async_send else "0"}),
        patch.object(logger, "warning_once") as warn,
        patch.object(SharedTensorContainer, "dump_to_dict", record),
        (
            patch("os.statvfs", return_value=SimpleNamespace(f_bavail=0, f_frsize=4096))
            if case == "low_space"
            else nullcontext()
        ),
        (
            patch.object(broadcaster, "_root_payloads", return_value=[*items, delta])
            if case == "mixed"
            else nullcontext()
        ),
        (
            patch.object(SharedTensorContainer, "get_local_view", side_effect=ValueError)
            if case in ("view", "pp_retry") and comm.rank == 1
            else nullcontext()
        ),
    ):
        if case == "failed":
            with pytest.raises(RuntimeError, match="[Ss]erialization"):
                broadcaster.broadcast(items)
            received = []
        else:
            received = broadcaster.broadcast(items)
    correct = isolated = True
    if pp:
        correct = warn.call_count == int(case == "pp_retry" and comm.rank == 0)
    if received:
        data = received[0].request.inputs.multimodal_data
        values = data["image"]["values"]
        correct &= (
            torch.equal(values, expected)
            and not values.is_shared()
            and data["other"].eq(1).all().item()
            and received[0].is_canceled_request == (case == "cancel")
        )
        if comm.rank == 1:
            if case == "mixed":
                correct &= received[1:] == [delta]
            values.zero_()
        comm.Barrier()
        isolated = comm.rank == 1 or torch.equal(values, expected)
    del received, items
    gc.collect()
    comm.Barrier()
    clean = not any(os.path.exists(path) for path in files)
    if comm.rank == 0:
        correct &= len(files) == _media_export_count(case) * (comm.size - 1)
        if async_send:
            correct &= waited_before_reply
        if case == "low_space":
            correct &= warn.call_count == 1
    return correct, isolated, clean, calls


@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
@pytest.mark.parametrize(
    "case, expected",
    [
        ("media", [True]),
        ("cp", [True]),
        ("adp", [True]),
        ("pp", [True]),
        ("pp_retry", [True, False]),
        ("mixed", [True]),
        ("small", [False]),
        ("remote", [False]),
        ("low_space", [False]),
        ("partial", [True, False]),
        ("view", [True, False]),
        ("cancel", [True]),
        ("failed", []),
        ("pp_async", [True]),
        ("pp_remote", [False]),
    ],
)
def test_local_media_broadcast(mpi_pool_executor, case: str, expected: list[bool]) -> None:
    _check_media_broadcast(mpi_pool_executor, case, expected)


@pytest.mark.parametrize("mpi_pool_executor", [3], indirect=True)
def test_three_rank_media_broadcast(mpi_pool_executor) -> None:
    """Only rank one consumes the export before the group retries with bytes."""
    _check_media_broadcast(mpi_pool_executor, "three_ranks", [True, False])


def _check_media_broadcast(mpi_pool_executor, case: str, expected: list[bool]) -> None:
    """Exercise the real MPI transport and check each export before the next request."""
    import os

    from tensorrt_llm._torch.pyexecutor._media_broadcast import _MIN_BYTES, _SHM_DIR

    if exports := _media_export_count(case):
        space = os.statvfs(_SHM_DIR)
        required = exports * (_MIN_BYTES + space.f_frsize)
        available = space.f_bavail * space.f_frsize
        if available < required:
            pytest.skip(f"{case} needs {required} bytes in /dev/shm, only {available} available")

    mpi_pool_size = mpi_pool_executor.num_workers
    results = list(mpi_pool_executor.starmap(_broadcast_media_rank, [(case,)] * mpi_pool_size))
    assert results == [(True, True, True, expected)] * mpi_pool_size, case


def _owner_prompt_fetch_rank(prompts_to_owners: bool) -> list:
    """One rank of the attention-DP fetch: broadcast, wait/route, deliver prompts, merge."""
    from contextlib import nullcontext

    from tensorrt_llm._torch.distributed import MPIDist
    from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import DefaultADPRouter, RankState
    from tensorrt_llm.scheduling_params import SchedulingParams

    num_ranks = MPI.COMM_WORLD.Get_size()
    mapping = Mapping(
        world_size=num_ranks,
        rank=MPI.COMM_WORLD.Get_rank(),
        tp_size=num_ranks,
        enable_attention_dp=True,
    )
    dist = MPIDist(mapping)
    router = DefaultADPRouter(dist)
    assert not router.reads_prompt_tokens
    broadcaster = RequestBroadcaster(
        dist, SimpleNamespace(pause=nullcontext), prompts_to_owners=prompts_to_owners
    )
    items = []
    if dist.rank == 0:
        for request_id, prompt in _owner_prompts().items():
            request = trtllm.Request(
                input_token_ids=np.asarray(prompt, dtype=np.int32),
                max_tokens=8,
                type=trtllm.RequestType.REQUEST_TYPE_GENERATION_ONLY,
                context_phase_params=trtllm.ContextPhaseParams(
                    [7], request_id, None, None, None, None
                ),
            )
            request.py_conversation_params = None  # pyrefly: ignore [missing-attribute]
            # The last request may only run on rank 1, which is full in the first pass.
            request.py_scheduling_params = (  # pyrefly: ignore [missing-attribute]
                SchedulingParams(attention_dp_rank=1, attention_dp_relax=False)
                if request_id == max(_owner_prompts())
                else None
            )
            items.append(RequestQueueItem(request_id, request))
    received = broadcaster.broadcast(items)
    if dist.rank != 0 and prompts_to_owners:
        assert all(item.request.num_input_tokens == 1 for item in received)
    waiting = FCFSWaitingQueue()
    waiting.add_requests(received)

    max_active = 4
    active = [0, max_active, 0, 0]
    owned = []
    for _ in range(2):
        new = get_from_waiting_queue(waiting, len(waiting), True, max_active, list(active), router)
        states = [
            RankState(rank=r, num_active_requests=active[r], num_active_tokens=0)
            for r in range(num_ranks)
        ]
        assignments, _ = router.route_requests(states, new, max_active)
        broadcaster.deliver_prompts(assignments)
        if prompts_to_owners and dist.rank != 0:
            for rank, assigned in assignments.items():
                assert all(
                    (item.prompt_token_ids is not None) == (rank == dist.rank) for item in assigned
                )
            assert all(item.prompt_token_ids is None for item in waiting)
        for rank, assigned in assignments.items():
            active[rank] += len(assigned)
        owned += merge_requests(
            assignments[dist.rank],
            cp_config={},
            cp_rank=0,
            cp_size=1,
            exclude_last_generation_logits=False,
            is_disagg=True,
        )
        active[1] -= 1  # Rank 1 frees a slot for the waiting request.
    assert not waiting
    return dist.rank, sorted(
        (req.py_request_id, req.get_tokens(0), req.prompt_len) for req in owned
    )


def _owner_prompts() -> dict:
    return {
        100 + i: [(i * 7919 + j * 104729) % 129280 for j in range(5000 + 3000 * i)]
        for i in range(6)
    }


@pytest.mark.parametrize("mpi_pool_executor", [4], indirect=True)
def test_owner_prompt_delivery_matches_full_broadcast(mpi_pool_executor) -> None:
    """Under attention DP each owner gets exactly the prompts the full broadcast gives it,
    also for a request that waits a pass for its rank, and no other rank gets them."""
    full = dict(mpi_pool_executor.starmap(_owner_prompt_fetch_rank, [(False,)] * 4))
    delivered = dict(mpi_pool_executor.starmap(_owner_prompt_fetch_rank, [(True,)] * 4))
    assert delivered == full
    full = [full[rank] for rank in range(4)]
    prompts = _owner_prompts()
    assert sorted(request_id for rank in full for request_id, _, _ in rank) == sorted(prompts)
    assert all(full), "every rank owns a request"
    assert [request_id for request_id, _, _ in full[1]] == [max(prompts)]
    for rank in full:
        for request_id, tokens, prompt_len in rank:
            assert tokens == prompts[request_id] and prompt_len == len(tokens)


@pytest.mark.parametrize(
    "prompt_lengths, payload_lengths",
    [
        ((7, 11, 13), (31,)),
        ((524_288,) * 2, (1_048_576,)),
        (
            (524_289,) * 2,
            (524_289,) * 2,
        ),
        (
            (1_048_577, 3, 5),
            (1_048_577, 8),
        ),
        ((), ()),
    ],
    ids=["packed", "exact-capacity", "capacity-boundary", "oversized-prompt", "empty-owner"],
)
def test_owner_prompt_delivery_batches_payloads(
    prompt_lengths: tuple[int, ...], payload_lengths: tuple[int, ...]
) -> None:
    wire = {}
    payloads = []
    sent_lengths = []

    class PromptDist:
        world_size = 2
        pp_size = 1
        has_pp = False
        supports_single_round_broadcast = False

        def __init__(self, rank: int) -> None:
            self.rank = rank

        def broadcast_int64(
            self, value: list[int], root: int = 0, prefer_cpu: bool = False
        ) -> list[int]:
            if self.rank == root:
                wire["header"] = list(value)
            return wire["header"]

        def broadcast(self, value: object, root: int = 0) -> object:
            if self.rank == root:
                wire["requests"] = pickle.dumps(value)
                return value
            return pickle.loads(wire["requests"])

        def isend(self, value: np.ndarray, dest: int, tag: int) -> SimpleNamespace:
            assert dest == 1
            payloads.append(value.copy())
            sent_lengths.append(value.size)
            return SimpleNamespace(Wait=lambda: None)

        def recv(self, value: np.ndarray, source: int, tag: int) -> None:
            assert source == 0
            payload = payloads.pop(0)
            assert value.shape == payload.shape
            np.copyto(value, payload)

    prompts = [
        (np.arange(length, dtype=np.int32) + index) % 129280
        for index, length in enumerate(prompt_lengths)
    ]
    queued = [
        RequestQueueItem(index, trtllm.Request(input_token_ids=prompt, max_tokens=8))
        for index, prompt in enumerate(prompts)
    ]
    root = RequestBroadcaster(PromptDist(0), MagicMock(), prompts_to_owners=True)
    peer = RequestBroadcaster(PromptDist(1), MagicMock(), prompts_to_owners=True)
    root_items = root.broadcast(queued)
    peer_items = peer.broadcast([])
    root.deliver_prompts({0: [], 1: root_items})
    peer.deliver_prompts({0: [], 1: peer_items})
    assert sent_lengths == list(payload_lengths)
    assert not payloads
    assert len(peer_items) == len(prompts)
    for item, expected in zip(peer_items, prompts):
        np.testing.assert_array_equal(item.prompt_token_ids, expected)
    admitted = merge_requests(
        peer_items,
        cp_config={},
        cp_rank=0,
        cp_size=1,
        exclude_last_generation_logits=False,
        is_disagg=False,
    )
    assert len(admitted) == len(prompts)
    for request, expected in zip(admitted, prompts):
        np.testing.assert_array_equal(request.get_tokens(0), expected)


@pytest.mark.parametrize("beam_width", [1, 2])
@pytest.mark.parametrize("overlap", [False, True])
def test_prepared_response_keeps_outputs_and_metadata_stable(
    beam_width: int, overlap: bool
) -> None:
    from tensorrt_llm._torch.pyexecutor.response_utils import prepare_response

    request = LlmRequest(
        request_id=42,
        input_tokens=[1, 2, 3],
        max_new_tokens=4,
        sampling_config=trtllm.SamplingConfig(beam_width=beam_width),
        is_streaming=True,
        return_log_probs=True,
        return_generation_logits=True,
        return_context_logits=True,
        return_logits_device_memory=False,
        exclude_last_generation_logits=overlap,
        additional_outputs=["hidden"],
    )
    request.state = LlmRequestState.GENERATION_IN_PROGRESS
    request.py_decoding_iter = 1
    request.py_draft_tokens = [7, 8]
    request.py_per_pos_drafted[0] = 2
    request.py_per_pos_accepted[0] = 1
    request.py_total_draft_tokens = 2
    request.py_total_accepted_draft_tokens = 1
    request.py_disaggregated_params = SimpleNamespace(ctx_usage={"prompt_tokens": 3})
    setattr(request, "py_ctx_computed_tokens", 3)
    setattr(request, "py_ctx_first_begin", 0)
    setattr(request, "py_ctx_num_chunks", 2)
    request.add_new_tokens([4] * beam_width)
    first_probs = [[{4: Logprob(-0.5)}] for _ in range(beam_width)]
    request.py_result.set_log_probs(first_probs, [-0.5] * beam_width)
    first_logits = torch.arange(beam_width * 4, dtype=torch.float32).reshape(1, beam_width, 4)
    request.py_result.append_generation_logits(first_logits)
    request.py_result.append_context_logits(torch.ones(3, 1, 4))
    first_prompt_rows = torch.arange(6, dtype=torch.float64).reshape(2, 3)
    request.py_result.append_prompt_logprobs(first_prompt_rows)
    request.py_result.append_additional_context_outputs("hidden", torch.ones(3, 2))
    request.py_result.append_additional_generation_outputs("hidden", torch.ones(1, 2))
    response = prepare_response(request, publish_metadata=True, include_latest_logits=overlap)
    assert response is not None
    assert request.decoding_iter == 1
    assert request.draft_tokens == [7, 8]
    assert response.result.per_pos_drafted[0] == 2
    assert response.result.spec_dec_totals == (1, 2)
    assert response.result.ctx_computed_tokens == 3
    assert response.result.ctx_first_begin == 0
    assert response.result.ctx_num_chunks == 2

    second_probs = [[{5: Logprob(-1.0)}] for _ in range(beam_width)]
    request.py_result.append_log_probs(second_probs)
    expected_history = (
        [first + second for first, second in zip(first_probs, second_probs)]
        if beam_width > 1
        else second_probs
    )
    assert request.py_result.log_probs == expected_history
    assert request.py_result.cum_log_probs == [-1.5] * beam_width
    request.py_result.append_generation_logits(first_logits + 10)
    request.py_result.append_prompt_logprobs(torch.ones(1, 3, dtype=torch.float64))
    request.py_result.append_additional_context_outputs("hidden", torch.zeros(1, 2))
    request.py_result.append_additional_generation_outputs("hidden", torch.zeros(1, 2))
    request.py_per_pos_drafted[0] = 9
    request.py_per_pos_accepted[0] = 7
    request.py_total_draft_tokens = 9
    request.py_disaggregated_params.ctx_usage["prompt_tokens"] = 99
    request.py_result.set_exclude_last_generation_logits(False)

    assert response.result.log_probs == first_probs
    assert response.result.cum_log_probs == [-0.5] * beam_width
    assert len(request.py_result.context_prompt_logprob_rows) == 2
    assert len(response.result.context_prompt_logprob_rows) == 1
    assert response.result.context_prompt_logprob_rows[0] is first_prompt_rows
    torch.testing.assert_close(response.result.generation_logits, first_logits.transpose(0, 1))
    torch.testing.assert_close(response.result.context_logits, torch.ones(3, 4))
    torch.testing.assert_close(
        response.result.additional_context_outputs["hidden"], torch.ones(3, 2)
    )
    torch.testing.assert_close(
        response.result.additional_generation_outputs["hidden"], torch.ones(1, 2)
    )
    assert response.result.per_pos_drafted[0] == 2
    assert response.result.per_pos_accepted[0] == 1
    assert response.result.spec_dec_totals == (1, 2)
    assert response.result.ctx_usage == {"prompt_tokens": 3}


def test_prepared_response_preserves_excluded_generation_logits() -> None:
    from tensorrt_llm._torch.pyexecutor.response_utils import prepare_response

    request = LlmRequest(
        request_id=42,
        input_tokens=[1, 2, 3],
        max_new_tokens=4,
        sampling_config=trtllm.SamplingConfig(),
        is_streaming=True,
        return_generation_logits=True,
        return_logits_device_memory=False,
        exclude_last_generation_logits=True,
    )
    request.state = LlmRequestState.GENERATION_IN_PROGRESS
    request.add_new_tokens([4])
    chunk_a = torch.arange(4, dtype=torch.float32).reshape(1, 1, 4)
    chunk_b = torch.full((1, 1, 4), 10.0)
    chunk_c = torch.full((1, 1, 4), 20.0)
    request.py_result.append_generation_logits(chunk_a)
    request.py_result.append_generation_logits(chunk_b)
    response = prepare_response(request)
    assert response is not None

    request.py_result.append_generation_logits(chunk_c)
    request.py_result.set_exclude_last_generation_logits(False)
    torch.testing.assert_close(request.py_result.generation_logits, chunk_c.transpose(0, 1))
    torch.testing.assert_close(response.result.generation_logits, chunk_a.transpose(0, 1))


@pytest.mark.parametrize("output_kind", ["context", "generation"])
@pytest.mark.parametrize("serializer", [pickle, cloudpickle])
def test_response_bounds_additional_outputs(output_kind: str, serializer: ModuleType) -> None:
    request = LlmRequest(
        request_id=42,
        input_tokens=[1, 2, 3],
        max_new_tokens=4,
        sampling_config=trtllm.SamplingConfig(),
        is_streaming=True,
        additional_outputs=["hidden", "single", "empty"],
    )
    request.state = LlmRequestState.GENERATION_IN_PROGRESS
    request.add_new_tokens([4])
    if output_kind == "context":
        append = request.py_result.append_additional_context_outputs
    else:
        append = request.py_result.append_additional_generation_outputs
    first = torch.ones(1, 2)
    append("hidden", first)
    append("hidden", first * 2)
    append("single", first)
    response = request.create_response()
    assert response is not None
    snapshot = response.result._py_result
    assert not hasattr(snapshot, "diff")
    assert request.py_result.diff is not None
    if output_kind == "context":
        assert snapshot._additional_context_outputs is request.py_result._additional_context_outputs
    else:
        assert (
            snapshot._additional_generation_outputs
            is request.py_result._additional_generation_outputs
        )

    # Each name has its own boundary, including outputs first populated later.
    append("hidden", first * 3)
    append("single", first * 4)
    append("empty", first * 5)
    if output_kind == "context":
        live_outputs = request.py_result._additional_context_outputs
    else:
        live_outputs = request.py_result._additional_generation_outputs
    live_outputs.setdefault("routed_experts", [])
    append("routed_experts", first * 6)
    restored = serializer.loads(serializer.dumps(response))
    assert restored.result._py_result._additional_context_output_lengths is None
    assert restored.result._py_result._additional_generation_output_lengths is None
    assert snapshot._additional_context_output_lengths is not None
    assert snapshot._additional_generation_output_lengths is not None
    diff = request.py_result.get_diff()
    chunks = (
        diff.additional_context_outputs_list
        if output_kind == "context"
        else diff.additional_generation_outputs_list
    )
    assert len(chunks) == 7
    for result in (response.result, restored.result):
        if output_kind == "context":
            outputs = result.additional_context_outputs
        else:
            outputs = result.additional_generation_outputs
        assert set(outputs) == {"hidden", "single"}
        torch.testing.assert_close(outputs["hidden"], torch.cat([first, first * 2]))
        torch.testing.assert_close(outputs["single"], first)
    if output_kind == "context":
        stored = restored.result._py_result._additional_context_outputs
    else:
        stored = restored.result._py_result._additional_generation_outputs
    assert {name: len(chunks) for name, chunks in stored.items()} == {
        "hidden": 2,
        "single": 1,
        "empty": 0,
    }
    assert not hasattr(restored.result._py_result, "diff")


def test_suppressed_response_preserves_pending_logprobs() -> None:
    from tensorrt_llm._torch.pyexecutor.response_utils import prepare_response

    request = LlmRequest(
        request_id=42,
        input_tokens=[1, 2, 3],
        max_new_tokens=4,
        sampling_config=trtllm.SamplingConfig(),
        is_streaming=True,
        return_log_probs=True,
    )
    request.state = LlmRequestState.GENERATION_IN_PROGRESS
    request.add_new_tokens([4])
    first = [{4: Logprob(-0.5)}]
    request.py_result.append_log_probs([first])
    assert prepare_response(request) is not None
    pending = [{5: Logprob(-0.25)}]
    request.py_result.append_log_probs([pending])
    assert prepare_response(request) is None
    assert request.py_result.log_probs == [pending]
    request.add_new_tokens([5])
    response = prepare_response(request)
    assert response.result.log_probs == [pending]
    assert response.result.cum_log_probs == [-0.75]


@pytest.mark.parametrize("broadcast_kind", ["single_round", "tensor_parallel", "pipeline_parallel"])
@pytest.mark.parametrize("prompts_to_owners", [False, True])
def test_request_broadcast_leaves_prompt_embeds_rows_on_rank0(
    broadcast_kind: str, prompts_to_owners: bool
) -> None:
    # Other ranks get the identity; first-stage TP ranks receive each chunk's
    # rows from TP rank 0 when it runs.
    from contextlib import nullcontext

    from tensorrt_llm.inputs.prompt_embeds import build_prompt_embeds

    _, prompt_embeds = build_prompt_embeds([1, 2, 3], torch.ones(3, 4))
    request = ExecutorRequest.adapt(trtllm.Request(input_token_ids=[1, 2, 3], max_tokens=4))
    request.inputs.prompt_embeds = prompt_embeds
    rows = prompt_embeds.embeds.clone()
    generation_only = ExecutorRequest.adapt(trtllm.Request(input_token_ids=[1, 2], max_tokens=4))
    generation_only.inputs.prompt_embeds = prompt_embeds.identity_only()
    # A cancellation carries no request.
    items = [
        RequestQueueItem(1, request),
        RequestQueueItem(2, generation_only),
        RequestQueueItem(3, is_canceled_request=True),
    ]
    transport = MagicMock(world_size=2, rank=0, has_pp=broadcast_kind == "pipeline_parallel")
    transport.supports_single_round_broadcast = broadcast_kind == "single_round"
    transport.is_first_pp_rank, transport.is_last_pp_rank = True, False
    transport.pp_size = 2
    transport.tp_cp_broadcast.side_effect = lambda value, root: value
    broadcaster = RequestBroadcaster(
        transport, SimpleNamespace(pause=nullcontext), prompts_to_owners=prompts_to_owners
    )
    with patch.dict("os.environ", {"TRTLLM_PP_REQ_SEND_ASYNC": "0"}):
        assert broadcaster.broadcast(items, known_nonempty=True) is items
        if broadcast_kind == "single_round":
            assert broadcaster.broadcast(items) is items
    sent_calls = {
        "single_round": transport.broadcast_or_none,
        "tensor_parallel": transport.broadcast,
        "pipeline_parallel": transport.tp_cp_broadcast,
    }[broadcast_kind].call_args_list
    if broadcast_kind == "pipeline_parallel":
        assert transport.send_object.call_args_list
        sent_calls += transport.send_object.call_args_list
    assert sent_calls
    for call in sent_calls:
        sent, sent_generation_only, cancel = pickle.loads(pickle.dumps(call.args[0]))
        assert sent.request.num_input_tokens == (1 if prompts_to_owners else 3)
        peer = sent.request.inputs.prompt_embeds
        assert peer.embeds is None and peer.prefillable
        assert peer.digest == prompt_embeds.digest
        assert not sent_generation_only.request.inputs.prompt_embeds.prefillable
        assert cancel.request is None and cancel.is_canceled_request
    assert request.inputs.prompt_embeds is prompt_embeds
    assert torch.equal(prompt_embeds.embeds, rows)


class TestDisaggGenSkipPromptTokens:
    """Check the prompt IDs and lengths that Helix generation workers receive."""

    @staticmethod
    def _make_gen_item(
        req_id: int, prompt_len: int, *, with_context: bool = True
    ) -> RequestQueueItem:
        output = trtllm.OutputConfig()
        output.exclude_input_from_output = True
        request = trtllm.Request(
            input_token_ids=list(range(10, 10 + prompt_len)),
            max_tokens=16,
            output_config=output,
            type=trtllm.RequestType.REQUEST_TYPE_GENERATION_ONLY,
            context_phase_params=trtllm.ContextPhaseParams(
                first_gen_tokens=[42],
                req_id=req_id,
                opaque_state=None,
                draft_tokens=None,
                ctx_dp_rank=None,
                disagg_info_endpoint=None,
            )
            if with_context
            else None,
        )
        return RequestQueueItem(req_id, request)

    @staticmethod
    def _broadcaster(dist: _SingleRoundDist, reader: str = "") -> RequestBroadcaster:
        from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
        from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
        from tensorrt_llm.llmapi.llm_args import SADecodingConfig

        executor = object.__new__(PyExecutor)
        executor.global_rank = dist.rank
        executor.dist = dist
        dist.mapping = (
            Mapping()
            if reader == "non_helix"
            else Mapping(world_size=4, cp_size=4, cp_config={"cp_type": CpType.HELIX})
        )
        executor.hang_detector = MagicMock()
        executor._gen_admission = SimpleNamespace(needs_clock=False)
        executor._waiting_queue_needs_clock = False
        executor.llm_args = SimpleNamespace(
            speculative_config=SADecodingConfig.model_construct() if reader == "sa" else None,
            cache_transceiver_config=None,
            kv_cache_config=SimpleNamespace(
                enable_block_reuse=False, event_buffer_max_size=0, use_kv_cache_manager_v2=True
            ),
            kv_connector_config=None,
            enable_return_routed_experts=reader == "routed_experts",
            watermark_config=object() if reader == "watermark" else None,
        )
        executor.kv_cache_transceiver = None if reader == "no_transceiver" else object()
        executor.track_unique_tokens = reader == "unique_tokens"
        executor.enable_kv_cache_events = reader == "events"
        executor.kv_connector_manager = object() if reader == "connector" else None
        executor.kv_cache_manager = SimpleNamespace(
            enable_block_reuse=reader == "reuse",
            kv_connector_manager=object() if reader == "cache_connector" else None,
        )
        executor.draft_kv_cache_manager = SimpleNamespace(
            enable_block_reuse=reader == "draft_reuse"
        )
        executor.adp_router = SimpleNamespace(reads_prompt_tokens=reader == "router")
        target = SimpleNamespace(
            runtime_hooks=RuntimeHooks(supports_disagg_gen_skip_prompt_tokens=reader != "target"),
            model=SimpleNamespace(disagg_remote_tail_replay=reader == "remote_tail"),
            prepare_disagg_generation_request=lambda request: None,
        )
        executor.model_engine = SimpleNamespace(model=target)
        draft = SimpleNamespace(
            runtime_hooks=RuntimeHooks(supports_disagg_gen_skip_prompt_tokens=reader != "draft"),
            prepare_disagg_generation_request=lambda request: None,
        )
        executor.draft_model_engine = SimpleNamespace(model=draft)
        executor.drafter = SimpleNamespace(
            runtime_hooks=RuntimeHooks(supports_disagg_gen_skip_prompt_tokens=reader != "drafter"),
            draft_model_engine=executor.draft_model_engine,
        )
        return executor._create_request_broadcaster()

    @pytest.mark.parametrize("single_round", [True, False])
    def test_skipped_prompt_preserves_queued_load_and_helix_positions(
        self, monkeypatch: pytest.MonkeyPatch, single_round: bool
    ) -> None:
        # One page per CP rank and a partial last page on rank 0.
        prompt_len = 4 * 64 + 1
        item = self._make_gen_item(101, prompt_len)
        threshold = prompt_len * 4
        monkeypatch.setenv("TLLM_DISAGG_GEN_SKIP_PROMPT_TOKENS", "1")
        monkeypatch.setenv("TLLM_DISAGG_GEN_SKIP_PROMPT_MIN_BYTES", str(threshold))
        dist = _SingleRoundDist(rank=0, supports=single_round)
        broadcaster = self._broadcaster(dist)
        short = self._make_gen_item(102, prompt_len - 1)
        assert broadcaster.broadcast([short])[0].request.num_input_tokens == prompt_len - 1
        root = broadcaster.broadcast([item])
        assert root[0].gen_skip_prompt and root[0].num_input_tokens == prompt_len
        assert item.request.num_input_tokens == prompt_len
        wire = pickle.dumps(dist.calls[-1][1], protocol=pickle.HIGHEST_PROTOCOL)
        assert len(wire) < len(pickle.dumps([item], protocol=pickle.HIGHEST_PROTOCOL))
        received = pickle.loads(wire)
        assert received[0].gen_skip_prompt
        assert received[0].num_input_tokens == prompt_len
        assert received[0].request.num_input_tokens == 1
        queued = QueuedLoadTracker()
        queued.add(received[0])
        assert queued.totals() == (0, 0, 1, prompt_len)

        for cp_rank in range(4):
            ref_req = merge_helix_requests([item], cp_rank, 4, 64, True)[0]
            skip_req = merge_helix_requests(received, cp_rank, 4, 64, True)[0]
            assert skip_req.total_input_len_cp == ref_req.total_input_len_cp == prompt_len
            assert skip_req.seqlen_this_rank_cp == ref_req.seqlen_this_rank_cp
            assert skip_req.prompt_len == ref_req.prompt_len
            assert skip_req.orig_prompt_len == ref_req.orig_prompt_len
            assert skip_req.py_helix_prompt_tail == []
            np.testing.assert_array_equal(skip_req.py_position_ids, ref_req.py_position_ids)
            for req in (ref_req, skip_req):
                req.add_new_token(42, 0)
                req.add_new_token(99, 0)
                assert req.get_tokens(0)[req.prompt_len :] == [42, 99]

    @pytest.mark.parametrize("threshold", [0, 4])
    def test_rebroadcast_preserves_original_length(
        self, monkeypatch: pytest.MonkeyPatch, threshold: int
    ) -> None:
        monkeypatch.setenv("TLLM_DISAGG_GEN_SKIP_PROMPT_TOKENS", "1")
        monkeypatch.setenv("TLLM_DISAGG_GEN_SKIP_PROMPT_MIN_BYTES", str(threshold))
        dist = _SingleRoundDist(rank=0)
        broadcaster = self._broadcaster(dist)
        deferred = broadcaster.broadcast([self._make_gen_item(1, 257)])
        assert deferred[0].request.num_input_tokens == 1
        broadcaster.broadcast(deferred)
        received = pickle.loads(pickle.dumps(dist.calls[-1][1]))
        assert received[0].num_input_tokens == 257
        request = merge_helix_requests(received, 0, 4, 64, True)[0]
        assert request.total_input_len_cp == 257
        assert request.py_position_ids[-1] == 256

    @pytest.mark.parametrize(
        "reader",
        [
            "default",
            "target",
            "draft",
            "drafter",
            "sa",
            "no_transceiver",
            "non_helix",
            "reuse",
            "draft_reuse",
            "connector",
            "cache_connector",
            "router",
            "remote_tail",
            "watermark",
            "unique_tokens",
            "events",
            "routed_experts",
        ],
    )
    def test_worker_keeps_full_prompt(self, monkeypatch: pytest.MonkeyPatch, reader: str) -> None:
        if reader == "default":
            monkeypatch.delenv("TLLM_DISAGG_GEN_SKIP_PROMPT_TOKENS", raising=False)
        else:
            monkeypatch.setenv("TLLM_DISAGG_GEN_SKIP_PROMPT_TOKENS", "1")
        monkeypatch.setenv("TLLM_DISAGG_GEN_SKIP_PROMPT_MIN_BYTES", "16")
        dist = _SingleRoundDist(rank=0)
        broadcaster = self._broadcaster(dist, reader)
        broadcaster.broadcast([self._make_gen_item(1, 4)])
        received = pickle.loads(pickle.dumps(dist.calls[-1][1]))[0]
        np.testing.assert_array_equal(
            received.request.get_input_token_ids_array(), [10, 11, 12, 13]
        )

    @pytest.mark.parametrize(
        "name,value",
        [
            ("TLLM_DISAGG_GEN_SKIP_PROMPT_TOKENS", "2"),
            ("TLLM_DISAGG_GEN_SKIP_PROMPT_MIN_BYTES", "64k"),
            ("TLLM_DISAGG_GEN_SKIP_PROMPT_MIN_BYTES", "-1"),
        ],
    )
    def test_invalid_configuration(
        self, monkeypatch: pytest.MonkeyPatch, name: str, value: str
    ) -> None:
        monkeypatch.setenv("TLLM_DISAGG_GEN_SKIP_PROMPT_TOKENS", "1")
        monkeypatch.setenv(name, value)
        with pytest.raises(ValueError, match=name):
            self._broadcaster(_SingleRoundDist(rank=0))

    @pytest.mark.parametrize(
        "reader",
        [
            "context_only",
            "missing_context",
            "children",
            "include_prompt",
            "context_logits",
            "repetition_penalty",
            "presence_penalty",
            "frequency_penalty",
            "beam_width",
            "num_return_sequences",
            "no_repeat_ngram_size",
            "prompt_ignore_length",
            "stop_words",
            "bad_words",
            "prompt_logprobs",
            "prompt_embeds",
            "trimmed_prefix",
            "logits_processor",
            "guided_decoding",
            "multimodal",
            "multimodal_data",
            "mrope",
            "encoder_ids",
            "encoder_features",
            "generation_first",
            "remote_tail",
        ],
    )
    def test_requests_that_read_the_prompt_keep_all_tokens(
        self, monkeypatch: pytest.MonkeyPatch, reader: str
    ) -> None:
        from tensorrt_llm.disaggregated_params import DisaggregatedParams, DisaggScheduleStyle
        from tensorrt_llm.inputs.prompt_embeds import build_prompt_embeds

        monkeypatch.setenv("TLLM_DISAGG_GEN_SKIP_PROMPT_TOKENS", "1")
        monkeypatch.setenv("TLLM_DISAGG_GEN_SKIP_PROMPT_MIN_BYTES", "16")
        item = self._make_gen_item(1, 4, with_context=reader != "missing_context")
        raw, inputs = item.request.request, item.request.inputs
        if reader == "context_only":
            raw.request_type = trtllm.RequestType.REQUEST_TYPE_CONTEXT_ONLY
        elif reader == "children":
            item.child_req_ids = [2]
        elif reader in ("include_prompt", "context_logits"):
            output = raw.output_config
            output.exclude_input_from_output = reader != "include_prompt"
            output.return_context_logits = reader == "context_logits"
            raw.output_config = output
        elif reader in ("stop_words", "bad_words"):
            setattr(raw, reader, [[11, 12, 99]])
        elif reader == "prompt_logprobs":
            inputs.prompt_logprobs = 1
        elif reader == "prompt_embeds":
            _, embeds = build_prompt_embeds([10, 11, 12, 13], torch.ones(4, 2))
            inputs.prompt_embeds = embeds.identity_only()
        elif reader == "trimmed_prefix":
            inputs.prompt_trimmed_prefix = 3
        elif reader == "logits_processor":
            inputs.logits_post_processors = []
        elif reader == "guided_decoding":
            raw.guided_decoding_params = trtllm.GuidedDecodingParams(
                trtllm.GuidedDecodingParams.GuideType.REGEX, guide="[0-9]+"
            )
        elif reader == "multimodal":
            raw.multimodal_input = trtllm.MultimodalInput([[1, 2]], [1], [2])
        elif reader == "multimodal_data":
            inputs.multimodal_data = {}
        elif reader == "mrope":
            raw.mrope_config = trtllm.MropeConfig(
                torch.ones(2, 4), torch.zeros(1, dtype=torch.int32)
            )
        elif reader == "encoder_ids":
            raw.encoder_input_token_ids = [1, 2]
        elif reader == "encoder_features":
            raw.encoder_input_features = torch.ones(2, 2)
        elif reader == "generation_first":
            inputs.disaggregated_params = DisaggregatedParams(
                schedule_style=DisaggScheduleStyle.GENERATION_FIRST
            )
        elif reader == "remote_tail":
            inputs.disaggregated_params = DisaggregatedParams(remote_tail_start=2)
        elif reader != "missing_context":
            raw.sampling_config = trtllm.SamplingConfig(**{reader: 2})

        dist = _SingleRoundDist(rank=0)
        self._broadcaster(dist).broadcast([item])
        received = dist.calls[-1][1][0]
        np.testing.assert_array_equal(
            received.request.get_input_token_ids_array(), [10, 11, 12, 13]
        )

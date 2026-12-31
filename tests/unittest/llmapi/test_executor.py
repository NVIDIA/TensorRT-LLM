# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import datetime
import pickle
import tempfile
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from pathlib import Path
from queue import Empty, Queue
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest
import zmq

from tensorrt_llm._utils import mpi_world_size, nvtx_range_debug
from tensorrt_llm.bindings import executor as tllm
from tensorrt_llm.disaggregated_params import DisaggregatedParams
from tensorrt_llm.executor import (DetokenizedGenerationResultBase,
                                   GenerationRequest, GenerationResult,
                                   GenerationResultBase, PostprocWorker)
from tensorrt_llm.executor.ipc import FusedIpcQueue, ZeroMqQueue
from tensorrt_llm.executor.utils import RequestError
from tensorrt_llm.inputs.multimodal import MultimodalInput, MultimodalParams
from tensorrt_llm.llmapi.engine_client.executor import GenerationExecutor
from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorProxy
from tensorrt_llm.llmapi.llm import BaseLLM, PreprocessedInputs, RequestOutput
from tensorrt_llm.llmapi.tokenizer import TransformersTokenizer
from tensorrt_llm.llmapi.utils import AsyncQueue
from tensorrt_llm.metrics import MetricNames
from tensorrt_llm.sampling_params import SamplingParams

# isort: off
from utils.llm_data import llm_models_root

pytestmark = pytest.mark.cpu_only

# isort: on

WORLD_SIZE = mpi_world_size()


@pytest.fixture(scope="module")
def engine_path():
    return Path(tempfile.tempdir) / "llm_engine"


def test_wait_first_completed_keeps_pending_result_after_duplicate():
    done = Mock(spec=GenerationResult, request_id=1, _done=True)
    pending = Mock(spec=GenerationResult, request_id=2, _done=False)
    executor = MagicMock(spec=GenerationExecutor)
    executor._results = MagicMock()

    def active(request_id):
        assert request_id == pending.request_id
        # Complete the request between the first and second polls.
        if executor._results.__contains__.call_count == 1:
            return True
        pending._done = True
        return False

    executor._results.__contains__.side_effect = active
    results = GenerationExecutor.wait_first_completed(executor,
                                                      [done, done, pending])
    assert next(results) is done
    assert not pending._done
    assert next(results) is pending
    assert pending._done
    assert list(results) == []


def test_invalid_sampling_params():
    with pytest.raises(ValueError):
        # n > 1 does not allow greedy decoding, which is deterministic.
        SamplingParams(max_tokens=4, n=4, top_k=1, top_p=0.0)
    with pytest.raises(ValueError):
        # n > beam_width is not possible because n exceeds the number of beam
        # search results
        SamplingParams(max_tokens=4, n=4, best_of=3, use_beam_search=True)


def test_FusedIpcQueue():
    producer_queue = FusedIpcQueue(is_server=True, fuse_message=False)
    consumer_queue = FusedIpcQueue(is_server=False,
                                   address=producer_queue.address,
                                   fuse_message=False)

    def producer(queue: FusedIpcQueue, n: int):
        for i in range(n):
            queue.put(i)
        queue.put(None)

    def consumer(queue: FusedIpcQueue):
        to_continue = True
        while to_continue:
            item = queue.get()
            item = [item] if not isinstance(item, list) else item

            for i in item:
                if i is None:
                    to_continue = False
                    break
                print(f"consumer got {i}")

    producer_thread = threading.Thread(target=producer,
                                       args=(producer_queue, 10))
    consumer_thread = threading.Thread(target=consumer, args=(consumer_queue, ))

    producer_thread.start()
    consumer_thread.start()

    producer_thread.join()
    consumer_thread.join()


def create_rsp(id, finished: bool = False):
    result = tllm.Result()
    result.output_token_ids = [[id]]
    if finished:
        result.finish_reasons = [tllm.FinishReason.END_ID]
    result.is_final = finished
    result.sequence_index = 0
    return tllm.Response(request_id=0, result=result, client_id=0)


def test_GenerationResultBase():
    sampling_params = SamplingParams(max_tokens=4)
    result = GenerationResultBase(
        id=2,
        sampling_params=sampling_params,
    )
    result._handle_response(create_rsp(2, finished=False))
    result._handle_response(create_rsp(3, finished=False))
    assert not result.finished
    result._handle_response(create_rsp(4, finished=True))
    print(result.outputs[0])
    assert len(result.outputs[0].token_ids) == 3
    assert result._done
    assert result.finished
    # finished is a read-only view of the completion flag; only `_done` is
    # ever written (by the response-handling paths), never the property.
    with pytest.raises(AttributeError):
        result.finished = False


@pytest.mark.parametrize("pytorch", [False, True])
@pytest.mark.parametrize("beam_search", [False, True])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("postproc", [False, True])
def test_result_stream_sequence_alignment(pytorch: bool, beam_search: bool,
                                          streaming: bool,
                                          postproc: bool) -> None:
    from tensorrt_llm._torch.pyexecutor.llm_request import (LlmResponse,
                                                            LlmResult, PyResult)
    from tensorrt_llm.llmapi.engine_client.result import (Logprob,
                                                          LogProbsResult,
                                                          ResponseWrapper)

    result = GenerationResultBase(id=0,
                                  sampling_params=SamplingParams(
                                      max_tokens=2,
                                      n=2,
                                      best_of=2,
                                      use_beam_search=beam_search,
                                      top_k=10,
                                      temperature=1.0,
                                      logprobs=1))
    worker = SimpleNamespace(_records={},
                             _record_creator=lambda inp, tokenizer: result,
                             _tokenizer=None,
                             _post_processor_hook=None)
    prompt_logprobs = [{7: Logprob(-0.75, rank=1)}]
    for step in ((1, 2) if streaming else (2, )):
        for sequence in ([0] if beam_search else [0, 1]):
            sequences = [0, 1] if beam_search else [sequence]
            native = tllm.Result()
            native.output_token_ids = [
                [100 + seq * 10 + pos for pos in range(1, step + 1)]
                if beam_search or not streaming else [100 + seq * 10 + step]
                for seq in sequences
            ]
            native.sequence_index = sequence
            native.finish_reasons = [
                tllm.FinishReason.LENGTH
                if step == 2 else tllm.FinishReason.NOT_FINISHED
            ] * len(sequences)
            native.is_final = step == 2 and (beam_search or sequence == 1)
            if pytorch:
                py_result = PyResult(prompt_len=1,
                                     max_new_tokens=2,
                                     use_device_memory=False,
                                     return_log_probs=True)
                py_result.set_log_probs([[{
                    token: Logprob(logprob=-0.25, rank=1)
                } for token in tokens] for tokens in native.output_token_ids],
                                        [-0.25 * step] * len(sequences))
                wrapped = LlmResult(native,
                                    py_result,
                                    is_final=native.is_final,
                                    time_breakdown_metrics={"step": step})
                response = LlmResponse(request_id=0,
                                       client_id=0,
                                       result=wrapped)
            else:
                response = tllm.Response(request_id=0,
                                         result=native,
                                         client_id=0)
            # Exercise the same response wrapper and pickle boundary used by IPC
            # and postprocessing, keeping prompt logprobs independent of Result.
            response = pickle.loads(
                pickle.dumps(
                    ResponseWrapper(
                        response,
                        logprobs=LogProbsResult(prompt=prompt_logprobs))))
            if postproc:
                with closing(asyncio.new_event_loop()) as loop:
                    loop.run_until_complete(
                        PostprocWorker._handle_input(
                            worker,
                            PostprocWorker.Input(
                                rsp=response,
                                sampling_params=result.sampling_params,
                                streaming=streaming)))
            else:
                result._handle_response(response)
            for seq in sequences:
                output = result._outputs[seq]
                assert output.token_ids == [
                    100 + seq * 10 + pos for pos in range(1, step + 1)
                ]
                assert output.token_ids_diff == ([100 + seq * 10 +
                                                  step] if streaming else
                                                 output.token_ids)
                expected_logprobs = ([{
                    token: Logprob(logprob=-0.25, rank=1)
                } for token in output.token_ids] if pytorch else [])
                assert output.logprobs == expected_logprobs
                assert output.logprobs_diff == (
                    expected_logprobs[-1:] if streaming else expected_logprobs)
                assert output.prompt_logprobs == prompt_logprobs
                assert output.cumulative_logprob == (-0.25 *
                                                     step if pytorch else None)
                assert output.finish_reason == ("length" if step == 2 else None)
            if pytorch:
                assert result.time_breakdown_metrics == {"step": step}
    assert result._done


def test_GenerationResult():
    request = GenerationRequest(prompt_token_ids=[12, 23, 34],
                                sampling_params=SamplingParams(max_tokens=4))
    result = GenerationResult(request)

    for i in range(11):
        result._handle_response(create_rsp(i + 33, finished=False))
    result._handle_response(create_rsp(44, finished=True))
    assert len(result.outputs[0].token_ids) == 12
    assert result._done


def test_context_result_preserves_multimodal_spans() -> None:
    from dataclasses import replace

    from tensorrt_llm.executor.base_worker import _get_params_for_first_rsp
    from tensorrt_llm.inputs.multimodal import MultimodalInputLayout

    # The marker at position zero is literal text. The first image spans two runs.
    ids = [7, 7, 20, 7, 24, 7]
    mm_input = MultimodalInput([[0] * 8, [1] * 8], [1, 5], [2, 1],
                               multimodal_item_run_cu_offsets=[0, 2, 3],
                               multimodal_run_positions=[1, 3, 5],
                               multimodal_run_lengths=[1, 1, 1])
    media = MultimodalParams(mm_input, {"special_token_offsets": [1]})
    request = GenerationRequest(prompt_token_ids=np.array(ids, dtype=np.int32),
                                sampling_params=SamplingParams(max_tokens=1),
                                multimodal_params=media)
    request.set_id(42)
    original = DisaggregatedParams(request_type="context_only",
                                   disagg_request_id=42)
    result = GenerationResult(request, disaggregated_params=original)
    llm = object.__new__(BaseLLM)
    llm.shutdown = Mock()
    llm.args = SimpleNamespace(
        kv_cache_config=SimpleNamespace(enable_block_reuse=True),
        disable_mm_encoder=False)
    llm._is_encoder_decoder_model = Mock(return_value=False)
    stale = MultimodalInputLayout(ids, [2, 1], [0, 5], [2, 1], [0, 2, 3],
                                  [0, 3, 5], [1, 1, 1])
    with pytest.raises(ValueError, match="item runs"):
        llm._preprocess(PreprocessedInputs(ids, media), request.sampling_params,
                        replace(original, multimodal_input_layout=stale))
    assert original.multimodal_positions is None
    sampling_params, _, params = _get_params_for_first_rsp(
        SimpleNamespace(_results={42: result}), 42)
    result = GenerationResultBase(42, sampling_params)
    result._disaggregated_params = params

    response = create_rsp(17, finished=True)
    response.result.context_phase_params = tllm.ContextPhaseParams([17], 42,
                                                                   None, None,
                                                                   None, None)
    result._handle_response(response)

    params = result.outputs[0].disaggregated_params
    assert params is not None
    assert params.first_gen_tokens == [17]
    assert params.disagg_request_id == 42
    assert params.multimodal_positions == [1, 5]
    assert params.multimodal_lengths == [2, 1]
    assert params.multimodal_hashes is None
    assert params.multimodal_input_layout is None
    assert params.multimodal_input == mm_input
    assert params.multimodal_prompt_length == len(ids)
    mm_input.multimodal_hashes[0][0] = 99
    assert params.multimodal_input.multimodal_hashes[0][0] == 0
    assert request._prompt_token_ids is None
    assert request.prompt_token_ids == ids


def _decode_llm() -> BaseLLM:
    llm = object.__new__(BaseLLM)
    llm.shutdown = Mock()
    llm._encode_only = False
    llm._executor = Mock()
    llm._executor.is_shutdown.return_value = False
    llm._check_arguments = Mock()
    llm._is_encoder_decoder_model = Mock(return_value=False)
    llm._tokenizer = None
    llm._post_processor_hook = None
    llm.args = SimpleNamespace(
        kv_cache_config=SimpleNamespace(enable_block_reuse=True),
        disable_mm_encoder=False,
        mm_encoder_only=False,
        return_perf_metrics=False)
    llm._prepare_sampling_params = Mock(return_value=SamplingParams(
        max_tokens=1))
    return llm


def test_prepared_text_requires_token_ids() -> None:
    llm = _decode_llm()
    with pytest.raises(TypeError, match="object of type 'NoneType' has no len"):
        llm.generate_async(PreprocessedInputs(None))


def test_preprocess_rejects_prepared_text() -> None:
    with pytest.raises(TypeError,
                       match="Invalid type of inputs for llm.generate"):
        _decode_llm().preprocess(PreprocessedInputs([1]))


def test_explicit_null_token_ids_take_precedence_over_text() -> None:
    llm = _decode_llm()
    llm.input_processor = Mock(return_value=([7], None))
    prepared = llm.preprocess({"prompt": "text", "prompt_token_ids": None})
    assert prepared.prompt_token_ids is None
    llm.input_processor.assert_not_called()


def test_prepared_context_keeps_array_and_checks_layout() -> None:
    from tensorrt_llm.inputs.multimodal import MultimodalInputLayout

    llm = _decode_llm()
    llm.args.backend = "pytorch"
    llm._hf_model_config = None
    ids = np.array([1, 7, 2], dtype=np.int32)
    handoff = DisaggregatedParams(request_type="context_only")
    prompt: dict = {"prompt_token_ids": ids}
    prepared = llm.preprocess(prompt, disaggregated_params=handoff)
    with patch.object(RequestOutput, "_from_generation_result"):
        llm.generate_async(prepared, disaggregated_params=handoff)
    submitted = llm._executor.generate_async.call_args.args[0]
    assert submitted is ids
    np.testing.assert_array_equal(submitted, [1, 7, 2])

    handoff.multimodal_input_layout = MultimodalInputLayout([1, 7, 3], [1], [1],
                                                            [1])
    with pytest.raises(ValueError, match="item runs"):
        llm.generate_async(llm.preprocess(prompt), disaggregated_params=handoff)


def _decode_keys(llm: BaseLLM, inputs: dict | PreprocessedInputs,
                 handoff: DisaggregatedParams) -> list:
    from dataclasses import asdict

    from _torch.pyexecutor.kv_cache.test_kv_cache_v2_multimodal_runs import (
        _make_manager, _make_request)

    with patch.object(RequestOutput, "_from_generation_result"):
        llm.generate_async(inputs, disaggregated_params=handoff)
    call = llm._executor.generate_async.call_args
    ids = call.args[0]
    media = call.kwargs["multimodal_params"]
    identity = None
    if media is not None:
        media.release_handles()
        identity = media.multimodal_input
    fields = asdict(identity) if identity is not None else {}
    request = _make_request(ids, **fields)
    return list(
        _make_manager(100)._augment_tokens_for_block_reuse(ids, request))


def _sparse_decode_inputs(
        ids: list[int],
        value: int = 9) -> tuple[PreprocessedInputs, DisaggregatedParams]:
    # The context has hashes and spans but no layout. Decode has exact runs.
    handoff = DisaggregatedParams(request_type="generation_only",
                                  multimodal_hashes=[[9] * 8, [8] * 8],
                                  multimodal_positions=[1, 5],
                                  multimodal_lengths=[2, 1])
    local = MultimodalInput([[value] * 8, [8] * 8], [1, 5], [2, 1],
                            multimodal_uuids=["image-0", "image-1"],
                            multimodal_item_run_cu_offsets=[0, 2, 3],
                            multimodal_run_positions=[1, 3, 5],
                            multimodal_run_lengths=[1, 1, 1])
    return PreprocessedInputs(ids, MultimodalParams(local)), handoff


@pytest.mark.parametrize("generation_first", [False, True])
def test_decode_requires_context_identity_for_reuse(
        generation_first: bool) -> None:
    from inputs.test_multimodal import _KwargsHashFakeProcessor

    from tensorrt_llm.conversation_params import ConversationParams
    from tensorrt_llm.disaggregated_params import DisaggScheduleStyle
    from tensorrt_llm.scheduling_params import SchedulingParams

    llm = _decode_llm()
    llm.input_processor = _KwargsHashFakeProcessor()
    reply = DisaggregatedParams(request_type="generation_only")
    if generation_first:
        reply.schedule_style = DisaggScheduleStyle.GENERATION_FIRST
    ids = [10, 101, 102, 20]
    local = MultimodalInput([[9] * 8], [1], [2])
    conversation = ConversationParams(conversation_id="session")
    scheduling = SchedulingParams(subagent_affinity_id="agent")
    different = MultimodalInput([[8] * 8], [1], [2])
    prepared = PreprocessedInputs(ids, MultimodalParams(local))
    unkeyed = MultimodalParams(multimodal_data={"image": {}})
    salts = set()
    for inputs, context, reuse in (
        (ids, None, generation_first),
        (PreprocessedInputs(ids), None, generation_first),
        (prepared, None, generation_first),
        (prepared, local, True),
        (prepared, different, False),
        (PreprocessedInputs(ids, unkeyed), None, False),
    ):
        reply.multimodal_input = context
        with patch.object(RequestOutput, "_from_generation_result"):
            llm.generate_async(inputs,
                               disaggregated_params=reply,
                               conversation_params=conversation,
                               scheduling_params=scheduling,
                               cache_salt="tenant")
        submitted = llm._executor.generate_async.call_args.kwargs
        affinity = submitted["scheduling_params"].subagent_affinity_id
        if reuse:
            assert submitted["cache_salt"] == "tenant"
            assert submitted["conversation_params"] == conversation
            assert affinity == "agent"
        else:
            assert submitted["conversation_params"] is None
            assert affinity is None
            salt = submitted["cache_salt"]
            assert salt and salt != "tenant" and salt not in salts
            salts.add(salt)


def test_decode_keeps_prepared_image_identity() -> None:
    llm = _decode_llm()
    ids = [1, 7, 2, 7, 3, 7]
    keys = []
    for value in (9, 6):
        prepared, handoff = _sparse_decode_inputs(ids, value)
        # Prepared inputs keep their own identity even if the context differs.
        handoff.multimodal_input = MultimodalInput([[9] * 8, [8] * 8], [1, 5],
                                                   [2, 1])
        tokens = _decode_keys(llm, prepared, handoff)
        assert llm._executor.generate_async.call_args.kwargs["cache_salt"]
        assert tokens[1].digest == value.to_bytes(4, "big") * 8
        keys.append(tokens)
    assert keys[0] != keys[1]


def test_decode_keeps_empty_spans_with_prepared_media() -> None:
    llm = _decode_llm()
    prepared, _ = _sparse_decode_inputs([1, 7, 2, 7, 3, 7])
    reply = DisaggregatedParams(request_type="generation_only",
                                multimodal_positions=[],
                                multimodal_lengths=[])
    _decode_keys(llm, prepared, reply)
    submitted = llm._executor.generate_async.call_args.kwargs
    assert submitted["disaggregated_params"] == reply
    assert reply.multimodal_positions == reply.multimodal_lengths == []


def test_decode_keeps_media_identity_with_empty_embeddings() -> None:
    import torch
    from inputs.test_multimodal import _KwargsHashFakeProcessor

    llm = _decode_llm()
    llm.input_processor = _KwargsHashFakeProcessor()
    inputs = {
        "prompt": "Describe the image.",
        "multi_modal_data": {
            "image": [torch.ones(1, 1, 3)]
        },
    }
    handoff = DisaggregatedParams(request_type="generation_only")
    expected = _decode_keys(llm, inputs, handoff)
    assert llm._executor.generate_async.call_args.kwargs[
        "multimodal_params"].multimodal_input is not None
    for empty in ({}, {"image": []}):
        assert _decode_keys(llm, {
            **inputs, "multi_modal_embeddings": empty
        }, handoff) == expected


def test_decode_keeps_uuids_in_cache_events() -> None:
    from tensorrt_llm._utils import KVCacheEventSerializer

    llm = _decode_llm()
    prepared, handoff = _sparse_decode_inputs([1, 7, 2, 7, 3, 7])
    tokens = _decode_keys(llm, prepared, handoff)
    media = llm._executor.generate_async.call_args.kwargs["multimodal_params"]
    assert media.multimodal_input.multimodal_uuids == ["image-0", "image-1"]
    for index, position in enumerate((1, 5)):
        token = tokens[position]
        event = KVCacheEventSerializer._mm_key_to_json(
            (token.digest, 0, token.uuid, True))
        assert event["uuid"] == f"image-{index}"
        assert event["hash"] == (9 - index).to_bytes(4, "big").hex() * 8


def test_decode_preserves_text_between_video_runs() -> None:
    from tensorrt_llm.runtime.kv_cache_manager_v2 import MmItemContext

    llm = _decode_llm()
    salts = set()
    for ids in ([1, 7, 2, 7, 3, 7], [1, 7, 4, 7, 3, 7]):
        local, handoff = _sparse_decode_inputs(ids)
        # The first span would cover text at index 2. IDs alone stay unkeyed.
        prepared = llm.preprocess(ids, disaggregated_params=handoff)
        assert _decode_keys(llm, prepared, handoff) == ids
        salts.add(llm._executor.generate_async.call_args.kwargs["cache_salt"])
        # A prepared request with its own video runs keys only the media.
        tokens = _decode_keys(llm, local, handoff)
        assert isinstance(tokens[1], MmItemContext)
        assert tokens[2] == ids[2]
    assert None not in salts and len(salts) == 2


def _mrope_handoff(length: int) -> DisaggregatedParams:
    return DisaggregatedParams(
        request_type="generation_only",
        mrope_position_ids_handle={"tensor_size": [3, 1, length]},
        mrope_position_deltas_handle={"tensor_size": [1, 1]})


def _context_handoff(mrope: bool) -> DisaggregatedParams:
    import torch

    from tensorrt_llm._torch.shared_tensor import SharedTensorContainer

    params = DisaggregatedParams(request_type="context_only",
                                 first_gen_tokens=[17],
                                 multimodal_positions=[1],
                                 multimodal_lengths=[2])
    if mrope:
        ids = torch.tensor([0, 1, 1, 2]).expand(3, 1, 4)
        delta = torch.tensor([[-1]], dtype=torch.int32)
        params.mrope_position_ids_handle = SharedTensorContainer.from_tensor_bytes(
            ids).dump_to_dict()
        params.mrope_position_deltas_handle = SharedTensorContainer.from_tensor_bytes(
            delta).dump_to_dict()
    return params


@pytest.mark.parametrize("resend", [False, True])
def test_decode_restores_context_with_empty_media_or_prompt_embeds(
        resend: bool) -> None:
    import torch
    from inputs.test_multimodal import _KwargsHashFakeProcessor

    llm = _decode_llm()
    llm.input_processor = _KwargsHashFakeProcessor()
    llm.args.backend = "pytorch"
    handoff = _context_handoff(True)
    handoff.request_type = "generation_only"
    handoff.multimodal_input = MultimodalInput([[1] * 8], [1], [2])
    inputs: dict = {"prompt_token_ids": [10, 101, 102, 20]}
    if resend:
        inputs.update(prompt_embeds=torch.ones(1, 8),
                      prompt_embeds_mask=[True, False, False, False])
        snapshot = llm.preprocess(inputs).prompt_embeds
        assert snapshot is not None
        handoff.prompt_embeds = snapshot.identity_only()
    else:
        inputs["multi_modal_data"] = {"image": None}
    prepared = llm.preprocess(inputs, disaggregated_params=handoff)
    for prompt in (inputs, prepared):
        with patch.object(RequestOutput, "_from_generation_result"):
            llm.generate_async(prompt, disaggregated_params=handoff)
        submitted = llm._executor.generate_async.call_args.kwargs
        assert submitted["cache_salt"] is None
        assert submitted["prompt_embeds"] is handoff.prompt_embeds
        media = submitted["multimodal_params"]
        assert media.multimodal_input == handoff.multimodal_input
        assert media.multimodal_data["mrope_config"] == {
            "mrope_position_ids": handoff.mrope_position_ids_handle,
            "mrope_position_deltas": handoff.mrope_position_deltas_handle,
        }


def test_decode_keeps_expanded_ids_with_original_prompt() -> None:
    from inputs.test_multimodal import _KwargsHashFakeProcessor

    llm = _decode_llm()
    llm.input_processor = _KwargsHashFakeProcessor(call_with_text_prompt=Mock(
        return_value=([10, 101, 20], None)))
    handoff = _context_handoff(True)
    handoff.request_type = "generation_only"
    handoff.multimodal_input = MultimodalInput([[1] * 8], [1], [2])
    handoff.multimodal_prompt_length = 4
    with patch.object(RequestOutput, "_from_generation_result"):
        for media in (None, {}):
            inputs: dict = {
                "prompt": "Describe <image>.",
                "prompt_token_ids": [10, 101, 102, 20],
                "multi_modal_data": media,
            }
            llm.generate_async(inputs, disaggregated_params=handoff)
    control, empty = llm._executor.generate_async.call_args_list
    assert empty == control


def test_decode_releases_restored_handles_on_rejection() -> None:
    import torch

    from tensorrt_llm._torch.shared_tensor import SharedTensorContainer

    llm = _decode_llm()
    llm.args.backend = "pytorch"
    prompt = llm.preprocess({"prompt_embeds": torch.ones(4, 8)})
    handoff = _context_handoff(False)
    handoff.request_type = "generation_only"
    assert prompt.prompt_embeds is not None
    handoff.prompt_embeds = prompt.prompt_embeds.identity_only()
    ids = SharedTensorContainer.from_tensor(torch.zeros(3, 1, 4)).dump_to_dict()
    delta = SharedTensorContainer.from_tensor(torch.zeros(1, 1)).dump_to_dict()
    handoff.mrope_position_ids_handle = ids
    handoff.mrope_position_deltas_handle = delta
    llm._check_arguments.side_effect = ValueError("reject")
    with patch.object(SharedTensorContainer,
                      "release_dict",
                      wraps=SharedTensorContainer.release_dict) as release:
        with pytest.raises(ValueError, match="reject"):
            llm.generate_async(prompt, disaggregated_params=handoff)
    assert [call.args[0] for call in release.call_args_list] == [ids, delta]


@pytest.mark.parametrize("reply_mrope", [False, True])
def test_prepared_decode_mrope_handles(reply_mrope: bool) -> None:
    llm = _decode_llm()
    local = _context_handoff(True)
    config = {
        "mrope_position_ids": local.mrope_position_ids_handle,
        "mrope_position_deltas": local.mrope_position_deltas_handle,
    }
    media = MultimodalParams(multimodal_data={"mrope_config": config})
    prepared = PreprocessedInputs([10, 101, 102, 20], media)
    handoff = _context_handoff(reply_mrope)
    handoff.request_type = "generation_only"
    expected = handoff if reply_mrope else local
    ids = expected.mrope_position_ids_handle
    deltas = expected.mrope_position_deltas_handle
    _decode_keys(llm, prepared, handoff)
    params = llm._executor.generate_async.call_args.kwargs[
        "disaggregated_params"]
    # The ZeroMQ worker checks handle identity, even for equal tensor values.
    assert params.mrope_position_ids_handle is ids
    assert params.mrope_position_deltas_handle is deltas


@pytest.mark.parametrize("mrope,reuse", [(True, True), (False, False)])
def test_openai_decode_handoff(mrope: bool, reuse: bool) -> None:
    import torch
    from inputs.test_multimodal import _KwargsHashFakeProcessor

    from tensorrt_llm.inputs.registry import create_input_processor_with_hash
    from tensorrt_llm.serve.openai_protocol import \
        DisaggregatedParams as OpenAIParams
    from tensorrt_llm.serve.openai_protocol import (to_disaggregated_params,
                                                    to_llm_disaggregated_params)

    llm = _decode_llm()
    llm.args.kv_cache_config.enable_block_reuse = reuse
    llm.input_processor = _KwargsHashFakeProcessor()
    process = create_input_processor_with_hash(llm.input_processor)
    keys = []
    for value in (0, 1):
        image = torch.full((3, 2, 2), value, dtype=torch.uint8)
        inputs = {"prompt": "", "multi_modal_data": {"image": [image]}}
        ids, extra = process(inputs, None)
        context = _context_handoff(mrope)
        context.multimodal_input = extra["multimodal_input"]
        context.multimodal_prompt_length = len(ids)
        wire = to_disaggregated_params(context).model_dump_json()
        request = OpenAIParams.model_validate_json(wire)
        request.request_type = "generation_only"
        handoff = to_llm_disaggregated_params(request)
        keys.append(_decode_keys(llm, {"prompt_token_ids": ids}, handoff))
        submitted = llm._executor.generate_async.call_args.kwargs
        assert submitted["cache_salt"] is None
        assert handoff.multimodal_prompt_length == len(ids)
        assert submitted[
            "disaggregated_params"].multimodal_prompt_length is None
        media = submitted["multimodal_params"]
        assert media.multimodal_input == context.multimodal_input
        assert handoff.mrope_position_ids_handle == context.mrope_position_ids_handle
        assert handoff.mrope_position_deltas_handle == context.mrope_position_deltas_handle
    assert keys[0] != keys[1]


@pytest.mark.parametrize("mrope", [True, False])
def test_decode_without_identity_uses_private_salt(mrope: bool) -> None:
    from inputs.test_multimodal import _KwargsHashFakeProcessor

    llm = _decode_llm()
    llm.input_processor = _KwargsHashFakeProcessor()
    handoff = _context_handoff(mrope)
    handoff.request_type = "generation_only"
    salts = []
    ids = [10, 101, 102, 20]
    prepared = llm.preprocess(ids, disaggregated_params=handoff)
    assert prepared.multimodal_params is None
    for inputs in (ids, prepared):
        with patch.object(RequestOutput, "_from_generation_result"):
            llm.generate_async(inputs,
                               disaggregated_params=handoff,
                               cache_salt="tenant")
        submitted = llm._executor.generate_async.call_args.kwargs
        salts.append(submitted["cache_salt"])
        if mrope:
            media = submitted["multimodal_params"]
            try:
                media.to_tensor("multimodal_data")
                assert media.item_metadata is None
                assert media.multimodal_input is None
                assert set(media.multimodal_data) == {"mrope_config"}
                state = media.multimodal_data["mrope_config"]
                positions = state["mrope_position_ids"].tolist()
                assert positions == [[[0, 1, 1, 2]]] * 3
                assert state["mrope_position_deltas"].item() == -1
            finally:
                media.release_handles()
    assert all(salts) and len({"tenant", *salts}) == 3


def test_decode_legacy_mrope_without_processor() -> None:
    llm = _decode_llm()
    handoff = _context_handoff(True)
    handoff.request_type = "generation_only"
    handoff.multimodal_positions = handoff.multimodal_lengths = None
    _decode_keys(llm, {"prompt_token_ids": [10, 101, 102, 20]}, handoff)
    assert llm._executor.generate_async.call_args.kwargs["cache_salt"]


def test_context_text_with_literal_placeholder() -> None:
    from inputs.test_multimodal import _KwargsHashFakeProcessor

    llm = _decode_llm()
    llm.input_processor = _KwargsHashFakeProcessor()
    ids = [10, 101, 20]
    request = GenerationRequest(prompt_token_ids=ids,
                                sampling_params=SamplingParams(max_tokens=1))
    original = DisaggregatedParams(request_type="context_only")
    result = GenerationResult(request, disaggregated_params=original)
    assert original.multimodal_positions is None
    reply = result.disaggregated_params
    assert reply is not None
    assert reply.multimodal_positions == reply.multimodal_lengths == []
    reply.request_type = "generation_only"
    _decode_keys(llm, {"prompt_token_ids": ids}, reply)
    submitted = llm._executor.generate_async.call_args.kwargs
    assert submitted["cache_salt"] is None
    assert submitted["disaggregated_params"].multimodal_positions is None
    assert submitted["disaggregated_params"].multimodal_lengths is None


@pytest.mark.parametrize("empty_media,with_mask", [(False, False),
                                                   (True, False), (True, True)])
def test_decode_consumes_text_marker_for_string(empty_media: bool,
                                                with_mask: bool) -> None:
    from inputs.test_multimodal import _KwargsHashFakeProcessor

    llm = _decode_llm()
    inputs = {
        "prompt": "text",
        "multi_modal_data": {}
    } if empty_media else "text"
    # The hashing wrapper adds a zero mask to empty processor output.
    extra = {"multimodal_data": {}} if with_mask else None
    llm.input_processor = _KwargsHashFakeProcessor()
    reply = DisaggregatedParams(request_type="generation_only",
                                multimodal_positions=[],
                                multimodal_lengths=[])
    with (patch.object(llm.input_processor,
                       "call_with_text_prompt",
                       return_value=([10, 20], extra)),
          patch.object(MultimodalParams, "to_handle"),
          patch.object(RequestOutput, "_from_generation_result")):
        llm.generate_async(inputs, disaggregated_params=reply)
    submitted = llm._executor.generate_async.call_args.kwargs
    if with_mask:
        data = submitted["multimodal_params"].multimodal_data
        assert data["multimodal_embed_mask_cumsum"].tolist() == [0, 0]
    params = submitted["disaggregated_params"]
    assert params.multimodal_positions is params.multimodal_lengths is None
    assert submitted["cache_salt"] is None
    assert reply.multimodal_positions == reply.multimodal_lengths == []


@pytest.mark.parametrize("exact", [False, True])
def test_decode_rejects_overlapping_items(exact: bool) -> None:
    from inputs.test_multimodal import _KwargsHashFakeProcessor

    llm = _decode_llm()
    llm.input_processor = _KwargsHashFakeProcessor()
    runs = ([0, 1, 2], [3, 3], [2, 2]) if exact else ()
    identity = MultimodalInput.from_components([[1] * 8, [2] * 8], [3, 3],
                                               [2, 2], None, *runs)
    with pytest.raises(ValueError, match="prompt order|overlap"):
        params = DisaggregatedParams(request_type="generation_only",
                                     multimodal_input=identity)
        llm.generate_async([10, 11, 12, 101, 102], disaggregated_params=params)
    llm._executor.generate_async.assert_not_called()


@pytest.mark.parametrize("case", [
    "digest", "count", "text", "bounds", "length", "no_ids", "no_delta",
    "plain_length"
])
def test_decode_rejects_inconsistent_handoff(case: str) -> None:
    from inputs.test_multimodal import _KwargsHashFakeProcessor

    llm = _decode_llm()
    llm.input_processor = _KwargsHashFakeProcessor()
    params = _context_handoff(case != "plain_length")
    params.request_type = "generation_only"
    identity = MultimodalInput([[1] * 8], [1], [2])
    params.multimodal_input = identity
    ids = [10, 101, 102, 20]
    if case == "plain_length":
        params.multimodal_prompt_length = len(ids) + 1
    elif case == "digest":
        identity.multimodal_hashes[0].pop()
    elif case == "count":
        identity.multimodal_hashes.append([2] * 8)
    elif case == "text":
        ids[2] = 11
    elif case == "bounds":
        params.multimodal_positions = identity.multimodal_positions = [3]
    elif case == "no_ids":
        params.mrope_position_ids_handle = None
    elif case == "no_delta":
        params.mrope_position_deltas_handle = None
    else:
        ids.append(30)
    with pytest.raises(ValueError):
        llm.generate_async(ids, disaggregated_params=params)
    llm._executor.generate_async.assert_not_called()


def test_decode_keys_attached_embeddings() -> None:
    import torch
    from _torch.multimodal.test_external_embedding import (
        _make_qwen3_vl_config, _make_qwen3_vl_processor, _PromptTokenizer,
        _qwen_items)

    llm = _decode_llm()
    config = _make_qwen3_vl_config(hidden_size=4)
    llm.input_processor = _make_qwen3_vl_processor(config,
                                                   _PromptTokenizer(config))
    ids = [
        5, config.vision_start_token_id, config.image_token_id,
        config.vision_end_token_id, 5
    ]
    handoff = _mrope_handoff(len(ids))
    keys = []
    for value in (1., 2.):
        inputs = {
            "prompt_token_ids": ids,
            "multi_modal_embeddings": {
                "image": _qwen_items(config, torch.full((1, 8), value))
            }
        }
        tokens = _decode_keys(llm, inputs, handoff)
        assert llm._executor.generate_async.call_args.kwargs["cache_salt"]
        assert isinstance(tokens[2], bytes) and len(tokens[2]) == 32
        keys.append(tokens[2])
    assert keys[0] != keys[1]


@pytest.mark.parametrize("preprocess", [False, True])
def test_decode_rejects_wrong_uuid_count(preprocess: bool) -> None:
    import torch
    from inputs.test_multimodal import _KwargsHashFakeProcessor

    from tensorrt_llm._torch.shared_tensor import SharedTensorContainer

    llm = _decode_llm()
    llm.input_processor = _KwargsHashFakeProcessor()
    ids = [10, 101, 102, 20]
    handoff = _mrope_handoff(len(ids))
    inputs = {
        "prompt_token_ids": ids,
        "multi_modal_data": {
            "image": [torch.ones(1, 1, 3)]
        },
        "multi_modal_uuids": {
            "image": ["one", "two"]
        },
    }
    # The shape-only handles have no storage to release.
    with patch.object(SharedTensorContainer, "release_dict"):
        with pytest.raises(ValueError, match="UUID list length"):
            request = llm.preprocess(
                inputs, disaggregated_params=handoff) if preprocess else inputs
            llm.generate_async(request, disaggregated_params=handoff)
    llm._executor.generate_async.assert_not_called()


@pytest.mark.parametrize("postproc", ["direct", "worker", "frontend"])
def test_encoder_reply_preserves_digest_and_handles(postproc: str) -> None:
    from tensorrt_llm._torch.pyexecutor.llm_request import (LlmResponse,
                                                            LlmResult)
    from tensorrt_llm.executor.base_worker import _send_rsp_to_postproc

    mm_input = MultimodalInput([[7] * 8, [8] * 8], [1, 5], [2, 1],
                               multimodal_item_run_cu_offsets=[0, 2, 3],
                               multimodal_run_positions=[1, 3, 5],
                               multimodal_run_lengths=[1, 1, 1])
    request = GenerationRequest([3, 7, 4, 7, 5, 8],
                                SamplingParams(max_tokens=1),
                                multimodal_params=MultimodalParams(mm_input))
    request.set_id(0)
    result = GenerationResult(request)
    mm_input.multimodal_hashes[0][0] = -1
    handles = [{"tensor_size": [2, 16]}, {"tensor_size": [1, 16]}]
    py_result = SimpleNamespace(**dict.fromkeys(LlmResult.py_result_properties))
    py_result.mm_embedding_handles = handles
    response = LlmResponse(0,
                           result=LlmResult(create_rsp(2, finished=True).result,
                                            py_result,
                                            is_final=True),
                           client_id=0)
    if postproc == "frontend":
        from tensorrt_llm.executor.utils import PostprocWorkerConfig
        from tensorrt_llm.llmapi.engine_client.frontend_postproc import \
            FrontendPostprocPool

        pool = FrontendPostprocPool(
            PostprocWorkerConfig(num_postprocess_workers=1))
        try:
            pool.submit(response, result, lambda *_: None)
            result.result(timeout=5)
        finally:
            pool.shutdown()
    elif postproc == "worker":
        batches = [[]]
        worker = SimpleNamespace(
            _results={0: result},
            postproc_queues=None,
            postproc_config=SimpleNamespace(num_postprocess_workers=1))
        _send_rsp_to_postproc(worker, response, batches)
        record = GenerationResultBase(0, request.sampling_params)
        postprocessor = SimpleNamespace(_records={},
                                        _record_creator=lambda *args: record,
                                        _tokenizer=None,
                                        _post_processor_hook=None)
        with closing(asyncio.new_event_loop()) as loop:
            out, metrics, perf, dp = loop.run_until_complete(
                PostprocWorker._handle_input(postprocessor, batches[0][0]))
        result._handle_response(
            PostprocWorker.Output(0, out, True, metrics, perf, dp))
    else:
        result._handle_response(response)
    assert result.outputs[0].disaggregated_params is result.disaggregated_params
    assert result.disaggregated_params is not None
    assert result.disaggregated_params.multimodal_hashes == [[7] * 8, [8] * 8]
    assert result.disaggregated_params.multimodal_embedding_handles == handles


def test_context_result_preserves_remote_tail_handoff() -> None:
    from types import SimpleNamespace

    from tensorrt_llm._torch.pyexecutor.llm_request import (LlmResponse,
                                                            LlmResult)

    result = GenerationResultBase(42, SamplingParams(max_tokens=1))
    result._disaggregated_params = DisaggregatedParams(
        request_type="context_only", disagg_request_id=42)

    response = create_rsp(17, finished=True)
    response.result.context_phase_params = tllm.ContextPhaseParams([17], 42,
                                                                   None, [18],
                                                                   None, None)
    py_result = SimpleNamespace(
        **{name: None
           for name in LlmResult.py_result_properties})
    wrapped_result = LlmResult(response.result, py_result, is_final=True)
    wrapped_result.remote_tail_start = 64
    result._handle_response(
        LlmResponse(request_id=42, result=wrapped_result, client_id=42))

    params = result.outputs[0].disaggregated_params
    assert params.remote_tail_start == 64
    assert params.first_gen_tokens == []
    assert params.draft_tokens == []


def test_result_timeout_raises():
    request = GenerationRequest(prompt_token_ids=[12, 23, 34],
                                sampling_params=SamplingParams(max_tokens=4))
    result = GenerationResult(request)

    # Queue stays empty (no worker pushing responses) -> must time out fast, not block indefinitely.
    start = time.monotonic()
    with pytest.raises(TimeoutError):
        result.result(timeout=0.1)
    elapsed = time.monotonic() - start
    assert elapsed < 2.0, f"result() did not honor timeout (took {elapsed:.2f}s)"
    assert not result._done


def test_result_timeout_budget_across_steps():
    request = GenerationRequest(prompt_token_ids=[12, 23, 34],
                                sampling_params=SamplingParams(max_tokens=4))
    result = GenerationResult(request)

    # A single non-final response is available, then the queue goes empty and the request never
    # completes.
    result.queue.put(create_rsp(33, finished=False))

    start = time.monotonic()
    with pytest.raises(TimeoutError):
        result.result(timeout=0.1)
    elapsed = time.monotonic() - start
    assert elapsed < 2.0, f"result() did not honor timeout (took {elapsed:.2f}s)"
    assert not result._done


def test_result_zero_timeout_completes_with_queued_responses():
    request = GenerationRequest(prompt_token_ids=[12, 23, 34],
                                sampling_params=SamplingParams(max_tokens=4))
    result = GenerationResult(request)

    result.queue.put(create_rsp(33, finished=False))
    result.queue.put(create_rsp(44, finished=True))

    assert result.result(timeout=0) is result
    assert result._done
    assert len(result.outputs[0].token_ids) == 2


def test_sync_queue_zero_timeout_checks_for_queued_item():
    queue = AsyncQueue()
    queue.put("ready")

    with pytest.warns(UserWarning):
        assert queue.sync_q.get(timeout=0) == "ready"
    with pytest.warns(UserWarning), pytest.raises(Empty):
        queue.sync_q.get(timeout=0)


def test_result_completes_within_timeout():
    request = GenerationRequest(prompt_token_ids=[12, 23, 34],
                                sampling_params=SamplingParams(max_tokens=4))
    result = GenerationResult(request)

    result.queue.put(create_rsp(33, finished=False))
    result.queue.put(create_rsp(44, finished=True))

    ret = result.result(timeout=30.0)
    assert ret is result
    assert result._done
    assert len(result.outputs[0].token_ids) == 2


def test_DetokenizedGenerationResultBase():
    sampling_params = SamplingParams(max_tokens=4)
    model_path = llm_models_root() / "Qwen3/Qwen3-0.6B"
    tokenizer = TransformersTokenizer.from_pretrained(model_path)
    result = DetokenizedGenerationResultBase(
        id=2,
        sampling_params=sampling_params,
        tokenizer=tokenizer,
    )
    result._handle_response(create_rsp(20, finished=False))
    result._handle_response(create_rsp(30, finished=False))
    result._handle_response(create_rsp(40, finished=True))
    print(result.outputs[0])
    assert len(result.outputs[0].token_ids) == 3
    assert result._done


def test_abort_on_GenerationResultBase():
    """abort() and aborted() are available on GenerationResultBase."""
    sampling_params = SamplingParams(max_tokens=4)
    result = GenerationResultBase(id=1, sampling_params=sampling_params)
    assert not result.aborted()
    result.abort()
    assert result.aborted()


def test_abort_on_DetokenizedGenerationResultBase():
    """DetokenizedGenerationResultBase inherits abort() so postprocess workers can call it without AttributeError (NVBug 5955173)."""
    sampling_params = SamplingParams(max_tokens=4)
    result = DetokenizedGenerationResultBase(id=1,
                                             sampling_params=sampling_params)
    assert not result.aborted()
    result._handle_response(create_rsp(10, finished=False))
    assert not result._done

    result.abort()
    assert result.aborted()


def test_PostprocWorker_Output_should_abort():
    """PostprocWorker.Output carries should_abort flag for worker-to-main-thread abort signal propagation."""
    out_default = PostprocWorker.Output(client_id=0, res=None, is_final=False)
    assert out_default.should_abort is False

    out_abort = PostprocWorker.Output(client_id=0,
                                      res=None,
                                      is_final=False,
                                      should_abort=True)
    assert out_abort.should_abort is True


def test_handle_response_propagates_should_abort():
    """When a PostprocWorker.Output has should_abort=True, _handle_response on the main-thread GenerationResult calls abort() (NVBug 5955173)."""
    sampling_params = SamplingParams(max_tokens=4)
    result = GenerationResultBase(id=1, sampling_params=sampling_params)
    assert not result.aborted()

    output = PostprocWorker.Output(client_id=1,
                                   res="mock_sse_data",
                                   is_final=False,
                                   should_abort=True)
    result._handle_response(output)
    assert result.aborted()
    assert result._outputs[0]._postprocess_result == "mock_sse_data"
    assert result._outputs[0].postprocess_result == "mock_sse_data"


def test_PostprocWorker_Output_tracing_fields():
    """PostprocWorker.Output carries tracing fields for postprocess workers.

    finish_reason and num_generated_tokens are used for tracing on the
    num_postprocess_workers > 0 path. Both fields are optional and default to
    None when not populated by the worker.
    """
    out = PostprocWorker.Output(client_id=0, res=None, is_final=False)
    assert out.finish_reason is None
    assert out.num_generated_tokens is None


def test_handle_response_postproc_nonstreaming_propagates_metadata():
    """Non-streaming postproc responses propagate finish_reason and token_ids.

    On the non-streaming path (res is not CompletionOutput), finish_reason and
    token_ids are set on _outputs[0] from the PostprocWorker.Output fields.
    """
    sampling_params = SamplingParams(max_tokens=10)
    result = GenerationResultBase(id=1, sampling_params=sampling_params)

    output = PostprocWorker.Output(
        client_id=1,
        res="mock_sse_data",  # non-streaming: res is not a CompletionOutput
        is_final=True,
        finish_reason="stop",
        num_generated_tokens=5,
    )
    result._handle_response(output)

    assert result._done
    assert result._outputs[0].finish_reason == "stop"
    assert len(result._outputs[0].token_ids) == 5


def test_handle_response_postproc_adds_prompt_tokens():
    """Main-thread result fills PROMPT_TOKENS for postproc worker responses.

    With num_postprocess_workers > 0 the worker's record has no prompt, so
    the main-thread result fills PROMPT_TOKENS in alongside the worker's
    cached-token count. Without it trtllm_prompt_tokens_total stays empty and
    the Prometheus prefix hit rate has no denominator.
    """
    sampling_params = SamplingParams(max_tokens=10)
    request = GenerationRequest(list(range(300)), sampling_params).set_id(1)
    result = GenerationResult(request)

    result._handle_response(
        PostprocWorker.Output(client_id=1,
                              res="mock_sse_data",
                              is_final=False,
                              metrics={MetricNames.TTFT: 0.5}))
    assert MetricNames.PROMPT_TOKENS not in result.metrics_dict

    result._handle_response(
        PostprocWorker.Output(
            client_id=1,
            res="mock_sse_data",
            is_final=True,
            metrics={MetricNames.PROMPT_CACHE_CACHED_TOKENS: 256},
            finish_reason="length",
            num_generated_tokens=1))
    assert result.metrics_dict[MetricNames.PROMPT_TOKENS] == 300
    assert result.metrics_dict[MetricNames.PROMPT_CACHE_CACHED_TOKENS] == 256


def _ZeroMqQueue_sync_sync_task(addr: str):
    print(f"Setup receiver: {addr}")
    pull_pipe = ZeroMqQueue(address=addr, is_server=False, is_async=True)
    print(f"after setup receiver")

    total = 0

    async def task():
        print(f"running task")
        for i in range(10):
            print(f"waiting for msg")
            msg = await pull_pipe.get_async()
            print(f"received: {msg}")
            nonlocal total
            total += msg

    print(f"to run task")
    asyncio.run(task())

    return total


def test_ZeroMqQueue_sync_async():
    # sync send, async recv
    push_pipe = ZeroMqQueue(is_async=False, is_server=True)

    pool = ProcessPoolExecutor(max_workers=1)
    res = pool.submit(_ZeroMqQueue_sync_sync_task, push_pipe.address)

    for i in range(10):
        print(f"put: {i}")
        push_pipe.put(i)

    assert res.result() == 45
    pool.shutdown()
    push_pipe.close()


def _ZeroMqQueue_serialization_complicated_dataclass(addr: str,
                                                     iterations: int):
    pull_pipe = ZeroMqQueue(address=addr, is_server=False, is_async=True)

    total = 0

    async def task():
        print(f"running task")
        for i in range(iterations):
            print(f"waiting for msg")
            msg = await pull_pipe.get_async()
            # print(f"received: {msg}")
            nonlocal total
            try:
                total += msg.prompt_token_ids[0]
            except Exception as e:
                print(f"error: {e}")

    print(f"to run task")
    asyncio.run(task())

    return total


def test_ZeroMqQueue_serialization_complicated_dataclass():
    # sync send message, async recv message
    push_pipe = ZeroMqQueue(is_async=False, is_server=True)
    iterations = 2

    pool = ProcessPoolExecutor(max_workers=1)
    res = pool.submit(_ZeroMqQueue_serialization_complicated_dataclass,
                      push_pipe.address, iterations)

    TokenRangeRetentionConfig = tllm.KvCacheRetentionConfig.TokenRangeRetentionConfig
    kvcache_config = tllm.KvCacheRetentionConfig(
        [TokenRangeRetentionConfig(0, 2, 30, datetime.timedelta(seconds=30))],
        80, None, tllm.KvCacheTransferMode.DRAM, "test_dir")

    sampling_params = SamplingParams(max_tokens=4,
                                     embedding_bias=((42, -2.0), (123, -1.0)))

    for i in range(iterations):
        request = GenerationRequest(prompt_token_ids=[i],
                                    sampling_params=sampling_params,
                                    kv_cache_retention_config=kvcache_config)
        # print(f"put with msg: {request}")
        push_pipe.put(request)

    print(res.result())
    assert res.result() == iterations * (iterations - 1) / 2
    pool.shutdown()
    push_pipe.close()


Input = PostprocWorker.Input
Output = PostprocWorker.Output


def ResponsePostprocessWorker_record_creator(input: Input, tokenizer):
    assert input.sampling_params is not None
    return DetokenizedGenerationResultBase(
        id=input.rsp.client_id,
        sampling_params=input.sampling_params,
        tokenizer=tokenizer)


def ResponsePostprocessWorker_worker_task(pull_pipe_addr, push_pipe_addr,
                                          tokenizer_dir):
    worker = PostprocWorker(
        pull_pipe_addr=pull_pipe_addr,
        push_pipe_addrs=[push_pipe_addr],
        tokenizer_dir=tokenizer_dir,
        record_creator=ResponsePostprocessWorker_record_creator)
    worker.start()


def test_ResponsePostprocessWorker():

    input_pipe = ZeroMqQueue(is_server=True)
    out_pipe = ZeroMqQueue(is_server=True, socket_type=zmq.PULL)

    pool = ProcessPoolExecutor(max_workers=1)
    print("submit task")
    fut = pool.submit(ResponsePostprocessWorker_worker_task, input_pipe.address,
                      out_pipe.address,
                      str(llm_models_root() / "Qwen3/Qwen3-0.6B"))

    inputs = [
        Input(rsp=create_rsp(123),
              sampling_params=SamplingParams(max_tokens=4),
              streaming=False) for i in range(11)
    ]
    inputs.append(
        Input(rsp=create_rsp(123, finished=True),
              sampling_params=SamplingParams(max_tokens=4),
              streaming=True))

    def unbatch():

        for inp in inputs:
            print("put rsp")
            input_pipe.put(inp)

        for i in range(len(inputs)):
            out = out_pipe.get()
            print("output", out)

    def batch():

        input_pipe.put(inputs)
        outs = out_pipe.get()
        print(f"outputs: {outs}")

    unbatch()
    batch()

    input_pipe.put(None)  # tell worker to shutdown
    fut.result()

    pool.shutdown()
    input_pipe.close()
    out_pipe.close()


def test_get_params_for_first_rsp_returns_disaggregated_params_once():
    """Verify _get_params_for_first_rsp extracts disaggregated_params from the GenerationResult on the first call and returns None after.

    Regression test for https://nvbugs/5991957.
    """
    from types import SimpleNamespace

    from tensorrt_llm.executor.base_worker import _get_params_for_first_rsp

    disagg_params = DisaggregatedParams(
        request_type="generation_only",
        first_gen_tokens=[7],
        ctx_request_id=12345,
    )
    request = GenerationRequest(
        prompt_token_ids=[1, 2, 3],
        sampling_params=SamplingParams(max_tokens=4),
        disaggregated_params=disagg_params,
    )
    request.set_id(42)
    result = GenerationResult(request, disaggregated_params=disagg_params)

    worker = SimpleNamespace(_results={42: result})

    # First call: should return all three params
    sp, pp, dp = _get_params_for_first_rsp(worker, 42)
    assert sp is not None
    assert pp is None  # no postproc_params on this request
    assert dp is not None
    assert dp.request_type == "generation_only"
    assert dp.first_gen_tokens == [7]
    assert dp.ctx_request_id == 12345
    assert result._params_transmitted is True

    # Second call: _params_transmitted is True, all should be None
    sp2, pp2, dp2 = _get_params_for_first_rsp(worker, 42)
    assert sp2 is None
    assert pp2 is None
    assert dp2 is None


def test_PostprocWorker_disaggregated_params():
    """GEN-side: disaggregated_params on the record persists across responses.

    The seeded disaggregated_params must survive multiple responses (streaming
    pattern).

    Regression test for https://nvbugs/5991957: PostprocWorker record was
    created without disaggregated_params, causing /v1/chat/completions to
    return 400 in disaggregated serving with num_postprocess_workers > 0.
    """
    input_pipe = ZeroMqQueue(is_server=True)
    out_pipe = ZeroMqQueue(is_server=True, socket_type=zmq.PULL)

    pool = ProcessPoolExecutor(max_workers=1)
    fut = pool.submit(ResponsePostprocessWorker_worker_task, input_pipe.address,
                      out_pipe.address,
                      str(llm_models_root() / "Qwen3/Qwen3-0.6B"))

    disagg_params = DisaggregatedParams(
        request_type="generation_only",
        first_gen_tokens=[7],
        ctx_request_id=12345,
    )

    # First response carries disaggregated_params (transmitted once)
    input_pipe.put(
        Input(rsp=create_rsp(42),
              sampling_params=SamplingParams(max_tokens=4),
              disaggregated_params=disagg_params,
              streaming=True))

    # Subsequent streaming response — no disaggregated_params in Input,
    # but the record should still have it from the first response
    input_pipe.put(
        Input(rsp=create_rsp(43, finished=True),
              sampling_params=None,
              disaggregated_params=None,
              streaming=None))

    for _ in range(2):
        out = out_pipe.get()
        assert isinstance(out, list)
        assert len(out) == 1
        output = out[0]
        assert isinstance(output, Output)
        assert output.disaggregated_params is not None, \
            "disaggregated_params was not propagated through PostprocWorker"
        assert output.disaggregated_params.request_type == "generation_only"
        assert output.disaggregated_params.first_gen_tokens == [7]
        assert output.disaggregated_params.ctx_request_id == 12345

    input_pipe.put(None)
    fut.result()
    pool.shutdown()
    input_pipe.close()
    out_pipe.close()


if __name__ == '__main__':
    test_FusedIpcQueue()


def _executor_with_error_queue():
    # Bare proxy: _handle_background_error is GenerationExecutor's own.
    executor = GenerationExecutorProxy.__new__(GenerationExecutorProxy)
    executor._error_queue = Queue()
    executor._set_fatal_error = Mock()
    executor.shutdown = Mock()
    return executor


def test_handle_background_error_without_pending_error_is_noop():
    executor = _executor_with_error_queue()
    executor._handle_background_error()
    executor._set_fatal_error.assert_not_called()
    executor.shutdown.assert_not_called()


def test_handle_background_error_raises_pending_request_error():
    executor = _executor_with_error_queue()
    executor._error_queue.put("bad request")
    with pytest.raises(RequestError, match="bad request"):
        executor._handle_background_error()
    executor._set_fatal_error.assert_not_called()
    executor.shutdown.assert_not_called()
    assert executor._error_queue.empty()


def test_handle_background_error_raises_pending_fatal_error():
    executor = _executor_with_error_queue()
    cause = RuntimeError("worker died")
    executor._error_queue.put(cause)
    with pytest.raises(RuntimeError, match="worker died"):
        executor._handle_background_error()
    executor._set_fatal_error.assert_called_once_with(cause)
    executor.shutdown.assert_called_once()


def test_nvtx_range_debug_disabled_is_noop(monkeypatch):
    monkeypatch.delenv("TLLM_LLMAPI_ENABLE_NVTX", raising=False)
    monkeypatch.delenv("TLLM_NVTX_DEBUG", raising=False)

    def func():
        return 42

    assert nvtx_range_debug("test")(func) is func
    with nvtx_range_debug("test"):
        pass

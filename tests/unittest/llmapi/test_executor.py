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
from tensorrt_llm.llmapi.llm import BaseLLM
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

    import numpy as np

    from tensorrt_llm.executor.base_worker import _get_params_for_first_rsp
    from tensorrt_llm.inputs.multimodal import MultimodalInputLayout
    from tensorrt_llm.llmapi.llm import BaseLLM, PreprocessedInputs

    # The marker at position zero is literal text. The first image spans two runs.
    ids = [7, 7, 20, 7, 24, 7]
    mm_input = MultimodalInput([[0] * 8, [1] * 8], [1, 5], [2, 1],
                               multimodal_item_run_cu_offsets=[0, 2, 3],
                               multimodal_run_positions=[1, 3, 5],
                               multimodal_run_lengths=[1, 1, 1])
    media = MultimodalParams(mm_input, {"special_token_offsets": [1]})
    request = GenerationRequest(prompt_token_ids=ids,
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
    mm_input.multimodal_run_positions[0] = 0
    mm_input.multimodal_hashes[0][0] = -1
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
    assert params.multimodal_input_layout is not None
    assert params.multimodal_input_layout.multimodal_embedding_lengths == [1, 1]
    assert params.multimodal_input_layout.special_token_offsets == [1]
    for specials in ([0, 3], [3, 0], [0, 3, 0]):
        # Each item has one framing token and one embedding. The offsets are a
        # set, so their order and repeats do not matter.
        framed = GenerationRequest(
            prompt_token_ids=[7, 20, 7, 24, 7],
            sampling_params=SamplingParams(max_tokens=1),
            multimodal_params=MultimodalParams(
                MultimodalInput([[0] * 8, [1] * 8], [1, 3], [2, 2],
                                multimodal_item_run_cu_offsets=[0, 1, 2],
                                multimodal_run_positions=[1, 3],
                                multimodal_run_lengths=[2, 2]),
                {"special_token_offsets": specials}))
        framed.set_id(43)
        layout = GenerationResult(
            framed, disaggregated_params=original
        )._disaggregated_params.multimodal_input_layout
        assert layout.multimodal_embedding_lengths == [1, 1]
    handoff = replace(params, request_type="generation_only")
    local = replace(mm_input,
                    multimodal_hashes=[[0] * 8, [1] * 8],
                    multimodal_run_positions=[1, 3, 5])
    llm.input_processor = Mock(spec=[],
                               return_value=(ids, {
                                   "multimodal_input": local
                               }))
    for inputs, text in ((ids, None), ({
            "prompt_token_ids": np.array(ids)
    }, None), ({
            "prompt": "<image>",
            "multi_modal_data": {
                "image": ["image.png"]
            }
    }, "<image>")):
        _, prompt, restored, _ = llm._preprocess(inputs, sampling_params,
                                                 handoff)
        # The context hashes apply to the matching prompt and item runs.
        assert prompt == text
        assert restored is not None and restored.multimodal_input is not None
        assert restored.multimodal_input.multimodal_hashes == [[0] * 8, [1] * 8]
        assert restored.multimodal_input.multimodal_run_positions == [1, 3, 5]

    # A built-in list of ints skips the checked copy, which would cost
    # milliseconds on a long prompt.
    with patch.object(BaseLLM, "_normalize_token_ids") as checked_copy:
        _, _, restored, _ = llm._preprocess(ids, sampling_params, handoff)
    assert restored is not None and not checked_copy.called

    class Agreeable(list):

        def __ne__(self, other):
            return False

    # A list subclass cannot make a different prompt match the layout.
    different = Agreeable([9] * len(ids))
    tokens, _, restored, _ = llm._preprocess(different, sampling_params,
                                             handoff)
    assert list(tokens) == list(different)
    assert restored is None or restored.multimodal_input is None
    # Decode must also check the IDs it derives from text alone.
    llm.input_processor = Mock(spec=[], return_value=([7], None))
    with_mrope = replace(
        handoff,
        mrope_position_ids_handle={"tensor_size": [3, 1, len(ids)]},
        mrope_position_deltas_handle={"tensor_size": [1, 1]})
    for prompt in ("text", PreprocessedInputs([7])):
        tokens, _, restored, _ = llm._preprocess(prompt, sampling_params,
                                                 with_mrope)
        assert tokens == [7] and restored is None
    tokens, _, restored, _ = llm._preprocess([7], sampling_params, with_mrope)
    assert tokens == [7] and restored is not None
    assert restored.multimodal_input is None
    assert restored.multimodal_data == {
        "mrope_config": {
            "mrope_position_ids": with_mrope.mrope_position_ids_handle,
            "mrope_position_deltas": with_mrope.mrope_position_deltas_handle
        }
    }
    # A context identity without runs is bound too; the KV key reads each
    # item as one span.
    span_ids = [7, 20, 20, 7, 24]
    span_only = MultimodalInputLayout(span_ids, [2, 1], [1, 4], [2, 1])
    span_handoff = replace(handoff,
                           multimodal_positions=[1, 4],
                           multimodal_input_layout=span_only)
    _, _, restored, _ = llm._preprocess(span_ids, sampling_params, span_handoff)
    assert restored is not None and restored.multimodal_input is not None
    assert restored.multimodal_input.multimodal_hashes == [[0] * 8, [1] * 8]
    assert restored.multimodal_input.multimodal_positions == [1, 4]
    assert restored.multimodal_input.multimodal_lengths == [2, 1]
    assert restored.multimodal_input.multimodal_run_positions is None
    llm.args.kv_cache_config.enable_block_reuse = False
    tokens, _, restored, _ = llm._preprocess([9], sampling_params, handoff)
    assert tokens == [9] and restored is None
    _, _, restored, _ = llm._preprocess(ids, sampling_params, handoff)
    assert restored is None
    # A span past the prompt is rejected without runs and without reuse too.
    _, _, restored, _ = llm._preprocess(span_ids, sampling_params, span_handoff)
    assert restored is None
    overrun = replace(span_only, multimodal_positions=[1, 5])
    with pytest.raises(ValueError, match="within the prompt"):
        llm._preprocess(span_ids, sampling_params,
                        replace(span_handoff, multimodal_input_layout=overrun))


@pytest.mark.parametrize("prompt", [{
    "prompt": "<image>",
    "prompt_token_ids": None
}, {
    "prompt_token_ids": [7]
}])
def test_decode_checks_expanded_prompt_against_context_mrope(prompt):
    from tensorrt_llm.llmapi.llm import BaseLLM

    llm = object.__new__(BaseLLM)
    llm.shutdown = Mock()
    llm.args = SimpleNamespace(disable_mm_encoder=False)
    llm._is_encoder_decoder_model = Mock(return_value=False)
    ids = [7, 7, 7]
    position_ids = {"tensor_size": [3, 1, len(ids)]}
    deltas = {"tensor_size": [1, 1]}
    context_mrope = {
        "mrope_position_ids": position_ids,
        "mrope_position_deltas": deltas
    }
    handoff = DisaggregatedParams(request_type="generation_only",
                                  mrope_position_ids_handle=position_ids,
                                  mrope_position_deltas_handle=deltas)
    raw = {**prompt, "multi_modal_data": {"image": ["image.png"]}}
    llm.input_processor = Mock(return_value=(ids, {
        "multimodal_data": {
            "image": {
                "pixels": [1]
            }
        }
    }))
    with patch("tensorrt_llm.llmapi.llm.create_input_processor_with_hash",
               return_value=llm.input_processor):
        tokens, _, media, _ = llm._preprocess(raw, SamplingParams(), handoff)
        assert tokens == ids
        assert media is not None and media.multimodal_data == {
            "mrope_config": context_mrope
        }
        llm.input_processor.assert_called_once()
        # A processor that returns no identity can still serve the request.
        llm.input_processor.reset_mock()
        tokens, _, media, _ = llm._preprocess({
            **raw, "prompt_token_ids": ids
        }, SamplingParams(), handoff)
        assert tokens == ids
        llm.input_processor.assert_called_once()
        assert media is not None and media.multimodal_input is None
        assert media.multimodal_data is not None
        assert media.multimodal_data["mrope_config"] == context_mrope
        assert llm._preprocess(ids, SamplingParams(), handoff)[0] == ids
        with pytest.raises(ValueError, match="mRoPE.*prompt"):
            llm._preprocess(ids[:-1], SamplingParams(), handoff)
        position_ids["tensor_size"] = [3, 1, len(ids) + 1]
        with pytest.raises(ValueError, match="mRoPE.*prompt"):
            llm._preprocess(raw, SamplingParams(), handoff)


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


@pytest.mark.parametrize("entry", ["direct", "prepared", "with_handoff"])
@pytest.mark.parametrize("fields,supply,outcome", [
    ("mrope", "ids_and_embeddings", "local"),
    ("mrope", "tuple_ids", "local"),
    ("mrope", "text_and_embeddings", "local"),
    ("layout", "qwen", "local"),
    ("layout", "llava", "local"),
    ("spans", "llava", "local"),
    ("spans", "llava_expanded", "Attached embeddings"),
    ("full", "qwen", "context"),
    ("hashes_spans", "qwen", "context"),
    ("mrope", "ids", "tokens"),
    ("mrope", "empty_data", "tokens"),
    ("mrope", "text_ids_empty_data", "tokens"),
    ("mrope", "text_ids_empty_list", "tokens"),
    ("full", "empty_embeddings",
     "At least one multimodal embedding is required"),
    ("stale_layout", "empty_data", "tokens"),
    ("encoder", "ids", "Generation-only"),
    ("shifted_layout", "qwen", "local"),
    ("shifted_spans", "qwen", "local"),
    ("split_runs", "qwen", "local"),
    ("split_runs", "ids", "tokens"),
    ("wrong_type", "qwen", "local"),
    ("overlap", "ids", "tokens"),
    ("stale_layout", "qwen", "local"),
    ("full", "stale_ids", "context"),
    ("no_delta", "ids", "mRoPE position IDs require position deltas"),
    ("float_span", "ids", "tokens"),
    ("float_hash", "ids", "tokens"),
    ("short_hash", "ids", "tokens"),
    ("large_hash", "ids", "tokens"),
    ("extra_hash", "ids", "tokens"),
])
def test_decode_multimodal_handoff(entry: str, fields: str, supply: str,
                                   outcome: str) -> None:
    from dataclasses import replace

    import torch
    from _torch.multimodal.test_external_embedding import (
        _make_llava_next_processor, _make_qwen3_vl_config,
        _make_qwen3_vl_processor, _PromptTokenizer, _qwen_items)

    from tensorrt_llm._torch.shared_tensor import SharedTensorContainer
    from tensorrt_llm.inputs.multimodal import MultimodalInputLayout
    from tensorrt_llm.llmapi.llm import RequestOutput

    config = _make_qwen3_vl_config(hidden_size=4)
    llava = supply in ("llava", "llava_expanded")
    processor = (_make_llava_next_processor(8, config.image_token_id)
                 if llava else _make_qwen3_vl_processor(
                     config, _PromptTokenizer(config)))
    llm = _decode_llm()
    llm.input_processor = processor
    # A single slot lets the processor recover the prompt from IDs alone.
    slots = 1 if supply == "ids_and_embeddings" else 3
    ids = [
        5, config.vision_start_token_id, *([config.image_token_id] * slots),
        config.vision_end_token_id, 5
    ]
    layout = MultimodalInputLayout(ids, [slots], [2], [slots], [0, 1], [2],
                                   [slots])
    if fields == "stale_layout":
        layout = replace(layout, prompt_token_ids=[6, *ids[1:]])
    elif fields == "shifted_layout":
        layout = MultimodalInputLayout(ids, [3], [3], [3])
    elif fields == "split_runs":
        layout = MultimodalInputLayout(ids, [3], [2], [3], [0, 2], [2, 5],
                                       [1, 2])
    elif fields == "wrong_type":
        layout = replace(layout, item_types=[1])
    handoff = DisaggregatedParams(request_type="generation_only")
    if fields in ("layout", "full", "stale_layout", "shifted_layout",
                  "split_runs", "wrong_type", "float_hash", "short_hash",
                  "large_hash", "extra_hash"):
        handoff.multimodal_input_layout = layout
    if fields in ("spans", "hashes_spans", "shifted_spans"):
        handoff.multimodal_positions = [3] if fields == "shifted_spans" else [2]
        handoff.multimodal_lengths = [3]
    if fields == "overlap":
        handoff.multimodal_positions = [2, 3]
        handoff.multimodal_lengths = [2, 1]
        handoff.multimodal_hashes = [[9] * 8, [8] * 8]
    elif fields == "float_span":
        handoff.multimodal_positions = [2.5]
        handoff.multimodal_lengths = [3]
        handoff.multimodal_hashes = [[9] * 8]
    elif fields == "float_hash":
        handoff.multimodal_hashes = [[0] * 7 + [1.5]]
    elif fields == "short_hash":
        handoff.multimodal_hashes = [[0] * 7]
    elif fields == "large_hash":
        handoff.multimodal_hashes = [[0] * 7 + [1 << 40]]
    elif fields == "extra_hash":
        handoff.multimodal_hashes = [[9] * 8, [8] * 8]
    elif fields not in ("layout", "spans", "mrope", "encoder", "no_delta"):
        handoff.multimodal_hashes = [[9] * 8]

    def handle(*shape: int) -> dict:
        return SharedTensorContainer.from_tensor(
            torch.zeros(shape)).dump_to_dict()

    def submit(inputs: dict) -> None:
        prepared = inputs
        if entry != "direct":
            params = handoff if entry == "with_handoff" else None
            prepared = llm.preprocess(inputs, disaggregated_params=params)
        with patch.object(RequestOutput, "_from_generation_result") as output:
            llm.generate_async(prepared, disaggregated_params=handoff)
        if entry == "direct":
            assert output.call_args.args[1] == inputs.get("prompt")

    if fields == "encoder" and entry == "prepared":
        # Only the unprepared paths consume the encoder handoff.
        outcome = "tokens"
    hashes = []
    keyed = outcome in ("local", "context")
    for value in ((1., 2.) if keyed else (1., )):
        inputs: dict = {"prompt_token_ids": ids}
        if fields == "encoder":
            handoff = replace(handoff,
                              multimodal_embedding_handles=[handle(3, 8)])
        elif fields == "no_delta":
            handoff.mrope_position_ids_handle = handle(3, 1, len(ids))
        elif fields in ("mrope", "layout", "shifted_spans") and not llava:
            handoff.mrope_position_ids_handle = handle(3, 1, len(ids))
            handoff.mrope_position_deltas_handle = handle(1, 1)
        embedding = torch.full((slots, 8), value)
        if llava:
            if supply == "llava":
                inputs["prompt_token_ids"] = ids[:3] + ids[-2:]
            inputs["multi_modal_embeddings"] = {"image": [embedding]}
        elif supply in ("qwen", "stale_ids", "tuple_ids", "ids_and_embeddings",
                        "text_and_embeddings"):
            if supply != "ids_and_embeddings":
                inputs[
                    "prompt"] = "A<|vision_start|><|image_pad|><|vision_end|>B"
            if supply == "stale_ids":
                inputs["prompt_token_ids"] = [6, *ids[1:]]
            elif supply == "tuple_ids":
                inputs["prompt_token_ids"] = tuple(ids)
            elif supply == "text_and_embeddings":
                inputs.pop("prompt_token_ids")
            inputs["multi_modal_embeddings"] = {
                "image": _qwen_items(config, embedding)
            }
        elif supply in ("empty_data", "text_ids_empty_data",
                        "text_ids_empty_list"):
            inputs["multi_modal_data"] = {
                "image": []
            } if supply == "text_ids_empty_list" else {}
            if supply != "empty_data":
                inputs[
                    "prompt"] = "A<|vision_start|><|image_pad|><|vision_end|>B"
                inputs["prompt_token_ids"] = tuple(ids)
        elif supply == "empty_embeddings":
            inputs["multi_modal_embeddings"] = {"image": []}

        if outcome not in ("local", "context", "tokens"):
            with patch.object(SharedTensorContainer, "release_dict",
                              wraps=SharedTensorContainer.release_dict) as release, \
                    pytest.raises(ValueError, match=outcome):
                submit(inputs)
            llm._executor.generate_async.assert_not_called()
            if fields == "encoder":
                assert handoff.multimodal_embedding_handles is not None
                release.assert_called_once_with(
                    handoff.multimodal_embedding_handles[0])
            elif fields == "no_delta":
                release.assert_called_once_with(
                    handoff.mrope_position_ids_handle)
            return
        expected = None
        if keyed:
            _, processed = processor.attach_multimodal_embeddings(
                inputs, inputs["multi_modal_embeddings"], SamplingParams())
            assert processed is not None
            expected = processed["multimodal_input"]
            assert expected is not None
            # Matching hashes isolate the checks on the prompt and item runs.
            if handoff.multimodal_hashes:
                handoff.multimodal_hashes = expected.multimodal_hashes
        if supply in ("text_ids_empty_data", "text_ids_empty_list"):
            if entry == "prepared":
                # Without a handoff the processor tokenizes the text.
                with patch.object(processor, "call_with_text_prompt",
                                  return_value=(ids[:3] + ids[-2:], None)), \
                        pytest.raises(ValueError, match="mRoPE.*length 5"):
                    submit(inputs)
                llm._executor.generate_async.assert_not_called()
                return
            with patch.object(processor, "call_with_text_prompt") as process:
                submit(inputs)
                process.assert_not_called()
        else:
            submit(inputs)
        call = llm._executor.generate_async.call_args
        assert call.args[0] == ids
        media = call.kwargs["multimodal_params"]
        if fields == "encoder":
            assert handoff.multimodal_embedding_handles is not None
            SharedTensorContainer.release_dict(
                handoff.multimodal_embedding_handles[0])
        if media is None:
            assert outcome == "tokens" and handoff.mrope_position_ids_handle is None
            return
        if handoff.mrope_position_ids_handle is not None:
            assert media.multimodal_data["mrope_config"] == {
                "mrope_position_ids": handoff.mrope_position_ids_handle,
                "mrope_position_deltas": handoff.mrope_position_deltas_handle
            }
        media.to_tensor("multimodal_data")
        data = media.multimodal_data
        if outcome == "tokens":
            assert media.multimodal_input is None
            return
        assert media.multimodal_input is not None
        hashes.append(media.multimodal_input.multimodal_hashes)
        if outcome == "context":
            assert media.multimodal_input.multimodal_hashes == handoff.multimodal_hashes
            assert media.multimodal_input.multimodal_run_positions == [2]
            assert media.multimodal_input.multimodal_run_lengths == [3]
            assert "multimodal_embedding" not in data
        else:
            assert media.multimodal_input == expected
            actual = data["multimodal_embedding"]
            torch.testing.assert_close(actual if llava else actual[0],
                                       embedding)
    assert hashes[0] != hashes[1]


@pytest.mark.parametrize("reason", [
    "disabled", "uuid", "wrapped_image", "empty_video", "order", "unused",
    "unplaced", "hash", "stale", "invalid_media", "stale_uuid", "plain_error",
    "no_layout", "mrope_length", "missing_modality", "invalid_url",
    "oversized_uuid"
])
def test_decode_checks_layout_without_local_hashes(reason: str) -> None:
    import torch
    from inputs.test_multimodal import _KwargsHashFakeProcessor

    from tensorrt_llm.inputs.multimodal import MultimodalInputLayout
    from tensorrt_llm.inputs.multimodal_data import ImageData

    llm = _decode_llm()
    processor = _KwargsHashFakeProcessor()
    llm.input_processor = processor
    ids = [10, 101, 102, 103, 20]
    # Only the context can split the three adjacent slots between two images.
    lengths = [1, 2] if reason == "unplaced" else [3]
    positions = [1, 2] if reason == "unplaced" else [1]
    layout = MultimodalInputLayout(ids, lengths, positions, lengths)
    handoff = DisaggregatedParams(request_type="generation_only",
                                  multimodal_input_layout=layout,
                                  multimodal_hashes=[[n] * 8
                                                     for n in positions])
    inputs: dict = {
        "prompt": "<image>" * len(lengths),
        "multi_modal_data": {
            "image": [torch.ones(n, 1, 3) for n in lengths]
        }
    }
    if reason == "disabled":
        processor.multimodal_hashing_supported = False
    elif reason in ("hash", "stale"):
        processor.multimodal_hashing_supported = True
        processor.get_mm_item_hash_inputs = Mock(
            side_effect=TypeError("invalid item settings"))
    elif reason == "missing_modality":
        inputs["mm_item_order"] = [{"index": 0}]
    elif reason == "invalid_url":
        inputs["multi_modal_data"]["image"] = ["https:///image.png"]
    elif reason == "oversized_uuid":
        processor.multimodal_hashing_supported = True
        inputs["multi_modal_uuids"] = {"image": [1 << 2048]}
    elif reason in ("uuid", "wrapped_image", "stale_uuid", "no_layout"):
        inputs["multi_modal_uuids"] = {"image": ["one", "two"]}
        if reason == "wrapped_image":
            images = inputs["multi_modal_data"]["image"]
            images[0] = ImageData(images[0], "ab" * 32)
    elif reason == "mrope_length":
        handoff.multimodal_hashes = None
    elif reason == "empty_video":
        inputs["prompt_token_ids"] = ids
        inputs["multi_modal_data"] = {"video": ()}
    elif reason == "order":
        inputs["mm_item_order"] = [{"modality": "image", "index": 1}]
    extra = None if reason == "unused" else {"multimodal_data": {"image": {}}}
    if reason == "plain_error":
        llm.input_processor = Mock(spec=[], side_effect=ValueError("bad input"))
        with pytest.raises(ValueError, match="bad input"):
            llm.preprocess(inputs, disaggregated_params=handoff)
        llm.input_processor.assert_called_once()
        return
    if reason in ("no_layout", "mrope_length"):
        inputs["prompt_token_ids"] = ids
        handoff.multimodal_input_layout = None
    if reason in ("stale", "no_layout", "mrope_length"):
        handoff.mrope_position_ids_handle = {"tensor_size": [3, 1, len(ids)]}
        handoff.mrope_position_deltas_handle = {"tensor_size": [1, 1]}
    processed = ids[:-1] if reason in ("stale", "stale_uuid",
                                       "mrope_length") else ids
    with patch.object(processor,
                      "call_with_text_prompt",
                      return_value=(processed, extra)) as process:
        if reason == "mrope_length":
            from tensorrt_llm.llmapi.llm import RequestOutput

            local = {
                "mrope_position_ids": {
                    "tensor_size": [3, 1, len(processed)]
                },
                "mrope_position_deltas": {
                    "tensor_size": [1, 1]
                }
            }
            process.side_effect = [(processed, {
                "multimodal_data": {
                    "image": {},
                    "mrope_config": local
                }
            }) for _ in range(3)]
            expected = llm.preprocess(inputs).multimodal_params
            assert expected is not None and expected.multimodal_input is not None
            with patch.object(RequestOutput, "_from_generation_result"):
                llm.generate_async(inputs, disaggregated_params=handoff)
                result = llm.preprocess(inputs, disaggregated_params=handoff)
                llm.generate_async(result, disaggregated_params=handoff)
            calls = llm._executor.generate_async.call_args_list
            assert len(calls) == 2
            for call in calls:
                assert call.args[0] == processed
                submitted = call.kwargs["multimodal_params"]
                assert submitted.multimodal_input == expected.multimodal_input
                assert submitted.multimodal_data["mrope_config"] == local
            return
        if reason == "invalid_media":
            process.side_effect = ValueError("invalid media")
            with pytest.raises(ValueError, match="invalid media"):
                llm.preprocess(inputs, disaggregated_params=handoff)
            process.assert_called_once()
            return
        if reason == "empty_video":
            process.side_effect = IndexError("empty video")
            with pytest.raises(IndexError, match="empty video"):
                llm.preprocess(inputs, disaggregated_params=handoff)
            process.assert_called_once()
            return
        if reason == "uuid":
            handoff.request_type = "context_only"
            with pytest.raises(ValueError, match="UUID list length"):
                llm.preprocess(inputs, disaggregated_params=handoff)
            handoff.request_type = "generation_only"
        result = llm.preprocess(inputs, disaggregated_params=handoff)
        if reason in ("uuid", "wrapped_image", "order", "stale_uuid",
                      "no_layout", "missing_modality", "invalid_url"):
            process.assert_not_called()
        else:
            process.assert_called_once()
    if reason in ("hash", "stale"):
        processor.get_mm_item_hash_inputs.assert_called_once()
    assert result.prompt_token_ids == (processed if reason == "stale" else ids)
    media = result.multimodal_params
    if reason == "stale":
        assert media is None or media.multimodal_input is None
        assert media is None or "mrope_config" not in media.multimodal_data
        return
    if reason == "no_layout":
        from tensorrt_llm.llmapi.llm import RequestOutput

        assert media is not None and media.multimodal_input is None
        with patch.object(RequestOutput, "_from_generation_result"):
            llm.generate_async(result, disaggregated_params=handoff)
        call = llm._executor.generate_async.call_args
        assert call.args[0] == ids
        submitted = call.kwargs["multimodal_params"]
        assert submitted.multimodal_data["mrope_config"] == {
            "mrope_position_ids": handoff.mrope_position_ids_handle,
            "mrope_position_deltas": handoff.mrope_position_deltas_handle
        }
        return
    assert media is not None and media.multimodal_input is not None
    assert media.multimodal_input.multimodal_hashes == handoff.multimodal_hashes
    assert media.multimodal_input.multimodal_positions == positions
    assert media.multimodal_input.multimodal_lengths == lengths


@pytest.mark.parametrize("reason", ["short_ids", "extra_image"])
def test_decode_submits_layout_after_invalid_item_metadata(reason: str) -> None:
    from _torch.modeling.test_nemotron_h_multimodal_preprocessing import \
        _make_fast_path_processor
    from PIL import Image

    from tensorrt_llm.inputs.multimodal import MultimodalInputLayout
    from tensorrt_llm.llmapi.llm import RequestOutput

    llm = _decode_llm()
    processor = _make_fast_path_processor()
    llm.input_processor = processor
    ids = [1, 500, processor.img_context_token_id, 501, 2]
    handoff = DisaggregatedParams(
        request_type="generation_only",
        multimodal_input_layout=MultimodalInputLayout(ids, [3], [1], [1]),
        multimodal_hashes=[[9] * 8],
        mrope_position_ids_handle={"tensor_size": [3, 1, len(ids)]},
        mrope_position_deltas_handle={"tensor_size": [1, 1]})
    inputs: dict = {
        "prompt": processor.img_context_token,
        "multi_modal_data": {
            "image": [Image.new("RGB", (32, 32))]
        }
    }
    if reason == "short_ids":
        inputs["prompt_token_ids"] = ids[:-1]
        inputs["multi_modal_uuids"] = {"image": ["one", "two"]}
    else:
        inputs["mm_item_order"] = [{
            "modality": "image",
            "index": i
        } for i in range(2)]
    with patch.object(RequestOutput, "_from_generation_result"):
        llm.generate_async(inputs, disaggregated_params=handoff)
    call = llm._executor.generate_async.call_args
    assert call.args[0] == ids
    media = call.kwargs["multimodal_params"]
    assert media.multimodal_input.multimodal_hashes == handoff.multimodal_hashes
    assert media.multimodal_data["mrope_config"][
        "mrope_position_ids"] == handoff.mrope_position_ids_handle


def test_decode_checks_adjacent_images_against_local_lengths():
    import torch
    from inputs.test_multimodal import _KwargsHashFakeProcessor

    from tensorrt_llm.inputs.multimodal import (MultimodalInputLayout,
                                                MultimodalItemMetadata)

    ids = [1, 101, 101, 101, 101, 101, 2]

    class Processor(_KwargsHashFakeProcessor):

        def __call__(self, inputs, sampling_params):
            return ids, {"multimodal_data": {"image": {}}}

        def get_mm_item_metadata(self,
                                 prompt_token_ids,
                                 multimodal_data,
                                 mm_item_order=None):
            return MultimodalItemMetadata([("image", 0), ("image", 1)],
                                          output_embedding_lengths=[3, 2])

    llm = _decode_llm()
    llm.input_processor = Processor()
    images = [torch.ones(3, 1, 3), torch.zeros(2, 1, 3)]
    # Both layouts cover all image tokens. Only the local split matches the images.
    handoff = DisaggregatedParams(request_type="generation_only",
                                  multimodal_input_layout=MultimodalInputLayout(
                                      ids, [2, 3], [1, 3], [2, 3]),
                                  multimodal_hashes=[[7] * 8, [8] * 8])
    inputs = {"prompt_token_ids": ids, "multi_modal_data": {"image": images}}
    result = llm.preprocess(inputs, disaggregated_params=handoff)
    media = result.multimodal_params
    assert media is not None and media.multimodal_input is not None
    assert media.multimodal_input.multimodal_lengths == [3, 2]
    assert media.multimodal_input.multimodal_hashes != handoff.multimodal_hashes


def test_decode_keeps_its_identity_without_context_hashes():
    from dataclasses import replace

    import torch

    from tensorrt_llm._torch.pyexecutor.llm_request import (LlmResponse,
                                                            LlmResult)
    from tensorrt_llm._torch.shared_tensor import SharedTensorContainer
    from tensorrt_llm.inputs.multimodal import MultimodalInputLayout
    from tensorrt_llm.llmapi.llm import PreprocessedInputs, RequestOutput

    llm = _decode_llm()
    context = GenerationResultBase(42, SamplingParams(max_tokens=1))
    context._disaggregated_params = DisaggregatedParams(
        request_type="context_only")
    response = create_rsp(17, finished=True)
    response.result.context_phase_params = tllm.ContextPhaseParams([17], 42,
                                                                   None, None,
                                                                   None, None)
    py_result = SimpleNamespace(**dict.fromkeys(LlmResult.py_result_properties))
    wrapped = LlmResult(response.result, py_result, is_final=True)
    context._handle_response(LlmResponse(42, result=wrapped, client_id=42))
    params = context.outputs[0].disaggregated_params
    assert params is not None
    assert params.multimodal_hashes is None and params.multimodal_positions is None
    params = replace(params, request_type="generation_only")
    ids = [1, 7, 2]
    local = PreprocessedInputs(
        ids,
        MultimodalParams(
            MultimodalInput([[9] * 8], [1], [1],
                            multimodal_item_run_cu_offsets=[0, 1],
                            multimodal_run_positions=[1],
                            multimodal_run_lengths=[1])))
    sampling = SamplingParams(max_tokens=1)
    llm._prepare_sampling_params = Mock(return_value=sampling)
    layout = MultimodalInputLayout(ids, [1], [1], [1], [0, 1], [1], [1])
    with patch.object(RequestOutput, "_from_generation_result"):
        for handoff in (params,
                        replace(params,
                                multimodal_positions=[1],
                                multimodal_lengths=[1])):
            llm.generate_async(local,
                               sampling,
                               disaggregated_params=handoff,
                               cache_salt="tenant")
    calls = llm._executor.generate_async.call_args_list
    for call, positions in zip(calls, (None, [1]), strict=True):
        # Without context hashes, decode keeps the identity it received.
        sent = call.kwargs["multimodal_params"].multimodal_input
        assert sent is not None and sent.multimodal_hashes == [[9] * 8]
        assert call.kwargs[
            "disaggregated_params"].multimodal_positions == positions
        assert call.kwargs["cache_salt"] == "tenant"
    assert local.multimodal_params is not None
    assert local.multimodal_params.multimodal_input is not None
    assert local.multimodal_params.multimodal_input.multimodal_hashes == [[9] *
                                                                          8]

    # Decode drops the prepared pixels, so it reclaims their export once.
    def export():
        media = MultimodalParams(
            multimodal_data={
                "image": {
                    "pixel_values": torch.ones(2)
                },
                "mrope_config": {
                    "mrope_position_ids": torch.zeros(3, 1, 3),
                    "mrope_position_deltas": torch.zeros(1, 1)
                }
            })
        media.to_handle("multimodal_data")
        return media, media.multimodal_data

    overrun = replace(layout,
                      multimodal_positions=[3],
                      multimodal_run_positions=[3])
    with patch.object(RequestOutput, "_from_generation_result"), \
            patch.object(SharedTensorContainer, "release_dict",
                         wraps=SharedTensorContainer.release_dict) as release:
        # A handoff or request rejected before the submit releases the
        # caller's exports, each once.
        def rejected(handoff, error):
            media, exported = export()
            with pytest.raises(ValueError, match=error):
                llm.generate_async(PreprocessedInputs(ids, media),
                                   sampling,
                                   disaggregated_params=handoff)
            assert [call.args[0] for call in release.call_args_list] == [
                exported["image"]["pixel_values"],
                *exported["mrope_config"].values()
            ]
            release.reset_mock()

        rejected(replace(params, multimodal_input_layout=overrun),
                 "within the prompt")
        llm._check_arguments.side_effect = ValueError("routed experts")
        rejected(params, "routed experts")
        llm._check_arguments.side_effect = None
        # A request that the executor rejects keeps them.
        media, exported = export()
        llm._executor.generate_async.side_effect = ValueError("priority")
        with pytest.raises(ValueError, match="priority"):
            llm.generate_async(PreprocessedInputs(ids, media),
                               sampling,
                               disaggregated_params=params)
        llm._executor.generate_async.side_effect = None
        release.assert_not_called()
        llm.generate_async(PreprocessedInputs(ids, media),
                           sampling,
                           disaggregated_params=params)
    release.assert_called_once_with(exported["image"]["pixel_values"])
    sent = llm._executor.generate_async.call_args.kwargs["multimodal_params"]
    assert sent.multimodal_data == {"mrope_config": exported["mrope_config"]}
    MultimodalParams(multimodal_data=sent.multimodal_data).release_handles()


@pytest.mark.parametrize("decode_reuse", [False, True])
def test_generation_only_submits_no_context_identity_fields(decode_reuse):
    from tensorrt_llm.executor.zmq_wire.disagg_codec import \
        unsupported_request_reason
    from tensorrt_llm.inputs.multimodal import MultimodalInputLayout
    from tensorrt_llm.llmapi.llm import BaseLLM, RequestOutput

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
        kv_cache_config=SimpleNamespace(enable_block_reuse=decode_reuse),
        disable_mm_encoder=False,
        mm_encoder_only=False,
        return_perf_metrics=False)
    sampling = SamplingParams(max_tokens=1)
    llm._prepare_sampling_params = Mock(return_value=sampling)
    ids = [1, 7, 2]
    layout = MultimodalInputLayout(ids, [1], [1], [1], [0, 1], [1], [1])
    handoff = DisaggregatedParams(request_type="generation_only",
                                  ctx_request_id=1,
                                  first_gen_tokens=[3],
                                  opaque_state=b"state",
                                  multimodal_hashes=[[9] * 8],
                                  multimodal_positions=[1],
                                  multimodal_lengths=[1],
                                  multimodal_input_layout=layout)
    llm.input_processor = Mock(spec=[],
                               return_value=(ids, {
                                   "multimodal_input":
                                   MultimodalInput([[1] * 8], [1], [1])
                               }))
    with patch.object(RequestOutput, "_from_generation_result"):
        llm.generate_async(
            {
                "prompt": "<image>",
                "multi_modal_data": {
                    "image": ["image.png"]
                }
            },
            sampling,
            disaggregated_params=handoff)
    call = llm._executor.generate_async.call_args
    sent = call.kwargs["disaggregated_params"]
    assert unsupported_request_reason(
        SimpleNamespace(disaggregated_params=sent)) is None
    assert sent.multimodal_positions == [1]
    assert handoff.multimodal_hashes == [[9] * 8]
    assert handoff.multimodal_input_layout is layout
    media = call.kwargs["multimodal_params"]
    bound = media.multimodal_input if media is not None else None
    assert bound is not None
    assert bound.multimodal_hashes == [[1] * 8]


def test_decode_binds_context_hashes_without_a_layout():
    from dataclasses import replace

    import numpy as np

    from tensorrt_llm.llmapi.llm import (BaseLLM, PreprocessedInputs,
                                         RequestOutput)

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
        mm_encoder_only=False,
        return_perf_metrics=False)
    sampling = SamplingParams(max_tokens=1)
    llm._prepare_sampling_params = Mock(return_value=sampling)
    # Decode prepared two images itself. The first one spans two runs.
    ids = [1, 7, 2, 7, 3, 7]
    spans = dict(multimodal_positions=[1, 5],
                 multimodal_lengths=[2, 1],
                 multimodal_item_run_cu_offsets=[0, 2, 3],
                 multimodal_run_positions=[1, 3, 5],
                 multimodal_run_lengths=[1, 1, 1])
    local = [[9] * 8, [8] * 8]
    context = [digest.copy() for digest in local]
    # An earlier context worker returns hashes and item spans, and no layout.
    handoff = DisaggregatedParams(request_type="generation_only",
                                  ctx_request_id=1,
                                  first_gen_tokens=[3],
                                  opaque_state=b"state",
                                  multimodal_hashes=context,
                                  multimodal_positions=[1, 5],
                                  multimodal_lengths=[2, 1])

    def decode_prepared():
        mm_input = MultimodalInput(local, **spans)
        return PreprocessedInputs(ids, MultimodalParams(mm_input))

    def submit(params, prepared=True, inputs=None):
        if inputs is None:
            inputs = decode_prepared() if prepared else ids
        with patch.object(RequestOutput, "_from_generation_result"):
            llm.generate_async(inputs, sampling, disaggregated_params=params)
        call = llm._executor.generate_async.call_args
        assert call.kwargs["disaggregated_params"].multimodal_hashes is None
        media = call.kwargs["multimodal_params"]
        return media.multimodal_input if media is not None else None

    # The worker gets the context hashes on the prepared spans and runs.
    bound = submit(handoff)
    assert bound is not None and bound.multimodal_hashes == context
    assert {name: getattr(bound, name) for name in spans} == spans
    # Equal spans cannot prove the order of the two hashes.
    swapped = replace(handoff, multimodal_hashes=context[::-1])
    assert submit(swapped) == MultimodalInput(local, **spans)
    # Without context spans the order of its hashes is unknown, so a random
    # digest keeps the media out of shared KV reuse.
    unverified = replace(handoff,
                         multimodal_positions=None,
                         multimodal_lengths=None)
    # An application that seeds NumPy does not repeat the digest.
    np.random.seed(0)
    first = submit(unverified)
    np.random.seed(0)
    second = submit(unverified)
    assert first.multimodal_run_positions == [1, 3, 5]
    assert first.multimodal_hashes != second.multimodal_hashes
    assert not any(digest in local + context
                   for digest in first.multimodal_hashes)
    # Token ids alone have no runs, and the first item's span would cover the
    # text between its runs, so the handoff's spans carry a random digest too.
    first, second = (submit(handoff, prepared=False) for _ in range(2))
    assert first.multimodal_positions == [1, 5]
    assert first.multimodal_run_positions is None
    assert first.multimodal_hashes != second.multimodal_hashes
    assert not any(digest in context for digest in first.multimodal_hashes)
    integer_spans = replace(handoff,
                            multimodal_positions=[np.int64(1),
                                                  np.int64(5)],
                            multimodal_lengths=(2, 1))
    assert submit(integer_spans, prepared=False).multimodal_positions == [1, 5]
    sent = llm._executor.generate_async.call_args.kwargs["disaggregated_params"]
    assert sent.multimodal_lengths == [2, 1]
    assert integer_spans.multimodal_lengths == (2, 1)
    # Prepared from token ids with the handoff, the items hold that digest on
    # spans copied from the handoff. Submitting the result does not compare
    # the copy with its source and bind the context hashes: two prompts that
    # differ in the text between the runs would share the media blocks.
    first, second = (submit(handoff,
                            inputs=llm.preprocess(prompt,
                                                  disaggregated_params=handoff))
                     for prompt in (ids, [1, 7, 4, 7, 3, 7]))
    assert first.multimodal_run_positions is None
    assert first.multimodal_hashes != second.multimodal_hashes
    assert not any(
        digest in context
        for digest in first.multimodal_hashes + second.multimodal_hashes)
    # Prepared with the handoff from decode's own spans and runs, the result
    # keeps the context hashes when it is submitted.
    verified = llm.preprocess(decode_prepared(), disaggregated_params=handoff)
    bound = submit(handoff, inputs=verified)
    assert bound.multimodal_hashes == context
    assert bound.multimodal_run_positions == [1, 3, 5]
    # Without spans on either side nothing can be keyed.
    assert submit(unverified, prepared=False) is None
    # Stale context spans cannot move a locally verified item.
    differing = replace(handoff, multimodal_positions=[1, 4])
    assert submit(differing) == MultimodalInput(local, **spans)
    sent = llm._executor.generate_async.call_args.kwargs["disaggregated_params"]
    assert sent.multimodal_positions in (None, [1, 5])
    llm.args.kv_cache_config.enable_block_reuse = False
    assert submit(handoff).multimodal_hashes == local
    assert submit(differing).multimodal_hashes == local


@pytest.mark.parametrize("decode_reuse", [False, True])
def test_decode_places_resent_prompt_embeds_by_the_context_layout(decode_reuse):
    import torch

    from tensorrt_llm.inputs.multimodal import MultimodalInputLayout
    from tensorrt_llm.inputs.prompt_embeds import (build_prompt_embeds,
                                                   remap_prompt_embeds)
    from tensorrt_llm.llmapi.llm import BaseLLM, RequestOutput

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
        kv_cache_config=SimpleNamespace(enable_block_reuse=decode_reuse),
        disable_mm_encoder=False,
        mm_encoder_only=False,
        return_perf_metrics=False,
        backend="pytorch")
    sampling = SamplingParams(max_tokens=1)
    llm._prepare_sampling_params = Mock(return_value=sampling)
    ids, expanded = [1, 7, 2], [1, 7, 7, 2]
    embeds, mask = torch.ones(1, 4), [False, False, True]
    _, snapshot = build_prompt_embeds(ids, embeds, mask)
    identity = remap_prompt_embeds(snapshot, ids, expanded,
                                   [(1, 3)]).identity_only()
    layout = MultimodalInputLayout(expanded, [2], [1], [2], [0, 1], [1], [2])
    handoff = DisaggregatedParams(request_type="generation_only",
                                  ctx_request_id=1,
                                  first_gen_tokens=[3],
                                  opaque_state=b"state",
                                  multimodal_hashes=[[9] * 8],
                                  multimodal_positions=[1],
                                  multimodal_lengths=[2],
                                  multimodal_input_layout=layout,
                                  prompt_embeds=identity)
    llm.input_processor = Mock(spec=[],
                               return_value=(expanded, {
                                   "multimodal_input":
                                   MultimodalInput([[1] * 8], [1], [2])
                               }))
    with patch.object(RequestOutput, "_from_generation_result"):
        llm.generate_async(
            {
                "prompt_token_ids": ids,
                "multi_modal_data": {
                    "image": ["image.png"]
                },
                "prompt_embeds": embeds,
                "prompt_embeds_mask": mask
            },
            sampling,
            disaggregated_params=handoff)
    call = llm._executor.generate_async.call_args
    assert call.args[0] == expanded
    assert call.kwargs["prompt_embeds"] is identity


@pytest.mark.parametrize("postproc", [False, True])
def test_encoder_reply_preserves_digest_and_handles(postproc):
    from tensorrt_llm._torch.pyexecutor.llm_request import (LlmResponse,
                                                            LlmResult)
    from tensorrt_llm.executor.base_worker import _send_rsp_to_postproc

    mm_input = MultimodalInput([[7] * 8], [1], [1])
    request = GenerationRequest([3, 7],
                                SamplingParams(max_tokens=1),
                                multimodal_params=MultimodalParams(mm_input))
    request.set_id(0)
    result = GenerationResult(request)
    mm_input.multimodal_hashes[0][0] = -1
    handles = [{"tensor_size": [1, 16]}]
    py_result = SimpleNamespace(**dict.fromkeys(LlmResult.py_result_properties))
    py_result.mm_embedding_handles = handles
    response = LlmResponse(0,
                           result=LlmResult(create_rsp(2, finished=True).result,
                                            py_result,
                                            is_final=True),
                           client_id=0)
    if postproc:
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
    assert result.disaggregated_params.multimodal_hashes == [[7] * 8]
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

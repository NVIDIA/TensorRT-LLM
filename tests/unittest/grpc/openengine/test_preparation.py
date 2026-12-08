# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Admission ownership and portable generation-only metadata regressions."""

import asyncio
import base64
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.models.modeling_qwen2vl import (
    Qwen2VLInputProcessorBase,
    _prepare_qwen_vl_mrope_config,
)
from tensorrt_llm.grpc.openengine.bindings import generation_pb2, kv_pb2
from tensorrt_llm.grpc.openengine.disagg import _struct_to_dict, disaggregated_params_from_request
from tensorrt_llm.grpc.openengine.preparation import (
    _DECODE_PREPARATION_KEY,
    _decode_preparation,
    _prepared_decode_from_request,
)
from tensorrt_llm.grpc.openengine.server import OpenEngineServer
from tensorrt_llm.grpc.openengine.servicer import _PreparationLease
from tensorrt_llm.grpc.openengine.streaming import _format_result, _OpenEngineFormatState
from tensorrt_llm.inputs.media_io import BaseMediaIO
from tensorrt_llm.inputs.multimodal import MultimodalInput, MultimodalParams
from tensorrt_llm.llmapi.llm import PreprocessedInputs
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("value", ["0", "-1", "bad"])
def test_server_rejects_invalid_media_admission_environment(monkeypatch, value):
    monkeypatch.setenv("TRTLLM_OPENENGINE_MEDIA_PREPARATION_LIMIT", value)
    with pytest.raises(ValueError):
        OpenEngineServer("localhost", 0, object(), "model")


@pytest.mark.asyncio
@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("fails", [False, True])
async def test_cancelled_worker_retains_admission_until_thread_finishes(decode, fails):
    admission = asyncio.Semaphore(1)
    await admission.acquire()
    lease = _PreparationLease(admission)
    started = threading.Event()
    release = threading.Event()

    def work():
        started.set()
        assert release.wait(5)
        if fails:
            raise ValueError("late worker failure")
        return b"decoded"

    with ThreadPoolExecutor(max_workers=1) as pool:

        async def prepare():
            try:
                if decode:
                    with BaseMediaIO.use_executor(pool, on_submit=lease.track):
                        return await BaseMediaIO._run_in_executor(work)
                return await lease.run(pool, work)
            finally:
                lease.close()

        task = asyncio.create_task(prepare())
        try:
            assert await asyncio.to_thread(started.wait, 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert admission.locked()
            waiter = asyncio.create_task(admission.acquire())
            await asyncio.sleep(0)
            assert not waiter.done()
        finally:
            release.set()
        await asyncio.wait_for(waiter, 5)
        admission.release()
        lease.close()
        assert admission._value == 1


def _fixture():
    processor = object.__new__(Qwen2VLInputProcessorBase)
    processor._config = SimpleNamespace(
        model_type="qwen2_vl",
        max_position_embeddings=128,
        to_dict=lambda: {"model_type": "qwen2_vl"},
    )
    processor._processor = None
    llm = SimpleNamespace(input_processor=processor, args=SimpleNamespace(max_seq_len=128))
    request = generation_pb2.GenerateRequest(
        request_id="prefill",
        model="qwen",
        prompt="<|image_pad|> describe",
        media=[
            generation_pb2.MediaItem(
                modality=generation_pb2.MODALITY_IMAGE, raw_bytes=b"image", mime_type="image/png"
            )
        ],
    )
    positions = torch.tensor([0, 1, 1, 1, 2]).reshape(1, 1, 5).expand(3, 1, 5).clone()
    capture = {
        "prompt_token_ids": [1, 2, 3, 4, 5],
        "state": processor.export_decode_state(
            {
                "mrope_config": {
                    "mrope_position_ids": positions,
                    "mrope_position_deltas": torch.tensor([[-2]]),
                }
            }
        ),
    }
    return llm, request, capture, positions


def _handoff(request, payload):
    session = kv_pb2.KvSessionRef(session_id="1")
    if isinstance(payload, dict):
        payload = json.dumps(payload)
    session.attributes_struct.update({_DECODE_PREPARATION_KEY: payload})
    request.kv.session.CopyFrom(session)


@pytest.mark.parametrize(
    "kind,expected_digest",
    [
        ("prompt", "3edfbe3bcb8cb71664d6318a01dea1dc1197ce7485e9b26b2ffb7321e770013b"),
        ("token_ids", "a1c2bb24c97e2044995a0764718462ffcde11f2ae583bcf7716f2544931caae8"),
    ],
)
def test_prepared_decode_preserves_version_one_digest(kind, expected_digest):
    llm, request, capture, _ = _fixture()
    if kind == "token_ids":
        request.token_ids.ids.extend([1, 2, 3])
    payload = json.loads(_decode_preparation(request, llm, capture))
    assert payload["version"] == 1
    assert payload["input_digest"] == expected_digest
    assert payload["config_digest"] == (
        "16bc205841cb67c7cf250e7b84d5c96234d98146a6c303d8eb161b0b226e06fe"
    )


def test_qwen_prepared_decode_roundtrip_preserves_tokens_and_positions():
    llm, request, capture, positions = _fixture()
    payload = _decode_preparation(request, llm, capture)
    _handoff(request, payload)
    restored = _prepared_decode_from_request(request, llm)
    assert restored.prompt_token_ids == capture["prompt_token_ids"]
    params = restored.multimodal_params
    try:
        params.to_tensor("multimodal_data")
        assert torch.equal(params.multimodal_data["mrope_config"]["mrope_position_ids"], positions)
        assert params.multimodal_data["mrope_config"]["mrope_position_ids"].dtype == positions.dtype
        assert params.multimodal_data["mrope_config"]["mrope_position_deltas"].tolist() == [[-2]]
        assert params.multimodal_data["mrope_config"]["mrope_position_deltas"].dtype == torch.int32
        assert set(params.multimodal_data) == {"mrope_config"}
    finally:
        params.release_handles()


def test_restored_qwen_delta_writes_to_engine_cache():
    llm, request, capture, _ = _fixture()
    _handoff(request, _decode_preparation(request, llm, capture))
    restored = _prepared_decode_from_request(request, llm)
    params = restored.multimodal_params
    try:
        params.to_tensor("multimodal_data")
        cache = torch.full((4,), 99, dtype=torch.int32)
        slots = torch.tensor([2], dtype=torch.int64)
        config = _prepare_qwen_vl_mrope_config(
            multimodal_params=[params],
            num_generation_requests=1,
            position_ids=None,
            rotary_emb=None,
            mrope_position_deltas_cache=cache,
            mrope_rotary_cos_sin_workspace=torch.empty((1, 0)),
            mrope_delta_write_seq_slots=slots,
            mrope_delta_read_seq_slots=slots,
        )
        assert cache.tolist() == [99, 99, -2, 99]
        assert config["mrope_position_deltas"].dtype == torch.int32
        assert config["mrope_position_deltas"].tolist() == [[-2]]
    finally:
        params.release_handles()


@pytest.mark.parametrize(
    "positions,delta",
    [
        ([0, 1, 1, 1, 2], 1_000_000),
        ([0, 1, 1, 1, 2], -(2**63)),
        ([0, 1, 1, 1, 2], 2**63 - 1),
        ([-1, 1, 1, 1, 2], -2),
        ([0, 1, 1, 1, 128], 124),
        ([0, 1, 1, 1, 2**63 - 1], 2**63 - 5),
    ],
)
def test_prepared_decode_rejects_unsafe_mrope_before_tensor_or_handle_creation(
    positions, delta, monkeypatch
):
    llm, request, capture, _ = _fixture()
    payload = json.loads(_decode_preparation(request, llm, capture))
    config = payload["state"]["mrope_config"]
    for name, values in (
        ("mrope_position_ids", positions * 3),
        ("mrope_position_deltas", [delta]),
    ):
        config[name]["data"] = base64.b64encode(
            torch.tensor(values, dtype=torch.int64).numpy().astype("<i8").tobytes()
        ).decode("ascii")
    _handoff(request, payload)

    def unexpected_allocation(*args, **kwargs):
        pytest.fail("invalid mRoPE must be rejected before tensor/IPC handle creation")

    monkeypatch.setattr(torch, "from_numpy", unexpected_allocation)
    monkeypatch.setattr(MultimodalParams, "to_handle", unexpected_allocation)
    with pytest.raises(ValueError, match="Qwen mRoPE"):
        _prepared_decode_from_request(request, llm)


@pytest.mark.parametrize("nested_config", [False, True])
@pytest.mark.parametrize("delta", [-2, 0, 3])
def test_prepared_decode_accepts_mrope_past_generation_budget(delta, nested_config):
    llm, request, capture, _ = _fixture()
    if nested_config:
        llm.input_processor._config.text_config = SimpleNamespace(max_position_embeddings=128)
        del llm.input_processor._config.max_position_embeddings
    positions = torch.tensor([0, 1, 1, 1, 4 + delta]).reshape(1, 1, 5).expand(3, 1, 5)
    capture["state"] = llm.input_processor.export_decode_state(
        {
            "mrope_config": {
                "mrope_position_ids": positions,
                "mrope_position_deltas": torch.tensor([[delta]]),
            }
        }
    )
    # One token past the table: admission caps decoding, so preparation accepts the budget.
    request.stopping.max_tokens = 128 - delta - 3
    _handoff(request, _decode_preparation(request, llm, capture))
    restored = _prepared_decode_from_request(request, llm)
    restored.multimodal_params.release_handles()


def test_prepared_long_video_decode_gets_the_aggregated_cap():
    from tensorrt_llm._torch.pyexecutor.engine.multimodal import validate_mrope_positions
    from tensorrt_llm._torch.pyexecutor.llm_request import (
        LlmRequest,
        LlmRequestType,
        SamplingConfig,
    )

    llm, request, capture, _ = _fixture()
    # A long video's source clock puts the last prompt position far past the prompt length.
    mrope_config = {
        "mrope_position_ids": torch.tensor([0, 1, 1, 1, 100]).reshape(1, 1, 5).expand(3, 1, 5),
        "mrope_position_deltas": torch.tensor([[96]]),
    }
    capture["state"] = llm.input_processor.export_decode_state({"mrope_config": mrope_config})
    _handoff(request, _decode_preparation(request, llm, capture))
    params = _prepared_decode_from_request(request, llm).multimodal_params

    def admit(config, request_type):
        llm_request = LlmRequest(
            request_id=1,
            max_new_tokens=128 - 5,
            input_tokens=capture["prompt_token_ids"],
            sampling_config=SamplingConfig(1),
            is_streaming=False,
            llm_request_type=request_type,
        )
        validate_mrope_positions(llm_request, config, 128, 0, can_finish_disagg_on_first_token=True)
        return llm_request.max_new_tokens

    try:
        params.to_tensor("multimodal_data")
        prepared = admit(
            params.multimodal_data["mrope_config"], LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY
        )
    finally:
        params.release_handles()
    aggregated = admit(mrope_config, LlmRequestType.LLMREQUEST_TYPE_CONTEXT_AND_GENERATION)
    # Decoding starts at 5 + 96 and stops at the last table position, 127.
    assert prepared == aggregated == 128 + 1 - (5 + 96)


@pytest.mark.parametrize("last", [127, 126])
def test_prepared_decode_ends_at_the_context_token_when_no_decode_step_fits(last):
    from unittest.mock import MagicMock

    from _torch.pyexecutor.llm_request_factory import make_llm_request
    from transformers import PretrainedConfig

    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
    from tensorrt_llm.bindings import executor as trtllm
    from tensorrt_llm.llmapi.llm_args import MTPDecodingConfig
    from tensorrt_llm.mapping import Mapping

    llm, request, capture, _ = _fixture()
    # The prompt ends at the table's last position or one before it. A step that forwards the
    # draft token fits neither; an ordinary step fits the second.
    positions = torch.tensor([0, 1, 1, 1, last]).reshape(1, 1, 5).expand(3, 1, 5)
    deltas = torch.tensor([[last - 4]])
    mrope_config = {"mrope_position_ids": positions, "mrope_position_deltas": deltas}
    capture["state"] = llm.input_processor.export_decode_state({"mrope_config": mrope_config})
    _handoff(request, _decode_preparation(request, llm, capture))
    params = _prepared_decode_from_request(request, llm).multimodal_params
    params.to_tensor("multimodal_data")
    config = {k: v.clone() for k, v in params.multimodal_data["mrope_config"].items()}
    params.release_handles()
    table = PretrainedConfig(max_position_embeddings=128)
    engine = SimpleNamespace(
        model=SimpleNamespace(model_config=SimpleNamespace(pretrained_config=table)),
        original_max_total_draft_tokens=1,
        spec_config=MTPDecodingConfig(max_draft_len=1),
    )
    executor = MagicMock(
        model_engine=engine,
        kv_connector_manager=None,
        _decode_only=False,
        disable_overlap_scheduler=True,
        speculation_permanently_disabled=False,
    )
    executor.sampler.max_seq_len = 128

    def use_ranks(attention_dp=False, tp_size=1, pp_size=1):
        # The executor's communicator is cached by a mapping key without the attention DP flag.
        mapping = Mapping(world_size=tp_size * pp_size, tp_size=tp_size, pp_size=pp_size)
        executor.enable_attention_dp = attention_dp
        executor.dist = SimpleNamespace(mapping=mapping, tp_size=tp_size, has_pp=pp_size > 1)

    tokens = capture["prompt_token_ids"]
    generation_only = trtllm.RequestType.REQUEST_TYPE_GENERATION_ONLY
    context_token_only = (1, trtllm.FinishReason.LENGTH)

    def admit(max_tokens=128 - 5, beam_width=1, can_finish=True):
        # make_llm_request gives a generation-only request the context worker's first token.
        generation = make_llm_request(
            1,
            generation_only,
            input_token_ids=tokens,
            max_tokens=max_tokens,
            sampling_config=trtllm.SamplingConfig(beam_width),
        )
        generation.py_multimodal_data = {"mrope_config": config}
        executor.max_beam_width = beam_width
        executor._can_finish_disagg_on_first_token = can_finish
        PyExecutor._validate_request(executor, generation)
        reason = PyExecutor._first_gen_token_finish_reason(executor, generation)
        return generation.max_new_tokens, reason

    shared = ({}, {"attention_dp": True}, {"tp_size": 2})
    for cutoff, ranks in ((False, {}), *((True, layout) for layout in shared)):
        # Until the acceptance-rate cutoff a step reserves its draft token. After it a linear
        # decoder forwards none, so the ordinary step at the table's last position is admitted
        # where the ranks do not split the requests: one rank with the attention DP flag on or
        # off, or TP ranks that all run every request.
        executor.speculation_permanently_disabled = cutoff
        use_ranks(**ranks)
        step_fits = cutoff and last == 126
        assert admit(1) == context_token_only
        assert admit() == ((2, None) if step_fits else context_token_only)
        # Beam search and a connector that moves KV need a decode step on this worker, also
        # for a one-token budget.
        for needs_step in ({"beam_width": 2}, {"can_finish": False}):
            for max_tokens in (1, 128 - 5):
                if step_fits:
                    assert admit(max_tokens, **needs_step)[0] == min(max_tokens, 2)
                    continue
                with pytest.raises(ValueError, match=f"M-RoPE positions from {last + 1}"):
                    admit(max_tokens, **needs_step)
    # Attention DP over two TP ranks gives each rank its own requests, and each reaches the
    # cutoff on its own. Under pipeline parallelism only the last rank reaches it.
    for ranks in ({"attention_dp": True, "tp_size": 2}, {"pp_size": 2}):
        use_ranks(**ranks)
        assert admit() == context_token_only
    use_ranks()
    # The full count stays for a dynamic tree after the cutoff, also for one as deep as its
    # draft budget, which reports a linear tree.
    for total in (2, 1):
        engine.original_max_total_draft_tokens = total
        engine.spec_config = MTPDecodingConfig(
            max_draft_len=1,
            max_total_draft_tokens=total,
            use_dynamic_tree=True,
            dynamic_tree_max_topK=2,
        )
        assert engine.spec_config.is_linear_tree == (total == 1)
        assert admit() == context_token_only


@pytest.mark.parametrize("max_tokens", [None, 8])
def test_prepared_decode_uses_model_bound_when_runtime_limit_is_inferred(max_tokens):
    llm, request, capture, _ = _fixture()
    llm.args.max_seq_len = None
    if max_tokens is not None:
        request.stopping.max_tokens = max_tokens
    _handoff(request, _decode_preparation(request, llm, capture))
    restored = _prepared_decode_from_request(request, llm)
    restored.multimodal_params.release_handles()


def test_prepared_decode_preserves_multimodal_cache_identity_and_item_layout():
    llm, request, capture, _ = _fixture()
    identity = MultimodalInput.from_components(
        [[-1, 2, 3, 4, 5, 6, 7, 8]],
        [1],
        [2],
        ["image-uuid"],
        [0, 1],
        [1],
        [2],
    )
    preprocessed = PreprocessedInputs(
        prompt_token_ids=capture["prompt_token_ids"],
        multimodal_params=MultimodalParams(multimodal_input=identity),
    )
    payload = _decode_preparation(request, llm, capture, preprocessed)
    _handoff(request, payload)
    restored = _prepared_decode_from_request(request, llm)
    try:
        assert restored.multimodal_params.multimodal_input == identity
    finally:
        restored.multimodal_params.release_handles()

    # Without its decode positions, a Qwen processor writes no record.
    assert _decode_preparation(request, llm, {}, preprocessed) is None
    # An earlier context worker recorded the identity but omitted Qwen positions.
    _handoff(request, {**json.loads(payload), "version": 2, "state": {}})
    assert _prepared_decode_from_request(request, llm) is None


def test_native_image_encoder_without_hf_configuration_can_export_decode_state():
    llm, request, capture, _ = _fixture()
    llm.input_processor._processor = SimpleNamespace(image_processor=object())
    _handoff(request, _decode_preparation(request, llm, capture))
    restored = _prepared_decode_from_request(request, llm)
    assert restored is not None and restored.multimodal_params is not None
    assert restored.prompt_token_ids == capture["prompt_token_ids"]
    restored.multimodal_params.release_handles()


@pytest.mark.parametrize("field", ["hash_width", "hash_type", "run_bounds", "position_bounds"])
def test_prepared_decode_rejects_invalid_multimodal_layout(field):
    llm, request, capture, _ = _fixture()
    payload = json.loads(_decode_preparation(request, llm, capture))
    identity = {
        "multimodal_hashes": [[1] * 8],
        "multimodal_positions": [1],
        "multimodal_lengths": [2],
    }
    if field == "hash_width":
        identity["multimodal_hashes"] = [[1] * 7]
    elif field == "hash_type":
        identity["multimodal_hashes"] = [["invalid"] * 8]
    elif field == "position_bounds":
        identity["multimodal_positions"] = [len(capture["prompt_token_ids"])]
    else:
        identity.update(
            multimodal_item_run_cu_offsets=[0, 1],
            multimodal_run_positions=[len(capture["prompt_token_ids"])],
            multimodal_run_lengths=[2],
        )
    payload["multimodal_input"] = identity
    _handoff(request, payload)
    with pytest.raises(ValueError):
        _prepared_decode_from_request(request, llm)


@pytest.mark.parametrize("field", ["media_io", "image_processor"])
def test_prepared_decode_rejects_different_processor_settings(monkeypatch, field):
    llm, request, capture, _ = _fixture()
    _handoff(request, _decode_preparation(request, llm, capture))
    if field == "media_io":
        monkeypatch.setattr(
            llm.input_processor,
            "get_preferred_media_io_kwargs",
            lambda: {"video": {"num_frames": 5}},
        )
    else:
        llm.input_processor._processor = SimpleNamespace(
            image_processor=SimpleNamespace(to_dict=lambda: {"max_pixels": 1000000})
        )
    with pytest.raises(ValueError, match="model configuration"):
        _prepared_decode_from_request(request, llm)


@pytest.mark.parametrize(
    "mutation",
    ["media", "prompt", "config", "tokens", "shape", "fraction", "fields", "identity_overflow"],
)
def test_prepared_decode_rejects_mismatched_or_invalid_payloads(mutation):
    llm, request, capture, _ = _fixture()
    payload = json.loads(_decode_preparation(request, llm, capture))
    if mutation == "media":
        request.media[0].raw_bytes = b"different-image"
    elif mutation == "prompt":
        request.prompt = "different prompt"
    elif mutation == "config":
        payload["config_digest"] = "different"
    elif mutation == "tokens":
        payload["prompt_token_ids_u32le"] = "%%%"
    elif mutation == "shape":
        payload["state"]["mrope_config"]["mrope_position_ids"] = [1, 2]
    elif mutation == "fraction":
        payload["state"]["mrope_config"]["mrope_position_deltas"]["shape"] = [1, 0.5]
    elif mutation == "identity_overflow":
        payload["multimodal_input"] = {
            "multimodal_hashes": [[1 << 4096, 2, 3, 4, 5, 6, 7, 8]],
            "multimodal_positions": [1],
            "multimodal_lengths": [2],
        }
    else:
        payload["state"]["unrecognized"] = []
    _handoff(request, payload)
    with pytest.raises(ValueError):
        _prepared_decode_from_request(request, llm)


def test_unknown_preparation_version_falls_back_and_missing_metadata_is_unchanged():
    llm, request, capture, _ = _fixture()
    assert _prepared_decode_from_request(request, llm) is None
    payload = json.loads(_decode_preparation(request, llm, capture))
    payload["version"] = 99
    _handoff(request, payload)
    assert _prepared_decode_from_request(request, llm) is None


@pytest.mark.parametrize("invalid", ["syntax", "object", "size", "kind", "depth"])
def test_prepared_decode_rejects_invalid_json_envelopes(invalid):
    llm, request, _, _ = _fixture()
    payload = {
        "syntax": "{",
        "object": "[]",
        "size": "x" * (2 * 1024 * 1024),
        "kind": 17,
        "depth": "[" * 2000 + "0" + "]" * 2000,
    }[invalid]
    _handoff(request, payload)
    with pytest.raises(ValueError):
        _prepared_decode_from_request(request, llm)


def test_oversized_preparation_keeps_the_ordinary_decode_path():
    llm, request, capture, _ = _fixture()
    llm.args.max_seq_len = 131072
    capture["prompt_token_ids"] = [1] * 65536
    capture["state"] = llm.input_processor.export_decode_state(
        {
            "mrope_config": {
                "mrope_position_ids": torch.zeros((3, 1, 65536), dtype=torch.int64),
                "mrope_position_deltas": torch.zeros((1, 1), dtype=torch.int64),
            }
        }
    )
    assert _decode_preparation(request, llm, capture) is None


def test_prefill_handoff_carries_portable_preparation_metadata():
    llm, request, capture, _ = _fixture()
    payload = _decode_preparation(request, llm, capture)
    params = SimpleNamespace(
        ctx_request_id=1,
        ctx_dp_rank=0,
        ctx_info_endpoint="tcp://localhost:1234",
        opaque_state=None,
        first_gen_tokens=[7],
        draft_tokens=None,
        disagg_request_id=None,
        schedule_style=None,
        ctx_usage=None,
        first_gen_log_probs=None,
    )
    result = SimpleNamespace(
        error=None,
        prompt_token_ids=capture["prompt_token_ids"],
        cached_tokens=0,
        finished=False,
        outputs=[
            SimpleNamespace(
                index=0, token_ids=[], text="", finish_reason=None, disaggregated_params=params
            )
        ],
    )
    state = _OpenEngineFormatState(
        request_id="prefill",
        sampling_params=SamplingParams(),
        is_context_only=True,
        kv_transfer_backend="nixl",
        decode_preparation=payload,
    )
    responses = _format_result(result, state)
    assert len(responses) == 1
    response = responses[0]
    assert response.WhichOneof("event") == "prefill_ready"
    assert response.prefill_ready.kv_session.attributes_struct[_DECODE_PREPARATION_KEY] == payload
    request.kv.session.CopyFrom(response.prefill_ready.kv_session)
    restored = _prepared_decode_from_request(request, llm)
    assert restored.prompt_token_ids == capture["prompt_token_ids"]
    restored.multimodal_params.release_handles()


def test_disaggregated_session_filters_preparation_and_preserves_generation_tokens():
    request = generation_pb2.GenerateRequest(request_id="decode")
    session = request.kv.session
    session.session_id = "1"
    session.attributes_struct.update(
        {
            _DECODE_PREPARATION_KEY: "prepared-image-state",
            "ctx_info_endpoint": "tcp://localhost:1234",
            "first_gen_tokens": [7, 8],
        }
    )

    attributes = _struct_to_dict(session.attributes_struct)
    assert _DECODE_PREPARATION_KEY not in attributes
    assert attributes["first_gen_tokens"] == [7, 8]
    params = disaggregated_params_from_request(request)
    assert params.request_type == "generation_only"
    assert params.ctx_request_id == 1
    assert params.first_gen_tokens == [7, 8]
    assert params.ctx_info_endpoint == "tcp://localhost:1234"
    assert session.attributes_struct[_DECODE_PREPARATION_KEY] == "prepared-image-state"


def test_capture_is_request_scoped_and_does_not_modify_processor_output():
    llm, _, capture, positions = _fixture()
    processor = llm.input_processor
    output = (
        capture["prompt_token_ids"],
        {
            "multimodal_data": {
                "mrope_config": {
                    "mrope_position_ids": positions,
                    "mrope_position_deltas": torch.tensor([[-2]]),
                }
            }
        },
    )
    with processor.capture_decode_state() as result:
        assert processor._capture_prepared_decode(output) is output
    assert result == capture
    assert processor._decode_state_capture.get() is None
    assert processor._capture_prepared_decode(output) is output
